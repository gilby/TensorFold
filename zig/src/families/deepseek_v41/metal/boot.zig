//! A release checkpoint folder on this Mac: config, kernels, mapped weights, DSpark, Engram rows; the served model.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const model_weights = @import("model_weights.zig");
const dspark = @import("dspark.zig");
const dspark_gguf = @import("dspark_gguf.zig");
const dfly2 = @import("dfly2.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const forward = @import("forward.zig");
const round_prof = @import("round_clock_prof.zig");
const serve = @import("serve.zig");
const target_ = @import("target.zig");
const vision = @import("vision.zig");
const vw = @import("vision_weights.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const kv = @import("kv.zig");
const sioq_weights = @import("sioq_weights.zig");
const tfq5_dsv41 = @import("tfq5_dsv41.zig");
const fitq_dsv41 = @import("fitq_dsv41.zig");
const sioq_engram = @import("sioq_engram.zig");

const Config = host.config.Config;
const eh = host.engram_host;
const er = host.engram_rows;
const environment = @import("sys").environment;
const Allocator = std.mem.Allocator;

/// The drafts of a pass after a window that verified the checkpoint's whole block (TF_DSV41_DSPARK_BLOCK's default).
pub const default_block = 7;

/// The files a boot reads beside the shards: the Engram token map (here or under TF_DSV41_ASSETS).
pub const token_map = "engram-token-map.bin";

pub const Options = struct {
    slots: u32 = 4,
    /// positions a slot holds (null: 262,144, at most the checkpoint's)
    context: ?u64 = null,
    drafts: bool = true,
    drafter: ?[]const u8 = null,
    cache_bytes: u64 = 4 << 30,
    /// a checkpoint of the release's format at other shapes (TF_DSV41_SMALL=1: the smoke test's tiny model)
    small: bool = false,
    /// TF_DSV41_ROUND_PROF: time each decode round and log a summary
    round_prof: bool = false,
    /// Engram row shards (null: TF_DSV41_ENGRAM_DIR, else the config's engram_table_dir beside the checkpoint)
    engram_dir: ?[]const u8 = null,
    /// prompts a chunk at a time between the other streams' rounds (serve.Options.steps)
    steps: bool = false,
    /// --decode-share (serve.Options.decode_share)
    decode_share: ?f64 = null,
    /// engine default decode share (arms cap only past Share.default_arm_rows = 32,768 rows)
    default_decode_share: ?f64 = null,
    /// --prompt-precision int8 (Class C opt-in A8 INT8 NAX prefill)
    prompt_int8: bool = false,
    /// --vision: load the checkpoint's image tower (its tensors read beside the backbone)
    vision: bool = false,
    /// a request's image tokens in all, and its images (--vision-image-tokens, --vision-max-images)
    image_tokens: u32 = 4096,
    max_images: u32 = 4,
    /// TF_DSV41_POOL_TOKENS: positions every slot shares (null: `context` positions a slot)
    pool_tokens: ?u64 = null,
};

/// The family's queue: Metal 4 under TF_METAL4=1, or by default when `metal4` holds, else Metal 3; the same kernels.
pub fn openQueue(device: mtl.Device, metal4: bool) !mtl.Queue {
    if (!try environment.read(bool, "TF_METAL4", metal4)) return device.queue();
    if (device.queue4()) |q| {
        std.log.info("dsv41 metal: Metal 4 command queue", .{});
        return q;
    } else |_| std.log.warn("dsv41 metal: TF_METAL4=1 but this Mac has no Metal 4 queue; Metal 3 it is", .{});
    return device.queue();
}

/// Everything a served model borrows, owned here and closed after the model's target and pass.
pub const Boot = struct {
    a: Allocator,
    c: Config,
    device: mtl.Device,
    queue: mtl.Queue,
    p: pipelines.Pipelines,
    w: *model_weights.Model,
    ds: ?dspark.Weights = null,
    dfly: ?dfly2.Weights = null,
    tables: rope.Tables,
    s: scratch.Scratch,
    map_bytes: []align(4) u8 = &.{},
    lbuf: [eh.max_layers]u32 = undefined,
    eng: eh.Host = undefined,
    rows: ?*er.Rows = null,
    sioq_engram_src: ?*sioq_engram.TansEngramSource = null,
    kit: ?vision.Kit = null,
    vw: ?vw.Weights = null,

    /// The checkpoint in `dir` loaded and served by a `serve.Metal` (the caller's `serve_lanes.Served` closes it).
    pub fn open(a: Allocator, io: std.Io, dir: []const u8, o: Options) !*serve.Metal {
        const b = try a.create(Boot);
        errdefer a.destroy(b);
        b.a = a;
        b.ds = null;
        b.dfly = null;
        b.map_bytes = &.{};
        b.rows = null;
        b.sioq_engram_src = null;
        b.kit = null;
        b.vw = null;
        b.c = try readConfig(a, io, dir, o.small);
        const c = &b.c;
        const has_sioq_pack = c.format == .sioq5 or sioq_weights.Pack.hasPack(dir);
        const has_tfq5_pack = !has_sioq_pack and (c.format == .tfq5 or tfq5_dsv41.Pack.hasPack(dir));
        const has_fitq_pack = !has_sioq_pack and !has_tfq5_pack and (c.format == .fitq or fitq_dsv41.Pack.hasPack(dir));
        if (has_sioq_pack) {
            c.format = .sioq5;
        } else if (has_tfq5_pack) {
            c.format = .tfq5;
        } else if (has_fitq_pack) {
            c.format = .fitq;
        }
        const has_ext_pack = has_sioq_pack or has_tfq5_pack or has_fitq_pack;
        const env_drafter: ?[]const u8 = blk: {
            if (std.c.getenv("TF_DSV41_DRAFTER") orelse std.c.getenv("TF_DSV41_DSPARK_GGUF")) |raw| {
                const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (trimmed.len > 0) break :blk trimmed;
            }
            break :blk null;
        };
        const drafter_path = o.drafter orelse env_drafter;
        const use_dfly = if (o.drafts) if (drafter_path) |dp| dfly2.isDflyDir(a, io, dp) else false else false;
        const raw_blocks = try blocksOf(c.dspark_block);
        const wide_block: u32 = if (use_dfly) dfly2.draft_tokens else raw_blocks.wide;
        const narrow_block: u32 = if (use_dfly) 0 else raw_blocks.narrow;
        c.dspark_block = wide_block;
        const context: u32 = @intCast(@min(o.context orelse 262144, c.rope.max_positions));
        var why: []const u8 = pool.name;
        var why_buf: [320]u8 = undefined;
        const ps = pool.setting(o.pool_tokens, o.slots, context, &why, &why_buf) catch |e| {
            std.log.err("dsv41 metal: {s}", .{why});
            return e;
        };
        const limit: u32 = if (ps) |x| x.window else context;
        b.device = try mtl.Device.init();
        errdefer b.device.deinit();
        b.queue = try openQueue(b.device, b.device.hasMetal4());
        errdefer b.queue.deinit();
        b.p = try pipelines.Pipelines.load(a, b.device, c);
        errdefer b.p.deinit();
        if (b.p.sioq) |*nx| {
            if (o.prompt_int8) {
                if (nx.has_nax) {
                    nx.prefill_a8 = true;
                } else {
                    std.log.warn("dsv41 metal: --prompt-precision int8 requires Apple M5+ NAX; ignoring on Metal 3.2 GPU", .{});
                }
            }
            if (nx.prefill_a8) std.log.info("dsv41 metal: opt-in A8 INT8 NAX prefill enabled (--prompt-precision int8 / TF_DSV41_PREFILL_MODE=a8)", .{});
        }
        var pack = try host.pack.Pack.open(a, io, dir);
        defer pack.deinit();
        b.w = try model_weights.Model.loadWithSioq(a, io, b.device, b.queue, &pack, c, null, if (has_ext_pack) dir else null);
        errdefer b.w.deinit();
        if (b.p.sioq) |*nx| {
            if (!nx.has_nax) {
                for (b.w.layers) |*lyr| {
                    if (lyr.sioq) |*nl| {
                        if (nl.hasShared()) {
                            std.log.err("dsv41 metal: layer {d} stores shared experts in .sioq which currently requires Apple M5+ NAX", .{lyr.layer});
                            return error.UnsupportedFormat;
                        }
                        if (nl.hasExperts() and !pipelines.sioq.canUseL0Fused(nl) and !nl.usesMixedBank()) {
                            const w1 = nl.w1_experts.?;
                            const is_trellis = (w1.tier == .trellis_ring128 or w1.tier == .trellis_open_seg);
                            if (!is_trellis) {
                                std.log.err("dsv41 metal: layer {d} uses unsupported SIOQ expert tier {s} on Metal 3.2 GPU", .{ lyr.layer, @tagName(w1.tier) });
                                return error.UnsupportedFormat;
                            }
                        }
                    }
                }
            }
            if (nx.prefill_a8) try b.w.prepareA8(b.device, b.queue, nx);
        }
        if (ps) |x| try fits(b.device, c, x, o.slots);
        const np_ptr: ?*const sioq_weights.Pack = if (b.w.sioq_pack) |*np| np else null;
        if (use_dfly) {
            if (b.p.sioq) |*nx| if (!nx.has_nax) {
                std.log.err("dsv41 metal: DFly2 drafter requires Apple M5+ NAX (use DSpark MTP on M1-M4)", .{});
                return error.UnsupportedFormat;
            };
            b.dfly = try dfly2.Weights.load(a, io, b.device, &pack, c, drafter_path.?);
        } else if (o.drafts and c.mtp_layers > 0) {
            if (drafter_path) |dp| {
                if (std.mem.endsWith(u8, dp, ".gguf")) {
                    b.ds = try dspark_gguf.load(a, io, b.device, &pack, c, dp);
                } else {
                    const sub_gguf = try std.fs.path.join(a, &.{ dp, "DeepSeek-V4.1-Flash-DSpark.gguf" });
                    defer a.free(sub_gguf);
                    b.ds = try dspark_gguf.load(a, io, b.device, &pack, c, sub_gguf);
                }
            } else {
                b.ds = try dspark.loadWeightsWithSioq(a, io, b.device, &pack, c, np_ptr);
            }
        }
        errdefer if (b.ds) |*w| w.deinit();
        errdefer if (b.dfly) |*w| w.deinit();
        try b.loadVision(io, dir, &pack, o);
        errdefer b.closeVision();
        b.tables = try rope.Tables.init(b.device, c, limit);
        errdefer b.tables.deinit();
        b.s = try scratch.Scratch.init(b.device, c, limit);
        errdefer b.s.deinit();
        const lookup = try b.engram(io, dir, o);
        errdefer b.closeEngram();
        const r = b.w.report();
        var seat_buf: [256]u8 = undefined;
        const seats = pool.seatWords(&seat_buf, o.slots, limit, ps, pool_bufs.bytesPerBlock(c));
        const draft_tag: []const u8 = if (b.dfly != null) "DFly2 on" else if (b.ds != null) "DSpark on" else "drafts off";
        std.log.info("dsv41 metal: {d} layers, {d} shards ({d} MiB mapped, {d} MiB copied), {s}, {s}", .{ c.layers, r.shards, r.shard_bytes >> 20, r.arena_bytes >> 20, seats, draft_tag });
        const env: target_.Env = .{ .device = b.device, .queue = b.queue, .c = c, .p = &b.p, .tables = &b.tables, .s = &b.s, .model = b.w.view(), .lookup = lookup, .vision = if (b.vw) |*w| .{ .kit = &b.kit.?, .w = w } else null };
        const has_drafter = b.ds != null or b.dfly != null;
        const big_ram: bool = blk_ram: {
            var mem: u64 = 0;
            var len: usize = @sizeOf(u64);
            if (std.c.sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and mem >= (384 * @as(u64, 1024 * 1024 * 1024))) {
                break :blk_ram true;
            }
            break :blk_ram false;
        };
        // R40.2: 16K encoder pass on >=384 GiB hosts (4K attention/dense micro-slabs + 2x fewer MoE DRAM weight passes -> 3,236 @ 17K, 3,343 @ 33K!)
        const default_chunk: u32 = if ((b.w.sioq_pack != null or b.w.tfq5_pack != null or b.w.fitq_pack != null) and big_ram) 16384 else 4096;
        const pf_chunk_raw: u32 = blk: {
            if (std.c.getenv("TF_DSV41_PF_PASS_SIZE") orelse std.c.getenv("TF_DSV41_PF_CHUNK")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| {
                    if (v >= 512) break :blk v;
                } else |_| {}
            }
            break :blk default_chunk;
        };
        const pf_chunk: u32 = @max(512, @min(limit, pf_chunk_raw));
        const pf_slab_raw: u32 = blk_sl: {
            if (std.c.getenv("TF_DSV41_PF_SLAB")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| {
                    if (v >= 512) break :blk_sl v;
                } else |_| {}
            }
            break :blk_sl 8192;
        };
        const pf_slab: u32 = @max(512, @min(pf_chunk, pf_slab_raw));
        const default_seg: u32 = 30;
        const pf_seg: u32 = blk_seg: {
            if (std.c.getenv("TF_DSV41_PF_SEG")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| {
                    if (v <= 90) break :blk_seg v;
                } else |_| {}
            }
            break :blk_seg default_seg;
        };
        return serve.Metal.open(a, .{ .env = env, .top = &b.w.top, .dspark = if (b.ds) |*w| w else null, .dfly = if (b.dfly) |*w| w else null, .owner = .{ .ctx = b, .close = close }, .resident = if (b.w.resident) |*wr| wr else null, .images = if (b.vw != null) .{ .io = io, .tokens = o.image_tokens, .count = o.max_images } else null }, .{ .slots = o.slots, .limit = limit, .drafts = o.drafts, .cache_bytes = o.cache_bytes, .prompt = .{ .chunk = pf_chunk, .slab = pf_slab, .seg = pf_seg }, .steps = o.steps, .decode_share = o.decode_share, .default_decode_share = o.default_decode_share, .gpu_chain = try environment.read(bool, "TF_DSV41_MARKOV_GPU", true), .narrow = narrow_block, .round_prof = o.round_prof, .pool = ps, .identity = try identity(a, io, dir, b.device, has_drafter, drafter_path) });
    }

    /// The tower's kernels and weights, and each layer's image routing bias attached to the backbone's layers.
    fn loadVision(b: *Boot, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, o: Options) !void {
        if (!o.vision) return;
        if (!vw.Weights.present(pack)) {
            std.log.err("dsv41 metal: --vision, but {s} has no vision tower (no vision.* tensors)", .{dir});
            return error.NoVisionTower;
        }
        const path = try std.fs.path.join(b.a, &.{ dir, "config.json" });
        defer b.a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, b.a, .limited(1 << 24));
        defer b.a.free(text);
        const cfg = (try vision.Config.parse(b.a, text, b.c.hidden)) orelse vision.Config{ .out_dim = b.c.hidden };
        b.kit = try vision.Kit.load(b.device);
        errdefer b.closeVision();
        b.vw = try vw.Weights.load(b.a, io, b.device, pack, cfg, b.c.layers, b.c.experts);
        for (b.w.layers, b.vw.?.bias_vl) |*l, r| l.gate_bvl = r;
        std.log.info("dsv41 metal: vision tower on ({d} blocks of {d}, patches of {d}, up to {d} tokens an image)", .{ cfg.layers, cfg.dim, cfg.patch, cfg.max_tokens });
    }

    fn closeVision(b: *Boot) void {
        if (b.vw) |*w| w.deinit();
        if (b.kit) |*k| k.deinit();
        b.vw = null;
        b.kit = null;
    }

    /// TF_DSV41_DSPARK_BLOCK's passes: `wide` after a window of the checkpoint's block, else `narrow` (0: all wide).
    pub fn blocksOf(checkpoint: u32) !struct { wide: u32, narrow: u32 } {
        const n = try environment.read(u32, "TF_DSV41_DSPARK_BLOCK", default_block);
        if (n >= pipelines.max_rows) return error.DsparkBlock;
        if (n == 0 or n == checkpoint) return .{ .wide = checkpoint, .narrow = 0 };
        return if (n > checkpoint) .{ .wide = n, .narrow = checkpoint } else .{ .wide = n, .narrow = 0 };
    }

    /// What a stored cost table is specific to: the chip, the config, the weight index and which drafter is loaded.
    fn identity(a: Allocator, io: std.Io, dir: []const u8, device: mtl.Device, drafts: bool, drafter_path: ?[]const u8) !u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.span(device.name()));
        h.update(&.{@intFromBool(drafts)});
        h.update("r21-clean");
        if (drafter_path) |dp| h.update(dp);
        for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |name| {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch continue;
            defer a.free(bytes);
            h.update(bytes);
        }
        return h.final() | 1;
    }

    /// The pool and the slots' own rings beside what the weights hold, against the GPU's working set; refused by name.
    fn fits(device: mtl.Device, c: *const Config, s: pool.Setting, slots: u32) !void {
        const seat = 2 * @as(u64, kv.windowSlots(c)) * c.head_dim * 2 * c.layers + kv.tapBytes(c);
        const need = @as(u64, s.blocks) * pool_bufs.bytesPerBlock(c) + slots * seat;
        var buf: [320]u8 = undefined;
        if (pool.tooLarge(&buf, s.tokens, need, device.allocated(), device.maxWorkingSet())) |why| {
            std.log.err("dsv41 metal: {s}", .{why});
            return error.PoolTooLarge;
        }
    }

    fn readConfig(a: Allocator, io: std.Io, dir: []const u8, small: bool) !Config {
        if (!small) return Config.read(a, io, dir);
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
        defer a.free(bytes);
        return Config.parseShapes(a, bytes);
    }

    /// The Engram hashes (the canonical token map) and the packed row shards; null without Engram layers.
    fn engram(b: *Boot, io: std.Io, dir: []const u8, o: Options) !?forward.Lookup {
        const c = &b.c;
        if (c.engram_layers.len == 0) return null;
        const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS")) orelse dir;
        const path = try std.fs.path.join(b.a, &.{ assets, token_map });
        defer b.a.free(path);
        b.map_bytes = std.Io.Dir.cwd().readFileAllocOptions(io, path, b.a, .limited(1 << 26), .@"4", null) catch |e| {
            std.log.err("dsv41 metal: the Engram token map {s} ({t}): put it beside the checkpoint or under TF_DSV41_ASSETS", .{ path, e });
            return error.EngramTokenMap;
        };
        errdefer b.a.free(b.map_bytes);
        b.eng = try eh.Host.load(b.map_bytes, c.engram_heads, c.engram_pad, c.engram_vocab, &b.lbuf);
        // SIOQ v5 tANS Engram: RAM-resident (512 GiB L0) or QD=8 NVMe F_NOCACHE (256 GiB P1)
        if (b.w.sioq_pack) |*np| {
            if (np.hasEngramTans(b.eng.layer_ids)) {
                b.sioq_engram_src = try sioq_engram.TansEngramSource.openFromContainer(
                    b.a,
                    &np.container,
                    np.dir,
                    b.eng.layer_ids,
                    np.plan.engram_mode,
                    np.plan.nvme_qd,
                );
                std.log.info("dsv41 metal: SIOQ v0.5 tANS Engram ({s}, QD={d})", .{ @tagName(np.plan.engram_mode), np.plan.nvme_qd });
                return .{ .a = b.a, .host = &b.eng, .source = b.sioq_engram_src.?.source(), .stats = &b.sioq_engram_src.?.stats };
            }
        }
        const rows_dir = try b.rowsDir(dir, o);
        defer b.a.free(rows_dir);
        // a boot that serves Engram layers proves the tables match the release: the manifest, headers, sampled rows
        const full = try environment.read(u32, "TF_DSV41_ENGRAM_VERIFY", 0) == 1;
        const em = host.engram_manifest;
        const ck = em.check(b.a, io, dir, rows_dir, full) catch |e| {
            switch (e) {
                error.EngramManifestMissing => std.log.err("dsv41 metal: no {s} beside the Engram tables {s}: run tf-dsv41-engram-pack pack", .{ em.filename, rows_dir }),
                error.EngramManifestBad => std.log.err("dsv41 metal: the Engram manifest {s}/{s} is missing or unreadable", .{ rows_dir, em.filename }),
                error.EngramSourceMismatch => std.log.err("dsv41 metal: the release no longer matches the Engram tables in {s}: the shards moved or changed", .{rows_dir}),
                error.EngramShardCorrupt => std.log.err("dsv41 metal: an Engram table in {s} is corrupt or does not match its manifest", .{rows_dir}),
                error.EngramSampleMismatch => std.log.err("dsv41 metal: an Engram table in {s} differs from the release shards on a sampled row", .{rows_dir}),
                else => std.log.err("dsv41 metal: the Engram tables in {s} cannot be verified ({s})", .{ rows_dir, @errorName(e) }),
            }
            return e;
        };
        std.log.info("dsv41 metal: Engram tables checked against the release ({d} sampled rows{s})", .{ ck.samples, if (full) " and every byte" else "" });
        const cap = try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", 4194304);
        b.rows = try er.Rows.open(b.a, rows_dir, 0, 1, b.eng.layer_ids, cap);
        std.log.info("dsv41 metal: Engram rows from {s} ({d} records a layer cached)", .{ rows_dir, cap });
        return .{ .a = b.a, .host = &b.eng, .source = b.rows.?.source(), .stats = &b.rows.?.stats };
    }

    /// The row shards' folder: the option, TF_DSV41_ENGRAM_DIR, else engram_table_dir (relative to the checkpoint).
    fn rowsDir(b: *Boot, dir: []const u8, o: Options) ![]u8 {
        if (o.engram_dir) |d| return b.a.dupe(u8, d);
        if (try environment.path("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"))) |v| return b.a.dupe(u8, v);
        const t = b.c.engram_table_dir.items();
        if (t.len == 0) return error.EngramRowsUnset;
        if (std.fs.path.isAbsolute(t)) return b.a.dupe(u8, t);
        return std.fs.path.join(b.a, &.{ dir, t });
    }

    fn closeEngram(b: *Boot) void {
        if (b.sioq_engram_src) |s| s.close();
        b.sioq_engram_src = null;
        if (b.rows) |r| r.close();
        b.rows = null;
        if (b.map_bytes.len > 0) b.a.free(b.map_bytes);
        b.map_bytes = &.{};
    }

    fn close(ctx: *anyopaque) void {
        const b: *Boot = @ptrCast(@alignCast(ctx));
        b.closeEngram();
        b.s.deinit();
        b.tables.deinit();
        if (b.dfly) |*w| w.deinit();
        if (b.ds) |*w| w.deinit();
        b.closeVision();
        b.w.deinit();
        b.p.deinit();
        round_prof.forget();
        b.queue.deinit();
        b.device.deinit();
        b.a.destroy(b);
    }
};
