//! DeepSeek V4.1 CSA2 attention on Metal: pipelines and the launch encoders, wired into no forward.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const head_dim = 512;
pub const window = 128;
pub const max_selected = 512;
pub const rope_dims = 64;
/// Heads a simdgroup carries (decode, prompt), and the groups of the two launch shapes.
pub const heads_per_sg = 1;
pub const prompt_heads_per_sg = 2;
pub const chunks = 5;
pub const prompt_rows = 2;
pub const prompt_head_groups = 4;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };

/// One row's launch record: `wbase` -1 reads the window as a ring of 128 slots; decode's RoPE row is pos + rope.
pub const Meta = extern struct { pos: i32, wofs: i32, wbase: i32, cofs: i32, ncomp: i32, rope: i32 = 0, pad: [2]i32 = .{ 0, 0 } };

pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };

const Args = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
const dec_names = [_][:0]const u8{ "tf_dsv41_attn_dec_f32", "tf_dsv41_attn_dec_bf16" };
const pf_names = [_][:0]const u8{ "tf_dsv41_attn_dec_pf_f32", "tf_dsv41_attn_dec_pf_bf16" };
/// Decode launches of at most this many rows load each step's keys a step ahead (the same math, so the same bits).
pub const prefetch_rows = 64;
const pre_names = [_][:0]const u8{ "tf_dsv41_attn_pre_f32", "tf_dsv41_attn_pre_bf16" };
const seg_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_bf16", "tf_dsv41_attn_dec_segs_pf_bf16" };
const swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_swa_bf16", "tf_dsv41_attn_dec_swa_pf_bf16" };
const seg_swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_swa_bf16", "tf_dsv41_attn_dec_segs_swa_pf_bf16" };

pub const Pipelines = struct {
    dec: [2]mtl.Pipeline,
    pf: [2]mtl.Pipeline,
    pre: [2]mtl.Pipeline,
    /// bf16 decode rows of several slots (segs.zig's table): without and with the key prefetch
    segs: [2]mtl.Pipeline,
    /// R51.1: 0-ULP 1-SG 0-TG-SRAM SWA-only decode attention (`ratio == 0`)
    swa: [2]mtl.Pipeline,
    segs_swa: [2]mtl.Pipeline,
    /// R55.1: 0-ULP 2-SG short-context (`max_keys <= 128`, 64t, 2.56 KiB SRAM) & HS=2/4 key-sharing (`R >= 4`)
    /// R59.3: 0-ULP 1-SG (`32t`, 0 B TG-SRAM, 0 barriers) compressed-KV decode attention!
    dec_1sg: mtl.Pipeline,
    segs_1sg: mtl.Pipeline,
    dec_2sg: mtl.Pipeline,
    segs_2sg: mtl.Pipeline,
    dec_hs2: mtl.Pipeline,
    segs_hs2: mtl.Pipeline,
    dec_2sg_hs2: mtl.Pipeline,
    segs_2sg_hs2: mtl.Pipeline,
    swa_hs2: mtl.Pipeline,
    segs_swa_hs2: mtl.Pipeline,
    swa_hs4: mtl.Pipeline,
    segs_swa_hs4: mtl.Pipeline,
    use_swa_fast: bool,
    use_1sg_fast: bool,
    one_sg_max_keys: u32,
    use_2sg_fast: bool,
    hs2_min_rows: u32,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.csa2_attn);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        for (dec_names, 0..) |name, i| p.dec[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pf_names, 0..) |name, i| p.pf[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pre_names, 0..) |name, i| p.pre[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_names, 0..) |name, i| p.segs[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (swa_names, 0..) |name, i| p.swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_swa_names, 0..) |name, i| p.segs_swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.dec_1sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_1sg_pf_bf16", false);
        p.segs_1sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_1sg_pf_bf16", false);
        p.dec_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_2sg_pf_bf16", false);
        p.segs_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_2sg_pf_bf16", false);
        p.dec_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_hs2_pf_bf16", false);
        p.segs_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_hs2_pf_bf16", false);
        p.dec_2sg_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_2sg_hs2_pf_bf16", false);
        p.segs_2sg_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_2sg_hs2_pf_bf16", false);
        p.swa_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_swa_hs2_pf_bf16", false);
        p.segs_swa_hs2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_swa_hs2_pf_bf16", false);
        p.swa_hs4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_swa_hs4_pf_bf16", false);
        p.segs_swa_hs4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_swa_hs4_pf_bf16", false);
        p.use_swa_fast = if (std.c.getenv("TF_DSV41_ATTN_SWA_FAST")) |v| v[0] != '0' else true;
        p.use_1sg_fast = if (std.c.getenv("TF_DSV41_ATTN_1SG")) |v| v[0] != '0' else false;
        p.one_sg_max_keys = blk_1sg: {
            if (std.c.getenv("TF_DSV41_ATTN_1SG_MAX")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_1sg v else |_| {}
            }
            break :blk_1sg 128;
        };
        p.use_2sg_fast = if (std.c.getenv("TF_DSV41_ATTN_2SG")) |v| v[0] != '0' else true;
        p.hs2_min_rows = blk_hs2: {
            if (std.c.getenv("TF_DSV41_ATTN_HS2_MIN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_hs2 v else |_| {}
            }
            break :blk_hs2 0;
        };
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.dec) |x| x.deinit();
        for (p.pf) |x| x.deinit();
        for (p.pre) |x| x.deinit();
        for (p.segs) |x| x.deinit();
        for (p.swa) |x| x.deinit();
        for (p.segs_swa) |x| x.deinit();
        p.dec_1sg.deinit();
        p.segs_1sg.deinit();
        p.dec_2sg.deinit();
        p.segs_2sg.deinit();
        p.dec_hs2.deinit();
        p.segs_hs2.deinit();
        p.dec_2sg_hs2.deinit();
        p.segs_2sg_hs2.deinit();
        p.swa_hs2.deinit();
        p.segs_swa_hs2.deinit();
        p.swa_hs4.deinit();
        p.segs_swa_hs4.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.heads == 0 or c.heads % heads_per_sg != 0) return error.BadAttnShape;
}

/// The softmax scale, head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Q [rows][heads][512] bf16 (RoPE'd), W and C bf16 rows, I [rows][512] selected, M Meta, SK sinks, CS [pos][64] fp32.
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

fn bind(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale() }, 8);
}

/// Decode rows: any positions and windows, ring or linear; a threadgroup is one row by 2 heads, a simdgroup a chunk.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    return encodeDecodeAs(p, e, b, c, c.rows <= prefetch_rows);
}

/// `encodeDecode` with the key prefetch chosen by the caller.
pub fn encodeDecodeAs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, prefetch: bool) !void {
    try check(c);
    e.setPipeline((if (prefetch) p.pf else p.dec)[@backingInt(c.out)]);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// R51.1 / R55.1: 0-ULP SWA-only single-SG decode attention (`ratio == 0` or `max_keys == 0`), with HS=2 key sharing at `R >= hs2_min_rows`.
pub fn encodeDecodeSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    const prefetch = c.rows <= prefetch_rows;
    if (p.use_swa_fast and c.out == .bf16) {
        if (prefetch and p.hs2_min_rows > 0 and c.rows >= p.hs2_min_rows and c.heads % 2 == 0) {
            e.setPipeline(p.swa_hs2);
            bind(e, b, c);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 2, 1), mtl.Size.of(32, 1, 1));
            return;
        }
        e.setPipeline(p.swa[@intFromBool(prefetch)]);
        bind(e, b, c);
        e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
        return;
    }
    return encodeDecodeAs(p, e, b, c, prefetch);
}

/// R59.3: 0-ULP 1-SG (`32t`, 0 B TG-SRAM, 0 barriers) compressed-KV decode attention (used by DSpark stages & short/batched contexts).
pub fn encodeDecode1Sg(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    const prefetch = c.rows <= prefetch_rows;
    if (p.use_1sg_fast and c.out == .bf16 and prefetch) {
        e.setPipeline(p.dec_1sg);
        bind(e, b, c);
        e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
        return;
    }
    return encodeDecodeAs(p, e, b, c, prefetch);
}

/// R55.1 / R59.3: 0-ULP compressed-KV decode attention selecting 1-SG (`max_keys == 0` SWA or `max_keys <= one_sg_max_keys`), 2-SG (`max_keys <= 128`), or 5-SG.
pub fn encodeDecodeComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    try check(c);
    const prefetch = c.rows <= prefetch_rows;
    if (c.out == .bf16 and prefetch) {
        if (max_keys == 0 and p.use_swa_fast) return encodeDecodeSwa(p, e, b, c);
        if (p.use_1sg_fast and max_keys <= p.one_sg_max_keys) {
            e.setPipeline(p.dec_1sg);
            bind(e, b, c);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
            return;
        }
        const use_hs2 = p.hs2_min_rows > 0 and c.rows >= p.hs2_min_rows and c.heads % 2 == 0;
        if (max_keys <= 128 and p.use_2sg_fast) {
            if (use_hs2) {
                e.setPipeline(p.dec_2sg_hs2);
                bind(e, b, c);
                e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 2, 1), mtl.Size.of(64, 1, 1));
                return;
            }
            e.setPipeline(p.dec_2sg);
            bind(e, b, c);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        if (use_hs2) {
            e.setPipeline(p.dec_hs2);
            bind(e, b, c);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 2, 1), mtl.Size.of(32 * chunks, 1, 1));
            return;
        }
    }
    return encodeDecodeAs(p, e, b, c, prefetch);
}

/// Decode rows of several slots, bf16 out: row r over its slot's window and compressed rows (`segs`, `slots` [rows]).
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// R51.1 / R55.1: 0-ULP SWA-only multi-slot single-SG decode attention, with HS=2 key sharing at `R >= hs2_min_rows`.
pub fn encodeDecodeSegsSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    if (p.use_swa_fast) {
        if (prefetch and p.hs2_min_rows > 0 and c.rows >= p.hs2_min_rows and c.heads % 2 == 0) {
            e.setPipeline(p.segs_swa_hs2);
            bind(e, b, c);
            e.setBuffer(segs.buf, segs.off, 9);
            e.setBuffer(slots.buf, slots.off, 10);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 2, 1), mtl.Size.of(32, 1, 1));
            return;
        }
        e.setPipeline(p.segs_swa[@intFromBool(prefetch)]);
        bind(e, b, c);
        e.setBuffer(segs.buf, segs.off, 9);
        e.setBuffer(slots.buf, slots.off, 10);
        e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
        return;
    }
    return encodeDecodeSegs(p, e, b, segs, slots, c, prefetch);
}

/// R55.1: 0-ULP multi-slot compressed-KV decode attention selecting 1-SG / 2-SG / 5-SG + HS=2 key sharing.
pub fn encodeDecodeSegsComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool, max_keys: u32) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    if (prefetch) {
        if (max_keys == 0 and p.use_swa_fast) return encodeDecodeSegsSwa(p, e, b, segs, slots, c, prefetch);
        if (p.use_1sg_fast and max_keys <= p.one_sg_max_keys) {
            e.setPipeline(p.segs_1sg);
            bind(e, b, c);
            e.setBuffer(segs.buf, segs.off, 9);
            e.setBuffer(slots.buf, slots.off, 10);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
            return;
        }
        const use_hs2 = p.hs2_min_rows > 0 and c.rows >= p.hs2_min_rows and c.heads % 2 == 0;
        if (max_keys <= 128 and p.use_2sg_fast) {
            e.setPipeline(if (use_hs2) p.segs_2sg_hs2 else p.segs_2sg);
            bind(e, b, c);
            e.setBuffer(segs.buf, segs.off, 9);
            e.setBuffer(slots.buf, slots.off, 10);
            e.dispatchGroups(mtl.Size.of(c.rows, if (use_hs2) c.heads / 2 else c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        if (use_hs2) {
            e.setPipeline(p.segs_hs2);
            bind(e, b, c);
            e.setBuffer(segs.buf, segs.off, 9);
            e.setBuffer(slots.buf, slots.off, 10);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 2, 1), mtl.Size.of(32 * chunks, 1, 1));
            return;
        }
    }
    return encodeDecodeSegs(p, e, b, segs, slots, c, prefetch);
}

/// Prompt rows: consecutive positions of one stream over a linear window buffer (`wbase` >= 0); bits equal decode's.
pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    e.setPipeline(p.pre[@backingInt(c.out)]);
    bind(e, b, c);
    const per = prompt_heads_per_sg * prompt_head_groups;
    e.dispatchGroups(mtl.Size.of((c.rows + prompt_rows - 1) / prompt_rows, (c.heads + per - 1) / per, 1), mtl.Size.of(32 * prompt_rows * prompt_head_groups, 1, 1));
}
