//! Loader for standalone GGUF v3 DSpark drafter checkpoints (e.g. `JigSawPT/DeepSeek-V4.1-Flash-DSpark-GGUF`).
//! Unpacks GGUF `F32` (0), `Q8_0` (8), `BF16` (30), and `MXFP4` (39) tensors directly into a standard
//! `dspark_weights.Weights` instance backed by native Metal 4.1 L0 FP8 (`32x32` E4M3+UE8M0) and row-major
//! `MXFP4+UE8M0` buffers (`flag_row_major_fp4 | flag_raw_ue8m0`), sharing `lm_head` from the target pack.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const fmt = @import("sioq_format");
const weights = @import("weights.zig");
const dspark_weights = @import("dspark_weights.zig");
const dspark_head = @import("dspark_head.zig");
const sioq_weights = @import("sioq_weights.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;
const Ref = weights.Ref;

const c_io = struct {
    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
    extern "c" fn munmap(addr: ?*anyopaque, len: usize) c_int;
};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_MXFP4: u32 = 39;

const TensorEntry = struct {
    dims: [4]u64 = .{ 1, 1, 1, 1 },
    n_dims: u32 = 0,
    ttype: u32 = 0,
    offset: u64 = 0,
};

const GgufMap = struct {
    bytes: []const u8,
    fd: c_int,
    data_start: usize,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,

    fn open(a: std.mem.Allocator, path: []const u8) !GgufMap {
        const path_z = try a.allocSentinel(u8, path.len, 0);
        defer a.free(path_z);
        @memcpy(path_z, path);
        const fd = c_io.open(path_z.ptr, 0);
        if (fd < 0) return error.CannotOpenGguf;
        errdefer _ = c_io.close(fd);
        const sz = c_io.lseek(fd, 0, 2);
        if (sz < 32) return error.BadGgufHeader;
        const len: usize = @intCast(sz);
        const ptr = c_io.mmap(null, len, 1, 2, fd, 0) orelse return error.CannotMapGguf;
        if (@intFromPtr(ptr) == std.math.maxInt(usize)) return error.CannotMapGguf;
        errdefer _ = c_io.munmap(ptr, len);
        const bytes = @as([*]const u8, @ptrCast(ptr))[0..len];

        if (!std.mem.eql(u8, bytes[0..4], "GGUF")) return error.BadGgufMagic;
        const ver = std.mem.readInt(u32, bytes[4..8], .little);
        if (ver < 2 or ver > 3) return error.UnsupportedGgufVersion;
        const n_tensors = std.mem.readInt(u64, bytes[8..16], .little);
        const n_kv = std.mem.readInt(u64, bytes[16..24], .little);

        var pos: usize = 24;
        var align_bytes: usize = 32;

        for (0..n_kv) |_| {
            const key = try readStr(bytes, &pos);
            const vtype = try readU32(bytes, &pos);
            if (std.mem.eql(u8, key, "general.alignment") and vtype == 4) {
                align_bytes = @max(1, @as(usize, try readU32(bytes, &pos)));
            } else {
                try skipVal(bytes, &pos, vtype);
            }
        }

        var map: std.StringHashMapUnmanaged(TensorEntry) = .empty;
        errdefer map.deinit(a);
        try map.ensureTotalCapacity(a, @intCast(n_tensors));

        for (0..n_tensors) |_| {
            const name = try readStr(bytes, &pos);
            const nd = try readU32(bytes, &pos);
            if (nd == 0 or nd > 4) return error.BadGgufTensorRank;
            var ent: TensorEntry = .{ .n_dims = nd };
            for (0..nd) |di| ent.dims[di] = try readU64(bytes, &pos);
            ent.ttype = try readU32(bytes, &pos);
            ent.offset = try readU64(bytes, &pos);
            map.putAssumeCapacity(name, ent);
        }

        const data_start = std.mem.alignForward(usize, pos, align_bytes);
        if (data_start > len) return error.BadGgufHeader;
        return .{ .bytes = bytes, .fd = fd, .data_start = data_start, .tensors = map };
    }

    fn deinit(g: *GgufMap, a: std.mem.Allocator) void {
        g.tensors.deinit(a);
        _ = c_io.munmap(@ptrCast(@constCast(g.bytes.ptr)), g.bytes.len);
        _ = c_io.close(g.fd);
    }

    fn need(g: *const GgufMap, name: []const u8) !struct { ent: TensorEntry, data: []const u8 } {
        const ent = g.tensors.get(name) orelse {
            std.log.err("dsv41 dspark_gguf: missing tensor '{s}'", .{name});
            return error.MissingGgufTensor;
        };
        const elems: usize = @intCast(ent.dims[0] * ent.dims[1] * ent.dims[2] * ent.dims[3]);
        const nbytes: usize = switch (ent.ttype) {
            GGML_TYPE_F32 => elems * 4,
            GGML_TYPE_BF16 => elems * 2,
            GGML_TYPE_Q8_0 => (elems / 32) * 34,
            GGML_TYPE_MXFP4 => (elems / 32) * 17,
            else => return error.UnsupportedGgufDtype,
        };
        const start = g.data_start + @as(usize, @intCast(ent.offset));
        if (start + nbytes > g.bytes.len) return error.TruncatedGgufTensor;
        return .{ .ent = ent, .data = g.bytes[start .. start + nbytes] };
    }
};

fn readU32(b: []const u8, pos: *usize) !u32 {
    if (pos.* + 4 > b.len) return error.BadGgufHeader;
    const v = std.mem.readInt(u32, b[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

fn readU64(b: []const u8, pos: *usize) !u64 {
    if (pos.* + 8 > b.len) return error.BadGgufHeader;
    const v = std.mem.readInt(u64, b[pos.*..][0..8], .little);
    pos.* += 8;
    return v;
}

fn readStr(b: []const u8, pos: *usize) ![]const u8 {
    const n: usize = @intCast(try readU64(b, pos));
    if (pos.* + n > b.len) return error.BadGgufHeader;
    const s = b[pos.* .. pos.* + n];
    pos.* += n;
    return s;
}

fn skipVal(b: []const u8, pos: *usize, vt: u32) !void {
    const fixed: ?usize = switch (vt) {
        0, 1, 7 => 1,
        2, 3 => 2,
        4, 5, 6 => 4,
        10, 11, 12 => 8,
        else => null,
    };
    if (fixed) |sz| {
        if (pos.* + sz > b.len) return error.BadGgufHeader;
        pos.* += sz;
        return;
    }
    if (vt == 8) {
        _ = try readStr(b, pos);
        return;
    }
    if (vt == 9) {
        const at = try readU32(b, pos);
        const an: usize = @intCast(try readU64(b, pos));
        const elem_fixed: ?usize = switch (at) {
            0, 1, 7 => 1,
            2, 3 => 2,
            4, 5, 6 => 4,
            10, 11, 12 => 8,
            else => null,
        };
        if (elem_fixed) |esz| {
            if (pos.* + esz * an > b.len) return error.BadGgufHeader;
            pos.* += esz * an;
        } else {
            for (0..an) |_| try skipVal(b, pos, at);
        }
        return;
    }
    return error.UnsupportedGgufKvType;
}

fn scaleExp(amax: f32) i32 {
    if (!(amax > 0) or !std.math.isFinite(amax)) return 0;
    var e: i32 = @intFromFloat(@ceil(std.math.log2(amax / 448.0)));
    while (e < 120 and amax > std.math.ldexp(@as(f32, 448), e)) e += 1;
    while (e > -126 and amax <= std.math.ldexp(@as(f32, 448), e - 1)) e -= 1;
    return std.math.clamp(e, -126, 120);
}

fn q8BlockRowsToFp8(q8: []const u8, k: usize, codes: []u8, scales: []u8, first_br: usize, last_br: usize) void {
    const blocks_per_row = k / 32;
    for (first_br..last_br) |br| {
        for (0..blocks_per_row) |bc| {
            var vals: [32][32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |r| {
                const row_idx = br * 32 + r;
                const blk_off = (row_idx * blocks_per_row + bc) * 34;
                const d_bits = std.mem.readInt(u16, q8[blk_off..][0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                const qs = q8[blk_off + 2 ..][0..32];
                for (0..32) |j| {
                    const q_i8: i8 = @bitCast(qs[j]);
                    const v = d * @as(f32, @floatFromInt(q_i8));
                    vals[r][j] = v;
                    amax = @max(amax, @abs(v));
                }
            }
            const e = scaleExp(amax);
            scales[br * blocks_per_row + bc] = @intCast(e + 127);
            for (0..32) |r| {
                const dst_row = (br * 32 + r) * k + bc * 32;
                for (0..32) |j| {
                    codes[dst_row + j] = dspark_head.e4m3(std.math.ldexp(vals[r][j], -e));
                }
            }
        }
    }
}

/// Convert a GGUF `Q8_0` matrix (`dims=[k, n]`) into 32x32-block `FP8 E4M3 + UE8M0` in `arena`.
fn unpackQ8ToFp8(arena_bytes: []u8, arena_buf: mtl.Buffer, cur_off: *usize, q8: []const u8, k: u32, n: u32) weights.Fp8 {
    const kk: usize = k;
    const nn: usize = n;
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const w_len = nn * kk;
    const s_off = std.mem.alignForward(usize, w_off + w_len, 256);
    const s_len = (nn / 32) * (kk / 32);
    cur_off.* = s_off + s_len;

    const codes = arena_bytes[w_off .. w_off + w_len];
    const scales = arena_bytes[s_off .. s_off + s_len];
    const total_br = nn / 32;
    const max_workers: usize = 16;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, total_br / 8));
    const per = (total_br + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |wi| {
        const b0 = @min(total_br, wi * per);
        const b1 = @min(total_br, (wi + 1) * per);
        if (b0 < b1) threads[wi] = std.Thread.spawn(.{}, q8BlockRowsToFp8, .{ q8, kk, codes, scales, b0, b1 }) catch null;
    }
    q8BlockRowsToFp8(q8, kk, codes, scales, 0, @min(total_br, per));
    for (1..workers) |wi| {
        const b0 = @min(total_br, wi * per);
        const b1 = @min(total_br, (wi + 1) * per);
        if (threads[wi]) |t| t.join() else if (b0 < b1) q8BlockRowsToFp8(q8, kk, codes, scales, b0, b1);
    }

    return .{
        .w = .{ .buf = arena_buf, .off = w_off },
        .s = .{ .buf = arena_buf, .off = s_off },
        .k = k,
        .n = n,
    };
}

fn mxfp4Worker(src: []const u8, w_out: []u8, sc_out: []u8, first_blk: usize, last_blk: usize) void {
    for (first_blk..last_blk) |bi| {
        const sb = src[bi * 17 ..][0..17];
        sc_out[bi] = sb[0];
        const qs = sb[1..17];
        const dw = w_out[bi * 16 ..][0..16];
        inline for (0..8) |b| {
            dw[b] = (qs[2 * b] & 0x0F) | ((qs[2 * b + 1] & 0x0F) << 4);
            dw[8 + b] = (qs[2 * b] >> 4) | (qs[2 * b + 1] & 0xF0);
        }
    }
}

/// Repack a GGUF `GGML_TYPE_MXFP4` (`dims=[k, n, experts]`) tensor into row-major OCP MXFP4 + raw UE8M0 `sioq_weights.TensorView`.
fn unpackMxfp4Experts(arena_bytes: []u8, arena_buf: mtl.Buffer, cur_off: *usize, src: []const u8, k: u32, n: u32, num_exp: u32) sioq_weights.TensorView {
    const total_blocks = (@as(usize, num_exp) * n * k) / 32;
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const w_len = total_blocks * 16;
    const s_off = std.mem.alignForward(usize, w_off + w_len, 256);
    const s_len = total_blocks;
    cur_off.* = s_off + s_len;

    const w_out = arena_bytes[w_off .. w_off + w_len];
    const sc_out = arena_bytes[s_off .. s_off + s_len];
    const max_workers: usize = 16;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1);
    const per = (total_blocks + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |wi| {
        const b0 = @min(total_blocks, wi * per);
        const b1 = @min(total_blocks, (wi + 1) * per);
        if (b0 < b1) threads[wi] = std.Thread.spawn(.{}, mxfp4Worker, .{ src, w_out, sc_out, b0, b1 }) catch null;
    }
    mxfp4Worker(src, w_out, sc_out, 0, @min(total_blocks, per));
    for (1..workers) |wi| {
        const b0 = @min(total_blocks, wi * per);
        const b1 = @min(total_blocks, (wi + 1) * per);
        if (threads[wi]) |t| t.join() else if (b0 < b1) mxfp4Worker(src, w_out, sc_out, b0, b1);
    }

    return .{
        .data = .{ .buf = arena_buf, .off = w_off },
        .scales = .{ .buf = arena_buf, .off = s_off },
        .tier = .native_mxfp4,
        .rate_q4 = 16,
        .rows = n,
        .cols = k,
        .num_experts = num_exp,
        .stride_expert = (n * k) / 2,
        .flags = sioq_weights.flag_row_major_fp4 | sioq_weights.flag_raw_ue8m0,
        .data_offset = w_off,
        .data_bytes = w_len,
        .scale_offset = s_off,
        .scale_bytes = s_len,
        .scale_mode = .ue8m0_raw,
    };
}

fn copyRaw(arena_bytes: []u8, arena_buf: mtl.Buffer, cur_off: *usize, src: []const u8) Ref {
    const off = std.mem.alignForward(usize, cur_off.*, 256);
    @memcpy(arena_bytes[off .. off + src.len], src);
    cur_off.* = off + src.len;
    return .{ .buf = arena_buf, .off = off };
}

fn reserveFp8Size(cur_off: *usize, k: u32, n: u32) void {
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const s_off = std.mem.alignForward(usize, w_off + @as(usize, n) * k, 256);
    cur_off.* = s_off + (@as(usize, n) / 32) * (k / 32);
}

fn reserveMxfp4Size(cur_off: *usize, k: u32, n: u32, num_exp: u32) void {
    const total_blocks = (@as(usize, num_exp) * n * k) / 32;
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const s_off = std.mem.alignForward(usize, w_off + total_blocks * 16, 256);
    cur_off.* = s_off + total_blocks;
}

fn reserveRawSize(cur_off: *usize, nbytes: usize) void {
    const off = std.mem.alignForward(usize, cur_off.*, 256);
    cur_off.* = off + nbytes;
}

pub fn load(
    a: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    pack: *const Pack,
    c: *const Config,
    gguf_path: []const u8,
) !dspark_weights.Weights {
    if (c.mtp_layers == 0 or c.dspark_targets.len == 0) return error.NoDspark;
    const t0 = mtl.clock.seconds();

    var gm = try GgufMap.open(a, gguf_path);
    defer gm.deinit(a);

    var w: dspark_weights.Weights = undefined;
    w.a = a;
    w.stages = try a.alloc(weights.Layer, c.mtp_layers);
    errdefer a.free(w.stages);
    var made: usize = 0;
    errdefer for (w.stages[0..made]) |*s| s.deinit();

    const per_group_k = c.heads / c.o_groups * c.head_dim;
    const num_exp = c.dspark_experts;

    for (w.stages, 0..) |*st, si| {
        var nb: [96]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&nb, "blk.{d}", .{si});
        var name_buf: [128]u8 = undefined;
        const T = struct {
            fn get(g: *const GgufMap, b: *[128]u8, p: []const u8, suf: []const u8) ![]const u8 {
                const full = try std.fmt.bufPrint(b, "{s}.{s}", .{ p, suf });
                return (try g.need(full)).data;
            }
        };

        const d_attn_norm = try T.get(&gm, &name_buf, pfx, "attn_norm.weight");
        const d_ffn_norm = try T.get(&gm, &name_buf, pfx, "ffn_norm.weight");
        const d_q_norm = try T.get(&gm, &name_buf, pfx, "attn_q_a_norm.weight");
        const d_kv_norm = try T.get(&gm, &name_buf, pfx, "attn_kv_a_norm.weight");
        const d_sink = try T.get(&gm, &name_buf, pfx, "attn_sinks.weight");
        const d_hc_af = try T.get(&gm, &name_buf, pfx, "hc_attn_fn.weight");
        const d_hc_as = try T.get(&gm, &name_buf, pfx, "hc_attn_scale.weight");
        const d_hc_ab = try T.get(&gm, &name_buf, pfx, "hc_attn_base.weight");
        const d_hc_ff = try T.get(&gm, &name_buf, pfx, "hc_ffn_fn.weight");
        const d_hc_fs = try T.get(&gm, &name_buf, pfx, "hc_ffn_scale.weight");
        const d_hc_fb = try T.get(&gm, &name_buf, pfx, "hc_ffn_base.weight");
        const d_gate_w = try T.get(&gm, &name_buf, pfx, "ffn_gate_inp.weight");
        const d_gate_b = try T.get(&gm, &name_buf, pfx, "exp_probs_b.bias");

        const q_wq_a = try T.get(&gm, &name_buf, pfx, "attn_q_a.weight");
        const q_wkv = try T.get(&gm, &name_buf, pfx, "attn_kv.weight");
        const q_wq_b = try T.get(&gm, &name_buf, pfx, "attn_q_b.weight");
        const q_wo_a = try T.get(&gm, &name_buf, pfx, "attn_output_a.weight");
        const q_wo_b = try T.get(&gm, &name_buf, pfx, "attn_output_b.weight");
        const q_sh1 = try T.get(&gm, &name_buf, pfx, "ffn_gate_shexp.weight");
        const q_sh2 = try T.get(&gm, &name_buf, pfx, "ffn_down_shexp.weight");
        const q_sh3 = try T.get(&gm, &name_buf, pfx, "ffn_up_shexp.weight");

        const mx_w1 = try T.get(&gm, &name_buf, pfx, "ffn_gate_exps.weight");
        const mx_w2 = try T.get(&gm, &name_buf, pfx, "ffn_down_exps.weight");
        const mx_w3 = try T.get(&gm, &name_buf, pfx, "ffn_up_exps.weight");

        var cap: usize = 0;
        for ([_][]const u8{ d_attn_norm, d_ffn_norm, d_q_norm, d_kv_norm, d_sink, d_hc_af, d_hc_as, d_hc_ab, d_hc_ff, d_hc_fs, d_hc_fb, d_gate_w, d_gate_b }) |s| {
            reserveRawSize(&cap, s.len);
        }
        reserveFp8Size(&cap, c.hidden, c.q_lora);
        reserveFp8Size(&cap, c.hidden, c.head_dim);
        reserveFp8Size(&cap, c.q_lora, c.heads * c.head_dim);
        reserveFp8Size(&cap, per_group_k, c.o_groups * c.o_lora);
        reserveFp8Size(&cap, c.o_groups * c.o_lora, c.hidden);
        reserveFp8Size(&cap, c.hidden, c.expert_width);
        reserveFp8Size(&cap, c.expert_width, c.hidden);
        reserveFp8Size(&cap, c.hidden, c.expert_width);
        reserveMxfp4Size(&cap, c.hidden, c.expert_width, num_exp);
        reserveMxfp4Size(&cap, c.hidden, c.expert_width, num_exp);
        reserveMxfp4Size(&cap, c.expert_width, c.hidden, num_exp);

        const arena = try device.buffer(@max(cap, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        const table = try device.buffer(256, mtl.ResourceOptions.shared);
        errdefer table.deinit();

        const dst = arena.contents()[0..cap];
        var off: usize = 0;

        var lyr: weights.Layer = undefined;
        lyr.arena = arena;
        lyr.table = table;
        lyr.layer = c.layers + @as(u32, @intCast(si));
        lyr.gate_bvl = null;
        lyr.comp_wkv = null;
        lyr.comp_wgate = null;
        lyr.comp_norm = null;
        lyr.ix_wk = null;
        lyr.ix_k_norm = null;
        lyr.ix_wq_b = null;
        lyr.ix_wp = null;
        lyr.engram = null;
        lyr.back[0] = arena;
        lyr.nback = 1;

        lyr.attn_norm = copyRaw(dst, arena, &off, d_attn_norm);
        lyr.ffn_norm = copyRaw(dst, arena, &off, d_ffn_norm);
        lyr.q_norm = copyRaw(dst, arena, &off, d_q_norm);
        lyr.kv_norm = copyRaw(dst, arena, &off, d_kv_norm);
        lyr.sink = copyRaw(dst, arena, &off, d_sink);
        lyr.hc_attn[0] = copyRaw(dst, arena, &off, d_hc_af);
        lyr.hc_attn[1] = copyRaw(dst, arena, &off, d_hc_as);
        lyr.hc_attn[2] = copyRaw(dst, arena, &off, d_hc_ab);
        lyr.hc_ffn[0] = copyRaw(dst, arena, &off, d_hc_ff);
        lyr.hc_ffn[1] = copyRaw(dst, arena, &off, d_hc_fs);
        lyr.hc_ffn[2] = copyRaw(dst, arena, &off, d_hc_fb);
        lyr.gate_w = copyRaw(dst, arena, &off, d_gate_w);
        lyr.gate_b = copyRaw(dst, arena, &off, d_gate_b);

        lyr.wq_a = unpackQ8ToFp8(dst, arena, &off, q_wq_a, c.hidden, c.q_lora);
        lyr.wkv = unpackQ8ToFp8(dst, arena, &off, q_wkv, c.hidden, c.head_dim);
        lyr.wq_b = unpackQ8ToFp8(dst, arena, &off, q_wq_b, c.q_lora, c.heads * c.head_dim);
        lyr.wo_a = unpackQ8ToFp8(dst, arena, &off, q_wo_a, per_group_k, c.o_groups * c.o_lora);
        lyr.wo_b = unpackQ8ToFp8(dst, arena, &off, q_wo_b, c.o_groups * c.o_lora, c.hidden);
        lyr.shared[0] = unpackQ8ToFp8(dst, arena, &off, q_sh1, c.hidden, c.expert_width);
        lyr.shared[1] = unpackQ8ToFp8(dst, arena, &off, q_sh2, c.expert_width, c.hidden);
        lyr.shared[2] = unpackQ8ToFp8(dst, arena, &off, q_sh3, c.hidden, c.expert_width);

        const tv_w1 = unpackMxfp4Experts(dst, arena, &off, mx_w1, c.hidden, c.expert_width, num_exp);
        const tv_w3 = unpackMxfp4Experts(dst, arena, &off, mx_w3, c.hidden, c.expert_width, num_exp);
        const tv_w2 = unpackMxfp4Experts(dst, arena, &off, mx_w2, c.expert_width, c.hidden, num_exp);
        std.debug.assert(off <= cap);

        lyr.sioq = .{
            .layer = lyr.layer,
            .is_mtp = true,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = tv_w1,
            .w3_experts = tv_w3,
            .w2_experts = tv_w2,
        };

        st.* = lyr;
        made = si + 1;
    }

    // Top-level DSpark projection, norms, Markov tables, and confidence head
    const fc_q8 = (try gm.need("fc.weight")).data;
    const mn_f32 = (try gm.need("enc.output_norm.weight")).data;
    const on_f32 = (try gm.need("output_norm.weight")).data;
    const main_k: u32 = @as(u32, @intCast(c.dspark_targets.len)) * c.hidden;

    var top_cap: usize = 0;
    reserveFp8Size(&top_cap, main_k, c.hidden);
    reserveRawSize(&top_cap, mn_f32.len);
    reserveRawSize(&top_cap, on_f32.len);

    const top_arena = try device.buffer(@max(top_cap, 256), mtl.ResourceOptions.shared);
    errdefer top_arena.deinit();
    const top_dst = top_arena.contents()[0..top_cap];
    var top_off: usize = 0;

    w.arena = top_arena;
    w.main_proj = unpackQ8ToFp8(top_dst, top_arena, &top_off, fc_q8, main_k, c.hidden);
    w.main_norm = copyRaw(top_dst, top_arena, &top_off, mn_f32);
    w.norm = copyRaw(top_dst, top_arena, &top_off, on_f32);

    const mw1 = try gm.need("markov_w1.weight");
    const mw2 = try gm.need("markov_w2.weight");
    const m_count: usize = @as(usize, c.vocab) * c.dspark_markov_rank;
    if (mw1.ent.ttype != GGML_TYPE_BF16 or mw1.data.len != m_count * 2) return error.BadGgufMarkovShape;
    if (mw2.ent.ttype != GGML_TYPE_BF16 or mw2.data.len != m_count * 2) return error.BadGgufMarkovShape;

    w.markov_embed = try a.alloc(u16, m_count);
    errdefer a.free(w.markov_embed);
    @memcpy(std.mem.sliceAsBytes(w.markov_embed), mw1.data);

    w.markov_head = try a.alloc(u16, m_count);
    errdefer a.free(w.markov_head);
    @memcpy(std.mem.sliceAsBytes(w.markov_head), mw2.data);

    if (gm.tensors.get("conf_proj.weight") != null) {
        const cp = try gm.need("conf_proj.weight");
        const n_conf: usize = c.hidden + c.dspark_markov_rank;
        const conf = try a.alloc(f32, n_conf);
        errdefer a.free(conf);
        switch (cp.ent.ttype) {
            GGML_TYPE_BF16 => {
                if (cp.data.len != n_conf * 2) return error.BadGgufConfShape;
                for (conf, 0..) |*dst_v, i| {
                    const bits = std.mem.readInt(u16, cp.data[2 * i ..][0..2], .little);
                    dst_v.* = @bitCast(@as(u32, bits) << 16);
                }
            },
            GGML_TYPE_F32 => {
                if (cp.data.len != n_conf * 4) return error.BadGgufConfShape;
                for (conf, 0..) |*dst_v, i| {
                    dst_v.* = @bitCast(std.mem.readInt(u32, cp.data[4 * i ..][0..4], .little));
                }
            },
            else => return error.UnsupportedGgufDtype,
        }
        w.conf = conf;
    } else {
        w.conf = null;
    }
    errdefer if (w.conf) |v| a.free(v);

    // On SIOQ (`c.format == .sioq5`), DSpark-GGUF shares `top.fp4_w / top.fp4_s` (I8Head) by default,
    // or loads a dedicated 355 MiB SLC-resident FP4H draft-only head when `TF_DSV41_DSPARK_FP4H=1` (R43.1).
    const share_i8h = c.format == .sioq5 or c.format == .tfq5 or c.format == .fitq;
    w.head = if (share_i8h) null else try dspark_head.load(a, io, device, pack, c);
    errdefer if (w.head) |*h| h.deinit();
    const want_fp4h = share_i8h and (if (std.c.getenv("TF_DSV41_DSPARK_FP4H")) |v| v[0] == '1' else false);
    w.fp4_head = if (want_fp4h) try dspark_head.loadFp4(a, io, device, pack, c) else null;
    if (w.fp4_head != null) std.log.info("dsv41 metal: R43.1 DSpark-GGUF dedicated 355 MiB FP4H draft-only head enabled", .{});

    const ms = (mtl.clock.seconds() - t0) * 1000.0;
    std.log.info("dsv41 metal: loaded standalone DSpark GGUF '{s}' ({d} stages, {d:.1} ms)", .{ gguf_path, c.mtp_layers, ms });
    return w;
}
