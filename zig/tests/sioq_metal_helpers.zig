//! Shared host helpers for live Apple M5 Metal 4.1 SIOQ v5 GPU parity tests.
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("sioq_format");

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

pub fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

pub fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub fn randUniform(st: *u64, scale: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(splitmix64(st) >> 40)) * (1.0 / 16777216.0);
    return (u * 2.0 - 1.0) * scale;
}

pub fn swigluRef(g_in: f64, u_in: f64, lim: f64) f64 {
    var g = g_in;
    var u = u_in;
    if (lim > 0.0) {
        g = @min(g, lim);
        u = std.math.clamp(u, -lim, lim);
    }
    return (g / (1.0 + @exp(-g))) * u;
}

/// Probe live M5 NAX right cooperative tensor (cb) layout: 32 lanes x 64 half slots -> packed (n_loc << 8 | k_loc).
pub fn probeCbLayout(device: mtl.Device, queue: mtl.Queue, probe_pipe: mtl.Pipeline) ![32 * 64]u16 {
    const out_buf = try device.buffer(32 * 64 * @sizeOf(u16), mtl.ResourceOptions.shared);
    defer out_buf.deinit();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    enc.setPipeline(probe_pipe);
    enc.setBuffer(out_buf, 0, 0);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();
    var layout: [32 * 64]u16 = undefined;
    @memcpy(&layout, out_buf.slice(u16, 32 * 64));
    return layout;
}

/// Precomputed 65536-entry procedural codebook lookup table for fast host beam-Viterbi trellis encoding.
pub fn buildCodebookLut(gpa: std.mem.Allocator) ![]f32 {
    const lut = try gpa.alloc(f32, 65536);
    for (0..65536) |s| lut[s] = fmt.codebookEval(@intCast(s), .exl3_hash16);
    return lut;
}

const BeamEntry = struct {
    state: u16 = 0,
    cost: f32 = std.math.inf(f32),
    prev: u8 = 0,
    sym: u8 = 0,
};

fn beamLess(_: void, a: BeamEntry, b: BeamEntry) bool {
    return a.cost < b.cost;
}

pub fn viterbiLane(
    targets: *const [128]f32,
    rate_q4: fmt.RateQ4,
    init_state: u16,
    fixed_tail: usize,
    tail_syms: ?*const [128]u8,
    lut: []const f32,
    out_sym: *[128]u8,
    out_dec: *[128]f32,
) u16 {
    const B = 64;
    const pat = fmt.ratePattern(rate_q4);
    var cur: [B]BeamEntry = @splat(.{});
    cur[0] = .{ .state = init_state, .cost = 0.0, .prev = 0, .sym = 0 };
    var active: usize = 1;

    var bt_prev: [128][B]u8 = undefined;
    var bt_sym: [128][B]u8 = undefined;
    const free_end = 128 - fixed_tail;

    var nxt: [B * 16]BeamEntry = undefined;
    for (0..128) |t| {
        const k: u4 = @intCast(pat[t & 3]);
        const n_sym: usize = @as(usize, 1) << k;
        var n_cand: usize = 0;

        if (t >= free_end and tail_syms != null) {
            const sym = tail_syms.?[t];
            for (0..active) |bi| {
                const st: u16 = @intCast(((@as(u32, cur[bi].state) << k) | sym) & 0xFFFF);
                const d = lut[st] - targets[t];
                nxt[n_cand] = .{ .state = st, .cost = cur[bi].cost + d * d, .prev = @intCast(bi), .sym = sym };
                n_cand += 1;
            }
        } else {
            for (0..active) |bi| {
                const base_st = (@as(u32, cur[bi].state) << k) & 0xFFFF;
                for (0..n_sym) |s| {
                    const st: u16 = @intCast(base_st | s);
                    const d = lut[st] - targets[t];
                    nxt[n_cand] = .{ .state = st, .cost = cur[bi].cost + d * d, .prev = @intCast(bi), .sym = @intCast(s) };
                    n_cand += 1;
                }
            }
        }

        std.mem.sortUnstable(BeamEntry, nxt[0..n_cand], {}, beamLess);
        const keep = @min(B, n_cand);
        for (0..keep) |i| {
            cur[i] = nxt[i];
            bt_prev[t][i] = nxt[i].prev;
            bt_sym[t][i] = nxt[i].sym;
        }
        active = keep;
    }

    var bi: usize = 0;
    var t: usize = 128;
    while (t > 0) {
        t -= 1;
        out_sym[t] = bt_sym[t][bi];
        bi = bt_prev[t][bi];
    }

    var st: u16 = init_state;
    for (0..128) |step| {
        const k: u4 = @intCast(pat[step & 3]);
        st = @intCast(((@as(u32, st) << k) | out_sym[step]) & 0xFFFF);
        out_dec[step] = lut[st];
    }
    return st;
}

pub const EncodedTrellis = struct {
    data: []u8,
    scales: []u8,
    open_seeds: []u8,
    w_deq: []f32,

    pub fn deinit(self: *EncodedTrellis, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
        gpa.free(self.scales);
        if (self.open_seeds.len > 0) gpa.free(self.open_seeds);
        gpa.free(self.w_deq);
    }
};

/// Encode `[E, N, K]` float weights with optional 2D FWHT-128 rotation into exact SIOQ v5 `ring128` or `open_seg` bytes.
pub fn encodeTrellisBank(
    gpa: std.mem.Allocator,
    w_orig: []const f32,
    experts: u32,
    N: u32,
    K: u32,
    rate_q4: fmt.RateQ4,
    open_seg: bool,
    rotated: bool,
    seed_left: u64,
    seed_right: u64,
    cb_layout: *const [32 * 64]u16,
    lut: []const f32,
) !EncodedTrellis {
    const nw: usize = @intFromEnum(rate_q4);
    const n_tiles = N / 32;
    const g128 = K / 128;
    const n_sc_tiles = (N + 127) / 128;
    const expert_words = @as(usize, n_tiles) * g128 * 32 * nw;
    const data_u32 = try gpa.alloc(u32, @as(usize, experts) * expert_words);
    errdefer gpa.free(data_u32);
    const scales_u16 = try gpa.alloc(u16, @as(usize, experts) * n_sc_tiles * g128);
    errdefer gpa.free(scales_u16);
    const seeds_u16: []u16 = if (open_seg) try gpa.alloc(u16, @as(usize, experts) * N * g128) else &.{};
    errdefer if (open_seg) gpa.free(seeds_u16);
    const w_deq = try gpa.alloc(f32, @as(usize, experts) * N * K);
    errdefer gpa.free(w_deq);

    const signs_l = try gpa.alloc(f32, N);
    defer gpa.free(signs_l);
    const signs_r = try gpa.alloc(f32, K);
    defer gpa.free(signs_r);
    if (rotated) {
        fmt.genSigns(seed_left, signs_l);
        fmt.genSigns(seed_right, signs_r);
    } else {
        @memset(signs_l, 1.0);
        @memset(signs_r, 1.0);
    }

    const w_rot = try gpa.alloc(f32, @as(usize, N) * K);
    defer gpa.free(w_rot);
    const w_rot_deq = try gpa.alloc(f32, @as(usize, N) * K);
    defer gpa.free(w_rot_deq);

    var lut_sq: f64 = 0.0;
    for (lut) |v| lut_sq += @as(f64, v) * @as(f64, v);
    const lut_rms: f32 = @floatCast(@sqrt(lut_sq / @as(f64, @floatFromInt(lut.len))));

    var lane_words: [32 * 16]u32 = undefined;

    for (0..experts) |e| {
        const w_e = w_orig[e * N * K ..][0 .. @as(usize, N) * K];
        @memcpy(w_rot, w_e);

        for (0..n_sc_tiles) |tr| {
            for (0..g128) |tc| {
                var tile: [128 * 128]f32 = undefined;
                for (0..128) |r| {
                    @memcpy(tile[r * 128 ..][0..128], w_rot[(tr * 128 + r) * K + tc * 128 ..][0..128]);
                }
                if (rotated) {
                    const sl: *const [128]f32 = @ptrCast(signs_l[tr * 128 ..][0..128]);
                    const sr: *const [128]f32 = @ptrCast(signs_r[tc * 128 ..][0..128]);
                    fmt.fwht128_2dForward(&tile, sl, sr);
                }
                var sum_sq: f64 = 0.0;
                for (tile) |v| sum_sq += @as(f64, v) * @as(f64, v);
                const tile_rms: f32 = @floatCast(@sqrt(sum_sq / (128.0 * 128.0)));
                const sc_f16: f16 = @floatCast(@max(tile_rms / lut_rms, 1e-4));
                const sc_f32: f32 = @floatCast(sc_f16);
                scales_u16[(e * n_sc_tiles + tr) * g128 + tc] = @bitCast(sc_f16);
                for (0..128) |r| {
                    for (0..128) |c| {
                        w_rot[(tr * 128 + r) * K + tc * 128 + c] = tile[r * 128 + c] / sc_f32;
                    }
                }
            }
        }

        const pat = fmt.ratePattern(rate_q4);
        var tail_bits: u32 = 0;
        var tail_steps: usize = 0;
        while (tail_bits < 16) : (tail_steps += 1) {
            tail_bits += pat[(127 - tail_steps) & 3];
        }

        for (0..n_tiles) |nt| {
            for (0..g128) |g| {
                const sc_f32 = f16BitsToF32(scales_u16[(e * n_sc_tiles + (nt >> 2)) * g128 + g]);
                for (0..32) |lane| {
                    _ = cb_layout;
                    var targets: [128]f32 = undefined;
                    for (0..128) |k_loc| {
                        targets[k_loc] = w_rot[(nt * 32 + lane) * K + g * 128 + k_loc];
                    }

                    var sym: [128]u8 = undefined;
                    var dec: [128]f32 = undefined;
                    if (open_seg) {
                        const open_seed: u16 = @truncate((e * 131 + nt * 37 + g * 17 + lane * 13) & 0xFFFF);
                        seeds_u16[(e * N + nt * 32 + lane) * g128 + g] = open_seed;
                        _ = viterbiLane(&targets, rate_q4, open_seed, 0, null, lut, &sym, &dec);
                        fmt.openSegPackLane(&sym, rate_q4, lane_words[lane * nw ..][0..nw]);
                    } else {
                        var sym1: [128]u8 = undefined;
                        var dec1: [128]f32 = undefined;
                        const wrap_st = viterbiLane(&targets, rate_q4, 0, 0, null, lut, &sym1, &dec1);
                        _ = viterbiLane(&targets, rate_q4, wrap_st, tail_steps, &sym1, lut, &sym, &dec);
                        fmt.ring128PackLane(&sym, rate_q4, lane_words[lane * nw ..][0..nw]);
                        fmt.ring128DecodeLane(lane_words[lane * nw ..][0..nw], rate_q4, false, .exl3_hash16, &dec);
                    }

                    for (0..128) |k_loc| {
                        w_rot_deq[(nt * 32 + lane) * K + g * 128 + k_loc] = dec[k_loc] * sc_f32;
                    }
                }
                const dst_off = e * expert_words + (nt * g128 + g) * 32 * nw;
                fmt.stripePack32x128(lane_words[0 .. 32 * nw], rate_q4, data_u32[dst_off .. dst_off + 32 * nw]);
            }
        }

        const deq_e = w_deq[e * N * K ..][0 .. @as(usize, N) * K];
        for (0..n_sc_tiles) |tr| {
            for (0..g128) |tc| {
                var tile: [128 * 128]f32 = undefined;
                for (0..128) |r| {
                    @memcpy(tile[r * 128 ..][0..128], w_rot_deq[(tr * 128 + r) * K + tc * 128 ..][0..128]);
                }
                if (rotated) {
                    const sl: *const [128]f32 = @ptrCast(signs_l[tr * 128 ..][0..128]);
                    const sr: *const [128]f32 = @ptrCast(signs_r[tc * 128 ..][0..128]);
                    fmt.fwht128_2dInverse(&tile, sl, sr);
                }
                for (0..128) |r| {
                    @memcpy(deq_e[(tr * 128 + r) * K + tc * 128 ..][0..128], tile[r * 128 ..][0..128]);
                }
            }
        }
    }

    const data_bytes = try gpa.dupe(u8, std.mem.sliceAsBytes(data_u32));
    gpa.free(data_u32);
    const scale_bytes = try gpa.dupe(u8, std.mem.sliceAsBytes(scales_u16));
    gpa.free(scales_u16);
    const seed_bytes: []u8 = if (open_seg) blk: {
        const b = try gpa.dupe(u8, std.mem.sliceAsBytes(seeds_u16));
        gpa.free(seeds_u16);
        break :blk b;
    } else &.{};

    return .{ .data = data_bytes, .scales = scale_bytes, .open_seeds = seed_bytes, .w_deq = w_deq };
}

pub fn computeSnrDb(ref: []const f64, got: []const f32) struct { snr_db: f64, max_abs: f64 } {
    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (ref, got) |r, g| {
        const d = @abs(r - @as(f64, g));
        max_abs = @max(max_abs, d);
        sig_sq += r * r;
        err_sq += d * d;
    }
    const snr = if (err_sq <= 1e-18) 99.0 else 10.0 * @log10(sig_sq / err_sq);
    return .{ .snr_db = snr, .max_abs = max_abs };
}

pub fn fp4E2m1ToF32(nib: u4) f32 {
    const tbl = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    return tbl[nib];
}

pub const PackedMxfp4Bank = struct {
    data: []u8,
    scales_wire: []u8,
    w_exact: []f32,

    pub fn deinit(self: *PackedMxfp4Bank, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
        gpa.free(self.scales_wire);
        gpa.free(self.w_exact);
    }
};

/// Build a lossless L0 MXFP4 bank `[E, N/32, K/32, 32, 16B]` + Top-3 popcount packed UE8M0 scales.
pub fn makeMxfp4Bank(gpa: std.mem.Allocator, rng: *u64, E: u32, N: u32, K: u32) !PackedMxfp4Bank {
    const n_tiles = N / 32;
    const g32 = K / 32;
    const expert_bytes = @as(usize, n_tiles) * g32 * 512;
    const data = try gpa.alloc(u8, @as(usize, E) * expert_bytes);
    errdefer gpa.free(data);
    const num_scales = @as(usize, E) * N * g32;
    const raw_scales = try gpa.alloc(u8, num_scales);
    defer gpa.free(raw_scales);
    const w_exact = try gpa.alloc(f32, @as(usize, E) * N * K);
    errdefer gpa.free(w_exact);

    for (0..E) |e| {
        for (0..n_tiles) |nt| {
            for (0..g32) |g| {
                const blk = data[e * expert_bytes + (nt * g32 + g) * 512 ..][0..512];
                for (0..32) |n_loc| {
                    const row = nt * 32 + n_loc;
                    const r = splitmix64(rng);
                    const sc_code: u8 = switch (r % 16) {
                        0...7 => 121,
                        8...11 => 122,
                        12...14 => 123,
                        else => @intCast(119 + ((r >> 8) % 5)),
                    };
                    raw_scales[(e * N + row) * g32 + g] = sc_code;
                    const sc_f32 = fmt.ue8m0ToF32(sc_code);
                    for (0..16) |p| {
                        const nib0: u4 = @truncate(splitmix64(rng) & 0xF);
                        const nib1: u4 = @truncate(splitmix64(rng) & 0xF);
                        blk[n_loc * 16 + p] = @as(u8, nib0) | (@as(u8, nib1) << 4);
                        w_exact[(e * N + row) * K + g * 32 + p * 2 + 0] = fp4E2m1ToF32(nib0) * sc_f32;
                        w_exact[(e * N + row) * K + g * 32 + p * 2 + 1] = fp4E2m1ToF32(nib1) * sc_f32;
                    }
                }
            }
        }
    }

    var packed_ue = try fmt.ue8m0Pack(gpa, raw_scales, null);
    defer packed_ue.deinit();
    if (packed_ue.is_raw) return error.ExpectedCompressedUe8m0;
    const scales_wire = try fmt.ue8m0Serialize(gpa, &packed_ue);
    return .{ .data = data, .scales_wire = scales_wire, .w_exact = w_exact };
}
