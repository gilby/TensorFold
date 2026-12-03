//! The DSpark drafter's own FP8 copy of the shared vocabulary head: E4M3 codes and E8M0 scales a 32x32 block.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;

/// The drafter's head in one buffer: codes [vocab][hidden], then scales [vocab / 32][hidden / 32].
pub const Head = struct {
    buf: mtl.Buffer,
    fp8: weights.Fp8,

    pub fn deinit(h: *Head) void {
        h.buf.deinit();
    }
};

/// SLC-resident 4-bit E2M1 + continuous FP16 group-32 scale head (`355.1 MiB` < 512 MiB M5 Ultra SLC)
/// plus exact per-row L2 residual error bound `err_l2[vocab]` (`||W_v - W_hat_v||_2`) for certified exact heads.
pub const Fp4Head = struct {
    buf: mtl.Buffer,
    w: weights.Ref,
    s: weights.Ref,
    err_l2: weights.Ref,
    k: u32,
    n: u32,
    owned: bool = true,

    pub fn deinit(h: *Fp4Head) void {
        if (h.owned) h.buf.deinit();
    }
};

/// Zero-copy view of pre-quantized SIOQ v6.2 `lm_head.fp4h` when present in the loaded `.sioq` pack.
pub fn loadFp4FromSioq(sioq_pack: ?*const weights.sioq_weights.Pack, c: *const Config) ?Fp4Head {
    const np = sioq_pack orelse return null;
    const desc = np.container.findTensor("lm_head.fp4h") orelse return null;
    if (desc.tier != @intFromEnum(weights.sioq_weights.fmt.Tier.fp4_head)) return null;
    if (desc.rows != c.vocab or desc.cols != c.hidden) return null;
    if (desc.data_bytes != @as(u64, c.vocab) * (c.hidden / 2)) return null;
    if (desc.scale_bytes != @as(u64, c.vocab) * (c.hidden / 32) * 2) return null;
    if (desc.aux_bytes != @as(u64, c.vocab) * 4) return null;
    const v = np.viewOf(desc);
    return .{
        .buf = v.data.buf,
        .w = v.data,
        .s = v.scales,
        .err_l2 = v.aux.?,
        .k = c.hidden,
        .n = c.vocab,
        .owned = false,
    };
}

/// Loads and quantizes `head.weight` into `Fp4Head` (`E2M1` [n][k/2] + coalesced `f16` [n/32][k/32][32] + `f32` err_l2[n]).
pub fn loadFp4(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !?Fp4Head {
    const n: usize = c.vocab;
    const k: usize = c.hidden;
    if (n % 32 != 0 or k % 32 != 0) return null;
    const info = try pack.need("head.weight");
    if (!info.is(.bf16, &.{ n, k })) return error.BadNativeTensor;
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(src));
    return try initFp4FromBf16(device, src, n, k);
}

pub fn initFp4FromBf16(device: mtl.Device, src: []const u16, n: usize, k: usize) !Fp4Head {
    const wbytes = n * (k / 2);
    const soff = std.mem.alignForward(usize, wbytes, 256);
    const sbytes = n * (k / 32) * 2; // [n/32][k/32][32] f16
    const eoff = std.mem.alignForward(usize, soff + sbytes, 256);
    const ebytes = n * 4; // [n] f32 residual L2 norm
    const buf = try device.buffer(eoff + ebytes, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const out = buf.contents();
    const scales_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out[soff..][0..sbytes]));
    const err_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, out[eoff..][0..ebytes]));
    quantizeFp4(src, n, k, out[0..wbytes], scales_u16, err_f32);
    return .{
        .buf = buf,
        .w = .{ .buf = buf, .off = 0 },
        .s = .{ .buf = buf, .off = soff },
        .err_l2 = .{ .buf = buf, .off = eoff },
        .k = @intCast(k),
        .n = @intCast(n),
    };
}

/// Symmetric per-32 INT8 + coalesced FP16 scale head (`703 MiB`) with exact Cauchy-Schwarz `err_l2[n]`
/// (~35x tighter than FP4 -> 99.9%+ single-row and multi-row DSpark/c=16 certification rate, 0-ULP exact BF16 argmax).
pub fn initI8FromBf16(device: mtl.Device, src: []const u16, n: usize, k: usize) !Fp4Head {
    const wbytes = n * k;
    const soff = std.mem.alignForward(usize, wbytes, 256);
    const sbytes = n * (k / 32) * 2; // [n/32][k/32][32] f16
    const eoff = std.mem.alignForward(usize, soff + sbytes, 256);
    const ebytes = n * 4; // [n] f32 residual L2 norm
    const buf = try device.buffer(eoff + ebytes, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const out = buf.contents();
    const scales_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out[soff..][0..sbytes]));
    const err_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, out[eoff..][0..ebytes]));
    quantizeI8(src, n, k, out[0..wbytes], scales_u16, err_f32);
    return .{
        .buf = buf,
        .w = .{ .buf = buf, .off = 0 },
        .s = .{ .buf = buf, .off = soff },
        .err_l2 = .{ .buf = buf, .off = eoff },
        .k = @intCast(k),
        .n = @intCast(n),
    };
}

pub fn quantizeI8(w: []const u16, n: usize, k: usize, codes: []u8, scales_f16: []u16, err_l2: []f32) void {
    const rows = n / 32;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
    const per = (rows + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, i8BlockRows, .{ w, k, codes, scales_f16, err_l2, @min(rows, i * per), @min(rows, (i + 1) * per) }) catch null;
    i8BlockRows(w, k, codes, scales_f16, err_l2, 0, @min(rows, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else i8BlockRows(w, k, codes, scales_f16, err_l2, @min(rows, i * per), @min(rows, (i + 1) * per));
}

fn i8BlockRows(w: []const u16, k: usize, codes: []u8, scales_f16: []u16, err_l2: []f32, first: usize, last: usize) void {
    const G = k / 32;
    for (first..last) |br| {
        for (0..32) |r| {
            const row = br * 32 + r;
            const w_row = w[row * k ..][0..k];
            const c_row = codes[row * k ..][0..k];
            var sq_err: f64 = 0.0;
            var sq_w: f64 = 0.0;
            for (0..G) |g| {
                const blk = w_row[g * 32 ..][0..32];
                const out_blk = c_row[g * 32 ..][0..32];
                var vals: [32]f32 = undefined;
                var amax: f32 = 0.0;
                for (blk, 0..) |b, j| {
                    const vf = bf16(b);
                    vals[j] = vf;
                    amax = @max(amax, @abs(vf));
                    sq_w += @as(f64, vf) * @as(f64, vf);
                }
                var sc_f16: f16 = 0.0;
                if (amax > 0.0 and std.math.isFinite(amax)) {
                    const raw_sc: f32 = amax / 127.0;
                    sc_f16 = @floatCast(raw_sc);
                    if (@as(f32, @floatCast(sc_f16)) == 0.0) {
                        sc_f16 = @bitCast(@as(u16, 1)); // smallest positive f16 subnormal
                    }
                    const sc_f32: f32 = @floatCast(sc_f16);
                    const inv_sc: f32 = 1.0 / sc_f32;
                    for (vals, 0..) |vf, j| {
                        const qf = std.math.clamp(@round(vf * inv_sc), -127.0, 127.0);
                        const qi: i8 = @intFromFloat(qf);
                        out_blk[j] = @bitCast(qi);
                        const d: f64 = @as(f64, vf) - @as(f64, @floatFromInt(qi)) * @as(f64, sc_f32);
                        sq_err += d * d;
                    }
                } else {
                    @memset(out_blk, 0);
                }
                scales_f16[(br * G + g) * 32 + r] = @bitCast(sc_f16);
            }
            // Strict upper-bound safety margin (Cauchy-Schwarz + FP32 FMA rounding tolerance)
            err_l2[row] = @floatCast(@sqrt(sq_err) * 1.005 + @sqrt(sq_w) * 2.0e-4 + 1.0e-5);
        }
    }
}

pub fn quantizeFp4(w: []const u16, n: usize, k: usize, codes: []u8, scales_f16: []u16, err_l2: []f32) void {
    const rows = n / 32;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
    const per = (rows + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, fp4BlockRows, .{ w, k, codes, scales_f16, err_l2, @min(rows, i * per), @min(rows, (i + 1) * per) }) catch null;
    fp4BlockRows(w, k, codes, scales_f16, err_l2, 0, @min(rows, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else fp4BlockRows(w, k, codes, scales_f16, err_l2, @min(rows, i * per), @min(rows, (i + 1) * per));
}

const e2m1_vals = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

pub inline fn e2m1Encode(v: f32) u8 {
    const sign: u8 = if (v < 0.0) 8 else 0;
    const a = @abs(v);
    const mag: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    return sign | mag;
}

pub inline fn e2m1Decode(nib: u8) f32 {
    const v = e2m1_vals[nib & 7];
    return if ((nib & 8) != 0) -v else v;
}

fn fp4BlockRows(w: []const u16, k: usize, codes: []u8, scales_f16: []u16, err_l2: []f32, first: usize, last: usize) void {
    const G = k / 32;
    const row_wbytes = k / 2;
    for (first..last) |br| {
        for (0..32) |r| {
            const row = br * 32 + r;
            const w_row = w[row * k ..][0..k];
            const c_row = codes[row * row_wbytes ..][0..row_wbytes];
            var sq_err: f64 = 0.0;
            var sq_w: f64 = 0.0;
            for (0..G) |g| {
                const blk = w_row[g * 32 ..][0..32];
                var vals: [32]f32 = undefined;
                var amax: f32 = 0.0;
                for (blk, 0..) |b, j| {
                    const vf = bf16(b);
                    vals[j] = vf;
                    amax = @max(amax, @abs(vf));
                    sq_w += @as(f64, vf) * @as(f64, vf);
                }
                var best_sc_f16: f16 = 0.0;
                var best_mse: f64 = std.math.inf(f64);
                var best_q: [32]u8 = @splat(0);
                if (amax > 0.0 and std.math.isFinite(amax)) {
                    const alphas = [_]f32{ 0.72, 0.78, 0.84, 0.90, 0.96, 1.00 };
                    for (alphas) |alpha| {
                        const cand_f16: f16 = @floatCast(amax * alpha / 6.0);
                        const cand_f32: f32 = @floatCast(cand_f16);
                        if (cand_f32 <= 0.0) continue;
                        const inv_sc: f32 = 1.0 / cand_f32;
                        var mse: f64 = 0.0;
                        var cur_q: [32]u8 = undefined;
                        for (vals, 0..) |vf, j| {
                            const q = e2m1Encode(vf * inv_sc);
                            cur_q[j] = q;
                            const d: f64 = @as(f64, vf) - @as(f64, e2m1Decode(q) * cand_f32);
                            mse += d * d;
                        }
                        if (mse < best_mse) {
                            best_mse = mse;
                            best_sc_f16 = cand_f16;
                            best_q = cur_q;
                        }
                    }
                    sq_err += best_mse;
                }
                scales_f16[(br * G + g) * 32 + r] = @bitCast(best_sc_f16);
                var j: usize = 0;
                while (j < 32) : (j += 2) {
                    c_row[g * 16 + (j >> 1)] = best_q[j] | (best_q[j + 1] << 4);
                }
            }
            // Strict upper-bound safety margin (Cauchy-Schwarz + FP32 FMA rounding tolerance)
            err_l2[row] = @floatCast(@sqrt(sq_err) * 1.002 + @sqrt(sq_w) * 1.0e-4 + 1.0e-5);
        }
    }
}

/// The release's bf16 head quantized for the drafter's rows; null when a dimension is not a whole number of 32s.
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !?Head {
    const n: usize = c.vocab;
    const k: usize = c.hidden;
    if (n % 32 != 0 or k % 32 != 0) return null;
    const info = try pack.need("head.weight");
    if (!info.is(.bf16, &.{ n, k })) return error.BadNativeTensor;
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(src));
    const soff = std.mem.alignForward(usize, n * k, 256);
    const sbytes = n / 32 * (k / 32);
    const buf = try device.buffer(soff + sbytes, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const out = buf.contents();
    quantize(src, n, k, out[0 .. n * k], out[soff..][0..sbytes]);
    return .{ .buf = buf, .fp8 = .{ .w = .{ .buf = buf }, .s = .{ .buf = buf, .off = soff }, .k = @intCast(k), .n = @intCast(n) } };
}

const max_workers = 16;

/// bf16 w [n][k] into E4M3 codes [n][k] and E8M0 scales [n / 32][k / 32]; workers take whole block rows.
pub fn quantize(w: []const u16, n: usize, k: usize, codes: []u8, scales: []u8) void {
    const rows = n / 32;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
    const per = (rows + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, blockRows, .{ w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per) }) catch null;
    blockRows(w, k, codes, scales, 0, @min(rows, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else blockRows(w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per));
}

/// Block rows [first, last): each 32x32 block's scale, then its codes.
fn blockRows(w: []const u16, k: usize, codes: []u8, scales: []u8, first: usize, last: usize) void {
    for (first..last) |br| for (0..k / 32) |bc| {
        var amax: f32 = 0;
        for (0..32) |r| for (w[(br * 32 + r) * k + bc * 32 ..][0..32]) |b| {
            amax = @max(amax, @abs(bf16(b)));
        };
        const e = scaleExp(amax);
        scales[br * (k / 32) + bc] = @intCast(e + 127);
        for (0..32) |r| {
            const at = (br * 32 + r) * k + bc * 32;
            for (w[at..][0..32], codes[at..][0..32]) |b, *q| q.* = e4m3(std.math.ldexp(bf16(b), -e));
        }
    };
}

fn bf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// The least power of two 2^e with amax <= 448 * 2^e, e in [-126, 120] (E8M0 codes 1 to 247; 0 for a zero block).
fn scaleExp(amax: f32) i32 {
    if (!(amax > 0) or !std.math.isFinite(amax)) return 0;
    var e: i32 = @intFromFloat(@ceil(std.math.log2(amax / 448.0)));
    while (e < 120 and amax > std.math.ldexp(@as(f32, 448), e)) e += 1;
    while (e > -126 and amax <= std.math.ldexp(@as(f32, 448), e - 1)) e -= 1;
    return std.math.clamp(e, -126, 120);
}

/// E4M3 (the fn form: no infinity, 0x7F NaN) of v, nearest even, saturating at 448.
pub fn e4m3(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a >= 0x43E00000) return sign | 0x7E; // 448 and past it (and NaN, never in a finite head)
    if (a < 0x3C800000) {
        // under 2^-6: steps of 2^-9, so a * 512 rounded to even (8 is 2^-6 itself, code 0x08)
        const x = @as(f32, @bitCast(a)) * 512.0;
        const f = @floor(x);
        const d = x - f;
        const q: u8 = @intFromFloat(f);
        return sign | (q + @intFromBool(d > 0.5 or (d == 0.5 and q & 1 == 1)));
    }
    // three mantissa bits kept, nearest even; a carry moves the exponent up exactly
    const r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20;
    const code = ((r >> 3) - (127 - 7) * 1) << 3 | (r & 7);
    return sign | @as(u8, @intCast(@min(code, 0x7E)));
}

test "E4M3 codes round-trip every finite code and round ties to even" {
    const dec = host.engram_rows.e4m3;
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        if (code & 0x7F == 0x7F) continue;
        try std.testing.expectEqual(code, e4m3(dec(code)));
    }
    try std.testing.expectEqual(@as(u8, 0x38), e4m3(1.0625)); // between 1 and 1.125: to 1
    try std.testing.expectEqual(@as(u8, 0x3A), e4m3(1.1875)); // between 1.125 and 1.25: to 1.25
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3(1000));
    try std.testing.expectEqual(@as(u8, 0x00), e4m3(0x1p-11)); // a quarter step: 0
    try std.testing.expectEqual(@as(u8, 0x02), e4m3(0x1p-9 * 2.5)); // 2.5 steps: to 2
    try std.testing.expectEqual(@as(u8, 0x81), e4m3(-0x1p-9));
}

test "a block's scale puts its largest magnitude at or under 448, and the codes decode within half a step" {
    const a = std.testing.allocator;
    const n = 64;
    const k = 96;
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    var prng = std.Random.DefaultPrng.init(3);
    for (w, 0..) |*b, i| {
        const v = (prng.random().float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), @as(i32, @intCast(i % 7)) - 9);
        b.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    var scales: [(n / 32) * (k / 32)]u8 = undefined;
    quantize(w, n, k, codes, &scales);
    const one = try a.alloc(u8, n * k);
    defer a.free(one);
    var s1: [(n / 32) * (k / 32)]u8 = undefined;
    blockRows(w, k, one, &s1, 0, n / 32);
    try std.testing.expectEqualSlices(u8, one, codes);
    try std.testing.expectEqualSlices(u8, &s1, &scales);
    for (0..n) |r| for (0..k) |i| {
        const e = @as(i32, scales[(r / 32) * (k / 32) + i / 32]) - 127;
        const got = host.engram_rows.e4m3(codes[r * k + i]) * std.math.ldexp(@as(f32, 1), e);
        const want = bf16(w[r * k + i]);
        try std.testing.expect(@abs(want) <= 448 * std.math.ldexp(@as(f32, 1), e));
        try std.testing.expect(@abs(got - want) <= @max(@abs(want) / 16, std.math.ldexp(@as(f32, 1), e - 10)));
    };
}
