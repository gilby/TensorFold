//! Live Apple Silicon Metal GPU parity tests for direct TFQ5 v5 (.tffp5) and FITQ v1.0 (.fitq) DeepSeek-V4.1 MoE kernels.
const std = @import("std");
const mtl = @import("metal");
const tfq5 = @import("tfq3_format").tfq5;
const fitq = @import("fitq_format");
const dsv41_metal = @import("dsv41_metal");

const testing = std.testing;

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(splitmix64(state) >> 40)) / @as(f32, @floatFromInt(@as(u32, 1) << 24));
    return lo + u * (hi - lo);
}

fn f32ToBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToF16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn clampedSwiglu(g: f64, u: f64, limit: f64) f64 {
    const gc = if (limit > 0.0) @min(g, limit) else g;
    const uc = if (limit > 0.0) std.math.clamp(u, -limit, limit) else u;
    return (gc / (1.0 + @exp(-gc))) * uc;
}

fn computeSqnrDb(ref: []const f64, got: []const f32) struct { sqnr: f64, max_abs: f64 } {
    var sig: f64 = 0.0;
    var err: f64 = 0.0;
    var max_a: f64 = 0.0;
    for (ref, got) |r, g| {
        const d = @as(f64, g) - r;
        sig += r * r;
        err += d * d;
        max_a = @max(max_a, @abs(d));
    }
    const sqnr = if (err == 0.0) 120.0 else 10.0 * @log10(sig / err);
    return .{ .sqnr = sqnr, .max_abs = max_a };
}

fn buildPlan(
    gpa: std.mem.Allocator,
    picks: []const u32,
    R: u32,
    E: u32,
    K: u32,
) !struct { slots: []u32, nslots: u32, pairs: []u32 } {
    const total = @as(usize, R) * K;
    const counts = try gpa.alloc(u32, E);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (picks) |e| counts[e] += 1;

    var slots: std.ArrayList(u32) = .empty;
    defer slots.deinit(gpa);
    const starts = try gpa.alloc(u32, E);
    defer gpa.free(starts);
    var cur: u32 = 0;
    var ns: u32 = 0;
    for (0..E) |e| {
        starts[e] = cur;
        if (counts[e] > 0) {
            try slots.appendSlice(gpa, &.{ @intCast(e), cur, counts[e] });
            cur += counts[e];
            ns += 1;
        }
    }
    const pairs = try gpa.alloc(u32, total);
    const cursors = try gpa.dupe(u32, starts);
    defer gpa.free(cursors);
    for (0..total) |idx| {
        const e = picks[idx];
        pairs[cursors[e]] = @intCast(idx);
        cursors[e] += 1;
    }
    return .{ .slots = try slots.toOwnedSlice(gpa), .nslots = ns, .pairs = pairs };
}

test "TFQ5 v5 direct Metal MoE parity (decode R=3 and prefill R=20, mixed rates 2.5..4.0 bpw + su/sv)" {
    const gpa = testing.allocator;
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();

    var p = try dsv41_metal.tfq5_dsv41.Pipelines.load(dev);
    defer p.deinit();

    const E: u32 = 4;
    const D: u32 = 256;
    const I: u32 = 256;
    const K: u32 = 2;
    const limit: f32 = 10.0;
    const rates = [E]u32{ 5, 6, 7, 8 }; // 2.5, 3.0, 3.5, 4.0 bpw

    const pw = tfq5.buildCanonicalPwV5();
    const pw_bytes = std.mem.asBytes(&pw);
    const tables_buf = try dev.buffer(pw_bytes.len, mtl.ResourceOptions.shared);
    defer tables_buf.deinit();
    @memcpy(tables_buf.contents()[0..pw_bytes.len], pw_bytes);

    var rng: u64 = 0x54465135_12345678;
    var words_list: std.ArrayList(u32) = .empty;
    defer words_list.deinit(gpa);
    var scales_list: std.ArrayList(u16) = .empty;
    defer scales_list.deinit(gpa);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(gpa);
    var metas: [E]tfq5.ExpertMeta = undefined;

    for (0..E) |e| {
        const r_x2 = rates[e];
        const gu_words = try tfq5.tensorU32Words(I, D, r_x2);
        const dn_words = try tfq5.tensorU32Words(D, I, r_x2);
        const gu_sc = tfq5.matScales(I, D);
        const dn_sc = tfq5.matScales(D, I);

        const g_w_off: u64 = words_list.items.len;
        for (0..gu_words) |_| try words_list.append(gpa, @truncate(splitmix64(&rng)));
        const u_w_off: u64 = words_list.items.len;
        for (0..gu_words) |_| try words_list.append(gpa, @truncate(splitmix64(&rng)));
        const d_w_off: u64 = words_list.items.len;
        for (0..dn_words) |_| try words_list.append(gpa, @truncate(splitmix64(&rng)));

        const g_sc_off: u32 = @intCast(scales_list.items.len);
        for (0..gu_sc) |_| try scales_list.append(gpa, f32ToF16Bits(randUniform(&rng, 0.04, 0.09)));
        const u_sc_off: u32 = @intCast(scales_list.items.len);
        for (0..gu_sc) |_| try scales_list.append(gpa, f32ToF16Bits(randUniform(&rng, 0.04, 0.09)));
        const d_sc_off: u32 = @intCast(scales_list.items.len);
        for (0..dn_sc) |_| try scales_list.append(gpa, f32ToF16Bits(randUniform(&rng, 0.04, 0.09)));

        const g_su_off: u32 = @intCast(susv_list.items.len);
        for (0..D) |_| try susv_list.append(gpa, f32ToF16Bits(if ((splitmix64(&rng) & 1) != 0) -1.0 else 1.0));
        const g_sv_off: u32 = @intCast(susv_list.items.len);
        for (0..I) |_| try susv_list.append(gpa, f32ToF16Bits(if ((splitmix64(&rng) & 1) != 0) -1.0 else 1.0));
        const u_sv_off: u32 = @intCast(susv_list.items.len);
        for (0..I) |_| try susv_list.append(gpa, f32ToF16Bits(if ((splitmix64(&rng) & 1) != 0) -1.0 else 1.0));
        const d_su_off: u32 = @intCast(susv_list.items.len);
        for (0..I) |_| try susv_list.append(gpa, f32ToF16Bits(if ((splitmix64(&rng) & 1) != 0) -1.0 else 1.0));
        const d_sv_off: u32 = @intCast(susv_list.items.len);
        for (0..D) |_| try susv_list.append(gpa, f32ToF16Bits(if ((splitmix64(&rng) & 1) != 0) -1.0 else 1.0));

        metas[e] = .{
            .gate_word_off = g_w_off,
            .up_word_off = u_w_off,
            .down_word_off = d_w_off,
            .gate_sc_off = g_sc_off,
            .up_sc_off = u_sc_off,
            .down_sc_off = d_sc_off,
            .gate_su_off = g_su_off,
            .gate_sv_off = g_sv_off,
            .up_su_off = g_su_off,
            .up_sv_off = u_sv_off,
            .down_su_off = d_su_off,
            .down_sv_off = d_sv_off,
            .gate_rate_x2 = r_x2,
            .up_rate_x2 = r_x2,
            .down_rate_x2 = r_x2,
            .flags = 0x3F,
        };
    }

    const w_buf = try dev.buffer(words_list.items.len * 4, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    @memcpy(w_buf.contents()[0 .. words_list.items.len * 4], std.mem.sliceAsBytes(words_list.items));

    const sc_buf = try dev.buffer(scales_list.items.len * 2, mtl.ResourceOptions.shared);
    defer sc_buf.deinit();
    @memcpy(sc_buf.contents()[0 .. scales_list.items.len * 2], std.mem.sliceAsBytes(scales_list.items));

    const susv_buf = try dev.buffer(susv_list.items.len * 2, mtl.ResourceOptions.shared);
    defer susv_buf.deinit();
    @memcpy(susv_buf.contents()[0 .. susv_list.items.len * 2], std.mem.sliceAsBytes(susv_list.items));

    const meta_buf = try dev.buffer(@sizeOf(@TypeOf(metas)), mtl.ResourceOptions.shared);
    defer meta_buf.deinit();
    @memcpy(meta_buf.contents()[0..@sizeOf(@TypeOf(metas))], std.mem.asBytes(&metas));

    const lyr: dsv41_metal.tfq5_dsv41.Layer = .{
        .layer = 0,
        .words = .{ .buf = w_buf },
        .scales = .{ .buf = sc_buf },
        .su_sv = .{ .buf = susv_buf },
        .metas = .{ .buf = meta_buf },
        .lut_fp16 = .{ .buf = tables_buf, .off = tfq5.lut_fp16_offset },
        .num_experts = E,
        .dims = D,
        .inter = I,
    };

    for ([_]u32{ 3, 20 }) |R| {
        const total = @as(usize, R) * K;
        const x_bf16 = try gpa.alloc(u16, @as(usize, R) * D);
        defer gpa.free(x_bf16);
        const x_f32 = try gpa.alloc(f32, @as(usize, R) * D);
        defer gpa.free(x_f32);
        for (0..x_bf16.len) |i| {
            x_bf16[i] = f32ToBf16(randUniform(&rng, -1.0, 1.0));
            x_f32[i] = bf16ToF32(x_bf16[i]);
        }

        const picks = try gpa.alloc(u32, total);
        defer gpa.free(picks);
        const wts = try gpa.alloc(f32, total);
        defer gpa.free(wts);
        for (0..R) |r| {
            const e0: u32 = @intCast(r % E);
            const e1: u32 = @intCast((r + 1) % E);
            picks[r * K + 0] = e0;
            picks[r * K + 1] = e1;
            wts[r * K + 0] = 0.6;
            wts[r * K + 1] = 0.4;
        }
        const plan = try buildPlan(gpa, picks, R, E, K);
        defer gpa.free(plan.slots);
        defer gpa.free(plan.pairs);

        const x_buf = try dev.buffer(x_bf16.len * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        @memcpy(x_buf.contents()[0 .. x_bf16.len * 2], std.mem.sliceAsBytes(x_bf16));

        const slots_buf = try dev.buffer(plan.slots.len * 4, mtl.ResourceOptions.shared);
        defer slots_buf.deinit();
        @memcpy(slots_buf.contents()[0 .. plan.slots.len * 4], std.mem.sliceAsBytes(plan.slots));

        const nslots_buf = try dev.buffer(16, mtl.ResourceOptions.shared);
        defer nslots_buf.deinit();
        std.mem.writeInt(u32, nslots_buf.contents()[0..4], plan.nslots, .little);

        const pairs_buf = try dev.buffer(plan.pairs.len * 4, mtl.ResourceOptions.shared);
        defer pairs_buf.deinit();
        @memcpy(pairs_buf.contents()[0 .. plan.pairs.len * 4], std.mem.sliceAsBytes(plan.pairs));

        const wts_buf = try dev.buffer(wts.len * 4, mtl.ResourceOptions.shared);
        defer wts_buf.deinit();
        @memcpy(wts_buf.contents()[0 .. wts.len * 4], std.mem.sliceAsBytes(wts));

        const act_buf = try dev.buffer(total * I * 2, mtl.ResourceOptions.shared);
        defer act_buf.deinit();
        const eout_buf = try dev.buffer(total * D * 2, mtl.ResourceOptions.shared);
        defer eout_buf.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.tfq5_dsv41.encodeMoe(&p, enc, &lyr, .{ .buf = x_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = act_buf }, .{ .buf = eout_buf }, R, K, limit);
        enc.end();
        cb.commit();
        cb.wait();

        const got_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, eout_buf.contents()[0 .. total * D * 2]));
        const got_f32 = try gpa.alloc(f32, total * D);
        defer gpa.free(got_f32);
        for (got_bf16, 0..) |b, i| got_f32[i] = bf16ToF32(b);

        const ref_f64 = try gpa.alloc(f64, total * D);
        defer gpa.free(ref_f64);
        var yg: [I]f64 = undefined;
        var yu: [I]f64 = undefined;
        var act_f32: [I]f32 = undefined;
        var yd: [D]f64 = undefined;

        for (0..plan.nslots) |s_idx| {
            const e = plan.slots[s_idx * 3 + 0];
            const first = plan.slots[s_idx * 3 + 1];
            const cnt = plan.slots[s_idx * 3 + 2];
            const em = metas[e];
            const gu_words = try tfq5.tensorU32Words(I, D, em.gate_rate_x2);
            const dn_words = try tfq5.tensorU32Words(D, I, em.down_rate_x2);
            const gu_sc = tfq5.matScales(I, D);
            const dn_sc = tfq5.matScales(D, I);
            for (0..cnt) |r| {
                const pos = first + r;
                const pair = plan.pairs[pos];
                const src = pair / K;
                try tfq5.matvecRef(words_list.items[@intCast(em.gate_word_off)..][0..gu_words], scales_list.items[em.gate_sc_off..][0..gu_sc], I, D, em.gate_rate_x2, &pw.lut_fp16, susv_list.items[em.gate_su_off..][0..D], susv_list.items[em.gate_sv_off..][0..I], x_f32[src * D ..][0..D], &yg);
                try tfq5.matvecRef(words_list.items[@intCast(em.up_word_off)..][0..gu_words], scales_list.items[em.up_sc_off..][0..gu_sc], I, D, em.up_rate_x2, &pw.lut_fp16, susv_list.items[em.up_su_off..][0..D], susv_list.items[em.up_sv_off..][0..I], x_f32[src * D ..][0..D], &yu);
                for (0..I) |j| {
                    const a_val: f16 = @floatCast(clampedSwiglu(yg[j], yu[j], limit));
                    act_f32[j] = @floatCast(a_val);
                }
                try tfq5.matvecRef(words_list.items[@intCast(em.down_word_off)..][0..dn_words], scales_list.items[em.down_sc_off..][0..dn_sc], D, I, em.down_rate_x2, &pw.lut_fp16, susv_list.items[em.down_su_off..][0..I], susv_list.items[em.down_sv_off..][0..D], &act_f32, &yd);
                for (0..D) |j| ref_f64[pos * D + j] = yd[j] * wts[pair];
            }
        }
        const st = computeSqnrDb(ref_f64, got_f32);
        std.debug.print("[TFQ5 Metal parity R={d:2} nax={}] SQNR={d:.2} dB max_abs={d:.5}\n", .{ R, p.has_nax and R >= 16, st.sqnr, st.max_abs });
        try testing.expect(st.sqnr > 46.0);
    }
}

test "FITQ v1.0 direct Metal MoE parity (decode R=3 and prefill R=20, mixed codes t2p5/t3/t3p5/t4 + rot_in=256/rot_out=128)" {
    const gpa = testing.allocator;
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();

    const E: u32 = 4;
    const D: u32 = 256;
    const I: u32 = 256;
    const K: u32 = 2;
    const limit: f32 = 10.0;
    const codes = [E]fitq.CodeType{ .t2p5, .t3, .t3p5, .t4 };

    var p = try dsv41_metal.fitq_dsv41.Pipelines.load(dev, 64, D, I, K);
    defer p.deinit();

    var rng: u64 = 0x46495451_87654321;
    var payload_u: std.ArrayList(u32) = .empty;
    defer payload_u.deinit(gpa);
    const align16 = struct {
        fn pad(list: *std.ArrayList(u32), a: std.mem.Allocator) !void {
            while ((list.items.len * 4) % 64 != 0) try list.append(a, 0);
        }
    }.pad;

    // Shared input sign vector for gate_up [D] -> D/32 u32 words
    const shared_sin_off: u64 = payload_u.items.len;
    for (0..(D / 32)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
    try align16(&payload_u, gpa);

    var metas: [E]dsv41_metal.fitq_dsv41.ExpertMeta = undefined;
    for (0..E) |e| {
        const code = codes[e];
        const cs = fitq.codeSpec(code);
        const gu_tiles = (2 * I / 16) * (D / 16);
        const dn_tiles = (D / 16) * (I / 16);

        const gu_st_off: u64 = payload_u.items.len;
        for (0..(gu_tiles * cs.w_words)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
        try align16(&payload_u, gpa);

        const gu_sr_half_off: u64 = payload_u.items.len * 2;
        for (0..I) |_| {
            const h0 = f32ToF16Bits(randUniform(&rng, 0.05, 0.12));
            const h1 = f32ToF16Bits(randUniform(&rng, 0.05, 0.12));
            try payload_u.append(gpa, @as(u32, h0) | (@as(u32, h1) << 16));
        }
        try align16(&payload_u, gpa);

        const gu_os_off: u64 = payload_u.items.len;
        for (0..((2 * I) / 32)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
        try align16(&payload_u, gpa);

        const dn_sin_off: u64 = payload_u.items.len;
        for (0..(I / 32)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
        try align16(&payload_u, gpa);

        const dn_st_off: u64 = payload_u.items.len;
        for (0..(dn_tiles * cs.w_words)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
        try align16(&payload_u, gpa);

        const dn_sr_half_off: u64 = payload_u.items.len * 2;
        for (0..(D / 2)) |_| {
            const h0 = f32ToF16Bits(randUniform(&rng, 0.05, 0.12));
            const h1 = f32ToF16Bits(randUniform(&rng, 0.05, 0.12));
            try payload_u.append(gpa, @as(u32, h0) | (@as(u32, h1) << 16));
        }
        try align16(&payload_u, gpa);

        const dn_os_off: u64 = payload_u.items.len;
        for (0..(D / 32)) |_| try payload_u.append(gpa, @truncate(splitmix64(&rng)));
        try align16(&payload_u, gpa);

        const unit_val: f32 = if (cs.is_split) 0.125 else 0.025;
        metas[e] = .{
            .gu_streams_word_off = gu_st_off,
            .gu_srow_half_off = gu_sr_half_off,
            .gu_out_signs_word_off = gu_os_off,
            .gu_sign_in_word_off = shared_sin_off,
            .dn_streams_word_off = dn_st_off,
            .dn_srow_half_off = dn_sr_half_off,
            .dn_out_signs_word_off = dn_os_off,
            .dn_sign_in_word_off = dn_sin_off,
            .gu_unit = unit_val,
            .dn_unit = unit_val,
            .gu_code = @intFromEnum(code),
            .dn_code = @intFromEnum(code),
            .gu_rot_in = D,
            .gu_rot_out = 128,
            .dn_rot_in = I,
            .dn_rot_out = 128,
        };
    }

    const pay_buf = try dev.buffer(payload_u.items.len * 4, mtl.ResourceOptions.shared);
    defer pay_buf.deinit();
    @memcpy(pay_buf.contents()[0 .. payload_u.items.len * 4], std.mem.sliceAsBytes(payload_u.items));

    const meta_buf = try dev.buffer(@sizeOf(@TypeOf(metas)), mtl.ResourceOptions.shared);
    defer meta_buf.deinit();
    @memcpy(meta_buf.contents()[0..@sizeOf(@TypeOf(metas))], std.mem.asBytes(&metas));

    const pay_h: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(payload_u.items)));

    const lyr: dsv41_metal.fitq_dsv41.Layer = .{
        .layer = 0,
        .payload = .{ .buf = pay_buf },
        .metas = .{ .buf = meta_buf },
        .shared_sign_in_word_off = shared_sin_off,
        .shared_rot_in = D,
        .num_experts = E,
        .dims = D,
        .inter = I,
    };

    for ([_]u32{ 3, 20 }) |R| {
        const total = @as(usize, R) * K;
        const x_bf16 = try gpa.alloc(u16, @as(usize, R) * D);
        defer gpa.free(x_bf16);
        const x_f32 = try gpa.alloc(f32, @as(usize, R) * D);
        defer gpa.free(x_f32);
        for (0..x_bf16.len) |i| {
            x_bf16[i] = f32ToBf16(randUniform(&rng, -1.0, 1.0));
            x_f32[i] = bf16ToF32(x_bf16[i]);
        }

        const picks = try gpa.alloc(u32, total);
        defer gpa.free(picks);
        const wts = try gpa.alloc(f32, total);
        defer gpa.free(wts);
        for (0..R) |r| {
            picks[r * K + 0] = @intCast(r % E);
            picks[r * K + 1] = @intCast((r + 1) % E);
            wts[r * K + 0] = 0.65;
            wts[r * K + 1] = 0.35;
        }
        const plan = try buildPlan(gpa, picks, R, E, K);
        defer gpa.free(plan.slots);
        defer gpa.free(plan.pairs);

        const x_buf = try dev.buffer(x_bf16.len * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        @memcpy(x_buf.contents()[0 .. x_bf16.len * 2], std.mem.sliceAsBytes(x_bf16));

        const slots_buf = try dev.buffer(plan.slots.len * 4, mtl.ResourceOptions.shared);
        defer slots_buf.deinit();
        @memcpy(slots_buf.contents()[0 .. plan.slots.len * 4], std.mem.sliceAsBytes(plan.slots));

        const nslots_buf = try dev.buffer(16, mtl.ResourceOptions.shared);
        defer nslots_buf.deinit();
        std.mem.writeInt(u32, nslots_buf.contents()[0..4], plan.nslots, .little);

        const pairs_buf = try dev.buffer(plan.pairs.len * 4, mtl.ResourceOptions.shared);
        defer pairs_buf.deinit();
        @memcpy(pairs_buf.contents()[0 .. plan.pairs.len * 4], std.mem.sliceAsBytes(plan.pairs));

        const wts_buf = try dev.buffer(wts.len * 4, mtl.ResourceOptions.shared);
        defer wts_buf.deinit();
        @memcpy(wts_buf.contents()[0 .. wts.len * 4], std.mem.sliceAsBytes(wts));

        const act_buf = try dev.buffer(total * I * 2, mtl.ResourceOptions.shared);
        defer act_buf.deinit();
        const eout_buf = try dev.buffer(total * D * 2, mtl.ResourceOptions.shared);
        defer eout_buf.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.fitq_dsv41.encodeMoe(&p, enc, &lyr, .{ .buf = x_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = act_buf }, .{ .buf = eout_buf }, R, K, limit);
        enc.end();
        cb.commit();
        cb.wait();

        const got_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, eout_buf.contents()[0 .. total * D * 2]));
        const got_f32 = try gpa.alloc(f32, total * D);
        defer gpa.free(got_f32);
        for (got_bf16, 0..) |b, i| got_f32[i] = bf16ToF32(b);

        // Exact FITQ §9.2/§9.3 CPU reference
        const ref_f64 = try gpa.alloc(f64, total * D);
        defer gpa.free(ref_f64);
        var y_gu: [2 * I]f32 = undefined;
        var act_f32: [I]f32 = undefined;
        var y_dn: [D]f32 = undefined;

        for (0..plan.nslots) |s_idx| {
            const e = plan.slots[s_idx * 3 + 0];
            const first = plan.slots[s_idx * 3 + 1];
            const cnt = plan.slots[s_idx * 3 + 2];
            const em = metas[e];
            const code: fitq.CodeType = @enumFromInt(em.gu_code);
            const cs = fitq.codeSpec(code);
            const gu_q = try gpa.alloc(u8, 2 * I * D);
            defer gpa.free(gu_q);
            const dn_q = try gpa.alloc(u8, D * I);
            defer gpa.free(dn_q);
            // Decode 16x16 tiles into row-major q
            for (0..(2 * I / 16)) |tr| {
                for (0..(D / 16)) |tc| {
                    var tile_q: [256]u8 = undefined;
                    const off: usize = @intCast(em.gu_streams_word_off + (tr * (D / 16) + tc) * cs.w_words);
                    try fitq.decodeTile(payload_u.items[off..][0..cs.w_words], code, &tile_q);
                    for (0..16) |lr| @memcpy(gu_q[(tr * 16 + lr) * D + tc * 16 ..][0..16], tile_q[lr * 16 ..][0..16]);
                }
            }
            for (0..(D / 16)) |tr| {
                for (0..(I / 16)) |tc| {
                    var tile_q: [256]u8 = undefined;
                    const off: usize = @intCast(em.dn_streams_word_off + (tr * (I / 16) + tc) * cs.w_words);
                    try fitq.decodeTile(payload_u.items[off..][0..cs.w_words], code, &tile_q);
                    for (0..16) |lr| @memcpy(dn_q[(tr * 16 + lr) * I + tc * 16 ..][0..16], tile_q[lr * 16 ..][0..16]);
                }
            }

            const gu_srow = pay_h[@intCast(em.gu_srow_half_off)..][0 .. 2 * I];
            const gu_sin = payload_u.items[@intCast(em.gu_sign_in_word_off)..][0 .. D / 32];
            const gu_os = payload_u.items[@intCast(em.gu_out_signs_word_off)..][0 .. (2 * I) / 32];
            const dn_srow = pay_h[@intCast(em.dn_srow_half_off)..][0..D];
            const dn_sin = payload_u.items[@intCast(em.dn_sign_in_word_off)..][0 .. I / 32];
            const dn_os = payload_u.items[@intCast(em.dn_out_signs_word_off)..][0 .. D / 32];

            for (0..cnt) |r| {
                const pos = first + r;
                const pair = plan.pairs[pos];
                const src = pair / K;
                try fitq.matvecA8Ref(gu_q, 2 * I, D, code, em.gu_unit, gu_srow, gu_sin, em.gu_rot_in, gu_os, em.gu_rot_out, x_f32[src * D ..][0..D], &y_gu);
                for (0..I) |j| {
                    act_f32[j] = bf16ToF32(f32ToBf16(@floatCast(clampedSwiglu(y_gu[j], y_gu[I + j], limit))));
                }
                try fitq.matvecA8Ref(dn_q, D, I, code, em.dn_unit, dn_srow, dn_sin, em.dn_rot_in, dn_os, em.dn_rot_out, &act_f32, &y_dn);
                for (0..D) |j| ref_f64[pos * D + j] = @as(f64, y_dn[j]) * wts[pair];
            }
        }
        const st = computeSqnrDb(ref_f64, got_f32);
        std.debug.print("[FITQ Metal parity R={d:2} nax={}] SQNR={d:.2} dB max_abs={d:.5}\n", .{ R, p.has_nax and R >= 16, st.sqnr, st.max_abs });
        try testing.expect(st.sqnr > 46.0);
    }
}
