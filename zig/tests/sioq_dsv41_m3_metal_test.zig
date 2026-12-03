//! Live Apple M1/M2/M3/M4 (and M5 forced-M3) Metal 3.2 GPU parity & microbenchmark tests for SIOQ v0.6.3.
//! Zero Metal 4.1 / NAX dependencies; runs safely (< 350 MiB VRAM) on Apple M3 Ultra and M5 Ultra!
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("sioq_format");
const dsv41_metal = @import("dsv41_metal");
const h = @import("sioq_metal_helpers.zig");

const testing = std.testing;

const RowMajorMxfp4 = struct {
    data: []u8,
    scales_wire: []u8,
    w_exact: []f32,
    raw_ue: bool,

    fn deinit(self: *RowMajorMxfp4, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
        gpa.free(self.scales_wire);
        gpa.free(self.w_exact);
    }
};

fn makeRowMajorMxfp4(gpa: std.mem.Allocator, rng: *u64, E: u32, N: u32, K: u32, raw_ue: bool) !RowMajorMxfp4 {
    const g32 = K / 32;
    const expert_bytes = @as(usize, N) * (K / 2);
    const data = try gpa.alloc(u8, @as(usize, E) * expert_bytes);
    errdefer gpa.free(data);
    const num_scales = @as(usize, E) * N * g32;
    const raw_scales = try gpa.alloc(u8, num_scales);
    defer gpa.free(raw_scales);
    const w_exact = try gpa.alloc(f32, @as(usize, E) * N * K);
    errdefer gpa.free(w_exact);

    for (0..E) |e| {
        for (0..N) |n| {
            for (0..g32) |g| {
                const r = h.splitmix64(rng);
                const sc_code: u8 = switch (r % 16) {
                    0...7 => 121,
                    8...11 => 122,
                    12...14 => 123,
                    else => @intCast(118 + ((r >> 8) % 7)),
                };
                raw_scales[(e * N + n) * g32 + g] = sc_code;
                const sc_f32 = fmt.ue8m0ToF32(sc_code);
                const row_off = e * expert_bytes + n * (K / 2) + g * 16;
                for (0..16) |p| {
                    const nib0: u4 = @truncate(h.splitmix64(rng) & 0xF);
                    const nib1: u4 = @truncate(h.splitmix64(rng) & 0xF);
                    data[row_off + p] = @as(u8, nib0) | (@as(u8, nib1) << 4);
                    w_exact[(e * N + n) * K + g * 32 + p * 2 + 0] = h.fp4E2m1ToF32(nib0) * sc_f32;
                    w_exact[(e * N + n) * K + g * 32 + p * 2 + 1] = h.fp4E2m1ToF32(nib1) * sc_f32;
                }
            }
        }
    }

    const scales_wire = if (raw_ue) blk: {
        break :blk try gpa.dupe(u8, raw_scales);
    } else blk: {
        var packed_ue = try fmt.ue8m0Pack(gpa, raw_scales, null);
        defer packed_ue.deinit();
        if (packed_ue.is_raw) return error.ExpectedCompressedUe8m0;
        break :blk try fmt.ue8m0Serialize(gpa, &packed_ue);
    };
    return .{ .data = data, .scales_wire = scales_wire, .w_exact = w_exact, .raw_ue = raw_ue };
}

fn makeLayerViewFromBufs(
    device: mtl.Device,
    w1: *const RowMajorMxfp4,
    w3: *const RowMajorMxfp4,
    w2: *const RowMajorMxfp4,
    E: u32,
    H: u32,
    W: u32,
    bufs_out: *[6]mtl.Buffer,
) !dsv41_metal.sioq_weights.Layer {
    const shared = mtl.ResourceOptions.shared;
    const views_in = [3]*const RowMajorMxfp4{ w1, w3, w2 };
    const dims = [3][2]u32{ .{ W, H }, .{ W, H }, .{ H, W } };
    var tvs: [3]dsv41_metal.sioq_weights.TensorView = undefined;
    for (views_in, dims, 0..) |src, d, idx| {
        const b_data = try device.buffer(src.data.len, shared);
        @memcpy(b_data.contents()[0..src.data.len], src.data);
        const b_sc = try device.buffer(src.scales_wire.len, shared);
        @memcpy(b_sc.contents()[0..src.scales_wire.len], src.scales_wire);
        bufs_out[idx * 2 + 0] = b_data;
        bufs_out[idx * 2 + 1] = b_sc;

        var tv: dsv41_metal.sioq_weights.TensorView = .{
            .tier = .native_mxfp4,
            .rate_q4 = 0,
            .rows = d[0],
            .cols = d[1],
            .num_experts = E,
            .stride_expert = d[0] * (d[1] / 2),
            .flags = dsv41_metal.sioq_weights.flag_row_major_fp4 | (if (src.raw_ue) dsv41_metal.sioq_weights.flag_raw_ue8m0 else 0),
            .data = .{ .buf = b_data },
            .scales = .{ .buf = b_sc },
        };
        if (!src.raw_ue) {
            const num_sc = @as(usize, E) * d[0] * (d[1] / 32);
            const hdr = fmt.ue8m0ParseHeader(src.scales_wire, num_sc, 0, .ue8m0_top3_pack);
            tv.ue8m0_dict = hdr.dict;
            tv.ue8m0_words_off = hdr.words_off;
            tv.ue8m0_sb_off = hdr.sb_off;
            tv.ue8m0_exc_off = hdr.exc_off;
        }
        tvs[idx] = tv;
    }
    return .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = tvs[0],
        .w3_experts = tvs[1],
        .w2_experts = tvs[2],
    };
}

test "Live Metal 3.2 M3/M4 GPU: SIOQ v0.6.3 vec16 Decode, sgm32x64 Prefill, Hybrid, I8H/FP4H Heads & Top-K Parity" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    // Load SIOQ pipelines; force M3 non-NAX path even if executed on M5 Ultra so both M3 and M5 test Metal 3.2!
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const orig_has_nax = nx.has_nax;
    nx.has_nax = false;
    defer nx.has_nax = orig_has_nax;

    std.debug.print("\n[M3/M4 Metal 3.2 Parity] GPU tensorUnits={} (testing has_nax=false pure Metal 3.2 path)\n", .{device.tensorUnits()});

    const E: u32 = 4;
    const H: u32 = 256;
    const W: u32 = 192; // Non-power-of-two multiple of 64 to exercise N-tiling
    const topk: u32 = 2;
    const lim: f32 = 7.0;
    const shared = mtl.ResourceOptions.shared;

    // 1. Test BOTH Top-3 packed UE8M0 AND raw UE8M0 across:
    //    - vec16 decode (R=4)
    //    - sgm32x64 prefill (R=45 -> partial M-tiles nr=32 and nr=13!)
    //    - hybrid decode (R=24 -> splits small slots to vec16 and heavy slots to sgm32x64!)
    for ([_]bool{ false, true }) |raw_ue| {
        var rng: u64 = if (raw_ue) 0x3333000011112222 else 0x33330000AABBCCDD;
        var w1 = try makeRowMajorMxfp4(gpa, &rng, E, W, H, raw_ue);
        defer w1.deinit(gpa);
        var w3 = try makeRowMajorMxfp4(gpa, &rng, E, W, H, raw_ue);
        defer w3.deinit(gpa);
        var w2 = try makeRowMajorMxfp4(gpa, &rng, E, H, W, raw_ue);
        defer w2.deinit(gpa);

        var wbufs: [6]mtl.Buffer = undefined;
        const nl = try makeLayerViewFromBufs(device, &w1, &w3, &w2, E, H, W, &wbufs);
        defer for (wbufs) |b| b.deinit();

        for ([_]struct { name: []const u8, R: u32, mode: enum { dec_vec16, pf_sgm, dec_hybrid } }{
            .{ .name = "dec_vec16", .R = 4, .mode = .dec_vec16 },
            .{ .name = "pf_sgm32x64", .R = 45, .mode = .pf_sgm },
            .{ .name = "dec_hybrid", .R = 24, .mode = .dec_hybrid },
        }) |tc| {
            const R = tc.R;
            const total_slots = R * topk;

            const hn2_buf = try device.buffer(@as(usize, R) * H * 2, shared);
            defer hn2_buf.deinit();
            const hn2_f32 = try gpa.alloc(f32, @as(usize, R) * H);
            defer gpa.free(hn2_f32);
            for (0..@as(usize, R) * H) |i| {
                const b = h.f32ToBf16(h.randUniform(&rng, 0.75));
                hn2_buf.slice(u16, @as(usize, R) * H)[i] = b;
                hn2_f32[i] = h.bf16ToF32(b);
            }

            // Build skewed routing so hybrid exercises BOTH cnt < thresh (expert 0,1) and cnt >= thresh (expert 2,3)
            var counts = [_]u32{ 0, 0, 0, 0 };
            const pick_e = try gpa.alloc(u32, total_slots);
            defer gpa.free(pick_e);
            const route_wts = try gpa.alloc(f32, total_slots);
            defer gpa.free(route_wts);
            for (0..R) |r| {
                const e0: u32 = if (tc.mode == .dec_hybrid and r >= 2) 2 else @intCast(r % E);
                const e1: u32 = if (tc.mode == .dec_hybrid and r >= 3) 3 else @intCast((r + 1) % E);
                pick_e[r * topk + 0] = e0;
                pick_e[r * topk + 1] = e1;
                counts[e0] += 1;
                counts[e1] += 1;
                route_wts[r * topk + 0] = 0.62;
                route_wts[r * topk + 1] = 0.38;
            }

            const slots_buf = try device.buffer(@as(usize, E) * 12, shared);
            defer slots_buf.deinit();
            const nslots_buf = try device.buffer(4, shared);
            defer nslots_buf.deinit();
            const pairs_buf = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer pairs_buf.deinit();
            const wts_buf = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer wts_buf.deinit();
            @memcpy(wts_buf.slice(f32, total_slots), route_wts);

            var nslots: u32 = 0;
            var cursor: u32 = 0;
            var e_off = [_]u32{ 0, 0, 0, 0 };
            const slots_u32 = slots_buf.slice(u32, @as(usize, E) * 3);
            for (0..E) |e| {
                if (counts[e] > 0) {
                    slots_u32[nslots * 3 + 0] = @intCast(e);
                    slots_u32[nslots * 3 + 1] = cursor;
                    slots_u32[nslots * 3 + 2] = counts[e];
                    e_off[e] = cursor;
                    cursor += counts[e];
                    nslots += 1;
                }
            }
            nslots_buf.slice(u32, 1)[0] = nslots;
            const pairs_u32 = pairs_buf.slice(u32, total_slots);
            var e_cur = e_off;
            for (0..total_slots) |pi| {
                const e = pick_e[pi];
                pairs_u32[e_cur[e]] = @intCast(pi);
                e_cur[e] += 1;
            }

            const act_buf = try device.buffer(@as(usize, total_slots) * W * 2, shared);
            defer act_buf.deinit();
            const eout_buf = try device.buffer(@as(usize, total_slots) * H * 2, shared);
            defer eout_buf.deinit();
            const xtiles_buf = try device.buffer(1024 * 16, shared);
            defer xtiles_buf.deinit();
            @memset(act_buf.contents()[0 .. @as(usize, total_slots) * W * 2], 0);
            @memset(eout_buf.contents()[0 .. @as(usize, total_slots) * H * 2], 0);

            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            switch (tc.mode) {
                .dec_vec16 => {
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = act_buf }, R, topk, E, lim, false, false, false);
                    enc.barrier();
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = act_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_buf }, R, topk, E, false, false);
                },
                .dec_hybrid => {
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = act_buf }, R, topk, E, lim, false, true, false);
                    enc.barrier();
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = act_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_buf }, R, topk, E, false, true);
                },
                .pf_sgm => {
                    dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = xtiles_buf }, .{ .buf = act_buf }, .{ .buf = eout_buf }, R, topk, lim);
                },
            }
            enc.end();
            cb.commit();
            cb.wait();

            // Exact CPU FP64 reference
            const ref_eout = try gpa.alloc(f64, @as(usize, total_slots) * H);
            defer gpa.free(ref_eout);
            const got_eout = try gpa.alloc(f32, @as(usize, total_slots) * H);
            defer gpa.free(got_eout);
            const eout_u16 = eout_buf.slice(u16, @as(usize, total_slots) * H);
            for (0..@as(usize, total_slots) * H) |i| got_eout[i] = h.bf16ToF32(eout_u16[i]);

            const act_ref = try gpa.alloc(f64, W);
            defer gpa.free(act_ref);
            for (0..total_slots) |pos| {
                const pair = pairs_u32[pos];
                const row = pair / topk;
                const e = pick_e[pair];
                const wt: f64 = route_wts[pair];
                for (0..W) |n| {
                    var g_acc: f64 = 0;
                    var u_acc: f64 = 0;
                    for (0..H) |k| {
                        const xv: f64 = hn2_f32[row * H + k];
                        g_acc += xv * @as(f64, w1.w_exact[(e * W + n) * H + k]);
                        u_acc += xv * @as(f64, w3.w_exact[(e * W + n) * H + k]);
                    }
                    act_ref[n] = @as(f64, @floatCast(@as(f16, @floatCast(h.swigluRef(g_acc, u_acc, lim)))));
                }
                for (0..H) |n| {
                    var d_acc: f64 = 0;
                    for (0..W) |k| d_acc += act_ref[k] * @as(f64, w2.w_exact[(e * H + n) * W + k]);
                    ref_eout[pos * H + n] = d_acc * wt;
                }
            }

            const st = h.computeSnrDb(ref_eout, got_eout);
            std.debug.print("  [M3 {s:11} raw_ue={s:5} R={d:2}] SNR={d:.2} dB, max_abs={d:.5}\n", .{
                tc.name, if (raw_ue) "true" else "false", R, st.snr_db, st.max_abs,
            });
            try testing.expect(st.snr_db > 48.0);
        }
    }

    // 2. Test M3 zero-copy INT8 head (`m3_i8h_vec16_dec_f32`), FP4H head (`m3_fp4h_vec16_dec_f32`), and GPU Top-K (`m3_topk_cand_extract`)!
    {
        var rng: u64 = 0x18F40000DEADBEEF;
        const R_h: u32 = 3;
        const K_h: u32 = 256;
        const V_h: u32 = 2048;
        const G_h: u32 = K_h / 32;

        const x_buf = try device.buffer(@as(usize, R_h) * K_h * 2, shared);
        defer x_buf.deinit();
        const x_f32 = try gpa.alloc(f32, @as(usize, R_h) * K_h);
        defer gpa.free(x_f32);
        for (0..@as(usize, R_h) * K_h) |i| {
            const b = h.f32ToBf16(h.randUniform(&rng, 0.8));
            x_buf.slice(u16, @as(usize, R_h) * K_h)[i] = b;
            x_f32[i] = h.bf16ToF32(b);
        }

        // INT8 head
        const wi8_buf = try device.buffer(@as(usize, V_h) * K_h, shared);
        defer wi8_buf.deinit();
        const si8_buf = try device.buffer(@as(usize, V_h / 32) * G_h * 32 * 2, shared);
        defer si8_buf.deinit();
        const yi8_buf = try device.buffer(@as(usize, R_h) * V_h * 4, shared);
        defer yi8_buf.deinit();
        for (wi8_buf.contents()[0 .. @as(usize, V_h) * K_h]) |*b| {
            const v: i8 = @intCast(@as(i32, @intCast(h.splitmix64(&rng) % 255)) - 127);
            b.* = @bitCast(v);
        }
        for (si8_buf.slice(u16, @as(usize, V_h / 32) * G_h * 32)) |*s| {
            s.* = h.f32ToF16Bits(0.002 + @abs(h.randUniform(&rng, 0.01)));
        }

        // FP4H head
        const wfp4_buf = try device.buffer(@as(usize, V_h) * (K_h / 2), shared);
        defer wfp4_buf.deinit();
        const sfp4_buf = try device.buffer(@as(usize, V_h / 32) * G_h * 32 * 2, shared);
        defer sfp4_buf.deinit();
        const yfp4_buf = try device.buffer(@as(usize, R_h) * V_h * 4, shared);
        defer yfp4_buf.deinit();
        for (wfp4_buf.contents()[0 .. @as(usize, V_h) * (K_h / 2)]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (sfp4_buf.slice(u16, @as(usize, V_h / 32) * G_h * 32)) |*s| {
            s.* = h.f32ToF16Bits(0.01 + @abs(h.randUniform(&rng, 0.05)));
        }

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = x_buf }, .{ .buf = wi8_buf }, .{ .buf = si8_buf }, .{ .buf = yi8_buf }, K_h, V_h, R_h);
        dsv41_metal.sioq_ops.encodeL0Fp4hVec16DecF32(&nx, enc, .{ .buf = x_buf }, .{ .buf = wfp4_buf }, .{ .buf = sfp4_buf }, .{ .buf = yfp4_buf }, K_h, V_h, R_h);
        enc.barrier();
        dsv41_metal.sioq_ops.encodeDsv41TopkCandExtract(&nx, enc, .{ .buf = yi8_buf }, R_h, V_h, 16);
        enc.end();
        cb.commit();
        cb.wait();

        var max_i8_err: f64 = 0;
        var max_fp4_err: f64 = 0;
        const wi8_bytes = wi8_buf.contents();
        const si8_u16 = si8_buf.slice(u16, @as(usize, V_h / 32) * G_h * 32);
        const wfp4_bytes = wfp4_buf.contents();
        const sfp4_u16 = sfp4_buf.slice(u16, @as(usize, V_h / 32) * G_h * 32);
        const yi8_out = yi8_buf.slice(f32, @as(usize, R_h) * V_h);
        const yfp4_out = yfp4_buf.slice(f32, @as(usize, R_h) * V_h);

        for (0..R_h) |r| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: u32 = 0;
            for (0..V_h) |n| {
                var acc_i8: f64 = 0;
                var acc_fp4: f64 = 0;
                for (0..G_h) |g| {
                    const sc_i8: f64 = h.f16BitsToF32(si8_u16[(n >> 5) * G_h * 32 + g * 32 + (n & 31)]);
                    const sc_fp4: f64 = h.f16BitsToF32(sfp4_u16[(n >> 5) * G_h * 32 + g * 32 + (n & 31)]);
                    var gi8: f64 = 0;
                    var gfp4: f64 = 0;
                    for (0..32) |j| {
                        const xv: f64 = x_f32[r * K_h + g * 32 + j];
                        const q8: i8 = @bitCast(wi8_bytes[n * K_h + g * 32 + j]);
                        gi8 += xv * @as(f64, @floatFromInt(q8));
                        const pb = wfp4_bytes[n * (K_h / 2) + g * 16 + (j >> 1)];
                        const nib: u4 = if ((j & 1) == 0) @truncate(pb & 0xF) else @truncate(pb >> 4);
                        gfp4 += xv * @as(f64, h.fp4E2m1ToF32(nib));
                    }
                    acc_i8 += gi8 * sc_i8;
                    acc_fp4 += gfp4 * sc_fp4;
                }
                const got_i8 = yi8_out[r * V_h + n];
                max_i8_err = @max(max_i8_err, @abs(acc_i8 - @as(f64, got_i8)));
                max_fp4_err = @max(max_fp4_err, @abs(acc_fp4 - @as(f64, yfp4_out[r * V_h + n])));
                if (got_i8 > best_v) {
                    best_v = got_i8;
                    best_i = @intCast(n);
                }
            }
            const cnt = dsv41_metal.sioq_ops.sampleCandCount(&nx, r);
            try testing.expectEqual(@as(u32, 16), cnt);
            const top_id = dsv41_metal.sioq_ops.sampleCandIds(&nx, r, cnt)[0];
            try testing.expectEqual(best_i, top_id);
        }
        std.debug.print("  [M3 Heads + Top-K] i8h max_err={e:.2}, fp4h max_err={e:.2}, topk_cand exact=PASS\n", .{ max_i8_err, max_fp4_err });
        try testing.expect(max_i8_err < 1e-3);
        try testing.expect(max_fp4_err < 1e-3);
    }
}

test "Live Metal 3.2 M3/M4 GPU: Real DSV4.1-Flash Shapes Microbenchmark (Decode vec16 + Prefill sgm32x64 + I8H)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const orig_has_nax = nx.has_nax;
    nx.has_nax = false;
    defer nx.has_nax = orig_has_nax;

    const priv = mtl.ResourceOptions.private;
    const shared = mtl.ResourceOptions.shared;

    // Exact DeepSeek-V4.1-Flash routed MoE dimensions: H=5120, W=2304, topk=6
    // Use E=12 experts (fits 205 MiB private VRAM, zero impact on any concurrent workload!)
    const E: u32 = 12;
    const H: u32 = 5120;
    const W: u32 = 2304;
    const topk: u32 = 6;

    const w1_stride: usize = @as(usize, W) * (H / 2); // 5.90 MiB/expert
    const w2_stride: usize = @as(usize, H) * (W / 2); // 5.90 MiB/expert
    const sc_up_bytes: usize = @as(usize, E) * W * (H / 32);
    const sc_dn_bytes: usize = @as(usize, E) * H * (W / 32);

    const b_w1 = try device.buffer(@as(usize, E) * w1_stride, priv);
    defer b_w1.deinit();
    const b_w3 = try device.buffer(@as(usize, E) * w1_stride, priv);
    defer b_w3.deinit();
    const b_w2 = try device.buffer(@as(usize, E) * w2_stride, priv);
    defer b_w2.deinit();
    const b_s1 = try device.buffer(sc_up_bytes, priv);
    defer b_s1.deinit();
    const b_s3 = try device.buffer(sc_up_bytes, priv);
    defer b_s3.deinit();
    const b_s2 = try device.buffer(sc_dn_bytes, priv);
    defer b_s2.deinit();

    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{
            .tier = .native_mxfp4,
            .rate_q4 = 0,
            .rows = W,
            .cols = H,
            .num_experts = E,
            .stride_expert = @intCast(w1_stride),
            .flags = dsv41_metal.sioq_weights.flag_row_major_fp4 | dsv41_metal.sioq_weights.flag_raw_ue8m0,
            .data = .{ .buf = b_w1 },
            .scales = .{ .buf = b_s1 },
        },
        .w3_experts = .{
            .tier = .native_mxfp4,
            .rate_q4 = 0,
            .rows = W,
            .cols = H,
            .num_experts = E,
            .stride_expert = @intCast(w1_stride),
            .flags = dsv41_metal.sioq_weights.flag_row_major_fp4 | dsv41_metal.sioq_weights.flag_raw_ue8m0,
            .data = .{ .buf = b_w3 },
            .scales = .{ .buf = b_s3 },
        },
        .w2_experts = .{
            .tier = .native_mxfp4,
            .rate_q4 = 0,
            .rows = H,
            .cols = W,
            .num_experts = E,
            .stride_expert = @intCast(w2_stride),
            .flags = dsv41_metal.sioq_weights.flag_row_major_fp4 | dsv41_metal.sioq_weights.flag_raw_ue8m0,
            .data = .{ .buf = b_w2 },
            .scales = .{ .buf = b_s2 },
        },
    };

    const max_R: u32 = 512;
    const max_S: u32 = max_R * topk;
    const b_x = try device.buffer(@as(usize, max_R) * H * 2, shared);
    defer b_x.deinit();
    const b_act = try device.buffer(@as(usize, max_S) * W * 2, priv);
    defer b_act.deinit();
    const b_eout = try device.buffer(@as(usize, max_S) * H * 2, priv);
    defer b_eout.deinit();
    const b_slots = try device.buffer(@as(usize, E) * 12, shared);
    defer b_slots.deinit();
    const b_nslots = try device.buffer(4, shared);
    defer b_nslots.deinit();
    const b_pairs = try device.buffer(@as(usize, max_S) * 4, shared);
    defer b_pairs.deinit();
    const b_wts = try device.buffer(@as(usize, max_S) * 4, shared);
    defer b_wts.deinit();
    const b_xtiles = try device.buffer(4096 * 16, priv);
    defer b_xtiles.deinit();

    @memset(b_x.contents()[0 .. @as(usize, max_R) * H * 2], 0);
    for (b_wts.slice(f32, max_S)) |*w| w.* = 1.0 / 6.0;

    // A. Decode vec16 benchmark: R=1 (6 unique experts) & R=6 DSpark verify (12 unique experts, 3 rows/expert)
    for ([_]struct { R: u32, ne: u32, label: []const u8 }{
        .{ .R = 1, .ne = 6, .label = "Decode R=1 (6 exp, 106 MiB)" },
        .{ .R = 6, .ne = 12, .label = "DSpark R=6 (12 exp, 212 MiB)" },
    }) |tc| {
        const S = tc.R * topk;
        const per_e = S / tc.ne;
        const slots_u = b_slots.slice(u32, @as(usize, E) * 3);
        for (0..tc.ne) |ei| {
            slots_u[ei * 3 + 0] = @intCast(ei);
            slots_u[ei * 3 + 1] = @intCast(ei * per_e);
            slots_u[ei * 3 + 2] = per_e;
        }
        b_nslots.slice(u32, 1)[0] = tc.ne;
        const pairs_u = b_pairs.slice(u32, S);
        for (0..S) |i| pairs_u[i] = @intCast(i);

        var total_us: f64 = 0;
        const reps: usize = 10;
        const warm: usize = 3;
        for (0..reps) |it| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = b_x }, .{ .buf = b_slots }, .{ .buf = b_nslots }, .{ .buf = b_pairs }, .{ .buf = b_act }, tc.R, topk, E, 7.0, false, false, false);
            enc.barrier();
            dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = b_act }, .{ .buf = b_slots }, .{ .buf = b_nslots }, .{ .buf = b_pairs }, .{ .buf = b_wts }, .{ .buf = b_eout }, tc.R, topk, E, false, false);
            enc.end();
            cb.commit();
            cb.wait();
            if (it >= warm) total_us += cb.gpuSeconds() * 1e6;
        }
        const avg_us = total_us / @as(f64, @floatFromInt(reps - warm));
        const weight_bytes = @as(f64, @floatFromInt(tc.ne)) * @as(f64, @floatFromInt(w1_stride * 2 + w2_stride));
        const gbps = (weight_bytes / 1e9) / (avg_us / 1e6);
        std.debug.print("  [M3 MoE {s}] {d:.1} us/layer ({d:.2} ms/40L) | {d:.1} GB/s effective\n", .{
            tc.label, avg_us, avg_us * 40.0 / 1000.0, gbps,
        });
    }

    // B. Prefill sgm32x64 benchmark: R=512 (3072 slot-rows across 12 experts = 256 rows/expert)
    {
        const R: u32 = 512;
        const S: u32 = R * topk;
        const per_e: u32 = S / E;
        const slots_u = b_slots.slice(u32, @as(usize, E) * 3);
        for (0..E) |ei| {
            slots_u[ei * 3 + 0] = @intCast(ei);
            slots_u[ei * 3 + 1] = @intCast(ei * per_e);
            slots_u[ei * 3 + 2] = per_e;
        }
        b_nslots.slice(u32, 1)[0] = E;
        const pairs_u = b_pairs.slice(u32, S);
        for (0..S) |i| pairs_u[i] = @intCast(i);

        var total_us: f64 = 0;
        const reps: usize = 8;
        const warm: usize = 2;
        for (0..reps) |it| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = b_x }, .{ .buf = b_slots }, .{ .buf = b_nslots }, .{ .buf = b_pairs }, .{ .buf = b_wts }, .{ .buf = b_xtiles }, .{ .buf = b_act }, .{ .buf = b_eout }, R, topk, 7.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (it >= warm) total_us += cb.gpuSeconds() * 1e6;
        }
        const avg_us = total_us / @as(f64, @floatFromInt(reps - warm));
        // 3 GEMMs (w1, w3, w2): 3 * 2 * S * H * W FLOPs
        const flops = 6.0 * @as(f64, @floatFromInt(S)) * @as(f64, @floatFromInt(H)) * @as(f64, @floatFromInt(W));
        const tflops = flops / (avg_us * 1e6);
        std.debug.print("  [M3 MoE Prefill sgm32x64 R=512 (3072 slot-rows)] {d:.1} us/layer ({d:.2} ms/40L) | {d:.2} TFLOPS\n", .{
            avg_us, avg_us * 40.0 / 1000.0, tflops,
        });
    }

    // C. Zero-copy INT8 Head (`m3_i8h_vec16_dec_f32`) benchmark (V=32768 = 1/4 vocab -> scale x4 for 131,072!)
    {
        const V_sub: u32 = 32768;
        const b_wi8 = try device.buffer(@as(usize, V_sub) * H, priv);
        defer b_wi8.deinit();
        const b_si8 = try device.buffer(@as(usize, V_sub / 32) * (H / 32) * 32 * 2, priv);
        defer b_si8.deinit();
        const b_y = try device.buffer(@as(usize, 4) * V_sub * 4, priv);
        defer b_y.deinit();

        var total_us: f64 = 0;
        const reps: usize = 10;
        const warm: usize = 3;
        for (0..reps) |it| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = b_x }, .{ .buf = b_wi8 }, .{ .buf = b_si8 }, .{ .buf = b_y }, H, V_sub, 1);
            enc.end();
            cb.commit();
            cb.wait();
            if (it >= warm) total_us += cb.gpuSeconds() * 1e6;
        }
        const avg_us = total_us / @as(f64, @floatFromInt(reps - warm));
        const bytes = @as(f64, @floatFromInt(@as(usize, V_sub) * H + @as(usize, V_sub / 32) * (H / 32) * 32 * 2));
        const gbps = (bytes / 1e9) / (avg_us / 1e6);
        std.debug.print("  [M3 I8H vec16 R=1 V=32768] {d:.1} us ({d:.1} GB/s) -> projected 131K vocab: {d:.2} ms\n", .{
            avg_us, gbps, avg_us * 4.0 / 1000.0,
        });
    }
}

test "Live Metal 3.2 M3/M4 GPU: Full DeepSeek-V4.1-Flash SIOQ Pipelines.load (all 20+ Metal 3.2 libraries + sioq)" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();

    const cfg: dsv41_metal.host.config.Config = .{ .format = .sioq5 };
    var p = try dsv41_metal.pipelines.Pipelines.load(gpa, device, &cfg);
    defer p.deinit();

    try testing.expect(p.sioq != null);
    const nx = &p.sioq.?;
    if (!device.tensorUnits()) {
        try testing.expect(!nx.has_nax);
        try testing.expect(!nx.useDecNaxProj(16));
        try testing.expect(!dsv41_metal.sioq_ops.certAdaptiveOk(nx));
    }
    std.debug.print("  [M3 Full Pipelines.load] OK (tensorUnits={}, has_nax={})\n", .{ device.tensorUnits(), nx.has_nax });
}

fn fp8E4m3ToF64(code: u8) f64 {
    const sign: f64 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (code >> 3) & 0xF;
    const mant: u8 = code & 0x7;
    if (exp == 0) return sign * (@as(f64, @floatFromInt(mant)) / 8.0) * std.math.pow(f64, 2.0, -6.0);
    return sign * (1.0 + @as(f64, @floatFromInt(mant)) / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(@as(i32, exp) - 7)));
}

test "Live Metal 3.2 M3/M4 GPU: Fused Wave-3 (shared[1] + routed w2 + combpost + hc_post + next_pre) R=1 & R=1..6 Parity" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const orig_has_nax = nx.has_nax;
    nx.has_nax = false;
    defer nx.has_nax = orig_has_nax;

    const E: u32 = 8;
    const H: u32 = 256;
    const W: u32 = 256;
    const topk: u32 = 4;
    const per_group: u32 = 2;
    const groups: u32 = E / per_group;
    const shared = mtl.ResourceOptions.shared;

    for ([_]bool{ false, true }) |raw_ue| {
        var rng: u64 = if (raw_ue) 0x55AA112233445566 else 0x55AA778899AABBCC;
        var w1 = try makeRowMajorMxfp4(gpa, &rng, E, W, H, raw_ue);
        defer w1.deinit(gpa);
        var w3 = try makeRowMajorMxfp4(gpa, &rng, E, W, H, raw_ue);
        defer w3.deinit(gpa);
        var w2 = try makeRowMajorMxfp4(gpa, &rng, E, H, W, raw_ue);
        defer w2.deinit(gpa);

        var wbufs: [6]mtl.Buffer = undefined;
        const nl = try makeLayerViewFromBufs(device, &w1, &w3, &w2, E, H, W, &wbufs);
        defer for (wbufs) |b| b.deinit();

        // Shared[1] FP8 E4M3 weight [H, W] + UE8M0 scales [H/32, W/32]
        const G_sh = W / 32;
        const b_shw = try device.buffer(@as(usize, H) * W, shared);
        defer b_shw.deinit();
        const b_shs = try device.buffer(@as(usize, H / 32) * G_sh, shared);
        defer b_shs.deinit();
        const shw_bytes = b_shw.contents()[0 .. @as(usize, H) * W];
        const shs_bytes = b_shs.contents()[0 .. @as(usize, H / 32) * G_sh];
        for (shw_bytes) |*b| {
            var code: u8 = @truncate(h.splitmix64(&rng));
            if ((code & 0x7F) == 0x7F) code &= 0xFE; // avoid NaN
            b.* = code;
        }
        for (shs_bytes) |*s| s.* = @intCast(120 + (h.splitmix64(&rng) % 6));

        for ([_]u32{ 1, 3, 6 }) |R| {
            const total_slots = R * topk;
            const b_act = try device.buffer(@as(usize, total_slots) * W * 2, shared);
            defer b_act.deinit();
            const b_shact = try device.buffer(@as(usize, R) * W * 2, shared);
            defer b_shact.deinit();
            const b_res = try device.buffer(@as(usize, R) * 4 * H * 2, shared);
            defer b_res.deinit();
            const b_post = try device.buffer(@as(usize, R) * 4 * 4, shared);
            defer b_post.deinit();
            const b_comb = try device.buffer(@as(usize, R) * 16 * 4, shared);
            defer b_comb.deinit();
            const b_npre = try device.buffer(@as(usize, R) * 4 * 4, shared);
            defer b_npre.deinit();
            const b_yout = try device.buffer(@as(usize, R) * 4 * H * 2, shared);
            defer b_yout.deinit();
            const b_hn = try device.buffer(@as(usize, R) * H * 2, shared);
            defer b_hn.deinit();

            const act_u16 = b_act.slice(u16, @as(usize, total_slots) * W);
            for (act_u16) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
            const shact_u16 = b_shact.slice(u16, @as(usize, R) * W);
            for (shact_u16) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
            const res_u16 = b_res.slice(u16, @as(usize, R) * 4 * H);
            for (res_u16) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
            const post_f32 = b_post.slice(f32, @as(usize, R) * 4);
            for (post_f32) |*v| v.* = h.randUniform(&rng, 0.8);
            const comb_f32 = b_comb.slice(f32, @as(usize, R) * 16);
            for (comb_f32) |*v| v.* = h.randUniform(&rng, 0.5);
            const npre_f32 = b_npre.slice(f32, @as(usize, R) * 4);
            for (npre_f32) |*v| v.* = h.randUniform(&rng, 0.6);

            // Routing plan with shared experts across tokens (tests deduplication in R=1..6!)
            var counts: [8]u32 = @splat(0);
            const b_ids = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_ids.deinit();
            const b_wts = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_wts.deinit();
            const b_where = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_where.deinit();
            const b_slots = try device.buffer(@as(usize, E) * 12, shared);
            defer b_slots.deinit();
            const b_nslots = try device.buffer(4, shared);
            defer b_nslots.deinit();
            const b_pairs = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_pairs.deinit();

            const ids_u32 = b_ids.slice(u32, total_slots);
            const wts_f32 = b_wts.slice(f32, total_slots);
            for (0..R) |r| {
                for (0..topk) |k| {
                    const eid: u32 = @intCast((r + k * 2) % E);
                    ids_u32[r * topk + k] = eid;
                    wts_f32[r * topk + k] = 0.25 + 0.05 * @as(f32, @floatFromInt(k));
                    counts[eid] += 1;
                }
            }
            var ns: u32 = 0;
            var cur: u32 = 0;
            var e_off: [8]u32 = @splat(0);
            const slots_u32 = b_slots.slice(u32, @as(usize, E) * 3);
            for (0..E) |e| {
                if (counts[e] > 0) {
                    slots_u32[ns * 3 + 0] = @intCast(e);
                    slots_u32[ns * 3 + 1] = cur;
                    slots_u32[ns * 3 + 2] = counts[e];
                    e_off[e] = cur;
                    cur += counts[e];
                    ns += 1;
                }
            }
            b_nslots.slice(u32, 1)[0] = ns;
            const pairs_u32 = b_pairs.slice(u32, total_slots);
            const where_u32 = b_where.slice(u32, total_slots);
            var e_cur = e_off;
            for (0..total_slots) |pi| {
                const e = ids_u32[pi];
                const pos = e_cur[e];
                pairs_u32[pos] = @intCast(pi);
                where_u32[pi] = pos;
                e_cur[e] += 1;
            }

            // Compute exact CPU FP64 reference
            const ref_y = try gpa.alloc(f64, @as(usize, R) * 4 * H);
            defer gpa.free(ref_y);
            const ref_hn = try gpa.alloc(f64, @as(usize, R) * H);
            defer gpa.free(ref_hn);
            for (0..R) |r| {
                for (0..H) |n| {
                    // shared[1]
                    var sh_acc: f64 = 0;
                    for (0..G_sh) |g| {
                        const sc_sh: f64 = fmt.ue8m0ToF32(shs_bytes[(n >> 5) * G_sh + g]);
                        var gacc: f64 = 0;
                        for (0..32) |j| {
                            gacc += @as(f64, h.bf16ToF32(shact_u16[r * W + g * 32 + j])) * fp8E4m3ToF64(shw_bytes[n * W + g * 32 + j]);
                        }
                        sh_acc += gacc * sc_sh;
                    }
                    const sh_bf: f64 = h.bf16ToF32(h.f32ToBf16(@floatCast(sh_acc)));
                    // routed w2
                    var rt_acc: f64 = 0;
                    for (0..topk) |k| {
                        const pi = r * topk + k;
                        const eid = ids_u32[pi];
                        const pos = where_u32[pi];
                        var d_acc: f64 = 0;
                        for (0..W) |j| {
                            d_acc += @as(f64, h.f16BitsToF32(act_u16[pos * W + j])) * @as(f64, w2.w_exact[(eid * H + n) * W + j]);
                        }
                        rt_acc += @as(f64, h.bf16ToF32(h.f32ToBf16(@floatCast(d_acc * @as(f64, wts_f32[pi])))));
                    }
                    const bv: f64 = h.bf16ToF32(h.f32ToBf16(@floatCast(rt_acc + sh_bf)));
                    const r4 = r * 4 * H;
                    const r0: f64 = h.bf16ToF32(res_u16[r4 + 0 * H + n]);
                    const r1: f64 = h.bf16ToF32(res_u16[r4 + 1 * H + n]);
                    const r2: f64 = h.bf16ToF32(res_u16[r4 + 2 * H + n]);
                    const r3: f64 = h.bf16ToF32(res_u16[r4 + 3 * H + n]);
                    var yv: [4]f64 = undefined;
                    for (0..4) |k| {
                        const mm = @as(f64, comb_f32[r * 16 + k]) * r0 + @as(f64, comb_f32[r * 16 + 4 + k]) * r1 +
                            @as(f64, comb_f32[r * 16 + 8 + k]) * r2 + @as(f64, comb_f32[r * 16 + 12 + k]) * r3;
                        const yf: f32 = @floatCast(@as(f64, post_f32[r * 4 + k]) * bv + mm);
                        yv[k] = h.bf16ToF32(h.f32ToBf16(yf));
                        ref_y[r4 + k * H + n] = yv[k];
                    }
                    ref_hn[r * H + n] = @as(f64, npre_f32[r * 4 + 0]) * yv[0] + @as(f64, npre_f32[r * 4 + 1]) * yv[1] +
                        @as(f64, npre_f32[r * 4 + 2]) * yv[2] + @as(f64, npre_f32[r * 4 + 3]) * yv[3];
                }
            }

            // Run R6 Wave-3 kernel
            try testing.expect(dsv41_metal.sioq_ops.canUseFusedDownSharedCombpostR6(&nx, &nl, R, W));
            {
                @memset(b_yout.contents()[0 .. @as(usize, R) * 4 * H * 2], 0);
                @memset(b_hn.contents()[0 .. @as(usize, R) * H * 2], 0);
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownSharedCombpostR6(
                    &nx, enc, &nl, .{ .buf = b_act }, .{ .buf = b_slots }, .{ .buf = b_nslots }, .{ .buf = b_pairs },
                    .{ .buf = b_ids }, .{ .buf = b_wts }, .{ .buf = b_shact }, .{ .buf = b_shw }, .{ .buf = b_shs },
                    .{ .buf = b_res }, .{ .buf = b_post }, .{ .buf = b_comb }, .{ .buf = b_yout },
                    .{ .buf = b_npre }, .{ .buf = b_hn }, R, topk, per_group, groups,
                );
                enc.end();
                cb.commit();
                cb.wait();

                const got_y = try gpa.alloc(f32, @as(usize, R) * 4 * H);
                defer gpa.free(got_y);
                const yout_u16 = b_yout.slice(u16, @as(usize, R) * 4 * H);
                for (0..got_y.len) |i| got_y[i] = h.bf16ToF32(yout_u16[i]);
                const got_hn = try gpa.alloc(f32, @as(usize, R) * H);
                defer gpa.free(got_hn);
                const hn_u16 = b_hn.slice(u16, @as(usize, R) * H);
                for (0..got_hn.len) |i| got_hn[i] = h.bf16ToF32(hn_u16[i]);

                const sy = h.computeSnrDb(ref_y, got_y);
                const shn = h.computeSnrDb(ref_hn, got_hn);
                std.debug.print("  [M3 Wave-3 R6 raw_ue={s:5} R={d}] Y SNR={d:.2} dB, HN SNR={d:.2} dB\n", .{
                    if (raw_ue) "true" else "false", R, sy.snr_db, shn.snr_db,
                });
                try testing.expect(sy.snr_db > 50.0);
                try testing.expect(shn.snr_db > 50.0);
            }

            // Also test R==1 dedicated Wave-3 kernel
            if (R == 1) {
                try testing.expect(dsv41_metal.sioq_ops.canUseFusedDownSharedCombpost(&nx, &nl, 1, W));
                @memset(b_yout.contents()[0 .. 4 * @as(usize, H) * 2], 0);
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownSharedCombpost(
                    &nx, enc, &nl, .{ .buf = b_act }, .{ .buf = b_ids }, .{ .buf = b_where }, .{ .buf = b_wts },
                    .{ .buf = b_shact }, .{ .buf = b_shw }, .{ .buf = b_shs },
                    .{ .buf = b_res }, .{ .buf = b_post }, .{ .buf = b_comb }, .{ .buf = b_yout },
                    topk, per_group, groups,
                );
                enc.end();
                cb.commit();
                cb.wait();

                const got_y = try gpa.alloc(f32, 4 * @as(usize, H));
                defer gpa.free(got_y);
                const yout_u16 = b_yout.slice(u16, 4 * @as(usize, H));
                for (0..got_y.len) |i| got_y[i] = h.bf16ToF32(yout_u16[i]);
                const sy = h.computeSnrDb(ref_y, got_y);
                std.debug.print("  [M3 Wave-3 R1 raw_ue={s:5} R=1] Y SNR={d:.2} dB\n", .{
                    if (raw_ue) "true" else "false", sy.snr_db,
                });
                try testing.expect(sy.snr_db > 50.0);
            }
        }
    }
}

test "Live Metal 3.2 M3/M4 GPU: SIOQ-256G Mixed-Bank (Hot MXFP4 + Cold 3.00b/2.50b ring128 + 2D FWHT-128) & Uniform open_seg Decode + Prefill Parity" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const orig_has_nax = nx.has_nax;
    nx.has_nax = false;
    defer nx.has_nax = orig_has_nax;

    const shared = mtl.ResourceOptions.shared;
    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);
    var dummy_cb: [32 * 64]u16 = undefined;

    const E: u32 = 4;
    const H: u32 = 256;
    const W: u32 = 256;
    const topk: u32 = 2;
    const lim: f32 = 7.0;
    const s1_l: u64 = 0x1111222233334444;
    const s1_r: u64 = 0xAAAABBBBCCCCDDDD;
    const s3_l: u64 = 0x5555666677778888;
    const s2_l: u64 = 0x9999AAAABBBBCCCC;
    const s2_r: u64 = 0xDDDDEEEEFFFF0001;

    // Part A: Mixed-Bank SIOQ-256G (`e=0`: Hot MXFP4, `e=1`: Cold 3.00b ring128, `e=2`: Cold 2.50b ring128, `e=3`: Cold 3.00b ring128)
    {
        var rng: u64 = 0x256B0000CAFEBABE;
        const proj_dims = [3][2]u32{ .{ W, H }, .{ W, H }, .{ H, W } };
        const seeds_l = [3]u64{ s1_l, s3_l, s2_l };
        const seeds_r = [3]u64{ s1_r, s1_r, s2_r };

        var data_bufs: [3]mtl.Buffer = undefined;
        var scale_bufs: [3]mtl.Buffer = undefined;
        var tier_bufs: [3]mtl.Buffer = undefined;
        var w_exact_all: [3][]f32 = undefined;
        var tvs: [3]dsv41_metal.sioq_weights.TensorView = undefined;

        for (0..3) |pi| {
            const N = proj_dims[pi][0];
            const K = proj_dims[pi][1];
            w_exact_all[pi] = try gpa.alloc(f32, @as(usize, E) * N * K);

            var data_cat: std.ArrayList(u8) = .empty;
            defer data_cat.deinit(gpa);
            var sc_cat: std.ArrayList(u8) = .empty;
            defer sc_cat.deinit(gpa);
            var entries: [4]fmt.ExpertTierEntry = undefined;

            // Expert 0: Hot MXFP4 (row-major + Top-3 packed UE8M0)
            var mxfp4 = try makeRowMajorMxfp4(gpa, &rng, 1, N, K, false);
            defer mxfp4.deinit(gpa);
            @memcpy(w_exact_all[pi][0 .. @as(usize, N) * K], mxfp4.w_exact);
            entries[0] = .{
                .expert_id = 0,
                .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                .rate_q4 = 0,
                .codebook = 0,
                .flags = @intCast(dsv41_metal.sioq_weights.flag_row_major_fp4),
                .data_bytes = @intCast(mxfp4.data.len),
                .data_rel_off = 0,
                .scale_rel_off = 0,
                .scale_bytes = @intCast(mxfp4.scales_wire.len),
            };
            try data_cat.appendSlice(gpa, mxfp4.data);
            try sc_cat.appendSlice(gpa, mxfp4.scales_wire);
            while ((data_cat.items.len & 63) != 0) try data_cat.append(gpa, 0);
            while ((sc_cat.items.len & 15) != 0) try sc_cat.append(gpa, 0);

            // Experts 1, 2, 3: Cold FP16 trellis ring128 (3.00b, 2.50b, 3.00b) + 2D FWHT-128
            const rates = [3]fmt.RateQ4{ .r300, .r250, .r300 };
            for (0..3) |ci| {
                const eid: u32 = @intCast(ci + 1);
                const w_raw = try gpa.alloc(f32, @as(usize, N) * K);
                defer gpa.free(w_raw);
                for (w_raw) |*v| v.* = h.randUniform(&rng, 0.08);
                var tr = try h.encodeTrellisBank(gpa, w_raw, 1, N, K, rates[ci], false, true, seeds_l[pi], seeds_r[pi], &dummy_cb, lut);
                defer tr.deinit(gpa);
                @memcpy(w_exact_all[pi][@as(usize, eid) * N * K ..][0 .. @as(usize, N) * K], tr.w_deq);
                entries[eid] = .{
                    .expert_id = eid,
                    .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                    .rate_q4 = @intFromEnum(rates[ci]),
                    .codebook = 0,
                    .flags = 0,
                    .data_bytes = @intCast(tr.data.len),
                    .data_rel_off = @intCast(data_cat.items.len),
                    .scale_rel_off = @intCast(sc_cat.items.len),
                    .scale_bytes = @intCast(tr.scales.len),
                };
                try data_cat.appendSlice(gpa, tr.data);
                try sc_cat.appendSlice(gpa, tr.scales);
                while ((data_cat.items.len & 63) != 0) try data_cat.append(gpa, 0);
                while ((sc_cat.items.len & 15) != 0) try sc_cat.append(gpa, 0);
            }

            data_bufs[pi] = try device.buffer(data_cat.items.len, shared);
            @memcpy(data_bufs[pi].contents()[0..data_cat.items.len], data_cat.items);
            scale_bufs[pi] = try device.buffer(sc_cat.items.len, shared);
            @memcpy(scale_bufs[pi].contents()[0..sc_cat.items.len], sc_cat.items);
            tier_bufs[pi] = try device.buffer(@sizeOf(fmt.ExpertTierEntry) * E, shared);
            @memcpy(tier_bufs[pi].slice(fmt.ExpertTierEntry, E), &entries);

            tvs[pi] = .{
                .tier = .mixed_expert_bank,
                .rate_q4 = 12,
                .rows = N,
                .cols = K,
                .num_experts = E,
                .stride_expert = 0,
                .flags = dsv41_metal.sioq_weights.flag_row_major_fp4,
                .rotated = true,
                .rot_seed_left = seeds_l[pi],
                .rot_seed_right = seeds_r[pi],
                .data = .{ .buf = data_bufs[pi] },
                .scales = .{ .buf = scale_bufs[pi] },
                .aux = .{ .buf = tier_bufs[pi] },
            };
        }
        defer {
            for (0..3) |pi| {
                gpa.free(w_exact_all[pi]);
                data_bufs[pi].deinit();
                scale_bufs[pi].deinit();
                tier_bufs[pi].deinit();
            }
        }

        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = tvs[0],
            .w3_experts = tvs[1],
            .w2_experts = tvs[2],
        };

        // Test BOTH Decode (`R=4`: hot vec16 + cold SIMD register path) AND Prefill (`R=72`: hot sgm32x64_mixed + cold sgm trellis!)
        for ([_]u32{ 4, 72 }) |R| {
            const total_slots = R * topk;
            const b_hn2 = try device.buffer(@as(usize, R) * H * 2, shared);
            defer b_hn2.deinit();
            const hn2_f32 = try gpa.alloc(f32, @as(usize, R) * H);
            defer gpa.free(hn2_f32);
            for (0..@as(usize, R) * H) |i| {
                const bf = h.f32ToBf16(h.randUniform(&rng, 0.7));
                b_hn2.slice(u16, @as(usize, R) * H)[i] = bf;
                hn2_f32[i] = h.bf16ToF32(bf);
            }

            var counts: [4]u32 = @splat(0);
            const pick_e = try gpa.alloc(u32, total_slots);
            defer gpa.free(pick_e);
            const route_wts = try gpa.alloc(f32, total_slots);
            defer gpa.free(route_wts);
            for (0..R) |r| {
                const e0: u32 = @intCast(r % E);
                const e1: u32 = @intCast((r + 1) % E);
                pick_e[r * topk + 0] = e0;
                pick_e[r * topk + 1] = e1;
                counts[e0] += 1;
                counts[e1] += 1;
                route_wts[r * topk + 0] = 0.6;
                route_wts[r * topk + 1] = 0.4;
            }

            const b_slots = try device.buffer(@as(usize, E) * 12, shared);
            defer b_slots.deinit();
            const b_nslots = try device.buffer(4, shared);
            defer b_nslots.deinit();
            const b_pairs = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_pairs.deinit();
            const b_wts = try device.buffer(@as(usize, total_slots) * 4, shared);
            defer b_wts.deinit();
            @memcpy(b_wts.slice(f32, total_slots), route_wts);

            var ns: u32 = 0;
            var cur: u32 = 0;
            var e_off: [4]u32 = @splat(0);
            const slots_u32 = b_slots.slice(u32, @as(usize, E) * 3);
            for (0..E) |e| {
                if (counts[e] > 0) {
                    slots_u32[ns * 3 + 0] = @intCast(e);
                    slots_u32[ns * 3 + 1] = cur;
                    slots_u32[ns * 3 + 2] = counts[e];
                    e_off[e] = cur;
                    cur += counts[e];
                    ns += 1;
                }
            }
            b_nslots.slice(u32, 1)[0] = ns;
            const pairs_u32 = b_pairs.slice(u32, total_slots);
            var e_cur = e_off;
            for (0..total_slots) |pi| {
                const e = pick_e[pi];
                pairs_u32[e_cur[e]] = @intCast(pi);
                e_cur[e] += 1;
            }

            const b_eout = try device.buffer(@as(usize, total_slots) * H * 2, shared);
            defer b_eout.deinit();
            @memset(b_eout.contents()[0 .. @as(usize, total_slots) * H * 2], 0);

            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = b_hn2 }, .{ .buf = b_slots }, .{ .buf = b_nslots }, .{ .buf = b_pairs }, .{ .buf = b_wts }, .{ .buf = b_eout }, R, topk, E, lim, false);
            enc.end();
            cb.commit();
            cb.wait();

            const ref_eout = try gpa.alloc(f64, @as(usize, total_slots) * H);
            defer gpa.free(ref_eout);
            const got_eout = try gpa.alloc(f32, @as(usize, total_slots) * H);
            defer gpa.free(got_eout);
            const eout_u16 = b_eout.slice(u16, @as(usize, total_slots) * H);
            for (0..got_eout.len) |i| got_eout[i] = h.bf16ToF32(eout_u16[i]);

            const act_ref = try gpa.alloc(f64, W);
            defer gpa.free(act_ref);
            for (0..total_slots) |pos| {
                const pair = pairs_u32[pos];
                const row = pair / topk;
                const e = pick_e[pair];
                const wt: f64 = route_wts[pair];
                for (0..W) |n| {
                    var ga: f64 = 0;
                    var ua: f64 = 0;
                    for (0..H) |k| {
                        const xv: f64 = hn2_f32[row * H + k];
                        ga += xv * @as(f64, w_exact_all[0][(e * W + n) * H + k]);
                        ua += xv * @as(f64, w_exact_all[1][(e * W + n) * H + k]);
                    }
                    act_ref[n] = h.swigluRef(ga, ua, lim);
                }
                for (0..H) |n| {
                    var da: f64 = 0;
                    for (0..W) |k| da += act_ref[k] * @as(f64, w_exact_all[2][(e * H + n) * W + k]);
                    ref_eout[pos * H + n] = da * wt;
                }
            }

            const st = h.computeSnrDb(ref_eout, got_eout);
            std.debug.print("  [M3 SIOQ-256G Mixed-Bank R={d:2} ({s})] SNR={d:.2} dB, max_abs={d:.5}\n", .{
                R, if (R <= 64) "decode" else "prefill", st.snr_db, st.max_abs,
            });
            try testing.expect(st.snr_db > 45.0);
        }
    }
}


