//! Live Apple M5 Metal 4.1 GPU mathematical parity tests for GLM-5.3-Flash SIOQ v5:
//! 1. 2D FWHT-128 rotated ring128 (3.00 bpw) MoE (gate, up, down + SwiGLU) via moeDecode & moeSorted
//! 2. 2D FWHT-128 rotated open_seg (3.00 bpw + open_seeds) MoE via moeDecode & moeSorted
//! 3. 2D FWHT-128 rotated dense projections (ring128 2.50/3.00/4.00 bpw & open_seg 3.00 bpw)
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("sioq_format");
const glm = @import("tensorfold").glm;
const h = @import("sioq_metal_helpers.zig");

const testing = std.testing;

fn runGlmMoeParityTest(open_seg: bool, rate_q4: fmt.RateQ4) !void {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var pipes = try glm.sioq.Pipes.initWithCaps(device, 1024 * 256, 1024 * 256, 256, 256);
    defer pipes.deinit();

    const cb_layout = try h.probeCbLayout(device, queue, pipes.probe_cb_layout);
    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);

    const E: u32 = 4;
    const H: u32 = 256;
    const I: u32 = 256;
    const R: u32 = 6;
    const topk: u32 = 2;
    const slots: u32 = R * topk;
    const lim: f32 = 10.0;

    var rng: u64 = if (open_seg) 0xCAFEBABE11223344 else 0xDEADBEEF55667788;
    const w_gate = try gpa.alloc(f32, E * I * H);
    defer gpa.free(w_gate);
    const w_up = try gpa.alloc(f32, E * I * H);
    defer gpa.free(w_up);
    const w_down = try gpa.alloc(f32, E * H * I);
    defer gpa.free(w_down);
    for (w_gate) |*v| v.* = h.randUniform(&rng, 0.12);
    for (w_up) |*v| v.* = h.randUniform(&rng, 0.12);
    for (w_down) |*v| v.* = h.randUniform(&rng, 0.12);

    const g_sl: u64 = 0x1010202030304041;
    const g_sr: u64 = 0x5050606070708081;
    const u_sl: u64 = 0x9090A0A0B0B0C0C1;
    const u_sr: u64 = if (open_seg) 0xD0D0E0E0F0F01011 else g_sr;
    const d_sl: u64 = 0x2233445566778899;
    const d_sr: u64 = 0xAABBCCDDEEFF0011;

    var enc_g = try h.encodeTrellisBank(gpa, w_gate, E, I, H, rate_q4, open_seg, true, g_sl, g_sr, &cb_layout, lut);
    defer enc_g.deinit(gpa);
    var enc_u = try h.encodeTrellisBank(gpa, w_up, E, I, H, rate_q4, open_seg, true, u_sl, u_sr, &cb_layout, lut);
    defer enc_u.deinit(gpa);
    var enc_d = try h.encodeTrellisBank(gpa, w_down, E, H, I, rate_q4, open_seg, true, d_sl, d_sr, &cb_layout, lut);
    defer enc_d.deinit(gpa);

    var dir_buf: [128]u8 = undefined;
    const tag = if (open_seg) "open" else "ring";
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-glm-moe-{s}-{d}", .{ tag, std.c.getpid() });
    defer {
        var pbuf: [256]u8 = undefined;
        if (std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
            pbuf[s.len] = 0;
            _ = std.c.unlink(pbuf[0..s.len :0].ptr);
        } else |_| {}
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    const tier_u32: u32 = @intFromEnum(if (open_seg) fmt.Tier.trellis_open_seg else fmt.Tier.trellis_ring128);
    {
        var w = try fmt.Writer.open(gpa, dir, .p1_trellis, fmt.default_shard_cap);
        defer w.deinit();

        var dg: fmt.TensorDesc = .{ .tier = tier_u32, .rotation = 1, .rate_q4 = @intFromEnum(rate_q4), .rows = I, .cols = H, .num_experts = E, .rot_seed_left = g_sl, .rot_seed_right = g_sr };
        try dg.setName("layers.0.mlp.experts.gate_proj");
        try w.addTensor(dg, enc_g.data, enc_g.scales, enc_g.open_seeds);

        var du: fmt.TensorDesc = .{ .tier = tier_u32, .rotation = 1, .rate_q4 = @intFromEnum(rate_q4), .rows = I, .cols = H, .num_experts = E, .rot_seed_left = u_sl, .rot_seed_right = u_sr };
        try du.setName("layers.0.mlp.experts.up_proj");
        try w.addTensor(du, enc_u.data, enc_u.scales, enc_u.open_seeds);

        var dd: fmt.TensorDesc = .{ .tier = tier_u32, .rotation = 1, .rate_q4 = @intFromEnum(rate_q4), .rows = H, .cols = I, .num_experts = E, .rot_seed_left = d_sl, .rot_seed_right = d_sr };
        try dd.setName("layers.0.mlp.experts.down_proj");
        try w.addTensor(dd, enc_d.data, enc_d.scales, enc_d.open_seeds);

        try w.finalize();
    }

    var container = try fmt.Container.open(gpa, dir);
    defer container.deinit();
    try container.verifyAll();

    var ctx: glm.sioq.LoadCtx = .{ .container = container };
    defer ctx.container = null;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const sh_buf = try device.bufferNoCopy(@ptrCast(container.shards[0].bytes.ptr), container.shards[0].bytes.len, opts);
    defer sh_buf.deinit();
    ctx.shard_bufs[0] = sh_buf;

    const layer = try glm.sioq.layerFromDescs(
        &ctx,
        0,
        E,
        I,
        H,
        container.findTensor("layers.0.mlp.experts.gate_proj").?,
        container.findTensor("layers.0.mlp.experts.up_proj").?,
        container.findTensor("layers.0.mlp.experts.down_proj").?,
    );

    const x_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const x_bf16 = x_buf.slice(u16, R * H);
    const x_f32 = try gpa.alloc(f32, R * H);
    defer gpa.free(x_f32);
    for (0..R * H) |i| {
        const b = h.f32ToBf16(h.randUniform(&rng, 0.8));
        x_bf16[i] = b;
        x_f32[i] = h.bf16ToF32(b);
    }

    const picks = [_]u32{ 0, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 1 };
    comptime std.debug.assert(picks.len == slots);

    const ref_orig = try gpa.alloc(f64, slots * H);
    defer gpa.free(ref_orig);
    const ref_deq = try gpa.alloc(f64, slots * H);
    defer gpa.free(ref_deq);
    var act_orig: [I]f64 = undefined;
    var act_deq: [I]f64 = undefined;

    for (0..slots) |p| {
        const row = p / topk;
        const eid = picks[p];
        const xr = x_f32[row * H ..][0..H];
        for (0..I) |j| {
            var g_orig: f64 = 0;
            var u_orig: f64 = 0;
            var g_deq: f64 = 0;
            var u_deq: f64 = 0;
            for (0..H) |k| {
                const xv: f64 = xr[k];
                const idx = (eid * I + j) * H + k;
                g_orig += xv * @as(f64, w_gate[idx]);
                u_orig += xv * @as(f64, w_up[idx]);
                g_deq += xv * @as(f64, enc_g.w_deq[idx]);
                u_deq += xv * @as(f64, enc_u.w_deq[idx]);
            }
            act_orig[j] = h.swigluRef(g_orig, u_orig, lim);
            act_deq[j] = h.swigluRef(g_deq, u_deq, lim);
        }
        for (0..H) |o| {
            var y0: f64 = 0;
            var y1: f64 = 0;
            for (0..I) |k| {
                const idx = (eid * H + o) * I + k;
                y0 += act_orig[k] * @as(f64, w_down[idx]);
                y1 += act_deq[k] * @as(f64, enc_d.w_deq[idx]);
            }
            ref_orig[p * H + o] = y0;
            ref_deq[p * H + o] = y1;
        }
    }

    // Path A: moeDecode
    const uids_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer uids_buf.deinit();
    const umem_buf = try device.buffer(slots * 16 * 4, mtl.ResourceOptions.shared);
    defer umem_buf.deinit();
    const ucnt_buf = try device.buffer(4, mtl.ResourceOptions.shared);
    defer ucnt_buf.deinit();
    const wts_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const ye_decode_buf = try device.buffer(slots * H * 2, mtl.ResourceOptions.shared);
    defer ye_decode_buf.deinit();

    @memset(umem_buf.slice(i32, slots * 16), -1);
    @memset(wts_buf.slice(f32, slots), 1.0);
    var nu: usize = 0;
    for (0..E) |e| {
        var cnt: usize = 0;
        for (picks, 0..) |pe, p| {
            if (pe == e) {
                umem_buf.slice(i32, slots * 16)[nu * 16 + cnt] = @intCast(p);
                cnt += 1;
            }
        }
        if (cnt > 0) {
            uids_buf.slice(i32, slots)[nu] = @intCast(e);
            nu += 1;
        }
    }
    ucnt_buf.slice(i32, 1)[0] = @intCast(nu);

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.sioq.dispatch.moeDecode(&pipes, enc, &layer, .{
            .x_in = .{ .buf = x_buf },
            .uids = .{ .buf = uids_buf },
            .umem = .{ .buf = umem_buf },
            .ucount = .{ .buf = ucnt_buf },
            .wts = .{ .buf = wts_buf },
            .ye = .{ .buf = ye_decode_buf },
        }, R, topk, E, lim);
        enc.end();
        cb.commit();
        cb.wait();
    }

    // Path B: moeSorted
    const offsets_buf = try device.buffer(E * 4, mtl.ResourceOptions.shared);
    defer offsets_buf.deinit();
    const order_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer order_buf.deinit();
    const ye_sorted_buf = try device.buffer(slots * H * 2, mtl.ResourceOptions.shared);
    defer ye_sorted_buf.deinit();

    var cur_off: i32 = 0;
    for (0..E) |e| {
        offsets_buf.slice(i32, E)[e] = cur_off;
        for (picks, 0..) |pe, p| {
            if (pe == e) {
                order_buf.slice(i32, slots)[@intCast(cur_off)] = @intCast(p);
                cur_off += 1;
            }
        }
    }

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.sioq.dispatch.moeSorted(&pipes, enc, &layer, .{ .buf = x_buf }, .{ .buf = offsets_buf }, .{ .buf = order_buf }, .{ .buf = ye_sorted_buf }, R, topk, E, lim);
        enc.end();
        cb.commit();
        cb.wait();
    }

    const dec_out = try gpa.alloc(f32, slots * H);
    defer gpa.free(dec_out);
    for (ye_decode_buf.slice(u16, slots * H), ye_sorted_buf.slice(u16, slots * H), 0..) |bd, bs, idx| {
        try testing.expectEqual(bd, bs);
        dec_out[idx] = h.bf16ToF32(bd);
    }

    // Path C: 0-ULP parity between moeDecode(fuse_combine=true) and moeSortedCombine!
    const ys_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer ys_buf.deinit();
    for (ys_buf.slice(u16, R * H), 0..) |*v, i| v.* = h.f32ToBf16(@as(f32, @floatFromInt(i % 19)) * 0.03 - 0.25);
    const br_dec_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer br_dec_buf.deinit();
    const br_srt_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer br_srt_buf.deinit();
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.sioq.dispatch.moeDecode(&pipes, enc, &layer, .{
            .x_in = .{ .buf = x_buf },
            .uids = .{ .buf = uids_buf },
            .umem = .{ .buf = umem_buf },
            .ucount = .{ .buf = ucnt_buf },
            .wts = .{ .buf = wts_buf },
            .ye = .{ .buf = ye_decode_buf },
            .ys = .{ .buf = ys_buf },
            .branch = .{ .buf = br_dec_buf },
            .fuse_combine = true,
        }, R, topk, E, lim);
        const fused_ok = glm.sioq.dispatch.moeSortedCombine(&pipes, enc, &layer, .{ .buf = x_buf }, .{ .buf = offsets_buf }, .{ .buf = order_buf }, .{ .buf = wts_buf }, .{ .buf = ys_buf }, .{ .buf = br_srt_buf }, R, topk, E, lim);
        try testing.expect(fused_ok);
        enc.end();
        cb.commit();
        cb.wait();
    }
    for (br_dec_buf.slice(u16, R * H), br_srt_buf.slice(u16, R * H)) |bd, bs| {
        try testing.expectEqual(bd, bs);
    }

    const m_deq = h.computeSnrDb(ref_deq, dec_out);
    const m_orig = h.computeSnrDb(ref_orig, dec_out);
    std.debug.print(
        "[SIOQ GLM-5.3-Flash MoE {s} q4={d}] vs_deq: max_err={d:.5}, SNR={d:.2} dB | vs_orig: max_err={d:.5}, SNR={d:.2} dB\n",
        .{ tag, @intFromEnum(rate_q4), m_deq.max_abs, m_deq.snr_db, m_orig.max_abs, m_orig.snr_db },
    );
    try testing.expect(m_deq.max_abs < 0.01);
    try testing.expect(m_deq.snr_db >= 50.0);
    const min_orig_snr: f64 = if (rate_q4 == .r400) 15.0 else 10.0;
    try testing.expect(m_orig.snr_db >= min_orig_snr);
}

test "Live Metal 4.1 GPU: GLM-5.3-Flash 2D FWHT-128 ring128 MoE (moeDecode & moeSorted) parity" {
    try runGlmMoeParityTest(false, .r300);
    try runGlmMoeParityTest(false, .r400);
}

test "Live Metal 4.1 GPU: GLM-5.3-Flash 2D FWHT-128 open_seg MoE (moeDecode & moeSorted) parity" {
    try runGlmMoeParityTest(true, .r300);
}

test "Live Metal 4.1 GPU: GLM-5.3-Flash 2D FWHT-128 dense projection (ring128 r250/r300/r400 & open_seg r300)" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var pipes = try glm.sioq.Pipes.initWithCaps(device, 1024 * 256, 1024 * 256, 256, 256);
    defer pipes.deinit();
    const cb_layout = try h.probeCbLayout(device, queue, pipes.probe_cb_layout);
    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);

    const N: u32 = 256;
    const K: u32 = 256;
    const M: u32 = 20;
    var rng: u64 = 0x1122334455667788;
    const w_orig = try gpa.alloc(f32, N * K);
    defer gpa.free(w_orig);
    for (w_orig) |*v| v.* = h.randUniform(&rng, 0.15);

    const x_buf = try device.buffer(M * K * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const y_buf = try device.buffer(M * N * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const x_f32 = try gpa.alloc(f32, M * K);
    defer gpa.free(x_f32);
    for (0..M * K) |i| {
        const b = h.f32ToBf16(h.randUniform(&rng, 0.7));
        x_buf.slice(u16, M * K)[i] = b;
        x_f32[i] = h.bf16ToF32(b);
    }

    const ref_orig = try gpa.alloc(f64, M * N);
    defer gpa.free(ref_orig);
    for (0..M) |r| {
        for (0..N) |n| {
            var acc: f64 = 0;
            for (0..K) |k| acc += @as(f64, x_f32[r * K + k]) * @as(f64, w_orig[n * K + k]);
            ref_orig[r * N + n] = acc;
        }
    }

    const cases = [_]struct { rate: fmt.RateQ4, open: bool, min_snr: f64 }{
        .{ .rate = .r250, .open = false, .min_snr = 12.0 },
        .{ .rate = .r300, .open = false, .min_snr = 14.5 },
        .{ .rate = .r400, .open = false, .min_snr = 19.5 },
        .{ .rate = .r300, .open = true, .min_snr = 14.5 },
    };

    const ref_deq = try gpa.alloc(f64, M * N);
    defer gpa.free(ref_deq);
    const got = try gpa.alloc(f32, M * N);
    defer gpa.free(got);

    for (cases) |tc| {
        const sl: u64 = 0xABCDEF0123456789 ^ @as(u64, @intFromEnum(tc.rate));
        const sr: u64 = 0x9876543210FEDCBA ^ @as(u64, @intFromEnum(tc.rate));
        var enc = try h.encodeTrellisBank(gpa, w_orig, 1, N, K, tc.rate, tc.open, true, sl, sr, &cb_layout, lut);
        defer enc.deinit(gpa);

        for (0..M) |r| {
            for (0..N) |n| {
                var acc: f64 = 0;
                for (0..K) |k| acc += @as(f64, x_f32[r * K + k]) * @as(f64, enc.w_deq[n * K + k]);
                ref_deq[r * N + n] = acc;
            }
        }

        const w_buf = try device.buffer(enc.data.len, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        @memcpy(w_buf.contents()[0..enc.data.len], enc.data);
        const s_buf = try device.buffer(enc.scales.len, mtl.ResourceOptions.shared);
        defer s_buf.deinit();
        @memcpy(s_buf.contents()[0..enc.scales.len], enc.scales);
        const os_buf = try device.buffer(@max(enc.open_seeds.len, 256), mtl.ResourceOptions.shared);
        defer os_buf.deinit();
        if (enc.open_seeds.len > 0) @memcpy(os_buf.contents()[0..enc.open_seeds.len], enc.open_seeds);

        const cb = queue.commandBuffer();
        const enc_cmd = cb.compute(.serial);
        const flags: u32 = if (tc.open) glm.sioq.flag_open_seg else 0;
        glm.sioq.dispatch.dense(&pipes, enc_cmd, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = os_buf }, @intFromEnum(tc.rate), flags, true, sl, sr, .{ .buf = x_buf }, .{ .buf = y_buf }, N, K, M, K, N);
        enc_cmd.end();
        cb.commit();
        cb.wait();

        for (y_buf.slice(u16, M * N), 0..) |b, i| got[i] = h.bf16ToF32(b);
        const md = h.computeSnrDb(ref_deq, got);
        const mo = h.computeSnrDb(ref_orig, got);
        std.debug.print(
            "[SIOQ GLM-5.3-Flash Dense {s} q4={d}] vs_deq: max_err={d:.5}, SNR={d:.2} dB | vs_orig: max_err={d:.5}, SNR={d:.2} dB\n",
            .{ if (tc.open) "open" else "ring", @intFromEnum(tc.rate), md.max_abs, md.snr_db, mo.max_abs, mo.snr_db },
        );
        try testing.expect(md.max_abs < 0.02);
        try testing.expect(md.snr_db >= 50.0);
        try testing.expect(mo.snr_db >= tc.min_snr);
    }
}

test "SIOQ GLM-5.3-Flash Certified Exact Q8G64 Head (CERT_HEAD) 0-ULP parity & fallback" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4() or !device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var k = try glm.kernels.load(gpa, device);
    defer {
        k.deinit();
        gpa.destroy(k);
    }
    try k.enableSioq(gpa, device);
    const wp = &k.wide.?;
    const nx = &wp.sioq.?;

    const R: u32 = 6;
    const N: u32 = 2048;
    const K: u32 = 512;
    const G64: u32 = K / 64;

    var prng = std.Random.DefaultPrng.init(0xC327_6408);
    const rng = prng.random();

    const w_buf = try device.buffer(N * K, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    const s_buf = try device.buffer(N * G64 * 2, mtl.ResourceOptions.shared);
    defer s_buf.deinit();
    const b_buf = try device.buffer(N * G64 * 2, mtl.ResourceOptions.shared);
    defer b_buf.deinit();
    const x_buf = try device.buffer(R * K * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const ref_logits = try device.buffer(R * N * 2, mtl.ResourceOptions.shared);
    defer ref_logits.deinit();
    const cert_logits = try device.buffer(R * N * 2, mtl.ResourceOptions.shared);
    defer cert_logits.deinit();
    const ref_picks = try device.buffer(R * 4, mtl.ResourceOptions.shared);
    defer ref_picks.deinit();
    const cert_picks = try device.buffer(R * 4, mtl.ResourceOptions.shared);
    defer cert_picks.deinit();

    const w_q8 = w_buf.slice(u8, N * K);
    const s_bf = s_buf.slice(u16, N * G64);
    const b_bf = b_buf.slice(u16, N * G64);
    const x_bf = x_buf.slice(u16, R * K);

    for (w_q8) |*v| v.* = rng.int(u8);
    for (0..N * G64) |i| {
        const sc = 0.002 + 0.004 * rng.float(f32);
        s_bf[i] = h.f32ToBf16(sc);
        b_bf[i] = h.f32ToBf16(-128.0 * sc + 0.01 * (rng.float(f32) - 0.5));
    }
    for (x_bf) |*v| v.* = h.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
    // Ensure every row `r` has a clear winner so Case 1 exercises the certified path!
    for (0..R) |r| {
        const win_v = r * 131 + 17;
        for (0..G64) |g| {
            s_bf[win_v * G64 + g] = h.f32ToBf16(0.02);
            b_bf[win_v * G64 + g] = h.f32ToBf16(-2.56);
        }
        for (0..K) |col| {
            w_q8[win_v * K + col] = if (h.bf16ToF32(x_bf[r * K + col]) >= 0.0) 240 else 16;
        }
    }

    var fph = try glm.sioq.Fp4Head.initFromQ8Ptrs(device, mtl.ResourceOptions.shared, w_q8.ptr, s_bf.ptr, b_bf.ptr, N, K);
    defer fph.buf.deinit();

    const q8_aff: glm.affine.Affine = .{
        .w = .{ .buf = w_buf },
        .s = .{ .buf = s_buf },
        .b = .{ .buf = b_buf },
        .n = N,
        .k = K,
        .bits = 8,
        .group = 64,
    };

    // Case 1: Certified fast path
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.wide.dense(wp, enc, q8_aff, .{ .in = .{ .buf = x_buf }, .ldx = K, .out = .{ .buf = ref_logits }, .ldo = N, .rows = R });
        enc.setPipeline(k.argmax);
        enc.setBuffer(ref_logits, 0, 0);
        enc.setBuffer(ref_picks, 0, 1);
        var vocab: u32 = N;
        enc.setBytes(std.mem.asBytes(&vocab), 2);
        enc.dispatchGroups(mtl.Size.of(R, 1, 1), mtl.Size.of(1024, 1, 1));

        const ok = glm.sioq.dispatch.certHead(nx, enc, &fph, q8_aff, .{ .buf = x_buf }, .{ .buf = cert_logits }, .{ .buf = cert_picks }, R, N, k.argmax);
        try testing.expect(ok);
        enc.end();
        cb.commit();
        cb.wait();
    }

    const stats_ptr: [*]u32 = @ptrCast(@alignCast(nx.cert_meta_buf.contents() + glm.sioq.cert_off_stats));
    const cand_idx: [*]const u32 = @ptrCast(@alignCast(nx.cert_meta_buf.contents() + glm.sioq.cert_off_cand_idx));
    const cand_exact: [*]const f32 = @ptrCast(@alignCast(nx.cert_meta_buf.contents() + glm.sioq.cert_off_cand_exact));
    const ref_lg_bf = ref_logits.slice(u16, R * N);
    var cand_bf_diffs: usize = 0;
    for (0..R) |r| {
        for (0..128) |ci| {
            const vn = cand_idx[r * 128 + ci];
            const got_bf = h.f32ToBf16(cand_exact[r * 128 + ci]);
            if (got_bf != ref_lg_bf[r * N + vn]) cand_bf_diffs += 1;
        }
    }
    const rp = ref_picks.slice(u32, R);
    const cp = cert_picks.slice(u32, R);
    var pick_mismatches: usize = 0;
    for (0..R) |r| if (rp[r] != cp[r]) {
        pick_mismatches += 1;
    };
    const cert_c1 = stats_ptr[1];

    // Case 2: Planted 200-way tie -> forces fallback via indirect Q8G64 + argmax, still 0-ULP identical!
    const tie_winner = rp[0];
    for (0..200) |t_idx| {
        const dst_v = 1500 + t_idx;
        if (dst_v != tie_winner) {
            @memcpy(w_q8[dst_v * K ..][0..K], w_q8[tie_winner * K ..][0..K]);
            @memcpy(s_bf[dst_v * G64 ..][0..G64], s_bf[tie_winner * G64 ..][0..G64]);
            @memcpy(b_bf[dst_v * G64 ..][0..G64], b_bf[tie_winner * G64 ..][0..G64]);
        }
    }
    var fph2 = try glm.sioq.Fp4Head.initFromQ8Ptrs(device, mtl.ResourceOptions.shared, w_q8.ptr, s_bf.ptr, b_bf.ptr, N, K);
    defer fph2.buf.deinit();

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.wide.dense(wp, enc, q8_aff, .{ .in = .{ .buf = x_buf }, .ldx = K, .out = .{ .buf = ref_logits }, .ldo = N, .rows = R });
        enc.setPipeline(k.argmax);
        enc.setBuffer(ref_logits, 0, 0);
        enc.setBuffer(ref_picks, 0, 1);
        var vocab: u32 = N;
        enc.setBytes(std.mem.asBytes(&vocab), 2);
        enc.dispatchGroups(mtl.Size.of(R, 1, 1), mtl.Size.of(1024, 1, 1));

        const ok = glm.sioq.dispatch.certHead(nx, enc, &fph2, q8_aff, .{ .buf = x_buf }, .{ .buf = cert_logits }, .{ .buf = cert_picks }, R, N, k.argmax);
        try testing.expect(ok);
        enc.end();
        cb.commit();
        cb.wait();
    }

    var fb_mismatches: usize = 0;
    for (0..R) |r| if (rp[r] != cp[r]) {
        fb_mismatches += 1;
    };
    const fb_c2 = stats_ptr[2];

    std.debug.print(
        "[SIOQ GLM-5.3-Flash CERT_HEAD] certified={s} cand_bf16_diffs={d} pick_mismatches={d} | fallback_triggered={s} fb_mismatches={d}\n",
        .{ if (cert_c1 == 1) "true" else "false", cand_bf_diffs, pick_mismatches, if (fb_c2 == 1) "true" else "false", fb_mismatches },
    );
    try testing.expectEqual(@as(u32, 1), cert_c1);
    try testing.expectEqual(@as(usize, 0), cand_bf_diffs);
    try testing.expectEqual(@as(usize, 0), pick_mismatches);
    try testing.expectEqual(@as(u32, 1), fb_c2);
    try testing.expectEqual(@as(usize, 0), fb_mismatches);
}

test "GLM-5.3-Flash live Metal 4.1 parity: mixed SIOQ 4.00 bpw gate/up + Affine Q8G64 down_proj (decode & prompt)" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var wp = try glm.wide.load(gpa, device);
    defer wp.deinit();
    wp.sioq = try glm.sioq.Pipes.initWithCaps(device, 1024 * 256, 1024 * 256, 256, 256);
    const nx = &wp.sioq.?;

    const cb_layout = try h.probeCbLayout(device, queue, nx.probe_cb_layout);
    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);

    const E: u32 = 4;
    const H: u32 = 256;
    const I: u32 = 256;
    const R: u32 = 6;
    const topk: u32 = 2;
    const slots: u32 = R * topk;
    const lim: f32 = 10.0;
    const rate_q4: fmt.RateQ4 = .r400;

    var rng: u64 = 0x5152535461626364;
    const w_gate = try gpa.alloc(f32, E * I * H);
    defer gpa.free(w_gate);
    const w_up = try gpa.alloc(f32, E * I * H);
    defer gpa.free(w_up);
    for (w_gate) |*v| v.* = h.randUniform(&rng, 0.12);
    for (w_up) |*v| v.* = h.randUniform(&rng, 0.12);

    const g_sl: u64 = 0x1122334455667781;
    const g_sr: u64 = 0x99AABBCCDDEEFF01;
    const u_sl: u64 = 0x1020304050607081;
    const u_sr: u64 = 0xA0B0C0D0E0F01021;

    var enc_g = try h.encodeTrellisBank(gpa, w_gate, E, I, H, rate_q4, true, true, g_sl, g_sr, &cb_layout, lut);
    defer enc_g.deinit(gpa);
    var enc_u = try h.encodeTrellisBank(gpa, w_up, E, I, H, rate_q4, true, true, u_sl, u_sr, &cb_layout, lut);
    defer enc_u.deinit(gpa);

    // Build synthetic 8-bit/64 affine down_proj [E, H, I] and shared down_proj [H, I]
    const G64: u32 = I / 64;
    const down_w_buf = try device.buffer(E * H * I, mtl.ResourceOptions.shared);
    defer down_w_buf.deinit();
    const down_s_buf = try device.buffer(E * H * G64 * 2, mtl.ResourceOptions.shared);
    defer down_s_buf.deinit();
    const down_b_buf = try device.buffer(E * H * G64 * 2, mtl.ResourceOptions.shared);
    defer down_b_buf.deinit();
    const down_w = down_w_buf.slice(u8, E * H * I);
    const down_s = down_s_buf.slice(u16, E * H * G64);
    const down_b = down_b_buf.slice(u16, E * H * G64);
    const w_down_f32 = try gpa.alloc(f32, E * H * I);
    defer gpa.free(w_down_f32);
    for (0..E * H) |row| {
        for (0..G64) |g| {
            const sc_f: f32 = 0.001 + @abs(h.randUniform(&rng, 0.0015));
            const bi_f: f32 = -128.0 * sc_f + h.randUniform(&rng, 0.01);
            const sc_bf = h.f32ToBf16(sc_f);
            const bi_bf = h.f32ToBf16(bi_f);
            down_s[row * G64 + g] = sc_bf;
            down_b[row * G64 + g] = bi_bf;
            const sc_r = h.bf16ToF32(sc_bf);
            const bi_r = h.bf16ToF32(bi_bf);
            for (0..64) |j| {
                const q: u8 = @intCast((h.splitmix64(&rng) >> 56) & 0xFF);
                down_w[row * I + g * 64 + j] = q;
                w_down_f32[row * I + g * 64 + j] = sc_r * @as(f32, @floatFromInt(q)) + bi_r;
            }
        }
    }

    const down_aff: glm.affine.Affine = .{
        .w = .{ .buf = down_w_buf },
        .s = .{ .buf = down_s_buf },
        .b = .{ .buf = down_b_buf },
        .n = H,
        .k = I,
        .bits = 8,
        .group = 64,
    };

    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-glm-mixed-{d}", .{std.c.getpid()});
    defer {
        var pbuf: [256]u8 = undefined;
        if (std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
            pbuf[s.len] = 0;
            _ = std.c.unlink(pbuf[0..s.len :0].ptr);
        } else |_| {}
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    const tier_u32: u32 = @intFromEnum(fmt.Tier.trellis_open_seg);
    {
        var w = try fmt.Writer.open(gpa, dir, .p1_trellis, fmt.default_shard_cap);
        defer w.deinit();
        var dg: fmt.TensorDesc = .{ .tier = tier_u32, .rotation = 1, .rate_q4 = @intFromEnum(rate_q4), .rows = I, .cols = H, .num_experts = E, .rot_seed_left = g_sl, .rot_seed_right = g_sr };
        try dg.setName("layers.0.mlp.experts.gate_proj");
        try w.addTensor(dg, enc_g.data, enc_g.scales, enc_g.open_seeds);

        var du: fmt.TensorDesc = .{ .tier = tier_u32, .rotation = 1, .rate_q4 = @intFromEnum(rate_q4), .rows = I, .cols = H, .num_experts = E, .rot_seed_left = u_sl, .rot_seed_right = u_sr };
        try du.setName("layers.0.mlp.experts.up_proj");
        try w.addTensor(du, enc_u.data, enc_u.scales, enc_u.open_seeds);
        try w.finalize();
    }

    var container = try fmt.Container.open(gpa, dir);
    defer container.deinit();
    try container.verifyAll();

    var ctx: glm.sioq.LoadCtx = .{ .container = container };
    defer ctx.container = null;
    const sh_buf = try device.bufferNoCopy(@ptrCast(container.shards[0].bytes.ptr), container.shards[0].bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer sh_buf.deinit();
    ctx.shard_bufs[0] = sh_buf;

    // dd_opt = null => down_is_affine = true!
    const layer = try glm.sioq.layerFromDescs(
        &ctx,
        0,
        E,
        I,
        H,
        container.findTensor("layers.0.mlp.experts.gate_proj").?,
        container.findTensor("layers.0.mlp.experts.up_proj").?,
        null,
    );
    try testing.expect(layer.down_is_affine);

    const x_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const x_bf16 = x_buf.slice(u16, R * H);
    const x_f32 = try gpa.alloc(f32, R * H);
    defer gpa.free(x_f32);
    for (0..R * H) |i| {
        const bf = h.f32ToBf16(h.randUniform(&rng, 0.5));
        x_bf16[i] = bf;
        x_f32[i] = h.bf16ToF32(bf);
    }

    const picks = [slots]u32{ 0, 2, 1, 0, 3, 2, 0, 1, 2, 3, 1, 3 };
    const pick_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer pick_buf.deinit();
    const uids_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer uids_buf.deinit();
    const umem_buf = try device.buffer(slots * 16 * 4, mtl.ResourceOptions.shared);
    defer umem_buf.deinit();
    const ucount_buf = try device.buffer(16, mtl.ResourceOptions.shared);
    defer ucount_buf.deinit();
    const wts_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const offsets_buf = try device.buffer((E + 1) * 4, mtl.ResourceOptions.shared);
    defer offsets_buf.deinit();
    const order_buf = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer order_buf.deinit();
    const act_dec_buf = try device.buffer(slots * I * 2, mtl.ResourceOptions.shared);
    defer act_dec_buf.deinit();
    const act_srt_buf = try device.buffer(slots * I * 2, mtl.ResourceOptions.shared);
    defer act_srt_buf.deinit();
    const ye_dec_buf = try device.buffer(slots * H * 2, mtl.ResourceOptions.shared);
    defer ye_dec_buf.deinit();
    const ye_srt_buf = try device.buffer(slots * H * 2, mtl.ResourceOptions.shared);
    defer ye_srt_buf.deinit();
    const sums_buf = try device.buffer(slots * G64 * 4, mtl.ResourceOptions.shared);
    defer sums_buf.deinit();

    const pick_s = pick_buf.slice(u32, slots);
    for (0..slots) |p| pick_s[p] = picks[p];
    const uids_s = uids_buf.slice(i32, slots);
    const umem_s = umem_buf.slice(i32, slots * 16);
    @memset(umem_s, -1);
    const wts_s = wts_buf.slice(f32, slots);
    @memset(wts_s, 1.0);
    const offsets_s = offsets_buf.slice(i32, E + 1);
    const order_s = order_buf.slice(u32, slots);

    var nu: usize = 0;
    var ord_cursor: usize = 0;
    offsets_s[0] = 0;
    for (0..E) |e_id| {
        var cnt: usize = 0;
        for (0..slots) |p| {
            if (picks[p] == e_id) {
                umem_s[nu * 16 + cnt] = @intCast(p);
                order_s[ord_cursor] = @intCast(p);
                ord_cursor += 1;
                cnt += 1;
            }
        }
        offsets_s[e_id + 1] = @intCast(ord_cursor);
        if (cnt > 0) {
            uids_s[nu] = @intCast(e_id);
            nu += 1;
        }
    }
    ucount_buf.slice(i32, 4)[0] = @intCast(nu);

    // Run BOTH decode mixed path (SIOQ gate/up -> bf16 scatter -> wide.byIds Q8G64 down)
    // and prompt mixed path (SIOQ gate/up -> bf16 sorted -> affine_mm mm8 gatherTo Q8G64 down)
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        glm.sioq.dispatch.moeDecodeGateUpToBf16(nx, enc, &layer, .{
            .x_in = .{ .buf = x_buf },
            .uids = .{ .buf = uids_buf },
            .umem = .{ .buf = umem_buf },
            .ucount = .{ .buf = ucount_buf },
            .wts = .{ .buf = wts_buf },
            .ye = .{ .buf = ye_dec_buf },
        }, .{ .buf = act_dec_buf }, R, topk, E, lim);
        glm.wide.byIds(&wp, enc, .{ .w = down_aff, .experts = E, .repeat = 1 }, .{ .buf = act_dec_buf }, .{ .buf = pick_buf }, .{ .buf = ye_dec_buf }, slots);

        glm.sioq.dispatch.moeSortedGateUpToBf16(nx, enc, &layer, .{ .buf = x_buf }, .{ .buf = offsets_buf }, .{ .buf = order_buf }, .{ .buf = act_srt_buf }, R, topk, E, lim);
        const mm8 = glm.wide.mm(&wp, down_aff).?;
        const Ref = glm.affine.Ref;
        glm.wide.affine_mm.rowSums(enc, mm8, 64, Ref{ .buf = act_srt_buf }, Ref{ .buf = sums_buf }, slots, I);
        glm.wide.affine_mm.gatherTo(enc, mm8, Ref{ .buf = act_srt_buf }, Ref{ .buf = sums_buf }, down_aff, Ref{ .buf = offsets_buf }, Ref{ .buf = ye_srt_buf }, Ref{ .buf = order_buf }, slots, E);
        enc.end();
        cb.commit();
        cb.wait();
    }

    // Compare against exact CPU fp32 reference (dequantized SIOQ gate/up -> clamped SwiGLU -> Q8G64 down)
    var err_dec_sq: f64 = 0.0;
    var err_srt_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var dec_vs_srt_sq: f64 = 0.0;
    const ye_dec = ye_dec_buf.slice(u16, slots * H);
    const ye_srt = ye_srt_buf.slice(u16, slots * H);

    const act_ref = try gpa.alloc(f32, I);
    defer gpa.free(act_ref);
    for (0..slots) |p| {
        const r = p / topk;
        const e_id = picks[p];
        const xr = x_f32[r * H ..][0..H];
        for (0..I) |i| {
            var gv: f64 = 0.0;
            var uv: f64 = 0.0;
            const wg = enc_g.w_deq[(e_id * I + i) * H ..][0..H];
            const wu = enc_u.w_deq[(e_id * I + i) * H ..][0..H];
            for (0..H) |j| {
                gv += @as(f64, xr[j]) * @as(f64, wg[j]);
                uv += @as(f64, xr[j]) * @as(f64, wu[j]);
            }
            const gf: f32 = @min(@as(f32, @floatCast(gv)), lim);
            const uf: f32 = std.math.clamp(@as(f32, @floatCast(uv)), -lim, lim);
            const sw: f32 = (gf / (1.0 + @exp(-gf))) * uf;
            act_ref[i] = h.bf16ToF32(h.f32ToBf16(sw));
        }
        for (0..H) |o| {
            var dv: f64 = 0.0;
            const wd = w_down_f32[(e_id * H + o) * I ..][0..I];
            for (0..I) |i| dv += @as(f64, act_ref[i]) * @as(f64, wd[i]);
            const ref_v: f64 = dv;
            const got_d: f64 = h.bf16ToF32(ye_dec[p * H + o]);
            const got_s: f64 = h.bf16ToF32(ye_srt[p * H + o]);
            err_dec_sq += (got_d - ref_v) * (got_d - ref_v);
            err_srt_sq += (got_s - ref_v) * (got_s - ref_v);
            dec_vs_srt_sq += (got_d - got_s) * (got_d - got_s);
            ref_sq += ref_v * ref_v;
        }
    }
    const rel_dec = @sqrt(err_dec_sq / ref_sq);
    const rel_srt = @sqrt(err_srt_sq / ref_sq);
    const rel_ds = @sqrt(dec_vs_srt_sq / ref_sq);
    std.debug.print(
        "[SIOQ GLM-5.3-Flash MIXED 4b/8b] rel_dec={d:.6} rel_srt={d:.6} dec_vs_srt={d:.6}\n",
        .{ rel_dec, rel_srt, rel_ds },
    );
    try testing.expect(rel_dec < 5e-3);
    try testing.expect(rel_srt < 5e-3);
    try testing.expect(rel_ds < 5e-3);
}

test "SIOQ GLM P0-08: sioq_glm_cert_scatter_fb handles n_fb = 64 (> 32) without dropping rows" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try glm.sioq.Pipes.initWithCaps(device, 1024 * 256, 1024 * 256, 256, 256);
    defer nx.deinit();

    const R: u32 = 64;
    const fb_rows = try device.buffer(R * 4, mtl.ResourceOptions.shared);
    defer fb_rows.deinit();
    const fb_picks = try device.buffer(R * 4, mtl.ResourceOptions.shared);
    defer fb_picks.deinit();
    const cert_stats = try device.buffer(16, mtl.ResourceOptions.shared);
    defer cert_stats.deinit();
    const picks_out = try device.buffer(R * 4, mtl.ResourceOptions.shared);
    defer picks_out.deinit();

    for (0..R) |i| {
        fb_rows.slice(u32, R)[i] = @intCast(i);
        fb_picks.slice(u32, R)[i] = @intCast(1000 + i);
        picks_out.slice(u32, R)[i] = 0xDEAD;
    }
    cert_stats.slice(u32, 4)[3] = R;

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    enc.setPipeline(nx.cert_scatter_fb);
    enc.setBuffer(fb_rows, 0, 0);
    enc.setBuffer(fb_picks, 0, 1);
    enc.setBuffer(cert_stats, 0, 2);
    enc.setBuffer(picks_out, 0, 3);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();

    for (0..R) |i| {
        try testing.expectEqual(@as(u32, @intCast(1000 + i)), picks_out.slice(u32, R)[i]);
    }
}
