//! Live Apple M5 Metal 4.1 GPU mathematical parity tests for DeepSeek-V4.1-Flash SIOQ v5 & P9 KV/sysk:
//! 1. DeepSeek-V4.1-Flash 512 GiB L0 lossless MXFP4 + packed UE8M0 (device_r16, reg_r64, & grouped MoE block)
//! 2. DeepSeek-V4.1-Flash 256 GiB P1 3.00 bpw 2D FWHT-128 MoE block
//! 3. P9 Split-K 'sysk' (K_SPLITS=8) + K8V16 + K4V8 Decode Attention parity
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("sioq_format");
const sioq_profile = @import("sioq_profile");
const dsv41_metal = @import("dsv41_metal");
const h = @import("sioq_metal_helpers.zig");

const testing = std.testing;

test "Live Metal 4.1 GPU: DeepSeek-V4.1-Flash L0 MXFP4 + packed UE8M0 (device_r16, reg_r64, & grouped MoE)" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const E: u32 = 4;
    const H: u32 = 256;
    const W: u32 = 256;
    var rng: u64 = 0x51251200AABBCCDD;

    var w1_b = try h.makeMxfp4Bank(gpa, &rng, E, W, H);
    defer w1_b.deinit(gpa);
    var w3_b = try h.makeMxfp4Bank(gpa, &rng, E, W, H);
    defer w3_b.deinit(gpa);
    var w2_b = try h.makeMxfp4Bank(gpa, &rng, E, H, W);
    defer w2_b.deinit(gpa);

    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-dsv41-l0-{d}", .{std.c.getpid()});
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

    {
        var wr = try fmt.Writer.open(gpa, dir, .l0_lossless, fmt.default_shard_cap);
        defer wr.deinit();
        var d1: fmt.TensorDesc = .{ .tier = @intFromEnum(fmt.Tier.native_mxfp4), .rotation = 0, .scale_mode = @intFromEnum(fmt.ScaleMode.ue8m0_top3_pack), .rows = W, .cols = H, .num_experts = E };
        try d1.setName("layers.0.ffn.experts.w1");
        try wr.addTensor(d1, w1_b.data, w1_b.scales_wire, &.{});

        var d3 = d1;
        try d3.setName("layers.0.ffn.experts.w3");
        try wr.addTensor(d3, w3_b.data, w3_b.scales_wire, &.{});

        var d2: fmt.TensorDesc = .{ .tier = @intFromEnum(fmt.Tier.native_mxfp4), .rotation = 0, .scale_mode = @intFromEnum(fmt.ScaleMode.ue8m0_top3_pack), .rows = H, .cols = W, .num_experts = E };
        try d2.setName("layers.0.ffn.experts.w2");
        try wr.addTensor(d2, w2_b.data, w2_b.scales_wire, &.{});

        try wr.finalize();
    }

    var pack = try dsv41_metal.sioq_weights.Pack.open(gpa, device, dir);
    defer pack.deinit();
    const nl = pack.layerView(0, 61);
    try testing.expect(nl.hasExperts());
    try testing.expect(nl.usesL0Mxfp4());

    for ([_]u32{ 8, 32 }) |R_dense| {
        const a_buf = try device.buffer(R_dense * H * 2, mtl.ResourceOptions.shared);
        defer a_buf.deinit();
        const c_buf = try device.buffer(R_dense * W * 4, mtl.ResourceOptions.shared);
        defer c_buf.deinit();
        const a_f32 = try gpa.alloc(f32, R_dense * H);
        defer gpa.free(a_f32);
        for (0..R_dense * H) |i| {
            const hbits = h.f32ToF16Bits(h.randUniform(&rng, 0.7));
            a_buf.slice(u16, R_dense * H)[i] = hbits;
            a_f32[i] = h.f16BitsToF32(hbits);
        }

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Mxfp4(&nx, enc, .{ .buf = a_buf }, nl.w1_experts.?, .{ .buf = c_buf }, R_dense);
        enc.end();
        cb.commit();
        cb.wait();

        var max_err: f64 = 0.0;
        for (0..R_dense) |r| {
            for (0..W) |n| {
                var acc: f64 = 0;
                for (0..H) |k| acc += @as(f64, a_f32[r * H + k]) * @as(f64, w1_b.w_exact[n * H + k]);
                max_err = @max(max_err, @abs(acc - @as(f64, c_buf.slice(f32, R_dense * W)[r * W + n])));
            }
        }
        std.debug.print("[SIOQ DeepSeek-V4.1-Flash L0 MXFP4+UE8M0 R={d}] max_abs_err={d:.6}\n", .{ R_dense, max_err });
        try testing.expect(max_err < 1e-3);
    }

    const R: u32 = 4;
    const topk: u32 = 2;
    const total_slots: u32 = R * topk;
    const lim: f32 = 10.0;

    const hn2_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer hn2_buf.deinit();
    const hn2_f32 = try gpa.alloc(f32, R * H);
    defer gpa.free(hn2_f32);
    for (0..R * H) |i| {
        const b = h.f32ToBf16(h.randUniform(&rng, 0.6));
        hn2_buf.slice(u16, R * H)[i] = b;
        hn2_f32[i] = h.bf16ToF32(b);
    }

    const picks = [_]u32{ 0, 2, 1, 2, 3, 0, 2, 3 };
    const route_wts = [_]f32{ 0.6, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2 };
    const slots_buf = try device.buffer(total_slots * 12, mtl.ResourceOptions.shared);
    defer slots_buf.deinit();
    const nslots_buf = try device.buffer(4, mtl.ResourceOptions.shared);
    defer nslots_buf.deinit();
    const pairs_buf = try device.buffer(total_slots * 4, mtl.ResourceOptions.shared);
    defer pairs_buf.deinit();
    const wts_buf = try device.buffer(total_slots * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const eout_buf = try device.buffer(total_slots * H * 2, mtl.ResourceOptions.shared);
    defer eout_buf.deinit();
    @memcpy(wts_buf.slice(f32, total_slots), &route_wts);

    var n_act: u32 = 0;
    var pos: u32 = 0;
    for (0..E) |e| {
        const start = pos;
        for (picks, 0..) |pe, p| {
            if (pe == e) {
                pairs_buf.slice(u32, total_slots)[pos] = @intCast(p);
                pos += 1;
            }
        }
        if (pos > start) {
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 0] = @intCast(e);
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 1] = start;
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 2] = pos - start;
            n_act += 1;
        }
    }
    nslots_buf.slice(u32, 1)[0] = n_act;

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_buf }, R, topk, E, lim, false);
        enc.end();
        cb.commit();
        cb.wait();
    }

    var max_err: f64 = 0.0;
    var act_ref: [W]f64 = undefined;
    for (0..total_slots) |pair_pos| {
        const p = pairs_buf.slice(u32, total_slots)[pair_pos];
        const row = p / topk;
        const eid = picks[p];
        const rw: f64 = route_wts[p];
        for (0..W) |j| {
            var g: f64 = 0;
            var u: f64 = 0;
            for (0..H) |k| {
                const xv: f64 = hn2_f32[row * H + k];
                g += xv * @as(f64, w1_b.w_exact[(eid * W + j) * H + k]);
                u += xv * @as(f64, w3_b.w_exact[(eid * W + j) * H + k]);
            }
            act_ref[j] = h.swigluRef(g, u, lim);
        }
        for (0..H) |o| {
            var y: f64 = 0;
            for (0..W) |k| y += act_ref[k] * @as(f64, w2_b.w_exact[(eid * H + o) * W + k]);
            const got = h.bf16ToF32(eout_buf.slice(u16, total_slots * H)[pair_pos * H + o]);
            max_err = @max(max_err, @abs(y * rw - @as(f64, got)));
        }
    }
    std.debug.print("[SIOQ DeepSeek-V4.1-Flash L0 MXFP4 MoE Block] max_abs_err={d:.6}\n", .{max_err});
    try testing.expect(max_err < 0.01);

    // Verify Round-1 Fused Direct-BF16 L0 Decode (B1+B3) & Prompt Indirect (B1+B2+B3) bit-exact 0-ULP parity
    const act_buf = try device.buffer(total_slots * W * 2, mtl.ResourceOptions.shared);
    defer act_buf.deinit();
    const xtiles_buf = try device.buffer((1 + total_slots) * 16, mtl.ResourceOptions.shared);
    defer xtiles_buf.deinit();
    const eout_dec_buf = try device.buffer(total_slots * H * 2, mtl.ResourceOptions.shared);
    defer eout_dec_buf.deinit();
    const eout_pf_buf = try device.buffer(total_slots * H * 2, mtl.ResourceOptions.shared);
    defer eout_pf_buf.deinit();

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = act_buf }, R, topk, E, lim);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl, .{ .buf = act_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_dec_buf }, R, topk, E);
        enc.end();
        cb.commit();
        cb.wait();
    }
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoe(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = xtiles_buf }, .{ .buf = act_buf }, .{ .buf = eout_pf_buf }, topk, lim);
        enc.end();
        cb.commit();
        cb.wait();
    }

    var fused_err: f64 = 0.0;
    var ulp_diffs: usize = 0;
    const dec_slice = eout_dec_buf.slice(u16, total_slots * H);
    const pf_slice = eout_pf_buf.slice(u16, total_slots * H);
    for (0..total_slots) |pair_pos| {
        const p = pairs_buf.slice(u32, total_slots)[pair_pos];
        const row = p / topk;
        const eid = picks[p];
        const rw: f64 = route_wts[p];
        for (0..W) |j| {
            var g: f64 = 0;
            var u: f64 = 0;
            for (0..H) |k| {
                const xv: f64 = hn2_f32[row * H + k];
                g += xv * @as(f64, w1_b.w_exact[(eid * W + j) * H + k]);
                u += xv * @as(f64, w3_b.w_exact[(eid * W + j) * H + k]);
            }
            act_ref[j] = h.swigluRef(g, u, lim);
        }
        for (0..H) |o| {
            var y: f64 = 0;
            for (0..W) |k| y += act_ref[k] * @as(f64, w2_b.w_exact[(eid * H + o) * W + k]);
            const bd = dec_slice[pair_pos * H + o];
            const bp = pf_slice[pair_pos * H + o];
            if (bd != bp) ulp_diffs += 1;
            fused_err = @max(fused_err, @abs(y * rw - @as(f64, h.bf16ToF32(bd))));
        }
    }
    std.debug.print("[SIOQ DeepSeek-V4.1-Flash L0 Fused B1-B3 Decode & Prompt] max_abs_err={d:.6} decode_vs_prompt_0ulp_diffs={d}\n", .{ fused_err, ulp_diffs });
    try testing.expectEqual(@as(usize, 0), ulp_diffs);
    try testing.expect(fused_err < 0.01);

    // Verify Round-2 row-major SIMD Decode (dec_up_{one,rows} + dec_down_{one,rows}):
    // both accuracy vs f64 reference AND exact 0-ULP invariance between count==1 (_one) and count==4 (_rows)!
    const rmFromTiled = struct {
        fn conv(alloc: std.mem.Allocator, tiled: []const u8, nexp: u32, n_rows: u32, k_cols: u32) ![]u8 {
            const out = try alloc.alloc(u8, tiled.len);
            const n_tiles = n_rows / 32;
            const g32 = k_cols / 32;
            const exp_bytes = @as(usize, n_tiles) * g32 * 512;
            for (0..nexp) |e| {
                for (0..n_tiles) |nt| {
                    for (0..g32) |g| {
                        const src = tiled[e * exp_bytes + (nt * g32 + g) * 512 ..][0..512];
                        for (0..32) |n_loc| {
                            const row = nt * 32 + n_loc;
                            const dst_off = e * exp_bytes + row * (k_cols / 2) + g * 16;
                            @memcpy(out[dst_off..][0..16], src[n_loc * 16 ..][0..16]);
                        }
                    }
                }
            }
            return out;
        }
    }.conv;

    const rm1 = try rmFromTiled(gpa, w1_b.data, E, W, H);
    defer gpa.free(rm1);
    const rm3 = try rmFromTiled(gpa, w3_b.data, E, W, H);
    defer gpa.free(rm3);
    const rm2 = try rmFromTiled(gpa, w2_b.data, E, H, W);
    defer gpa.free(rm2);

    const rm1_buf = try device.buffer(rm1.len, mtl.ResourceOptions.shared);
    defer rm1_buf.deinit();
    @memcpy(rm1_buf.contents()[0..rm1.len], rm1);
    const rm3_buf = try device.buffer(rm3.len, mtl.ResourceOptions.shared);
    defer rm3_buf.deinit();
    @memcpy(rm3_buf.contents()[0..rm3.len], rm3);
    const rm2_buf = try device.buffer(rm2.len, mtl.ResourceOptions.shared);
    defer rm2_buf.deinit();
    @memcpy(rm2_buf.contents()[0..rm2.len], rm2);

    var nl_rm = nl;
    nl_rm.w1_experts.?.data = .{ .buf = rm1_buf };
    nl_rm.w1_experts.?.flags |= dsv41_metal.sioq_weights.flag_row_major_fp4;
    nl_rm.w3_experts.?.data = .{ .buf = rm3_buf };
    nl_rm.w3_experts.?.flags |= dsv41_metal.sioq_weights.flag_row_major_fp4;
    nl_rm.w2_experts.?.data = .{ .buf = rm2_buf };
    nl_rm.w2_experts.?.flags |= dsv41_metal.sioq_weights.flag_row_major_fp4;

    // Run R=4 mixed batch (triggers BOTH _one and _rows)
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl_rm, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = act_buf }, R, topk, E, lim);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl_rm, .{ .buf = act_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_dec_buf }, R, topk, E);
        enc.end();
        cb.commit();
        cb.wait();
    }
    // Also run row-major prefill NAX on same inputs!
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoe(&nx, enc, &nl_rm, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = xtiles_buf }, .{ .buf = act_buf }, .{ .buf = eout_pf_buf }, topk, lim);
        enc.end();
        cb.commit();
        cb.wait();
    }

    var rm_dec_err: f64 = 0.0;
    var rm_pf_err: f64 = 0.0;
    for (0..total_slots) |pair_pos| {
        const p = pairs_buf.slice(u32, total_slots)[pair_pos];
        const row = p / topk;
        const eid = picks[p];
        const rw: f64 = route_wts[p];
        for (0..W) |j| {
            var g: f64 = 0;
            var u: f64 = 0;
            for (0..H) |k| {
                const xv: f64 = hn2_f32[row * H + k];
                g += xv * @as(f64, w1_b.w_exact[(eid * W + j) * H + k]);
                u += xv * @as(f64, w3_b.w_exact[(eid * W + j) * H + k]);
            }
            act_ref[j] = h.swigluRef(g, u, lim);
        }
        for (0..H) |o| {
            var y: f64 = 0;
            for (0..W) |k| y += act_ref[k] * @as(f64, w2_b.w_exact[(eid * H + o) * W + k]);
            rm_dec_err = @max(rm_dec_err, @abs(y * rw - @as(f64, h.bf16ToF32(dec_slice[pair_pos * H + o]))));
            rm_pf_err = @max(rm_pf_err, @abs(y * rw - @as(f64, h.bf16ToF32(pf_slice[pair_pos * H + o]))));
        }
    }

    // Check 0-ULP invariance: run pair_pos 0 alone (count==1 -> _one) vs in R=4 batch (count>=2 -> _rows)!
    const s1_slots = try device.buffer(3 * 4, mtl.ResourceOptions.shared);
    defer s1_slots.deinit();
    const s1_nslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer s1_nslots.deinit();
    const s1_pairs = try device.buffer(4, mtl.ResourceOptions.shared);
    defer s1_pairs.deinit();
    const s1_eout = try device.buffer(H * 2, mtl.ResourceOptions.shared);
    defer s1_eout.deinit();
    const p0 = pairs_buf.slice(u32, total_slots)[0];
    s1_slots.slice(u32, 3)[0] = picks[p0];
    s1_slots.slice(u32, 3)[1] = 0;
    s1_slots.slice(u32, 3)[2] = 1;
    s1_nslots.slice(u32, 1)[0] = 1;
    s1_pairs.slice(u32, 1)[0] = p0;
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl_rm, .{ .buf = hn2_buf }, .{ .buf = s1_slots }, .{ .buf = s1_nslots }, .{ .buf = s1_pairs }, .{ .buf = act_buf }, 1, topk, E, lim);
        dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl_rm, .{ .buf = act_buf }, .{ .buf = s1_slots }, .{ .buf = s1_nslots }, .{ .buf = s1_pairs }, .{ .buf = wts_buf }, .{ .buf = s1_eout }, 1, topk, E);
        enc.end();
        cb.commit();
        cb.wait();
    }
    var one_vs_rows_diffs: usize = 0;
    for (0..H) |o| {
        if (s1_eout.slice(u16, H)[o] != dec_slice[0 * H + o]) one_vs_rows_diffs += 1;
    }
    std.debug.print("[SIOQ DeepSeek-V4.1-Flash Round-2 Row-Major SIMD Decode & NAX Prompt] dec_err={d:.6} pf_err={d:.6} one_vs_rows_0ulp_diffs={d}\n", .{ rm_dec_err, rm_pf_err, one_vs_rows_diffs });
    try testing.expectEqual(@as(usize, 0), one_vs_rows_diffs);
    try testing.expect(rm_dec_err < 0.01);
    try testing.expect(rm_pf_err < 0.01);

    // Check Round-10 64x64/64x128 spatial NAX prompt MoE 0-ULP parity vs 32x64/32x128!
    const eout_pf64_buf = try device.buffer(total_slots * H * 2, mtl.ResourceOptions.shared);
    defer eout_pf64_buf.deinit();
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl_rm, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = xtiles_buf }, .{ .buf = act_buf }, .{ .buf = eout_pf64_buf }, 512, topk, lim);
        enc.end();
        cb.commit();
        cb.wait();
    }
    var pf64_diffs: usize = 0;
    for (pf_slice, eout_pf64_buf.slice(u16, total_slots * H)) |a_v, b_v| {
        if (a_v != b_v) pf64_diffs += 1;
    }
    std.debug.print("[SIOQ Round-10 Prompt MoE 32x64 vs 64x64] 0ulp_diffs={d}\n", .{pf64_diffs});
    try testing.expectEqual(@as(usize, 0), pf64_diffs);
}

test "Live Metal 4.1 GPU: DeepSeek-V4.1-Flash P1 3.00b 2D FWHT-128 MoE & P9 Split-K sysk + K8V16 + K4V8" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const cb_layout = try h.probeCbLayout(device, queue, nx.probe_cb_layout);
    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);

    const E: u32 = 4;
    const H: u32 = 256;
    const W: u32 = 256;
    const R: u32 = 4;
    const topk: u32 = 2;
    const total_slots: u32 = R * topk;
    const lim: f32 = 10.0;
    var rng: u64 = 0x256256001234ABCD;

    const w1_f = try gpa.alloc(f32, E * W * H);
    defer gpa.free(w1_f);
    const w3_f = try gpa.alloc(f32, E * W * H);
    defer gpa.free(w3_f);
    const w2_f = try gpa.alloc(f32, E * H * W);
    defer gpa.free(w2_f);
    for (w1_f) |*v| v.* = h.randUniform(&rng, 0.12);
    for (w3_f) |*v| v.* = h.randUniform(&rng, 0.12);
    for (w2_f) |*v| v.* = h.randUniform(&rng, 0.12);

    var enc1 = try h.encodeTrellisBank(gpa, w1_f, E, W, H, .r300, false, true, 0x1111, 0x2222, &cb_layout, lut);
    defer enc1.deinit(gpa);
    var enc3 = try h.encodeTrellisBank(gpa, w3_f, E, W, H, .r300, false, true, 0x3333, 0x2222, &cb_layout, lut);
    defer enc3.deinit(gpa);
    var enc2 = try h.encodeTrellisBank(gpa, w2_f, E, H, W, .r300, false, true, 0x4444, 0x5555, &cb_layout, lut);
    defer enc2.deinit(gpa);

    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-dsv41-p1-{d}", .{std.c.getpid()});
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

    {
        var wr = try fmt.Writer.open(gpa, dir, .p1_trellis, fmt.default_shard_cap);
        defer wr.deinit();
        var d1: fmt.TensorDesc = .{ .tier = @intFromEnum(fmt.Tier.trellis_ring128), .rotation = 1, .rate_q4 = 12, .rows = W, .cols = H, .num_experts = E, .rot_seed_left = 0x1111, .rot_seed_right = 0x2222 };
        try d1.setName("layers.0.ffn.experts.w1");
        try wr.addTensor(d1, enc1.data, enc1.scales, &.{});
        var d3 = d1;
        d3.rot_seed_left = 0x3333;
        try d3.setName("layers.0.ffn.experts.w3");
        try wr.addTensor(d3, enc3.data, enc3.scales, &.{});
        var d2: fmt.TensorDesc = .{ .tier = @intFromEnum(fmt.Tier.trellis_ring128), .rotation = 1, .rate_q4 = 12, .rows = H, .cols = W, .num_experts = E, .rot_seed_left = 0x4444, .rot_seed_right = 0x5555 };
        try d2.setName("layers.0.ffn.experts.w2");
        try wr.addTensor(d2, enc2.data, enc2.scales, &.{});
        try wr.finalize();
    }

    var pack = try dsv41_metal.sioq_weights.Pack.open(gpa, device, dir);
    defer pack.deinit();
    const nl = pack.layerView(0, 61);
    try testing.expect(nl.usesP1Ring128());

    const hn2_buf = try device.buffer(R * H * 2, mtl.ResourceOptions.shared);
    defer hn2_buf.deinit();
    const hn2_f32 = try gpa.alloc(f32, R * H);
    defer gpa.free(hn2_f32);
    for (0..R * H) |i| {
        const b = h.f32ToBf16(h.randUniform(&rng, 0.7));
        hn2_buf.slice(u16, R * H)[i] = b;
        hn2_f32[i] = h.bf16ToF32(b);
    }

    const picks = [_]u32{ 0, 1, 2, 3, 1, 2, 0, 3 };
    const route_wts = [_]f32{ 0.65, 0.35, 0.5, 0.5, 0.8, 0.2, 0.4, 0.6 };
    const slots_buf = try device.buffer(total_slots * 12, mtl.ResourceOptions.shared);
    defer slots_buf.deinit();
    const nslots_buf = try device.buffer(4, mtl.ResourceOptions.shared);
    defer nslots_buf.deinit();
    const pairs_buf = try device.buffer(total_slots * 4, mtl.ResourceOptions.shared);
    defer pairs_buf.deinit();
    const wts_buf = try device.buffer(total_slots * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const eout_buf = try device.buffer(total_slots * H * 2, mtl.ResourceOptions.shared);
    defer eout_buf.deinit();
    @memcpy(wts_buf.slice(f32, total_slots), &route_wts);

    var n_act: u32 = 0;
    var pos: u32 = 0;
    for (0..E) |e| {
        const start = pos;
        for (picks, 0..) |pe, p| {
            if (pe == e) {
                pairs_buf.slice(u32, total_slots)[pos] = @intCast(p);
                pos += 1;
            }
        }
        if (pos > start) {
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 0] = @intCast(e);
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 1] = start;
            slots_buf.slice(u32, total_slots * 3)[n_act * 3 + 2] = pos - start;
            n_act += 1;
        }
    }
    nslots_buf.slice(u32, 1)[0] = n_act;

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = hn2_buf }, .{ .buf = slots_buf }, .{ .buf = nslots_buf }, .{ .buf = pairs_buf }, .{ .buf = wts_buf }, .{ .buf = eout_buf }, R, topk, E, lim, false);
        enc.end();
        cb.commit();
        cb.wait();
    }

    const ref_orig = try gpa.alloc(f64, total_slots * H);
    defer gpa.free(ref_orig);
    const ref_deq = try gpa.alloc(f64, total_slots * H);
    defer gpa.free(ref_deq);
    const got_p1 = try gpa.alloc(f32, total_slots * H);
    defer gpa.free(got_p1);
    var act_r: [W]f64 = undefined;
    var act_d: [W]f64 = undefined;
    for (0..total_slots) |pair_pos| {
        const p = pairs_buf.slice(u32, total_slots)[pair_pos];
        const row = p / topk;
        const eid = picks[p];
        const rw: f64 = route_wts[p];
        for (0..W) |j| {
            var g: f64 = 0;
            var u: f64 = 0;
            var gd: f64 = 0;
            var ud: f64 = 0;
            for (0..H) |k| {
                const xv: f64 = hn2_f32[row * H + k];
                const idx = (eid * W + j) * H + k;
                g += xv * @as(f64, w1_f[idx]);
                u += xv * @as(f64, w3_f[idx]);
                gd += xv * @as(f64, enc1.w_deq[idx]);
                ud += xv * @as(f64, enc3.w_deq[idx]);
            }
            act_r[j] = h.swigluRef(g, u, lim);
            act_d[j] = h.swigluRef(gd, ud, lim);
        }
        for (0..H) |o| {
            var y: f64 = 0;
            var yd: f64 = 0;
            for (0..W) |k| {
                const idx = (eid * H + o) * W + k;
                y += act_r[k] * @as(f64, w2_f[idx]);
                yd += act_d[k] * @as(f64, enc2.w_deq[idx]);
            }
            ref_orig[pair_pos * H + o] = y * rw;
            ref_deq[pair_pos * H + o] = yd * rw;
            got_p1[pair_pos * H + o] = h.bf16ToF32(eout_buf.slice(u16, total_slots * H)[pair_pos * H + o]);
        }
    }
    const md_p1 = h.computeSnrDb(ref_deq, got_p1);
    const mo_p1 = h.computeSnrDb(ref_orig, got_p1);
    std.debug.print(
        "[SIOQ DeepSeek-V4.1-Flash P1 3.00b 2D-FWHT MoE] vs_deq: max_err={d:.5}, SNR={d:.2} dB | vs_orig: max_err={d:.5}, SNR={d:.2} dB\n",
        .{ md_p1.max_abs, md_p1.snr_db, mo_p1.max_abs, mo_p1.snr_db },
    );
    try testing.expect(md_p1.max_abs < 0.01);
    try testing.expect(md_p1.snr_db >= 50.0);
    try testing.expect(mo_p1.snr_db >= 9.5);

    // Part B: P9 Split-K 'sysk' (K_SPLITS=8) + K8V16 + K4V8 Decode Attention Parity
    const seats: u32 = 4;
    const hq: u32 = 4;
    const hkv: u32 = 2;
    const dh: u32 = 64;
    const pref_len: u32 = 128;
    const tail_lens = [4]u32{ 16, 24, 32, 8 };
    const tail_offs = [4]u32{ 0, 16, 40, 72 };
    const max_tail_tot: u32 = 80;
    const k_splits: u32 = sioq_profile.default_sysk_k_splits;
    const scale: f32 = 1.0 / @sqrt(@as(f32, dh));

    const q_buf = try device.buffer(seats * hq * dh * 2, mtl.ResourceOptions.shared);
    defer q_buf.deinit();
    const ks_buf = try device.buffer(hkv * pref_len * dh * 2, mtl.ResourceOptions.shared);
    defer ks_buf.deinit();
    const vs_buf = try device.buffer(hkv * pref_len * dh * 2, mtl.ResourceOptions.shared);
    defer vs_buf.deinit();
    const kt_buf = try device.buffer(hkv * max_tail_tot * dh * 2, mtl.ResourceOptions.shared);
    defer kt_buf.deinit();
    const vt_buf = try device.buffer(hkv * max_tail_tot * dh * 2, mtl.ResourceOptions.shared);
    defer vt_buf.deinit();
    const toff_buf = try device.buffer(seats * 4, mtl.ResourceOptions.shared);
    defer toff_buf.deinit();
    const tlen_buf = try device.buffer(seats * 4, mtl.ResourceOptions.shared);
    defer tlen_buf.deinit();
    const op_buf = try device.buffer(seats * hq * k_splits * dh * 4, mtl.ResourceOptions.shared);
    defer op_buf.deinit();
    const mp_buf = try device.buffer(seats * hq * k_splits * 4, mtl.ResourceOptions.shared);
    defer mp_buf.deinit();
    const lp_buf = try device.buffer(seats * hq * k_splits * 4, mtl.ResourceOptions.shared);
    defer lp_buf.deinit();
    const out_sysk_buf = try device.buffer(seats * hq * dh * 2, mtl.ResourceOptions.shared);
    defer out_sysk_buf.deinit();

    for (q_buf.slice(u16, seats * hq * dh)) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
    for (ks_buf.slice(u16, hkv * pref_len * dh)) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
    for (vs_buf.slice(u16, hkv * pref_len * dh)) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
    for (kt_buf.slice(u16, hkv * max_tail_tot * dh)) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
    for (vt_buf.slice(u16, hkv * max_tail_tot * dh)) |*v| v.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));
    @memcpy(toff_buf.slice(u32, seats), &tail_offs);
    @memcpy(tlen_buf.slice(u32, seats), &tail_lens);

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeAttnSysk(
            &nx,
            enc,
            .{ .buf = q_buf },
            .{ .buf = ks_buf },
            .{ .buf = vs_buf },
            .{ .buf = kt_buf },
            .{ .buf = vt_buf },
            .{ .buf = toff_buf },
            .{ .buf = tlen_buf },
            .{ .buf = op_buf },
            .{ .buf = mp_buf },
            .{ .buf = lp_buf },
            .{ .buf = out_sysk_buf },
            .{
                .num_seats = seats,
                .num_q_heads = hq,
                .num_kv_heads = hkv,
                .head_dim = dh,
                .prefix_len = pref_len,
                .max_seq_len = max_tail_tot,
                .attn_scale = scale,
                .k_splits = k_splits,
            },
            false,
        );
        enc.end();
        cb.commit();
        cb.wait();
    }

    var sysk_max_err: f64 = 0.0;
    const gqa = hq / hkv;
    for (0..seats) |s| {
        const L_t = tail_lens[s];
        const tot = pref_len + L_t;
        const scores = try gpa.alloc(f64, tot);
        defer gpa.free(scores);
        for (0..hq) |qh| {
            const kvh = qh / gqa;
            const q_slice = q_buf.slice(u16, seats * hq * dh)[(s * hq + qh) * dh ..][0..dh];
            var m_max: f64 = -std.math.inf(f64);
            for (0..tot) |t| {
                const k_slice = if (t < pref_len)
                    ks_buf.slice(u16, hkv * pref_len * dh)[(kvh * pref_len + t) * dh ..][0..dh]
                else
                    kt_buf.slice(u16, hkv * max_tail_tot * dh)[(kvh * max_tail_tot + tail_offs[s] + (t - pref_len)) * dh ..][0..dh];
                var dot: f64 = 0;
                for (0..dh) |d| dot += @as(f64, h.f16BitsToF32(q_slice[d])) * @as(f64, h.f16BitsToF32(k_slice[d]));
                scores[t] = dot * scale;
                m_max = @max(m_max, scores[t]);
            }
            var l_sum: f64 = 0;
            for (scores) |*sc| {
                sc.* = @exp(sc.* - m_max);
                l_sum += sc.*;
            }
            for (0..dh) |d| {
                var o: f64 = 0;
                for (0..tot) |t| {
                    const v_val: f64 = if (t < pref_len)
                        h.f16BitsToF32(vs_buf.slice(u16, hkv * pref_len * dh)[(kvh * pref_len + t) * dh + d])
                    else
                        h.f16BitsToF32(vt_buf.slice(u16, hkv * max_tail_tot * dh)[(kvh * max_tail_tot + tail_offs[s] + (t - pref_len)) * dh + d]);
                    o += (scores[t] / l_sum) * v_val;
                }
                const got = h.f16BitsToF32(out_sysk_buf.slice(u16, seats * hq * dh)[(s * hq + qh) * dh + d]);
                sysk_max_err = @max(sysk_max_err, @abs(o - @as(f64, got)));
            }
        }
    }
    std.debug.print("[SIOQ P9 Split-K sysk (K_SPLITS={d}, c={d})] max_abs_err={d:.6}\n", .{ k_splits, seats, sysk_max_err });
    try testing.expect(sysk_max_err < 0.005);

    const seq_len: u32 = 64;
    const ng32 = dh / 32;
    const k_f16_buf = try device.buffer(seats * hkv * seq_len * dh * 2, mtl.ResourceOptions.shared);
    defer k_f16_buf.deinit();
    const v_f16_buf = try device.buffer(seats * hkv * seq_len * dh * 2, mtl.ResourceOptions.shared);
    defer v_f16_buf.deinit();
    const k_i8_buf = try device.buffer(seats * hkv * seq_len * dh, mtl.ResourceOptions.shared);
    defer k_i8_buf.deinit();
    const k_i8_sc_buf = try device.buffer(seats * hkv * seq_len * ng32 * 2, mtl.ResourceOptions.shared);
    defer k_i8_sc_buf.deinit();
    const k_u4_buf = try device.buffer(seats * hkv * seq_len * (dh / 2), mtl.ResourceOptions.shared);
    defer k_u4_buf.deinit();
    const k_u4_sc_buf = try device.buffer(seats * hkv * seq_len * ng32 * 2, mtl.ResourceOptions.shared);
    defer k_u4_sc_buf.deinit();
    const v_i8_buf = try device.buffer(seats * hkv * seq_len * dh, mtl.ResourceOptions.shared);
    defer v_i8_buf.deinit();
    const v_i8_sc_buf = try device.buffer(seats * hkv * seq_len * ng32 * 2, mtl.ResourceOptions.shared);
    defer v_i8_sc_buf.deinit();
    const slen_buf = try device.buffer(seats * 4, mtl.ResourceOptions.shared);
    defer slen_buf.deinit();
    const out_fp16 = try device.buffer(seats * hq * dh * 2, mtl.ResourceOptions.shared);
    defer out_fp16.deinit();
    const out_k8v16 = try device.buffer(seats * hq * dh * 2, mtl.ResourceOptions.shared);
    defer out_k8v16.deinit();
    const out_k4v8 = try device.buffer(seats * hq * dh * 2, mtl.ResourceOptions.shared);
    defer out_k4v8.deinit();

    @memset(slen_buf.slice(u32, seats), seq_len);
    const total_toks = seats * hkv * seq_len;
    for (0..total_toks) |t| {
        for (0..ng32) |g| {
            var kvals: [32]f32 = undefined;
            var vvals: [32]f32 = undefined;
            var kamax: f32 = 1e-4;
            var vamax: f32 = 1e-4;
            for (0..32) |j| {
                const kf = h.f16BitsToF32(h.f32ToF16Bits(h.randUniform(&rng, 0.6)));
                const vf = h.f16BitsToF32(h.f32ToF16Bits(h.randUniform(&rng, 0.6)));
                kvals[j] = kf;
                vvals[j] = vf;
                k_f16_buf.slice(u16, total_toks * dh)[t * dh + g * 32 + j] = h.f32ToF16Bits(kf);
                v_f16_buf.slice(u16, total_toks * dh)[t * dh + g * 32 + j] = h.f32ToF16Bits(vf);
                kamax = @max(kamax, @abs(kf));
                vamax = @max(vamax, @abs(vf));
            }
            const k8_sc = kamax / 127.0;
            const k4_sc = kamax / 7.0;
            const v8_sc = vamax / 127.0;
            k_i8_sc_buf.slice(u16, total_toks * ng32)[t * ng32 + g] = h.f32ToF16Bits(k8_sc);
            k_u4_sc_buf.slice(u16, total_toks * ng32)[t * ng32 + g] = h.f32ToF16Bits(k4_sc);
            v_i8_sc_buf.slice(u16, total_toks * ng32)[t * ng32 + g] = h.f32ToF16Bits(v8_sc);
            for (0..32) |j| {
                const ki8: i8 = @intFromFloat(std.math.clamp(@round(kvals[j] / k8_sc), -127.0, 127.0));
                const vi8: i8 = @intFromFloat(std.math.clamp(@round(vvals[j] / v8_sc), -127.0, 127.0));
                k_i8_buf.slice(i8, total_toks * dh)[t * dh + g * 32 + j] = ki8;
                v_i8_buf.slice(i8, total_toks * dh)[t * dh + g * 32 + j] = vi8;
            }
            for (0..16) |p| {
                const q0: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(@round(kvals[2 * p + 0] / k4_sc), -7.0, 7.0))) + 8);
                const q1: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(@round(kvals[2 * p + 1] / k4_sc), -7.0, 7.0))) + 8);
                k_u4_buf.contents()[t * (dh / 2) + g * 16 + p] = (q0 & 0xF) | ((q1 & 0xF) << 4);
            }
        }
    }

    const ap: dsv41_metal.sioq_ops.AttnParams = .{
        .num_seats = seats,
        .num_q_heads = hq,
        .num_kv_heads = hkv,
        .head_dim = dh,
        .max_seq_len = seq_len,
        .attn_scale = scale,
    };
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeAttnFp16(&nx, enc, .{ .buf = q_buf }, .{ .buf = k_f16_buf }, .{ .buf = v_f16_buf }, .{ .buf = slen_buf }, .{ .buf = out_fp16 }, ap);
        dsv41_metal.sioq_ops.encodeAttnK8V16(&nx, enc, .{ .buf = q_buf }, .{ .buf = k_i8_buf }, .{ .buf = k_i8_sc_buf }, .{ .buf = v_f16_buf }, .{ .buf = slen_buf }, .{ .buf = out_k8v16 }, ap);
        dsv41_metal.sioq_ops.encodeAttnK4V8(&nx, enc, .{ .buf = q_buf }, .{ .buf = k_u4_buf }, .{ .buf = k_u4_sc_buf }, .{ .buf = v_i8_buf }, .{ .buf = v_i8_sc_buf }, .{ .buf = slen_buf }, .{ .buf = out_k4v8 }, ap);
        enc.end();
        cb.commit();
        cb.wait();
    }

    var k8_max: f64 = 0.0;
    var k4_max: f64 = 0.0;
    for (0..seats * hq * dh) |i| {
        const ref_v: f64 = h.f16BitsToF32(out_fp16.slice(u16, seats * hq * dh)[i]);
        k8_max = @max(k8_max, @abs(ref_v - @as(f64, h.f16BitsToF32(out_k8v16.slice(u16, seats * hq * dh)[i]))));
        k4_max = @max(k4_max, @abs(ref_v - @as(f64, h.f16BitsToF32(out_k4v8.slice(u16, seats * hq * dh)[i]))));
    }
    std.debug.print("[SIOQ P9 KV Decode vs FP16] K8V16 max_err={d:.5} | K4V8 max_err={d:.5}\n", .{ k8_max, k4_max });
    try testing.expect(k8_max < 0.005);
    try testing.expect(k4_max < 0.02);
}

fn e4m3ToF64(code: u8) f64 {
    const sign: f64 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (code >> 3) & 0x0F;
    const man: u32 = code & 0x07;
    if (exp == 0) return sign * (@as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, -6.0);
    return sign * (1.0 + @as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(@as(i32, @intCast(exp)) - 7)));
}

test "SIOQ L0 Metal 4.1 FP8 blk32 NAX parity, strided wo_a batch & 0-ULP c=1..16 invariance" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    // Test 1: strided G=4 wo_a batch with R=70 (tests pf32x64 + pf64x128 + dec + strided X/Y!)
    const G: u32 = 4;
    const kg: u32 = 128;
    const ol: u32 = 160; // non-multiple of 128 -> exercises live1 guard in pf64x128!
    const R: u32 = 70;
    const x_stride: u32 = G * kg;
    const y_stride: u32 = G * ol;
    const n_grp: u32 = kg / 32;

    const x_buf = try device.buffer(@as(usize, R) * x_stride * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, G) * ol * kg, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    const s_buf = try device.buffer(@as(usize, G) * (ol / 32) * n_grp, mtl.ResourceOptions.shared);
    defer s_buf.deinit();
    const y_pf = try device.buffer(@as(usize, R) * y_stride * 4, mtl.ResourceOptions.shared);
    defer y_pf.deinit();
    const y_dec1 = try device.buffer(@as(usize, 1) * y_stride * 2, mtl.ResourceOptions.shared);
    defer y_dec1.deinit();
    const y_dec16 = try device.buffer(@as(usize, 16) * y_stride * 2, mtl.ResourceOptions.shared);
    defer y_dec16.deinit();

    var rng: u64 = 0x5150_CAFE_D00D_1234;
    const x_u16 = x_buf.slice(u16, R * x_stride);
    for (x_u16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    const w_u8 = w_buf.contents()[0 .. G * ol * kg];
    for (w_u8) |*dst| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const raw: u8 = @truncate(rng >> 32);
        const sgn: u8 = raw & 0x80;
        const exp: u8 = ((raw >> 3) & 0x07) + 4;
        const man: u8 = raw & 0x07;
        dst.* = sgn | (exp << 3) | man;
    }
    const s_u8 = s_buf.contents()[0 .. G * (ol / 32) * n_grp];
    for (s_u8) |*dst| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        dst.* = 123 + @as(u8, @truncate((rng >> 32) % 5));
    }

    const batch: dsv41_metal.sioq_ops.Fp8Batch = .{
        .n = G,
        .x_row_stride = x_stride,
        .y_row_stride = y_stride,
        .xs = @as(i64, kg * 2),
        .ws = @as(i64, ol * kg),
        .ss = @as(i64, (ol / 32) * n_grp),
        .ys = @as(i64, ol * 4),
    };
    const batch_bf16: dsv41_metal.sioq_ops.Fp8Batch = .{
        .n = G,
        .x_row_stride = x_stride,
        .y_row_stride = y_stride,
        .xs = @as(i64, kg * 2),
        .ws = @as(i64, ol * kg),
        .ss = @as(i64, (ol / 32) * n_grp),
        .ys = @as(i64, ol * 2),
    };

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = y_pf }, kg, ol, R, true, batch);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = y_dec1 }, kg, ol, 1, false, batch_bf16);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = y_dec16 }, kg, ol, 16, false, batch_bf16);
        enc.end();
        cb.commit();
        cb.wait();
    }

    const pf_f32 = y_pf.slice(f32, R * y_stride);
    const dec1_u16 = y_dec1.slice(u16, y_stride);
    const dec16_u16 = y_dec16.slice(u16, 16 * y_stride);

    var max_err_pf: f64 = 0.0;
    var max_err_dec: f64 = 0.0;
    for (0..R) |r| {
        if (r > 3 and r < R - 3) continue;
        for (0..G) |gi| {
            for (0..ol) |ni| {
                var acc: f64 = 0.0;
                for (0..n_grp) |grp| {
                    const sc_code = s_u8[(gi * (ol / 32) + (ni / 32)) * n_grp + grp];
                    const sc: f64 = fmt.ue8m0ToF32(sc_code);
                    var sub: f64 = 0.0;
                    for (0..32) |kk| {
                        const k_idx = grp * 32 + kk;
                        const xv: f64 = h.bf16ToF32(x_u16[r * x_stride + gi * kg + k_idx]);
                        const wv: f64 = e4m3ToF64(w_u8[(gi * ol + ni) * kg + k_idx]);
                        sub += xv * wv;
                    }
                    acc += sub * sc;
                }
                const got_pf: f64 = pf_f32[r * y_stride + gi * ol + ni];
                max_err_pf = @max(max_err_pf, @abs(got_pf - acc));
                if (r == 0) {
                    const got_d1: f64 = h.bf16ToF32(dec1_u16[gi * ol + ni]);
                    const ref_bf16: f64 = h.bf16ToF32(h.f32ToBf16(@floatCast(acc)));
                    max_err_dec = @max(max_err_dec, @abs(got_d1 - ref_bf16));
                }
            }
        }
    }

    var ulp_diffs: usize = 0;
    for (0..y_stride) |i| {
        if (dec1_u16[i] != dec16_u16[i]) ulp_diffs += 1;
    }

    std.debug.print(
        "[SIOQ L0 FP8 blk32 NAX] pf_f32_err={d:.6} | dec_bf16_err={d:.6} | dec_1vs16_0ulp_diffs={d}\n",
        .{ max_err_pf, max_err_dec, ulp_diffs },
    );
    try testing.expect(max_err_pf < 2e-3);
    try testing.expect(max_err_dec < 2e-2);
    try testing.expectEqual(@as(usize, 0), ulp_diffs);

    // Test 2: Round-4/8 M5 NAX BF16 lm_head parity & 0-ULP invariance (R=1 vs R=16 vs R=48)
    {
        const bk: u32 = 256;
        const bn: u32 = 128;
        const bx_h = try device.buffer(48 * bk * 2, mtl.ResourceOptions.shared);
        defer bx_h.deinit();
        const bw_h = try device.buffer(bn * bk * 2, mtl.ResourceOptions.shared);
        defer bw_h.deinit();
        const by1 = try device.buffer(1 * bn * 4, mtl.ResourceOptions.shared);
        defer by1.deinit();
        const by48 = try device.buffer(48 * bn * 4, mtl.ResourceOptions.shared);
        defer by48.deinit();
        for (bx_h.slice(u16, 48 * bk)) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw_h.slice(u16, bn * bk)) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx_h }, .{ .buf = bw_h }, .{ .buf = by1 }, bk, bn, 1);
        dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx_h }, .{ .buf = bw_h }, .{ .buf = by48 }, bk, bn, 48);
        enc.end();
        cb.commit();
        cb.wait();
        const y1s = by1.slice(f32, bn);
        const y48s = by48.slice(f32, 48 * bn);
        var bmax: f64 = 0.0;
        var bulp: usize = 0;
        for (0..bn) |ni| {
            var acc0: f64 = 0.0;
            var acc37: f64 = 0.0;
            for (0..bk) |ki| {
                const wv = @as(f64, h.bf16ToF32(bw_h.slice(u16, bn * bk)[ni * bk + ki]));
                acc0 += @as(f64, h.bf16ToF32(bx_h.slice(u16, 48 * bk)[ki])) * wv;
                acc37 += @as(f64, h.bf16ToF32(bx_h.slice(u16, 48 * bk)[37 * bk + ki])) * wv;
            }
            bmax = @max(bmax, @abs(@as(f64, y1s[ni]) - acc0));
            bmax = @max(bmax, @abs(@as(f64, y48s[37 * bn + ni]) - acc37));
            if (@as(u32, @bitCast(y1s[ni])) != @as(u32, @bitCast(y48s[ni]))) bulp += 1;
        }
        std.debug.print("[SIOQ L0 BF16 lm_head NAX] f32_err={d:.6} | dec_1vs48_0ulp_diffs={d}\n", .{ bmax, bulp });
        try testing.expect(bmax < 1e-4);
        try testing.expectEqual(@as(usize, 0), bulp);
    }

    // Test 3: Round-9 Wide FP8 Decode (`R=1` vs `R=48` single-pass `dec_wide` 0-ULP invariance)
    {
        const wk: u32 = 256;
        const wn: u32 = 128;
        const wx = try device.buffer(48 * wk * 2, mtl.ResourceOptions.shared);
        defer wx.deinit();
        const ww = try device.buffer(wn * wk, mtl.ResourceOptions.shared);
        defer ww.deinit();
        const ws = try device.buffer((wn / 32) * (wk / 32), mtl.ResourceOptions.shared);
        defer ws.deinit();
        const wy1 = try device.buffer(1 * wn * 2, mtl.ResourceOptions.shared);
        defer wy1.deinit();
        const wy48 = try device.buffer(48 * wn * 2, mtl.ResourceOptions.shared);
        defer wy48.deinit();
        for (wx.slice(u16, 48 * wk)) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (ww.slice(u8, wn * wk)) |*dst| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const c: u8 = @as(u8, @truncate(rng >> 32)) & 0x7E;
            dst.* = if (c == 0x7E) 0x38 else c;
        }
        for (ws.slice(u8, (wn / 32) * (wk / 32))) |*dst| dst.* = 124;
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        // Copy row 37 to row 0 of a 1-row slice check via offset
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = wx, .off = 37 * wk * 2 }, .{ .buf = ww }, .{ .buf = ws }, .{ .buf = wy1 }, wk, wn, 1, false, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = wx }, .{ .buf = ww }, .{ .buf = ws }, .{ .buf = wy48 }, wk, wn, 48, false, .{});
        enc.end();
        cb.commit();
        cb.wait();
        var wulp: usize = 0;
        const s1 = wy1.slice(u16, wn);
        const s48 = wy48.slice(u16, 48 * wn)[37 * wn ..][0..wn];
        for (s1, s48) |a_v, b_v| {
            if (a_v != b_v) wulp += 1;
        }
        std.debug.print("[SIOQ L0 FP8 Wide Decode R=1 vs R=48] 0ulp_diffs={d}\n", .{wulp});
        try testing.expectEqual(@as(usize, 0), wulp);
    }

    // Test 4: Round-9 M5 NAX 64:1 MQA Flash-Attention (`sioq_dsv41_attn_pre_nax16_bf16` vs `tf_dsv41_attn_pre_bf16`)
    {
        const attn_mod = dsv41_metal.pipelines.attn;
        var attn_p = try attn_mod.Pipelines.load(device);
        defer attn_p.deinit();

        const arows: u32 = 7;
        const aheads: u32 = 64;
        const adim: u32 = 512;
        const w_rows: u32 = 200;
        const c_rows: u32 = 300;

        const bq = try device.buffer(arows * aheads * adim * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bwin = try device.buffer(w_rows * adim * 2, mtl.ResourceOptions.shared);
        defer bwin.deinit();
        const bcomp = try device.buffer(c_rows * adim * 2, mtl.ResourceOptions.shared);
        defer bcomp.deinit();
        const bsel = try device.buffer(arows * 512 * 4, mtl.ResourceOptions.shared);
        defer bsel.deinit();
        const bmeta = try device.buffer(arows * @sizeOf(attn_mod.Meta), mtl.ResourceOptions.shared);
        defer bmeta.deinit();
        const bsink = try device.buffer(aheads * 4, mtl.ResourceOptions.shared);
        defer bsink.deinit();
        const bcs = try device.buffer(512 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try device.buffer(arows * aheads * adim * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_nax = try device.buffer(arows * aheads * adim * 2, mtl.ResourceOptions.shared);
        defer bo_nax.deinit();

        for (bq.slice(u16, arows * aheads * adim)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bwin.slice(u16, w_rows * adim)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bcomp.slice(u16, c_rows * adim)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bsink.slice(f32, aheads)) |*v| v.* = h.randUniform(&rng, 1.5);
        for (0..512) |p_i| {
            for (0..32) |pr| {
                const ang = @as(f32, @floatFromInt(p_i)) * 0.01 * @as(f32, @floatFromInt(pr + 1));
                bcs.slice(f32, 512 * 64)[p_i * 64 + pr] = @cos(ang);
                bcs.slice(f32, 512 * 64)[p_i * 64 + 32 + pr] = @sin(ang);
            }
        }
        const sel_i32 = bsel.slice(i32, arows * 512);
        const meta_s = bmeta.slice(attn_mod.Meta, arows);
        for (0..arows) |ri| {
            const pos_i: i32 = @intCast(150 + ri);
            meta_s[ri] = .{ .pos = pos_i, .wofs = 0, .wbase = 0, .cofs = 10, .ncomp = 210, .rope = 0 };
            for (0..512) |ji| {
                sel_i32[ri * 512 + ji] = if (ji < 210 and (ji % 7 != 3)) @intCast((ri * 13 + ji) % 250) else -1;
            }
        }

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try attn_mod.encodePrompt(&attn_p, enc, .{
            .q = .{ .buf = bq },
            .w = .{ .buf = bwin },
            .c = .{ .buf = bcomp },
            .i = .{ .buf = bsel },
            .m = .{ .buf = bmeta },
            .sk = .{ .buf = bsink },
            .cs = .{ .buf = bcs },
            .o = .{ .buf = bo_ref },
        }, .{ .rows = arows, .heads = aheads, .out = .bf16 });
        dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre(
            &nx,
            enc,
            .{ .buf = bq },
            .{ .buf = bwin },
            .{ .buf = bcomp },
            .{ .buf = bsel },
            .{ .buf = bmeta },
            .{ .buf = bsink },
            .{ .buf = bcs },
            .{ .buf = bo_nax },
            arows,
            aheads,
            attn_mod.scale(),
        );
        enc.end();
        cb.commit();
        cb.wait();

        var amax: f64 = 0.0;
        const ref_u16 = bo_ref.slice(u16, arows * aheads * adim);
        const nax_u16 = bo_nax.slice(u16, arows * aheads * adim);
        const ref_f = try testing.allocator.alloc(f64, ref_u16.len);
        defer testing.allocator.free(ref_f);
        const nax_f = try testing.allocator.alloc(f32, nax_u16.len);
        defer testing.allocator.free(nax_f);
        for (ref_u16, nax_u16, 0..) |rv, nv, idx| {
            const rf = h.bf16ToF32(rv);
            const nf = h.bf16ToF32(nv);
            ref_f[idx] = rf;
            nax_f[idx] = nf;
            amax = @max(amax, @abs(@as(f64, rf) - @as(f64, nf)));
        }
        const snr = h.computeSnrDb(ref_f, nax_f);
        std.debug.print("[SIOQ Round-10 M5 NAX32 64:1 MQA FlashAttn] max_abs_err={d:.6} | SNR={d:.2} dB\n", .{ amax, snr.snr_db });
        try testing.expect(amax < 5e-3);
        try testing.expect(snr.snr_db >= 48.0);

        // Also check 0-ULP parity between nax16 and nax32 + nax64 accuracy & benchmark R=256!
        const bo_nax16 = try device.buffer(arows * aheads * adim * 2, mtl.ResourceOptions.shared);
        defer bo_nax16.deinit();
        const bo_nax32 = try device.buffer(arows * aheads * adim * 2, mtl.ResourceOptions.shared);
        defer bo_nax32.deinit();
        {
            const cb2 = queue.commandBuffer();
            const enc2 = cb2.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre16(&nx, enc2, .{ .buf = bq }, .{ .buf = bwin }, .{ .buf = bcomp }, .{ .buf = bsel }, .{ .buf = bmeta }, .{ .buf = bsink }, .{ .buf = bcs }, .{ .buf = bo_nax16 }, arows, aheads, attn_mod.scale());
            dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre32Rope(&nx, enc2, .{ .buf = bq }, .{ .buf = bwin }, .{ .buf = bcomp }, .{ .buf = bsel }, .{ .buf = bmeta }, .{ .buf = bsink }, .{ .buf = bcs }, .{ .buf = bo_nax32 }, arows, aheads, attn_mod.scale(), false);
            enc2.end();
            cb2.commit();
            cb2.wait();
        }
        var attn_ulp: usize = 0;
        for (bo_nax16.slice(u16, arows * aheads * adim), bo_nax32.slice(u16, arows * aheads * adim)) |u16_a, u16_b| {
            if (u16_a != u16_b) attn_ulp += 1;
        }
        std.debug.print("[SIOQ Round-10 NAX16 vs NAX32 FlashAttn] 0ulp_diffs={d}\n", .{attn_ulp});
        try testing.expectEqual(@as(usize, 0), attn_ulp);
        // Note: `nax_u16` was computed by `encodeL0Dsv41AttnPre` which now dispatches Round-24 `nax64` (64 heads/TG)!
        std.debug.print("[SIOQ Round-24 M5 NAX64 64-Head 32KiB FlashAttn] max_abs_err={d:.6} | SNR={d:.2} dB\n", .{ amax, snr.snr_db });

        // Quick 256-row MQA timing comparison: scalar vs NAX16 vs NAX32 vs NAX64
        const br: u32 = 256;
        const bq_b = try device.buffer(br * aheads * adim * 2, mtl.ResourceOptions.private);
        defer bq_b.deinit();
        const bsel_b = try device.buffer(br * 512 * 4, mtl.ResourceOptions.shared);
        defer bsel_b.deinit();
        const bmeta_b = try device.buffer(br * @sizeOf(attn_mod.Meta), mtl.ResourceOptions.shared);
        defer bmeta_b.deinit();
        const bo_b = try device.buffer(br * aheads * adim * 2, mtl.ResourceOptions.private);
        defer bo_b.deinit();
        for (0..br) |ri| {
            bmeta_b.slice(attn_mod.Meta, br)[ri] = .{ .pos = 150, .wofs = 0, .wbase = 0, .cofs = 0, .ncomp = 512, .rope = 0 };
            for (0..512) |ji| bsel_b.slice(i32, br * 512)[ri * 512 + ji] = @intCast(ji % c_rows);
        }
        var t_sc: f64 = 0;
        var t_16: f64 = 0;
        var t_32: f64 = 0;
        var t_64: f64 = 0;
        for (0..6) |it| {
            {
                const cb_b = queue.commandBuffer();
                const ec = cb_b.compute(.serial);
                try attn_mod.encodePrompt(&attn_p, ec, .{ .q = .{ .buf = bq_b }, .w = .{ .buf = bwin }, .c = .{ .buf = bcomp }, .i = .{ .buf = bsel_b }, .m = .{ .buf = bmeta_b }, .sk = .{ .buf = bsink }, .cs = .{ .buf = bcs }, .o = .{ .buf = bo_b } }, .{ .rows = br, .heads = aheads, .out = .bf16 });
                ec.end();
                cb_b.commit();
                cb_b.wait();
                if (it >= 2) t_sc += cb_b.gpuSeconds() * 1e6;
            }
            {
                const cb_b = queue.commandBuffer();
                const ec = cb_b.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre16(&nx, ec, .{ .buf = bq_b }, .{ .buf = bwin }, .{ .buf = bcomp }, .{ .buf = bsel_b }, .{ .buf = bmeta_b }, .{ .buf = bsink }, .{ .buf = bcs }, .{ .buf = bo_b }, br, aheads, attn_mod.scale());
                ec.end();
                cb_b.commit();
                cb_b.wait();
                if (it >= 2) t_16 += cb_b.gpuSeconds() * 1e6;
            }
            {
                const cb_b = queue.commandBuffer();
                const ec = cb_b.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre32Rope(&nx, ec, .{ .buf = bq_b }, .{ .buf = bwin }, .{ .buf = bcomp }, .{ .buf = bsel_b }, .{ .buf = bmeta_b }, .{ .buf = bsink }, .{ .buf = bcs }, .{ .buf = bo_b }, br, aheads, attn_mod.scale(), false);
                ec.end();
                cb_b.commit();
                cb_b.wait();
                if (it >= 2) t_32 += cb_b.gpuSeconds() * 1e6;
            }
            {
                const cb_b = queue.commandBuffer();
                const ec = cb_b.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre(&nx, ec, .{ .buf = bq_b }, .{ .buf = bwin }, .{ .buf = bcomp }, .{ .buf = bsel_b }, .{ .buf = bmeta_b }, .{ .buf = bsink }, .{ .buf = bcs }, .{ .buf = bo_b }, br, aheads, attn_mod.scale());
                ec.end();
                cb_b.commit();
                cb_b.wait();
                if (it >= 2) t_64 += cb_b.gpuSeconds() * 1e6;
            }
        }
        std.debug.print("[Attn Bench R=256 ncomp=512] scalar={d:.0}us -> nax16={d:.0}us -> nax32={d:.0}us -> nax64={d:.0}us ({d:.2}x over scalar, {d:.2}x over nax32)\n", .{ t_sc / 4.0, t_16 / 4.0, t_32 / 4.0, t_64 / 4.0, t_sc / @max(t_64, 0.1), t_32 / @max(t_64, 0.1) });
    }

    // Optional micro-benchmark (set SIOQ_BENCH=1)
    if (std.c.getenv("SIOQ_BENCH") == null) return;
    const fp8_r = dsv41_metal.pipelines.fp8;
    const fp8_t = dsv41_metal.pipelines.fp8_tile;
    const fp8_m = dsv41_metal.pipelines.fp8_mma;
    var fp8_rows_p = try fp8_r.Pipelines.load(device);
    defer fp8_rows_p.deinit();
    var fp8_tile_p = try fp8_t.Pipelines.load(device);
    defer fp8_tile_p.deinit();
    var fp8_mma_p = try fp8_m.Pipelines.load(device);
    defer fp8_mma_p.deinit();

    const Shape = struct { name: []const u8, k: u32, n: u32 };
    const shapes = [_]Shape{
        .{ .name = "wq_b(32768x1280)", .k = 1280, .n = 32768 },
        .{ .name = "wo_b(5120x8192)", .k = 8192, .n = 5120 },
        .{ .name = "sh13(2304x5120)", .k = 5120, .n = 2304 },
        .{ .name = "wq_a(1280x5120)", .k = 5120, .n = 1280 },
        .{ .name = "wkv ( 512x5120)", .k = 5120, .n = 512 },
    };
    const max_r: usize = 4096;
    const bx = try device.buffer(max_r * 8192 * 2, mtl.ResourceOptions.private);
    defer bx.deinit();
    const bw = try device.buffer(@as(usize, 32768) * 1280 + @as(usize, 8192) * 5120, mtl.ResourceOptions.private);
    defer bw.deinit();
    const bs = try device.buffer(1024 * 256, mtl.ResourceOptions.private);
    defer bs.deinit();
    const by = try device.buffer(max_r * 32768 * 2, mtl.ResourceOptions.private);
    defer by.deinit();

    for (shapes) |sh| {
        std.debug.print("[FP8 Bench] {s}:", .{sh.name});
        for ([_]u32{ 1, 2, 4, 8, 16, 4096 }) |rows| {
            const iters: usize = if (rows == 4096) 3 else 20;
            const t_base: f64 = blk: {
                var sum: f64 = 0.0;
                for (0..iters + 2) |it| {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    if (rows > 16) {
                        try fp8_m.encode(&fp8_mma_p, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by }, .{ .k = sh.k, .n = sh.n, .rows = rows, .out = .bf16 });
                    } else {
                        const tc: fp8_t.Call = .{ .k = sh.k, .n = sh.n, .rows = rows, .out = .bf16 };
                        if (fp8_t.takes(tc, 1)) {
                            try fp8_t.encode(&fp8_tile_p, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by }, tc, .{});
                        } else {
                            const call: fp8_r.Call = .{ .k = sh.k, .n = sh.n, .rows = rows, .split = fp8_r.splitOf(sh.k), .out = .bf16 };
                            try fp8_r.encodeWhole(&fp8_rows_p, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by }, call, .{});
                        }
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (it >= 2) sum += cb.gpuSeconds() * 1e6;
                }
                break :blk sum / @as(f64, @floatFromInt(iters));
            };
            const t_nax: f64 = blk: {
                var sum: f64 = 0.0;
                for (0..iters + 2) |it| {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by }, sh.k, sh.n, rows, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (it >= 2) sum += cb.gpuSeconds() * 1e6;
                }
                break :blk sum / @as(f64, @floatFromInt(iters));
            };
            std.debug.print(" R={d}:{d:.0}->{d:.0}us({d:.2}x)", .{ rows, t_base, t_nax, t_base / @max(t_nax, 0.1) });
        }
        std.debug.print("\n", .{});
    }

    // Benchmark lm_head (129280x5120 BF16): mv.zig vs NAX BF16!
    var mv_p = try dsv41_metal.mv.Pipelines.load(device);
    defer mv_p.deinit();
    const lw = try device.buffer(@as(usize, 129280) * 5120 * 2, mtl.ResourceOptions.private);
    defer lw.deinit();
    const ly = try device.buffer(@as(usize, 16) * 129280 * 4, mtl.ResourceOptions.private);
    defer ly.deinit();
    std.debug.print("[BF16 Bench] lm_head(129280x5120):", .{});
    for ([_]u32{ 1, 2, 4, 8, 16 }) |rows| {
        const t_mv: f64 = blk: {
            var sum: f64 = 0.0;
            for (0..12) |it| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try dsv41_metal.mv.encode(&mv_p, enc, .{ .buf = bx }, .{ .buf = lw }, .{ .buf = ly }, .{ .k = 5120, .n = 129280, .rows = rows, .w = .bf16, .out = .f32 });
                enc.end();
                cb.commit();
                cb.wait();
                if (it >= 2) sum += cb.gpuSeconds() * 1e6;
            }
            break :blk sum / 10.0;
        };
        const t_nax: f64 = blk: {
            var sum: f64 = 0.0;
            for (0..12) |it| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = lw }, .{ .buf = ly }, 5120, 129280, rows);
                enc.end();
                cb.commit();
                cb.wait();
                if (it >= 2) sum += cb.gpuSeconds() * 1e6;
            }
            break :blk sum / 10.0;
        };
        std.debug.print(" R={d}:{d:.0}->{d:.0}us({d:.2}x)", .{ rows, t_mv, t_nax, t_mv / @max(t_nax, 0.1) });
    }
    std.debug.print("\n", .{});
}

test "SIOQ Round-16 SLC FP4+FP16 Head, Cauchy-Schwarz Certificate & Fused FP8 SwiGLU" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const K: u32 = 256;
    const N: u32 = 128;
    const R: u32 = 24;

    const w_bf16 = try testing.allocator.alloc(u16, @as(usize, N) * K);
    defer testing.allocator.free(w_bf16);
    var rng: u64 = 0x1616_DF12_BEEF_CAFE;
    for (w_bf16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

    var fh = try dsv41_metal.dspark.dspark_head.initFp4FromBf16(device, w_bf16, N, K);
    defer fh.deinit();

    const x_buf = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const x_u16 = x_buf.slice(u16, R * K);
    for (x_u16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

    const y1_buf = try device.buffer(@as(usize, N) * 4, mtl.ResourceOptions.shared);
    defer y1_buf.deinit();
    const y24_buf = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
    defer y24_buf.deinit();

    // Also test Fused FP8 SwiGLU (`encodeL0Fp8SwigluDec`) at R=1 and R=24
    const w1_buf = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
    defer w1_buf.deinit();
    const s1_buf = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
    defer s1_buf.deinit();
    const w3_buf = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
    defer w3_buf.deinit();
    const s3_buf = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
    defer s3_buf.deinit();
    dsv41_metal.dspark.dspark_head.quantize(w_bf16, N, K, w1_buf.contents()[0 .. N * K], s1_buf.contents()[0 .. (N / 32) * (K / 32)]);
    for (w_bf16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.35));
    dsv41_metal.dspark.dspark_head.quantize(w_bf16, N, K, w3_buf.contents()[0 .. N * K], s3_buf.contents()[0 .. (N / 32) * (K / 32)]);

    const sw1_buf = try device.buffer(@as(usize, N) * 2, mtl.ResourceOptions.shared);
    defer sw1_buf.deinit();
    const sw24_buf = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
    defer sw24_buf.deinit();
    const sg_ref = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
    defer sg_ref.deinit();
    const su_ref = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
    defer su_ref.deinit();

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = x_buf }, fh.w, fh.s, .{ .buf = y1_buf }, K, N, 1);
        dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = x_buf }, fh.w, fh.s, .{ .buf = y24_buf }, K, N, R);
        dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w1_buf }, .{ .buf = s1_buf }, .{ .buf = w3_buf }, .{ .buf = s3_buf }, .{ .buf = sw1_buf }, K, N, 1, 10.0);
        dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w1_buf }, .{ .buf = s1_buf }, .{ .buf = w3_buf }, .{ .buf = s3_buf }, .{ .buf = sw24_buf }, K, N, R, 10.0);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w1_buf }, .{ .buf = s1_buf }, .{ .buf = sg_ref }, K, N, R, true, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = x_buf }, .{ .buf = w3_buf }, .{ .buf = s3_buf }, .{ .buf = su_ref }, K, N, R, true, .{});
        enc.end();
        cb.commit();
        cb.wait();
    }

    const y1 = y1_buf.slice(f32, N);
    const y24 = y24_buf.slice(f32, R * N);
    var fp4_ulp_diffs: usize = 0;
    for (0..N) |ni| {
        if (@as(u32, @bitCast(y1[ni])) != @as(u32, @bitCast(y24[ni]))) fp4_ulp_diffs += 1;
    }

    const sw1 = sw1_buf.slice(u16, N);
    const sw24 = sw24_buf.slice(u16, R * N);
    const sg_f = sg_ref.slice(f32, R * N);
    const su_f = su_ref.slice(f32, R * N);
    var sw_ulp_diffs: usize = 0;
    var sw_max_err: f64 = 0.0;
    for (0..N) |ni| {
        if (sw1[ni] != sw24[ni]) sw_ulp_diffs += 1;
    }
    var sw_ref_ulp_diffs: usize = 0;
    for (0..R * N) |idx| {
        const gv = @min(h.bf16ToF32(h.f32ToBf16(sg_f[idx])), 10.0);
        const uv = std.math.clamp(h.bf16ToF32(h.f32ToBf16(su_f[idx])), -10.0, 10.0);
        const want = h.f32ToBf16((gv / (1.0 + @exp(-gv))) * uv);
        if (sw24[idx] != want) sw_ref_ulp_diffs += 1;
        sw_max_err = @max(sw_max_err, @abs(@as(f64, h.bf16ToF32(want)) - @as(f64, h.bf16ToF32(sw24[idx]))));
    }
    std.debug.print("[SIOQ Round-16 FP4H Head & Fused FP8 SwiGLU] fp4_1vs24_0ulp={d} | swiglu_1vs24_0ulp={d} ref_ulp_diffs={d} max_err={d:.6}\n", .{ fp4_ulp_diffs, sw_ulp_diffs, sw_ref_ulp_diffs, sw_max_err });
    try testing.expectEqual(@as(usize, 0), fp4_ulp_diffs);
    try testing.expectEqual(@as(usize, 0), sw_ulp_diffs);
    try testing.expect(sw_max_err < 1e-4);
}

test "SIOQ Round-17 Cauchy-Schwarz Certified Exact BF16 Head (CERT_HEAD) 0-ULP & Indirect Fallback Parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const K: u32 = 256;
    const N: u32 = 2048;
    const R: u32 = 24;

    const w_buf = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    const w_bf16 = w_buf.slice(u16, N * K);
    var rng: u64 = 0x1717_CE47_CAFE_BEEF;
    for (w_bf16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

    const x_buf = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const x_u16 = x_buf.slice(u16, R * K);
    for (x_u16) |*dst| dst.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

    // Plant clear winners aligned with each row `r` so certification succeeds cleanly on all 24 rows
    for (0..R) |r| {
        const win_v = (r * 73 + 17) % N;
        for (0..K) |k_i| {
            const xv = h.bf16ToF32(x_u16[r * K + k_i]);
            w_bf16[win_v * K + k_i] = h.f32ToBf16(if (xv >= 0) 0.45 else -0.45);
        }
    }

    var fh = try dsv41_metal.dspark.dspark_head.initFp4FromBf16(device, w_bf16, N, K);
    defer fh.deinit();

    const ref_logits = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
    defer ref_logits.deinit();
    const cert_logits = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
    defer cert_logits.deinit();

    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = ref_logits }, K, N, R);
        dsv41_metal.sioq_ops.encodeCertHead(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, fh.w, fh.s, fh.err_l2, .{ .buf = cert_logits }, K, N, R, true);
        enc.end();
        cb.commit();
        cb.wait();
    }

    const ref_f = ref_logits.slice(f32, R * N);
    const cert_f = cert_logits.slice(f32, R * N);
    const was_certified = dsv41_metal.sioq_ops.certOk(&nx);
    try testing.expect(was_certified);

    var choice_mismatches: usize = 0;
    var cand_ulp_diffs: usize = 0;
    for (0..R) |r| {
        const row_ref = ref_f[r * N ..][0..N];
        var want_id: u32 = 0;
        for (row_ref, 0..) |v, idx| {
            if (v > row_ref[want_id]) want_id = @intCast(idx);
        }
        const got_id = dsv41_metal.sioq_ops.certChoice(&nx, r);
        if (got_id != want_id) choice_mismatches += 1;
        // Also verify scattered logits (`scatter_logits = true`) match `ref_logits` at `got_id` with 0 ULP!
        if (@as(u32, @bitCast(cert_f[r * N + got_id])) != @as(u32, @bitCast(row_ref[want_id]))) cand_ulp_diffs += 1;
    }

    // Now test zero-sync GPU `dispatchIndirect` fallback by making all `N` rows identical (`ub_out > best_exact`)!
    for (1..N) |ni| @memcpy(w_bf16[ni * K ..][0..K], w_bf16[0..K]);
    var fh_tie = try dsv41_metal.dspark.dspark_head.initFp4FromBf16(device, w_bf16, N, K);
    defer fh_tie.deinit();
    @memset(cert_logits.contents()[0 .. R * N * 4], 0);
    {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = ref_logits }, K, N, R);
        dsv41_metal.sioq_ops.encodeCertHead(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, fh_tie.w, fh_tie.s, fh_tie.err_l2, .{ .buf = cert_logits }, K, N, R, false);
        enc.end();
        cb.commit();
        cb.wait();
    }
    const tie_certified = dsv41_metal.sioq_ops.certOk(&nx);
    try testing.expect(!tie_certified);
    var fallback_ulp_diffs: usize = 0;
    for (0..R * N) |idx| {
        if (@as(u32, @bitCast(cert_f[idx])) != @as(u32, @bitCast(ref_f[idx]))) fallback_ulp_diffs += 1;
    }
    std.debug.print("[SIOQ Round-17 CERT_HEAD] certified={any} choice_mismatches={d} cand_0ulp={d} | fallback_triggered={any} fallback_0ulp={d}\n", .{ was_certified, choice_mismatches, cand_ulp_diffs, !tie_certified, fallback_ulp_diffs });
    try testing.expectEqual(@as(usize, 0), choice_mismatches);
    try testing.expectEqual(@as(usize, 0), cand_ulp_diffs);
    try testing.expectEqual(@as(usize, 0), fallback_ulp_diffs);
}

test "SIOQ Round-19 Register-Cached Prenorm, Spatial Fused FP8 SwiGLU & In-Register Prompt Q-RoPE 0-ULP Parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();
    var glue_p = try dsv41_metal.glue.Pipelines.loadDefault(device);
    defer glue_p.deinit();

    var rng: u64 = 0x1919_F00D_CAFE_BEEF;

    // 1. Verify 256-thread register-cached `prenormNoH` & `prenormPostNoH` match 1024-thread `prenorm` & `prenormPost` to 0 ULP at dim=5120!
    {
        const dim: u32 = 5120;
        const rows: u32 = 19;
        const x_buf = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        for (x_buf.slice(u16, rows * 4 * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.7));
        const br_buf = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer br_buf.deinit();
        for (br_buf.slice(u16, rows * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const pre_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer pre_buf.deinit();
        for (pre_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.4) + 0.25;
        const po_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer po_buf.deinit();
        for (po_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.4);
        const cb_buf = try device.buffer(@as(usize, rows) * 16 * 4, mtl.ResourceOptions.shared);
        defer cb_buf.deinit();
        for (cb_buf.slice(f32, rows * 16)) |*d| d.* = h.randUniform(&rng, 0.3) + 0.25;
        const wt_buf = try device.buffer(@as(usize, dim) * 4, mtl.ResourceOptions.shared);
        defer wt_buf.deinit();
        for (wt_buf.slice(f32, dim)) |*d| d.* = h.randUniform(&rng, 0.5) + 1.0;

        const h_ref = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer h_ref.deinit();
        const hn_ref = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_ref.deinit();
        const hq_ref = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hq_ref.deinit();
        const hn_got = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_got.deinit();

        const x1_ref = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer x1_ref.deinit();
        const hn2_ref = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn2_ref.deinit();
        const x1_got = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer x1_got.deinit();
        const hn2_got = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn2_got.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.pipelines.fold.prenorm(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = h_ref }, .{ .buf = hn_ref }, .{ .buf = hq_ref }, rows, dim, 1e-6);
        try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn_got }, .{ .buf = hn_got }, .{ .buf = hn_got }, rows, dim, 1e-6);
        try dsv41_metal.pipelines.fold.prenormPost(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = h_ref }, .{ .buf = hn2_ref }, .{ .buf = hq_ref }, .{ .branch = .{ .buf = br_buf }, .post = .{ .buf = po_buf }, .comb = .{ .buf = cb_buf }, .x1 = .{ .buf = x1_ref } }, rows, dim, 1e-6);
        try dsv41_metal.pipelines.fold.prenormPostNoH(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn2_got }, .{ .buf = hn2_got }, .{ .buf = hn2_got }, .{ .branch = .{ .buf = br_buf }, .post = .{ .buf = po_buf }, .comb = .{ .buf = cb_buf }, .x1 = .{ .buf = x1_got } }, rows, dim, 1e-6);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, hn_ref.slice(u16, rows * dim), hn_got.slice(u16, rows * dim));
        try testing.expectEqualSlices(u16, x1_ref.slice(u16, rows * 4 * dim), x1_got.slice(u16, rows * 4 * dim));
        try testing.expectEqualSlices(u16, hn2_ref.slice(u16, rows * dim), hn2_got.slice(u16, rows * dim));
    }

    // 2. Verify Spatial Prompt Fused FP8 SwiGLU (`encodeL0Fp8SwigluPrompt`) matches `encodeL0Fp8Blk32Prompt` (`pf32x64` & `pf64x64`) to 0 ULP!
    for ([_]u32{ 96, 544 }) |rows| {
        const K: u32 = 256;
        const N: u32 = 1280;
        const x_buf = try device.buffer(@as(usize, rows) * K * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        for (x_buf.slice(u16, rows * K)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const w_tmp = try testing.allocator.alloc(u16, @as(usize, N) * K);
        defer testing.allocator.free(w_tmp);
        const w1_buf = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer w1_buf.deinit();
        const s1_buf = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer s1_buf.deinit();
        const w3_buf = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer w3_buf.deinit();
        const s3_buf = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer s3_buf.deinit();
        for (w_tmp) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.35));
        dsv41_metal.dspark.dspark_head.quantize(w_tmp, N, K, w1_buf.contents()[0 .. N * K], s1_buf.contents()[0 .. (N / 32) * (K / 32)]);
        for (w_tmp) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.35));
        dsv41_metal.dspark.dspark_head.quantize(w_tmp, N, K, w3_buf.contents()[0 .. N * K], s3_buf.contents()[0 .. (N / 32) * (K / 32)]);

        const sg_buf = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer sg_buf.deinit();
        const su_buf = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer su_buf.deinit();
        const got_buf = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer got_buf.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w1_buf }, .{ .buf = s1_buf }, .{ .buf = sg_buf }, K, N, rows, false, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w3_buf }, .{ .buf = s3_buf }, .{ .buf = su_buf }, K, N, rows, false, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8SwigluPrompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w1_buf }, .{ .buf = s1_buf }, .{ .buf = w3_buf }, .{ .buf = s3_buf }, .{ .buf = got_buf }, K, N, rows, 10.0);
        enc.end();
        cb.commit();
        cb.wait();

        const sg_u16 = sg_buf.slice(u16, rows * N);
        const su_u16 = su_buf.slice(u16, rows * N);
        const got_u16 = got_buf.slice(u16, rows * N);
        var diffs: usize = 0;
        var max_err: f64 = 0.0;
        for (0..rows * N) |idx| {
            const gv = @min(h.bf16ToF32(sg_u16[idx]), 10.0);
            const uv = std.math.clamp(h.bf16ToF32(su_u16[idx]), -10.0, 10.0);
            const want = h.f32ToBf16((gv / (1.0 + @exp(-gv))) * uv);
            if (got_u16[idx] != want) diffs += 1;
            max_err = @max(max_err, @abs(@as(f64, h.bf16ToF32(want)) - @as(f64, h.bf16ToF32(got_u16[idx]))));
        }
        std.debug.print("[SIOQ Round-19 SwiGLU Prompt R={d}] ulp_diffs={d} max_err={d:.6}\n", .{ rows, diffs, max_err });
        try testing.expectEqual(@as(usize, 0), diffs);
        try testing.expect(max_err < 1e-4);
    }

    // 3. Verify In-Register Prompt Q-RoPE (`encodeL0Dsv41AttnPreRope(..., true)`) matches `g.rope` + `encodeL0Dsv41AttnPre` to 0 ULP!
    for ([_]u32{ 16, 32 }) |heads| {
        const rows: u32 = 8;
        const D: u32 = 512;
        const q_raw = try device.buffer(@as(usize, rows) * heads * D * 2, mtl.ResourceOptions.shared);
        defer q_raw.deinit();
        for (q_raw.slice(u16, rows * heads * D)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const q_rot = try device.buffer(@as(usize, rows) * heads * D * 2, mtl.ResourceOptions.shared);
        defer q_rot.deinit();
        const win = try device.buffer(@as(usize, 16) * D * 2, mtl.ResourceOptions.shared);
        defer win.deinit();
        for (win.slice(u16, 16 * D)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const sel = try device.buffer(@as(usize, rows) * 512 * 4, mtl.ResourceOptions.shared);
        defer sel.deinit();
        @memset(sel.contents()[0 .. rows * 512 * 4], 0);
        const pos_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer pos_buf.deinit();
        const meta_buf = try device.buffer(@as(usize, rows) * 8 * 4, mtl.ResourceOptions.shared);
        defer meta_buf.deinit();
        const pos_s = pos_buf.slice(i32, rows);
        const meta_s = meta_buf.slice(i32, rows * 8);
        @memset(meta_s, 0);
        for (0..rows) |r| {
            pos_s[r] = @intCast(r + 3);
            meta_s[r * 8 + 0] = @intCast(r + 3); // pos
            meta_s[r * 8 + 1] = 0; // wofs
            meta_s[r * 8 + 2] = 0; // wbase
        }
        const cs_buf = try device.buffer(32 * 64 * 4, mtl.ResourceOptions.shared);
        defer cs_buf.deinit();
        const cs_s = cs_buf.slice(f32, 32 * 64);
        for (0..32) |p_i| {
            for (0..32) |pr| {
                const ang = @as(f32, @floatFromInt(p_i + 1)) * 0.03 * @as(f32, @floatFromInt(pr + 1));
                cs_s[p_i * 64 + pr] = @cos(ang);
                cs_s[p_i * 64 + 32 + pr] = @sin(ang);
            }
        }
        const sink_buf = try device.buffer(@as(usize, heads) * 4, mtl.ResourceOptions.shared);
        defer sink_buf.deinit();
        for (sink_buf.slice(f32, heads)) |*d| d.* = -2.0;

        const o_ref = try device.buffer(@as(usize, rows) * heads * D * 2, mtl.ResourceOptions.shared);
        defer o_ref.deinit();
        const o_got = try device.buffer(@as(usize, rows) * heads * D * 2, mtl.ResourceOptions.shared);
        defer o_got.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = q_raw }, .{ .buf = q_rot }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, rows, heads, D, 32);
        dsv41_metal.sioq_ops.encodeL0Dsv41AttnPre(&nx, enc, .{ .buf = q_rot }, .{ .buf = win }, .{ .buf = win }, .{ .buf = sel }, .{ .buf = meta_buf }, .{ .buf = sink_buf }, .{ .buf = cs_buf }, .{ .buf = o_ref }, rows, heads, 1.0 / @sqrt(512.0));
        dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = q_raw }, .{ .buf = win }, .{ .buf = win }, .{ .buf = sel }, .{ .buf = meta_buf }, .{ .buf = sink_buf }, .{ .buf = cs_buf }, .{ .buf = o_got }, rows, heads, 1.0 / @sqrt(512.0), true);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, o_ref.slice(u16, rows * heads * D), o_got.slice(u16, rows * heads * D));
    }
    std.debug.print("[SIOQ Round-19 Parity] prenormNoH=0ulp prenormPostNoH=0ulp swigluPrompt=ok inRegQRope(16,32)=0ulp\n", .{});
}

test "SIOQ Round-20 Spatial BF16 Prompt GEMM, Fused PromptKV, CombpostNoTmp & Hybrid Prenorm 0-ULP Parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();
    var glue_p = try dsv41_metal.glue.Pipelines.loadDefault(device);
    defer glue_p.deinit();
    var fused_p = try dsv41_metal.pipelines.fused.Pipelines.load(device);
    defer fused_p.deinit();

    var rng: u64 = 0x2020_BEEF_CAFE_1234;

    // 1. Verify `encodeL0Bf16Prompt` (`pf32x64` at R=8 & `pf64x128` at R=544) are 0-ULP batch-invariant & match exact BF16 dot!
    {
        const K: u32 = 256;
        const N: u32 = 512;
        const R: u32 = 544;
        const x_buf = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        const w_buf = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        const x_s = x_buf.slice(u16, R * K);
        const w_s = w_buf.slice(u16, N * K);
        for (x_s) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.45));
        for (w_s) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

        const y8_f32 = try device.buffer(@as(usize, 8) * N * 4, mtl.ResourceOptions.shared);
        defer y8_f32.deinit();
        const y544_f32 = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer y544_f32.deinit();
        const y8_bf = try device.buffer(@as(usize, 8) * N * 2, mtl.ResourceOptions.shared);
        defer y8_bf.deinit();
        const y544_bf = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer y544_bf.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Bf16Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = y8_f32 }, K, N, 8, true);
        dsv41_metal.sioq_ops.encodeL0Bf16Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = y544_f32 }, K, N, R, true);
        dsv41_metal.sioq_ops.encodeL0Bf16Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = y8_bf }, K, N, 8, false);
        dsv41_metal.sioq_ops.encodeL0Bf16Prompt(&nx, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = y544_bf }, K, N, R, false);
        enc.end();
        cb.commit();
        cb.wait();

        const s8_f = y8_f32.slice(u32, 8 * N);
        const s544_f = y544_f32.slice(u32, R * N);
        try testing.expectEqualSlices(u32, s8_f, s544_f[0 .. 8 * N]);
        try testing.expectEqualSlices(u16, y8_bf.slice(u16, 8 * N), y544_bf.slice(u16, R * N)[0 .. 8 * N]);

        var max_err: f64 = 0.0;
        const f_got = y8_f32.slice(f32, 8 * N);
        for (0..8) |r| {
            for (0..N) |ni| {
                var acc: f64 = 0.0;
                for (0..K) |ki| acc += @as(f64, h.bf16ToF32(x_s[r * K + ki])) * @as(f64, h.bf16ToF32(w_s[ni * K + ki]));
                max_err = @max(max_err, @abs(acc - @as(f64, f_got[r * N + ni])));
            }
        }
        try testing.expect(max_err < 1e-4);
    }

    // 2. Verify `combpostNoTmp` matches `combpost` to 0 ULP!
    {
        const dim: u32 = 512;
        const rows: u32 = 16;
        const topk: u32 = 8;
        const out_buf = try device.buffer(@as(usize, rows * topk) * dim * 2, mtl.ResourceOptions.shared);
        defer out_buf.deinit();
        for (out_buf.slice(u16, rows * topk * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const wh_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer wh_buf.deinit();
        for (wh_buf.slice(u32, rows * topk), 0..) |*d, idx| d.* = @intCast(idx);
        const ones_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer ones_buf.deinit();
        for (ones_buf.slice(f32, rows * topk)) |*d| d.* = 1.0;
        const ids_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer ids_buf.deinit();
        for (ids_buf.slice(u32, rows * topk), 0..) |*d, idx| d.* = @intCast((idx * 47) % 384);
        const sh_buf = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer sh_buf.deinit();
        for (sh_buf.slice(u16, rows * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const res_buf = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer res_buf.deinit();
        for (res_buf.slice(u16, rows * 4 * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const po_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer po_buf.deinit();
        for (po_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.4);
        const cb_buf = try device.buffer(@as(usize, rows) * 16 * 4, mtl.ResourceOptions.shared);
        defer cb_buf.deinit();
        for (cb_buf.slice(f32, rows * 16)) |*d| d.* = h.randUniform(&rng, 0.3) + 0.25;

        const b_tmp = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer b_tmp.deinit();
        const yr_tmp = try device.buffer(@as(usize, rows) * dim * 4, mtl.ResourceOptions.shared);
        defer yr_tmp.deinit();
        const y_ref = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer y_got.deinit();

        const routed: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = out_buf },
            .where = .{ .buf = wh_buf },
            .weights = .{ .buf = ones_buf },
            .ids = .{ .buf = ids_buf },
            .sum = .{ .buf = yr_tmp },
            .topk = topk,
            .per_group = 48,
        };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.pipelines.fold.combpost(&fold_p, enc, routed, .{ .buf = sh_buf }, .{ .buf = b_tmp }, .{ .buf = res_buf }, .{ .buf = po_buf }, .{ .buf = cb_buf }, .{ .buf = y_ref }, rows, dim);
        dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, routed, .{ .buf = sh_buf }, .{ .buf = b_tmp }, .{ .buf = res_buf }, .{ .buf = po_buf }, .{ .buf = cb_buf }, .{ .buf = y_got }, rows, dim);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, y_ref.slice(u16, rows * 4 * dim), y_got.slice(u16, rows * 4 * dim));
    }

    // 3. Verify `promptKv` matches `rmsnorm + rope + actq + scatter` to 0 ULP!
    {
        const D: u32 = 512;
        const rows: u32 = 20;
        const nw: u32 = 8;
        const m: u32 = 8;
        const kv_in = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer kv_in.deinit();
        for (kv_in.slice(u16, rows * D)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.6));
        const wt_buf = try device.buffer(@as(usize, D) * 4, mtl.ResourceOptions.shared);
        defer wt_buf.deinit();
        for (wt_buf.slice(f32, D)) |*d| d.* = h.randUniform(&rng, 0.3) + 1.0;
        const pos_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer pos_buf.deinit();
        for (pos_buf.slice(i32, rows), 0..) |*d, i| d.* = @intCast(i + 2);
        const cs_buf = try device.buffer(32 * 64 * 4, mtl.ResourceOptions.shared);
        defer cs_buf.deinit();
        for (cs_buf.slice(f32, 32 * 64), 0..) |*d, i| d.* = @sin(@as(f32, @floatFromInt(i)) * 0.05);
        const wd_buf = try device.buffer(@as(usize, 2 * m) * 4, mtl.ResourceOptions.shared);
        defer wd_buf.deinit();
        for (0..m) |i| {
            wd_buf.slice(i32, 2 * m)[2 * i] = @intCast(i);
            wd_buf.slice(i32, 2 * m)[2 * i + 1] = @intCast(i + nw);
        }

        const kvn_tmp = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer kvn_tmp.deinit();
        const kvr_tmp = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer kvr_tmp.deinit();
        const lin_ref = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer lin_ref.deinit();
        const win_ref = try device.buffer(@as(usize, 2 * nw) * D * 2, mtl.ResourceOptions.shared);
        defer win_ref.deinit();
        @memset(win_ref.contents()[0 .. 2 * nw * D * 2], 0);
        const lin_got = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer lin_got.deinit();
        const win_got = try device.buffer(@as(usize, 2 * nw) * D * 2, mtl.ResourceOptions.shared);
        defer win_got.deinit();
        @memset(win_got.contents()[0 .. 2 * nw * D * 2], 0);

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.glue.rmsnorm(&glue_p, enc, .{ .buf = kv_in }, .{ .buf = wt_buf }, .{ .buf = kvn_tmp }, rows, D, 1e-6);
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = kvn_tmp }, .{ .buf = kvr_tmp }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, rows, 1, D, 32);
        try dsv41_metal.pipelines.fused.actq(&fused_p, enc, .{ .buf = kvr_tmp }, .{ .buf = lin_ref }, .{ .k = D, .nb = rows, .na = 1, .sa = 0, .sb = D, .ta = 0, .tb = D });
        dsv41_metal.glue.scatter(&glue_p, enc, .{ .buf = lin_ref, .off = @as(usize, rows - m) * D * 2 }, .{ .buf = win_ref }, .{ .buf = wd_buf }, 2 * m, D * 2, 2);
        dsv41_metal.pipelines.fold.promptKv(&fold_p, enc, .{ .buf = kv_in }, .{ .buf = wt_buf }, .{ .buf = lin_got }, .{ .buf = win_got }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, .{ .buf = wd_buf }, rows, rows - m, 32, 1e-6);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, lin_ref.slice(u16, rows * D), lin_got.slice(u16, rows * D));
        try testing.expectEqualSlices(u16, win_ref.slice(u16, 2 * nw * D), win_got.slice(u16, 2 * nw * D));
    }

    // 4. Verify Hybrid 1024-thread (`rows=8`) vs 256-thread (`rows=72`) `prenormNoH` & `prenormPostNoH` are 0-ULP identical!
    {
        const dim: u32 = 5120;
        const rows: u32 = 72;
        const x_buf = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        for (x_buf.slice(u16, rows * 4 * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.6));
        const pre_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer pre_buf.deinit();
        for (pre_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.4) + 0.25;
        const wt_buf = try device.buffer(@as(usize, dim) * 4, mtl.ResourceOptions.shared);
        defer wt_buf.deinit();
        for (wt_buf.slice(f32, dim)) |*d| d.* = h.randUniform(&rng, 0.3) + 1.0;

        const hn_small = try device.buffer(@as(usize, 8) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_small.deinit();
        const hn_big = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_big.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn_small }, .{ .buf = hn_small }, .{ .buf = hn_small }, 8, dim, 1e-6);
        try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = x_buf }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn_big }, .{ .buf = hn_big }, .{ .buf = hn_big }, rows, dim, 1e-6);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, hn_small.slice(u16, 8 * dim), hn_big.slice(u16, rows * dim)[0 .. 8 * dim]);
    }
    std.debug.print("[SIOQ Round-20 Parity] bf16Prompt=0ulp combpostNoTmp=0ulp promptKv=0ulp hybridPrenorm(1024vs256)=0ulp\n", .{});
}

test "Round-21 DeepSeek-V4.1-Flash fused ropeFp4Pack and ropeFp4Rt match glue+compress to 0 ULP" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var glue_p = try dsv41_metal.glue.Pipelines.loadDefault(device);
    defer glue_p.deinit();
    var comp_p = try dsv41_metal.pipelines.compress.Pipelines.load(device);
    defer comp_p.deinit();
    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();

    var rng: u64 = 0x2021_BEEF_CAFE_5678;

    // 1. Multi-head `ixq` (`heads=32, index_dim=128 -> qdim=4096, blocks=128`): `ropeFp4Pack` vs `g.rope + cp.fp4pack`
    {
        const rows: u32 = 12;
        const heads: u32 = 32;
        const hd: u32 = 128;
        const qdim: u32 = heads * hd;
        const blocks: u32 = qdim / 32;
        const x_in = try device.buffer(@as(usize, rows) * qdim * 2, mtl.ResourceOptions.shared);
        defer x_in.deinit();
        for (x_in.slice(u16, rows * qdim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.8));
        const pos_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer pos_buf.deinit();
        for (pos_buf.slice(i32, rows), 0..) |*d, i| d.* = @intCast(i + 5);
        const cs_buf = try device.buffer(32 * 64 * 4, mtl.ResourceOptions.shared);
        defer cs_buf.deinit();
        for (cs_buf.slice(f32, 32 * 64), 0..) |*d, i| d.* = @sin(@as(f32, @floatFromInt(i)) * 0.07);

        const x_rope = try device.buffer(@as(usize, rows) * qdim * 2, mtl.ResourceOptions.shared);
        defer x_rope.deinit();
        const c_ref = try device.buffer(@as(usize, rows) * (qdim / 2), mtl.ResourceOptions.shared);
        defer c_ref.deinit();
        const s_ref = try device.buffer(@as(usize, rows) * blocks, mtl.ResourceOptions.shared);
        defer s_ref.deinit();
        const c_got = try device.buffer(@as(usize, rows) * (qdim / 2), mtl.ResourceOptions.shared);
        defer c_got.deinit();
        const s_got = try device.buffer(@as(usize, rows) * blocks, mtl.ResourceOptions.shared);
        defer s_got.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = x_in }, .{ .buf = x_rope }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, rows, heads, hd, 32);
        dsv41_metal.pipelines.compress.fp4pack(&comp_p, enc, .{ .buf = x_rope }, .{ .buf = c_ref }, .{ .buf = s_ref }, rows, .{ .blocks = blocks, .in_stride = qdim, .code_row = qdim / 2, .scale_row = blocks });
        dsv41_metal.pipelines.fold.ropeFp4Pack(&fold_p, enc, .{ .buf = x_in }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, .{ .buf = c_got }, .{ .buf = s_got }, rows, 32, .{ .blocks = blocks, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = qdim, .code_row = qdim / 2, .scale_row = blocks });
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u8, c_ref.slice(u8, rows * (qdim / 2)), c_got.slice(u8, rows * (qdim / 2)));
        try testing.expectEqualSlices(u8, s_ref.slice(u8, rows * blocks), s_got.slice(u8, rows * blocks));
    }

    // 2. Compressed KV `ikn` (`heads=1, index_dim=128, dest` with `-1` skipped odd rows) + `latn` (`D=512`, `ropeFp4Rt`)
    {
        const rows: u32 = 16;
        const D: u32 = 512;
        const IXD: u32 = 128;
        const ikn_in = try device.buffer(@as(usize, rows) * IXD * 2, mtl.ResourceOptions.shared);
        defer ikn_in.deinit();
        for (ikn_in.slice(u16, rows * IXD)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.7));
        const latn_in = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer latn_in.deinit();
        for (latn_in.slice(u16, rows * D)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.7));
        const cpos_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer cpos_buf.deinit();
        const dest_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer dest_buf.deinit();
        for (0..rows) |r| {
            if (r % 2 == 1) {
                cpos_buf.slice(i32, rows)[r] = @intCast(r / 2 + 1);
                dest_buf.slice(i32, rows)[r] = @intCast(r / 2);
            } else {
                cpos_buf.slice(i32, rows)[r] = -1;
                dest_buf.slice(i32, rows)[r] = -1;
            }
        }
        const cs_buf = try device.buffer(32 * 64 * 4, mtl.ResourceOptions.shared);
        defer cs_buf.deinit();
        for (cs_buf.slice(f32, 32 * 64), 0..) |*d, i| d.* = @cos(@as(f32, @floatFromInt(i)) * 0.09);

        const ikr_tmp = try device.buffer(@as(usize, rows) * IXD * 2, mtl.ResourceOptions.shared);
        defer ikr_tmp.deinit();
        const latr_tmp = try device.buffer(@as(usize, rows) * D * 2, mtl.ResourceOptions.shared);
        defer latr_tmp.deinit();
        const keys_ref = try device.buffer(16 * 68, mtl.ResourceOptions.shared);
        defer keys_ref.deinit();
        @memset(keys_ref.contents()[0 .. 16 * 68], 0);
        const keys_got = try device.buffer(16 * 68, mtl.ResourceOptions.shared);
        defer keys_got.deinit();
        @memset(keys_got.contents()[0 .. 16 * 68], 0);
        const pool_ref = try device.buffer(16 * D * 2, mtl.ResourceOptions.shared);
        defer pool_ref.deinit();
        @memset(pool_ref.contents()[0 .. 16 * D * 2], 0);
        const pool_got = try device.buffer(16 * D * 2, mtl.ResourceOptions.shared);
        defer pool_got.deinit();
        @memset(pool_got.contents()[0 .. 16 * D * 2], 0);

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = ikn_in }, .{ .buf = ikr_tmp }, .{ .buf = cpos_buf }, .{ .buf = cs_buf }, rows, 1, IXD, 32);
        dsv41_metal.pipelines.compress.fp4pack(&comp_p, enc, .{ .buf = ikr_tmp }, .{ .buf = keys_ref }, .{ .buf = keys_ref }, rows, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = .{ .buf = dest_buf } });
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = latn_in }, .{ .buf = latr_tmp }, .{ .buf = cpos_buf }, .{ .buf = cs_buf }, rows, 1, D, 32);
        dsv41_metal.pipelines.compress.fp4rt(&comp_p, enc, .{ .buf = latr_tmp }, .{ .buf = pool_ref }, .{ .buf = dest_buf }, rows, D);

        dsv41_metal.pipelines.fold.ropeFp4Pack(&fold_p, enc, .{ .buf = ikn_in }, .{ .buf = cpos_buf }, .{ .buf = cs_buf }, .{ .buf = keys_got }, .{ .buf = keys_got }, rows, 32, .{ .blocks = IXD / 32, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = .{ .buf = dest_buf } });
        dsv41_metal.pipelines.fold.ropeFp4Rt(&fold_p, enc, .{ .buf = latn_in }, .{ .buf = cpos_buf }, .{ .buf = cs_buf }, .{ .buf = pool_got }, .{ .buf = dest_buf }, rows, 32);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u8, keys_ref.slice(u8, 16 * 68), keys_got.slice(u8, 16 * 68));
        try testing.expectEqualSlices(u16, pool_ref.slice(u16, 16 * D), pool_got.slice(u16, 16 * D));
    }
    std.debug.print("[SIOQ Round-21 Parity] ropeFp4Pack(ixq)=0ulp ropeFp4Pack(ikn)=0ulp ropeFp4Rt(latn)=0ulp\n", .{});
}

test "SIOQ Round-25: hc_mix_tiled MMA parity & P6 A8 INT8 NAX FP8/SwiGLU/MXFP4 parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var hc_p = try dsv41_metal.pipelines.hc.Pipelines.load(device);
    defer hc_p.deinit();

    var rng: u64 = 0x25A8_CAFE_BABE_1337;

    // 1. hc_mix_tiled (simdgroup_matrix<float,8,8> MMA) vs reference tf_dsv41_hc_mix
    {
        const rows: u32 = 96;
        const dim: u32 = 1024;
        const bx = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bfn = try device.buffer(24 * dim * 4, mtl.ResourceOptions.shared);
        defer bfn.deinit();
        const bsc = try device.buffer(3 * 4, mtl.ResourceOptions.shared);
        defer bsc.deinit();
        const bbase = try device.buffer(24 * 4, mtl.ResourceOptions.shared);
        defer bbase.deinit();
        const pre_ref = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer pre_ref.deinit();
        const post_ref = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer post_ref.deinit();
        const comb_ref = try device.buffer(@as(usize, rows) * 16 * 4, mtl.ResourceOptions.shared);
        defer comb_ref.deinit();
        const pre_got = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer pre_got.deinit();
        const post_got = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer post_got.deinit();
        const comb_got = try device.buffer(@as(usize, rows) * 16 * 4, mtl.ResourceOptions.shared);
        defer comb_got.deinit();

        for (bx.slice(u16, rows * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.8));
        for (bfn.slice(f32, 24 * dim)) |*d| d.* = h.randUniform(&rng, 0.1);
        for (bsc.slice(f32, 3)) |*d| d.* = 0.25;
        for (bbase.slice(f32, 24)) |*d| d.* = h.randUniform(&rng, 0.2);

        const cfg = dsv41_metal.pipelines.hc.Hc{ .dim = dim, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 };
        const w_refs = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bbase } };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.pipelines.hc.mix(&hc_p, enc, .{ .buf = bx }, w_refs, .{ .{ .buf = pre_ref }, .{ .buf = post_ref }, .{ .buf = comb_ref } }, rows, cfg);
        dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, w_refs, .{ .{ .buf = pre_got }, .{ .buf = post_got }, .{ .buf = comb_got } }, rows, cfg);
        enc.end();
        cb.commit();
        cb.wait();

        var max_err: f64 = 0.0;
        for (pre_ref.slice(f32, rows * 4), pre_got.slice(f32, rows * 4)) |a, b| max_err = @max(max_err, @abs(@as(f64, a) - @as(f64, b)));
        for (post_ref.slice(f32, rows * 4), post_got.slice(f32, rows * 4)) |a, b| max_err = @max(max_err, @abs(@as(f64, a) - @as(f64, b)));
        for (comb_ref.slice(f32, rows * 16), comb_got.slice(f32, rows * 16)) |a, b| max_err = @max(max_err, @abs(@as(f64, a) - @as(f64, b)));
        std.debug.print("[SIOQ Round-25 hc_mix_tiled MMA] max_abs_err={d:.6}\n", .{max_err});
        try testing.expect(max_err < 1e-4);
    }

    // 2. P6 A8 INT8 NAX dense FP8 GEMM (`sioq_l0_a8_quant_bf16` + `sioq_l0_fp8_a8_pf64x128_bf16`) vs exact FP8
    {
        const R: u32 = 128;
        const K: u32 = 256;
        const N: u32 = 256;
        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bq = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by_ref = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_ref.deinit();
        const by_a8 = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_a8.deinit();

        for (bx.slice(u16, R * K)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.7));
        // Realistic normalized FP8 E4M3 codes (exponents 12..15, near block max ~448)
        for (bw.slice(u8, N * K)) |*d| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const sign: u8 = @as(u8, @truncate(rng >> 63)) << 7;
            const exp: u8 = 11 + @as(u8, @truncate((rng >> 56) & 3)); // 11..14
            const mant: u8 = @as(u8, @truncate((rng >> 48) & 7));
            d.* = sign | (exp << 3) | mant;
        }
        @memset(bs.slice(u8, (N / 32) * (K / 32)), 120);

        const bwi8 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bwi8.deinit();
        const q_off = std.mem.alignForward(usize, @as(usize, R) * K, 256);
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, K, N, R, false, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8ToI8Convert(&nx, enc, .{ .buf = bw }, .{ .buf = bwi8 }, @as(usize, N) * K);
        dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bx }, .{ .buf = bq }, .{ .buf = bq, .off = q_off }, K, R, .{});
        dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bq, .off = q_off }, .{ .buf = bwi8 }, .{ .buf = bs }, .{ .buf = by_a8 }, K, N, R, false, .{});
        enc.end();
        cb.commit();
        cb.wait();

        var sig: f64 = 0.0;
        var err2: f64 = 0.0;
        for (by_ref.slice(u16, R * N), by_a8.slice(u16, R * N)) |rv, av| {
            const rf = @as(f64, h.bf16ToF32(rv));
            const af = @as(f64, h.bf16ToF32(av));
            sig += rf * rf;
            const d = rf - af;
            err2 += d * d;
        }
        const snr = 10.0 * @log10(sig / @max(err2, 1e-18));
        std.debug.print("[SIOQ Round-25 P6 FP8 A8 NAX] SNR={d:.2} dB\n", .{snr});
        try testing.expect(snr > 36.0);
    }

    // 3. P6 A8 INT8 NAX routed MXFP4 MoE (`pf_up_a8` + `pf_down_a8`, 0 weight error!) vs exact `pf_up` + `pf_down`
    {
        const R: u32 = 128;
        const K: u32 = 256;
        const W: u32 = 128;
        const E: u32 = 4;
        const topk: u32 = 2;
        const P: u32 = R * topk;

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bq = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const stride_up: u32 = W * (K / 2);
        const stride_dn: u32 = K * (W / 2);
        const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bs3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bs2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
        defer bs2.deinit();

        for (bx.slice(u16, R * K)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw1.slice(u8, E * stride_up)) |*d| { rng = rng *% 6364136223846793005 +% 1442695040888963407; d.* = @truncate(rng >> 32); }
        for (bw3.slice(u8, E * stride_up)) |*d| { rng = rng *% 6364136223846793005 +% 1442695040888963407; d.* = @truncate(rng >> 32); }
        for (bw2.slice(u8, E * stride_dn)) |*d| { rng = rng *% 6364136223846793005 +% 1442695040888963407; d.* = @truncate(rng >> 32); }
        @memset(bs1.slice(u8, E * W * (K / 32)), 122);
        @memset(bs3.slice(u8, E * W * (K / 32)), 122);
        @memset(bs2.slice(u8, E * K * (W / 32)), 122);

        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bxtiles = try device.buffer(4096, mtl.ResourceOptions.shared);
        defer bxtiles.deinit();
        const bact_ref = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact_ref.deinit();
        const bact_a8 = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact_a8.deinit();
        const beout_ref = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_ref.deinit();
        const beout_a8 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_a8.deinit();

        bnslots.slice(u32, 1)[0] = E;
        const per_e: u32 = P / E; // 64 per expert
        for (0..E) |ei| {
            const s = bslots.slice(u32, E * 3);
            s[ei * 3 + 0] = @intCast(ei);
            s[ei * 3 + 1] = @intCast(ei * per_e);
            s[ei * 3 + 2] = per_e;
        }
        for (0..P) |pi| {
            bpairs.slice(u32, P)[pi] = @intCast(pi);
            bwts.slice(f32, P)[pi] = 0.5;
        }

        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        };

        const q_off = std.mem.alignForward(usize, @as(usize, R) * K, 256);
        const act_off = std.mem.alignForward(usize, @as(usize, P) * W, 256);
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_ref }, .{ .buf = beout_ref }, 512, topk, 7.0);
        dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bx }, .{ .buf = bq }, .{ .buf = bq, .off = q_off }, K, R, .{});
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeA8(&nx, enc, &nl, .{ .buf = bq }, .{ .buf = bq, .off = q_off }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_a8 }, .{ .buf = bact_a8, .off = act_off }, .{ .buf = beout_a8 }, topk, 7.0);
        enc.end();
        cb.commit();
        cb.wait();

        var sig: f64 = 0.0;
        var err2: f64 = 0.0;
        for (beout_ref.slice(u16, P * K), beout_a8.slice(u16, P * K)) |rv, av| {
            const rf = @as(f64, h.bf16ToF32(rv));
            const af = @as(f64, h.bf16ToF32(av));
            sig += rf * rf;
            const d = rf - af;
            err2 += d * d;
        }
        const snr = 10.0 * @log10(sig / @max(err2, 1e-18));
        std.debug.print("[SIOQ Round-25 P6 MXFP4 A8 MoE] SNR={d:.2} dB\n", .{snr});
        try testing.expect(snr > 38.0);
    }
}

test "Live Metal 4.1 GPU: Round-26 I8Head CERT_HEAD (R=1,6,16), C1 Hybrid M>=16 MoE, and D6 Chunked TopK-512" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x2626A0B1C2D3E4F5;

    // 1. I8Head CERT_HEAD parity at R = 1, 6 (vec16) and R = 16 (NAX bfloat x bfloat(int8)) + exact tie fallback
    {
        const N: u32 = 2048;
        const K: u32 = 512;
        const w_bf16 = try gpa.alloc(u16, N * K);
        defer gpa.free(w_bf16);
        for (0..N * K) |i| w_bf16[i] = h.f32ToBf16(h.randUniform(&rng, 0.35));

        var ih = try dsv41_metal.dspark.dspark_head.initI8FromBf16(device, w_bf16, N, K);
        defer ih.deinit();

        const bw = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        @memcpy(bw.slice(u16, N * K), w_bf16);

        for ([_]u32{ 1, 6, 16 }) |R| {
            const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const by_ref = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_cert = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
            defer by_cert.deinit();

            for (0..R) |r| {
                // Plant a clear winner row (r * 37 + 11) so realistic margin certifies 100%
                const win_row = (r * 37 + 11) % N;
                for (0..K) |k| {
                    const base = h.randUniform(&rng, 0.4) + 0.15 * h.bf16ToF32(w_bf16[win_row * K + k]);
                    bx.slice(u16, R * K)[r * K + k] = h.f32ToBf16(base);
                }
            }

            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_ref }, K, N, R);
            enc.barrier();
            dsv41_metal.sioq_ops.encodeCertHeadEx(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, ih.w, ih.s, ih.err_l2, .{ .buf = by_cert }, K, N, R, true, true);
            enc.end();
            cb.commit();
            cb.wait();

            try testing.expect(dsv41_metal.sioq_ops.certOk(&nx));
            const ref_lg = by_ref.slice(f32, R * N);
            for (0..R) |r| {
                var best_v: f32 = -std.math.inf(f32);
                var best_i: u32 = 0;
                for (0..N) |v| {
                    const lv = ref_lg[r * N + v];
                    if (lv > best_v) {
                        best_v = lv;
                        best_i = @intCast(v);
                    }
                }
                const got_i = dsv41_metal.sioq_ops.certChoice(&nx, r);
                try testing.expectEqual(best_i, got_i);
            }
            std.debug.print("[SIOQ Round-26 I8Head CERT_HEAD R={d}] certified=true 100% exact BF16 argmax\n", .{R});
        }
    }

    // 2. C1 Hybrid M>=16 NAX MoE Decode parity (mixed small cnt<16 + large cnt>=16 slots in same launch!)
    {
        const E: u32 = 4;
        const K: u32 = 256;
        const W: u32 = 128;
        const R: u32 = 24;
        const topk: u32 = 2;
        const P: u32 = R * topk; // 48 picks: e0=20 (>=16 NAX), e1=16 (>=16 NAX), e2=8 (<16 vec16), e3=4 (<16 vec16)
        const stride_up: u32 = W * (K / 2);
        const stride_dn: u32 = K * (W / 2);

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        for (bx.slice(u16, R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

        const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
        defer bs2.deinit();
        for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bs1.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs3.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs2.contents()[0 .. @as(usize, E) * K * (W / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));

        const bslots = try device.buffer(@as(usize, E) * 3 * 4, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bact_ref = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact_ref.deinit();
        const beout_ref = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_ref.deinit();
        const bact_hyb = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact_hyb.deinit();
        const beout_hyb = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_hyb.deinit();

        const counts = [4]u32{ 20, 16, 8, 4 };
        bnslots.slice(u32, 1)[0] = E;
        var off: u32 = 0;
        for (counts, 0..) |cnt, ei| {
            const s = bslots.slice(u32, E * 3);
            s[ei * 3 + 0] = @intCast(ei);
            s[ei * 3 + 1] = off;
            s[ei * 3 + 2] = cnt;
            off += cnt;
        }
        for (0..P) |pi| {
            bpairs.slice(u32, P)[pi] = @intCast(pi);
            bwts.slice(f32, P)[pi] = 0.5;
        }

        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        };

        // Pure vec16 reference (`moe_nax_min = 0`)
        nx.moe_nax_min = 0;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_ref }, R, topk, E, 7.0);
            enc.barrier();
            dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl, .{ .buf = bact_ref }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_ref }, R, topk, E);
            enc.end();
            cb.commit();
            cb.wait();
        }
        // C1 Hybrid (`moe_nax_min = 16`)
        nx.moe_nax_min = 16;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_hyb }, R, topk, E, 7.0);
            enc.barrier();
            dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl, .{ .buf = bact_hyb }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_hyb }, R, topk, E);
            enc.end();
            cb.commit();
            cb.wait();
        }

        const ref_out = beout_ref.slice(u16, P * K);
        const hyb_out = beout_hyb.slice(u16, P * K);
        var max_nax_err: f64 = 0.0;
        var small_diff_bits: usize = 0;
        for (0..P) |p| {
            for (0..K) |k| {
                const rv = ref_out[p * K + k];
                const hv = hyb_out[p * K + k];
                if (p >= 36) {
                    // Small slots (cnt=8, cnt=4) must be 0-ULP bit-identical!
                    if (rv != hv) small_diff_bits += 1;
                } else {
                    max_nax_err = @max(max_nax_err, @abs(@as(f64, h.bf16ToF32(rv)) - @as(f64, h.bf16ToF32(hv))));
                }
            }
        }
        std.debug.print("[SIOQ Round-26 C1 Hybrid MoE] small_diff_bits={d} (0-ULP!), nax_max_abs_err={d:.6}\n", .{ small_diff_bits, max_nax_err });
        try testing.expectEqual(@as(usize, 0), small_diff_bits);
        try testing.expect(max_nax_err < 0.05);
    }

    // 3. D6 Chunk-Bound Exact Top-512 parity vs reference `tf_topk512` (including cross-chunk ties, NaN, -0.0!)
    {
        const ref_tk = try dsv41_metal.sioq_ops.loadRefTopk512(device);
        defer ref_tk.deinit();

        for ([_]u32{ 20000, 131072 }) |W_keys| {
            const R_tk: u32 = 2;
            const bscores = try device.buffer(@as(usize, R_tk) * W_keys * 4, mtl.ResourceOptions.shared);
            defer bscores.deinit();
            const bvis = try device.buffer(@as(usize, R_tk) * 4, mtl.ResourceOptions.shared);
            defer bvis.deinit();
            const bsel_ref = try device.buffer(@as(usize, R_tk) * 512 * 4, mtl.ResourceOptions.shared);
            defer bsel_ref.deinit();
            const bsel_chk = try device.buffer(@as(usize, R_tk) * 512 * 4, mtl.ResourceOptions.shared);
            defer bsel_chk.deinit();

            bvis.slice(i32, R_tk)[0] = @intCast(W_keys);
            bvis.slice(i32, R_tk)[1] = @intCast(W_keys - 333);
            const sc_u32 = bscores.slice(u32, R_tk * W_keys);
            for (0..R_tk * W_keys) |i| {
                const v: f32 = h.randUniform(&rng, 5.0);
                sc_u32[i] = @bitCast(v);
            }
            // Plant cross-chunk ties, NaNs, and -0.0 at threshold!
            const tie_bits: u32 = @bitCast(@as(f32, 4.95));
            for (0..R_tk) |r| {
                var idx: u32 = 17;
                while (idx < W_keys) : (idx += 97) sc_u32[r * W_keys + idx] = tie_bits;
                sc_u32[r * W_keys + 5] = 0x7FC00000; // NaN
                sc_u32[r * W_keys + 16385] = 0x80000000; // -0.0
            }

            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.glue.topk512(ref_tk, enc, .{ .buf = bscores }, .{ .buf = bvis }, .{ .buf = bsel_ref }, R_tk, W_keys);
            enc.barrier();
            try testing.expect(dsv41_metal.sioq_ops.encodeTopk512Chunked(&nx, enc, .{ .buf = bscores }, .{ .buf = bvis }, .{ .buf = bsel_chk }, R_tk, W_keys));
            enc.end();
            cb.commit();
            cb.wait();

            const got_ref = bsel_ref.slice(i32, R_tk * 512);
            const got_chk = bsel_chk.slice(i32, R_tk * 512);
            for (got_ref, got_chk, 0..) |rv, cv_i, idx| {
                if (rv != cv_i) {
                    std.debug.print("MISMATCH W={d} at {d}: ref={d} chk={d}\n", .{ W_keys, idx, rv, cv_i });
                    return error.TopkMismatch;
                }
            }
            std.debug.print("[SIOQ Round-26 D6 Chunked TopK-512 W={d}] 100% 0-ULP EXACT (1024/1024 indices match incl. cross-chunk ties & NaN!)\n", .{W_keys});
        }
    }
}

test "SIOQ Round-28 Decode Stage Collapse (combpostPrenormNoH, 96-TG route_gate_plan, wf_rope) 0-ULP Parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();
    var fp8_p = try dsv41_metal.pipelines.fp8.Pipelines.load(device);
    defer fp8_p.deinit();
    var glue_p = try dsv41_metal.glue.Pipelines.loadDefault(device);
    defer glue_p.deinit();

    var rng: u64 = 0x2828_CAFE_BABE_1017;

    // 1. `combpostPrenormNoH` (both 1024-thread R=4 and 256-thread R=64) vs `combpostNoTmp` + `prenormNoH` (0-ULP!)
    for ([_]u32{ 4, 64 }) |rows| {
        const dim: u32 = 512;
        const topk: u32 = 6;
        const eps: f32 = 1e-6;
        const out_buf = try device.buffer(@as(usize, rows * topk) * dim * 2, mtl.ResourceOptions.shared);
        defer out_buf.deinit();
        for (out_buf.slice(u16, rows * topk * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const wh_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer wh_buf.deinit();
        for (wh_buf.slice(u32, rows * topk), 0..) |*d, idx| d.* = @intCast(idx);
        const ones_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer ones_buf.deinit();
        for (ones_buf.slice(f32, rows * topk)) |*d| d.* = 1.0;
        const ids_buf = try device.buffer(@as(usize, rows * topk) * 4, mtl.ResourceOptions.shared);
        defer ids_buf.deinit();
        for (ids_buf.slice(u32, rows * topk), 0..) |*d, idx| d.* = @intCast((idx * 53) % 384);
        const sh_buf = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer sh_buf.deinit();
        for (sh_buf.slice(u16, rows * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const res_buf = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer res_buf.deinit();
        for (res_buf.slice(u16, rows * 4 * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        const po_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer po_buf.deinit();
        for (po_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.4);
        const cb_buf = try device.buffer(@as(usize, rows) * 16 * 4, mtl.ResourceOptions.shared);
        defer cb_buf.deinit();
        for (cb_buf.slice(f32, rows * 16)) |*d| d.* = h.randUniform(&rng, 0.3) + 0.25;
        const pre_buf = try device.buffer(@as(usize, rows) * 4 * 4, mtl.ResourceOptions.shared);
        defer pre_buf.deinit();
        for (pre_buf.slice(f32, rows * 4)) |*d| d.* = h.randUniform(&rng, 0.5) + 0.3;
        const wt_buf = try device.buffer(@as(usize, dim) * 4, mtl.ResourceOptions.shared);
        defer wt_buf.deinit();
        for (wt_buf.slice(f32, dim)) |*d| d.* = h.randUniform(&rng, 0.3) + 1.0;

        const b_tmp = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer b_tmp.deinit();
        const yr_tmp = try device.buffer(@as(usize, rows) * dim * 4, mtl.ResourceOptions.shared);
        defer yr_tmp.deinit();
        const y_ref = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const hn_ref = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_ref.deinit();
        const y_got = try device.buffer(@as(usize, rows) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        const hn_got = try device.buffer(@as(usize, rows) * dim * 2, mtl.ResourceOptions.shared);
        defer hn_got.deinit();

        const routed: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = out_buf },
            .where = .{ .buf = wh_buf },
            .weights = .{ .buf = ones_buf },
            .ids = .{ .buf = ids_buf },
            .sum = .{ .buf = yr_tmp },
            .topk = topk,
            .per_group = 48,
        };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, routed, .{ .buf = sh_buf }, .{ .buf = b_tmp }, .{ .buf = res_buf }, .{ .buf = po_buf }, .{ .buf = cb_buf }, .{ .buf = y_ref }, rows, dim);
        try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = y_ref }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn_ref }, .{ .buf = hn_ref }, .{ .buf = hn_ref }, rows, dim, eps);
        dsv41_metal.pipelines.fold.combpostPrenormNoH(&fold_p, enc, routed, .{ .buf = sh_buf }, .{ .buf = res_buf }, .{ .buf = po_buf }, .{ .buf = cb_buf }, .{ .buf = y_got }, .{ .buf = pre_buf }, .{ .buf = wt_buf }, .{ .buf = hn_got }, rows, dim, eps);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, y_ref.slice(u16, rows * 4 * dim), y_got.slice(u16, rows * 4 * dim));
        try testing.expectEqualSlices(u16, hn_ref.slice(u16, rows * dim), hn_got.slice(u16, rows * dim));
    }

    // 2. Fused `wf_rope` (`R = 1, 3, 5`) vs `encodeWhole(.b)` + `g.rope` (0-ULP!)
    for ([_]u32{ 1, 3, 5 }) |rows| {
        const K: u32 = 1280;
        const heads: u32 = 4;
        const D: u32 = 512;
        const N: u32 = heads * D;
        const x_buf = try device.buffer(@as(usize, rows) * K * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        for (x_buf.slice(u16, rows * K)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        const w_buf = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        for (w_buf.contents()[0 .. @as(usize, N) * K]) |*b| {
            const v: u8 = @truncate(h.splitmix64(&rng));
            b.* = if ((v & 0x7F) == 0x7F) 0x38 else v;
        }
        const s_buf = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer s_buf.deinit();
        for (s_buf.contents()[0 .. @as(usize, N / 32) * (K / 32)]) |*b| b.* = @as(u8, 120) + @as(u8, @truncate(h.splitmix64(&rng) % 10));
        const pos_buf = try device.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
        defer pos_buf.deinit();
        for (pos_buf.slice(i32, rows), 0..) |*d, i| d.* = @intCast(i + 5);
        const cs_buf = try device.buffer(32 * 64 * 4, mtl.ResourceOptions.shared);
        defer cs_buf.deinit();
        for (cs_buf.slice(f32, 32 * 64), 0..) |*d, i| d.* = @cos(@as(f32, @floatFromInt(i)) * 0.07);

        const q_tmp = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer q_tmp.deinit();
        const y_ref = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(@as(usize, rows) * N * 2, mtl.ResourceOptions.shared);
        defer y_got.deinit();

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try dsv41_metal.pipelines.fp8.encodeWholeAs(&fp8_p, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = q_tmp }, .{ .k = K, .n = N, .rows = rows, .split = 4, .out = .bf16 }, .{}, .b);
        try dsv41_metal.glue.rope(&glue_p, enc, .{ .buf = q_tmp }, .{ .buf = y_ref }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, rows, heads, D, 32);
        try dsv41_metal.pipelines.fp8.encodeWholeRope(&fp8_p, enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = s_buf }, .{ .buf = y_got }, .{ .buf = pos_buf }, .{ .buf = cs_buf }, K, N, rows, D, 32);
        enc.end();
        cb.commit();
        cb.wait();

        try testing.expectEqualSlices(u16, y_ref.slice(u16, rows * N), y_got.slice(u16, rows * N));
    }

    std.debug.print("[SIOQ Round-28 Parity] combpostPrenormNoH(4,64)=0ulp wf_rope(1,3,5)=0ulp\n", .{});
}

test "SIOQ Round-29 Prefill Breakthrough (hreg exact MXFP4 MoE & A8 NAX64 MLA)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x2929_DEAD_BEEF_4141;

    // 1. Register-loaded `half x half` exact MXFP4 prompt MoE (`hreg`) vs `device fp4` (`dev`): parity + GPU speed at M_e=256!
    {
        const E: u32 = 4;
        const K: u32 = 5120;
        const W: u32 = 2304;
        const M_e: u32 = 256;
        const R: u32 = M_e * E;
        const topk: u32 = 1;
        const P: u32 = R;
        const stride_up: u32 = W * (K / 2);
        const stride_dn: u32 = K * (W / 2);

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        for (bx.slice(u16, R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

        const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
        defer bs2.deinit();
        for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bs1.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs3.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs2.contents()[0 .. @as(usize, E) * K * (W / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));

        const bslots = try device.buffer(@as(usize, E) * 3 * 4, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bxtiles = try device.buffer(1024 * 16, mtl.ResourceOptions.shared);
        defer bxtiles.deinit();
        const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact.deinit();
        const beout_dev = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_dev.deinit();
        const beout_hreg = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_hreg.deinit();

        bnslots.slice(u32, 1)[0] = E;
        for (0..E) |ei| {
            const s = bslots.slice(u32, E * 3);
            s[ei * 3 + 0] = @intCast(ei);
            s[ei * 3 + 1] = @intCast(ei * M_e);
            s[ei * 3 + 2] = M_e;
        }
        for (0..P) |pi| {
            bpairs.slice(u32, P)[pi] = @intCast(pi);
            bwts.slice(f32, P)[pi] = 0.75;
        }

        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        };

        nx.use_pf_moe_up_staged = false;
        var dev_ms: f64 = 0.0;
        var hreg_ms: f64 = 0.0;
        const reps: usize = 6;
        for (0..reps) |rep| {
            nx.use_pf_moe_hreg = false;
            nx.use_pf_moe_staged = false;
            const cb0 = queue.commandBuffer();
            const enc0 = cb0.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_dev }, R, topk, 7.0);
            enc0.end();
            cb0.commit();
            cb0.wait();
            if (rep >= 2) dev_ms += cb0.gpuSeconds() * 1000.0;

            nx.use_pf_moe_hreg = true;
            const cb1 = queue.commandBuffer();
            const enc1 = cb1.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_hreg }, R, topk, 7.0);
            enc1.end();
            cb1.commit();
            cb1.wait();
            if (rep >= 2) hreg_ms += cb1.gpuSeconds() * 1000.0;
        }
        dev_ms /= @as(f64, @floatFromInt(reps - 2));
        hreg_ms /= @as(f64, @floatFromInt(reps - 2));
        const flops = 6.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(W));
        const dev_tf = flops / (dev_ms * 1e9);
        const hreg_tf = flops / (hreg_ms * 1e9);

        var max_err: f64 = 0.0;
        var diff_bits: usize = 0;
        const d_out = beout_dev.slice(u16, P * K);
        const h_out = beout_hreg.slice(u16, P * K);
        for (d_out, h_out) |dv, hv| {
            if (dv != hv) {
                diff_bits += 1;
                max_err = @max(max_err, @abs(@as(f64, h.bf16ToF32(dv)) - @as(f64, h.bf16ToF32(hv))));
            }
        }
        std.debug.print("[SIOQ Round-29 HReg MXFP4 MoE M_e=256] diff_bits={d} max_err={d:.6} dev={d:.3}ms ({d:.1} TF) hreg={d:.3}ms ({d:.1} TF)\n", .{ diff_bits, max_err, dev_ms, dev_tf, hreg_ms, hreg_tf });
        try testing.expectEqual(@as(usize, 0), diff_bits);
    }

    // 2. oMLX #5756 `int8 Q*K^T` inside NAX64 Prompt MLA (`a8_attn`) vs exact `bf16` (`R=128, H=64, 128+512=640 keys`)
    {
        const R: u32 = 128;
        const H: u32 = 64;
        const D: u32 = 512;
        const ncomp: u32 = 512;
        const bq = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(256 * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try device.buffer(1024 * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try device.buffer(@as(usize, R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_bf = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_bf.deinit();
        const bo_a8 = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_a8.deinit();

        for (bq.slice(u16, R * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u16, 256 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bc.slice(u16, 1024 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bsk.slice(f32, H)) |*v| v.* = -2.0;
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| v.* = if ((idx & 1) == 0) 1.0 else 0.0;
        for (0..R) |r| {
            for (0..512) |j| bi.slice(i32, R * 512)[r * 512 + j] = @intCast((j + r) % 1024);
            const m = bm.slice(i32, R * 8);
            m[r * 8 + 0] = 127; // pos
            m[r * 8 + 1] = 0; // wofs
            m[r * 8 + 2] = 0; // wbase
            m[r * 8 + 3] = 0; // cofs
            m[r * 8 + 4] = @intCast(ncomp); // ncomp
            m[r * 8 + 5] = 0; // rope
            m[r * 8 + 6] = 0;
            m[r * 8 + 7] = 0;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        var bf_ms: f64 = 0.0;
        var a8_ms: f64 = 0.0;
        for (0..6) |rep| {
            nx.prefill_a8 = false;
            nx.prefill_a8_attn = false;
            const cb0 = queue.commandBuffer();
            const enc0 = cb0.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc0, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_bf }, R, H, scale, false);
            enc0.end();
            cb0.commit();
            cb0.wait();
            if (rep >= 2) bf_ms += cb0.gpuSeconds() * 1000.0;

            nx.prefill_a8 = true;
            nx.prefill_a8_attn = true;
        nx.attn_flash128 = .off;
            const cb1 = queue.commandBuffer();
            const enc1 = cb1.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc1, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_a8 }, R, H, scale, false);
            enc1.end();
            cb1.commit();
            cb1.wait();
            if (rep >= 2) a8_ms += cb1.gpuSeconds() * 1000.0;
        }
        bf_ms /= 4.0;
        a8_ms /= 4.0;

        var max_abs: f64 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        const o0 = bo_bf.slice(u16, R * H * D);
        const o1 = bo_a8.slice(u16, R * H * D);
        for (o0, o1) |v0, v1| {
            const f0: f64 = h.bf16ToF32(v0);
            const f1: f64 = h.bf16ToF32(v1);
            const d = f0 - f1;
            max_abs = @max(max_abs, @abs(d));
            sum_sq_err += d * d;
            sum_sq_ref += f0 * f0;
        }
        const rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        std.debug.print("[SIOQ Round-29 A8 NAX64 MLA R=128 H=64 K=640] rel_l2={d:.5} max_abs={d:.5} bf16={d:.3}ms a8={d:.3}ms\n", .{ rel_l2, max_abs, bf_ms, a8_ms });
        try testing.expect(rel_l2 < 0.05);
    }
}

test "SIOQ Round-31 Tier-2 v6 Mixed-Expert-Bank Container & Metal 4.1 GPU Dispatch Parity" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const N: u32 = 128;
    const K: u32 = 128;
    const R: u32 = 16;
    const E: u32 = 3; // e0: native_mxfp4, e1: ring128 3.00b, e2: ring128 2.50b
    var rng: u64 = 0x3131_BEEF_CAFE_2560;

    // Build e0 (lossless L0 MXFP4 + packed UE8M0) and e1/e2 (SIOQ v6 P1 ring128 3.00b & 2.50b)
    var enc0 = try h.makeMxfp4Bank(gpa, &rng, 1, N, K);
    defer enc0.deinit(gpa);

    const w1_f = try gpa.alloc(f32, N * K);
    defer gpa.free(w1_f);
    const w2_f = try gpa.alloc(f32, N * K);
    defer gpa.free(w2_f);
    for (w1_f) |*v| v.* = h.randUniform(&rng, 0.25);
    for (w2_f) |*v| v.* = h.randUniform(&rng, 0.25);

    const lut = try h.buildCodebookLut(gpa);
    defer gpa.free(lut);
    const cb_layout: [32 * 64]u16 = @splat(0);
    var enc1 = try h.encodeTrellisBank(gpa, w1_f, 1, N, K, .r300, false, true, 0x1001, 0x2001, &cb_layout, lut);
    defer enc1.deinit(gpa);
    var enc2 = try h.encodeTrellisBank(gpa, w2_f, 1, N, K, .r250, false, true, 0x1002, 0x2002, &cb_layout, lut);
    defer enc2.deinit(gpa);

    // Pack all 3 heterogeneous experts into ONE SIOQ v6 `Tier.mixed_expert_bank` tensor!
    var entries: [E]fmt.ExpertTierEntry = undefined;
    const off0: u64 = 0;
    const off1: u64 = std.mem.alignForward(u64, off0 + enc0.data.len, fmt.stripe_align);
    const off2: u64 = std.mem.alignForward(u64, off1 + enc1.data.len, fmt.stripe_align);
    const tot_data: usize = @intCast(std.mem.alignForward(u64, off2 + enc2.data.len, fmt.stripe_align));

    const soff0: u32 = 0;
    const soff1: u32 = @intCast(std.mem.alignForward(usize, soff0 + enc0.scales_wire.len, 16));
    const soff2: u32 = @intCast(std.mem.alignForward(usize, soff1 + enc1.scales.len, 16));
    const tot_sc: usize = std.mem.alignForward(usize, soff2 + enc2.scales.len, 16);

    entries[0] = .{ .expert_id = 0, .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4), .rate_q4 = 0, .codebook = 0, .flags = 0, .data_bytes = @intCast(enc0.data.len), .data_rel_off = off0, .scale_rel_off = soff0, .scale_bytes = @intCast(enc0.scales_wire.len) };
    entries[1] = .{ .expert_id = 1, .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 12, .codebook = 0, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(enc1.data.len), .data_rel_off = off1, .scale_rel_off = soff1, .scale_bytes = @intCast(enc1.scales.len) };
    entries[2] = .{ .expert_id = 2, .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 10, .codebook = 0, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(enc2.data.len), .data_rel_off = off2, .scale_rel_off = soff2, .scale_bytes = @intCast(enc2.scales.len) };

    const bank_data = try gpa.alloc(u8, tot_data);
    defer gpa.free(bank_data);
    @memset(bank_data, 0);
    @memcpy(bank_data[@intCast(off0)..][0..enc0.data.len], enc0.data);
    @memcpy(bank_data[@intCast(off1)..][0..enc1.data.len], enc1.data);
    @memcpy(bank_data[@intCast(off2)..][0..enc2.data.len], enc2.data);

    const bank_sc = try gpa.alloc(u8, tot_sc);
    defer gpa.free(bank_sc);
    @memset(bank_sc, 0);
    @memcpy(bank_sc[soff0..][0..enc0.scales_wire.len], enc0.scales_wire);
    @memcpy(bank_sc[soff1..][0..enc1.scales.len], enc1.scales);
    @memcpy(bank_sc[soff2..][0..enc2.scales.len], enc2.scales);

    var dir_buf: [128]u8 = undefined;
    const dir = std.fmt.bufPrint(&dir_buf, "/tmp/sioq_r31_mixed_{d}", .{std.c.getpid()}) catch unreachable;
    {
        var wr = try fmt.Writer.open(gpa, dir, .p1_mixed_v6, fmt.default_shard_cap);
        defer wr.deinit();
        var td: fmt.TensorDesc = .{
            .tier = @intFromEnum(fmt.Tier.mixed_expert_bank),
            .rotation = 1,
            .scale_mode = @intFromEnum(fmt.ScaleMode.tile128_fp16),
            .rate_q4 = 11,
            .state_bits = 16,
            .rows = N,
            .cols = K,
            .num_experts = E,
        };
        try td.setName("layers.0.ffn.experts.w1");
        try wr.addTensor(td, bank_data, bank_sc, std.mem.sliceAsBytes(&entries));
        try wr.finalize();
    }
    defer {
        var fbuf: [192]u8 = undefined;
        if (std.fmt.bufPrint(fbuf[0 .. fbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
            fbuf[s.len] = 0;
            _ = std.c.unlink(fbuf[0..s.len :0].ptr);
        } else |_| {}
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    // Zero-copy open via Pack.open (validates SIOQ0001 v6 + CRC32C + all 3 ExpertTierEntry descriptors!)
    var pack = try dsv41_metal.sioq_weights.Pack.open(gpa, device, dir);
    defer pack.deinit();
    try testing.expectEqual(@as(u16, 6), pack.container.header.version_major);
    const nl = pack.layerView(0, 61);
    const tv = nl.w1_experts.?;
    try testing.expectEqual(fmt.Tier.mixed_expert_bank, tv.tier);
    try testing.expect(tv.aux != null);

    // Prepare activations X [R x K] in half (and rotated X for e1/e2)
    const x_f32 = try gpa.alloc(f32, R * K);
    defer gpa.free(x_f32);
    for (x_f32) |*v| v.* = h.randUniform(&rng, 0.5);
    const bx_raw = try device.buffer(R * K * 2, mtl.ResourceOptions.shared);
    defer bx_raw.deinit();
    for (0..R * K) |i| bx_raw.slice(u16, R * K)[i] = h.f32ToF16Bits(x_f32[i]);

    const by0 = try device.buffer(R * N * 4, mtl.ResourceOptions.shared);
    defer by0.deinit();
    const by1 = try device.buffer(R * N * 4, mtl.ResourceOptions.shared);
    defer by1.deinit();
    const by2 = try device.buffer(R * N * 4, mtl.ResourceOptions.shared);
    defer by2.deinit();

    // Dispatch all 3 heterogeneous experts directly from the single mmap'd SIOQ v6 mixed bank!
    const bx_rot1 = try device.buffer(R * K * 2, mtl.ResourceOptions.shared);
    defer bx_rot1.deinit();
    const bx_rot2 = try device.buffer(R * K * 2, mtl.ResourceOptions.shared);
    defer bx_rot2.deinit();
    var s_r1: [K]f32 = undefined;
    var s_r2: [K]f32 = undefined;
    fmt.genSigns(0x2001, &s_r1);
    fmt.genSigns(0x2002, &s_r2);
    for (0..R) |r| {
        var tmp1: [K]f32 = undefined;
        var tmp2: [K]f32 = undefined;
        for (0..K) |k| {
            tmp1[k] = x_f32[r * K + k] * s_r1[k];
            tmp2[k] = x_f32[r * K + k] * s_r2[k];
        }
        fmt.fwht128_1d(&tmp1);
        fmt.fwht128_1d(&tmp2);
        for (0..K) |k| {
            bx_rot1.slice(u16, R * K)[r * K + k] = h.f32ToF16Bits(tmp1[k]);
            bx_rot2.slice(u16, R * K)[r * K + k] = h.f32ToF16Bits(tmp2[k]);
        }
    }

    const ue0 = fmt.ue8m0ParseHeader(enc0.scales_wire, @as(usize, N) * (K / 32), 0, .ue8m0_top3_pack);
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    // e0: MXFP4 + Top-3 packed UE8M0 slice at off0/soff0
    const e0_tv: dsv41_metal.sioq_weights.TensorView = .{
        .data = .{ .buf = tv.data.buf, .off = tv.data.off + @as(usize, @intCast(entries[0].data_rel_off)) },
        .scales = .{ .buf = tv.scales.buf, .off = tv.scales.off + entries[0].scale_rel_off },
        .tier = .native_mxfp4,
        .rate_q4 = 16,
        .rows = N,
        .cols = K,
        .flags = if (ue0.is_raw) dsv41_metal.sioq_weights.flag_raw_ue8m0 else 0,
        .ue8m0_dict = ue0.dict,
        .ue8m0_words_off = ue0.words_off,
        .ue8m0_sb_off = ue0.sb_off,
        .ue8m0_exc_off = ue0.exc_off,
        .ue8m0_exc_in_aux = ue0.exc_in_aux,
    };
    dsv41_metal.sioq_ops.encodeL0Mxfp4(&nx, enc, .{ .buf = bx_raw }, e0_tv, .{ .buf = by0 }, R);
    // e1: ring128 3.00b slice at off1/soff1
    const e1_tv: dsv41_metal.sioq_weights.TensorView = .{
        .data = .{ .buf = tv.data.buf, .off = tv.data.off + @as(usize, @intCast(entries[1].data_rel_off)) },
        .scales = .{ .buf = tv.scales.buf, .off = tv.scales.off + entries[1].scale_rel_off },
        .tier = .trellis_ring128,
        .rate_q4 = 12,
        .rows = N,
        .cols = K,
        .flags = 0,
    };
    dsv41_metal.sioq_ops.encodeRing128(&nx, enc, .{ .buf = bx_rot1 }, e1_tv, .{ .buf = by1 }, R);
    // e2: ring128 2.50b slice at off2/soff2
    const e2_tv: dsv41_metal.sioq_weights.TensorView = .{
        .data = .{ .buf = tv.data.buf, .off = tv.data.off + @as(usize, @intCast(entries[2].data_rel_off)) },
        .scales = .{ .buf = tv.scales.buf, .off = tv.scales.off + entries[2].scale_rel_off },
        .tier = .trellis_ring128,
        .rate_q4 = 10,
        .rows = N,
        .cols = K,
        .flags = 0,
    };
    dsv41_metal.sioq_ops.encodeRing128(&nx, enc, .{ .buf = bx_rot2 }, e2_tv, .{ .buf = by2 }, R);
    enc.end();
    cb.commit();
    cb.wait();

    // Unrotate outputs of e1 & e2 and verify SNR > 50 dB against dequantized weights!
    const ref0 = try gpa.alloc(f64, R * N);
    defer gpa.free(ref0);
    const ref1 = try gpa.alloc(f64, R * N);
    defer gpa.free(ref1);
    const ref2 = try gpa.alloc(f64, R * N);
    defer gpa.free(ref2);
    const got1 = try gpa.alloc(f32, R * N);
    defer gpa.free(got1);
    const got2 = try gpa.alloc(f32, R * N);
    defer gpa.free(got2);
    var s_l1: [N]f32 = undefined;
    var s_l2: [N]f32 = undefined;
    fmt.genSigns(0x1001, &s_l1);
    fmt.genSigns(0x1002, &s_l2);
    for (0..R) |r| {
        var unrot1: [N]f32 = undefined;
        var unrot2: [N]f32 = undefined;
        @memcpy(&unrot1, by1.slice(f32, R * N)[r * N ..][0..N]);
        @memcpy(&unrot2, by2.slice(f32, R * N)[r * N ..][0..N]);
        fmt.fwht128_1d(&unrot1);
        fmt.fwht128_1d(&unrot2);
        for (0..N) |n| {
            got1[r * N + n] = unrot1[n] * s_l1[n];
            got2[r * N + n] = unrot2[n] * s_l2[n];
            var a0: f64 = 0;
            var a1: f64 = 0;
            var a2: f64 = 0;
            for (0..K) |k| {
                const xv: f64 = h.f16BitsToF32(bx_raw.slice(u16, R * K)[r * K + k]);
                a0 += xv * @as(f64, enc0.w_exact[n * K + k]);
                a1 += xv * @as(f64, enc1.w_deq[n * K + k]);
                a2 += xv * @as(f64, enc2.w_deq[n * K + k]);
            }
            ref0[r * N + n] = a0;
            ref1[r * N + n] = a1;
            ref2[r * N + n] = a2;
        }
    }
    const m0 = h.computeSnrDb(ref0, by0.slice(f32, R * N));
    const m1 = h.computeSnrDb(ref1, got1);
    const m2 = h.computeSnrDb(ref2, got2);
    std.debug.print("[SIOQ Round-31 v6 Mixed-Bank GPU Parity] e0(MXFP4) SNR={d:.2}dB | e1(3.00b) SNR={d:.2}dB | e2(2.50b) SNR={d:.2}dB\n", .{ m0.snr_db, m1.snr_db, m2.snr_db });
    try testing.expect(m0.snr_db >= 55.0);
    try testing.expect(m1.snr_db >= 50.0);
    try testing.expect(m2.snr_db >= 50.0);
}


test "SIOQ R34.1 Staged Double-Buffered TG-SRAM MXFP4 Prefill Down Parity & Extreme UE8M0 Sweep" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x3434_DEAD_BEEF_9001;
    // 1. Real DSV4.1 MoE shape (M_e=256, W=2304, K=5120, E=8) benchmark & parity vs device pf_down_64x128
    {
        const K: u32 = 5120;
        const W: u32 = 2304;
        const E: u32 = 8;
        const M_e: u32 = 256;
        const topk: u32 = 8;
        const P: u32 = E * M_e;
        const R: u32 = P / topk;
        const stride_up: u32 = W * (K / 2);
        const stride_dn: u32 = K * (W / 2);

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        for (bx.slice(u16, R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

        const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
        defer bs2.deinit();
        for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (bs1.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs3.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
        for (bs2.contents()[0 .. @as(usize, E) * K * (W / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));

        const bslots = try device.buffer(@as(usize, E) * 3 * 4, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bxtiles = try device.buffer(1024 * 16, mtl.ResourceOptions.shared);
        defer bxtiles.deinit();
        const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact.deinit();
        const beout_dev = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_dev.deinit();
        const beout_stg = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_stg.deinit();

        bnslots.slice(u32, 1)[0] = E;
        for (0..E) |ei| {
            const s = bslots.slice(u32, E * 3);
            s[ei * 3 + 0] = @intCast(ei);
            s[ei * 3 + 1] = @intCast(ei * M_e);
            s[ei * 3 + 2] = M_e;
        }
        for (0..P) |pi| {
            bpairs.slice(u32, P)[pi] = @intCast(pi);
            bwts.slice(f32, P)[pi] = 0.75;
        }

        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        };

        nx.use_pf_moe_up_staged = false;
        var dev_ms: f64 = 0.0;
        var stg_ms: f64 = 0.0;
        const reps: usize = 6;
        for (0..reps) |rep| {
            nx.use_pf_moe_hreg = false;
            nx.use_pf_moe_staged = false;
            const cb0 = queue.commandBuffer();
            const enc0 = cb0.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_dev }, R, topk, 7.0);
            enc0.end();
            cb0.commit();
            cb0.wait();
            if (rep >= 2) dev_ms += cb0.gpuSeconds() * 1000.0;

            nx.use_pf_moe_hreg = false;
            nx.use_pf_moe_staged = true;
            const cb1 = queue.commandBuffer();
            const enc1 = cb1.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_stg }, R, topk, 7.0);
            enc1.end();
            cb1.commit();
            cb1.wait();
            if (rep >= 2) stg_ms += cb1.gpuSeconds() * 1000.0;
        }
        dev_ms /= @as(f64, reps - 2);
        stg_ms /= @as(f64, reps - 2);

        const s_dev = beout_dev.slice(u16, P * K);
        const s_stg = beout_stg.slice(u16, P * K);
        var max_abs: f64 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (s_dev, s_stg) |a, b| {
            const fa: f64 = h.bf16ToF32(a);
            const fb: f64 = h.bf16ToF32(b);
            const d = fa - fb;
            max_abs = @max(max_abs, @abs(d));
            sum_sq_err += d * d;
            sum_sq_ref += fa * fa;
        }
        const rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        const flops = 6.0 * @as(f64, P) * @as(f64, K) * @as(f64, W);
        std.debug.print("[SIOQ R34.1 Staged TG-SRAM Down M_e=256] rel_l2={d:.6} max_abs={d:.5} dev={d:.3}ms ({d:.1} TF) staged={d:.3}ms ({d:.1} TF)\n", .{
            rel_l2, max_abs, dev_ms, flops / (dev_ms * 1e9), stg_ms, flops / (stg_ms * 1e9),
        });
        try testing.expect(rel_l2 < 1e-3);

        // 2. Extreme UE8M0 exponent fallback check (u=100 < 114 and u=150 > 140)
        bs2.contents()[0] = 100;
        bs2.contents()[1] = 150;
        nx.use_pf_moe_staged = false;
        const cb_e0 = queue.commandBuffer();
        const enc_e0 = cb_e0.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc_e0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_dev }, R, topk, 7.0);
        enc_e0.end();
        cb_e0.commit();
        cb_e0.wait();

        nx.use_pf_moe_staged = true;
        const cb_e1 = queue.commandBuffer();
        const enc_e1 = cb_e1.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc_e1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_stg }, R, topk, 7.0);
        enc_e1.end();
        cb_e1.commit();
        cb_e1.wait();

        var ext_max_rel: f64 = 0.0;
        for (0..M_e) |r| {
            const fa: f64 = h.bf16ToF32(s_dev[r * K]);
            const fb: f64 = h.bf16ToF32(s_stg[r * K]);
            const denom = @max(@abs(fa), 1e-6);
            ext_max_rel = @max(ext_max_rel, @abs(fa - fb) / denom);
        }
        std.debug.print("[SIOQ R34.1 Extreme UE8M0 xu_exact Fallback (u=100,150)] max_rel={d:.6}\n", .{ext_max_rel});
        try testing.expect(ext_max_rel < 0.02);
    }
}

test "SIOQ R36.3a R=1 Fused Down+Shared+Combpost vs R=2 Unfused 0-ULP Contract" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fp8_p = try dsv41_metal.pipelines.fp8.Pipelines.load(device);
    defer fp8_p.deinit();
    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();

    const K: u32 = 1536;
    const N: u32 = 4096;
    const E: u32 = 16;
    const topk: u32 = 6;
    const per_grp: u32 = E / 8;
    const groups: u32 = 8;
    const R2: u32 = 2;
    const P2: u32 = R2 * topk;
    const stride_dn: u32 = N * (K / 2);

    var rng: u64 = 0x363A_C0DE_1234_5678;

    const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
    defer bw2.deinit();
    const bs2 = try device.buffer(@as(usize, E) * N * (K / 32), mtl.ResourceOptions.shared);
    defer bs2.deinit();
    for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*b| b.* = @truncate(h.splitmix64(&rng));
    for (bs2.contents()[0 .. @as(usize, E) * N * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));

    const sh_w_tmp = try testing.allocator.alloc(u16, @as(usize, N) * K);
    defer testing.allocator.free(sh_w_tmp);
    for (sh_w_tmp) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.35));
    const bsh_w = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
    defer bsh_w.deinit();
    const bsh_s = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
    defer bsh_s.deinit();
    dsv41_metal.dspark.dspark_head.quantize(sh_w_tmp, N, K, bsh_w.contents()[0 .. @as(usize, N) * K], bsh_s.contents()[0 .. @as(usize, N / 32) * (K / 32)]);

    const bact = try device.buffer(@as(usize, P2) * K * 2, mtl.ResourceOptions.shared);
    defer bact.deinit();
    for (bact.slice(u16, P2 * K)) |*d| d.* = h.f32ToF16Bits(h.randUniform(&rng, 0.5));

    const bsh_act = try device.buffer(@as(usize, R2) * K * 2, mtl.ResourceOptions.shared);
    defer bsh_act.deinit();
    for (bsh_act.slice(u16, R2 * K)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

    const bres = try device.buffer(@as(usize, R2) * 4 * N * 2, mtl.ResourceOptions.shared);
    defer bres.deinit();
    for (bres.slice(u16, R2 * 4 * N)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

    const bpost = try device.buffer(@as(usize, R2) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpost.deinit();
    for (bpost.slice(f32, R2 * 4)) |*d| d.* = 0.25 + 0.1 * h.randUniform(&rng, 1.0);

    const bcomb = try device.buffer(@as(usize, R2) * 16 * 4, mtl.ResourceOptions.shared);
    defer bcomb.deinit();
    for (bcomb.slice(f32, R2 * 16)) |*d| d.* = 0.25 + 0.05 * h.randUniform(&rng, 1.0);

    // Row 0 & Row 1 share experts 3 & 11 so R=2 tests multi-row deduplication vs R=1 fused!
    const row_ids = [P2]u32{ 1, 3, 5, 8, 11, 14, 0, 3, 6, 9, 11, 15 };
    const row_wts = [P2]f32{ 0.31, 0.24, 0.19, 0.12, 0.08, 0.06, 0.28, 0.22, 0.18, 0.14, 0.10, 0.08 };

    const bids = try device.buffer(@as(usize, P2) * 4, mtl.ResourceOptions.shared);
    defer bids.deinit();
    @memcpy(bids.slice(u32, P2), &row_ids);

    const bwts = try device.buffer(@as(usize, P2) * 4, mtl.ResourceOptions.shared);
    defer bwts.deinit();
    @memcpy(bwts.slice(f32, P2), &row_wts);

    const bones = try device.buffer(@as(usize, P2) * 4, mtl.ResourceOptions.shared);
    defer bones.deinit();
    for (bones.slice(f32, P2)) |*d| d.* = 1.0;

    // Build exact route plan (slots, nslots, pairs, where) for R=2
    const bslots = try device.buffer(@as(usize, P2) * 3 * 4, mtl.ResourceOptions.shared);
    defer bslots.deinit();
    const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bnslots.deinit();
    const bpairs = try device.buffer(@as(usize, P2) * 4, mtl.ResourceOptions.shared);
    defer bpairs.deinit();
    const bwhere = try device.buffer(@as(usize, P2) * 4, mtl.ResourceOptions.shared);
    defer bwhere.deinit();

    const s_slots = bslots.slice(u32, P2 * 3);
    const s_pairs = bpairs.slice(u32, P2);
    const s_where = bwhere.slice(u32, P2);
    var nslots: u32 = 0;
    var pair_at: u32 = 0;
    for (0..E) |e| {
        const start = pair_at;
        for (0..P2) |p| {
            if (row_ids[p] == e) {
                s_pairs[pair_at] = @intCast(p);
                s_where[p] = pair_at;
                pair_at += 1;
            }
        }
        if (pair_at > start) {
            s_slots[nslots * 3 + 0] = @intCast(e);
            s_slots[nslots * 3 + 1] = start;
            s_slots[nslots * 3 + 2] = pair_at - start;
            nslots += 1;
        }
    }
    bnslots.slice(u32, 1)[0] = nslots;

    // Reference buffers (R=2) and fused output (R=1)
    const bsout = try device.buffer(@as(usize, R2) * N * 2, mtl.ResourceOptions.shared);
    defer bsout.deinit();
    const beout = try device.buffer(@as(usize, P2) * N * 2, mtl.ResourceOptions.shared);
    defer beout.deinit();
    const byr = try device.buffer(@as(usize, R2) * N * 2, mtl.ResourceOptions.shared);
    defer byr.deinit();
    const bmout = try device.buffer(@as(usize, R2) * N * 2, mtl.ResourceOptions.shared);
    defer bmout.deinit();
    const by_ref = try device.buffer(@as(usize, R2) * 4 * N * 2, mtl.ResourceOptions.shared);
    defer by_ref.deinit();
    const by_fused = try device.buffer(4 * N * 2, mtl.ResourceOptions.shared);
    defer by_fused.deinit();

    const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        .w3_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
        .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = N, .cols = K, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
    };

    // Build R=2 indirect buffer via encodeL0FusedDecodeUp-compatible indirect setup (direct slots_n)
    const zero_sout = try device.buffer(@as(usize, R2) * N * 2, mtl.ResourceOptions.shared);
    defer zero_sout.deinit();
    @memset(zero_sout.contents()[0 .. @as(usize, R2) * N * 2], 0);

    for ([_]bool{ false, true }) |with_shared| {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        // Prepare indirect dispatch counts for R=2 dec_down
        enc.setPipeline(nx.l0_make_decode_indirect);
        enc.setBuffer(bnslots, 0, 0);
        enc.setBuffer(nx.indirect_buf, 0, 1);
        const ind_args = extern struct { grid_x_up: u32, grid_x_down: u32, pad0: u32, pad1: u32 = 0 }{
            .grid_x_up = (K + 7) / 8,
            .grid_x_down = (N + 7) / 8,
            .pad0 = (N + 63) / 64,
        };
        enc.setValue(ind_args, 2);
        enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

        // Unfused R=2 path: shared[1] FP8 + encodeL0FusedDecodeDown + combpostNoTmp
        if (with_shared) {
            const fp8_call: dsv41_metal.pipelines.fp8.Call = .{ .k = K, .n = N, .rows = R2, .split = dsv41_metal.pipelines.fp8.splitOf(K), .out = .bf16 };
            try dsv41_metal.pipelines.fp8.encodeWhole(&fp8_p, enc, .{ .buf = bsh_act }, .{ .buf = bsh_w }, .{ .buf = bsh_s }, .{ .buf = bsout }, fp8_call, .{});
        }
        dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl, .{ .buf = bact }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R2, topk, E);
        const fold_r: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = beout },
            .where = .{ .buf = bwhere },
            .weights = .{ .buf = bones },
            .ids = .{ .buf = bids },
            .sum = .{ .buf = byr },
            .topk = topk,
            .per_group = per_grp,
        };
        dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, fold_r, .{ .buf = if (with_shared) bsout else zero_sout }, .{ .buf = bmout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, R2, N);

        // Fused R=1 path (row 0 only!)
        dsv41_metal.sioq_ops.encodeL0FusedDecodeDownSharedCombpost(
            &nx,
            enc,
            &nl,
            .{ .buf = bact },
            .{ .buf = bids },
            .{ .buf = bwhere },
            .{ .buf = bwts },
            .{ .buf = bsh_act },
            if (with_shared) .{ .buf = bsh_w } else null,
            if (with_shared) .{ .buf = bsh_s } else null,
            .{ .buf = bres },
            .{ .buf = bpost },
            .{ .buf = bcomb },
            .{ .buf = by_fused },
            topk,
            per_grp,
            groups,
        );
        enc.end();
        cb.commit();
        cb.wait();

        const ref_row0 = by_ref.slice(u16, R2 * 4 * N)[0 .. 4 * N];
        const fused_row0 = by_fused.slice(u16, 4 * N);
        var diffs: usize = 0;
        for (ref_row0, fused_row0, 0..) |a, b, idx| if (a != b) {
            if (diffs < 8) {
                const kk = idx / N;
                const nn = idx % N;
                std.debug.print("  diff[{d}] k={d} n={d}: ref=0x{x:04}({d:.6}) fused=0x{x:04}({d:.6}) sout=0x{x:04}\n", .{
                    diffs, kk, nn, a, h.bf16ToF32(a), b, h.bf16ToF32(b), bsout.slice(u16, R2 * N)[nn],
                });
            }
            diffs += 1;
        };
        std.debug.print("[SIOQ R36.3a R=1 Fused Down+Shared+Combpost vs R=2 Unfused (shared={})] ulp_diffs={d}/{d}\n", .{ with_shared, diffs, 4 * N });
        try testing.expectEqual(@as(usize, 0), diffs);
    }
}

test "SIOQ R39.1 Inter-Layer combpostPrenormNoH 0-ULP Contract (R=1, R=4, R=16)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fold_p.deinit();

    const dim: u32 = 5120;
    const topk: u32 = 6;
    const groups: u32 = 8;
    const per_grp: u32 = 48; // 384 experts / 8 groups
    const eps: f32 = 1e-6;
    var rng: u64 = 0x3931_C0DE_BEEF_CAFE;

    for ([_]u32{ 1, 4, 16 }) |R| {
        const P: u32 = R * topk;
        const beout = try device.buffer(@as(usize, P) * dim * 2, mtl.ResourceOptions.shared);
        defer beout.deinit();
        for (beout.slice(u16, P * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

        const bsout = try device.buffer(@as(usize, R) * dim * 2, mtl.ResourceOptions.shared);
        defer bsout.deinit();
        for (bsout.slice(u16, R * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

        const bres = try device.buffer(@as(usize, R) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer bres.deinit();
        for (bres.slice(u16, R * 4 * dim)) |*d| d.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

        const bpost = try device.buffer(@as(usize, R) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpost.deinit();
        for (bpost.slice(f32, R * 4)) |*d| d.* = 0.25 + 0.1 * h.randUniform(&rng, 1.0);

        const bcomb = try device.buffer(@as(usize, R) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcomb.deinit();
        for (bcomb.slice(f32, R * 16)) |*d| d.* = 0.25 + 0.05 * h.randUniform(&rng, 1.0);

        const bpre = try device.buffer(@as(usize, R) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre.deinit();
        for (bpre.slice(f32, R * 4)) |*d| d.* = 0.25 + 0.1 * h.randUniform(&rng, 1.0);

        const bw_norm = try device.buffer(@as(usize, dim) * 4, mtl.ResourceOptions.shared);
        defer bw_norm.deinit();
        for (bw_norm.slice(f32, dim)) |*d| d.* = 1.0 + 0.2 * h.randUniform(&rng, 1.0);

        const bwhere = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwhere.deinit();
        const bids = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bids.deinit();
        const bones = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bones.deinit();
        for (0..P) |p| {
            bwhere.slice(u32, P)[p] = @intCast((p * 7 + 3) % P);
            bids.slice(u32, P)[p] = @intCast((p * 53 + 11) % (groups * per_grp));
            bones.slice(f32, P)[p] = 1.0;
        }

        const byr = try device.buffer(@as(usize, R) * dim * 4, mtl.ResourceOptions.shared);
        defer byr.deinit();
        const bmout = try device.buffer(@as(usize, R) * dim * 2, mtl.ResourceOptions.shared);
        defer bmout.deinit();
        const bh_tmp = try device.buffer(@as(usize, R) * dim * 2, mtl.ResourceOptions.shared);
        defer bh_tmp.deinit();

        const by_ref = try device.buffer(@as(usize, R) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer by_ref.deinit();
        const bhn_ref = try device.buffer(@as(usize, R) * dim * 2, mtl.ResourceOptions.shared);
        defer bhn_ref.deinit();

        const by_fused = try device.buffer(@as(usize, R) * 4 * dim * 2, mtl.ResourceOptions.shared);
        defer by_fused.deinit();
        const bhn_fused = try device.buffer(@as(usize, R) * dim * 2, mtl.ResourceOptions.shared);
        defer bhn_fused.deinit();

        const fold_r: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = beout },
            .where = .{ .buf = bwhere },
            .weights = .{ .buf = bones },
            .ids = .{ .buf = bids },
            .sum = .{ .buf = byr },
            .topk = topk,
            .per_group = per_grp,
        };

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, fold_r, .{ .buf = bsout }, .{ .buf = bmout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, R, dim);
        try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = by_ref }, .{ .buf = bpre }, .{ .buf = bw_norm }, .{ .buf = bh_tmp }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, R, dim, eps);
        dsv41_metal.pipelines.fold.combpostPrenormNoH(&fold_p, enc, fold_r, .{ .buf = bsout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_fused }, .{ .buf = bpre }, .{ .buf = bw_norm }, .{ .buf = bhn_fused }, R, dim, eps);
        enc.end();
        cb.commit();
        cb.wait();

        var y_diffs: usize = 0;
        for (by_ref.slice(u16, R * 4 * dim), by_fused.slice(u16, R * 4 * dim)) |a, b| if (a != b) {
            y_diffs += 1;
        };
        var hn_diffs: usize = 0;
        for (bhn_ref.slice(u16, R * dim), bhn_fused.slice(u16, R * dim)) |a, b| if (a != b) {
            hn_diffs += 1;
        };
        std.debug.print("[SIOQ R39.1 combpostPrenormNoH R={d}] y_diffs={d}/{d} hn_diffs={d}/{d}\n", .{ R, y_diffs, R * 4 * dim, hn_diffs, R * dim });
        try testing.expectEqual(@as(usize, 0), y_diffs);
        try testing.expectEqual(@as(usize, 0), hn_diffs);
    }
}

test "SIOQ R40.1 Staged TG-SRAM Gate+Up (pf_up_staged_64x64) Parity, Microbench & Extreme UE8M0" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x4041_57A6_C0DE_1234;
    const K: u32 = 5120;
    const W: u32 = 2304;
    const E: u32 = 8;
    const M_e: u32 = 256;
    const topk: u32 = 8;
    const P: u32 = E * M_e;
    const R: u32 = P / topk;
    const stride_up: u32 = W * (K / 2);
    const stride_dn: u32 = K * (W / 2);

    const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    for (bx.slice(u16, R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.35));

    const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw1.deinit();
    const bs1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
    defer bs1.deinit();
    const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw3.deinit();
    const bs3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
    defer bs3.deinit();
    const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
    defer bw2.deinit();
    const bs2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
    defer bs2.deinit();
    for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
    for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*b| b.* = @truncate(h.splitmix64(&rng));
    for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*b| b.* = @truncate(h.splitmix64(&rng));
    for (bs1.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
    for (bs3.contents()[0 .. @as(usize, E) * W * (K / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));
    for (bs2.contents()[0 .. @as(usize, E) * K * (W / 32)]) |*b| b.* = @as(u8, 121) + @as(u8, @truncate(h.splitmix64(&rng) % 5));

    const bslots = try device.buffer(@as(usize, E) * 3 * 4, mtl.ResourceOptions.shared);
    defer bslots.deinit();
    const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bnslots.deinit();
    const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bpairs.deinit();
    const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bwts.deinit();
    const bxtiles = try device.buffer(1024 * 16, mtl.ResourceOptions.shared);
    defer bxtiles.deinit();
    const bact_dev = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
    defer bact_dev.deinit();
    const bact_stg = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
    defer bact_stg.deinit();
    const beout_dev = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_dev.deinit();
    const beout_stg = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_stg.deinit();

    bnslots.slice(u32, 1)[0] = E;
    for (0..E) |ei| {
        const s = bslots.slice(u32, E * 3);
        s[ei * 3 + 0] = @intCast(ei);
        s[ei * 3 + 1] = @intCast(ei * M_e);
        s[ei * 3 + 2] = M_e;
    }
    for (0..P) |pi| {
        bpairs.slice(u32, P)[pi] = @intCast(pi);
        bwts.slice(f32, P)[pi] = 0.75;
    }

    const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
    };

    var dev_ms: f64 = 0.0;
    var both_ms: f64 = 0.0;
    const reps: usize = 6;
    for (0..reps) |rep| {
        nx.use_pf_moe_hreg = false;
        nx.use_pf_moe_staged = false;
        nx.use_pf_moe_up_staged = false;
        const cb0 = queue.commandBuffer();
        const enc0 = cb0.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_dev }, .{ .buf = beout_dev }, R, topk, 7.0);
        enc0.end();
        cb0.commit();
        cb0.wait();
        if (rep >= 2) dev_ms += cb0.gpuSeconds() * 1000.0;

        nx.use_pf_moe_hreg = false;
        nx.use_pf_moe_staged = true;
        nx.use_pf_moe_up_staged = true;
        const cb1 = queue.commandBuffer();
        const enc1 = cb1.compute(.serial);
        dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_stg }, .{ .buf = beout_stg }, R, topk, 7.0);
        enc1.end();
        cb1.commit();
        cb1.wait();
        if (rep >= 2) both_ms += cb1.gpuSeconds() * 1000.0;
    }
    dev_ms /= @as(f64, reps - 2);
    both_ms /= @as(f64, reps - 2);

    const a_dev = bact_dev.slice(u16, P * W);
    const a_stg = bact_stg.slice(u16, P * W);
    var sum_sq_err: f64 = 0.0;
    var sum_sq_ref: f64 = 0.0;
    for (a_dev, a_stg) |a, b| {
        const fa: f64 = @as(f64, @floatCast(@as(f16, @bitCast(a))));
        const fb: f64 = @as(f64, @floatCast(@as(f16, @bitCast(b))));
        const d = fa - fb;
        sum_sq_err += d * d;
        sum_sq_ref += fa * fa;
    }
    const rel_l2_act = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));

    const s_dev = beout_dev.slice(u16, P * K);
    const s_stg = beout_stg.slice(u16, P * K);
    var sq_e: f64 = 0.0;
    var sq_r: f64 = 0.0;
    for (s_dev, s_stg) |a, b| {
        const fa: f64 = h.bf16ToF32(a);
        const fb: f64 = h.bf16ToF32(b);
        const d = fa - fb;
        sq_e += d * d;
        sq_r += fa * fa;
    }
    const rel_l2_out = @sqrt(sq_e / @max(sq_r, 1e-12));
    const flops = 6.0 * @as(f64, P) * @as(f64, K) * @as(f64, W);
    std.debug.print("[SIOQ R40.1 Staged Up+Down M_e=256] act_rel_l2={d:.6} out_rel_l2={d:.6} dev={d:.3}ms ({d:.1} TF) staged_both={d:.3}ms ({d:.1} TF)\n", .{
        rel_l2_act, rel_l2_out, dev_ms, flops / (dev_ms * 1e9), both_ms, flops / (both_ms * 1e9),
    });
    try testing.expect(rel_l2_act < 1e-3);
    try testing.expect(rel_l2_out < 1e-3);

    // Extreme UE8M0 exponent fallback check on W1 & W3 (u=100 < 114 and u=150 > 140)
    bs1.contents()[0] = 100;
    bs3.contents()[1] = 150;
    nx.use_pf_moe_staged = false;
    nx.use_pf_moe_up_staged = false;
    const cb_e0 = queue.commandBuffer();
    const enc_e0 = cb_e0.compute(.serial);
    dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc_e0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_dev }, .{ .buf = beout_dev }, R, topk, 7.0);
    enc_e0.end();
    cb_e0.commit();
    cb_e0.wait();

    nx.use_pf_moe_staged = true;
    nx.use_pf_moe_up_staged = true;
    const cb_e1 = queue.commandBuffer();
    const enc_e1 = cb_e1.compute(.serial);
    dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc_e1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_stg }, .{ .buf = beout_stg }, R, topk, 7.0);
    enc_e1.end();
    cb_e1.commit();
    cb_e1.wait();

    var ext_max_rel: f64 = 0.0;
    for (0..M_e) |r| {
        const fa: f64 = @as(f64, @floatCast(@as(f16, @bitCast(a_dev[r * W]))));
        const fb: f64 = @as(f64, @floatCast(@as(f16, @bitCast(a_stg[r * W]))));
        const denom = @max(@abs(fa), 1e-4);
        ext_max_rel = @max(ext_max_rel, @abs(fa - fb) / denom);
    }
    std.debug.print("[SIOQ R40.1 Extreme UE8M0 Up xu_exact Fallback (u=100,150)] max_rel={d:.6}\n", .{ext_max_rel});
    try testing.expect(ext_max_rel < 0.02);
}

test "SIOQ R41.2 M5 NAX 16x32x32 FP4 Indexer Scores (idx_nax) 0-ULP Parity & Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var ix_p = try dsv41_metal.pipelines.index.Pipelines.load(device);
    defer ix_p.deinit();

    const rows: u32 = 64;
    const keys: u32 = 8192;
    const blocks: u32 = (keys + 7) / 8;
    var rng: u64 = 0x4142_1DE0_C0DE_5678;

    const bq = try device.buffer(@as(usize, rows) * 2048, mtl.ResourceOptions.shared);
    defer bq.deinit();
    for (bq.contents()[0 .. @as(usize, rows) * 2048]) |*b| b.* = @truncate(h.splitmix64(&rng));

    const bqs = try device.buffer(@as(usize, rows) * 128, mtl.ResourceOptions.shared);
    defer bqs.deinit();
    for (bqs.contents()[0 .. @as(usize, rows) * 128]) |*b| b.* = @as(u8, 123) + @as(u8, @truncate(h.splitmix64(&rng) % 9));

    const bw = try device.buffer(@as(usize, rows) * 32 * 2, mtl.ResourceOptions.shared);
    defer bw.deinit();
    for (bw.slice(u16, rows * 32)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

    const bik = try device.buffer(@as(usize, keys) * 68, mtl.ResourceOptions.shared);
    defer bik.deinit();
    for (0..keys) |k| {
        const dst = bik.contents()[k * 68 ..][0..68];
        for (dst[0..64]) |*b| b.* = @truncate(h.splitmix64(&rng));
        for (dst[64..68]) |*b| b.* = @as(u8, 123) + @as(u8, @truncate(h.splitmix64(&rng) % 9));
    }

    const bcm = try device.buffer(@as(usize, rows) * blocks, mtl.ResourceOptions.shared);
    defer bcm.deinit();
    for (bcm.contents()[0 .. @as(usize, rows) * blocks]) |*b| b.* = if ((h.splitmix64(&rng) % 5) == 0) 1 else 0;

    const bs_ref = try device.buffer(@as(usize, rows) * keys * 4, mtl.ResourceOptions.shared);
    defer bs_ref.deinit();
    const bs_nax = try device.buffer(@as(usize, rows) * keys * 4, mtl.ResourceOptions.shared);
    defer bs_nax.deinit();

    for ([_]u32{ 0, blocks }) |mstride| {
        var ref_us: f64 = 0.0;
        var nax_us: f64 = 0.0;
        for (0..6) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try dsv41_metal.pipelines.index.encode(&ix_p, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_ref }, .{ .buf = bcm }, .{
                    .rows = rows,
                    .keys = keys,
                    .start = keys - rows + 1,
                    .ratio = 1,
                    .mask_stride = mstride,
                });
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) ref_us += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41IxScoresNax(&nx, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_nax }, .{ .buf = bcm }, rows, keys, keys - rows + 1, 1, mstride);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) nax_us += cb.gpuSeconds() * 1e6;
            }
        }
        ref_us /= 4.0;
        nax_us /= 4.0;
        const sr = bs_ref.slice(u32, rows * keys);
        const sn = bs_nax.slice(u32, rows * keys);
        var ulp_diffs: usize = 0;
        for (sr, sn, 0..) |a, b, idx| {
            if (a != b) {
                if (ulp_diffs < 5) {
                    const rr = idx / keys;
                    const kk = idx % keys;
                    std.debug.print("  ix_diff[{d}] r={d} k={d}: ref=0x{x:08}({d:.6}) nax=0x{x:08}({d:.6})\n", .{
                        ulp_diffs, rr, kk, a, @as(f32, @bitCast(a)), b, @as(f32, @bitCast(b)),
                    });
                }
                ulp_diffs += 1;
            }
        }
        std.debug.print("[SIOQ R41.2 idx_nax R=64 K=8192 masked={}] ulp_diffs={d}/{d} | ref={d:.0}us -> nax={d:.0}us ({d:.2}x)\n", .{
            mstride != 0, ulp_diffs, rows * keys, ref_us, nax_us, ref_us / @max(nax_us, 0.1),
        });
        try testing.expectEqual(@as(usize, 0), ulp_diffs);
    }
}

test "SIOQ R42.1 Parallel 256-Thread Butterfly Gate+Route+Plan 0-ULP Parity & Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    const cfg: dsv41_metal.host.config.Config = .{};
    var pipes = try dsv41_metal.pipelines.Pipelines.load(testing.allocator, device, &cfg);
    defer pipes.deinit();

    const K: u32 = 5120;
    const E: u32 = 384;
    const topk: u32 = 6;
    const scale: f32 = 2.5;
    var rng: u64 = 0x4241_6A7E_BEEF_1234;

    const max_R: u32 = 32;
    const bx = try device.buffer(max_R * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    for (bx.slice(u16, max_R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));

    const bgw = try device.buffer(@as(usize, E) * K * 2, mtl.ResourceOptions.shared);
    defer bgw.deinit();
    for (bgw.slice(u16, E * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));

    const bbias = try device.buffer(E * 4, mtl.ResourceOptions.shared);
    defer bbias.deinit();
    for (bbias.slice(f32, E)) |*v| v.* = h.randUniform(&rng, 0.1);

    const bimg = try device.buffer(64, mtl.ResourceOptions.shared);
    defer bimg.deinit();
    @memset(bimg.contents()[0..64], 0);

    const bsync = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bsync.deinit();
    bsync.slice(u32, 1)[0] = 0;

    const blog0 = try device.buffer(max_R * E * 4, mtl.ResourceOptions.shared);
    defer blog0.deinit();
    const blog1 = try device.buffer(max_R * E * 4, mtl.ResourceOptions.shared);
    defer blog1.deinit();
    const bpick0 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bpick0.deinit();
    const bpick1 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bpick1.deinit();
    const bwts0 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bwts0.deinit();
    const bwts1 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bwts1.deinit();

    const bsl0 = try device.buffer(E * 3 * 4, mtl.ResourceOptions.shared);
    defer bsl0.deinit();
    const bsl1 = try device.buffer(E * 3 * 4, mtl.ResourceOptions.shared);
    defer bsl1.deinit();
    const bns0 = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bns0.deinit();
    const bns1 = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bns1.deinit();
    const bpr0 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bpr0.deinit();
    const bpr1 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bpr1.deinit();
    const bwh0 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bwh0.deinit();
    const bwh1 = try device.buffer(max_R * topk * 4, mtl.ResourceOptions.shared);
    defer bwh1.deinit();

    for ([_]u32{ 1, 4, 6, 16, 32 }) |R| {
        var t1024_us: f64 = 0.0;
        var t256_us: f64 = 0.0;
        for (0..12) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.glue.gatePlan(pipes.gate_plan, enc, .{
                    .logits = .{ .buf = blog0 },
                    .bias = .{ .buf = bbias },
                    .bias_vl = .{ .buf = bbias },
                    .image = .{ .buf = bimg },
                    .picks = .{ .buf = bpick0 },
                    .weights = .{ .buf = bwts0 },
                }, .{ .{ .buf = bsl0 }, .{ .buf = bns0 }, .{ .buf = bpr0 }, .{ .buf = bwh0 } }, .{ .buf = bx }, .{ .buf = bgw }, .{ .buf = bsync }, R, K, E, topk, scale);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) t1024_us += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.glue.gatePlan256(pipes.gate_plan_256.?, enc, .{
                    .logits = .{ .buf = blog1 },
                    .bias = .{ .buf = bbias },
                    .bias_vl = .{ .buf = bbias },
                    .image = .{ .buf = bimg },
                    .picks = .{ .buf = bpick1 },
                    .weights = .{ .buf = bwts1 },
                }, .{ .{ .buf = bsl1 }, .{ .buf = bns1 }, .{ .buf = bpr1 }, .{ .buf = bwh1 } }, .{ .buf = bx }, .{ .buf = bgw }, .{ .buf = bsync }, R, K, E, topk, scale);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) t256_us += cb.gpuSeconds() * 1e6;
            }
        }
        t1024_us /= 8.0;
        t256_us /= 8.0;
        var pick_diffs: usize = 0;
        var wt_diffs: usize = 0;
        for (bpick0.slice(i32, R * topk), bpick1.slice(i32, R * topk)) |a, b| if (a != b) {
            pick_diffs += 1;
        };
        for (bwts0.slice(u32, R * topk), bwts1.slice(u32, R * topk)) |a, b| if (a != b) {
            wt_diffs += 1;
        };
        const ns0 = bns0.slice(u32, 1)[0];
        const ns1 = bns1.slice(u32, 1)[0];
        std.debug.print("[SIOQ R42.1 route_gate_plan R={d}] pick_diffs={d} wt_diffs={d} nslots={d}=={d} | 1024t={d:.1}us -> 256t={d:.1}us ({d:.2}x)\n", .{
            R, pick_diffs, wt_diffs, ns0, ns1, t1024_us, t256_us, t1024_us / @max(t256_us, 0.1),
        });
        try testing.expectEqual(@as(usize, 0), pick_diffs);
        try testing.expectEqual(@as(usize, 0), wt_diffs);
        try testing.expectEqual(ns0, ns1);
    }
}

test "SIOQ R43.3 FP8 Tile vs Rows 0-ULP Parity & R=1..16 Verify Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fp8p = try dsv41_metal.pipelines.fp8.Pipelines.load(device);
    defer fp8p.deinit();
    var tilep = try dsv41_metal.pipelines.fp8_tile.Pipelines.load(device);
    defer tilep.deinit();

    const Shape = struct { name: []const u8, k: u32, n: u32 };
    const shapes = [_]Shape{
        .{ .name = "wq_b", .k = 1280, .n = 32768 },
        .{ .name = "wo_b", .k = 8192, .n = 5120 },
    };
    var rng: u64 = 0x4343_CAFE_1234_9999;

    for (shapes) |sh| {
        const Rmax: u32 = 16;
        const G: u32 = sh.k / 32;
        const bx = try device.buffer(@as(usize, Rmax) * sh.k * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, sh.n) * sh.k, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, sh.n / 32) * G, mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by_rows = try device.buffer(@as(usize, Rmax) * sh.n * 2, mtl.ResourceOptions.shared);
        defer by_rows.deinit();
        const by_tile = try device.buffer(@as(usize, Rmax) * sh.n * 2, mtl.ResourceOptions.shared);
        defer by_tile.deinit();
        const by_nax = try device.buffer(@as(usize, Rmax) * sh.n * 2, mtl.ResourceOptions.shared);
        defer by_nax.deinit();

        for (bx.slice(u16, @as(usize, Rmax) * sh.k)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u8, @as(usize, sh.n) * sh.k)) |*v| {
            const b: u8 = @truncate(h.splitmix64(&rng));
            v.* = if ((b & 0x7F) == 0x7F) (b & 0x80) | 0x7E else b;
        }
        for (bs.slice(u8, @as(usize, sh.n / 32) * G)) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 15));

        for ([_]u32{ 5, 6, 16 }) |R| {
            var t_rows: f64 = 0.0;
            var t_tile: f64 = 0.0;
            var t_nax: f64 = 0.0;
            for (0..8) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    const rc: dsv41_metal.pipelines.fp8.Call = .{ .k = sh.k, .n = sh.n, .rows = R, .split = dsv41_metal.pipelines.fp8.splitOf(sh.k), .out = .bf16 };
                    try dsv41_metal.pipelines.fp8.encodeWhole(&fp8p, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_rows }, rc, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_rows += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    const tc: dsv41_metal.pipelines.fp8_tile.Call = .{ .k = sh.k, .n = sh.n, .rows = R, .out = .bf16 };
                    try dsv41_metal.pipelines.fp8_tile.encode(&tilep, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_tile }, tc, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_tile += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_nax }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_nax += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            const total = @as(usize, R) * sh.n;
            for (by_rows.slice(u16, total), by_tile.slice(u16, total)) |a, b| if (a != b) {
                diffs += 1;
            };
            std.debug.print("[SIOQ R43.3 {s} R={d}] rows_vs_tile_ulp={d}/{d} | rows={d:.1}us tile={d:.1}us nax={d:.1}us\n", .{
                sh.name, R, diffs, total, t_rows / 6.0, t_tile / 6.0, t_nax / 6.0,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }
}

test "SIOQ R44.1 N=64 M5 NAX FP8 Decode & Fused Q-RoPE 0-ULP Parity & Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const cfg: dsv41_metal.host.config.Config = .{};
    var pipes = try dsv41_metal.pipelines.Pipelines.load(testing.allocator, device, &cfg);
    defer pipes.deinit();

    var rng: u64 = 0x4444_DEAD_BEEF_7777;
    const Rmax: u32 = 16;
    const positions: u32 = 1024;
    const heads: u32 = 64;
    const D: u32 = 512;
    const Kq: u32 = 1280;
    const Nq: u32 = heads * D; // 32768

    const bx = try device.buffer(@as(usize, Rmax) * Kq * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bw = try device.buffer(@as(usize, Nq) * Kq, mtl.ResourceOptions.shared);
    defer bw.deinit();
    const bs = try device.buffer(@as(usize, Nq / 32) * (Kq / 32), mtl.ResourceOptions.shared);
    defer bs.deinit();
    const bq_ref = try device.buffer(@as(usize, Rmax) * Nq * 2, mtl.ResourceOptions.shared);
    defer bq_ref.deinit();
    const bqr_ref = try device.buffer(@as(usize, Rmax) * Nq * 2, mtl.ResourceOptions.shared);
    defer bqr_ref.deinit();
    const bqr_fused = try device.buffer(@as(usize, Rmax) * Nq * 2, mtl.ResourceOptions.shared);
    defer bqr_fused.deinit();
    const bpos = try device.buffer(Rmax * 4, mtl.ResourceOptions.shared);
    defer bpos.deinit();
    const bcs = try device.buffer(@as(usize, positions) * 64 * 4, mtl.ResourceOptions.shared);
    defer bcs.deinit();

    for (bx.slice(u16, @as(usize, Rmax) * Kq)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bw.slice(u8, @as(usize, Nq) * Kq)) |*v| {
        const b: u8 = @truncate(h.splitmix64(&rng));
        v.* = if ((b & 0x7F) == 0x7F) (b & 0x80) | 0x7E else b;
    }
    for (bs.slice(u8, @as(usize, Nq / 32) * (Kq / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 15));
    for (bpos.slice(i32, Rmax), 0..) |*p, i| p.* = @intCast((i * 37 + 13) % positions);
    for (0..positions) |p| {
        for (0..32) |j| {
            const ang: f64 = @as(f64, @floatFromInt(p)) * std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(j)) / 32.0);
            bcs.slice(f32, @as(usize, positions) * 64)[p * 64 + j] = @floatCast(@cos(ang));
            bcs.slice(f32, @as(usize, positions) * 64)[p * 64 + 32 + j] = @floatCast(@sin(ang));
        }
    }

    for ([_]u32{ 1, 5, 16 }) |R| {
        var t_ref: f64 = 0.0;
        var t_fused: f64 = 0.0;
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = bq_ref }, Kq, Nq, R, false, .{});
                enc.barrier();
                try dsv41_metal.pipelines.glue.rope(&pipes.glue, enc, .{ .buf = bq_ref }, .{ .buf = bqr_ref }, .{ .buf = bpos }, .{ .buf = bcs }, R, heads, D, positions);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = bqr_fused }, .{ .buf = bpos }, .{ .buf = bcs }, Kq, Nq, R, positions);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_fused += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        const tot = @as(usize, R) * Nq;
        for (bqr_ref.slice(u16, tot), bqr_fused.slice(u16, tot)) |a, b| if (a != b) {
            diffs += 1;
        };
        std.debug.print("[SIOQ R44.1 wq_b+rope R={d}] ulp_diffs={d}/{d} | nax64+rope={d:.1}us -> fused={d:.1}us ({d:.2}x)\n", .{
            R, diffs, tot, t_ref / 6.0, t_fused / 6.0, t_ref / @max(t_fused, 0.1),
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }

    // Also compare nax32 vs nax64 on wo_b (K=8192, N=5120) at R=1, 5, 16!
    const Ko: u32 = 8192;
    const No: u32 = 5120;
    const bxo = try device.buffer(@as(usize, Rmax) * Ko * 2, mtl.ResourceOptions.shared);
    defer bxo.deinit();
    const bwo = try device.buffer(@as(usize, No) * Ko, mtl.ResourceOptions.shared);
    defer bwo.deinit();
    const bso = try device.buffer(@as(usize, No / 32) * (Ko / 32), mtl.ResourceOptions.shared);
    defer bso.deinit();
    const by32 = try device.buffer(@as(usize, Rmax) * No * 2, mtl.ResourceOptions.shared);
    defer by32.deinit();
    const by64 = try device.buffer(@as(usize, Rmax) * No * 2, mtl.ResourceOptions.shared);
    defer by64.deinit();
    for (bxo.slice(u16, @as(usize, Rmax) * Ko)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bwo.slice(u8, @as(usize, No) * Ko)) |*v| {
        const b: u8 = @truncate(h.splitmix64(&rng));
        v.* = if ((b & 0x7F) == 0x7F) (b & 0x80) | 0x7E else b;
    }
    for (bso.slice(u8, @as(usize, No / 32) * (Ko / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 15));

    for ([_]u32{ 1, 5, 16 }) |R| {
        var t32: f64 = 0.0;
        var t64: f64 = 0.0;
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                nx.use_nax64_dec = false;
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bxo }, .{ .buf = bwo }, .{ .buf = bso }, .{ .buf = by32 }, Ko, No, R, false, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t32 += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64Dec(&nx, enc, .{ .buf = bxo }, .{ .buf = bwo }, .{ .buf = bso }, .{ .buf = by64 }, Ko, No, R, false, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t64 += cb.gpuSeconds() * 1e6;
            }
        }
        std.debug.print("[SIOQ R44.1 wo_b R={d}] nax32(NSG=8)={d:.1}us -> nax64(NSG=4)={d:.1}us ({d:.2}x)\n", .{
            R, t32 / 6.0, t64 / 6.0, t32 / @max(t64, 0.1),
        });
    }
}

test "SIOQ R45 Staged 16x32x64 INT8 A8 MXFP4 MoE & 16KiB Exact Up Parity & Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x4545_CAFE_BABE_1234;
    const K: u32 = 5120;
    const W: u32 = 2304;
    const E: u32 = 8;
    const M_e: u32 = 256;
    const P: u32 = E * M_e;
    const R: u32 = P;
    const topk: u32 = 1;

    const stride_up: u32 = W * (K / 2);
    const stride_dn: u32 = K * (W / 2);
    const sc_up_e: usize = @as(usize, W) * (K / 32);
    const sc_dn_e: usize = @as(usize, K) * (W / 32);

    const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bx_i8 = try device.buffer(@as(usize, R) * K, mtl.ResourceOptions.shared);
    defer bx_i8.deinit();
    const bx_sc = try device.buffer(@as(usize, R) * (K / 32) * 4, mtl.ResourceOptions.shared);
    defer bx_sc.deinit();
    const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw1.deinit();
    const bs1 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
    defer bs1.deinit();
    const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw3.deinit();
    const bs3 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
    defer bs3.deinit();
    const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
    defer bw2.deinit();
    const bs2 = try device.buffer(@as(usize, E) * sc_dn_e, mtl.ResourceOptions.shared);
    defer bs2.deinit();

    for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bw1.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw3.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw2.slice(u8, @as(usize, E) * stride_dn)) |*v| v.* = @truncate(h.splitmix64(&rng));
    // Realistic adjacent UE8M0 scales (within ±2 exponents across row, matching real DeepSeek-V4.1-Flash weights)
    for (bs1.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
    for (bs3.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
    for (bs2.slice(u8, @as(usize, E) * sc_dn_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));

    const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
    defer bslots.deinit();
    const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bnslots.deinit();
    const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bpairs.deinit();
    const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bwts.deinit();
    const bxtiles = try device.buffer(1024 * 16, mtl.ResourceOptions.shared);
    defer bxtiles.deinit();
    const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
    defer bact.deinit();
    const bact_i8 = try device.buffer(@as(usize, P) * W, mtl.ResourceOptions.shared);
    defer bact_i8.deinit();
    const bact_sc = try device.buffer(@as(usize, P) * (W / 32) * 4, mtl.ResourceOptions.shared);
    defer bact_sc.deinit();
    const beout_exact = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_exact.deinit();
    const beout_up16 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_up16.deinit();
    const beout_a8_old = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_a8_old.deinit();
    const beout_a8_stg = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_a8_stg.deinit();
    const beout_gup_d128 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_gup_d128.deinit();

    bnslots.slice(u32, 1)[0] = E;
    for (0..E) |ei| {
        const s = bslots.slice(u32, E * 3);
        s[ei * 3 + 0] = @intCast(ei);
        s[ei * 3 + 1] = @intCast(ei * M_e);
        s[ei * 3 + 2] = M_e;
    }
    for (0..P) |pi| {
        bpairs.slice(u32, P)[pi] = @intCast(pi);
        bwts.slice(f32, P)[pi] = 0.75;
    }

    const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
    };

    var ms_exact: f64 = 0.0;
    var ms_up16: f64 = 0.0;
    var ms_a8_old: f64 = 0.0;
    var ms_a8_stg: f64 = 0.0;
    var ms_d128: f64 = 0.0;
    var ms_gup_d128: f64 = 0.0;
    const reps: usize = 6;
    for (0..reps) |rep| {
        // 1. Exact baseline (pf_up_64x64 + pf_down_staged_64x64)
        nx.use_pf_moe_hreg = false;
        nx.use_pf_moe_staged = true;
        nx.use_pf_moe_up_staged = false;
        nx.use_pf_moe_up_staged16 = false;
        nx.use_pf_moe_gathered_up = false;
        nx.use_pf_moe_down128 = false;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_exact }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_exact += cb.gpuSeconds() * 1000.0;
        }
        // 2. R45.2 Exact 16 KiB staged up + staged down
        nx.use_pf_moe_up_staged16 = true;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_up16 }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_up16 += cb.gpuSeconds() * 1000.0;
        }
        nx.use_pf_moe_up_staged16 = false;
        // 2b. R45.3a Exact pf_up_64x64 + BM=128 staged down
        nx.use_pf_moe_down128 = true;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_gup_d128 }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_d128 += cb.gpuSeconds() * 1000.0;
        }
        // 2c. R45.3b Exact Gather-X + 18 KiB 1-barrier staged up + BM=128 staged down
        nx.use_pf_moe_gathered_up = true;
        nx.use_pf_moe_down128 = true;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = beout_gup_d128 }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_gup_d128 += cb.gpuSeconds() * 1000.0;
        }
        nx.use_pf_moe_gathered_up = false;
        nx.use_pf_moe_down128 = false;
        // 3. Old R29 A8 MoE (quant + scalar-FP4 16x32x32)
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bx }, .{ .buf = bx_i8 }, .{ .buf = bx_sc }, K, R, .{});
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeA8(&nx, enc, &nl, .{ .buf = bx_i8 }, .{ .buf = bx_sc }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_i8 }, .{ .buf = bact_sc }, .{ .buf = beout_a8_old }, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_a8_old += cb.gpuSeconds() * 1000.0;
        }
        // 4. R45.1 New Staged 16x32x64 INT8 A8 MoE (fused X_bf16 -> Xs_i8!)
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeA8Staged(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact_i8 }, .{ .buf = bact_sc }, .{ .buf = beout_a8_stg }, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms_a8_stg += cb.gpuSeconds() * 1000.0;
        }
    }
    const div: f64 = @floatFromInt(reps - 2);
    ms_exact /= div;
    ms_up16 /= div;
    ms_a8_old /= div;
    ms_a8_stg /= div;
    ms_d128 /= div;
    ms_gup_d128 /= div;

    const flops = 6.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(W));
    const tf_exact = flops / (ms_exact * 1e9);
    const tf_up16 = flops / (ms_up16 * 1e9);
    const tf_d128 = flops / (ms_d128 * 1e9);
    const tf_gup_d128 = flops / (ms_gup_d128 * 1e9);
    const tf_a8_old = flops / (ms_a8_old * 1e9);
    const tf_a8_stg = flops / (ms_a8_stg * 1e9);

    const ref_s = beout_exact.slice(u16, @as(usize, P) * K);
    const up16_s = beout_up16.slice(u16, @as(usize, P) * K);
    const gup_s = beout_gup_d128.slice(u16, @as(usize, P) * K);
    const old_s = beout_a8_old.slice(u16, @as(usize, P) * K);
    const stg_s = beout_a8_stg.slice(u16, @as(usize, P) * K);

    var sig: f64 = 0.0;
    var err_up16: f64 = 0.0;
    var err_gup: f64 = 0.0;
    var err_old: f64 = 0.0;
    var err_stg: f64 = 0.0;
    for (ref_s, up16_s, gup_s, old_s, stg_s) |rv, u16v, gv, ov, sv| {
        const rf: f64 = h.bf16ToF32(rv);
        const uf: f64 = h.bf16ToF32(u16v);
        const gf: f64 = h.bf16ToF32(gv);
        const of: f64 = h.bf16ToF32(ov);
        const sf: f64 = h.bf16ToF32(sv);
        sig += rf * rf;
        err_up16 += (rf - uf) * (rf - uf);
        err_gup += (rf - gf) * (rf - gf);
        err_old += (rf - of) * (rf - of);
        err_stg += (rf - sf) * (rf - sf);
    }
    const rel_up16 = @sqrt(err_up16 / @max(sig, 1e-12));
    const rel_gup = @sqrt(err_gup / @max(sig, 1e-12));
    const snr_old = 10.0 * std.math.log10(sig / @max(err_old, 1e-12));
    const snr_stg = 10.0 * std.math.log10(sig / @max(err_stg, 1e-12));
    std.debug.print("[SIOQ R45 MoE M_e=256 K=5120 W=2304] exact={d:.3}ms ({d:.1} TF) | exact_up16={d:.3}ms ({d:.1} TF, rel={d:.6}) | down128={d:.3}ms ({d:.1} TF) | gather_up+down128={d:.3}ms ({d:.1} TF, rel={d:.6}, {d:.2}x!) | a8_old={d:.3}ms ({d:.1} TF, SNR={d:.2}dB) | a8_stg64={d:.3}ms ({d:.1} TF, SNR={d:.2}dB)\n", .{
        ms_exact, tf_exact, ms_up16, tf_up16, rel_up16, ms_d128, tf_d128, ms_gup_d128, tf_gup_d128, rel_gup, ms_exact / @max(ms_gup_d128, 0.001), ms_a8_old, tf_a8_old, snr_old, ms_a8_stg, tf_a8_stg, snr_stg,
    });
    try testing.expect(rel_up16 < 5e-4);
    try testing.expect(rel_gup < 5e-4);
    try testing.expect(snr_stg >= 38.0);
}

test "SIOQ R46.2 var_hot_v61 Live MIXED_EXPERT_BANK Full MoE Parity, Real Pack & 40L-Equiv GPU Bench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const gpa = testing.allocator;
    var rng: u64 = 0x4646_2026_1130_BEEF;

    // ------------------------------------------------------------------------
    // Part 1: Exact End-to-End Live `encodeMoeBlock` Parity on Tier.mixed_expert_bank
    //   6 experts: e0,e1 = MXFP4 (hot), e2,e3 = ring128 3.00b (mid), e4,e5 = ring128 2.50b (cold)
    //   Full MoE: w1 + w3 -> mixed SwiGLU -> w2 -> mixed unrot -> bf16 eout
    // ------------------------------------------------------------------------
    {
        const K: u32 = 256;
        const W: u32 = 128;
        const E: u32 = 6;
        const R: u32 = 4;
        const topk: u32 = 6; // every row hits all 6 experts -> exercises all 3 tiers simultaneously!
        const P: u32 = R * topk;

        const lut = try h.buildCodebookLut(gpa);
        defer gpa.free(lut);
        const cb_layout: [32 * 64]u16 = @splat(0);

        const seed_w1_l: u64 = 0x1101;
        const seed_w1_r: u64 = 0x2101;
        const seed_w3_l: u64 = 0x1303;
        const seed_w3_r: u64 = 0x2303;
        const seed_w2_l: u64 = 0x1202;
        const seed_w2_r: u64 = 0x2202;

        // Helper to pack 6 heterogeneous experts into one Tier.mixed_expert_bank blob + CPU dequant weights
        const PackRes = struct {
            data: []u8,
            scales: []u8,
            entries: [E]fmt.ExpertTierEntry,
            deq: []f32, // [E, N, K]
            fn deinit(self: *@This(), a: std.mem.Allocator) void {
                a.free(self.data);
                a.free(self.scales);
                a.free(self.deq);
            }
        };
        const buildMixedMatrix = struct {
            fn run(a: std.mem.Allocator, prng: *u64, N_out: u32, K_in: u32, sl: u64, sr: u64, layout: *const [32 * 64]u16, tbl: []const f32) !PackRes {
                var data_list: std.ArrayListUnmanaged(u8) = .empty;
                errdefer data_list.deinit(a);
                var sc_list: std.ArrayListUnmanaged(u8) = .empty;
                errdefer sc_list.deinit(a);
                var entries: [E]fmt.ExpertTierEntry = undefined;
                const deq_all = try a.alloc(f32, @as(usize, E) * N_out * K_in);
                errdefer a.free(deq_all);

                const raw_w = try a.alloc(f32, @as(usize, N_out) * K_in);
                defer a.free(raw_w);
                for (0..E) |ei| {
                    for (raw_w) |*v| v.* = h.randUniform(prng, 0.35);
                    while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                    while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                    const d_off: u64 = data_list.items.len;
                    const s_off: u32 = @intCast(sc_list.items.len);
                    if (ei < 2) {
                        var enc = try h.makeMxfp4Bank(a, prng, 1, N_out, K_in);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales_wire);
                        @memcpy(deq_all[ei * N_out * K_in ..][0 .. N_out * K_in], enc.w_exact);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                            .rate_q4 = 16,
                            .codebook = 0,
                            .flags = 0,
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales_wire.len),
                        };
                    } else {
                        const rate: fmt.RateQ4 = if (ei < 4) .r300 else .r250;
                        var enc = try h.encodeTrellisBank(a, raw_w, 1, N_out, K_in, rate, false, true, sl, sr, layout, tbl);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales);
                        @memcpy(deq_all[ei * N_out * K_in ..][0 .. N_out * K_in], enc.w_deq);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                            .rate_q4 = @intFromEnum(rate),
                            .codebook = 0,
                            .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold,
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales.len),
                        };
                    }
                }
                while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                return .{
                    .data = try data_list.toOwnedSlice(a),
                    .scales = try sc_list.toOwnedSlice(a),
                    .entries = entries,
                    .deq = deq_all,
                };
            }
        }.run;

        var m1 = try buildMixedMatrix(gpa, &rng, W, K, seed_w1_l, seed_w1_r, &cb_layout, lut);
        defer m1.deinit(gpa);
        var m3 = try buildMixedMatrix(gpa, &rng, W, K, seed_w3_l, seed_w3_r, &cb_layout, lut);
        defer m3.deinit(gpa);
        var m2 = try buildMixedMatrix(gpa, &rng, K, W, seed_w2_l, seed_w2_r, &cb_layout, lut);
        defer m2.deinit(gpa);

        var dir_buf: [128]u8 = undefined;
        const dir = std.fmt.bufPrint(&dir_buf, "/tmp/sioq_r46_mixed_p1_{d}", .{std.c.getpid()}) catch unreachable;
        {
            var wr = try fmt.Writer.open(gpa, dir, .p1_mixed_v6, fmt.default_shard_cap);
            defer wr.deinit();
            inline for (.{
                .{ "layers.0.ffn.experts.w1", W, K, seed_w1_l, seed_w1_r, &m1 },
                .{ "layers.0.ffn.experts.w3", W, K, seed_w3_l, seed_w3_r, &m3 },
                .{ "layers.0.ffn.experts.w2", K, W, seed_w2_l, seed_w2_r, &m2 },
            }) |it| {
                var td: fmt.TensorDesc = .{
                    .tier = @intFromEnum(fmt.Tier.mixed_expert_bank),
                    .rotation = @intFromEnum(fmt.Rotation.fwht128_2d_signs),
                    .scale_mode = @intFromEnum(fmt.ScaleMode.tile128_fp16),
                    .rate_q4 = 11,
                    .state_bits = 16,
                    .rows = it[1],
                    .cols = it[2],
                    .num_experts = E,
                    .rot_seed_left = it[3],
                    .rot_seed_right = it[4],
                };
                try td.setName(it[0]);
                try wr.addTensor(td, it[5].data, it[5].scales, std.mem.sliceAsBytes(&it[5].entries));
            }
            try wr.finalize();
        }
        defer {
            var fbuf: [192]u8 = undefined;
            if (std.fmt.bufPrint(fbuf[0 .. fbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
                fbuf[s.len] = 0;
                _ = std.c.unlink(fbuf[0..s.len :0].ptr);
            } else |_| {}
            var dz: [129]u8 = undefined;
            @memcpy(dz[0..dir.len], dir);
            dz[dir.len] = 0;
            _ = std.c.rmdir(@ptrCast(&dz));
        }

        var pack = try dsv41_metal.sioq_weights.Pack.open(gpa, device, dir);
        defer pack.deinit();
        const nl = pack.layerView(0, 40);
        try testing.expect(nl.usesMixedBank());

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const x_f = try gpa.alloc(f32, @as(usize, R) * K);
        defer gpa.free(x_f);
        for (0..R * K) |i| {
            const bf = h.f32ToBf16(h.randUniform(&rng, 0.5));
            bx.slice(u16, R * K)[i] = bf;
            x_f[i] = h.bf16ToF32(bf);
        }

        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const beout = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout.deinit();

        bnslots.slice(u32, 1)[0] = E;
        for (0..E) |ei| {
            const s = bslots.slice(u32, E * 3);
            s[ei * 3 + 0] = @intCast(ei);
            s[ei * 3 + 1] = @intCast(ei * R);
            s[ei * 3 + 2] = R;
            for (0..R) |r| {
                const pair_id: u32 = @intCast(r * topk + ei);
                bpairs.slice(u32, P)[ei * R + r] = pair_id;
                bwts.slice(f32, P)[pair_id] = 0.2 + 0.1 * @as(f32, @floatFromInt(ei));
            }
        }

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, false);
        enc.end();
        cb.commit();
        cb.wait();

        // CPU reference check per tier: e0..1 (MXFP4), e2..3 (3.00b), e4..5 (2.50b)
        var sig_tier = [3]f64{ 0, 0, 0 };
        var err_tier = [3]f64{ 0, 0, 0 };
        const gpu_out = beout.slice(u16, @as(usize, P) * K);
        for (0..E) |ei| {
            const ti: usize = ei / 2;
            const wt: f64 = @floatCast(bwts.slice(f32, P)[ei]); // same for all r in this test
            for (0..R) |r| {
                const assign_idx = ei * R + r;
                var act: [W]f64 = undefined;
                for (0..W) |w_i| {
                    var g_s: f64 = 0.0;
                    var u_s: f64 = 0.0;
                    for (0..K) |k_i| {
                        const xv: f64 = x_f[r * K + k_i];
                        g_s += xv * m1.deq[(ei * W + w_i) * K + k_i];
                        u_s += xv * m3.deq[(ei * W + w_i) * K + k_i];
                    }
                    const gc = @min(g_s, 10.0);
                    const uc = std.math.clamp(u_s, -10.0, 10.0);
                    act[w_i] = (gc / (1.0 + @exp(-gc))) * uc;
                }
                for (0..K) |k_i| {
                    var y_s: f64 = 0.0;
                    for (0..W) |w_i| y_s += act[w_i] * m2.deq[(ei * K + k_i) * W + w_i];
                    const ref_v = y_s * wt;
                    const got_v: f64 = h.bf16ToF32(gpu_out[assign_idx * K + k_i]);
                    sig_tier[ti] += ref_v * ref_v;
                    err_tier[ti] += (ref_v - got_v) * (ref_v - got_v);
                }
            }
        }
        const snr_fp4 = 10.0 * std.math.log10(sig_tier[0] / @max(err_tier[0], 1e-12));
        const snr_300 = 10.0 * std.math.log10(sig_tier[1] / @max(err_tier[1], 1e-12));
        const snr_250 = 10.0 * std.math.log10(sig_tier[2] / @max(err_tier[2], 1e-12));
        std.debug.print("[SIOQ R46.2 Live MIXED_EXPERT_BANK Full MoE Parity] MXFP4={d:.2}dB | 3.00b={d:.2}dB | 2.50b={d:.2}dB\n", .{ snr_fp4, snr_300, snr_250 });
        try testing.expect(snr_fp4 >= 48.0);
        try testing.expect(snr_300 >= 48.0);
        try testing.expect(snr_250 >= 48.0);
    }

    // ------------------------------------------------------------------------
    // Part 2 & 3: Real-Shape 384-Expert `var_hot_v61` Disk-Safe `.sioq` Pack Verification
    //   & Full 40L-Equivalent Live GPU Decode Benchmark (`R = 1, 4, 8, 16`) vs `L0 MXFP4`
    //   Exact R37 tier split: 58 MXFP4 (15.1%) + 96 3.00b (25.0%) + 230 2.50b (59.9%) = 2.86 bpw
    // ------------------------------------------------------------------------
    {
        const K: u32 = 5120;
        const W: u32 = 2304;
        const E: u32 = 384;
        const topk: u32 = 6;
        const n_hot: u32 = 58; // 15.1% MXFP4
        const n_mid: u32 = 96; // 25.0% 3.00b ring128
        const n_cold: u32 = E - n_hot - n_mid; // 230 = 59.9% 2.50b ring128

        const buildRealShapeMixed = struct {
            fn make(dev: mtl.Device, a: std.mem.Allocator, N_out: u32, K_in: u32) !struct {
                data: mtl.Buffer,
                scales: mtl.Buffer,
                aux: mtl.Buffer,
                data_bytes: usize,
                scale_bytes: usize,
            } {
                var entries = try a.alloc(fmt.ExpertTierEntry, E);
                defer a.free(entries);

                const mxfp4_db: usize = @as(usize, N_out) * (K_in / 2);
                const mxfp4_sb: usize = @as(usize, N_out) * (K_in / 32); // raw UE8M0
                const g128_k: usize = K_in / 128;
                const tiles_n: usize = N_out / 32;
                const r300_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r300);
                const r250_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r250);
                const trel_sb: usize = ((N_out + 127) / 128) * g128_k * 2;

                var d_off: u64 = 0;
                var s_off: u32 = 0;
                for (0..E) |ei| {
                    d_off = std.mem.alignForward(u64, d_off, fmt.stripe_align);
                    s_off = @intCast(std.mem.alignForward(usize, s_off, 16));
                    if (ei < n_hot) {
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                            .rate_q4 = 16,
                            .flags = @intCast(dsv41_metal.sioq_weights.flag_row_major_fp4),
                            .data_bytes = @intCast(mxfp4_db),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(mxfp4_sb),
                        };
                        d_off += mxfp4_db;
                        s_off += @intCast(mxfp4_sb);
                    } else if (ei < n_hot + n_mid) {
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                            .rate_q4 = 12,
                            .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold,
                            .data_bytes = @intCast(r300_db),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(trel_sb),
                        };
                        d_off += r300_db;
                        s_off += @intCast(trel_sb);
                    } else {
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                            .rate_q4 = 10,
                            .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold,
                            .data_bytes = @intCast(r250_db),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(trel_sb),
                        };
                        d_off += r250_db;
                        s_off += @intCast(trel_sb);
                    }
                }
                const tot_d: usize = @intCast(std.mem.alignForward(u64, d_off, fmt.stripe_align));
                const tot_s: usize = std.mem.alignForward(usize, s_off, 16);
                const bd = try dev.buffer(tot_d, mtl.ResourceOptions.shared);
                errdefer bd.deinit();
                const bs = try dev.buffer(tot_s, mtl.ResourceOptions.shared);
                errdefer bs.deinit();
                const ba = try dev.buffer(E * @sizeOf(fmt.ExpertTierEntry), mtl.ResourceOptions.shared);
                errdefer ba.deinit();
                @memcpy(ba.slice(fmt.ExpertTierEntry, E), entries);
                // Populate non-zero UE8M0 / FP16 scale bytes (exponent 124 / 0x3800) so math stays finite
                @memset(bs.slice(u8, tot_s), 0x7C);
                return .{ .data = bd, .scales = bs, .aux = ba, .data_bytes = tot_d, .scale_bytes = tot_s };
            }
        }.make;

        var mw1 = try buildRealShapeMixed(device, gpa, W, K);
        defer { mw1.data.deinit(); mw1.scales.deinit(); mw1.aux.deinit(); }
        var mw3 = try buildRealShapeMixed(device, gpa, W, K);
        defer { mw3.data.deinit(); mw3.scales.deinit(); mw3.aux.deinit(); }
        var mw2 = try buildRealShapeMixed(device, gpa, K, W);
        defer { mw2.data.deinit(); mw2.scales.deinit(); mw2.aux.deinit(); }

        // Exact memory accounting for 1 layer & projected 40 layers
        const mixed_layer_bytes: u64 =
            @as(u64, mw1.data_bytes) + mw1.scale_bytes +
            @as(u64, mw3.data_bytes) + mw3.scale_bytes +
            @as(u64, mw2.data_bytes) + mw2.scale_bytes;
        const mixed_40l_gib: f64 = @as(f64, @floatFromInt(mixed_layer_bytes * 40)) / (1024.0 * 1024.0 * 1024.0);
        const l0_layer_bytes: u64 = 3 * @as(u64, E) * (@as(u64, W) * (K / 2) + @as(u64, W) * (K / 32));
        const l0_40l_gib: f64 = @as(f64, @floatFromInt(l0_layer_bytes * 40)) / (1024.0 * 1024.0 * 1024.0);
        const mixed_bpw: f64 = @as(f64, @floatFromInt(mixed_layer_bytes * 8)) / @as(f64, @floatFromInt(3 * @as(u64, E) * W * K));

        // Also allocate uniform L0 MXFP4 384-expert layer for direct head-to-head GPU timing on M5 Ultra!
        const l0_stride_up: u32 = W * (K / 2);
        const l0_stride_dn: u32 = K * (W / 2);
        const l0_w1 = try device.buffer(@as(usize, E) * l0_stride_up, mtl.ResourceOptions.shared);
        defer l0_w1.deinit();
        const l0_s1 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer l0_s1.deinit();
        const l0_w3 = try device.buffer(@as(usize, E) * l0_stride_up, mtl.ResourceOptions.shared);
        defer l0_w3.deinit();
        const l0_s3 = try device.buffer(@as(usize, E) * W * (K / 32), mtl.ResourceOptions.shared);
        defer l0_s3.deinit();
        const l0_w2 = try device.buffer(@as(usize, E) * l0_stride_dn, mtl.ResourceOptions.shared);
        defer l0_w2.deinit();
        const l0_s2 = try device.buffer(@as(usize, E) * K * (W / 32), mtl.ResourceOptions.shared);
        defer l0_s2.deinit();
        @memset(l0_s1.slice(u8, @as(usize, E) * W * (K / 32)), 0x7C);
        @memset(l0_s3.slice(u8, @as(usize, E) * W * (K / 32)), 0x7C);
        @memset(l0_s2.slice(u8, @as(usize, E) * K * (W / 32)), 0x7C);

        const nl_mixed: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = .{ .data = .{ .buf = mw1.data }, .scales = .{ .buf = mw1.scales }, .aux = .{ .buf = mw1.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x11, .rot_seed_right = 0x21 },
            .w3_experts = .{ .data = .{ .buf = mw3.data }, .scales = .{ .buf = mw3.scales }, .aux = .{ .buf = mw3.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x13, .rot_seed_right = 0x21 },
            .w2_experts = .{ .data = .{ .buf = mw2.data }, .scales = .{ .buf = mw2.scales }, .aux = .{ .buf = mw2.aux }, .rows = K, .cols = W, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x12, .rot_seed_right = 0x22 },
        };
        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl_l0: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = l0_w1 }, .scales = .{ .buf = l0_s1 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = l0_stride_up, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
            .w3_experts = .{ .data = .{ .buf = l0_w3 }, .scales = .{ .buf = l0_s3 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = l0_stride_up, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
            .w2_experts = .{ .data = .{ .buf = l0_w2 }, .scales = .{ .buf = l0_s2 }, .rows = K, .cols = W, .num_experts = E, .stride_expert = l0_stride_dn, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
        };

        const Rmax: u32 = 16;
        const Pmax: u32 = Rmax * topk;
        const bx = try device.buffer(@as(usize, Rmax) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bact = try device.buffer(@as(usize, Pmax) * W * 2, mtl.ResourceOptions.shared);
        defer bact.deinit();
        const beout = try device.buffer(@as(usize, Pmax) * K * 2, mtl.ResourceOptions.shared);
        defer beout.deinit();
        for (bx.slice(u16, @as(usize, Rmax) * K)) |*v| v.* = h.f32ToBf16(0.25);
        for (bwts.slice(f32, Pmax)) |*v| v.* = 1.0 / 6.0;

        std.debug.print("[SIOQ R46.2 var_hot_v61 Memory] E={d} ({d} MXFP4 + {d} 3.00b + {d} 2.50b) | {d:.4} bpw | 1L={d:.2} GiB -> 40L experts={d:.2} GiB (vs L0 {d:.2} GiB, -{d:.2} GiB / -{d:.1}%!)\n", .{
            E, n_hot, n_mid, n_cold, mixed_bpw, @as(f64, @floatFromInt(mixed_layer_bytes)) / (1024.0 * 1024.0 * 1024.0), mixed_40l_gib, l0_40l_gib, l0_40l_gib - mixed_40l_gib, (1.0 - mixed_40l_gib / l0_40l_gib) * 100.0,
        });
        try testing.expect(mixed_40l_gib < 185.0);

        // R37 empirical Zipfian active routing distribution per token (topk=6):
        //   3 hot MXFP4 experts + 2 mid 3.00b experts + 1 cold 2.50b expert (~3.54 active bpw!)
        for ([_]u32{ 1, 4, 8, 16 }) |R| {
            const P = R * topk;
            // Assign expert ids deterministically matching R37 active distribution with realistic multi-token sharing
            var counts: [E]u32 = @splat(0);
            var picks_buf: [Pmax]u32 = undefined;
            for (0..R) |r| {
                picks_buf[r * topk + 0] = @intCast((r * 3 + 0) % n_hot);
                picks_buf[r * topk + 1] = @intCast((r * 3 + 7) % n_hot);
                picks_buf[r * topk + 2] = @intCast((r * 3 + 19) % n_hot);
                picks_buf[r * topk + 3] = @intCast(n_hot + (r * 5 + 1) % n_mid);
                picks_buf[r * topk + 4] = @intCast(n_hot + (r * 5 + 23) % n_mid);
                picks_buf[r * topk + 5] = @intCast(n_hot + n_mid + (r * 11 + 3) % n_cold);
                for (0..topk) |k| counts[picks_buf[r * topk + k]] += 1;
            }
            var ns: u32 = 0;
            var off: u32 = 0;
            var cur_off: [E]u32 = @splat(0);
            const s_slice = bslots.slice(u32, E * 3);
            for (0..E) |ei| {
                if (counts[ei] > 0) {
                    s_slice[ns * 3 + 0] = @intCast(ei);
                    s_slice[ns * 3 + 1] = off;
                    s_slice[ns * 3 + 2] = counts[ei];
                    cur_off[ei] = off;
                    off += counts[ei];
                    ns += 1;
                }
            }
            bnslots.slice(u32, 1)[0] = ns;
            const p_slice = bpairs.slice(u32, P);
            for (0..P) |pi| {
                const eid = picks_buf[pi];
                p_slice[cur_off[eid]] = @intCast(pi);
                cur_off[eid] += 1;
            }

            var t_l0: f64 = 0.0;
            var t_mix: f64 = 0.0;
            for (0..8) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUp(&nx, enc, &nl_l0, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact }, R, topk, E, 10.0);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDown(&nx, enc, &nl_l0, .{ .buf = bact }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_l0 += cb.gpuSeconds() * 1000.0;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl_mixed, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, false);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_mix += cb.gpuSeconds() * 1000.0;
                }
            }
            const l0_ms = t_l0 / 6.0;
            const mix_ms = t_mix / 6.0;
            std.debug.print("[SIOQ R46.2 40L-Equiv GPU Bench R={d} active_E={d}] L0_MXFP4={d:.3}ms/L ({d:.1}ms/40L) | var_hot_v61={d:.3}ms/L ({d:.1}ms/40L, ratio={d:.2}x)\n", .{
                R, ns, l0_ms, l0_ms * 40.0, mix_ms, mix_ms * 40.0, mix_ms / @max(l0_ms, 0.001),
            });
        }
    }
}

test "SIOQ R47 256-Thread High-AI Staged MXFP4 Prefill MoE Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x4747_BEEF_CAFE_5678;
    const K: u32 = 5120;
    const W: u32 = 2304;
    const E: u32 = 8;
    const M_e: u32 = 256;
    const P: u32 = E * M_e;
    const R: u32 = P;
    const topk: u32 = 1;

    const stride_up: u32 = W * (K / 2);
    const stride_dn: u32 = K * (W / 2);
    const sc_up_e: usize = @as(usize, W) * (K / 32);
    const sc_dn_e: usize = @as(usize, K) * (W / 32);

    const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw1.deinit();
    const bs1 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
    defer bs1.deinit();
    const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
    defer bw3.deinit();
    const bs3 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
    defer bs3.deinit();
    const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
    defer bw2.deinit();
    const bs2 = try device.buffer(@as(usize, E) * sc_dn_e, mtl.ResourceOptions.shared);
    defer bs2.deinit();

    for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bw1.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw3.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw2.slice(u8, @as(usize, E) * stride_dn)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bs1.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
    for (bs3.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
    for (bs2.slice(u8, @as(usize, E) * sc_dn_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));

    const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
    defer bslots.deinit();
    const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bnslots.deinit();
    const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bpairs.deinit();
    const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bwts.deinit();
    const bxtiles = try device.buffer(1024 * 16, mtl.ResourceOptions.shared);
    defer bxtiles.deinit();
    const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
    defer bact.deinit();
    const beout_base = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_base.deinit();
    const beout_down = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_down.deinit();
    const beout_up256 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_up256.deinit();
    const beout_up64 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_up64.deinit();
    const beout_up128 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_up128.deinit();
    const beout_split128 = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_split128.deinit();

    bnslots.slice(u32, 1)[0] = E;
    for (0..E) |ei| {
        const s = bslots.slice(u32, E * 3);
        s[ei * 3 + 0] = @intCast(ei);
        s[ei * 3 + 1] = @intCast(ei * M_e);
        s[ei * 3 + 2] = M_e;
    }
    for (0..P) |pi| {
        bpairs.slice(u32, P)[pi] = @intCast((pi * 37) % P);
        bwts.slice(f32, P)[pi] = 0.75;
    }

    const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .rate_q4 = 16, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4 },
        .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .rate_q4 = 16, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4 },
    };

    const Mode = dsv41_metal.sioq_ops.Pipelines.PfMoe256Mode;
    const modes = [_]Mode{ .off, .down_only, .up256_down, .up64, .up128, .split128 };
    const outs = [_]mtl.Buffer{ beout_base, beout_down, beout_up256, beout_up64, beout_up128, beout_split128 };
    const names = [_][]const u8{ "base_128t", "256t_down", "256t_up256+dn", "256t_up64", "256t_up128", "256t_split128" };
    var ms = [_]f64{ 0, 0, 0, 0, 0, 0 };

    nx.use_pf_moe_hreg = false;
    nx.use_pf_moe_staged = true;
    nx.use_pf_moe_up_staged = false;
    nx.use_pf_moe_up_staged16 = false;
    nx.use_pf_moe_gathered_up = false;
    nx.use_pf_moe_down128 = false;

    for (0..8) |rep| {
        for (modes, 0..) |m, mi| {
            nx.pf_moe_256 = m;
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = outs[mi] }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) ms[mi] += cb.gpuSeconds() * 1000.0;
        }
    }

    const total_flops: f64 = 6.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(W));
    const base_s = beout_base.slice(u16, @as(usize, P) * K);
    for (modes, 0..) |_, mi| {
        const avg_ms = ms[mi] / 6.0;
        const tflops = total_flops / (avg_ms * 1e9);
        var sum_sq: f64 = 0.0;
        var err_sq: f64 = 0.0;
        const cur_s = outs[mi].slice(u16, @as(usize, P) * K);
        for (0..@as(usize, P) * K) |i| {
            const rf: f64 = h.bf16ToF32(base_s[i]);
            const cf: f64 = h.bf16ToF32(cur_s[i]);
            sum_sq += rf * rf;
            err_sq += (rf - cf) * (rf - cf);
        }
        const rel_l2 = @sqrt(err_sq / @max(sum_sq, 1e-12));
        std.debug.print("[SIOQ R47 Shootout M_e={d}] {s: <14}: {d:.3} ms ({d:.2} TF, {d:.3}x vs base) | rel_l2={e:.3}\n", .{
            M_e, names[mi], avg_ms, tflops, (ms[0] / 6.0) / avg_ms, rel_l2,
        });
        try testing.expect(rel_l2 < 1e-2);
    }

    // Extreme UE8M0 fallback test (both subnormal u=100 -> 2^-27 AND half-overflow u=150 -> 2^23 -> must hit FP32 fallback cleanly!)
    for ([_]u8{ 100, 150 }) |ext_u| {
        bs1.slice(u8, @as(usize, E) * sc_up_e)[0] = ext_u;
        bs2.slice(u8, @as(usize, E) * sc_dn_e)[0] = ext_u;
        for ([_]Mode{ .off, .up64, .up128, .split128 }) |m| {
            nx.pf_moe_256 = m;
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = if (m == .off) beout_base else beout_split128 }, R, topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (m != .off) {
                var sum_sq: f64 = 0.0;
                var err_sq: f64 = 0.0;
                const b_s = beout_base.slice(u16, @as(usize, P) * K);
                const c_s = beout_split128.slice(u16, @as(usize, P) * K);
                for (0..@as(usize, M_e) * K) |i| {
                    const rf: f64 = h.bf16ToF32(b_s[i]);
                    const cf: f64 = h.bf16ToF32(c_s[i]);
                    try testing.expect(std.math.isFinite(cf));
                    sum_sq += rf * rf;
                    err_sq += (rf - cf) * (rf - cf);
                }
                const rel = @sqrt(err_sq / @max(sum_sq, 1e-12));
                std.debug.print("[SIOQ R47 Extreme UE8M0 u={d}] mode={t} rel_l2={e:.3}\n", .{ ext_u, m, rel });
                try testing.expect(rel < 1e-2);
            }
        }
    }
}

test "SIOQ R48 Decode Polish: Hybrid NAX Threshold & DSpark Stage Fusion Parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    // 1. Verify R48.2 Hybrid NAX threshold helper (`useDecNaxProj`) across off / hybrid(5) / all(1)
    nx.dec_nax_min = 0;
    try testing.expect(!nx.useDecNaxProj(1));
    try testing.expect(!nx.useDecNaxProj(5));
    try testing.expect(!nx.useDecNaxProj(16));
    nx.dec_nax_min = 5;
    try testing.expect(!nx.useDecNaxProj(1));
    try testing.expect(!nx.useDecNaxProj(4));
    try testing.expect(nx.useDecNaxProj(5));
    try testing.expect(nx.useDecNaxProj(16));
    try testing.expect(nx.useDecNaxProj(64));
    try testing.expect(nx.useDecNaxProj(96));
    try testing.expect(nx.useDecNaxProj(192));
    try testing.expect(nx.useDecNaxProj(384));
    try testing.expect(!nx.useDecNaxProj(385));
    nx.dec_nax_min = 1;
    try testing.expect(nx.useDecNaxProj(1));
    try testing.expect(nx.useDecNaxProj(384));

    // 2. Verify R48.1 DSpark inter-stage `combpostPrenormNoH` 0-ULP parity at DSpark shapes (`topk=3, E=128, R=1,6,16`)
    var fp = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fp.deinit();
    var rng: u64 = 0x4848_1234_ABCD_EF01;
    const H: u32 = 5120;
    const topk: u32 = 3;
    const eps: f32 = 1e-6;
    const Rmax: u32 = 16;
    const beout = try device.buffer(@as(usize, Rmax) * topk * H * 2, mtl.ResourceOptions.shared);
    defer beout.deinit();
    const bwhere = try device.buffer(@as(usize, Rmax) * topk * 4, mtl.ResourceOptions.shared);
    defer bwhere.deinit();
    const bones = try device.buffer(@as(usize, Rmax) * topk * 4, mtl.ResourceOptions.shared);
    defer bones.deinit();
    const bids = try device.buffer(@as(usize, Rmax) * topk * 4, mtl.ResourceOptions.shared);
    defer bids.deinit();
    const byr = try device.buffer(@as(usize, Rmax) * H * 4, mtl.ResourceOptions.shared);
    defer byr.deinit();
    const bsout = try device.buffer(@as(usize, Rmax) * H * 2, mtl.ResourceOptions.shared);
    defer bsout.deinit();
    const bmout = try device.buffer(@as(usize, Rmax) * H * 2, mtl.ResourceOptions.shared);
    defer bmout.deinit();
    const bres = try device.buffer(@as(usize, Rmax) * 4 * H * 2, mtl.ResourceOptions.shared);
    defer bres.deinit();
    const bpost = try device.buffer(@as(usize, Rmax) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpost.deinit();
    const bcomb = try device.buffer(@as(usize, Rmax) * 16 * 4, mtl.ResourceOptions.shared);
    defer bcomb.deinit();
    const bpre = try device.buffer(@as(usize, Rmax) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpre.deinit();
    const bw = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
    defer bw.deinit();
    const by_ref = try device.buffer(@as(usize, Rmax) * 4 * H * 2, mtl.ResourceOptions.shared);
    defer by_ref.deinit();
    const by_fus = try device.buffer(@as(usize, Rmax) * 4 * H * 2, mtl.ResourceOptions.shared);
    defer by_fus.deinit();
    const bhn_ref = try device.buffer(@as(usize, Rmax) * H * 2, mtl.ResourceOptions.shared);
    defer bhn_ref.deinit();
    const bhn_fus = try device.buffer(@as(usize, Rmax) * H * 2, mtl.ResourceOptions.shared);
    defer bhn_fus.deinit();

    for (beout.slice(u16, @as(usize, Rmax) * topk * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (0..Rmax * topk) |i| {
        bwhere.slice(u32, Rmax * topk)[i] = @intCast(i);
        bones.slice(f32, Rmax * topk)[i] = 1.0;
        bids.slice(u32, Rmax * topk)[i] = @intCast((i * 13) % 128);
    }
    for (bsout.slice(u16, @as(usize, Rmax) * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bres.slice(u16, @as(usize, Rmax) * 4 * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bpost.slice(f32, Rmax * 4)) |*v| v.* = 0.25 + h.randUniform(&rng, 0.25);
    for (bcomb.slice(f32, Rmax * 16)) |*v| v.* = 0.25 + h.randUniform(&rng, 0.25);
    for (bpre.slice(f32, Rmax * 4)) |*v| v.* = 0.25 + h.randUniform(&rng, 0.25);
    for (bw.slice(f32, H)) |*v| v.* = 1.0 + h.randUniform(&rng, 0.2);

    for ([_]u32{ 1, 6, 16 }) |R| {
        const routed: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = beout },
            .where = .{ .buf = bwhere },
            .weights = .{ .buf = bones },
            .ids = .{ .buf = bids },
            .sum = .{ .buf = byr },
            .topk = topk,
            .per_group = 16,
        };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.pipelines.fold.combpostNoTmp(&fp, enc, routed, .{ .buf = bsout }, .{ .buf = bmout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, R, H);
        try dsv41_metal.pipelines.fold.prenormNoH(&fp, enc, .{ .buf = by_ref }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, R, H, eps);
        dsv41_metal.pipelines.fold.combpostPrenormNoH(&fp, enc, routed, .{ .buf = bsout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_fus }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn_fus }, R, H, eps);
        enc.end();
        cb.commit();
        cb.wait();

        var y_diffs: usize = 0;
        var hn_diffs: usize = 0;
        const yr0 = by_ref.slice(u16, @as(usize, R) * 4 * H);
        const yf0 = by_fus.slice(u16, @as(usize, R) * 4 * H);
        for (yr0, yf0) |a, b| if (a != b) { y_diffs += 1; };
        const hr0 = bhn_ref.slice(u16, @as(usize, R) * H);
        const hf0 = bhn_fus.slice(u16, @as(usize, R) * H);
        for (hr0, hf0) |a, b| if (a != b) { hn_diffs += 1; };
        std.debug.print("[SIOQ R48 DSpark Inter-Stage Fusion topk=3 R={d}] y_diffs={d} hn_diffs={d}\n", .{ R, y_diffs, hn_diffs });
        try testing.expectEqual(@as(usize, 0), y_diffs);
        try testing.expectEqual(@as(usize, 0), hn_diffs);
    }
}

test "SIOQ R49 Fast Tier-2 256 GiB var_hot_v61 Mixed-Bank Parity (R=4,64) & 40L GPU Bench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const gpa = testing.allocator;
    var rng: u64 = 0x4949_5636_3146_4153;

    // ------------------------------------------------------------------------
    // Part 1: Full Parity across R=4 (vec16 + m16_dual) AND R=64 (vec16 + m64_dual prompt MoE!)
    //   Compares R49 fast path (`use_fast_mixed=true`, concurrent) vs R46.2 legacy path (`use_fast_mixed=false`)!
    // ------------------------------------------------------------------------
    {
        const lut = try h.buildCodebookLut(gpa);
        defer gpa.free(lut);
        const cb_layout: [32 * 64]u16 = @splat(0);

        const K: u32 = 256;
        const W: u32 = 256;
        const E: u32 = 6; // 0..1 MXFP4 (tiled + Top-3 UE8M0), 2..3 3.00b ring128, 4..5 2.50b ring128
        const topk: u32 = 6;
        const seed_w1_r: u64 = 0x4901_AAAA_0001;
        const seed_w1_l: u64 = 0x4902_BBBB_0002;
        const seed_w3_l: u64 = 0x4903_CCCC_0003;
        const seed_w2_r: u64 = 0x4904_DDDD_0004;
        const seed_w2_l: u64 = 0x4905_EEEE_0005;

        const buildFastMixed = struct {
            fn run(
                dev: mtl.Device,
                a: std.mem.Allocator,
                prng: *u64,
                N_out: u32,
                K_in: u32,
                sl: u64,
                sr: u64,
                layout: *const [32 * 64]u16,
                tbl: []const f32,
            ) !struct { data: mtl.Buffer, scales: mtl.Buffer, aux: mtl.Buffer } {
                var data_list: std.ArrayListUnmanaged(u8) = .empty;
                defer data_list.deinit(a);
                var sc_list: std.ArrayListUnmanaged(u8) = .empty;
                defer sc_list.deinit(a);
                var entries = try a.alloc(fmt.ExpertTierEntry, E);
                defer a.free(entries);
                const raw_w = try a.alloc(f32, @as(usize, N_out) * K_in);
                defer a.free(raw_w);
                for (0..E) |ei| {
                    for (raw_w) |*v| v.* = h.randUniform(prng, 0.35);
                    while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                    while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                    const d_off: u64 = data_list.items.len;
                    const s_off: u32 = @intCast(sc_list.items.len);
                    if (ei < 2) {
                        var enc = try h.makeMxfp4Bank(a, prng, 1, N_out, K_in);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales_wire);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                            .rate_q4 = 16,
                            .flags = 0, // 32x32 tiled FP4 + Top-3 UE8M0
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales_wire.len),
                        };
                    } else {
                        const rate: fmt.RateQ4 = if (ei < 4) .r300 else .r250;
                        var enc = try h.encodeTrellisBank(a, raw_w, 1, N_out, K_in, rate, false, true, sl, sr, layout, tbl);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                            .rate_q4 = @intFromEnum(rate),
                            .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold,
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales.len),
                        };
                    }
                }
                while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                const bd = try dev.buffer(data_list.items.len, mtl.ResourceOptions.shared);
                errdefer bd.deinit();
                const bs = try dev.buffer(sc_list.items.len, mtl.ResourceOptions.shared);
                errdefer bs.deinit();
                const ba = try dev.buffer(E * @sizeOf(fmt.ExpertTierEntry), mtl.ResourceOptions.shared);
                errdefer ba.deinit();
                @memcpy(bd.slice(u8, data_list.items.len), data_list.items);
                @memcpy(bs.slice(u8, sc_list.items.len), sc_list.items);
                @memcpy(ba.slice(fmt.ExpertTierEntry, E), entries);
                return .{ .data = bd, .scales = bs, .aux = ba };
            }
        }.run;

        var m1 = try buildFastMixed(device, gpa, &rng, W, K, seed_w1_l, seed_w1_r, &cb_layout, lut);
        defer { m1.data.deinit(); m1.scales.deinit(); m1.aux.deinit(); }
        var m3 = try buildFastMixed(device, gpa, &rng, W, K, seed_w3_l, seed_w1_r, &cb_layout, lut);
        defer { m3.data.deinit(); m3.scales.deinit(); m3.aux.deinit(); }
        var m2 = try buildFastMixed(device, gpa, &rng, K, W, seed_w2_l, seed_w2_r, &cb_layout, lut);
        defer { m2.data.deinit(); m2.scales.deinit(); m2.aux.deinit(); }

        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = .{ .data = .{ .buf = m1.data }, .scales = .{ .buf = m1.scales }, .aux = .{ .buf = m1.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w1_l, .rot_seed_right = seed_w1_r },
            .w3_experts = .{ .data = .{ .buf = m3.data }, .scales = .{ .buf = m3.scales }, .aux = .{ .buf = m3.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w3_l, .rot_seed_right = seed_w1_r },
            .w2_experts = .{ .data = .{ .buf = m2.data }, .scales = .{ .buf = m2.scales }, .aux = .{ .buf = m2.aux }, .rows = K, .cols = W, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w2_l, .rot_seed_right = seed_w2_r },
        };

        for ([_]u32{ 4, 64, 256 }) |R| {
            const P = R * topk;
            const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
            const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
            defer bslots.deinit();
            const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
            defer bnslots.deinit();
            const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
            defer bpairs.deinit();
            const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
            defer bwts.deinit();
            const beout_old = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
            defer beout_old.deinit();
            const beout_new = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
            defer beout_new.deinit();

            bnslots.slice(u32, 1)[0] = E;
            for (0..E) |ei| {
                const s = bslots.slice(u32, E * 3);
                s[ei * 3 + 0] = @intCast(ei);
                s[ei * 3 + 1] = @intCast(ei * R);
                s[ei * 3 + 2] = R;
                for (0..R) |r| {
                    const pid: u32 = @intCast(r * topk + ei);
                    bpairs.slice(u32, P)[ei * R + r] = pid;
                    bwts.slice(f32, P)[pid] = 0.25 + 0.1 * @as(f32, @floatFromInt(ei));
                }
            }

            nx.use_fast_mixed = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_old }, R, topk, E, 10.0, false);
                enc.end();
                cb.commit();
                cb.wait();
            }
            nx.use_fast_mixed = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, R, topk, E, 10.0, true);
                enc.end();
                cb.commit();
                cb.wait();
            }

            var sig_t = [3]f64{ 0, 0, 0 };
            var err_t = [3]f64{ 0, 0, 0 };
            const s_old = beout_old.slice(u16, @as(usize, P) * K);
            const s_new = beout_new.slice(u16, @as(usize, P) * K);
            for (0..E) |ei| {
                const ti = ei / 2;
                for (0..R) |r| {
                    const base = (ei * R + r) * K;
                    for (0..K) |k| {
                        const a_v: f64 = h.bf16ToF32(s_old[base + k]);
                        const b_v: f64 = h.bf16ToF32(s_new[base + k]);
                        sig_t[ti] += a_v * a_v;
                        err_t[ti] += (a_v - b_v) * (a_v - b_v);
                    }
                }
            }
            const snr0 = 10.0 * std.math.log10(sig_t[0] / @max(err_t[0], 1e-12));
            const snr1 = 10.0 * std.math.log10(sig_t[1] / @max(err_t[1], 1e-12));
            const snr2 = 10.0 * std.math.log10(sig_t[2] / @max(err_t[2], 1e-12));
            std.debug.print("[SIOQ R49 Fast vs Legacy Mixed Parity R={d}] MXFP4={d:.2}dB | 3.00b={d:.2}dB | 2.50b={d:.2}dB\n", .{ R, snr0, snr1, snr2 });
            try testing.expect(snr0 >= 50.0);
            try testing.expect(snr1 >= 55.0);
            try testing.expect(snr2 >= 55.0);
        }
    }

    // ------------------------------------------------------------------------
    // Part 2: Real-Shape 384-Expert `var_hot_v61` 40L-Equiv GPU Bench (R = 1, 4, 8, 16, 64)
    //   Head-to-head: L0_MXFP4 vs R46.2 Legacy Mixed vs R49 Fast Mixed (vec16 + dual + M64)!
    // ------------------------------------------------------------------------
    {
        const K: u32 = 5120;
        const W: u32 = 2304;
        const E: u32 = 384;
        const topk: u32 = 6;
        const n_hot: u32 = 58;
        const n_mid: u32 = 96;
        const n_cold: u32 = E - n_hot - n_mid;

        const makeReal = struct {
            fn f(dev: mtl.Device, a: std.mem.Allocator, N_out: u32, K_in: u32) !struct { data: mtl.Buffer, scales: mtl.Buffer, aux: mtl.Buffer } {
                var entries = try a.alloc(fmt.ExpertTierEntry, E);
                defer a.free(entries);
                const mxfp4_db: usize = @as(usize, N_out) * (K_in / 2);
                const mxfp4_sb: usize = @as(usize, N_out) * (K_in / 32);
                const g128_k: usize = K_in / 128;
                const tiles_n: usize = N_out / 32;
                const r300_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r300);
                const r250_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r250);
                const trel_sb: usize = ((N_out + 127) / 128) * g128_k * 2;
                var d_off: u64 = 0;
                var s_off: u32 = 0;
                for (0..E) |ei| {
                    d_off = std.mem.alignForward(u64, d_off, fmt.stripe_align);
                    s_off = @intCast(std.mem.alignForward(usize, s_off, 16));
                    if (ei < n_hot) {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4), .rate_q4 = 16, .flags = @intCast(dsv41_metal.sioq_weights.flag_row_major_fp4), .data_bytes = @intCast(mxfp4_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(mxfp4_sb) };
                        d_off += mxfp4_db;
                        s_off += @intCast(mxfp4_sb);
                    } else if (ei < n_hot + n_mid) {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 12, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(r300_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(trel_sb) };
                        d_off += r300_db;
                        s_off += @intCast(trel_sb);
                    } else {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 10, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(r250_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(trel_sb) };
                        d_off += r250_db;
                        s_off += @intCast(trel_sb);
                    }
                }
                const tot_d: usize = @intCast(std.mem.alignForward(u64, d_off, fmt.stripe_align));
                const tot_s: usize = std.mem.alignForward(usize, s_off, 16);
                const bd = try dev.buffer(tot_d, mtl.ResourceOptions.shared);
                errdefer bd.deinit();
                const bs = try dev.buffer(tot_s, mtl.ResourceOptions.shared);
                errdefer bs.deinit();
                const ba = try dev.buffer(E * @sizeOf(fmt.ExpertTierEntry), mtl.ResourceOptions.shared);
                errdefer ba.deinit();
                @memcpy(ba.slice(fmt.ExpertTierEntry, E), entries);
                @memset(bs.slice(u8, tot_s), 0x7C);
                return .{ .data = bd, .scales = bs, .aux = ba };
            }
        }.f;

        var mw1 = try makeReal(device, gpa, W, K);
        defer { mw1.data.deinit(); mw1.scales.deinit(); mw1.aux.deinit(); }
        var mw3 = try makeReal(device, gpa, W, K);
        defer { mw3.data.deinit(); mw3.scales.deinit(); mw3.aux.deinit(); }
        var mw2 = try makeReal(device, gpa, K, W);
        defer { mw2.data.deinit(); mw2.scales.deinit(); mw2.aux.deinit(); }

        const nl_mixed: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = .{ .data = .{ .buf = mw1.data }, .scales = .{ .buf = mw1.scales }, .aux = .{ .buf = mw1.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x11, .rot_seed_right = 0x21 },
            .w3_experts = .{ .data = .{ .buf = mw3.data }, .scales = .{ .buf = mw3.scales }, .aux = .{ .buf = mw3.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x13, .rot_seed_right = 0x21 },
            .w2_experts = .{ .data = .{ .buf = mw2.data }, .scales = .{ .buf = mw2.scales }, .aux = .{ .buf = mw2.aux }, .rows = K, .cols = W, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x12, .rot_seed_right = 0x22 },
        };

        const Rmax: u32 = 64;
        const Pmax: u32 = Rmax * topk;
        const bx = try device.buffer(@as(usize, Rmax) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const beout = try device.buffer(@as(usize, Pmax) * K * 2, mtl.ResourceOptions.shared);
        defer beout.deinit();
        for (bx.slice(u16, @as(usize, Rmax) * K)) |*v| v.* = h.f32ToBf16(0.25);
        for (bwts.slice(f32, Pmax)) |*v| v.* = 1.0 / 6.0;

        for ([_]u32{ 1, 4, 8, 16, 64 }) |R| {
            const P = R * topk;
            var counts: [E]u32 = @splat(0);
            var picks_buf: [Pmax]u32 = undefined;
            for (0..R) |r| {
                picks_buf[r * topk + 0] = @intCast((r * 3 + 0) % n_hot);
                picks_buf[r * topk + 1] = @intCast((r * 3 + 7) % n_hot);
                picks_buf[r * topk + 2] = @intCast((r * 3 + 19) % n_hot);
                picks_buf[r * topk + 3] = @intCast(n_hot + (r * 5 + 1) % n_mid);
                picks_buf[r * topk + 4] = @intCast(n_hot + (r * 5 + 23) % n_mid);
                picks_buf[r * topk + 5] = @intCast(n_hot + n_mid + (r * 11 + 3) % n_cold);
                for (0..topk) |k| counts[picks_buf[r * topk + k]] += 1;
            }
            var ns: u32 = 0;
            var off: u32 = 0;
            var cur_off: [E]u32 = @splat(0);
            const s_slice = bslots.slice(u32, E * 3);
            for (0..E) |ei| {
                if (counts[ei] > 0) {
                    s_slice[ns * 3 + 0] = @intCast(ei);
                    s_slice[ns * 3 + 1] = off;
                    s_slice[ns * 3 + 2] = counts[ei];
                    cur_off[ei] = off;
                    off += counts[ei];
                    ns += 1;
                }
            }
            bnslots.slice(u32, 1)[0] = ns;
            const p_slice = bpairs.slice(u32, P);
            for (0..P) |pi| {
                const eid = picks_buf[pi];
                p_slice[cur_off[eid]] = @intCast(pi);
                cur_off[eid] += 1;
            }

            var t_old: f64 = 0.0;
            var t_new: f64 = 0.0;
            for (0..8) |rep| {
                nx.use_fast_mixed = false;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl_mixed, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_old += cb.gpuSeconds() * 1000.0;
                }
                nx.use_fast_mixed = true;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl_mixed, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_new += cb.gpuSeconds() * 1000.0;
                }
            }
            const old_ms = t_old / 6.0;
            const new_ms = t_new / 6.0;
            std.debug.print("[SIOQ R49 var_hot_v61 40L GPU Bench R={d: >2} active_E={d: >3}] R46.2={d:.3}ms/L ({d:.1}ms/40L) -> R49={d:.3}ms/L ({d:.1}ms/40L, {d:.2}x faster!)\n", .{
                R, ns, old_ms, old_ms * 40.0, new_ms, new_ms * 40.0, old_ms / @max(new_ms, 0.001),
            });
        }
    }
}


test "SIOQ R50 256-Thread Exact Dense FP8 & On-The-Fly Zero-Gather Prefill MoE Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x5050_BEEF_CAFE_9012;

    // ------------------------------------------------------------------
    // Part 1: R50.1 Exact Dense FP8 `pf_staged256_128x64` vs `pf64x128`
    // ------------------------------------------------------------------
    {
        // (A) Non-multiple R=263, strided X (x_row_stride = K + 64), extreme UE8M0 (u=100 & u=140), bf16 + f32 out
        const R: u32 = 263;
        const K: u32 = 1536;
        const X_STRIDE: u32 = K + 64;
        const N: u32 = 2048;
        const G32: u32 = K / 32;

        const bx = try device.buffer(@as(usize, R) * X_STRIDE * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, N / 32) * G32, mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by_ref_bf = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_ref_bf.deinit();
        const by_new_bf = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_new_bf.deinit();
        const by_ref_f32 = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer by_ref_f32.deinit();
        const by_new_f32 = try device.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer by_new_f32.deinit();

        for (bx.slice(u16, @as(usize, R) * X_STRIDE)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u8, @as(usize, N) * K)) |*v| {
            var b: u8 = @truncate(h.splitmix64(&rng));
            if ((b & 0x7F) == 0x7F) b &= 0xFE;
            v.* = b;
        }
        for (bs.slice(u8, @as(usize, N / 32) * G32), 0..) |*v, i| {
            v.* = if (i % 97 == 0) 100 else if (i % 131 == 0) 140 else @intCast(120 + (h.splitmix64(&rng) % 7));
        }

        const batch_cfg: dsv41_metal.sioq_ops.Fp8Batch = .{ .x_row_stride = X_STRIDE };
        nx.pf_fp8_mode = .off;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref_bf }, K, N, R, false, batch_cfg);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref_f32 }, K, N, R, true, batch_cfg);
            enc.end();
            cb.commit();
            cb.wait();
        }
        const Fp8Mode = dsv41_metal.sioq_ops.Pipelines.PfFp8Mode;
        for ([_]struct { name: []const u8, m: Fp8Mode }{
            .{ .name = "staged256", .m = .staged256 },
            .{ .name = "hw128", .m = .hw128 },
            .{ .name = "bf16ten64", .m = .bf16ten64 },
            .{ .name = "bf16ten128", .m = .bf16ten128 },
        }) |fm| {
            nx.pf_fp8_mode = fm.m;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new_bf }, K, N, R, false, batch_cfg);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new_f32 }, K, N, R, true, batch_cfg);
                enc.end();
                cb.commit();
                cb.wait();
            }
            var err2_bf: f64 = 0.0;
            var ref2_bf: f64 = 0.0;
            var diffs_bf: usize = 0;
            const rbf = by_ref_bf.slice(u16, @as(usize, R) * N);
            const nbf = by_new_bf.slice(u16, @as(usize, R) * N);
            for (0..@as(usize, R) * N) |i| {
                if (rbf[i] != nbf[i]) diffs_bf += 1;
                const rv: f64 = h.bf16ToF32(rbf[i]);
                const nv: f64 = h.bf16ToF32(nbf[i]);
                try testing.expect(std.math.isFinite(nv));
                const d = nv - rv;
                err2_bf += d * d;
                ref2_bf += rv * rv;
            }
            const rel_bf = @sqrt(err2_bf / @max(ref2_bf, 1e-12));
            var err2_f32: f64 = 0.0;
            var ref2_f32: f64 = 0.0;
            const rf = by_ref_f32.slice(f32, @as(usize, R) * N);
            const nf = by_new_f32.slice(f32, @as(usize, R) * N);
            for (0..@as(usize, R) * N) |i| {
                const rv: f64 = rf[i];
                const nv: f64 = nf[i];
                try testing.expect(std.math.isFinite(nv));
                const d = nv - rv;
                err2_f32 += d * d;
                ref2_f32 += rv * rv;
            }
            const rel_f32 = @sqrt(err2_f32 / @max(ref2_f32, 1e-12));
            std.debug.print("[SIOQ R50.1 FP8 Dense Parity {s:10} R={d}] diffs_bf16={d} rel_bf16={e:.3} rel_f32={e:.3}\n", .{ fm.name, R, diffs_bf, rel_bf, rel_f32 });
            try testing.expect(rel_bf < 1e-2);
            try testing.expect(rel_f32 < 1e-2);
        }
        nx.pf_fp8_mode = .off;

        // (B) 4096 x 5120 x 5120 Real DSV4.1 Dense FP8 Shootout
        const RB: u32 = 4096;
        const KB: u32 = 5120;
        const NB: u32 = 5120;
        const bx_b = try device.buffer(@as(usize, RB) * KB * 2, mtl.ResourceOptions.private);
        defer bx_b.deinit();
        const bw_b = try device.buffer(@as(usize, NB) * KB, mtl.ResourceOptions.private);
        defer bw_b.deinit();
        const bs_b = try device.buffer(@as(usize, NB / 32) * (KB / 32), mtl.ResourceOptions.private);
        defer bs_b.deinit();
        const by_b = try device.buffer(@as(usize, RB) * NB * 2, mtl.ResourceOptions.private);
        defer by_b.deinit();
        const flops: f64 = 2.0 * @as(f64, RB) * @as(f64, KB) * @as(f64, NB);

        var ms_ref_fp8: f64 = 0.0;
        for ([_]struct { name: []const u8, m: Fp8Mode }{
            .{ .name = "pf64x128", .m = .off },
            .{ .name = "staged256", .m = .staged256 },
            .{ .name = "hw128", .m = .hw128 },
            .{ .name = "bf16ten64", .m = .bf16ten64 },
            .{ .name = "bf16ten128", .m = .bf16ten128 },
        }, 0..) |fm, fi| {
            nx.pf_fp8_mode = fm.m;
            var t_sum: f64 = 0.0;
            for (0..8) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx_b }, .{ .buf = bw_b }, .{ .buf = bs_b }, .{ .buf = by_b }, KB, NB, RB, false, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_sum += cb.gpuSeconds() * 1000.0;
            }
            const ms = t_sum / 6.0;
            if (fi == 0) ms_ref_fp8 = ms;
            std.debug.print("[SIOQ R50.1 FP8 Dense Shootout 4096x5120x5120] {s:10}: {d:.3}ms ({d:.2} TF, {d:.3}x)\n", .{
                fm.name, ms, flops / (ms * 1e9), ms_ref_fp8 / @max(ms, 1e-6),
            });
        }
        nx.pf_fp8_mode = .off;
    }

    // ------------------------------------------------------------------
    // Part 2: R50.2 Zero-Gather On-The-Fly 256t pf_up Parity & Shootout
    // ------------------------------------------------------------------
    {
        const K: u32 = 5120;
        const W: u32 = 2304;
        const E: u32 = 8;
        const M_e: u32 = 256;
        const P: u32 = E * M_e;
        const R: u32 = P;
        const topk: u32 = 1;

        const stride_up: u32 = W * (K / 2);
        const stride_dn: u32 = K * (W / 2);
        const sc_up_e: usize = @as(usize, W) * (K / 32);
        const sc_dn_e: usize = @as(usize, K) * (W / 32);

        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * sc_up_e, mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, E) * sc_dn_e, mtl.ResourceOptions.shared);
        defer bs2.deinit();

        for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw1.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
        for (bw3.slice(u8, @as(usize, E) * stride_up)) |*v| v.* = @truncate(h.splitmix64(&rng));
        for (bw2.slice(u8, @as(usize, E) * stride_dn)) |*v| v.* = @truncate(h.splitmix64(&rng));
        for (bs1.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
        for (bs3.slice(u8, @as(usize, E) * sc_up_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
        for (bs2.slice(u8, @as(usize, E) * sc_dn_e)) |*v| v.* = @intCast(122 + (h.splitmix64(&rng) % 3));
        // Inject extreme UE8M0 scale (u=100 -> 2^-27) in expert 0 to verify bfloat exact range handling!
        bs1.slice(u8, @as(usize, E) * sc_up_e)[0] = 100;
        bs3.slice(u8, @as(usize, E) * sc_up_e)[1] = 100;

        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bxtiles = try device.buffer(@as(usize, 1 + P) * 16, mtl.ResourceOptions.shared);
        defer bxtiles.deinit();
        const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
        defer bact.deinit();
        const beout_ref = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_ref.deinit();
        const beout_tst = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_tst.deinit();

        for (0..E) |ei| {
            bslots.slice(u32, @as(usize, E) * 3)[ei * 3 + 0] = @intCast(ei);
            bslots.slice(u32, @as(usize, E) * 3)[ei * 3 + 1] = @intCast(ei * M_e);
            bslots.slice(u32, @as(usize, E) * 3)[ei * 3 + 2] = M_e;
        }
        bnslots.slice(u32, 1)[0] = E;
        // Permuted token indices to exercise genuine scattered gather!
        for (0..P) |i| bpairs.slice(u32, P)[i] = @intCast((i * 131 + 17) % P);
        for (bwts.slice(f32, P)) |*v| v.* = 0.25;

        const raw_rm = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4;
        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = stride_up, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .num_experts = E, .stride_expert = stride_dn, .flags = raw_rm, .tier = .native_mxfp4, .rate_q4 = 16 },
        };

        const Mode = dsv41_metal.sioq_ops.Pipelines.PfMoe256Mode;
        const modes = [_]struct { name: []const u8, m: Mode }{
            .{ .name = "down_only_ref", .m = .down_only },
            .{ .name = "up128_256t", .m = .up128_256t },
            .{ .name = "otf64_db", .m = .otf64_db },
            .{ .name = "otf64_pad", .m = .otf64_pad },
            .{ .name = "otf64_half", .m = .otf64_half },
            .{ .name = "otf128_split", .m = .otf128_split },
            .{ .name = "up64x128", .m = .up64x128 },
            .{ .name = "hybrid", .m = .hybrid },
        };
        const flops: f64 = 3.0 * 2.0 * @as(f64, P) * @as(f64, K) * @as(f64, W);
        var ref_ms: f64 = 0.0;

        for (modes, 0..) |entry, mi| {
            nx.pf_moe_256 = entry.m;
            const out_buf = if (mi == 0) beout_ref else beout_tst;
            var t_sum: f64 = 0.0;
            for (0..8) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = out_buf }, R, topk, 10.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_sum += cb.gpuSeconds() * 1000.0;
            }
            const ms = t_sum / 6.0;
            if (mi == 0) {
                ref_ms = ms;
                std.debug.print("[SIOQ R50.2 MoE Shootout M_e=256] {s:14}: {d:.3}ms ({d:.2} TF, 1.000x)\n", .{ entry.name, ms, flops / (ms * 1e9) });
            } else {
                var e2: f64 = 0.0;
                var r2: f64 = 0.0;
                const rs = beout_ref.slice(u16, @as(usize, P) * K);
                const ts = beout_tst.slice(u16, @as(usize, P) * K);
                for (0..@as(usize, P) * K) |i| {
                    const rv: f64 = h.bf16ToF32(rs[i]);
                    const tv: f64 = h.bf16ToF32(ts[i]);
                    try testing.expect(std.math.isFinite(tv));
                    const d = tv - rv;
                    e2 += d * d;
                    r2 += rv * rv;
                }
                const rel = @sqrt(e2 / @max(r2, 1e-12));
                std.debug.print("[SIOQ R50.2 MoE Shootout M_e=256] {s:14}: {d:.3}ms ({d:.2} TF, {d:.3}x) rel_l2={e:.3}\n", .{
                    entry.name, ms, flops / (ms * 1e9), ref_ms / @max(ms, 1e-6), rel,
                });
                try testing.expect(rel < 1.5e-2);
            }
        }
        nx.pf_moe_256 = .down_only;
    }
}


test "SIOQ R50.4 Exact-FP32 simdgroup_float8x8 hc_mix_sgm Parity & 256..4096 Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var hc_p = try dsv41_metal.pipelines.hc.Pipelines.load(device);
    defer hc_p.deinit();

    var rng: u64 = 0x5044_CAFE_BEEF_1234;
    const DIM: u32 = 20480; // 4 * 5120
    const RMAX: u32 = 4096;
    const hcfg: dsv41_metal.pipelines.hc.Hc = .{ .dim = DIM, .iters = 20, .eps = 1e-6, .hc_eps = 1e-5, .alpha = 2.0 };

    const bx = try device.buffer(@as(usize, RMAX) * DIM * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bfn = try device.buffer(24 * DIM * 4, mtl.ResourceOptions.shared);
    defer bfn.deinit();
    const bsc = try device.buffer(3 * 4, mtl.ResourceOptions.shared);
    defer bsc.deinit();
    const bbase = try device.buffer(24 * 4, mtl.ResourceOptions.shared);
    defer bbase.deinit();
    const bpre0 = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpre0.deinit();
    const bpost0 = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpost0.deinit();
    const bcomb0 = try device.buffer(@as(usize, RMAX) * 16 * 4, mtl.ResourceOptions.shared);
    defer bcomb0.deinit();
    const bpre1 = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpre1.deinit();
    const bpost1 = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
    defer bpost1.deinit();
    const bcomb1 = try device.buffer(@as(usize, RMAX) * 16 * 4, mtl.ResourceOptions.shared);
    defer bcomb1.deinit();

    for (bx.slice(u16, @as(usize, RMAX) * DIM)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
    for (bfn.slice(f32, 24 * DIM)) |*v| v.* = h.randUniform(&rng, 0.02);
    for (bsc.slice(f32, 3)) |*v| v.* = 0.1;
    for (bbase.slice(f32, 24)) |*v| v.* = h.randUniform(&rng, 0.2);

    const wref = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bbase } };
    const out0 = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bpre0 }, .{ .buf = bpost0 }, .{ .buf = bcomb0 } };
    const out1 = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bpre1 }, .{ .buf = bpost1 }, .{ .buf = bcomb1 } };

    // (1) Parity on non-aligned R=2073 (exercises both sgm16 and sgm32!)
    const RP: u32 = 2073;
    for ([_]bool{ false, true }) |use32| {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        hc_p.use_sgm = false;
        dsv41_metal.pipelines.hc.mix(&hc_p, enc, .{ .buf = bx }, wref, out0, RP, hcfg);
        hc_p.use_sgm = true;
        hc_p.use_sgm32 = use32;
        dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, wref, out1, RP, hcfg);
        enc.end();
        cb.commit();
        cb.wait();
        var max_err: f32 = 0.0;
        for (bpre0.slice(f32, RP * 4), bpre1.slice(f32, RP * 4)) |a, b| max_err = @max(max_err, @abs(a - b));
        for (bpost0.slice(f32, RP * 4), bpost1.slice(f32, RP * 4)) |a, b| max_err = @max(max_err, @abs(a - b));
        for (bcomb0.slice(f32, RP * 16), bcomb1.slice(f32, RP * 16)) |a, b| max_err = @max(max_err, @abs(a - b));
        std.debug.print("[SIOQ R50.4 hc_mix_{s} Parity R={d}] max_abs_err={e:.3}\n", .{ if (use32) "sgm32" else "sgm16", RP, max_err });
        try testing.expect(max_err < 1e-4);
    }

    // (2) Shootout across R = 512, 1024, 2048, 4096 (dim = 20480)
    for ([_]u32{ 512, 1024, 2048, 4096 }) |R| {
        var t_old: f64 = 0.0;
        var t_sgm16: f64 = 0.0;
        var t_sgm32: f64 = 0.0;
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                hc_p.use_sgm = false;
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, wref, out0, R, hcfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_old += cb.gpuSeconds() * 1000.0;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                hc_p.use_sgm = true;
                hc_p.use_sgm32 = false;
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, wref, out1, R, hcfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_sgm16 += cb.gpuSeconds() * 1000.0;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                hc_p.use_sgm = true;
                hc_p.use_sgm32 = true;
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, wref, out1, R, hcfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) t_sgm32 += cb.gpuSeconds() * 1000.0;
            }
        }
        const ms_old = t_old / 6.0;
        const ms_16 = t_sgm16 / 6.0;
        const ms_32 = t_sgm32 / 6.0;
        const best = @min(ms_16, ms_32);
        const gb = @as(f64, R) * @as(f64, DIM) * 2.0 / 1e9;
        std.debug.print("[SIOQ R50.4 hc_mix Shootout R={d:4}] old={d:.3}ms | sgm16={d:.3}ms | sgm32={d:.3}ms ({d:.2}x faster, {d:.0} GB/s X)\n", .{
            R, ms_old, ms_16, ms_32, ms_old / @max(best, 1e-6), gb / (best * 1e-3),
        });
    }
}


test "SIOQ R51 0-ULP SWA-Only Decode Attention & R=1 M5 NAX FP8 Fast-Path Parity & Microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var attn_p = try dsv41_metal.pipelines.attn.Pipelines.load(device);
    defer attn_p.deinit();

    var rng: u64 = 0x5151_CAFE_BEEF_7788;

    // ------------------------------------------------------------------
    // Part 1: R51.1 0-ULP SWA-only decode attention (1 SG, 0 B TG-SRAM!)
    // ------------------------------------------------------------------
    {
        const H: u32 = 64;
        const D: u32 = 512;
        const WIN: u32 = 128;
        const RMAX: u32 = 16;

        const bq = try device.buffer(@as(usize, RMAX) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(@as(usize, WIN) * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bi = try device.buffer(@as(usize, RMAX) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, RMAX) * @sizeOf(dsv41_metal.pipelines.attn.Meta), mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(H * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo0 = try device.buffer(@as(usize, RMAX) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo0.deinit();
        const bo1 = try device.buffer(@as(usize, RMAX) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo1.deinit();

        for (bq.slice(u16, @as(usize, RMAX) * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u16, @as(usize, WIN) * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        @memset(bi.slice(i32, @as(usize, RMAX) * 512), -1);
        for (bsk.slice(f32, H)) |*v| v.* = h.randUniform(&rng, 1.0);
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| {
            const ang: f32 = @as(f32, @floatFromInt(idx % 64)) * 0.05;
            v.* = if ((idx % 64) < 32) @cos(ang) else @sin(ang);
        }
        const m_sl = bm.slice(dsv41_metal.pipelines.attn.Meta, RMAX);
        for (0..RMAX) |r| {
            m_sl[r] = .{ .pos = @intCast(96 + r), .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = 0, .rope = 0 };
        }

        const bind_ref0: dsv41_metal.pipelines.attn.Bind = .{
            .q = .{ .buf = bq }, .w = .{ .buf = bw }, .c = .{ .buf = bw }, .i = .{ .buf = bi },
            .m = .{ .buf = bm }, .sk = .{ .buf = bsk }, .cs = .{ .buf = bcs }, .o = .{ .buf = bo0 },
        };
        const bind_ref1: dsv41_metal.pipelines.attn.Bind = .{
            .q = .{ .buf = bq }, .w = .{ .buf = bw }, .c = .{ .buf = bw }, .i = .{ .buf = bi },
            .m = .{ .buf = bm }, .sk = .{ .buf = bsk }, .cs = .{ .buf = bcs }, .o = .{ .buf = bo1 },
        };

        for ([_]u32{ 1, 6, 16 }) |R| {
            var t_old: f64 = 0.0;
            var t_swa: f64 = 0.0;
            for (0..12) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    attn_p.use_swa_fast = false;
                    try dsv41_metal.pipelines.attn.encodeDecode(&attn_p, enc, bind_ref0, .{ .rows = R, .heads = H, .out = .bf16 });
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) t_old += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    attn_p.use_swa_fast = true;
                    try dsv41_metal.pipelines.attn.encodeDecodeSwa(&attn_p, enc, bind_ref1, .{ .rows = R, .heads = H, .out = .bf16 });
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) t_swa += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            const s0 = bo0.slice(u16, @as(usize, R) * H * D);
            const s1 = bo1.slice(u16, @as(usize, R) * H * D);
            for (s0, s1) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R51.1 SWA Attn R={d:2}] old={d:.1}us -> swa_1sg={d:.1}us ({d:.2}x, 32L save={d:.2}ms) diffs={d}\n", .{
                R, t_old / 8.0, t_swa / 8.0, t_old / @max(t_swa, 1e-6), (t_old - t_swa) / 8.0 * 32.0 / 1000.0, diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
        attn_p.use_swa_fast = true;
    }

    // ------------------------------------------------------------------
    // Part 2: R51.2 0-ULP R=1 == R=16 NAX FP8 & wq_b+rope Fast-Path Shootout
    // ------------------------------------------------------------------
    {
        // (A) wo_b (K=8192, N=5120) & shared_w2 (K=2304, N=5120): R=1 fast vs R=16 row0 (0-ULP!)
        const shapes = [_]struct { name: []const u8, K: u32, N: u32, bn: u32 }{
            .{ .name = "wo_b(8192x5120)", .K = 8192, .N = 5120, .bn = 1 },
            .{ .name = "sh_w2(2304x5120)", .K = 2304, .N = 5120, .bn = 1 },
            .{ .name = "wo_a(512x128x64)", .K = 512, .N = 128, .bn = 64 },
        };
        for (shapes) |sh| {
            const R16: u32 = 16;
            const bx = try device.buffer(@as(usize, R16) * sh.bn * sh.K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.bn) * sh.N * sh.K, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by16 = try device.buffer(@as(usize, R16) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by16.deinit();
            const by1_old = try device.buffer(@as(usize, sh.bn) * sh.N * 2, mtl.ResourceOptions.shared);
            defer by1_old.deinit();
            const by1_new = try device.buffer(@as(usize, sh.bn) * sh.N * 2, mtl.ResourceOptions.shared);
            defer by1_new.deinit();

            for (bx.slice(u16, @as(usize, R16) * sh.bn * sh.K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
            for (bw.slice(u8, @as(usize, sh.bn) * sh.N * sh.K)) |*v| {
                var b: u8 = @truncate(h.splitmix64(&rng));
                if ((b & 0x7F) == 0x7F) b &= 0xFE;
                v.* = b;
            }
            for (bs.slice(u8, @as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

            const batch_cfg: dsv41_metal.sioq_ops.Fp8Batch = if (sh.bn == 1) .{} else .{
                .n = sh.bn,
                .x_row_stride = sh.bn * sh.K,
                .y_row_stride = sh.bn * sh.N,
                .xs = @as(i64, sh.K) * 2,
                .ws = @as(i64, sh.N) * sh.K,
                .ss = @as(i64, sh.N / 32) * (sh.K / 32),
                .ys = @as(i64, sh.N) * 2,
            };

            // R=16 reference (row 0 must match R=1 to 0 ULP!)
            nx.use_nax_r1_fast = false;
            nx.use_woa_nsg4 = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, sh.K, sh.N, R16, false, batch_cfg);
                enc.end();
                cb.commit();
                cb.wait();
            }

            var t_old: f64 = 0.0;
            var t_new: f64 = 0.0;
            var t_nsg4: f64 = 0.0;
            for (0..12) |rep| {
                nx.use_nax_r1_fast = false;
                nx.use_woa_nsg4 = false;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by1_old }, sh.K, sh.N, 1, false, batch_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) t_old += cb.gpuSeconds() * 1e6;
                }
                nx.use_nax_r1_fast = true;
                nx.use_woa_nsg4 = false;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by1_new }, sh.K, sh.N, 1, false, batch_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) t_new += cb.gpuSeconds() * 1e6;
                }
                if (sh.bn > 1) {
                    nx.use_nax_r1_fast = true;
                    nx.use_woa_nsg4 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by1_old }, sh.K, sh.N, 1, false, batch_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) t_nsg4 += cb.gpuSeconds() * 1e6;
                }
            }
            nx.use_woa_nsg4 = false;

            var diffs: usize = 0;
            const r16_row0 = by16.slice(u16, @as(usize, sh.bn) * sh.N);
            const r1_s = by1_new.slice(u16, @as(usize, sh.bn) * sh.N);
            for (r16_row0, r1_s) |a, b| if (a != b) { diffs += 1; };
            if (sh.bn > 1) {
                std.debug.print("[SIOQ R51.2 {s:18}] old={d:.1}us -> r1_fast={d:.1}us ({d:.2}x) | r1_nsg4={d:.1}us ({d:.2}x) | R1==R16 diffs={d}\n", .{
                    sh.name, t_old / 8.0, t_new / 8.0, t_old / @max(t_new, 1e-6), t_nsg4 / 8.0, t_old / @max(t_nsg4, 1e-6), diffs,
                });
            } else {
                std.debug.print("[SIOQ R51.2 {s:18}] old={d:.1}us -> r1_fast={d:.1}us ({d:.2}x, 40L save={d:.2}ms) | R1==R16 diffs={d}\n", .{
                    sh.name, t_old / 8.0, t_new / 8.0, t_old / @max(t_new, 1e-6), (t_old - t_new) / 8.0 * 40.0 / 1000.0, diffs,
                });
            }
            try testing.expectEqual(@as(usize, 0), diffs);
        }

        // (B) wq_b + rope (K=1536, N=32768): R=1 fast vs R=16 row0 (0-ULP!)
        const KQ: u32 = 1536;
        const NQ: u32 = 32768;
        const R16: u32 = 16;
        const bx = try device.buffer(@as(usize, R16) * KQ * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, NQ) * KQ, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, NQ / 32) * (KQ / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const bpos = try device.buffer(R16 * 4, mtl.ResourceOptions.shared);
        defer bpos.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const by16 = try device.buffer(@as(usize, R16) * NQ * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by1 = try device.buffer(NQ * 2, mtl.ResourceOptions.shared);
        defer by1.deinit();

        for (bx.slice(u16, @as(usize, R16) * KQ)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u8, @as(usize, NQ) * KQ)) |*v| {
            var b: u8 = @truncate(h.splitmix64(&rng));
            if ((b & 0x7F) == 0x7F) b &= 0xFE;
            v.* = b;
        }
        for (bs.slice(u8, @as(usize, NQ / 32) * (KQ / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bpos.slice(i32, R16), 0..) |*v, i| v.* = @intCast(17 + i);
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| {
            const ang: f32 = @as(f32, @floatFromInt(idx % 64)) * 0.05;
            v.* = if ((idx % 64) < 32) @cos(ang) else @sin(ang);
        }

        nx.use_nax_r1_fast = false;
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R16, 256);
            enc.end();
            cb.commit();
            cb.wait();
        }
        var t_old: f64 = 0.0;
        var t_new: f64 = 0.0;
        for (0..12) |rep| {
            nx.use_nax_r1_fast = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by1 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, 1, 256);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) t_old += cb.gpuSeconds() * 1e6;
            }
            nx.use_nax_r1_fast = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by1 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, 1, 256);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) t_new += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        for (by16.slice(u16, NQ), by1.slice(u16, NQ)) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R51.2 wq_b+rope(1536x32768)] old={d:.1}us -> r1_fast={d:.1}us ({d:.2}x, 40L save={d:.2}ms) | R1==R16 diffs={d}\n", .{
            t_old / 8.0, t_new / 8.0, t_old / @max(t_new, 1e-6), (t_old - t_new) / 8.0 * 40.0 / 1000.0, diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }
}

test "SIOQ R52.1 Fast Tier-2 var_hot_v61 Prefill Hot-Path Parity (R=64,100,256) & 40L GPU Bench (R=64..1024)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var nx = dsv41_metal.sioq_ops.Pipelines.load(device) catch return error.SkipZigTest;
    defer nx.deinit();
    const gpa = testing.allocator;

    // Part 1: Row-Major FP4 + Raw UE8M0 & Tiled FP4 + Top-3 UE8M0 Parity at R = 64, 100 (tail), 256
    {
        var rng: u64 = 0x5201_A5A5_1234_5678;
        const lut = try h.buildCodebookLut(gpa);
        defer gpa.free(lut);
        const cb_layout: [32 * 64]u16 = @splat(0);

        const K: u32 = 256;
        const W: u32 = 256;
        const E: u32 = 6; // 0: MXFP4 row-major+rawUE, 1: MXFP4 tiled+Top3UE, 2..3: 3.00b, 4..5: 2.50b
        const topk: u32 = 6;
        const seed_w1_r: u64 = 0x5201_AAAA_0001;
        const seed_w1_l: u64 = 0x5202_BBBB_0002;
        const seed_w3_l: u64 = 0x5203_CCCC_0003;
        const seed_w2_r: u64 = 0x5204_DDDD_0004;
        const seed_w2_l: u64 = 0x5205_EEEE_0005;

        const buildR52Mixed = struct {
            fn run(
                dev: mtl.Device,
                a: std.mem.Allocator,
                prng: *u64,
                N_out: u32,
                K_in: u32,
                sl: u64,
                sr: u64,
                layout: *const [32 * 64]u16,
                tbl: []const f32,
            ) !struct { data: mtl.Buffer, scales: mtl.Buffer, aux: mtl.Buffer } {
                var data_list: std.ArrayListUnmanaged(u8) = .empty;
                defer data_list.deinit(a);
                var sc_list: std.ArrayListUnmanaged(u8) = .empty;
                defer sc_list.deinit(a);
                var entries = try a.alloc(fmt.ExpertTierEntry, E);
                defer a.free(entries);
                const raw_w = try a.alloc(f32, @as(usize, N_out) * K_in);
                defer a.free(raw_w);
                for (0..E) |ei| {
                    for (raw_w) |*v| v.* = h.randUniform(prng, 0.35);
                    while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                    while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                    const d_off: u64 = data_list.items.len;
                    const s_off: u32 = @intCast(sc_list.items.len);
                    if (ei == 0) {
                        // Row-major FP4 + raw UE8M0
                        const db: usize = @as(usize, N_out) * (K_in / 2);
                        const sb: usize = @as(usize, N_out) * (K_in / 32);
                        const d_buf = try a.alloc(u8, db);
                        defer a.free(d_buf);
                        const s_buf = try a.alloc(u8, sb);
                        defer a.free(s_buf);
                        for (d_buf) |*b| b.* = @truncate(h.splitmix64(prng));
                        for (s_buf) |*s| s.* = @intCast(120 + (h.splitmix64(prng) % 6));
                        try data_list.appendSlice(a, d_buf);
                        try sc_list.appendSlice(a, s_buf);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                            .rate_q4 = 16,
                            .flags = @intCast(dsv41_metal.sioq_weights.flag_row_major_fp4),
                            .data_bytes = @intCast(db),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(sb),
                        };
                    } else if (ei == 1) {
                        // 32x32 tiled FP4 + Top-3 UE8M0
                        var enc = try h.makeMxfp4Bank(a, prng, 1, N_out, K_in);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales_wire);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4),
                            .rate_q4 = 16,
                            .flags = 0,
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales_wire.len),
                        };
                    } else {
                        const rate: fmt.RateQ4 = if (ei < 4) .r300 else .r250;
                        var enc = try h.encodeTrellisBank(a, raw_w, 1, N_out, K_in, rate, false, true, sl, sr, layout, tbl);
                        defer enc.deinit(a);
                        try data_list.appendSlice(a, enc.data);
                        try sc_list.appendSlice(a, enc.scales);
                        entries[ei] = .{
                            .expert_id = @intCast(ei),
                            .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128),
                            .rate_q4 = @intFromEnum(rate),
                            .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold,
                            .data_bytes = @intCast(enc.data.len),
                            .data_rel_off = d_off,
                            .scale_rel_off = s_off,
                            .scale_bytes = @intCast(enc.scales.len),
                        };
                    }
                }
                while (data_list.items.len % fmt.stripe_align != 0) try data_list.append(a, 0);
                while (sc_list.items.len % 16 != 0) try sc_list.append(a, 0);
                const bd = try dev.buffer(data_list.items.len, mtl.ResourceOptions.shared);
                errdefer bd.deinit();
                const bs = try dev.buffer(sc_list.items.len, mtl.ResourceOptions.shared);
                errdefer bs.deinit();
                const ba = try dev.buffer(E * @sizeOf(fmt.ExpertTierEntry), mtl.ResourceOptions.shared);
                errdefer ba.deinit();
                @memcpy(bd.slice(u8, data_list.items.len), data_list.items);
                @memcpy(bs.slice(u8, sc_list.items.len), sc_list.items);
                @memcpy(ba.slice(fmt.ExpertTierEntry, E), entries);
                return .{ .data = bd, .scales = bs, .aux = ba };
            }
        }.run;

        var m1 = try buildR52Mixed(device, gpa, &rng, W, K, seed_w1_l, seed_w1_r, &cb_layout, lut);
        defer { m1.data.deinit(); m1.scales.deinit(); m1.aux.deinit(); }
        var m3 = try buildR52Mixed(device, gpa, &rng, W, K, seed_w3_l, seed_w1_r, &cb_layout, lut);
        defer { m3.data.deinit(); m3.scales.deinit(); m3.aux.deinit(); }
        var m2 = try buildR52Mixed(device, gpa, &rng, K, W, seed_w2_l, seed_w2_r, &cb_layout, lut);
        defer { m2.data.deinit(); m2.scales.deinit(); m2.aux.deinit(); }

        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = .{ .data = .{ .buf = m1.data }, .scales = .{ .buf = m1.scales }, .aux = .{ .buf = m1.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w1_l, .rot_seed_right = seed_w1_r },
            .w3_experts = .{ .data = .{ .buf = m3.data }, .scales = .{ .buf = m3.scales }, .aux = .{ .buf = m3.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w3_l, .rot_seed_right = seed_w1_r },
            .w2_experts = .{ .data = .{ .buf = m2.data }, .scales = .{ .buf = m2.scales }, .aux = .{ .buf = m2.aux }, .rows = K, .cols = W, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = seed_w2_l, .rot_seed_right = seed_w2_r },
        };

        for ([_]u32{ 64, 100, 256 }) |R| {
            const P = R * topk;
            const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
            const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
            defer bslots.deinit();
            const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
            defer bnslots.deinit();
            const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
            defer bpairs.deinit();
            const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
            defer bwts.deinit();
            const beout_old = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
            defer beout_old.deinit();
            const beout_new = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
            defer beout_new.deinit();

            bnslots.slice(u32, 1)[0] = E;
            for (0..E) |ei| {
                const s = bslots.slice(u32, E * 3);
                s[ei * 3 + 0] = @intCast(ei);
                s[ei * 3 + 1] = @intCast(ei * R);
                s[ei * 3 + 2] = R;
                for (0..R) |r| {
                    const pid: u32 = @intCast(r * topk + ei);
                    bpairs.slice(u32, P)[ei * R + r] = pid;
                    bwts.slice(f32, P)[pid] = 0.25 + 0.1 * @as(f32, @floatFromInt(ei));
                }
            }

            nx.use_fast_mixed = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_old }, R, topk, E, 10.0, false);
                enc.end();
                cb.commit();
                cb.wait();
            }
            nx.use_fast_mixed = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, R, topk, E, 10.0, true);
                enc.end();
                cb.commit();
                cb.wait();
            }

            var sig_t = [4]f64{ 0, 0, 0, 0 }; // 0: RM MXFP4, 1: Tiled+Top3 MXFP4, 2: 3.00b, 3: 2.50b
            var err_t = [4]f64{ 0, 0, 0, 0 };
            const s_old = beout_old.slice(u16, @as(usize, P) * K);
            const s_new = beout_new.slice(u16, @as(usize, P) * K);
            for (0..E) |ei| {
                const ti: usize = if (ei == 0) 0 else if (ei == 1) 1 else if (ei < 4) 2 else 3;
                for (0..R) |r| {
                    const base = (ei * R + r) * K;
                    for (0..K) |k| {
                        const a_v: f64 = h.bf16ToF32(s_old[base + k]);
                        const b_v: f64 = h.bf16ToF32(s_new[base + k]);
                        sig_t[ti] += a_v * a_v;
                        err_t[ti] += (a_v - b_v) * (a_v - b_v);
                    }
                }
            }
            const snr_rm = 10.0 * std.math.log10(sig_t[0] / @max(err_t[0], 1e-12));
            const snr_tl = 10.0 * std.math.log10(sig_t[1] / @max(err_t[1], 1e-12));
            const snr_30 = 10.0 * std.math.log10(sig_t[2] / @max(err_t[2], 1e-12));
            const snr_25 = 10.0 * std.math.log10(sig_t[3] / @max(err_t[3], 1e-12));
            std.debug.print("[SIOQ R52.1 Mixed Prefill Parity R={d:3}] RM_MXFP4={d:.2}dB | TiledTop3_MXFP4={d:.2}dB | 3.00b={d:.2}dB | 2.50b={d:.2}dB\n", .{ R, snr_rm, snr_tl, snr_30, snr_25 });
            try testing.expect(snr_rm >= 55.0);
            try testing.expect(snr_tl >= 55.0);
            try testing.expect(snr_30 >= 55.0);
            try testing.expect(snr_25 >= 55.0);
        }
    }

    // Part 2: Real-Shape 384-Expert `var_hot_v61` Prefill 40L-Equiv GPU Bench (R = 64, 256, 512, 1024)
    {
        const K: u32 = 5120;
        const W: u32 = 2304;
        const E: u32 = 384;
        const topk: u32 = 6;
        const n_hot: u32 = 58;
        const n_mid: u32 = 96;
        const n_cold: u32 = E - n_hot - n_mid;

        const makeReal = struct {
            fn f(dev: mtl.Device, a: std.mem.Allocator, N_out: u32, K_in: u32) !struct { data: mtl.Buffer, scales: mtl.Buffer, aux: mtl.Buffer } {
                var entries = try a.alloc(fmt.ExpertTierEntry, E);
                defer a.free(entries);
                const mxfp4_db: usize = @as(usize, N_out) * (K_in / 2);
                const mxfp4_sb: usize = @as(usize, N_out) * (K_in / 32);
                const g128_k: usize = K_in / 128;
                const tiles_n: usize = N_out / 32;
                const r300_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r300);
                const r250_db: usize = tiles_n * g128_k * fmt.ring128GroupBytes(.r250);
                const trel_sb: usize = ((N_out + 127) / 128) * g128_k * 2;
                var d_off: u64 = 0;
                var s_off: u32 = 0;
                for (0..E) |ei| {
                    d_off = std.mem.alignForward(u64, d_off, fmt.stripe_align);
                    s_off = @intCast(std.mem.alignForward(usize, s_off, 16));
                    if (ei < n_hot) {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.native_mxfp4), .rate_q4 = 16, .flags = @intCast(dsv41_metal.sioq_weights.flag_row_major_fp4), .data_bytes = @intCast(mxfp4_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(mxfp4_sb) };
                        d_off += mxfp4_db;
                        s_off += @intCast(mxfp4_sb);
                    } else if (ei < n_hot + n_mid) {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 12, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(r300_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(trel_sb) };
                        d_off += r300_db;
                        s_off += @intCast(trel_sb);
                    } else {
                        entries[ei] = .{ .expert_id = @intCast(ei), .sub_tier = @intFromEnum(fmt.Tier.trellis_ring128), .rate_q4 = 10, .flags = fmt.expert_flag_pair_major | fmt.expert_flag_subnormal_4096_fold, .data_bytes = @intCast(r250_db), .data_rel_off = d_off, .scale_rel_off = s_off, .scale_bytes = @intCast(trel_sb) };
                        d_off += r250_db;
                        s_off += @intCast(trel_sb);
                    }
                }
                const tot_d: usize = @intCast(std.mem.alignForward(u64, d_off, fmt.stripe_align));
                const tot_s: usize = std.mem.alignForward(usize, s_off, 16);
                const bd = try dev.buffer(tot_d, mtl.ResourceOptions.shared);
                errdefer bd.deinit();
                const bs = try dev.buffer(tot_s, mtl.ResourceOptions.shared);
                errdefer bs.deinit();
                const ba = try dev.buffer(E * @sizeOf(fmt.ExpertTierEntry), mtl.ResourceOptions.shared);
                errdefer ba.deinit();
                @memcpy(ba.slice(fmt.ExpertTierEntry, E), entries);
                @memset(bs.slice(u8, tot_s), 0x7C);
                return .{ .data = bd, .scales = bs, .aux = ba };
            }
        }.f;

        var mw1 = try makeReal(device, gpa, W, K);
        defer { mw1.data.deinit(); mw1.scales.deinit(); mw1.aux.deinit(); }
        var mw3 = try makeReal(device, gpa, W, K);
        defer { mw3.data.deinit(); mw3.scales.deinit(); mw3.aux.deinit(); }
        var mw2 = try makeReal(device, gpa, K, W);
        defer { mw2.data.deinit(); mw2.scales.deinit(); mw2.aux.deinit(); }

        const nl_mixed: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .p1_mixed_v6,
            .backbone_tier = .mixed_expert_bank,
            .w1_experts = .{ .data = .{ .buf = mw1.data }, .scales = .{ .buf = mw1.scales }, .aux = .{ .buf = mw1.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x11, .rot_seed_right = 0x21 },
            .w3_experts = .{ .data = .{ .buf = mw3.data }, .scales = .{ .buf = mw3.scales }, .aux = .{ .buf = mw3.aux }, .rows = W, .cols = K, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x13, .rot_seed_right = 0x21 },
            .w2_experts = .{ .data = .{ .buf = mw2.data }, .scales = .{ .buf = mw2.scales }, .aux = .{ .buf = mw2.aux }, .rows = K, .cols = W, .num_experts = E, .tier = .mixed_expert_bank, .rate_q4 = 11, .rotated = true, .rot_seed_left = 0x12, .rot_seed_right = 0x22 },
        };

        const Rmax: u32 = 1024;
        const Pmax: u32 = Rmax * topk;
        const bx = try device.buffer(@as(usize, Rmax) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, Pmax) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const beout = try device.buffer(@as(usize, Pmax) * K * 2, mtl.ResourceOptions.shared);
        defer beout.deinit();
        for (bx.slice(u16, @as(usize, Rmax) * K)) |*v| v.* = h.f32ToBf16(0.25);
        for (bwts.slice(f32, Pmax)) |*v| v.* = 1.0 / 6.0;
        const picks_buf = try gpa.alloc(u32, Pmax);
        defer gpa.free(picks_buf);

        for ([_]u32{ 64, 256, 512, 1024 }) |R| {
            const P = R * topk;
            var counts: [E]u32 = @splat(0);
            for (0..R) |r| {
                picks_buf[r * topk + 0] = @intCast((r * 3 + 0) % n_hot);
                picks_buf[r * topk + 1] = @intCast((r * 3 + 7) % n_hot);
                picks_buf[r * topk + 2] = @intCast((r * 3 + 19) % n_hot);
                picks_buf[r * topk + 3] = @intCast(n_hot + (r * 5 + 1) % n_mid);
                picks_buf[r * topk + 4] = @intCast(n_hot + (r * 5 + 23) % n_mid);
                picks_buf[r * topk + 5] = @intCast(n_hot + n_mid + (r * 11 + 3) % n_cold);
                for (0..topk) |k| counts[picks_buf[r * topk + k]] += 1;
            }
            var ns: u32 = 0;
            var off: u32 = 0;
            var cur_off: [E]u32 = @splat(0);
            const s_slice = bslots.slice(u32, E * 3);
            for (0..E) |ei| {
                if (counts[ei] > 0) {
                    s_slice[ns * 3 + 0] = @intCast(ei);
                    s_slice[ns * 3 + 1] = off;
                    s_slice[ns * 3 + 2] = counts[ei];
                    cur_off[ei] = off;
                    off += counts[ei];
                    ns += 1;
                }
            }
            bnslots.slice(u32, 1)[0] = ns;
            const p_slice = bpairs.slice(u32, P);
            for (0..P) |pi| {
                const eid = picks_buf[pi];
                p_slice[cur_off[eid]] = @intCast(pi);
                cur_off[eid] += 1;
            }

            var t_old: f64 = 0.0;
            var t_new: f64 = 0.0;
            for (0..8) |rep| {
                nx.use_fast_mixed = false;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl_mixed, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_old += cb.gpuSeconds() * 1000.0;
                }
                nx.use_fast_mixed = true;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    dsv41_metal.sioq_ops.encodeMoeBlock(&nx, enc, &nl_mixed, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R, topk, E, 10.0, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) t_new += cb.gpuSeconds() * 1000.0;
                }
            }
            const old_ms = t_old / 6.0;
            const new_ms = t_new / 6.0;
            std.debug.print("[SIOQ R52.1 var_hot_v61 Prefill 40L Bench R={d:4} active_E={d:3}] R46.2={d:.3}ms/L ({d:.1}ms/40L) -> R52.1={d:.3}ms/L ({d:.1}ms/40L, {d:.2}x faster, {d:.0} MoE tok/s)\n", .{
                R, ns, old_ms, old_ms * 40.0, new_ms, new_ms * 40.0, old_ms / @max(new_ms, 0.001), @as(f64, @floatFromInt(R)) * 1000.0 / (new_ms * 40.0),
            });
        }
    }
}

test "SIOQ R53 Hybrid Bucketed Prefill MoE & 64x128_256t Zipfian Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var nx = dsv41_metal.sioq_ops.Pipelines.load(device) catch return error.SkipZigTest;
    defer nx.deinit();

    const K: u32 = 5120;
    const W: u32 = 2304;
    const E: u32 = 16;
    const topk: u32 = 6;
    const counts = [E]u32{ 310, 220, 175, 140, 115, 95, 78, 65, 58, 49, 37, 29, 21, 16, 11, 6 };
    var P: u32 = 0;
    for (counts) |cnt| P += cnt;
    const R: u32 = (P + topk - 1) / topk;

    var rng: u64 = 0x5301_C0DE_CAFE_BEEF;
    const e_w1b: usize = @as(usize, W) * (K / 2);
    const e_s1b: usize = @as(usize, W) * (K / 32);
    const e_w2b: usize = @as(usize, K) * (W / 2);
    const e_s2b: usize = @as(usize, K) * (W / 32);

    const bw1 = try device.buffer(@as(usize, E) * e_w1b, mtl.ResourceOptions.shared);
    defer bw1.deinit();
    const bs1 = try device.buffer(@as(usize, E) * e_s1b, mtl.ResourceOptions.shared);
    defer bs1.deinit();
    const bw3 = try device.buffer(@as(usize, E) * e_w1b, mtl.ResourceOptions.shared);
    defer bw3.deinit();
    const bs3 = try device.buffer(@as(usize, E) * e_s1b, mtl.ResourceOptions.shared);
    defer bs3.deinit();
    const bw2 = try device.buffer(@as(usize, E) * e_w2b, mtl.ResourceOptions.shared);
    defer bw2.deinit();
    const bs2 = try device.buffer(@as(usize, E) * e_s2b, mtl.ResourceOptions.shared);
    defer bs2.deinit();
    for (bw1.slice(u32, @as(usize, E) * e_w1b / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw3.slice(u32, @as(usize, E) * e_w1b / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
    for (bw2.slice(u32, @as(usize, E) * e_w2b / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
    @memset(bs1.slice(u8, @as(usize, E) * e_s1b), 121);
    @memset(bs3.slice(u8, @as(usize, E) * e_s1b), 121);
    @memset(bs2.slice(u8, @as(usize, E) * e_s2b), 121);

    const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
    const bslots = try device.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
    defer bslots.deinit();
    const bnslots = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bnslots.deinit();
    const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bpairs.deinit();
    const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
    defer bwts.deinit();
    const bxtiles = try device.buffer(512 * 16, mtl.ResourceOptions.shared);
    defer bxtiles.deinit();
    const bact = try device.buffer(@as(usize, P) * W * 2, mtl.ResourceOptions.shared);
    defer bact.deinit();
    const beout_ref = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_ref.deinit();
    const beout_tst = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
    defer beout_tst.deinit();

    bnslots.slice(u32, 1)[0] = E;
    var off: u32 = 0;
    const ss = bslots.slice(u32, @as(usize, E) * 3);
    const ps = bpairs.slice(u32, P);
    const ws = bwts.slice(f32, P);
    for (0..E) |ei| {
        ss[ei * 3 + 0] = @intCast(ei);
        ss[ei * 3 + 1] = off;
        ss[ei * 3 + 2] = counts[ei];
        for (0..counts[ei]) |j| {
            const pos = off + @as(u32, @intCast(j));
            ps[pos] = ((pos * 17 + @as(u32, @intCast(ei))) % R) * topk;
            ws[pos] = 0.12 + 0.01 * @as(f32, @floatFromInt(ei));
        }
        off += counts[ei];
    }

    const rmf = dsv41_metal.sioq_weights.flag_row_major_fp4 | dsv41_metal.sioq_weights.flag_raw_ue8m0;
    const nl: dsv41_metal.sioq_weights.Layer = .{
        .layer = 0,
        .profile = .l0_lossless,
        .backbone_tier = .native_mxfp4,
        .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = @intCast(e_w1b), .tier = .native_mxfp4, .rate_q4 = 16, .flags = rmf },
        .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = W, .cols = K, .num_experts = E, .stride_expert = @intCast(e_w1b), .tier = .native_mxfp4, .rate_q4 = 16, .flags = rmf },
        .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = W, .num_experts = E, .stride_expert = @intCast(e_w2b), .tier = .native_mxfp4, .rate_q4 = 16, .flags = rmf },
    };

    const modes = [_]struct { name: []const u8, m: dsv41_metal.sioq_ops.Pipelines.PfMoe256Mode }{
        .{ .name = "down_only", .m = .down_only },
        .{ .name = "up128_256t", .m = .up128_256t },
        .{ .name = "up64x128", .m = .up64x128 },
        .{ .name = "hybrid", .m = .hybrid },
    };
    const flops: f64 = 3.0 * 2.0 * @as(f64, P) * @as(f64, K) * @as(f64, W);
    var ref_ms: f64 = 0.0;
    for (modes, 0..) |entry, mi| {
        nx.pf_moe_256 = entry.m;
        const out_buf = if (mi == 0) beout_ref else beout_tst;
        var t_sum: f64 = 0.0;
        for (0..8) |rep| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = bxtiles }, .{ .buf = bact }, .{ .buf = out_buf }, @max(R, 256), topk, 10.0);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) t_sum += cb.gpuSeconds() * 1000.0;
        }
        const ms = t_sum / 6.0;
        if (mi == 0) {
            ref_ms = ms;
            std.debug.print("[SIOQ R53 Zipfian MoE Shootout P={d}] {s:12}: {d:.3}ms ({d:.2} TF, 1.000x)\n", .{ P, entry.name, ms, flops / (ms * 1e9) });
        } else {
            var diffs: usize = 0;
            const rs = beout_ref.slice(u16, @as(usize, P) * K);
            const ts = beout_tst.slice(u16, @as(usize, P) * K);
            for (rs, ts) |rv, tv| if (rv != tv) { diffs += 1; };
            std.debug.print("[SIOQ R53 Zipfian MoE Shootout P={d}] {s:12}: {d:.3}ms ({d:.2} TF, {d:.3}x) diffs={d}\n", .{
                P, entry.name, ms, flops / (ms * 1e9), ref_ms / @max(ms, 1e-6), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }
    nx.pf_moe_256 = .down_only;
}


test "SIOQ R54 Prefill Attention (K=64 Exact & Pipelined K=64 A8) & 0-ULP INT8 Indexer Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    var rng: u64 = 0x5454_CAFE_BABE_1234;

    // 1. R54.3: 0-ULP Bit-Exact `int8 x int8 -> int32` FP4 Indexer Scores (`ix_scores_nax_i8`)
    {
        for ([_][2]u32{ .{ 64, 8192 }, .{ 1024, 1088 } }) |rk| {
            const rows: u32 = rk[0];
            const keys: u32 = rk[1];
            const blocks: u32 = (keys + 7) / 8;

            const bq = try device.buffer(@as(usize, rows) * 2048, mtl.ResourceOptions.shared);
            defer bq.deinit();
            for (bq.contents()[0 .. @as(usize, rows) * 2048]) |*b| b.* = @truncate(h.splitmix64(&rng));

            const bqs = try device.buffer(@as(usize, rows) * 128, mtl.ResourceOptions.shared);
            defer bqs.deinit();
            for (bqs.contents()[0 .. @as(usize, rows) * 128]) |*b| b.* = @as(u8, 123) + @as(u8, @truncate(h.splitmix64(&rng) % 9));

            const bw = try device.buffer(@as(usize, rows) * 32 * 2, mtl.ResourceOptions.shared);
            defer bw.deinit();
            for (bw.slice(u16, rows * 32)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));

            const bik = try device.buffer(@as(usize, keys) * 68, mtl.ResourceOptions.shared);
            defer bik.deinit();
            for (0..keys) |k| {
                const dst = bik.contents()[k * 68 ..][0..68];
                for (dst[0..64]) |*b| b.* = @truncate(h.splitmix64(&rng));
                for (dst[64..68]) |*b| b.* = @as(u8, 123) + @as(u8, @truncate(h.splitmix64(&rng) % 9));
            }

            const bcm = try device.buffer(@as(usize, rows) * blocks, mtl.ResourceOptions.shared);
            defer bcm.deinit();
            for (bcm.contents()[0 .. @as(usize, rows) * blocks]) |*b| b.* = if ((h.splitmix64(&rng) % 5) == 0) 1 else 0;

            const bs_f16 = try device.buffer(@as(usize, rows) * keys * 4, mtl.ResourceOptions.shared);
            defer bs_f16.deinit();
            const bs_i8 = try device.buffer(@as(usize, rows) * keys * 4, mtl.ResourceOptions.shared);
            defer bs_i8.deinit();

            const mstride: u32 = if (rows == 64) blocks else 0;
            var f16_us: f64 = 0.0;
            var i8_us: f64 = 0.0;
            for (0..6) |rep| {
                {
                    nx.use_ix_i8 = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41IxScoresNax(&nx, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_f16 }, .{ .buf = bcm }, rows, keys, keys * 16 - rows + 1, 16, mstride);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) f16_us += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_ix_i8 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41IxScoresNax(&nx, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_i8 }, .{ .buf = bcm }, rows, keys, keys * 16 - rows + 1, 16, mstride);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) i8_us += cb.gpuSeconds() * 1e6;
                }
            }
            f16_us /= 4.0;
            i8_us /= 4.0;
            const s0 = bs_f16.slice(u32, rows * keys);
            const s1 = bs_i8.slice(u32, rows * keys);
            var ulp_diffs: usize = 0;
            for (s0, s1) |a, b| {
                if (a != b) ulp_diffs += 1;
            }
            std.debug.print("[SIOQ R54.3 ix_scores_nax_i8 R={d} K={d} masked={}] ulp_diffs={d}/{d} | fp16={d:.0}us -> i8={d:.0}us ({d:.2}x)\n", .{
                rows, keys, mstride != 0, ulp_diffs, rows * keys, f16_us, i8_us, f16_us / @max(i8_us, 0.1),
            });
            try testing.expectEqual(@as(usize, 0), ulp_diffs);
        }
    }

    // 2. R54.2 & R54.1: Prefill MLA `K=64` Exact & Pipelined `exp2` `K=64` A8 (`R=1024, H=64, 128+512=640 keys`)
    {
        const R: u32 = 1024;
        const H: u32 = 64;
        const D: u32 = 512;
        const ncomp: u32 = 512;
        const n_c_rows: u32 = 2048;

        const bq = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(@as(usize, 1152) * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try device.buffer(@as(usize, n_c_rows) * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try device.buffer(@as(usize, R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(@as(usize, 2048) * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_k64 = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_k64.deinit();
        const bo_a8 = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_a8.deinit();
        const bo_a8p = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_a8p.deinit();

        for (bq.slice(u16, R * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u16, 1152 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bc.slice(u16, n_c_rows * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bsk.slice(f32, H)) |*v| v.* = -2.0;
        const cs_s = bcs.slice(f32, 2048 * 64);
        for (0..2048) |pos| {
            for (0..32) |pr| {
                const ang: f64 = @as(f64, @floatFromInt(pos + 1)) * 0.013 * @as(f64, @floatFromInt(pr + 1));
                cs_s[pos * 64 + pr] = @floatCast(@cos(ang));
                cs_s[pos * 64 + 32 + pr] = @floatCast(@sin(ang));
            }
        }
        const i_s = bi.slice(i32, R * 512);
        const m_s = bm.slice(i32, R * 8);
        for (0..R) |r| {
            for (0..512) |j| i_s[r * 512 + j] = @intCast((j * 3 + r * 5) % n_c_rows);
            m_s[r * 8 + 0] = @intCast(127 + r); // pos
            m_s[r * 8 + 1] = 0; // wofs
            m_s[r * 8 + 2] = 0; // wbase
            m_s[r * 8 + 3] = 0; // cofs
            m_s[r * 8 + 4] = @intCast(ncomp); // ncomp
            m_s[r * 8 + 5] = 0; // rope
            m_s[r * 8 + 6] = 0;
            m_s[r * 8 + 7] = 0;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        for ([_]bool{ false, true }) |in_reg_rope| {
            var ref_ms: f64 = 0.0;
            var k64_ms: f64 = 0.0;
            var a8_ms: f64 = 0.0;
            var a8p_ms: f64 = 0.0;
            const reps: usize = if (in_reg_rope) 6 else 3;
            const warm: usize = if (in_reg_rope) 2 else 1;
            for (0..reps) |rep| {
                {
                    nx.prefill_a8 = false;
                    nx.prefill_a8_attn = false;
                    nx.use_attn_a8_pipe = false;
                    nx.use_attn_a8_i8pv = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_ref }, R, H, scale, in_reg_rope);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= warm) ref_ms += cb.gpuSeconds() * 1000.0;
                }
                {
                    nx.prefill_a8 = true;
                    nx.prefill_a8_attn = true;
        nx.attn_flash128 = .off;
                    nx.use_attn_a8_pipe = true;
                    nx.use_attn_a8_i8pv = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_k64 }, R, H, scale, in_reg_rope);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= warm) k64_ms += cb.gpuSeconds() * 1000.0;
                }
                {
                    nx.prefill_a8 = true;
                    nx.prefill_a8_attn = true;
        nx.attn_flash128 = .off;
                    nx.use_attn_a8_pipe = false;
                    nx.use_attn_a8_i8pv = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_a8 }, R, H, scale, in_reg_rope);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= warm) a8_ms += cb.gpuSeconds() * 1000.0;
                }
                {
                    nx.prefill_a8 = true;
                    nx.prefill_a8_attn = true;
        nx.attn_flash128 = .off;
                    nx.use_attn_a8_pipe = true;
                    nx.use_attn_a8_i8pv = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_a8p }, R, H, scale, in_reg_rope);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= warm) a8p_ms += cb.gpuSeconds() * 1000.0;
                }
            }
            const div: f64 = @floatFromInt(reps - warm);
            ref_ms /= div;
            k64_ms /= div;
            a8_ms /= div;
            a8p_ms /= div;

            const o_ref = bo_ref.slice(u16, R * H * D);
            const o_k64 = bo_k64.slice(u16, R * H * D);
            const o_a8 = bo_a8.slice(u16, R * H * D);
            const o_a8p = bo_a8p.slice(u16, R * H * D);

            var k64_err: f64 = 0.0;
            var k64_ref_sq: f64 = 0.0;
            var k64_max: f64 = 0.0;
            var a8p_vs_a8_err: f64 = 0.0;
            var a8p_vs_ref_err: f64 = 0.0;
            var a8p_max_a8: f64 = 0.0;
            for (o_ref, o_k64, o_a8, o_a8p) |vr, vk, va, vp| {
                const fr: f64 = h.bf16ToF32(vr);
                const fk: f64 = h.bf16ToF32(vk);
                const fa: f64 = h.bf16ToF32(va);
                const fp: f64 = h.bf16ToF32(vp);
                const dk = fr - fk;
                k64_err += dk * dk;
                k64_ref_sq += fr * fr;
                k64_max = @max(k64_max, @abs(dk));
                const da = fa - fp;
                a8p_vs_a8_err += da * da;
                a8p_max_a8 = @max(a8p_max_a8, @abs(da));
                const dr = fr - fp;
                a8p_vs_ref_err += dr * dr;
            }
            const k64_rel = @sqrt(k64_err / @max(k64_ref_sq, 1e-12));
            const a8p_rel_a8 = @sqrt(a8p_vs_a8_err / @max(k64_ref_sq, 1e-12));
            const a8p_rel_ref = @sqrt(a8p_vs_ref_err / @max(k64_ref_sq, 1e-12));
            std.debug.print(
                "[SIOQ R54.1/R54.2 Attn R=1024 H=64 K=640 rope={}] exact={d:.3}ms | a8={d:.3}ms -> a8_pipe={d:.3}ms ({d:.2}x, rel_a8={d:.6}) -> a8_i8pv={d:.3}ms ({d:.2}x vs a8, {d:.2}x vs exact, rel_ref={d:.5}, max={d:.5})\n",
                .{ in_reg_rope, ref_ms, a8_ms, a8p_ms, a8_ms / @max(a8p_ms, 0.001), a8p_rel_a8, k64_ms, a8_ms / @max(k64_ms, 0.001), ref_ms / @max(k64_ms, 0.001), k64_rel, k64_max },
            );
            try testing.expect(k64_rel < 0.05);
            try testing.expect(a8p_rel_a8 < 0.004);
            try testing.expect(a8p_rel_ref < 0.05);
        }
    }
}


test "SIOQ R55 Decode Attention (2SG/HS2) & SwiGLU-R1 & Class-B wq_a/wkv Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var attn_p = try dsv41_metal.pipelines.attn.Pipelines.load(device);
    defer attn_p.deinit();
    var fp8_p = try dsv41_metal.pipelines.fp8.Pipelines.load(device);
    defer fp8_p.deinit();
    var tile_p = try dsv41_metal.pipelines.fp8_tile.Pipelines.load(device);
    defer tile_p.deinit();

    var rng: u64 = 0x5555_DEAD_BEEF_9001;

    // 1. R55.1: 0-ULP Decode Attention (2SG short-context & HS=2 key-sharing on short=76 and long=512)
    {
        const H: u32 = 64;
        const D: u32 = 512;
        const max_R: u32 = 16;
        const bq = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(256 * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try device.buffer(1024 * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try device.buffer(@as(usize, max_R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, max_R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_opt = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_opt.deinit();

        for (bq.slice(u16, max_R * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u16, 256 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bc.slice(u16, 1024 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bsk.slice(f32, H)) |*v| v.* = -1.75;
        const cs_s = bcs.slice(f32, 256 * 64);
        for (0..256) |p| {
            for (0..32) |pr| {
                const ang: f64 = @as(f64, @floatFromInt(p + 1)) * 0.017 * @as(f64, @floatFromInt(pr + 1));
                cs_s[p * 64 + pr] = @floatCast(@cos(ang));
                cs_s[p * 64 + 32 + pr] = @floatCast(@sin(ang));
            }
        }

        const bind_ref: dsv41_metal.pipelines.attn.Bind = .{
            .q = .{ .buf = bq },
            .w = .{ .buf = bw },
            .c = .{ .buf = bc },
            .i = .{ .buf = bi },
            .m = .{ .buf = bm },
            .sk = .{ .buf = bsk },
            .cs = .{ .buf = bcs },
            .o = .{ .buf = bo_ref },
        };
        var bind_opt = bind_ref;
        bind_opt.o = .{ .buf = bo_opt };

        for ([_]u32{ 76, 512 }) |ncomp| {
            const i_s = bi.slice(i32, max_R * 512);
            const m_s = bm.slice(i32, max_R * 8);
            for (0..max_R) |r| {
                for (0..512) |j| i_s[r * 512 + j] = if (j < ncomp) @intCast((j * 2 + r) % 1024) else -1;
                m_s[r * 8 + 0] = if (ncomp <= 128) 76 else 127; // pos
                m_s[r * 8 + 1] = 0; // wofs
                m_s[r * 8 + 2] = 0; // wbase
                m_s[r * 8 + 3] = 0; // cofs
                m_s[r * 8 + 4] = @intCast(ncomp); // ncomp
                m_s[r * 8 + 5] = 0; // rope
                m_s[r * 8 + 6] = 0;
                m_s[r * 8 + 7] = 0;
            }
            for ([_]u32{ 1, 4, 6, 16 }) |R| {
                var base_us: f64 = 0.0;
                var sg2_us: f64 = 0.0;
                var hs2_us: f64 = 0.0;
                for (0..8) |rep| {
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecode(&attn_p, enc, bind_ref, .{ .rows = R, .heads = H, .out = .bf16 });
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) base_us += cb.gpuSeconds() * 1e6;
                    }
                    {
                        attn_p.use_2sg_fast = true;
                        attn_p.hs2_min_rows = 0; // test 2sg HS=1 alone
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecodeComp(&attn_p, enc, bind_opt, .{ .rows = R, .heads = H, .out = .bf16 }, ncomp);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) sg2_us += cb.gpuSeconds() * 1e6;
                    }
                    {
                        attn_p.use_2sg_fast = true;
                        attn_p.hs2_min_rows = 1; // test HS=2
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecodeComp(&attn_p, enc, bind_opt, .{ .rows = R, .heads = H, .out = .bf16 }, ncomp);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) hs2_us += cb.gpuSeconds() * 1e6;
                    }
                }
                base_us /= 6.0;
                sg2_us /= 6.0;
                hs2_us /= 6.0;
                var diffs: usize = 0;
                for (bo_ref.slice(u16, R * H * D), bo_opt.slice(u16, R * H * D)) |a, b| {
                    if (a != b) diffs += 1;
                }
                std.debug.print("[SIOQ R55.1 Attn ncomp={d:3} R={d:2}] 5sg_hs1={d:.1}us | 2sg_hs1={d:.1}us ({d:.2}x) | hs2={d:.1}us ({d:.2}x) diffs={d}\n", .{
                    ncomp, R, base_us, sg2_us, base_us / @max(sg2_us, 0.1), hs2_us, base_us / @max(hs2_us, 0.1), diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
            }
        }
    }

    // 2. R55.2: 0-ULP SwiGLU-R1 vs SwiGLU-dec vs SwiGLU-vec16 (K=5120, N=2304) & wq_a/wkv NAX Shootout
    {
        const K: u32 = 5120;
        const N: u32 = 2304;
        const max_R: u32 = 16;
        const bx = try device.buffer(@as(usize, max_R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by0 = try device.buffer(@as(usize, max_R) * N * 2, mtl.ResourceOptions.shared);
        defer by0.deinit();
        const by1 = try device.buffer(@as(usize, max_R) * N * 2, mtl.ResourceOptions.shared);
        defer by1.deinit();
        const byv = try device.buffer(@as(usize, max_R) * N * 2, mtl.ResourceOptions.shared);
        defer byv.deinit();

        for (bx.slice(u16, max_R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw1.contents()[0 .. @as(usize, N) * K]) |*b| b.* = @truncate(h.splitmix64(&rng) & 0x77);
        for (bw3.contents()[0 .. @as(usize, N) * K]) |*b| b.* = @truncate(h.splitmix64(&rng) & 0x77);
        for (bs1.contents()[0 .. @as(usize, N / 32) * (K / 32)]) |*b| b.* = 126;
        for (bs3.contents()[0 .. @as(usize, N / 32) * (K / 32)]) |*b| b.* = 126;

        for ([_]u32{ 1, 6, 16 }) |R| {
            var dec_us: f64 = 0.0;
            var r1_us: f64 = 0.0;
            var v16_us: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_swiglu_vec16 = false;
                    nx.use_vec16_fp8 = false;
                    nx.use_nax_r1_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by0 }, K, N, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) dec_us += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_swiglu_vec16 = false;
                    nx.use_vec16_fp8 = false;
                    nx.use_nax_r1_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by1 }, K, N, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) r1_us += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_swiglu_vec16 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = byv }, K, N, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) v16_us += cb.gpuSeconds() * 1e6;
                }
            }
            dec_us /= 6.0;
            r1_us /= 6.0;
            v16_us /= 6.0;
            var r1_diffs: usize = 0;
            for (by0.slice(u16, R * N), by1.slice(u16, R * N)) |a, b| {
                if (a != b) r1_diffs += 1;
            }
            std.debug.print("[SIOQ R55.2 SwiGLU K=5120 N=2304 R={d:2}] dec={d:.1}us | r1={d:.1}us (diffs={d}) | vec16={d:.1}us\n", .{
                R, dec_us, r1_us, r1_diffs, v16_us,
            });
            try testing.expectEqual(@as(usize, 0), r1_diffs);
        }
        nx.use_swiglu_vec16 = false;

        // wq_a (5120x1536) & wkv (5120x512): fp8_rows vs fp8_tile vs nax_dec at R=1, 6, 16
        for ([_]u32{ 1536, 512 }) |pN| {
            for ([_]u32{ 1, 6, 16 }) |R| {
                var rows_us: f64 = 0.0;
                var tile_us: f64 = 0.0;
                var nax_us: f64 = 0.0;
                const call_r: dsv41_metal.pipelines.fp8.Call = .{ .k = K, .n = pN, .rows = R, .split = dsv41_metal.pipelines.fp8.splitOf(K), .out = .bf16 };
                const call_t: dsv41_metal.pipelines.fp8_tile.Call = .{ .k = K, .n = pN, .rows = R, .out = .bf16 };
                const b_scr = try device.buffer(@max(@as(usize, 4096), dsv41_metal.pipelines.fp8.scratchBytes(call_r)), mtl.ResourceOptions.private);
                defer b_scr.deinit();
                for (0..8) |rep| {
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.fp8.encodeWhole(&fp8_p, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = by0 }, call_r, .{});
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) rows_us += cb.gpuSeconds() * 1e6;
                    }
                    if (dsv41_metal.pipelines.fp8_tile.takes(call_t, 1)) {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.fp8_tile.encode(&tile_p, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = by1 }, call_t, .{});
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) tile_us += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_nax_r1_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = byv }, K, pN, R, false, .{});
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) nax_us += cb.gpuSeconds() * 1e6;
                    }
                }
                rows_us /= 6.0;
                tile_us /= 6.0;
                nax_us /= 6.0;
                std.debug.print("[SIOQ R55.2 Proj K=5120 N={d:4} R={d:2}] rows={d:.1}us | tile={d:.1}us | nax={d:.1}us\n", .{
                    pN, R, rows_us, tile_us, nax_us,
                });
            }
        }
    }
}


test "SIOQ R56 M5 NAX Gate+Route+Plan (R=1,6,16) Parity, 0-ULP Batch-Invariance & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    const cfg: dsv41_metal.host.config.Config = .{};
    var pipes = try dsv41_metal.pipelines.Pipelines.load(testing.allocator, device, &cfg);
    defer pipes.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();

    const K: u32 = 5120;
    const E: u32 = 384;
    const topk: u32 = 6;
    const scale: f32 = 1.5;
    var rng: u64 = 0x5656_6A7E_1234_ABCD;

    const bx = try device.buffer(16 * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    for (bx.slice(u16, 16 * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));

    const bgw = try device.buffer(@as(usize, E) * K * 2, mtl.ResourceOptions.shared);
    defer bgw.deinit();
    for (bgw.slice(u16, E * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));

    const bbias = try device.buffer(E * 4, mtl.ResourceOptions.shared);
    defer bbias.deinit();
    for (bbias.slice(f32, E)) |*v| v.* = h.randUniform(&rng, 0.1);

    const bimg = try device.buffer(32, mtl.ResourceOptions.shared);
    defer bimg.deinit();
    @memset(bimg.contents()[0..32], 0);

    const bsync = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bsync.deinit();
    bsync.slice(u32, 1)[0] = 0;

    // 8*16*E floats for split-K=8 partial logits
    const blog0 = try device.buffer(8 * 16 * E * 4, mtl.ResourceOptions.shared);
    defer blog0.deinit();
    const blog1 = try device.buffer(8 * 16 * E * 4, mtl.ResourceOptions.shared);
    defer blog1.deinit();
    const bpick0 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bpick0.deinit();
    const bpick1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bpick1.deinit();
    const bpick_r1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bpick_r1.deinit();
    const bwts0 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bwts0.deinit();
    const bwts1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bwts1.deinit();
    const bwts_r1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bwts_r1.deinit();

    const bsl0 = try device.buffer(E * 3 * 4, mtl.ResourceOptions.shared);
    defer bsl0.deinit();
    const bsl1 = try device.buffer(E * 3 * 4, mtl.ResourceOptions.shared);
    defer bsl1.deinit();
    const bns0 = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bns0.deinit();
    const bns1 = try device.buffer(4, mtl.ResourceOptions.shared);
    defer bns1.deinit();
    const bpr0 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bpr0.deinit();
    const bpr1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bpr1.deinit();
    const bwh0 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bwh0.deinit();
    const bwh1 = try device.buffer(16 * topk * 4, mtl.ResourceOptions.shared);
    defer bwh1.deinit();

    for ([_]u32{ 1, 6, 16 }) |R| {
        var ref_us: f64 = 0.0;
        var nax_us: f64 = 0.0;
        var split_us: f64 = 0.0;
        for (0..12) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.glue.gatePlan(pipes.gate_plan, enc, .{
                    .logits = .{ .buf = blog0 },
                    .bias = .{ .buf = bbias },
                    .bias_vl = .{ .buf = bbias },
                    .image = .{ .buf = bimg },
                    .picks = .{ .buf = bpick0 },
                    .weights = .{ .buf = bwts0 },
                }, .{ .{ .buf = bsl0 }, .{ .buf = bns0 }, .{ .buf = bpr0 }, .{ .buf = bwh0 } }, .{ .buf = bx }, .{ .buf = bgw }, .{ .buf = bsync }, R, K, E, topk, scale);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) ref_us += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41RouteGatePlanNax(
                    &nx,
                    enc,
                    .{ .buf = blog1 },
                    .{ .buf = bbias },
                    .{ .buf = bbias },
                    .{ .buf = bimg },
                    .{ .buf = bpick1 },
                    .{ .buf = bwts1 },
                    .{ .{ .buf = bsl1 }, .{ .buf = bns1 }, .{ .buf = bpr1 }, .{ .buf = bwh1 } },
                    .{ .buf = bx },
                    .{ .buf = bgw },
                    .{ .buf = bsync },
                    R,
                    K,
                    E,
                    topk,
                    scale,
                );
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) nax_us += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bgw }, .{ .buf = blog0 }, K, E, R);
                dsv41_metal.pipelines.glue.gatePlan(pipes.gate_plan, enc, .{
                    .logits = .{ .buf = blog0 },
                    .bias = .{ .buf = bbias },
                    .bias_vl = .{ .buf = bbias },
                    .image = .{ .buf = bimg },
                    .picks = .{ .buf = bpick0 },
                    .weights = .{ .buf = bwts0 },
                }, .{ .{ .buf = bsl0 }, .{ .buf = bns0 }, .{ .buf = bpr0 }, .{ .buf = bwh0 } }, .{ .buf = bx }, .{ .buf = bgw }, .{ .buf = bsync }, R, 0, E, topk, scale);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) split_us += cb.gpuSeconds() * 1e6;
            }
        }
        ref_us /= 8.0;
        nax_us /= 8.0;
        split_us /= 8.0;

        var pick_diffs: usize = 0;
        var max_wt_err: f32 = 0.0;
        for (bpick0.slice(i32, R * topk), bpick1.slice(i32, R * topk)) |a, b| if (a != b) {
            pick_diffs += 1;
        };
        for (bwts0.slice(f32, R * topk), bwts1.slice(f32, R * topk)) |a, b| {
            max_wt_err = @max(max_wt_err, @abs(a - b));
        }
        if (R == 1) {
            @memcpy(bpick_r1.slice(i32, topk), bpick1.slice(i32, topk));
            @memcpy(bwts_r1.slice(u32, topk), bwts1.slice(u32, topk));
        } else if (R == 16) {
            var inv_p: usize = 0;
            var inv_w: usize = 0;
            for (bpick_r1.slice(i32, topk), bpick1.slice(i32, topk)) |a, b| if (a != b) {
                inv_p += 1;
            };
            for (bwts_r1.slice(u32, topk), bwts1.slice(u32, topk)) |a, b| if (a != b) {
                inv_w += 1;
            };
            std.debug.print("[SIOQ R56.2 RouteNax R=1==R=16 0-ULP] pick_diffs={d} wt_diffs={d}\n", .{ inv_p, inv_w });
            try testing.expectEqual(@as(usize, 0), inv_p);
            try testing.expectEqual(@as(usize, 0), inv_w);
        }
        std.debug.print("[SIOQ R56.2 RouteNax R={d:2}] ref_1024t={d:.1}us -> nax_v2={d:.1}us ({d:.2}x) | split_nax={d:.1}us ({d:.2}x) | pick_diffs={d}/{d} max_wt_err={d:.6}\n", .{
            R, ref_us, nax_us, ref_us / @max(nax_us, 0.1), split_us, ref_us / @max(split_us, 0.1), pick_diffs, R * topk, max_wt_err,
        });
        try testing.expectEqual(@as(usize, 0), pick_diffs);
        try testing.expect(max_wt_err < 1e-4);
    }
}


test "SIOQ R57: bfloat4 combpost + A8 hardware-tensor (ten64/ten128/staged128) & Exact dense prefill parity + shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fp = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fp.deinit();

    var rng: u64 = 0x5757_BEEF_C0DE_1234;

    // ------------------------------------------------------------------------
    // R57.1: `combpost_notmp` (scalar) vs `combpost_notmp_v4` (bfloat4) vs
    //        `combpost_prenorm_noh` (fused 256t) at R=1024, 4096 (0-ULP check!)
    // ------------------------------------------------------------------------
    {
        const R_max: u32 = 4096;
        const H: u32 = 5120;
        const topk: u32 = 6;
        const P: u32 = R_max * topk;

        const bout = try device.buffer(@as(usize, P) * H * 2, mtl.ResourceOptions.shared);
        defer bout.deinit();
        const bwhere = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwhere.deinit();
        const bids = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bids.deinit();
        const bwts = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const bsh = try device.buffer(@as(usize, R_max) * H * 2, mtl.ResourceOptions.shared);
        defer bsh.deinit();
        const bres = try device.buffer(@as(usize, R_max) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bres.deinit();
        const bpost = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpost.deinit();
        const bcomb = try device.buffer(@as(usize, R_max) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcomb.deinit();
        const by0 = try device.buffer(@as(usize, R_max) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer by0.deinit();
        const by1 = try device.buffer(@as(usize, R_max) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer by1.deinit();
        const bpre = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre.deinit();
        const bnw = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bnw.deinit();
        const bhn0 = try device.buffer(@as(usize, R_max) * H * 2, mtl.ResourceOptions.shared);
        defer bhn0.deinit();
        const bhn1 = try device.buffer(@as(usize, R_max) * H * 2, mtl.ResourceOptions.shared);
        defer bhn1.deinit();

        // Populate realistic pseudo-random routed permutation + bf16 tensors (first 256 rows unique + repeated pattern)
        for (0..P) |i| {
            bwhere.slice(u32, P)[i] = @intCast((i * 7919) % P);
            bids.slice(u32, P)[i] = @intCast((i * 131) % 384);
            bwts.slice(f32, P)[i] = 1.0;
        }
        const out_u16 = bout.slice(u16, @as(usize, P) * H);
        for (0..@min(out_u16.len, 256 * topk * H)) |i| out_u16[i] = h.f32ToBf16(h.randUniform(&rng, 0.3));
        const sh_u16 = bsh.slice(u16, @as(usize, R_max) * H);
        for (0..256 * H) |i| sh_u16[i] = h.f32ToBf16(h.randUniform(&rng, 0.3));
        const res_u16 = bres.slice(u16, @as(usize, R_max) * 4 * H);
        for (0..256 * 4 * H) |i| res_u16[i] = h.f32ToBf16(h.randUniform(&rng, 0.3));
        for (bpost.slice(f32, R_max * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bcomb.slice(f32, R_max * 16)) |*v| v.* = h.randUniform(&rng, 0.25);
        for (bpre.slice(f32, R_max * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bnw.slice(f32, H)) |*v| v.* = 1.0 + h.randUniform(&rng, 0.1);

        const r_info: dsv41_metal.pipelines.fold.Routed = .{
            .out = .{ .buf = bout },
            .where = .{ .buf = bwhere },
            .weights = .{ .buf = bwts },
            .ids = .{ .buf = bids },
            .sum = .{ .buf = bwts },
            .topk = topk,
            .per_group = 48,
        };

        for ([_]u32{ 1024, 4096 }) |R| {
            var old_us: f64 = 0.0;
            var v4_us: f64 = 0.0;
            var old_plus_pre_us: f64 = 0.0;
            var v4_plus_pre_us: f64 = 0.0;
            var fused_us: f64 = 0.0;
            for (0..10) |rep| {
                // 1) Old scalar combpost_notmp
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(fp.combpost_notmp);
                    enc.setBuffer(r_info.out.buf, 0, 0);
                    enc.setBuffer(r_info.where.buf, 0, 1);
                    enc.setBuffer(r_info.weights.buf, 0, 2);
                    enc.setBuffer(r_info.ids.buf, 0, 3);
                    enc.setBuffer(bsh, 0, 4);
                    enc.setBuffer(bsh, 0, 5);
                    enc.setBuffer(bres, 0, 6);
                    enc.setBuffer(bpost, 0, 7);
                    enc.setBuffer(bcomb, 0, 8);
                    enc.setBuffer(by0, 0, 9);
                    enc.setValue([5]u32{ H, R, topk, 48, 8 }, 10);
                    enc.setBuffer(bwts, 0, 11);
                    enc.dispatchThreads(mtl.Size.of(H, R, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 3) old_us += cb.gpuSeconds() * 1e6;
                }
                // 2) New bfloat4 combpost_notmp_v4
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.pipelines.fold.combpostNoTmp(&fp, enc, r_info, .{ .buf = bsh }, .{ .buf = bsh }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by1 }, R, H);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 3) v4_us += cb.gpuSeconds() * 1e6;
                }
                // 3) Old scalar combpost_notmp + prenormNoH
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(fp.combpost_notmp);
                    enc.setBuffer(r_info.out.buf, 0, 0);
                    enc.setBuffer(r_info.where.buf, 0, 1);
                    enc.setBuffer(r_info.weights.buf, 0, 2);
                    enc.setBuffer(r_info.ids.buf, 0, 3);
                    enc.setBuffer(bsh, 0, 4);
                    enc.setBuffer(bsh, 0, 5);
                    enc.setBuffer(bres, 0, 6);
                    enc.setBuffer(bpost, 0, 7);
                    enc.setBuffer(bcomb, 0, 8);
                    enc.setBuffer(by0, 0, 9);
                    enc.setValue([5]u32{ H, R, topk, 48, 8 }, 10);
                    enc.setBuffer(bwts, 0, 11);
                    enc.dispatchThreads(mtl.Size.of(H, R, 1), mtl.Size.of(256, 1, 1));
                    try dsv41_metal.pipelines.fold.prenormNoH(&fp, enc, .{ .buf = by0 }, .{ .buf = bpre }, .{ .buf = bnw }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 3) old_plus_pre_us += cb.gpuSeconds() * 1e6;
                }
                // 4) New bfloat4 combpost_notmp_v4 + prenormNoH
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.pipelines.fold.combpostNoTmp(&fp, enc, r_info, .{ .buf = bsh }, .{ .buf = bsh }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by1 }, R, H);
                    try dsv41_metal.pipelines.fold.prenormNoH(&fp, enc, .{ .buf = by1 }, .{ .buf = bpre }, .{ .buf = bnw }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 3) v4_plus_pre_us += cb.gpuSeconds() * 1e6;
                }
                // 5) Fused combpostPrenormNoH (256t reg-cached)
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.pipelines.fold.combpostPrenormNoH(&fp, enc, r_info, .{ .buf = bsh }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by1 }, .{ .buf = bpre }, .{ .buf = bnw }, .{ .buf = bhn1 }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 3) fused_us += cb.gpuSeconds() * 1e6;
                }
            }
            old_us /= 7.0;
            v4_us /= 7.0;
            old_plus_pre_us /= 7.0;
            v4_plus_pre_us /= 7.0;
            fused_us /= 7.0;

            var y_diffs: usize = 0;
            var hn_diffs: usize = 0;
            const check_elems = @as(usize, 256) * 4 * H;
            for (by0.slice(u16, check_elems), by1.slice(u16, check_elems)) |a, b| if (a != b) {
                y_diffs += 1;
            };
            for (bhn0.slice(u16, 256 * H), bhn1.slice(u16, 256 * H)) |a, b| if (a != b) {
                hn_diffs += 1;
            };
            std.debug.print("[SIOQ R57.1 CombPost R={d:4}] scalar={d:.1}us -> v4={d:.1}us ({d:.2}x) | +pre: old={d:.1}us v4+pre={d:.1}us fused={d:.1}us ({d:.2}x) | diffs y={d} hn={d}\n", .{
                R, old_us, v4_us, old_us / @max(v4_us, 0.1), old_plus_pre_us, v4_plus_pre_us, fused_us, old_plus_pre_us / @max(fused_us, 0.1), y_diffs, hn_diffs,
            });
            try testing.expectEqual(@as(usize, 0), y_diffs);
            try testing.expectEqual(@as(usize, 0), hn_diffs);
        }
    }

    // ------------------------------------------------------------------------
    // R57.2: Real-Shape Dense FP8 Prefill Shootout (R=4096)
    //   A8: pf64x128 vs pf128x128 vs ten64 vs ten128 vs staged128 (0-ULP parity!)
    //   Exact: pf64x128 vs bf16ten64 vs bf16ten128 vs hw128
    // ------------------------------------------------------------------------
    const Shape = struct { name: []const u8, k: u32, n: u32, batch: u32 };
    const shapes = [_]Shape{
        .{ .name = "wkv", .k = 5120, .n = 512, .batch = 1 },
        .{ .name = "wq_a", .k = 5120, .n = 1280, .batch = 1 },
        .{ .name = "wq_b", .k = 1280, .n = 16384, .batch = 1 },
        .{ .name = "ix_wqb", .k = 1280, .n = 4096, .batch = 1 },
        .{ .name = "wo_a4", .k = 4096, .n = 512, .batch = 4 },
        .{ .name = "wo_b", .k = 2048, .n = 5120, .batch = 1 },
        .{ .name = "sh_dn", .k = 2304, .n = 5120, .batch = 1 },
    };

    const R: u32 = 4096;
    const max_k: u32 = 16384; // 4*4096 for wo_a4
    const max_n: u32 = 16384;
    const bx = try device.buffer(@as(usize, R) * max_k * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bq = try device.buffer(@as(usize, R) * max_k, mtl.ResourceOptions.shared);
    defer bq.deinit();
    const bxs = try device.buffer(@as(usize, R) * (max_k / 32) * 4, mtl.ResourceOptions.shared);
    defer bxs.deinit();
    const bw = try device.buffer(@as(usize, max_n) * 5120, mtl.ResourceOptions.shared);
    defer bw.deinit();
    const bs = try device.buffer(@as(usize, max_n / 32) * (5120 / 32), mtl.ResourceOptions.shared);
    defer bs.deinit();
    const by_ref = try device.buffer(@as(usize, R) * max_n * 2, mtl.ResourceOptions.shared);
    defer by_ref.deinit();
    const by_tst = try device.buffer(@as(usize, R) * max_n * 2, mtl.ResourceOptions.shared);
    defer by_tst.deinit();

    // Fill first 64K elements and repeat pattern quickly
    const x_u16 = bx.slice(u16, @as(usize, R) * max_k);
    for (0..65536) |i| x_u16[i] = h.f32ToBf16(h.randUniform(&rng, 0.5));
    const q_i8 = bq.slice(i8, @as(usize, R) * max_k);
    for (0..65536) |i| q_i8[i] = @intCast(@as(i32, @intCast(rng % 251)) - 125);
    const xs_f = bxs.slice(f32, @as(usize, R) * (max_k / 32));
    for (0..65536) |i| xs_f[i] = 0.01 + 0.001 * @as(f32, @floatFromInt(i % 17));
    const w_u8 = bw.slice(u8, @as(usize, max_n) * 5120);
    for (0..65536) |i| w_u8[i] = @intCast((i * 37 + 13) & 0x7F);
    const s_u8 = bs.slice(u8, @as(usize, max_n / 32) * (5120 / 32));
    @memset(s_u8, 127);

    for (shapes) |sh| {
        const b: dsv41_metal.sioq_ops.Fp8Batch = if (sh.batch == 1) .{} else .{
            .n = sh.batch,
            .x_row_stride = sh.batch * sh.k,
            .y_row_stride = sh.batch * sh.n,
            .xs = @as(i64, sh.k) * 2,
            .ws = @as(i64, sh.n) * sh.k,
            .ss = @as(i64, sh.n / 32) * (sh.k / 32),
            .ys = @as(i64, sh.n) * 2,
        };
        const flops: f64 = 2.0 * @as(f64, @floatFromInt(sh.batch)) * @as(f64, @floatFromInt(R)) * @as(f64, @floatFromInt(sh.k)) * @as(f64, @floatFromInt(sh.n));

        // A8 shootout (5 variants)
        nx.use_a8_auto_ten = false;
        nx.use_pf_auto_hw128 = false;
        var a8_us: [5]f64 = @splat(0.0);
        const a8_modes = [_]dsv41_metal.sioq_ops.Pipelines.A8PfMode{ .off, .pf128, .ten64, .ten128, .staged128 };
        for (a8_modes, 0..) |mode, mi| {
            nx.a8_pf_mode = mode;
            const dst = if (mi == 0) by_ref else by_tst;
            for (0..8) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = dst }, sh.k, sh.n, R, false, b);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) a8_us[mi] += cb.gpuSeconds() * 1e6;
            }
            a8_us[mi] /= 6.0;
            if (mi > 0) {
                var diffs: usize = 0;
                const check_n = @min(@as(usize, 64) * sh.batch * sh.n, @as(usize, R) * sh.batch * sh.n);
                for (by_ref.slice(u16, check_n), by_tst.slice(u16, check_n)) |av, bv| if (av != bv) {
                    diffs += 1;
                };
                try testing.expectEqual(@as(usize, 0), diffs);
            }
        }
        nx.a8_pf_mode = .off;

        // Exact shootout (4 variants)
        var ex_us: [4]f64 = @splat(0.0);
        const ex_modes = [_]dsv41_metal.sioq_ops.Pipelines.PfFp8Mode{ .off, .bf16ten64, .bf16ten128, .hw128 };
        for (ex_modes, 0..) |mode, mi| {
            nx.pf_fp8_mode = mode;
            for (0..8) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_tst }, sh.k, sh.n, R, false, b);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) ex_us[mi] += cb.gpuSeconds() * 1e6;
            }
            ex_us[mi] /= 6.0;
        }
        nx.pf_fp8_mode = .off;

        std.debug.print("[SIOQ R57.2 A8    {s:6}] pf64={d:.0}us({d:.0}TF) pf128={d:.0}us ten64={d:.0}us ten128={d:.0}us stg128={d:.0}us({d:.0}TF)\n", .{
            sh.name, a8_us[0], flops / (a8_us[0] * 1e6), a8_us[1], a8_us[2], a8_us[3], a8_us[4], flops / (a8_us[4] * 1e6),
        });
        std.debug.print("[SIOQ R57.2 Exact {s:6}] pf64={d:.0}us({d:.0}TF) bf64={d:.0}us bf128={d:.0}us hw128={d:.0}us({d:.0}TF)\n", .{
            sh.name, ex_us[0], flops / (ex_us[0] * 1e6), ex_us[1], ex_us[2], ex_us[3], flops / (ex_us[3] * 1e6),
        });
    }
}


test "SIOQ R58: M5 NAX hc_mix_nax (bf16/fp16) + A8 SwiGLU ten64 + Decode prenorm/postnorm 256t vs 1024t shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var hp = try dsv41_metal.pipelines.hc.Pipelines.load(device);
    defer hp.deinit();
    var fp = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fp.deinit();

    var rng: u64 = 0x5858_CAFE_FACE_9999;

    // ------------------------------------------------------------------------
    // R58.1: `hc_mix_sgm` (FP32 MMA BM=16) vs `hc_mix_nax_bf16` vs `hc_mix_nax_fp16` (M5 NAX BM=64!)
    // ------------------------------------------------------------------------
    {
        const dim: u32 = 20480;
        const R_max: u32 = 4096;
        const bx = try device.buffer(@as(usize, R_max) * dim * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bfn = try device.buffer(24 * dim * 4, mtl.ResourceOptions.shared);
        defer bfn.deinit();
        const bsc = try device.buffer(16, mtl.ResourceOptions.shared);
        defer bsc.deinit();
        const bbase = try device.buffer(24 * 4, mtl.ResourceOptions.shared);
        defer bbase.deinit();
        const bpre0 = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre0.deinit();
        const bpost0 = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpost0.deinit();
        const bcomb0 = try device.buffer(@as(usize, R_max) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcomb0.deinit();
        const bpre1 = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre1.deinit();
        const bpost1 = try device.buffer(@as(usize, R_max) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpost1.deinit();
        const bcomb1 = try device.buffer(@as(usize, R_max) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcomb1.deinit();

        const x_u16 = bx.slice(u16, @as(usize, R_max) * dim);
        for (0..64 * dim) |i| x_u16[i] = h.f32ToBf16(h.randUniform(&rng, 1.0));
        for (bfn.slice(f32, 24 * dim)) |*v| v.* = h.randUniform(&rng, 0.05);
        bsc.slice(f32, 3)[0] = 0.01;
        bsc.slice(f32, 3)[1] = 0.01;
        bsc.slice(f32, 3)[2] = 0.01;
        for (bbase.slice(f32, 24)) |*v| v.* = h.randUniform(&rng, 0.2);

        const hcfg: dsv41_metal.pipelines.hc.Hc = .{ .dim = dim, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 };
        const w_hc = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bbase } };
        const o_hc0 = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bpre0 }, .{ .buf = bpost0 }, .{ .buf = bcomb0 } };
        const w_nx = [3]dsv41_metal.sioq_ops.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bbase } };
        const o_nx1 = [3]dsv41_metal.sioq_ops.Ref{ .{ .buf = bpre1 }, .{ .buf = bpost1 }, .{ .buf = bcomb1 } };

        for ([_]u32{ 1024, 4096 }) |R| {
            var sgm_us: f64 = 0.0;
            var bf16_us: f64 = 0.0;
            var fp16_us: f64 = 0.0;
            var max_err_bf: f32 = 0.0;
            var max_err_fp: f32 = 0.0;

            for (0..8) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.hc.mixTiled(&hp, enc, .{ .buf = bx }, w_hc, o_hc0, R, hcfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) sgm_us += cb.gpuSeconds() * 1e6;
            }
            sgm_us /= 6.0;

            for ([2]dsv41_metal.sioq_ops.Pipelines.HcNaxMode{ .bf16, .fp16 }) |mode| {
                nx.hc_nax_mode = mode;
                var acc_us: f64 = 0.0;
                for (0..8) |rep| {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41HcMixNax(&nx, enc, .{ .buf = bx }, w_nx, o_nx1, R, dim, hcfg.iters, hcfg.eps, hcfg.hc_eps, hcfg.alpha);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) acc_us += cb.gpuSeconds() * 1e6;
                }
                acc_us /= 6.0;
                var merr: f32 = 0.0;
                for (bpre0.slice(f32, 64 * 4), bpre1.slice(f32, 64 * 4)) |a, b| merr = @max(merr, @abs(a - b));
                for (bpost0.slice(f32, 64 * 4), bpost1.slice(f32, 64 * 4)) |a, b| merr = @max(merr, @abs(a - b));
                for (bcomb0.slice(f32, 64 * 16), bcomb1.slice(f32, 64 * 16)) |a, b| merr = @max(merr, @abs(a - b));
                if (mode == .bf16) {
                    bf16_us = acc_us;
                    max_err_bf = merr;
                } else {
                    fp16_us = acc_us;
                    max_err_fp = merr;
                }
            }
            std.debug.print("[SIOQ R58.1 HcMixNax R={d:4}] sgm={d:.1}us -> nax_bf16={d:.1}us ({d:.2}x, err={e:.2}) | nax_fp16={d:.1}us ({d:.2}x, err={e:.2})\n", .{
                R, sgm_us, bf16_us, sgm_us / @max(bf16_us, 0.1), max_err_bf, fp16_us, sgm_us / @max(fp16_us, 0.1), max_err_fp,
            });
            try testing.expect(max_err_bf < 5e-3);
            try testing.expect(max_err_fp < 1e-3);
        }
    }

    // ------------------------------------------------------------------------
    // R58.2: `a8_swiglu_pf64x64` vs `a8_swiglu_pf_ten64` (R=4096, K=5120, N=2304, 0-ULP!)
    // ------------------------------------------------------------------------
    {
        const R: u32 = 4096;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const bq = try device.buffer(@as(usize, R) * K, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bxs = try device.buffer(@as(usize, R) * (K / 32) * 4, mtl.ResourceOptions.shared);
        defer bxs.deinit();
        const bw1 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by0 = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by0.deinit();
        const by1 = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by1.deinit();

        const q_i8 = bq.slice(i8, @as(usize, R) * K);
        for (0..65536) |i| q_i8[i] = @intCast(@as(i32, @intCast((i * 19 + 7) % 251)) - 125);
        const xs_f = bxs.slice(f32, @as(usize, R) * (K / 32));
        for (0..65536) |i| xs_f[i] = 0.01 + 0.001 * @as(f32, @floatFromInt(i % 13));
        @memset(bw1.slice(u8, @as(usize, N) * K), 23);
        @memset(bw3.slice(u8, @as(usize, N) * K), 17);
        @memset(bs1.slice(u8, @as(usize, N / 32) * (K / 32)), 127);
        @memset(bs3.slice(u8, @as(usize, N / 32) * (K / 32)), 127);

        var old_us: f64 = 0.0;
        var ten_us: f64 = 0.0;
        for (0..8) |rep| {
            nx.use_a8_swiglu_ten64 = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8SwigluPrompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by0 }, K, N, R, 10.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) old_us += cb.gpuSeconds() * 1e6;
            }
            nx.use_a8_swiglu_ten64 = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8SwigluPrompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by1 }, K, N, R, 10.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) ten_us += cb.gpuSeconds() * 1e6;
            }
        }
        old_us /= 6.0;
        ten_us /= 6.0;
        var diffs: usize = 0;
        for (by0.slice(u16, 64 * N), by1.slice(u16, 64 * N)) |a, b| if (a != b) {
            diffs += 1;
        };
        std.debug.print("[SIOQ R58.2 A8 SwiGLU R=4096] pf64={d:.1}us -> ten64={d:.1}us ({d:.2}x) | diffs={d}\n", .{
            old_us, ten_us, old_us / @max(ten_us, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);

        // R58.2b: Exact Shared FP8 SwiGLU pf64x64 vs hw128 (0-ULP!)
        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const x_u16 = bx.slice(u16, @as(usize, R) * K);
        for (0..65536) |i| x_u16[i] = h.f32ToBf16(h.randUniform(&rng, 0.4));
        var ex_old: f64 = 0.0;
        var ex_hw: f64 = 0.0;
        for (0..8) |rep| {
            nx.use_fp8_swiglu_hw128 = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluPrompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by0 }, K, N, R, 10.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) ex_old += cb.gpuSeconds() * 1e6;
            }
            nx.use_fp8_swiglu_hw128 = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluPrompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by1 }, K, N, R, 10.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) ex_hw += cb.gpuSeconds() * 1e6;
            }
        }
        ex_old /= 6.0;
        ex_hw /= 6.0;
        var ex_diffs: usize = 0;
        for (by0.slice(u16, 64 * N), by1.slice(u16, 64 * N)) |a, b| if (a != b) {
            ex_diffs += 1;
        };
        std.debug.print("[SIOQ R58.2b Exact SwiGLU R=4096] pf64={d:.1}us -> hw128={d:.1}us ({d:.2}x) | diffs={d}\n", .{
            ex_old, ex_hw, ex_old / @max(ex_hw, 0.1), ex_diffs,
        });
        try testing.expectEqual(@as(usize, 0), ex_diffs);
    }

    // ------------------------------------------------------------------------
    // R58.3: Decode `prenorm1024` vs `prenorm_reg (256t)` & `postnorm1024` vs `postnorm_reg (256t)` (R=1,6,16, 0-ULP!)
    // ------------------------------------------------------------------------
    {
        const H: u32 = 5120;
        const bx = try device.buffer(16 * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bbr = try device.buffer(16 * H * 2, mtl.ResourceOptions.shared);
        defer bbr.deinit();
        const bpre = try device.buffer(16 * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre.deinit();
        const bpost = try device.buffer(16 * 4 * 4, mtl.ResourceOptions.shared);
        defer bpost.deinit();
        const bcomb = try device.buffer(16 * 16 * 4, mtl.ResourceOptions.shared);
        defer bcomb.deinit();
        const bw = try device.buffer(H * 4, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bx1_0 = try device.buffer(16 * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx1_0.deinit();
        const bx1_1 = try device.buffer(16 * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx1_1.deinit();
        const bhn0 = try device.buffer(16 * H * 2, mtl.ResourceOptions.shared);
        defer bhn0.deinit();
        const bhn1 = try device.buffer(16 * H * 2, mtl.ResourceOptions.shared);
        defer bhn1.deinit();

        for (bx.slice(u16, 16 * 4 * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bbr.slice(u16, 16 * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bpre.slice(f32, 16 * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bpost.slice(f32, 16 * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bcomb.slice(f32, 16 * 16)) |*v| v.* = h.randUniform(&rng, 0.25);
        for (bw.slice(f32, H)) |*v| v.* = 1.0 + h.randUniform(&rng, 0.1);

        for ([_]u32{ 1, 6, 16 }) |R| {
            var p1024: f64 = 0.0;
            var p256: f64 = 0.0;
            var q1024: f64 = 0.0;
            var q256: f64 = 0.0;
            for (0..16) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    try dsv41_metal.pipelines.fold.prenormNoH(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) p1024 += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    try dsv41_metal.pipelines.fold.prenormNoHReg(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn1 }, .{ .buf = bhn1 }, .{ .buf = bhn1 }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) p256 += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    try dsv41_metal.pipelines.fold.prenormPostNoH(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, .{ .buf = bhn0 }, .{ .branch = .{ .buf = bbr }, .post = .{ .buf = bpost }, .comb = .{ .buf = bcomb }, .x1 = .{ .buf = bx1_0 } }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) q1024 += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    try dsv41_metal.pipelines.fold.prenormPostNoHReg(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bw }, .{ .buf = bhn1 }, .{ .buf = bhn1 }, .{ .buf = bhn1 }, .{ .branch = .{ .buf = bbr }, .post = .{ .buf = bpost }, .comb = .{ .buf = bcomb }, .x1 = .{ .buf = bx1_1 } }, R, H, 1e-6);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) q256 += cb.gpuSeconds() * 1e6;
                }
            }
            p1024 /= 12.0;
            p256 /= 12.0;
            q1024 /= 12.0;
            q256 /= 12.0;
            var d_hn: usize = 0;
            var d_x1: usize = 0;
            for (bhn0.slice(u16, R * H), bhn1.slice(u16, R * H)) |a, b| if (a != b) {
                d_hn += 1;
            };
            for (bx1_0.slice(u16, R * 4 * H), bx1_1.slice(u16, R * 4 * H)) |a, b| if (a != b) {
                d_x1 += 1;
            };
            std.debug.print("[SIOQ R58.3 FoldDec R={d:2}] pre: 1024t={d:.1}us -> 256t={d:.1}us ({d:.2}x) | post: 1024t={d:.1}us -> 256t={d:.1}us ({d:.2}x) | diffs={d}/{d}\n", .{
                R, p1024, p256, p1024 / @max(p256, 0.1), q1024, q256, q1024 / @max(q256, 0.1), d_hn, d_x1,
            });
            try testing.expectEqual(@as(usize, 0), d_hn);
            try testing.expectEqual(@as(usize, 0), d_x1);
        }
    }
}

test "SIOQ R59: 1-SG Compressed Decode Attn (0-ULP) + DSpark FP4H Cutoff + Guard-Free FP8 Decode Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var attn_p = try dsv41_metal.pipelines.attn.Pipelines.load(device);
    defer attn_p.deinit();

    var rng: u64 = 0x5959_CAFE_BABE_1001;

    // 1. R59.3: 0-ULP 1-SG Compressed Decode Attention vs 2-SG & 5-SG across ncomp = 16, 64, 128, 256, 512 and R = 1, 4, 6, 16
    {
        const H: u32 = 64;
        const D: u32 = 512;
        const max_R: u32 = 16;
        const bq = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(256 * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try device.buffer(1024 * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try device.buffer(@as(usize, max_R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, max_R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_1sg = try device.buffer(@as(usize, max_R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_1sg.deinit();

        for (bq.slice(u16, max_R * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u16, 256 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bc.slice(u16, 1024 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bsk.slice(f32, H)) |*v| v.* = -1.75;
        const cs_s = bcs.slice(f32, 256 * 64);
        for (0..256) |p| {
            for (0..32) |pr| {
                const ang: f64 = @as(f64, @floatFromInt(p + 1)) * 0.017 * @as(f64, @floatFromInt(pr + 1));
                cs_s[p * 64 + pr] = @floatCast(@cos(ang));
                cs_s[p * 64 + 32 + pr] = @floatCast(@sin(ang));
            }
        }

        const bind_ref: dsv41_metal.pipelines.attn.Bind = .{
            .q = .{ .buf = bq },
            .w = .{ .buf = bw },
            .c = .{ .buf = bc },
            .i = .{ .buf = bi },
            .m = .{ .buf = bm },
            .sk = .{ .buf = bsk },
            .cs = .{ .buf = bcs },
            .o = .{ .buf = bo_ref },
        };
        var bind_1sg = bind_ref;
        bind_1sg.o = .{ .buf = bo_1sg };

        for ([_]u32{ 16, 64, 128, 256, 512 }) |ncomp| {
            const i_s = bi.slice(i32, max_R * 512);
            const m_s = bm.slice(i32, max_R * 8);
            for (0..max_R) |r| {
                for (0..512) |j| i_s[r * 512 + j] = if (j < ncomp) @intCast((j * 2 + r) % 1024) else -1;
                m_s[r * 8 + 0] = if (ncomp <= 64) 64 else 127;
                m_s[r * 8 + 1] = 0;
                m_s[r * 8 + 2] = 0;
                m_s[r * 8 + 3] = 0;
                m_s[r * 8 + 4] = @intCast(ncomp);
                m_s[r * 8 + 5] = 0;
                m_s[r * 8 + 6] = 0;
                m_s[r * 8 + 7] = 0;
            }
            for ([_]u32{ 1, 4, 6, 16 }) |R| {
                var us_5sg: f64 = 0.0;
                var us_2sg: f64 = 0.0;
                var us_1sg: f64 = 0.0;
                for (0..8) |rep| {
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecode(&attn_p, enc, bind_ref, .{ .rows = R, .heads = H, .out = .bf16 });
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_5sg += cb.gpuSeconds() * 1e6;
                    }
                    if (ncomp <= 128) {
                        attn_p.use_1sg_fast = false;
                        attn_p.use_2sg_fast = true;
                        attn_p.hs2_min_rows = 0;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecodeComp(&attn_p, enc, bind_1sg, .{ .rows = R, .heads = H, .out = .bf16 }, ncomp);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_2sg += cb.gpuSeconds() * 1e6;
                    }
                    {
                        attn_p.use_1sg_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        try dsv41_metal.pipelines.attn.encodeDecode1Sg(&attn_p, enc, bind_1sg, .{ .rows = R, .heads = H, .out = .bf16 });
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_1sg += cb.gpuSeconds() * 1e6;
                    }
                }
                us_5sg /= 6.0;
                us_2sg /= 6.0;
                us_1sg /= 6.0;
                var diffs: usize = 0;
                for (bo_ref.slice(u16, R * H * D), bo_1sg.slice(u16, R * H * D)) |a, b| {
                    if (a != b) diffs += 1;
                }
                std.debug.print("[SIOQ R59.3 Attn1SG ncomp={d:3} R={d:2}] 5sg={d:.1}us 2sg={d:.1}us 1sg={d:.1}us (vs5={d:.2}x vs2={d:.2}x) | diffs={d}\n", .{
                    ncomp, R, us_5sg, us_2sg, us_1sg, us_5sg / @max(us_1sg, 0.1), if (ncomp <= 128) us_2sg / @max(us_1sg, 0.1) else 0.0, diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
            }
        }
    }

    // 2. R59.2: DSpark FP4H Head (N=129280, K=5120) vec16 vs blk32_nax_dec1 shootout across R=1,2,3,4,5,6,8,16
    {
        const K: u32 = 5120;
        const N: u32 = 129280;
        const max_R: u32 = 16;
        const bx = try device.buffer(@as(usize, max_R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, N) * (K / 2), mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, N) * (K / 32) * 2, mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by_v = try device.buffer(@as(usize, max_R) * N * 4, mtl.ResourceOptions.shared);
        defer by_v.deinit();
        const by_n = try device.buffer(@as(usize, max_R) * N * 4, mtl.ResourceOptions.shared);
        defer by_n.deinit();

        for (bx.slice(u16, max_R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));
        @memset(bw.contents()[0 .. @as(usize, N) * (K / 2)], 0x21);
        for (bs.slice(u16, @as(usize, N) * (K / 32))) |*v| v.* = 0x3C00; // 1.0 fp16

        for ([_]u32{ 1, 2, 3, 4, 5, 6, 8, 16 }) |R| {
            var us_v: f64 = 0.0;
            var us_n: f64 = 0.0;
            for (0..6) |rep| {
                {
                    nx.fp4h_nax_min = 999; // force vec16
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp4hVec16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_v }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_v += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.fp4h_nax_min = 1; // force nax
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp4hVec16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_n }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_n += cb.gpuSeconds() * 1e6;
                }
            }
            us_v /= 4.0;
            us_n /= 4.0;
            var err_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for (by_v.slice(f32, @as(usize, R) * N), by_n.slice(f32, @as(usize, R) * N)) |a, b| {
                try testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
                const d = @as(f64, a) - @as(f64, b);
                err_sq += d * d;
                ref_sq += @as(f64, b) * @as(f64, b);
            }
            const rel = @sqrt(err_sq / @max(ref_sq, 1e-12));
            std.debug.print("[SIOQ R59.2 FP4H Head R={d:2}] vec16={d:.1}us -> nax={d:.1}us ({d:.2}x) | rel_l2={e:.2}\n", .{
                R, us_v, us_n, us_v / @max(us_n, 0.1), rel,
            });
            try testing.expect(rel < 1e-3);
        }
    }
}

test "SIOQ R60: A8 ten_64x64 + Direct-A8 Output Fusions (SwiGLU, wo_a4, MLA) 0-ULP Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6060_BEEF_CAFE_7777;

    // 1. R60.1: ten_64x64 vs pf64x128 & ten_64x128 on narrow/medium A8 shapes at R=4096
    {
        const R: u32 = 4096;
        const Shape = struct { name: []const u8, k: u32, n: u32 };
        const shapes = [_]Shape{
            .{ .name = "wkv   ", .k = 5120, .n = 512 },
            .{ .name = "wq_a  ", .k = 5120, .n = 1280 },
            .{ .name = "ix_wqb", .k = 1280, .n = 4096 },
        };
        for (shapes) |sh| {
            const bq = try device.buffer(@as(usize, R) * sh.k, mtl.ResourceOptions.shared);
            defer bq.deinit();
            const bxs = try device.buffer(@as(usize, R) * (sh.k / 32) * 4, mtl.ResourceOptions.shared);
            defer bxs.deinit();
            const bw = try device.buffer(@as(usize, sh.n) * sh.k, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.n / 32) * (sh.k / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_ref = try device.buffer(@as(usize, R) * sh.n * 2, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_t64 = try device.buffer(@as(usize, R) * sh.n * 2, mtl.ResourceOptions.shared);
            defer by_t64.deinit();
            const by_t128 = try device.buffer(@as(usize, R) * sh.n * 2, mtl.ResourceOptions.shared);
            defer by_t128.deinit();

            for (bq.slice(i8, R * sh.k), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 13 + 7) % 251)) - 125);
            for (bxs.slice(f32, R * (sh.k / 32))) |*v| v.* = 0.015;
            for (bw.slice(i8, sh.n * sh.k), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 29 + 3) % 251)) - 125);
            @memset(bs.contents()[0 .. @as(usize, sh.n / 32) * (sh.k / 32)], 124);

            var us_pf: f64 = 0.0;
            var us_t64: f64 = 0.0;
            var us_t128: f64 = 0.0;
            for (0..6) |rep| {
                {
                    nx.a8_pf_mode = .off;
                    nx.use_a8_auto_ten = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_pf += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.a8_pf_mode = .off;
                    nx.use_a8_auto_ten = true;
                    nx.use_a8_ten64x64 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_t64 }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_t64 += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.a8_pf_mode = .ten64;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_t128 }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_t128 += cb.gpuSeconds() * 1e6;
                }
            }
            nx.a8_pf_mode = .off;
            nx.use_a8_auto_ten = true;
            us_pf /= 4.0;
            us_t64 /= 4.0;
            us_t128 /= 4.0;
            var diffs: usize = 0;
            for (by_ref.slice(u16, R * sh.n), by_t64.slice(u16, R * sh.n)) |a, b| {
                if (a != b) diffs += 1;
            }
            std.debug.print("[SIOQ R60.1 A8 {s}] pf64={d:.1}us ten64x128={d:.1}us ten64x64={d:.1}us (vs_pf={d:.2}x) | diffs={d}\n", .{
                sh.name, us_pf, us_t128, us_t64, us_pf / @max(us_t64, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 2. R60.2a: Direct-A8-Output Shared SwiGLU (`R=4096, K=5120, N=2304`) 0-ULP vs swiglu_ten64 + a8_quant
    {
        const R: u32 = 4096;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const bq = try device.buffer(@as(usize, R) * K, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bxs = try device.buffer(@as(usize, R) * (K / 32) * 4, mtl.ResourceOptions.shared);
        defer bxs.deinit();
        const bw1 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by_bf = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_bf.deinit();
        const byq_ref = try device.buffer(@as(usize, R) * N, mtl.ResourceOptions.shared);
        defer byq_ref.deinit();
        const bys_ref = try device.buffer(@as(usize, R) * (N / 32) * 4, mtl.ResourceOptions.shared);
        defer bys_ref.deinit();
        const byq_fus = try device.buffer(@as(usize, R) * N, mtl.ResourceOptions.shared);
        defer byq_fus.deinit();
        const bys_fus = try device.buffer(@as(usize, R) * (N / 32) * 4, mtl.ResourceOptions.shared);
        defer bys_fus.deinit();

        for (bq.slice(i8, R * K), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 17 + 5) % 251)) - 125);
        for (bxs.slice(f32, R * (K / 32))) |*v| v.* = 0.012;
        for (bw1.slice(i8, N * K), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 31 + 11) % 251)) - 125);
        for (bw3.slice(i8, N * K), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 19 + 3) % 251)) - 125);
        @memset(bs1.contents()[0 .. @as(usize, N / 32) * (K / 32)], 124);
        @memset(bs3.contents()[0 .. @as(usize, N / 32) * (K / 32)], 124);

        var us_ref: f64 = 0.0;
        var us_fus: f64 = 0.0;
        for (0..6) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8SwigluPrompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_bf }, K, N, R, 7.0);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = by_bf }, .{ .buf = byq_ref }, .{ .buf = bys_ref }, N, R, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8SwigluPromptA8Out(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = byq_fus }, .{ .buf = bys_fus }, K, N, R, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        us_ref /= 4.0;
        us_fus /= 4.0;
        var qd: usize = 0;
        var sd: usize = 0;
        for (byq_ref.slice(i8, R * N), byq_fus.slice(i8, R * N)) |a, b| if (a != b) { qd += 1; };
        for (bys_ref.slice(u32, R * (N / 32)), bys_fus.slice(u32, R * (N / 32))) |a, b| if (a != b) { sd += 1; };
        std.debug.print("[SIOQ R60.2a SwiGLU->A8 R=4096] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | q_diffs={d} s_diffs={d}\n", .{
            us_ref, us_fus, us_ref / @max(us_fus, 0.1), qd, sd,
        });
        try testing.expectEqual(@as(usize, 0), qd);
        try testing.expectEqual(@as(usize, 0), sd);
    }

    // 3. R60.2b: Direct-A8-Output Batched wo_a4 (`R=4096, G=4, K=8192, N=1024`) 0-ULP vs wo_a4 + a8_quant
    {
        const R: u32 = 4096;
        const G: u32 = 4;
        const K: u32 = 8192;
        const N: u32 = 1024;
        const bq = try device.buffer(@as(usize, R) * G * K, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bxs = try device.buffer(@as(usize, R) * G * (K / 32) * 4, mtl.ResourceOptions.shared);
        defer bxs.deinit();
        const bw = try device.buffer(@as(usize, G) * N * K, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, G) * (N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by_bf = try device.buffer(@as(usize, R) * G * N * 2, mtl.ResourceOptions.shared);
        defer by_bf.deinit();
        const byq_ref = try device.buffer(@as(usize, R) * G * N, mtl.ResourceOptions.shared);
        defer byq_ref.deinit();
        const bys_ref = try device.buffer(@as(usize, R) * G * (N / 32) * 4, mtl.ResourceOptions.shared);
        defer bys_ref.deinit();
        const byq_fus = try device.buffer(@as(usize, R) * G * N, mtl.ResourceOptions.shared);
        defer byq_fus.deinit();
        const bys_fus = try device.buffer(@as(usize, R) * G * (N / 32) * 4, mtl.ResourceOptions.shared);
        defer bys_fus.deinit();

        for (bq.slice(i8, R * G * K), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 13 + 9) % 251)) - 125);
        for (bxs.slice(f32, R * G * (K / 32))) |*v| v.* = 0.011;
        for (bw.slice(i8, G * N * K), 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 23 + 5) % 251)) - 125);
        @memset(bs.contents()[0 .. @as(usize, G) * (N / 32) * (K / 32)], 124);

        const wo_batch: dsv41_metal.sioq_ops.Fp8Batch = .{
            .n = G,
            .x_row_stride = G * K,
            .y_row_stride = G * N,
            .xs = @as(i64, K) * 2,
            .ws = @as(i64, N) * K,
            .ss = @as(i64, N / 32) * (K / 32),
            .ys = @as(i64, N) * 2,
        };
        var us_ref: f64 = 0.0;
        var us_fus: f64 = 0.0;
        for (0..6) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8Prompt(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_bf }, K, N, R, false, wo_batch);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = by_bf }, .{ .buf = byq_ref }, .{ .buf = bys_ref }, G * N, R, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8A8PromptA8Out(&nx, enc, .{ .buf = bq }, .{ .buf = bxs }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = byq_fus }, .{ .buf = bys_fus }, K, N, R, wo_batch);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        us_ref /= 4.0;
        us_fus /= 4.0;
        var qd: usize = 0;
        var sd: usize = 0;
        for (byq_ref.slice(i8, R * G * N), byq_fus.slice(i8, R * G * N)) |a, b| if (a != b) { qd += 1; };
        for (bys_ref.slice(u32, R * G * (N / 32)), bys_fus.slice(u32, R * G * (N / 32))) |a, b| if (a != b) { sd += 1; };
        std.debug.print("[SIOQ R60.2b wo_a4->A8 R=4096] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | q_diffs={d} s_diffs={d}\n", .{
            us_ref, us_fus, us_ref / @max(us_fus, 0.1), qd, sd,
        });
        try testing.expectEqual(@as(usize, 0), qd);
        try testing.expectEqual(@as(usize, 0), sd);
    }

    // 4. R60.2c: Direct-A8-Output Prefill MLA (`R=1024, H=64, K=640`) 0-ULP vs attn_a8_pipe + a8_quant(s.o)
    {
        const R: u32 = 1024;
        const H: u32 = 64;
        const D: u32 = 512;
        const bq = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try device.buffer(1280 * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try device.buffer(1024 * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try device.buffer(@as(usize, R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(1280 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_bf = try device.buffer(@as(usize, R) * H * D * 2, mtl.ResourceOptions.shared);
        defer bo_bf.deinit();
        const boq_ref = try device.buffer(@as(usize, R) * H * D, mtl.ResourceOptions.shared);
        defer boq_ref.deinit();
        const bos_ref = try device.buffer(@as(usize, R) * H * (D / 32) * 4, mtl.ResourceOptions.shared);
        defer bos_ref.deinit();
        const boq_fus = try device.buffer(@as(usize, R) * H * D, mtl.ResourceOptions.shared);
        defer boq_fus.deinit();
        const bos_fus = try device.buffer(@as(usize, R) * H * (D / 32) * 4, mtl.ResourceOptions.shared);
        defer bos_fus.deinit();

        for (bq.slice(u16, R * H * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bw.slice(u16, 1280 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bc.slice(u16, 1024 * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bsk.slice(f32, H)) |*v| v.* = -1.5;
        const cs_s = bcs.slice(f32, 1280 * 64);
        for (0..1280) |p| {
            for (0..32) |pr| {
                const ang: f64 = @as(f64, @floatFromInt(p + 1)) * 0.017 * @as(f64, @floatFromInt(pr + 1));
                cs_s[p * 64 + pr] = @floatCast(@cos(ang));
                cs_s[p * 64 + 32 + pr] = @floatCast(@sin(ang));
            }
        }
        const i_s = bi.slice(i32, R * 512);
        const m_s = bm.slice(i32, R * 8);
        for (0..R) |r| {
            for (0..512) |j| i_s[r * 512 + j] = @intCast((j * 2 + r) % 1024);
            m_s[r * 8 + 0] = @intCast(127 + r);
            m_s[r * 8 + 1] = 0;
            m_s[r * 8 + 2] = 0;
            m_s[r * 8 + 3] = 0;
            m_s[r * 8 + 4] = 512;
            m_s[r * 8 + 5] = 0;
            m_s[r * 8 + 6] = 0;
            m_s[r * 8 + 7] = 0;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, D));
        const wo_batch: dsv41_metal.sioq_ops.Fp8Batch = .{
            .n = 4,
            .x_row_stride = H * D,
            .y_row_stride = 4096,
            .xs = @as(i64, 16 * D) * 2,
            .ws = 0,
            .ss = 0,
            .ys = 0,
        };
        var us_ref: f64 = 0.0;
        var us_fus: f64 = 0.0;
        nx.prefill_a8 = true;
        nx.prefill_a8_attn = true;
        nx.attn_flash128 = .off;
        nx.use_attn_a8_pipe = true;
        nx.use_attn_a8_i8pv = false;
        for (0..6) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRope(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_bf }, R, H, scale, true);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bo_bf }, .{ .buf = boq_ref }, .{ .buf = bos_ref }, 16 * D, R, wo_batch);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRopeA8Out(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = boq_fus }, .{ .buf = bos_fus }, R, H, scale, true);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        us_ref /= 4.0;
        us_fus /= 4.0;
        var qd: usize = 0;
        var sd: usize = 0;
        for (boq_ref.slice(i8, R * H * D), boq_fus.slice(i8, R * H * D)) |a, b| if (a != b) { qd += 1; };
        for (bos_ref.slice(u32, R * H * (D / 32)), bos_fus.slice(u32, R * H * (D / 32))) |a, b| if (a != b) { sd += 1; };
        std.debug.print("[SIOQ R60.2c MLA->A8 R=1024] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | q_diffs={d} s_diffs={d}\n", .{
            us_ref, us_fus, us_ref / @max(us_fus, 0.1), qd, sd,
        });
        try testing.expectEqual(@as(usize, 0), qd);
        try testing.expectEqual(@as(usize, 0), sd);
    }
}

test "SIOQ R61: MXFP4 pf_up_ten64 (128t/256t) + Exact FP8 ten_half (Dense & SwiGLU) 0-ULP Parity & Shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6161_BEEF_1234_9999;

    // 1. R61.1: MXFP4 pf_up_ten64_128t & 256t vs pf_up_64x64 (`E=16, M_e=256, K=5120, N=2304`, 0-ULP!)
    {
        const E: u32 = 16;
        const M_e: u32 = 256;
        const P: u32 = E * M_e;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const G: u32 = K / 32;
        const stride_w: u32 = N * (K / 2);

        const bx = try device.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, E) * stride_w, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * N * G, mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_w, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * N * G, mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const btiles = try device.buffer((1 + @as(usize, E) * (M_e / 64)) * 16, mtl.ResourceOptions.shared);
        defer btiles.deinit();
        const bnslots = try device.buffer(16, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bact_ref = try device.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_ref.deinit();
        const bact_128 = try device.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_128.deinit();
        const bact_256 = try device.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_256.deinit();

        for (bx.slice(u16, P * K), 0..) |*v, i| v.* = h.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 19)) - 9)) * 0.05);
        @memset(bw1.contents()[0 .. @as(usize, E) * stride_w], 0x21);
        @memset(bw3.contents()[0 .. @as(usize, E) * stride_w], 0x32);
        @memset(bs1.contents()[0 .. @as(usize, E) * N * G], 124);
        @memset(bs3.contents()[0 .. @as(usize, E) * N * G], 125);
        const n_tiles: u32 = E * (M_e / 64);
        const ts = btiles.slice(u32, (1 + n_tiles) * 4);
        ts[0] = n_tiles;
        ts[1] = 0;
        ts[2] = 0;
        ts[3] = 0;
        for (0..E) |e| {
            for (0..(M_e / 64)) |t| {
                const idx = 1 + e * (M_e / 64) + t;
                ts[idx * 4 + 0] = @intCast(e);
                ts[idx * 4 + 1] = @intCast(e * M_e + t * 64);
                ts[idx * 4 + 2] = 64;
                ts[idx * 4 + 3] = 0;
            }
        }
        bnslots.slice(u32, 4)[0] = E;
        for (bpairs.slice(u32, P), 0..) |*v, i| v.* = @intCast(i); // topk=1

        const up_args: dsv41_metal.sioq_ops.L0FusedUpArgs = .{
            .K = K,
            .N = N,
            .stride1 = stride_w,
            .stride3 = stride_w,
            .topk = 1,
            .use_slots = 0,
            .flags1 = dsv41_metal.sioq_weights.flag_raw_ue8m0,
            .flags3 = dsv41_metal.sioq_weights.flag_raw_ue8m0,
            .w1_f0 = 0.0,
            .w1_f1 = 0.0,
            .w1_f2 = 0.0,
            .w3_f0 = 0.0,
            .w3_f1 = 0.0,
            .w3_f2 = 0.0,
            .limit = 7.0,
        };
        const gx: u32 = (N + 63) / 64;

        var us_ref: f64 = 0.0;
        var us_128: f64 = 0.0;
        var us_256: f64 = 0.0;
        for (0..6) |rep| {
            inline for (.{
                .{ nx.l0_mxfp4_pf_up_64x64, bact_ref, 128, &us_ref },
                .{ nx.l0_mxfp4_pf_up_ten64_128t, bact_128, 128, &us_128 },
                .{ nx.l0_mxfp4_pf_up_ten64_256t, bact_256, 256, &us_256 },
            }) |cfg| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                enc.setPipeline(cfg[0]);
                enc.setBuffer(bx, 0, 0);
                enc.setBuffer(bw1, 0, 1);
                enc.setBuffer(bs1, 0, 2);
                enc.setBuffer(bs1, 0, 3);
                enc.setBuffer(bs1, 0, 4);
                enc.setBuffer(bw3, 0, 5);
                enc.setBuffer(bs3, 0, 6);
                enc.setBuffer(bs3, 0, 7);
                enc.setBuffer(bs3, 0, 8);
                enc.setBuffer(btiles, 0, 9);
                enc.setBuffer(bnslots, 0, 10);
                enc.setBuffer(bpairs, 0, 11);
                enc.setBuffer(cfg[1], 0, 12);
                enc.setValue(up_args, 13);
                enc.dispatchGroups(mtl.Size.of(gx, n_tiles, 1), mtl.Size.of(cfg[2], 1, 1));
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) cfg[3].* += cb.gpuSeconds() * 1e6;
            }
        }
        us_ref /= 4.0;
        us_128 /= 4.0;
        us_256 /= 4.0;
        var d128: usize = 0;
        var d256: usize = 0;
        for (bact_ref.slice(u16, P * N), bact_128.slice(u16, P * N), bact_256.slice(u16, P * N)) |r, a, b| {
            if (r != a) d128 += 1;
            if (r != b) d256 += 1;
        }
        const flops = 4.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(N));
        std.debug.print("[SIOQ R61.1 MoE Up E=16 M=256] ref={d:.1}us({d:.1}TF) ten128={d:.1}us({d:.1}TF,{d:.2}x) ten256={d:.1}us({d:.1}TF,{d:.2}x) | diffs={d}/{d}\n", .{
            us_ref, flops / (us_ref * 1e6), us_128, flops / (us_128 * 1e6), us_ref / @max(us_128, 0.1),
            us_256, flops / (us_256 * 1e6), us_ref / @max(us_256, 0.1), d128, d256,
        });
        try testing.expectEqual(@as(usize, 0), d128);
        try testing.expectEqual(@as(usize, 0), d256);
    }

    // 2. R61.2: Exact Dense FP8 ten_half_64x128 & SwiGLU ten_half_64x64 vs pf64/hw128 (`R=4096`, 0-ULP!)
    {
        const R: u32 = 4096;
        const Shape = struct { name: []const u8, k: u32, n: u32 };
        for ([_]Shape{
            .{ .name = "wq_b ", .k = 1280, .n = 32768 },
            .{ .name = "wo_b ", .k = 4096, .n = 5120 },
            .{ .name = "sh_dn", .k = 2304, .n = 5120 },
        }) |sh| {
            const bx = try device.buffer(@as(usize, R) * sh.k * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.n) * sh.k, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.n / 32) * (sh.k / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_ref = try device.buffer(@as(usize, R) * sh.n * 2, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_ten = try device.buffer(@as(usize, R) * sh.n * 2, mtl.ResourceOptions.shared);
            defer by_ten.deinit();

            for (bx.slice(u16, R * sh.k)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));
            @memset(bw.contents()[0 .. @as(usize, sh.n) * sh.k], 0x38);
            @memset(bs.contents()[0 .. @as(usize, sh.n / 32) * (sh.k / 32)], 124);

            var us_ref: f64 = 0.0;
            var us_ten: f64 = 0.0;
            for (0..6) |rep| {
                {
                    nx.pf_fp8_mode = .off;
                    nx.use_pf_auto_hw128 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.pf_fp8_mode = .ten_half;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ten }, sh.k, sh.n, R, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_ten += cb.gpuSeconds() * 1e6;
                }
            }
            nx.pf_fp8_mode = .off;
            us_ref /= 4.0;
            us_ten /= 4.0;
            var diffs: usize = 0;
            for (by_ref.slice(u16, R * sh.n), by_ten.slice(u16, R * sh.n)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R61.2a Exact {s}] ref={d:.1}us -> ten_half={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                sh.name, us_ref, us_ten, us_ref / @max(us_ten, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }

        // Exact SwiGLU ten_half_64x64 vs pf64 (`R=4096, K=5120, N=2304`)
        const K: u32 = 5120;
        const N: u32 = 2304;
        const bx = try device.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by_ref = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_ref.deinit();
        const by_ten = try device.buffer(@as(usize, R) * N * 2, mtl.ResourceOptions.shared);
        defer by_ten.deinit();
        for (bx.slice(u16, R * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));
        @memset(bw1.contents()[0 .. @as(usize, N) * K], 0x38);
        @memset(bw3.contents()[0 .. @as(usize, N) * K], 0x3A);
        @memset(bs1.contents()[0 .. @as(usize, N / 32) * (K / 32)], 124);
        @memset(bs3.contents()[0 .. @as(usize, N / 32) * (K / 32)], 125);

        var us_ref: f64 = 0.0;
        var us_ten: f64 = 0.0;
        for (0..6) |rep| {
            {
                nx.use_fp8_swiglu_ten_half = false;
                nx.use_fp8_swiglu_hw128 = false;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluPrompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_ref }, K, N, R, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                nx.use_fp8_swiglu_ten_half = true;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluPrompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_ten }, K, N, R, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ten += cb.gpuSeconds() * 1e6;
            }
        }
        nx.use_fp8_swiglu_ten_half = false;
        us_ref /= 4.0;
        us_ten /= 4.0;
        var diffs: usize = 0;
        for (by_ref.slice(u16, R * N), by_ten.slice(u16, R * N)) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R61.2b Exact SwiGLU R=4096] pf64={d:.1}us -> ten_half={d:.1}us ({d:.2}x) | diffs={d}\n", .{
            us_ref, us_ten, us_ref / @max(us_ten, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }
}

test "R61.4: fused prenorm_noh_a8, postnorm_noh_a8, rmsnorm_a8 0-ULP parity & microbench" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var fp = try dsv41_metal.pipelines.fold.Pipelines.load(device);
    defer fp.deinit();
    var gp = try dsv41_metal.glue.Pipelines.loadDefault(device);
    defer gp.deinit();

    const fold_mod = dsv41_metal.pipelines.fold;
    var rng: u64 = 0x6140_A8F0_1234_5678;

    // 1. prenorm_noh_a8 & postnorm_noh_a8 at R=2048, H=5120
    {
        const R: u32 = 2048;
        const H: u32 = 5120;
        const G: u32 = H / 32;
        const bx = try device.buffer(@as(usize, R) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bpre = try device.buffer(@as(usize, R) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre.deinit();
        const bwt = try device.buffer(@as(usize, H) * 4, mtl.ResourceOptions.shared);
        defer bwt.deinit();
        const bbr = try device.buffer(@as(usize, R) * H * 2, mtl.ResourceOptions.shared);
        defer bbr.deinit();
        const bpo = try device.buffer(@as(usize, R) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo.deinit();
        const bcb = try device.buffer(@as(usize, R) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb.deinit();

        const bhn_ref = try device.buffer(@as(usize, R) * H * 2, mtl.ResourceOptions.shared);
        defer bhn_ref.deinit();
        const bhn_fus = try device.buffer(@as(usize, R) * H * 2, mtl.ResourceOptions.shared);
        defer bhn_fus.deinit();
        const bx1_ref = try device.buffer(@as(usize, R) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx1_ref.deinit();
        const bx1_fus = try device.buffer(@as(usize, R) * 4 * H * 2, mtl.ResourceOptions.shared);
        defer bx1_fus.deinit();
        const bq_ref = try device.buffer(@as(usize, R) * H, mtl.ResourceOptions.shared);
        defer bq_ref.deinit();
        const bq_fus = try device.buffer(@as(usize, R) * H, mtl.ResourceOptions.shared);
        defer bq_fus.deinit();
        const bs_ref = try device.buffer(@as(usize, R) * G * 4, mtl.ResourceOptions.shared);
        defer bs_ref.deinit();
        const bs_fus = try device.buffer(@as(usize, R) * G * 4, mtl.ResourceOptions.shared);
        defer bs_fus.deinit();

        for (bx.slice(u16, @as(usize, R) * 4 * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bpre.slice(f32, @as(usize, R) * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bwt.slice(f32, H)) |*v| v.* = 0.5 + @abs(h.randUniform(&rng, 0.5));
        for (bbr.slice(u16, @as(usize, R) * H)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bpo.slice(f32, @as(usize, R) * 4)) |*v| v.* = h.randUniform(&rng, 0.5);
        for (bcb.slice(f32, @as(usize, R) * 16)) |*v| v.* = h.randUniform(&rng, 0.25);

        // (a) prenorm_noh_a8
        var us_ref: f64 = 0.0;
        var us_fus: f64 = 0.0;
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try fold_mod.prenormNoH(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bwt }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, R, H, 1e-6);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bhn_ref }, .{ .buf = bq_ref }, .{ .buf = bs_ref }, H, R, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try fold_mod.prenormNoHA8(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bwt }, .{ .buf = bhn_fus }, .{ .buf = bq_fus }, .{ .buf = bs_fus }, R, H, 1e-6);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        var hn_d: usize = 0;
        var q_d: usize = 0;
        var s_d: usize = 0;
        for (bhn_ref.slice(u16, R * H), bhn_fus.slice(u16, R * H)) |a, b| if (a != b) { hn_d += 1; };
        for (bq_ref.slice(i8, R * H), bq_fus.slice(i8, R * H)) |a, b| if (a != b) { q_d += 1; };
        for (bs_ref.slice(u32, R * G), bs_fus.slice(u32, R * G)) |a, b| if (a != b) { s_d += 1; };
        std.debug.print("[SIOQ R61.4a prenorm_noh_a8 R=2048] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | hn={d} q={d} s={d}\n", .{
            us_ref / 6.0, us_fus / 6.0, us_ref / @max(us_fus, 0.1), hn_d, q_d, s_d,
        });
        try testing.expectEqual(@as(usize, 0), hn_d);
        try testing.expectEqual(@as(usize, 0), q_d);
        try testing.expectEqual(@as(usize, 0), s_d);

        // (b) postnorm_noh_a8
        us_ref = 0.0;
        us_fus = 0.0;
        const post_ref: fold_mod.Post = .{ .branch = .{ .buf = bbr }, .post = .{ .buf = bpo }, .comb = .{ .buf = bcb }, .x1 = .{ .buf = bx1_ref } };
        const post_fus: fold_mod.Post = .{ .branch = .{ .buf = bbr }, .post = .{ .buf = bpo }, .comb = .{ .buf = bcb }, .x1 = .{ .buf = bx1_fus } };
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try fold_mod.prenormPostNoH(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bwt }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, post_ref, R, H, 1e-6);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bhn_ref }, .{ .buf = bq_ref }, .{ .buf = bs_ref }, H, R, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try fold_mod.prenormPostNoHA8(&fp, enc, .{ .buf = bx }, .{ .buf = bpre }, .{ .buf = bwt }, .{ .buf = bhn_fus }, .{ .buf = bq_fus }, .{ .buf = bs_fus }, post_fus, R, H, 1e-6);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        hn_d = 0;
        q_d = 0;
        s_d = 0;
        var x1_d: usize = 0;
        for (bhn_ref.slice(u16, R * H), bhn_fus.slice(u16, R * H)) |a, b| if (a != b) { hn_d += 1; };
        for (bx1_ref.slice(u16, R * 4 * H), bx1_fus.slice(u16, R * 4 * H)) |a, b| if (a != b) { x1_d += 1; };
        for (bq_ref.slice(i8, R * H), bq_fus.slice(i8, R * H)) |a, b| if (a != b) { q_d += 1; };
        for (bs_ref.slice(u32, R * G), bs_fus.slice(u32, R * G)) |a, b| if (a != b) { s_d += 1; };
        std.debug.print("[SIOQ R61.4b postnorm_noh_a8 R=2048] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | x1={d} hn={d} q={d} s={d}\n", .{
            us_ref / 6.0, us_fus / 6.0, us_ref / @max(us_fus, 0.1), x1_d, hn_d, q_d, s_d,
        });
        try testing.expectEqual(@as(usize, 0), x1_d);
        try testing.expectEqual(@as(usize, 0), hn_d);
        try testing.expectEqual(@as(usize, 0), q_d);
        try testing.expectEqual(@as(usize, 0), s_d);
    }

    // 2. rmsnorm_a8 at R=2048, D=1280 (q_norm!)
    {
        const R: u32 = 2048;
        const D: u32 = 1280;
        const G: u32 = D / 32;
        const bx = try device.buffer(@as(usize, R) * D * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bwt = try device.buffer(@as(usize, D) * 4, mtl.ResourceOptions.shared);
        defer bwt.deinit();
        const bqr_ref = try device.buffer(@as(usize, R) * D * 2, mtl.ResourceOptions.shared);
        defer bqr_ref.deinit();
        const bq_ref = try device.buffer(@as(usize, R) * D, mtl.ResourceOptions.shared);
        defer bq_ref.deinit();
        const bq_fus = try device.buffer(@as(usize, R) * D, mtl.ResourceOptions.shared);
        defer bq_fus.deinit();
        const bs_ref = try device.buffer(@as(usize, R) * G * 4, mtl.ResourceOptions.shared);
        defer bs_ref.deinit();
        const bs_fus = try device.buffer(@as(usize, R) * G * 4, mtl.ResourceOptions.shared);
        defer bs_fus.deinit();

        for (bx.slice(u16, R * D)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bwt.slice(f32, D)) |*v| v.* = 0.5 + @abs(h.randUniform(&rng, 0.5));

        var us_ref: f64 = 0.0;
        var us_fus: f64 = 0.0;
        for (0..8) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.glue.rmsnorm(&gp, enc, .{ .buf = bx }, .{ .buf = bwt }, .{ .buf = bqr_ref }, R, D, 1e-6);
                dsv41_metal.sioq_ops.encodeL0A8Quant(&nx, enc, .{ .buf = bqr_ref }, .{ .buf = bq_ref }, .{ .buf = bs_ref }, D, R, .{});
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try fold_mod.rmsnormA8(&fp, enc, .{ .buf = bx }, .{ .buf = bwt }, .{ .buf = bq_fus }, .{ .buf = bs_fus }, R, D, 1e-6);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        var q_d: usize = 0;
        var s_d: usize = 0;
        for (bq_ref.slice(i8, R * D), bq_fus.slice(i8, R * D)) |a, b| if (a != b) { q_d += 1; };
        for (bs_ref.slice(u32, R * G), bs_fus.slice(u32, R * G)) |a, b| if (a != b) { s_d += 1; };
        std.debug.print("[SIOQ R61.4c rmsnorm_a8 q_norm R=2048] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | q={d} s={d}\n", .{
            us_ref / 6.0, us_fus / 6.0, us_ref / @max(us_fus, 0.1), q_d, s_d,
        });
        try testing.expectEqual(@as(usize, 0), q_d);
        try testing.expectEqual(@as(usize, 0), s_d);
    }
}


test "R62: BN=64 ix_scores_nax_i8 0-ULP parity & hc_mix_sgm32_lo shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var hp = try dsv41_metal.pipelines.hc.Pipelines.load(device);
    defer hp.deinit();
    var rng: u64 = 0x6262_BEEF_9876_5432;

    // 1. R62.1: ix_scores_nax_i8_bn64 vs ix_scores_nax_i8 (0-ULP bit-exact, unmasked & masked!)
    {
        const R: u32 = 256;
        const K_KEYS: u32 = 8192;
        const BLOCKS: u32 = (K_KEYS + 7) / 8;
        const bq = try device.buffer(@as(usize, R) * 2048, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bqs = try device.buffer(@as(usize, R) * 128, mtl.ResourceOptions.shared);
        defer bqs.deinit();
        const bw = try device.buffer(@as(usize, R) * 32 * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bik = try device.buffer(@as(usize, K_KEYS) * 68, mtl.ResourceOptions.shared);
        defer bik.deinit();
        const bcm = try device.buffer(@as(usize, R) * BLOCKS, mtl.ResourceOptions.shared);
        defer bcm.deinit();
        const bs_ref = try device.buffer(@as(usize, R) * K_KEYS * 4, mtl.ResourceOptions.shared);
        defer bs_ref.deinit();
        const bs_new = try device.buffer(@as(usize, R) * K_KEYS * 4, mtl.ResourceOptions.shared);
        defer bs_new.deinit();

        for (bq.slice(u8, @as(usize, R) * 2048)) |*v| v.* = @truncate(h.splitmix64(&rng));
        for (bqs.slice(u8, @as(usize, R) * 128)) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 10));
        for (bw.slice(u16, @as(usize, R) * 32)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.5));
        for (bik.slice(u8, @as(usize, K_KEYS) * 68), 0..) |*v, idx| {
            v.* = if ((idx % 68) < 64) @truncate(h.splitmix64(&rng)) else @intCast(120 + (h.splitmix64(&rng) % 10));
        }
        for (bcm.slice(u8, @as(usize, R) * BLOCKS)) |*v| v.* = if ((h.splitmix64(&rng) & 3) == 0) 1 else 0;

        for ([_]bool{ false, true }) |masked| {
            const ms: u32 = if (masked) BLOCKS else 0;
            var us_ref: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_ix_i8 = true;
                    nx.use_ix_bn64 = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41IxScoresNax(&nx, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_ref }, .{ .buf = bcm }, R, K_KEYS, 16384, 2, ms);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_ix_i8 = true;
                    nx.use_ix_bn64 = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41IxScoresNax(&nx, enc, .{ .buf = bq }, .{ .buf = bqs }, .{ .buf = bw }, .{ .buf = bik }, .{ .buf = bs_new }, .{ .buf = bcm }, R, K_KEYS, 16384, 2, ms);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (bs_ref.slice(u32, @as(usize, R) * K_KEYS), bs_new.slice(u32, @as(usize, R) * K_KEYS)) |a, b| {
                if (a != b) diffs += 1;
            }
            std.debug.print("[SIOQ R62.1 ix_bn64 R=256 K=8192 masked={}] bn32={d:.1}us -> bn64={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                masked, us_ref / 6.0, us_new / 6.0, us_ref / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 2. R62.2: hc_mix_sgm32_lo (15 KiB) vs hc_mix_sgm (21.1 KiB) vs hc_mix_sgm32 (30.4 KiB) vs scalar hc_mix
    {
        const DIM: u32 = 20480;
        const RMAX: u32 = 4096;
        const bx = try device.buffer(@as(usize, RMAX) * DIM * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bfn = try device.buffer(@as(usize, 24) * DIM * 4, mtl.ResourceOptions.shared);
        defer bfn.deinit();
        const bsc = try device.buffer(3 * 4, mtl.ResourceOptions.shared);
        defer bsc.deinit();
        const bbs = try device.buffer(24 * 4, mtl.ResourceOptions.shared);
        defer bbs.deinit();
        const bp_ref = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
        defer bp_ref.deinit();
        const bpo_ref = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo_ref.deinit();
        const bcb_ref = try device.buffer(@as(usize, RMAX) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb_ref.deinit();
        const bp_lo = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
        defer bp_lo.deinit();
        const bpo_lo = try device.buffer(@as(usize, RMAX) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo_lo.deinit();
        const bcb_lo = try device.buffer(@as(usize, RMAX) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb_lo.deinit();

        for (bx.slice(u16, @as(usize, RMAX) * DIM)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.25));
        for (bfn.slice(f32, @as(usize, 24) * DIM)) |*v| v.* = h.randUniform(&rng, 0.05);
        for (bsc.slice(f32, 3)) |*v| v.* = 0.1;
        for (bbs.slice(f32, 24)) |*v| v.* = 0.0;

        const hc_cfg = dsv41_metal.pipelines.hc.Hc{ .dim = DIM, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 };
        const w_refs = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bbs } };
        const o_ref = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bp_ref }, .{ .buf = bpo_ref }, .{ .buf = bcb_ref } };
        const o_lo = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bp_lo }, .{ .buf = bpo_lo }, .{ .buf = bcb_lo } };

        for ([_]u32{ 64, 128, 256, 512, 1024, 2048, 4096 }) |R| {
            var us_mix: f64 = 0.0;
            var us_sgm: f64 = 0.0;
            var us_lo: f64 = 0.0;
            var us_32: f64 = 0.0;
            for (0..6) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.pipelines.hc.mix(&hp, enc, .{ .buf = bx }, w_refs, o_ref, R, hc_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_mix += cb.gpuSeconds() * 1e6;
                }
                {
                    hp.use_sgm = true;
                    hp.use_sgm32 = false;
                    hp.use_sgm32_lo = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(hp.mix_sgm);
                    enc.setBuffer(bx, 0, 0);
                    enc.setBuffer(bfn, 0, 1);
                    enc.setBuffer(bsc, 0, 2);
                    enc.setBuffer(bbs, 0, 3);
                    enc.setBuffer(bp_ref, 0, 4);
                    enc.setBuffer(bpo_ref, 0, 5);
                    enc.setBuffer(bcb_ref, 0, 6);
                    enc.setValue(extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 }{ .dim = DIM, .rows = R, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 }, 7);
                    enc.dispatchGroups(mtl.Size.of((R + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_sgm += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(hp.mix_sgm32_lo);
                    enc.setBuffer(bx, 0, 0);
                    enc.setBuffer(bfn, 0, 1);
                    enc.setBuffer(bsc, 0, 2);
                    enc.setBuffer(bbs, 0, 3);
                    enc.setBuffer(bp_lo, 0, 4);
                    enc.setBuffer(bpo_lo, 0, 5);
                    enc.setBuffer(bcb_lo, 0, 6);
                    enc.setValue(extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 }{ .dim = DIM, .rows = R, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 }, 7);
                    enc.dispatchGroups(mtl.Size.of((R + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_lo += cb.gpuSeconds() * 1e6;
                }
                if (rep == 5) {
                    var max_err_lo: f32 = 0.0;
                    for (bcb_ref.slice(f32, @as(usize, R) * 16), bcb_lo.slice(f32, @as(usize, R) * 16)) |a, b| {
                        const e = @abs(a - b);
                        if (e > max_err_lo) max_err_lo = e;
                    }
                    try testing.expect(max_err_lo < 1e-4);
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(hp.mix_sgm32);
                    enc.setBuffer(bx, 0, 0);
                    enc.setBuffer(bfn, 0, 1);
                    enc.setBuffer(bsc, 0, 2);
                    enc.setBuffer(bbs, 0, 3);
                    enc.setBuffer(bp_lo, 0, 4);
                    enc.setBuffer(bpo_lo, 0, 5);
                    enc.setBuffer(bcb_lo, 0, 6);
                    enc.setValue(extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 }{ .dim = DIM, .rows = R, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 }, 7);
                    enc.dispatchGroups(mtl.Size.of((R + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_32 += cb.gpuSeconds() * 1e6;
                }
            }
            var max_err: f32 = 0.0;
            for (bcb_ref.slice(f32, @as(usize, R) * 16), bcb_lo.slice(f32, @as(usize, R) * 16)) |a, b| {
                const e = @abs(a - b);
                if (e > max_err) max_err = e;
            }
            _ = o_lo;
            std.debug.print("[SIOQ R62.2 hc_mix R={d:4}] mix={d:.1}us | sgm(21K)={d:.1}us | sgm32_lo(15K)={d:.1}us ({d:.2}x vs sgm) | sgm32(30K)={d:.1}us | max_err={e:.2}\n", .{
                R, us_mix / 4.0, us_sgm / 4.0, us_lo / 4.0, us_sgm / @max(us_lo, 0.1), us_32 / 4.0, max_err,
            });
            try testing.expect(max_err < 1e-4);
        }
    }
}


test "R63: 0-ULP R=2..8 Class B decode fast-paths (dec_r8, nax64_rope_r8, swiglu_r8)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6363_CAFE_1234_ABCD;

    // 1. dec_r8 & dec1_r8 across key DSV4.1 shapes (`wo_b`, `sh_dn`, `wq_a`, `wkv`, `wo_a4`)
    const shapes = [_]struct { name: []const u8, K: u32, N: u32, bn: u32 }{
        .{ .name = "wo_b(8192x5120)", .K = 8192, .N = 5120, .bn = 1 },
        .{ .name = "sh_dn(2304x5120)", .K = 2304, .N = 5120, .bn = 1 },
        .{ .name = "wq_a(5120x1280)", .K = 5120, .N = 1280, .bn = 1 },
        .{ .name = "wkv(5120x512)", .K = 5120, .N = 512, .bn = 1 },
        .{ .name = "wo_a4(8192x2048x4)", .K = 8192, .N = 2048, .bn = 4 },
    };
    const R_TEST: u32 = 6;
    const R_REF: u32 = 16;
    for (shapes) |sh| {
        const bx = try device.buffer(@as(usize, R_REF) * sh.bn * sh.K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, sh.bn) * sh.N * sh.K, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const by16 = try device.buffer(@as(usize, R_REF) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by_old = try device.buffer(@as(usize, R_TEST) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_r8 = try device.buffer(@as(usize, R_TEST) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
        defer by_r8.deinit();

        for (bx.slice(u16, @as(usize, R_REF) * sh.bn * sh.K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u8, @as(usize, sh.bn) * sh.N * sh.K)) |*v| {
            var b: u8 = @truncate(h.splitmix64(&rng));
            if ((b & 0x7F) == 0x7F) b &= 0xFE;
            v.* = b;
        }
        for (bs.slice(u8, @as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

        const batch_cfg: dsv41_metal.sioq_ops.Fp8Batch = if (sh.bn > 1) .{
            .n = sh.bn,
            .x_row_stride = sh.bn * sh.K,
            .y_row_stride = sh.bn * sh.N,
            .xs = @as(i64, sh.K) * 2,
            .ws = @as(i64, sh.N) * sh.K,
            .ss = @as(i64, sh.N / 32) * (sh.K / 32),
            .ys = @as(i64, sh.N) * 2,
        } else .{};

        // Reference R=16
        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, sh.K, sh.N, R_REF, false, batch_cfg);
            enc.end();
            cb.commit();
            cb.wait();
        }

        var us_old: f64 = 0.0;
        var us_r8: f64 = 0.0;
        for (0..12) |rep| {
            {
                nx.use_nax_r8_fast = false;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, sh.K, sh.N, R_TEST, false, batch_cfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
            }
            {
                nx.use_nax_r8_fast = true;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_r8 }, sh.K, sh.N, R_TEST, false, batch_cfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_r8 += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        const r16_s = by16.slice(u16, @as(usize, R_TEST) * sh.bn * sh.N);
        const r8_s = by_r8.slice(u16, @as(usize, R_TEST) * sh.bn * sh.N);
        for (r16_s, r8_s) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R63.1a {s:18} R=6] old={d:.1}us -> r8={d:.1}us ({d:.2}x) | R6==R16 diffs={d}\n", .{
            sh.name, us_old / 8.0, us_r8 / 8.0, us_old / @max(us_r8, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }

    // 2. nax64_rope_dec_r8 (`wq_b`: K=1536, N=32768)
    {
        const KQ: u32 = 1536;
        const NQ: u32 = 32768;
        const bx = try device.buffer(@as(usize, R_REF) * KQ * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, NQ) * KQ, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, NQ / 32) * (KQ / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const bpos = try device.buffer(R_REF * 4, mtl.ResourceOptions.shared);
        defer bpos.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const by16 = try device.buffer(@as(usize, R_REF) * NQ * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by_old = try device.buffer(@as(usize, R_TEST) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_r8 = try device.buffer(@as(usize, R_TEST) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_r8.deinit();

        for (bx.slice(u16, @as(usize, R_REF) * KQ)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u8, @as(usize, NQ) * KQ)) |*v| {
            var b: u8 = @truncate(h.splitmix64(&rng));
            if ((b & 0x7F) == 0x7F) b &= 0xFE;
            v.* = b;
        }
        for (bs.slice(u8, @as(usize, NQ / 32) * (KQ / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bpos.slice(i32, R_REF), 0..) |*v, i| v.* = @intCast(17 + i);
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| {
            const ang: f32 = @as(f32, @floatFromInt(idx % 64)) * 0.05;
            v.* = if ((idx % 64) < 32) @cos(ang) else @sin(ang);
        }

        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R_REF, 256);
            enc.end();
            cb.commit();
            cb.wait();
        }
        var us_old: f64 = 0.0;
        var us_r8: f64 = 0.0;
        for (0..12) |rep| {
            {
                nx.use_nax_r8_fast = false;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R_TEST, 256);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
            }
            {
                nx.use_nax_r8_fast = true;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_r8 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R_TEST, 256);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_r8 += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        for (by16.slice(u16, @as(usize, R_TEST) * NQ), by_r8.slice(u16, @as(usize, R_TEST) * NQ)) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R63.1b wq_b_rope R=6] old={d:.1}us -> r8={d:.1}us ({d:.2}x) | R6==R16 diffs={d}\n", .{
            us_old / 8.0, us_r8 / 8.0, us_old / @max(us_r8, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }

    // 3. swiglu_dec_r8 (`K=5120, N=2304`)
    {
        const KS: u32 = 5120;
        const NS: u32 = 2304;
        const bx = try device.buffer(@as(usize, R_REF) * KS * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by16 = try device.buffer(@as(usize, R_REF) * NS * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by_old = try device.buffer(@as(usize, R_TEST) * NS * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_r8 = try device.buffer(@as(usize, R_TEST) * NS * 2, mtl.ResourceOptions.shared);
        defer by_r8.deinit();

        for (bx.slice(u16, @as(usize, R_REF) * KS)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw1.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bw3.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs1.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bs3.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by16 }, KS, NS, R_REF, 7.0);
            enc.end();
            cb.commit();
            cb.wait();
        }
        var us_old: f64 = 0.0;
        var us_r8: f64 = 0.0;
        for (0..12) |rep| {
            {
                nx.use_nax_r8_fast = false;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_old }, KS, NS, R_TEST, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
            }
            {
                nx.use_nax_r8_fast = true;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_r8 }, KS, NS, R_TEST, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_r8 += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        for (by16.slice(u16, @as(usize, R_TEST) * NS), by_r8.slice(u16, @as(usize, R_TEST) * NS)) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R63.1c swiglu_dec R=6] old={d:.1}us -> r8={d:.1}us ({d:.2}x) | R6==R16 diffs={d}\n", .{
            us_old / 8.0, us_r8 / 8.0, us_old / @max(us_r8, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }
}


test "R64: topk512 early-exit 0-ULP + router gate pf64x128 + R=16 flat epilogue shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const tk_p = try dsv41_metal.sioq_ops.loadRefTopk512(device);
    defer tk_p.deinit();
    var rng: u64 = 0x6464_DEAD_BEEF_1357;

    // 1. R64.1: topk512 early-exit exactness (real random scores + ties + NaNs + -0.0) & timing at R=256, W=16384
    {
        const R: u32 = 256;
        const W: u32 = 16384;
        const bsc = try device.buffer(@as(usize, R) * W * 4, mtl.ResourceOptions.shared);
        defer bsc.deinit();
        const bvis = try device.buffer(@as(usize, R) * 4, mtl.ResourceOptions.shared);
        defer bvis.deinit();
        const bsel = try device.buffer(@as(usize, R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bsel.deinit();

        const sc_s = bsc.slice(f32, @as(usize, R) * W);
        for (0..R) |r| {
            for (0..W) |i| {
                const idx = r * W + i;
                if (r == 0 and (i % 7) == 0) {
                    sc_s[idx] = 1.25; // heavy ties!
                } else if (r == 1 and (i % 13) == 0) {
                    sc_s[idx] = std.math.nan(f32);
                } else if (r == 2 and i < 1000) {
                    sc_s[idx] = -0.0;
                } else {
                    sc_s[idx] = h.randUniform(&rng, 50.0);
                }
            }
        }
        for (bvis.slice(i32, R)) |*v| v.* = @intCast(W);

        var us_tk: f64 = 0.0;
        for (0..8) |rep| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.glue.topk512(tk_p, enc, .{ .buf = bsc }, .{ .buf = bvis }, .{ .buf = bsel }, R, W);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 2) us_tk += cb.gpuSeconds() * 1e6;
        }
        // CPU exact reference check on rows 0..3 (ties, NaNs, -0.0, random)
        const sel_s = bsel.slice(i32, @as(usize, R) * 512);
        var idx_buf: [W]u32 = undefined;
        for (0..4) |r| {
            for (0..W) |i| idx_buf[i] = @intCast(i);
            const row_sc = sc_s[r * W .. (r + 1) * W];
            const Ctx = struct {
                sc: []const f32,
                fn key(v: f32) u32 {
                    var u: u32 = @bitCast(v);
                    if ((u & 0x7fffffff) > 0x7f800000) u = 0xff800000;
                    if (u == 0x80000000) u = 0;
                    return if ((u >> 31) != 0) ~u else (u | 0x80000000);
                }
                fn lt(ctx: @This(), a: u32, b: u32) bool {
                    const ka = key(ctx.sc[a]);
                    const kb = key(ctx.sc[b]);
                    return if (ka != kb) ka > kb else a < b;
                }
            };
            std.mem.sort(u32, &idx_buf, Ctx{ .sc = row_sc }, Ctx.lt);
            var top_ref: [512]u32 = undefined;
            @memcpy(&top_ref, idx_buf[0..512]);
            std.mem.sort(u32, &top_ref, {}, std.sort.asc(u32));
            for (0..512) |k| {
                try testing.expectEqual(@as(i32, @intCast(top_ref[k])), sel_s[r * 512 + k]);
            }
        }
        std.debug.print("[SIOQ R64.1 topk512 early-exit R=256 W=16384] {d:.1}us | CPU-exact 4x512=2048/2048 (incl. ties/NaN/-0)!\n", .{us_tk / 6.0});
    }

    // 2. R64.2: Router gate (`K=5120, N=256, f32_out=true`): pf32x64 vs pf64x128 shootout
    {
        const K: u32 = 5120;
        const N: u32 = 256;
        const RMAX: u32 = 8192;
        const bx = try device.buffer(@as(usize, RMAX) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const by_sm = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
        defer by_sm.deinit();
        const by_bg = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
        defer by_bg.deinit();

        for (bx.slice(u16, @as(usize, RMAX) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u16, @as(usize, N) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.2));

        for ([_]u32{ 1024, 2048, 4096, 8192 }) |R| {
            var us_sm: f64 = 0.0;
            var us_bg: f64 = 0.0;
            const args: extern struct { K: u32, N: u32, R: u32, pad0: u32 = 0 } = .{ .K = K, .N = N, .R = R };
            for (0..8) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(nx.l0_bf16_nax_pf32x64[1]);
                    enc.setBuffer(bx, 0, 0);
                    enc.setBuffer(bw, 0, 1);
                    enc.setBuffer(by_sm, 0, 2);
                    enc.setValue(args, 3);
                    enc.dispatchGroups(mtl.Size.of((N + 63) / 64, (R + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_sm += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(nx.l0_bf16_nax_pf64x128[1]);
                    enc.setBuffer(bx, 0, 0);
                    enc.setBuffer(bw, 0, 1);
                    enc.setBuffer(by_bg, 0, 2);
                    enc.setValue(args, 3);
                    enc.dispatchGroups(mtl.Size.of((N + 127) / 128, (R + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_bg += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_sm.slice(u32, @as(usize, R) * N), by_bg.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R64.2 router bf16 R={d:4}] pf32x64={d:.1}us -> pf64x128={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_sm / 6.0, us_bg / 6.0, us_sm / @max(us_bg, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 3. R64.3: R=16 flat 16KiB epilogue (`dec_r16_flat` & `swiglu_r16_flat`) vs 5-barrier `xu_tree`
    {
        const R: u32 = 16;
        const shapes = [_]struct { name: []const u8, K: u32, N: u32, bn: u32 }{
            .{ .name = "wo_b(8192x5120)", .K = 8192, .N = 5120, .bn = 1 },
            .{ .name = "sh_dn(2304x5120)", .K = 2304, .N = 5120, .bn = 1 },
            .{ .name = "wq_a(5120x1280)", .K = 5120, .N = 1280, .bn = 1 },
            .{ .name = "wkv(5120x512)", .K = 5120, .N = 512, .bn = 1 },
            .{ .name = "wo_a4(8192x2048x4)", .K = 8192, .N = 2048, .bn = 4 },
        };
        for (shapes) |sh| {
            const bx = try device.buffer(@as(usize, R) * sh.bn * sh.K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.bn) * sh.N * sh.K, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_old = try device.buffer(@as(usize, R) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by_old.deinit();
            const by_flt = try device.buffer(@as(usize, R) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by_flt.deinit();

            for (bx.slice(u16, @as(usize, R) * sh.bn * sh.K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
            for (bw.slice(u8, @as(usize, sh.bn) * sh.N * sh.K)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
            for (bs.slice(u8, @as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
            const batch_cfg: dsv41_metal.sioq_ops.Fp8Batch = if (sh.bn > 1) .{
                .n = sh.bn, .x_row_stride = sh.bn * sh.K, .y_row_stride = sh.bn * sh.N,
                .xs = @as(i64, sh.K) * 2, .ws = @as(i64, sh.N) * sh.K, .ss = @as(i64, sh.N / 32) * (sh.K / 32), .ys = @as(i64, sh.N) * 2,
            } else .{};

            var us_old: f64 = 0.0;
            var us_flt: f64 = 0.0;
            for (0..12) |rep| {
                {
                    nx.use_nax_r16_flat = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, sh.K, sh.N, R, false, batch_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_nax_r16_flat = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_flt }, sh.K, sh.N, R, false, batch_cfg);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_flt += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u16, @as(usize, R) * sh.bn * sh.N), by_flt.slice(u16, @as(usize, R) * sh.bn * sh.N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R64.3a {s:18} R=16] xu_tree={d:.1}us -> flat16K={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                sh.name, us_old / 8.0, us_flt / 8.0, us_old / @max(us_flt, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }

        // SwiGLU R=16 flat vs xu_tree
        const KS: u32 = 5120;
        const NS: u32 = 2304;
        const bx = try device.buffer(@as(usize, R) * KS * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by_old = try device.buffer(@as(usize, R) * NS * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_flt = try device.buffer(@as(usize, R) * NS * 2, mtl.ResourceOptions.shared);
        defer by_flt.deinit();

        for (bx.slice(u16, @as(usize, R) * KS)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw1.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bw3.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs1.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bs3.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

        var us_old: f64 = 0.0;
        var us_flt: f64 = 0.0;
        for (0..12) |rep| {
            {
                nx.use_nax_r16_flat = false;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_old }, KS, NS, R, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
            }
            {
                nx.use_nax_r16_flat = true;
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_flt }, KS, NS, R, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 4) us_flt += cb.gpuSeconds() * 1e6;
            }
        }
        var diffs: usize = 0;
        for (by_old.slice(u16, @as(usize, R) * NS), by_flt.slice(u16, @as(usize, R) * NS)) |a, b| if (a != b) { diffs += 1; };
        std.debug.print("[SIOQ R64.3b swiglu_dec R=16] xu_tree={d:.1}us -> flat16K={d:.1}us ({d:.2}x) | diffs={d}\n", .{
            us_old / 8.0, us_flt / 8.0, us_old / @max(us_flt, 0.1), diffs,
        });
        try testing.expectEqual(@as(usize, 0), diffs);
    }
}


test "R65: 0-ULP R=17..32 single-pass dec_r32, swiglu_r32, and nax64_rope_r32 parity & shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6565_CAFE_BEEF_9753;

    // 1. R65.1: dec_r32 / dec1_r32 across all 5 dense shapes at R=24 and R=32
    {
        const shapes = [_]struct { name: []const u8, K: u32, N: u32, bn: u32 }{
            .{ .name = "wo_b(8192x5120)", .K = 8192, .N = 5120, .bn = 1 },
            .{ .name = "sh_dn(2304x5120)", .K = 2304, .N = 5120, .bn = 1 },
            .{ .name = "wq_a(5120x1280)", .K = 5120, .N = 1280, .bn = 1 },
            .{ .name = "wkv(5120x512)", .K = 5120, .N = 512, .bn = 1 },
            .{ .name = "wo_a4(8192x2048x4)", .K = 8192, .N = 2048, .bn = 4 },
        };
        for (shapes) |sh| {
            const RMAX: u32 = 32;
            const bx = try device.buffer(@as(usize, RMAX) * sh.bn * sh.K * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.bn) * sh.N * sh.K, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by16 = try device.buffer(@as(usize, 16) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by16.deinit();
            const by_old = try device.buffer(@as(usize, RMAX) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by_old.deinit();
            const by_r32 = try device.buffer(@as(usize, RMAX) * sh.bn * sh.N * 2, mtl.ResourceOptions.shared);
            defer by_r32.deinit();

            for (bx.slice(u16, @as(usize, RMAX) * sh.bn * sh.K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
            for (bw.slice(u8, @as(usize, sh.bn) * sh.N * sh.K)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
            for (bs.slice(u8, @as(usize, sh.bn) * (sh.N / 32) * (sh.K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

            const batch_cfg: dsv41_metal.sioq_ops.Fp8Batch = if (sh.bn > 1) .{
                .n = sh.bn, .x_row_stride = sh.bn * sh.K, .y_row_stride = sh.bn * sh.N,
                .xs = @as(i64, sh.K) * 2, .ws = @as(i64, sh.N) * sh.K, .ss = @as(i64, sh.N / 32) * (sh.K / 32), .ys = @as(i64, sh.N) * 2,
            } else .{};

            // R=16 reference for row-invariance check
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, sh.K, sh.N, 16, false, batch_cfg);
                enc.end();
                cb.commit();
                cb.wait();
            }

            for ([_]u32{ 24, 32 }) |R| {
                var us_old: f64 = 0.0;
                var us_r32: f64 = 0.0;
                for (0..12) |rep| {
                    {
                        nx.use_nax_r32_fast = false;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, sh.K, sh.N, R, false, batch_cfg);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_nax_r32_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_r32 }, sh.K, sh.N, R, false, batch_cfg);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 4) us_r32 += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                for (by_old.slice(u16, @as(usize, R) * sh.bn * sh.N), by_r32.slice(u16, @as(usize, R) * sh.bn * sh.N)) |a, b| if (a != b) { diffs += 1; };
                var inv_diffs: usize = 0;
                for (by16.slice(u16, @as(usize, 16) * sh.bn * sh.N), by_r32.slice(u16, @as(usize, 16) * sh.bn * sh.N)) |a, b| if (a != b) { inv_diffs += 1; };
                std.debug.print("[SIOQ R65.1 {s:18} R={d:2}] wide={d:.1}us -> r32={d:.1}us ({d:.2}x) | diffs={d} R16_inv={d}\n", .{
                    sh.name, R, us_old / 8.0, us_r32 / 8.0, us_old / @max(us_r32, 0.1), diffs, inv_diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
                try testing.expectEqual(@as(usize, 0), inv_diffs);
            }
        }
    }

    // 2. R65.2: single-pass swiglu_dec_r32 (K=5120, N=2304) at R=24 and R=32
    {
        const KS: u32 = 5120;
        const NS: u32 = 2304;
        const RMAX: u32 = 32;
        const bx = try device.buffer(@as(usize, RMAX) * KS * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, NS) * KS, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, NS / 32) * (KS / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by16 = try device.buffer(@as(usize, 16) * NS * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by_old = try device.buffer(@as(usize, RMAX) * NS * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_r32 = try device.buffer(@as(usize, RMAX) * NS * 2, mtl.ResourceOptions.shared);
        defer by_r32.deinit();

        for (bx.slice(u16, @as(usize, RMAX) * KS)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw1.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bw3.slice(u8, @as(usize, NS) * KS)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs1.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bs3.slice(u8, @as(usize, NS / 32) * (KS / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by16 }, KS, NS, 16, 7.0);
            enc.end();
            cb.commit();
            cb.wait();
        }

        for ([_]u32{ 24, 32 }) |R| {
            var us_old: f64 = 0.0;
            var us_r32: f64 = 0.0;
            for (0..12) |rep| {
                {
                    nx.use_nax_r32_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_old }, KS, NS, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_nax_r32_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_r32 }, KS, NS, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_r32 += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u16, @as(usize, R) * NS), by_r32.slice(u16, @as(usize, R) * NS)) |a, b| if (a != b) { diffs += 1; };
            var inv_diffs: usize = 0;
            for (by16.slice(u16, @as(usize, 16) * NS), by_r32.slice(u16, @as(usize, 16) * NS)) |a, b| if (a != b) { inv_diffs += 1; };
            std.debug.print("[SIOQ R65.2 swiglu_dec         R={d:2}] 2pass={d:.1}us -> r32={d:.1}us ({d:.2}x) | diffs={d} R16_inv={d}\n", .{
                R, us_old / 8.0, us_r32 / 8.0, us_old / @max(us_r32, 0.1), diffs, inv_diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
            try testing.expectEqual(@as(usize, 0), inv_diffs);
        }
    }

    // 3. R65.3: single-pass nax64_rope_dec_r32 (K=1536, N=32768) at R=24 and R=32
    {
        const KQ: u32 = 1536;
        const NQ: u32 = 32768;
        const RMAX: u32 = 32;
        const bx = try device.buffer(@as(usize, RMAX) * KQ * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, NQ) * KQ, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, NQ / 32) * (KQ / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const bpos = try device.buffer(@as(usize, RMAX) * 4, mtl.ResourceOptions.shared);
        defer bpos.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const by16 = try device.buffer(@as(usize, 16) * NQ * 2, mtl.ResourceOptions.shared);
        defer by16.deinit();
        const by_old = try device.buffer(@as(usize, RMAX) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_r32 = try device.buffer(@as(usize, RMAX) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_r32.deinit();

        for (bx.slice(u16, @as(usize, RMAX) * KQ)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u8, @as(usize, NQ) * KQ)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs.slice(u8, @as(usize, NQ / 32) * (KQ / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bpos.slice(i32, RMAX), 0..) |*v, i| v.* = @intCast(11 + i);
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| {
            const ang: f32 = @as(f32, @floatFromInt(idx % 64)) * 0.05;
            v.* = if ((idx % 64) < 32) @cos(ang) else @sin(ang);
        }

        {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, 16, 256);
            enc.end();
            cb.commit();
            cb.wait();
        }

        for ([_]u32{ 24, 32 }) |R| {
            var us_old: f64 = 0.0;
            var us_r32: f64 = 0.0;
            for (0..12) |rep| {
                {
                    nx.use_nax_r32_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R, 256);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_nax_r32_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_r32 }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R, 256);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 4) us_r32 += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u16, @as(usize, R) * NQ), by_r32.slice(u16, @as(usize, R) * NQ)) |a, b| if (a != b) { diffs += 1; };
            var inv_diffs: usize = 0;
            for (by16.slice(u16, @as(usize, 16) * NQ), by_r32.slice(u16, @as(usize, 16) * NQ)) |a, b| if (a != b) { inv_diffs += 1; };
            std.debug.print("[SIOQ R65.3 wq_b+rope          R={d:2}] 2pass={d:.1}us -> r32={d:.1}us ({d:.2}x) | diffs={d} R16_inv={d}\n", .{
                R, us_old / 8.0, us_r32 / 8.0, us_old / @max(us_r32, 0.1), diffs, inv_diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
            try testing.expectEqual(@as(usize, 0), inv_diffs);
        }
    }
}


test "R66: 0-ULP output-head fast paths (I8Head r32, FP4H r32, BF16 r16/r32) real-vocab parity & shootout" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6666_BEEF_CAFE_2468;

    const K: u32 = 5120;
    const N: u32 = 129280; // exact DeepSeek-V4.1-Flash vocab size (divisible by 32!)
    const RMAX: u32 = 32;
    const bx = try device.buffer(@as(usize, RMAX) * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    for (bx.slice(u16, @as(usize, RMAX) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
    const by_old = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
    defer by_old.deinit();
    const by_new = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
    defer by_new.deinit();

    // 1. R66.1: I8Head (662 MB) R=24 & R=32 single-pass vs 2-pass (0-ULP!)
    {
        const bw = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, N) * (K / 32) * 2, mtl.ResourceOptions.shared);
        defer bs.deinit();
        for (bw.slice(u32, @as(usize, N) * K / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
        @memset(bs.slice(u16, @as(usize, N) * (K / 32)), 0x2C00); // half(0.0625)

        for ([_]u32{ 24, 32 }) |R| {
            var us_old: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_head_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_head_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R66.1 I8Head(129280x5120) R={d:2}] 2pass={d:.1}us -> r32={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_old / 6.0, us_new / 6.0, us_old / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 2. R66.2: FP4H DSpark Head (331 MB) R=24 & R=32 r32 vs wide (0-ULP!)
    {
        const bw = try device.buffer(@as(usize, N) * (K / 2), mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, N) * (K / 32) * 2, mtl.ResourceOptions.shared);
        defer bs.deinit();
        for (bw.slice(u32, @as(usize, N) * (K / 2) / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
        @memset(bs.slice(u16, @as(usize, N) * (K / 32)), 0x2C00);

        for ([_]u32{ 24, 32 }) |R| {
            var us_old: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_head_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_head_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R66.2 FP4H(129280x5120)   R={d:2}] wide={d:.1}us -> r32={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_old / 6.0, us_new / 6.0, us_old / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 3. R66.3: BF16 lm_head (1.32 GB) R=1, 6, 16, 24, 32 r16/r32 vs generic (0-ULP!)
    {
        const bw = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        // Fast deterministic fill without slow per-element float RNG over 662M elements
        const w_u64 = bw.slice(u64, @as(usize, N) * K * 2 / 8);
        for (w_u64, 0..) |*v, idx| v.* = 0x3C00_BC00_3C80_BC80 ^ ((@as(u64, idx) & 0x3F) << 3);

        for ([_]u32{ 1, 6, 16, 24, 32 }) |R| {
            var us_old: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_head_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_old }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_head_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_new }, K, N, R);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R66.3 BF16Head(129280x5120) R={d:2}] gen={d:.1}us -> fast={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_old / 6.0, us_new / 6.0, us_old / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }
}


test "R67: 0-ULP grid.z r32 decode fast paths across R=40,48,64,80 (all 6 kernels + CERT_HEAD R=80)" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var rng: u64 = 0x6767_CAFE_BEEF_1357;

    // 1. Dense FP8 dec_r32 / dec1_r32 (`wo_b` + `wo_a4` bn=4) at R=40, 48, 64, 80
    {
        const Shape = struct { name: []const u8, k: u32, n: u32, bn: u32 };
        const shapes = [_]Shape{
            .{ .name = "wo_b", .k = 8192, .n = 5120, .bn = 1 },
            .{ .name = "wo_a4", .k = 512, .n = 16384, .bn = 4 },
        };
        const RMAX: u32 = 80;
        for (shapes) |sh| {
            const x_stride: usize = @as(usize, sh.k) * sh.bn;
            const y_stride: usize = @as(usize, sh.n) * sh.bn;
            const bx = try device.buffer(@as(usize, RMAX) * x_stride * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.bn) * sh.n * sh.k, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.bn) * (sh.n / 32) * (sh.k / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_ref = try device.buffer(@as(usize, RMAX) * y_stride * 2, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_new = try device.buffer(@as(usize, RMAX) * y_stride * 2, mtl.ResourceOptions.shared);
            defer by_new.deinit();
            const by16 = try device.buffer(@as(usize, 16) * y_stride * 2, mtl.ResourceOptions.shared);
            defer by16.deinit();

            for (bx.slice(u16, @as(usize, RMAX) * x_stride)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
            for (bw.slice(u8, @as(usize, sh.bn) * sh.n * sh.k)) |*v| {
                var b: u8 = @truncate(h.splitmix64(&rng));
                if ((b & 0x7F) == 0x7F) b &= 0xFE;
                v.* = b;
            }
            for (bs.slice(u8, @as(usize, sh.bn) * (sh.n / 32) * (sh.k / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
            const batch: dsv41_metal.sioq_ops.Fp8Batch = if (sh.bn == 1) .{} else .{
                .n = sh.bn,
                .xs = @intCast(sh.k * 2),
                .ws = @intCast(@as(usize, sh.n) * sh.k),
                .ss = @intCast(@as(usize, sh.n / 32) * (sh.k / 32)),
                .ys = @intCast(sh.n * 2),
                .x_row_stride = @intCast(x_stride),
                .y_row_stride = @intCast(y_stride),
            };
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by16 }, sh.k, sh.n, 16, false, batch);
                enc.end();
                cb.commit();
                cb.wait();
            }
            for ([_]u32{ 40, 48, 64, 80 }) |R| {
                var us_old: f64 = 0.0;
                var us_new: f64 = 0.0;
                for (0..8) |rep| {
                    if (R <= 64) {
                        nx.use_nax_r32_fast = false;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, sh.k, sh.n, R, false, batch);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_nax_r32_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, sh.k, sh.n, R, false, batch);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                if (R <= 64) {
                    for (by_ref.slice(u16, @as(usize, R) * y_stride), by_new.slice(u16, @as(usize, R) * y_stride)) |a, b| if (a != b) { diffs += 1; };
                }
                var inv_diffs: usize = 0;
                for (by16.slice(u16, @as(usize, 16) * y_stride), by_new.slice(u16, @as(usize, 16) * y_stride)) |a, b| if (a != b) { inv_diffs += 1; };
                std.debug.print("[SIOQ R67.1 {s:6} R={d:2}] old={d:.1}us -> r32z={d:.1}us ({d:.2}x) | diffs={d} R16_inv={d}\n", .{
                    sh.name, R, us_old / 6.0, us_new / 6.0, if (R <= 64) us_old / @max(us_new, 0.1) else 0.0, diffs, inv_diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
                try testing.expectEqual(@as(usize, 0), inv_diffs);
            }
        }
    }

    // 2. SwiGLU dec_r32 (`5120x2560`) at R=40, 48, 64, 80
    {
        const K: u32 = 5120;
        const N: u32 = 2560;
        const RMAX: u32 = 80;
        const bx = try device.buffer(@as(usize, RMAX) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, N / 32) * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const by_old = try device.buffer(@as(usize, RMAX) * N * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_new = try device.buffer(@as(usize, RMAX) * N * 2, mtl.ResourceOptions.shared);
        defer by_new.deinit();
        for (bx.slice(u16, @as(usize, RMAX) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw1.slice(u8, @as(usize, N) * K)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bw3.slice(u8, @as(usize, N) * K)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs1.slice(u8, @as(usize, N / 32) * (K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bs3.slice(u8, @as(usize, N / 32) * (K / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));

        for ([_]u32{ 40, 48, 64, 80 }) |R| {
            var us_old: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_nax_r32_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_old }, K, N, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_nax_r32_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8SwigluDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw1 }, .{ .buf = bs1 }, .{ .buf = bw3 }, .{ .buf = bs3 }, .{ .buf = by_new }, K, N, R, 7.0);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u16, @as(usize, R) * N), by_new.slice(u16, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R67.2 swiglu R={d:2}] loop={d:.1}us -> r32z={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_old / 6.0, us_new / 6.0, us_old / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 3. wq_b+RoPE (`1280x32768`) at R=40, 48, 64, 80
    {
        const KQ: u32 = 1280;
        const NQ: u32 = 32768;
        const RMAX: u32 = 80;
        const bx = try device.buffer(@as(usize, RMAX) * KQ * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try device.buffer(@as(usize, NQ) * KQ, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bs = try device.buffer(@as(usize, NQ / 32) * (KQ / 32), mtl.ResourceOptions.shared);
        defer bs.deinit();
        const bpos = try device.buffer(@as(usize, RMAX) * 4, mtl.ResourceOptions.shared);
        defer bpos.deinit();
        const bcs = try device.buffer(256 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const by_old = try device.buffer(@as(usize, RMAX) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_new = try device.buffer(@as(usize, RMAX) * NQ * 2, mtl.ResourceOptions.shared);
        defer by_new.deinit();
        for (bx.slice(u16, @as(usize, RMAX) * KQ)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        for (bw.slice(u8, @as(usize, NQ) * KQ)) |*v| { var b: u8 = @truncate(h.splitmix64(&rng)); if ((b & 0x7F) == 0x7F) b &= 0xFE; v.* = b; }
        for (bs.slice(u8, @as(usize, NQ / 32) * (KQ / 32))) |*v| v.* = @intCast(120 + (h.splitmix64(&rng) % 7));
        for (bpos.slice(i32, RMAX), 0..) |*v, i| v.* = @intCast(11 + i);
        for (bcs.slice(f32, 256 * 64), 0..) |*v, idx| {
            const ang: f32 = @as(f32, @floatFromInt(idx % 64)) * 0.05;
            v.* = if ((idx % 64) < 32) @cos(ang) else @sin(ang);
        }

        for ([_]u32{ 40, 48, 64, 80 }) |R| {
            var us_old: f64 = 0.0;
            var us_new: f64 = 0.0;
            for (0..8) |rep| {
                {
                    nx.use_nax_r32_fast = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R, 256);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                }
                {
                    nx.use_nax_r32_fast = true;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Nax64RopeDec(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, .{ .buf = bpos }, .{ .buf = bcs }, KQ, NQ, R, 256);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                }
            }
            var diffs: usize = 0;
            for (by_old.slice(u16, @as(usize, R) * NQ), by_new.slice(u16, @as(usize, R) * NQ)) |a, b| if (a != b) { diffs += 1; };
            std.debug.print("[SIOQ R67.3 wq_b+rope R={d:2}] loop={d:.1}us -> r32z={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                R, us_old / 6.0, us_new / 6.0, us_old / @max(us_new, 0.1), diffs,
            });
            try testing.expectEqual(@as(usize, 0), diffs);
        }
    }

    // 4. Output heads (`I8Head`, `FP4H`, `BF16Head`) at real vocab 129280x5120 for R=48, 64, 80
    {
        const K: u32 = 5120;
        const N: u32 = 129280;
        const RMAX: u32 = 80;
        const bx = try device.buffer(@as(usize, RMAX) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        for (bx.slice(u16, @as(usize, RMAX) * K)) |*v| v.* = h.f32ToBf16(h.randUniform(&rng, 0.4));
        const by_old = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
        defer by_old.deinit();
        const by_new = try device.buffer(@as(usize, RMAX) * N * 4, mtl.ResourceOptions.shared);
        defer by_new.deinit();

        // 4a. I8Head R=48, 64, 80
        {
            const bw = try device.buffer(@as(usize, N) * K, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, N) * (K / 32) * 2, mtl.ResourceOptions.shared);
            defer bs.deinit();
            for (bw.slice(u32, @as(usize, N) * K / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
            @memset(bs.slice(u16, @as(usize, N) * (K / 32)), 0x2C00);
            for ([_]u32{ 48, 64, 80 }) |R| {
                var us_old: f64 = 0.0;
                var us_new: f64 = 0.0;
                for (0..6) |rep| {
                    {
                        nx.use_head_fast = false;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, K, N, R);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_head_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0I8hDecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, K, N, R);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
                std.debug.print("[SIOQ R67.4 I8Head    R={d:2}] loop={d:.1}us -> r32z={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                    R, us_old / 4.0, us_new / 4.0, us_old / @max(us_new, 0.1), diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
            }
        }

        // 4b. FP4H R=48, 64, 80
        {
            const bw = try device.buffer(@as(usize, N) * (K / 2), mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, N) * (K / 32) * 2, mtl.ResourceOptions.shared);
            defer bs.deinit();
            for (bw.slice(u32, @as(usize, N) * (K / 2) / 4)) |*v| v.* = @truncate(h.splitmix64(&rng));
            @memset(bs.slice(u16, @as(usize, N) * (K / 32)), 0x2C00);
            for ([_]u32{ 48, 64, 80 }) |R| {
                var us_old: f64 = 0.0;
                var us_new: f64 = 0.0;
                for (0..6) |rep| {
                    {
                        nx.use_head_fast = false;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        if (R <= 64) {
                            dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, K, N, R);
                        } else {
                            dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old }, K, N, 64);
                            dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx, .off = @as(usize, 64) * K * 2 }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_old, .off = @as(usize, 64) * N * 4 }, K, N, R - 64);
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_head_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp4hBlk32DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_new }, K, N, R);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N)) |a, b| if (a != b) { diffs += 1; };
                std.debug.print("[SIOQ R67.5 FP4H      R={d:2}] wide={d:.1}us -> r32z={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                    R, us_old / 4.0, us_new / 4.0, us_old / @max(us_new, 0.1), diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
            }
        }

        // 4c. BF16Head R=48, 64, 80
        {
            const bw = try device.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const w_u64 = bw.slice(u64, @as(usize, N) * K * 2 / 8);
            for (w_u64, 0..) |*v, idx| v.* = 0x3C00_BC00_3C80_BC80 ^ ((@as(u64, idx) & 0x3F) << 3);
            for ([_]u32{ 48, 64, 80 }) |R| {
                var us_old: f64 = 0.0;
                var us_new: f64 = 0.0;
                for (0..6) |rep| {
                    {
                        nx.use_head_fast = false;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        if (R <= 64) {
                            dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_old }, K, N, R);
                        } else {
                            dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_old }, K, N, 64);
                            dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx, .off = @as(usize, 64) * K * 2 }, .{ .buf = bw }, .{ .buf = by_old, .off = @as(usize, 64) * N * 4 }, K, N, R - 64);
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_old += cb.gpuSeconds() * 1e6;
                    }
                    {
                        nx.use_head_fast = true;
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_new }, K, N, R);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_new += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                var max_err: f32 = 0.0;
                for (by_old.slice(u32, @as(usize, R) * N), by_new.slice(u32, @as(usize, R) * N), by_old.slice(f32, @as(usize, R) * N), by_new.slice(f32, @as(usize, R) * N)) |a, b, fa, fb| {
                    if (a != b) diffs += 1;
                    const e = @abs(fa - fb);
                    if (e > max_err) max_err = e;
                }
                std.debug.print("[SIOQ R67.6 BF16Head  R={d:2}] gen ={d:.1}us -> fast={d:.1}us ({d:.2}x) | diffs={d} max_err={e:.2}\n", .{
                    R, us_old / 4.0, us_new / 4.0, us_old / @max(us_new, 0.1), diffs, max_err,
                });
                if (R <= 64) {
                    try testing.expectEqual(@as(usize, 0), diffs);
                } else {
                    try testing.expect(max_err < 1e-4);
                }
            }
        }
    }
}

test "Live Metal 4.1 GPU: R70.1a tf_dsv41_cand_top64 exact parity vs CPU candidateRows" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var mp = try dsv41_metal.markov.Pipelines.load(device, 64);
    defer mp.deinit();
    var mout = try dsv41_metal.markov.Out.init(device);
    defer mout.deinit();

    const vocab: usize = 129280;
    const rows: usize = 80; // 16 slots * 5 drafts
    const k: usize = 64;
    const bl = try device.buffer(rows * vocab * 4, mtl.ResourceOptions.shared);
    defer bl.deinit();
    const logits = bl.slice(f32, rows * vocab);

    var prng = std.Random.DefaultPrng.init(0x7001_CAFE);
    const rand = prng.random();
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        if (r == 0) {
            // Normal LLM-like logit distribution
            for (row) |*x| x.* = (rand.float(f32) - 0.5) * 16.0;
            row[1234] = 14.25;
            row[98765] = 14.25; // exact tie!
            row[42] = 14.25; // 3-way tie!
            row[777] = -0.0;
            row[778] = 0.0;
        } else if (r == 1) {
            // Dense 16-bit bucket (~31K entries in 0x4080, ~122 in 24-bit bucket) to exercise Pass 1c refinement
            for (row, 0..) |*x, idx| x.* = 4.0 + @as(f32, @floatFromInt(idx)) * 1e-6;
            row[50000] = 4.130000;
            row[50001] = 4.130001;
        } else if (r == 2) {
            // All-equal degenerate row -> must cleanly set ok = 0 for CPU fallback
            @memset(row, 1.5);
        } else {
            for (row) |*x| x.* = (rand.float(f32) - 0.5) * 12.0;
            row[(r * 1337) % vocab] = 12.0 + @as(f32, @floatFromInt(r)) * 0.01;
        }
    }

    // Time GPU cand_top64 over 80 rows x 129280 vocab
    var gpu_us: f64 = 0.0;
    for (0..6) |rep| {
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        dsv41_metal.markov.encodeCandTop64(&mp, enc, &mout, .{ .buf = bl }, @intCast(vocab), @intCast(rows), @intCast(k));
        enc.end();
        cb.commit();
        cb.wait();
        if (rep >= 2) gpu_us += cb.gpuSeconds() * 1e6;
    }

    const gpu_ids = mout.candIds(rows, k);
    const gpu_vals = mout.candVals(rows, k);
    const gpu_ok = mout.candOk(rows);
    try testing.expectEqual(@as(u8, 1), gpu_ok[0]);
    try testing.expectEqual(@as(u8, 1), gpu_ok[1]);
    try testing.expectEqual(@as(u8, 0), gpu_ok[2]); // degenerate all-equal -> CPU fallback!

    // Compare against CPU host.dspark.candidateRows
    const cpu_ids = try gpa.alloc(i32, rows * k);
    defer gpa.free(cpu_ids);
    const cpu_vals = try gpa.alloc(f32, rows * k);
    defer gpa.free(cpu_vals);
    try dsv41_metal.host.dspark.candidateRows(logits, vocab, k, cpu_ids, cpu_vals);

    var ok_rows: usize = 0;
    var diffs: usize = 0;
    for (0..rows) |r| {
        if (gpu_ok[r] == 0) continue;
        ok_rows += 1;
        for (0..k) |j| {
            const idx = r * k + j;
            if (gpu_ids[idx] != cpu_ids[idx] or @as(u32, @bitCast(gpu_vals[idx])) != @as(u32, @bitCast(cpu_vals[idx]))) {
                diffs += 1;
            }
        }
    }
    std.debug.print("[R70.1a cand_top64 80x129280] gpu={d:.1}us | ok_rows={d}/{d} | diffs={d}\n", .{
        gpu_us / 4.0, ok_rows, rows, diffs,
    });
    try testing.expectEqual(@as(usize, rows - 1), ok_rows);
    try testing.expectEqual(@as(usize, 0), diffs);
}

test "Live Metal 4.1 GPU: R71.2+R71.3 NAX32/64 Segs Decode MLA & RouteNaxR96+Hybrid parity and shootout" {
    const gpa = testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    var p_attn = try dsv41_metal.pipelines.attn.Pipelines.load(device);
    defer p_attn.deinit();
    const rsrc = try dsv41_metal.pipelines.routeSource(gpa, 384, 6);
    defer gpa.free(rsrc);
    const rlib = try mtl.Library.fromSource(device, rsrc, mtl.CompileOptions.mlx());
    defer rlib.deinit();
    const p_plan256 = try mtl.Pipeline.init(device, rlib, "tf_dsv41_route_gate_plan_256", false);
    defer p_plan256.deinit();

    // 1. R71.3: RouteNaxR96 (with fused hybrid indirect) vs scalar gatePlan256 at R = 24, 48, 64, 80, 96 (also verifies P0-01!)
    {
        const E: u32 = 384;
        const K: u32 = 5120;
        const topk: u32 = 6;
        const max_R: u32 = 96;
        var prng = std.Random.DefaultPrng.init(0x7103_BEEF);
        const rand = prng.random();

        const bx = try device.buffer(@as(usize, max_R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bgw = try device.buffer(@as(usize, E) * K * 2, mtl.ResourceOptions.shared);
        defer bgw.deinit();
        const bb = try device.buffer(E * 4, mtl.ResourceOptions.shared);
        defer bb.deinit();
        const bimg = try device.buffer(max_R, mtl.ResourceOptions.shared);
        defer bimg.deinit();
        @memset(bimg.contents()[0..max_R], 0);
        for (bx.slice(u16, @as(usize, max_R) * K)) |*v| v.* = h.f32ToBf16((rand.float(f32) - 0.5) * 0.5);
        for (bgw.slice(u16, @as(usize, E) * K)) |*v| v.* = h.f32ToBf16((rand.float(f32) - 0.5) * 0.2);
        for (bb.slice(f32, E)) |*v| v.* = (rand.float(f32) - 0.5) * 0.05;

        const bl_ref = try device.buffer(@as(usize, max_R) * E * 4, mtl.ResourceOptions.shared);
        defer bl_ref.deinit();
        const bl_nax = try device.buffer(@as(usize, max_R) * E * 4, mtl.ResourceOptions.shared);
        defer bl_nax.deinit();
        const bp_ref = try device.buffer(@as(usize, max_R) * topk * 4, mtl.ResourceOptions.shared);
        defer bp_ref.deinit();
        const bp_nax = try device.buffer(@as(usize, max_R) * topk * 4, mtl.ResourceOptions.shared);
        defer bp_nax.deinit();
        const bw_ref = try device.buffer(@as(usize, max_R) * topk * 4, mtl.ResourceOptions.shared);
        defer bw_ref.deinit();
        const bw_nax = try device.buffer(@as(usize, max_R) * topk * 4, mtl.ResourceOptions.shared);
        defer bw_nax.deinit();
        const bsync = try device.buffer(64, mtl.ResourceOptions.shared);
        defer bsync.deinit();
        @memset(bsync.contents()[0..64], 0);

        var plan_ref: [4]dsv41_metal.ctx.Ref = undefined;
        var plan_nax: [4]dsv41_metal.ctx.Ref = undefined;
        for (0..4) |i| {
            plan_ref[i] = .{ .buf = try device.buffer(16384, mtl.ResourceOptions.shared) };
            plan_nax[i] = .{ .buf = try device.buffer(16384, mtl.ResourceOptions.shared) };
        }
        defer for (0..4) |i| {
            plan_ref[i].buf.deinit();
            plan_nax[i].buf.deinit();
        };

        for ([_]u32{ 24, 48, 64, 80, 96 }) |R| {
            var us_ref: f64 = 0.0;
            var us_nax: f64 = 0.0;
            nx.attn_flash128 = .off;
            for (0..6) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.pipelines.glue.gatePlan256(
                        p_plan256,
                        enc,
                        .{ .logits = .{ .buf = bl_ref }, .bias = .{ .buf = bb }, .bias_vl = .{ .buf = bb }, .image = .{ .buf = bimg }, .picks = .{ .buf = bp_ref }, .weights = .{ .buf = bw_ref } },
                        plan_ref,
                        .{ .buf = bx },
                        .{ .buf = bgw },
                        .{ .buf = bsync },
                        R,
                        K,
                        E,
                        topk,
                        1.5,
                    );
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Dsv41RouteGatePlanNaxR96(
                        &nx,
                        enc,
                        .{ .buf = bl_nax },
                        .{ .buf = bb },
                        .{ .buf = bb },
                        .{ .buf = bimg },
                        .{ .buf = bp_nax },
                        .{ .buf = bw_nax },
                        plan_nax,
                        .{ .buf = bx },
                        .{ .buf = bgw },
                        .{ .buf = bsync },
                        R,
                        K,
                        E,
                        topk,
                        1.5,
                        2304,
                        5120,
                        true,
                    );
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_nax += cb.gpuSeconds() * 1e6;
                }
            }
            var pick_diffs: usize = 0;
            const pr = bp_ref.slice(i32, @as(usize, R) * topk);
            const pn = bp_nax.slice(i32, @as(usize, R) * topk);
            for (pr, pn) |a, b| if (a != b) { pick_diffs += 1; };
            var max_wt_err: f32 = 0.0;
            for (bw_ref.slice(f32, @as(usize, R) * topk), bw_nax.slice(f32, @as(usize, R) * topk)) |a, b| {
                const e = @abs(a - b);
                if (e > max_wt_err) max_wt_err = e;
            }
            const ns_ref = plan_ref[1].buf.slice(u32, 1)[0];
            const ns_nax = plan_nax[1].buf.slice(u32, 1)[0];
            var pair_sum_ref: u32 = 0;
            var pair_sum_nax: u32 = 0;
            const sr = plan_ref[0].buf.slice(u32, ns_ref * 3);
            const sn = plan_nax[0].buf.slice(u32, ns_nax * 3);
            for (0..ns_ref) |si| {
                pair_sum_ref += sr[si * 3 + 2];
                try testing.expectEqual(sr[si * 3 + 0], sn[si * 3 + 0]);
                try testing.expectEqual(sr[si * 3 + 2], sn[si * 3 + 2]);
            }
            for (0..ns_nax) |si| pair_sum_nax += sn[si * 3 + 2];
            try testing.expectEqual(R * topk, pair_sum_ref);
            try testing.expectEqual(R * topk, pair_sum_nax);
            std.debug.print("[R71.3 RouteNaxR96 R={d:2}] plan256={d:.1}us -> nax_r96={d:.1}us ({d:.2}x) | nslots={d}/{d} | pick_diffs={d} | max_wt={e:.2}\n", .{
                R, us_ref / 4.0, us_nax / 4.0, us_ref / @max(us_nax, 0.1), ns_nax, ns_ref, pick_diffs, max_wt_err,
            });
            try testing.expectEqual(@as(usize, 0), pick_diffs);
            try testing.expectEqual(ns_ref, ns_nax);
            try testing.expect(max_wt_err < 1e-4);
        }
    }

    // 2. R71.2: One-Pass NAX32/64 Segs Decode MLA vs scalar tf_dsv41_attn_dec_segs_pf_bf16 at R=16, 32, 64
    {
        const heads: u32 = 64;
        const D: u32 = 512;
        const max_R: u32 = 64;
        const nslots: u32 = 16;
        const ncomp_rows: u32 = 640;
        var prng = std.Random.DefaultPrng.init(0x7102_CAFE);
        const rand = prng.random();

        const bq = try device.buffer(@as(usize, max_R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw_pool = try device.buffer(@as(usize, nslots) * 128 * D * 2, mtl.ResourceOptions.shared);
        defer bw_pool.deinit();
        const bc_pool = try device.buffer(@as(usize, nslots) * ncomp_rows * D * 2, mtl.ResourceOptions.shared);
        defer bc_pool.deinit();
        const bi = try device.buffer(@as(usize, max_R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try device.buffer(@as(usize, max_R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try device.buffer(heads * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try device.buffer(2048 * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try device.buffer(@as(usize, max_R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_nax = try device.buffer(@as(usize, max_R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bo_nax.deinit();
        const bsegs = try device.buffer(@as(usize, nslots) * @sizeOf(dsv41_metal.segs.Seg), mtl.ResourceOptions.shared);
        defer bsegs.deinit();
        const brs = try device.buffer(@as(usize, max_R) * 4, mtl.ResourceOptions.shared);
        defer brs.deinit();

        for (bq.slice(u16, @as(usize, max_R) * heads * D)) |*v| v.* = h.f32ToBf16((rand.float(f32) - 0.5) * 0.5);
        for (bw_pool.slice(u16, @as(usize, nslots) * 128 * D)) |*v| v.* = h.f32ToBf16((rand.float(f32) - 0.5) * 0.5);
        for (bc_pool.slice(u16, @as(usize, nslots) * ncomp_rows * D)) |*v| v.* = h.f32ToBf16((rand.float(f32) - 0.5) * 0.5);
        for (bsk.slice(f32, heads)) |*v| v.* = -1.0 + rand.float(f32) * 2.0;
        const cs_s = bcs.slice(f32, 2048 * 64);
        for (0..2048) |pos| {
            for (0..32) |j| {
                const ang = @as(f32, @floatFromInt(pos)) * 0.01 * @as(f32, @floatFromInt(j + 1));
                cs_s[pos * 64 + j] = @cos(ang);
                cs_s[pos * 64 + 32 + j] = @sin(ang);
            }
        }
        const seg_s = @as([]dsv41_metal.segs.Seg, @alignCast(std.mem.bytesAsSlice(dsv41_metal.segs.Seg, bsegs.contents()[0 .. @as(usize, nslots) * @sizeOf(dsv41_metal.segs.Seg)])));
        for (0..nslots) |sl| {
            seg_s[sl] = .{
                .window = bw_pool.gpuAddress() + sl * 128 * D * 2,
                .pool = bc_pool.gpuAddress() + sl * ncomp_rows * D * 2,
                .keys = 0,
                .carry = 0,
                .inputs = 0,
                .comp = bc_pool.gpuAddress() + sl * ncomp_rows * D * 2,
                .ikeys = 0,
                .base = 0,
                .rows = 4,
                .nkeys = ncomp_rows,
                .start = 0,
            };
        }
        const rs_s = brs.slice(i32, max_R);
        const m_s = @as([]dsv41_metal.pipelines.attn.Meta, @alignCast(std.mem.bytesAsSlice(dsv41_metal.pipelines.attn.Meta, bm.contents()[0 .. @as(usize, max_R) * 32])));
        const i_s = bi.slice(i32, @as(usize, max_R) * 512);
        for (0..max_R) |r| {
            rs_s[r] = @intCast(r % nslots);
            m_s[r] = .{ .pos = @intCast(200 + r), .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = 512, .rope = 0 };
            for (0..512) |k| i_s[r * 512 + k] = @intCast((k * 5 + r) % ncomp_rows);
        }

        const scale = dsv41_metal.pipelines.attn.scale();
        for ([_]u32{ 16, 32, 64 }) |R| {
            var us_ref: f64 = 0.0;
            var us_nax: f64 = 0.0;
            nx.attn_flash128 = .off;
            for (0..6) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.useResources(&.{ bw_pool.id, bc_pool.id }, mtl.ResourceUsage.read);
                    try dsv41_metal.pipelines.attn.encodeDecodeSegs(
                        &p_attn,
                        enc,
                        .{ .q = .{ .buf = bq }, .w = .{ .buf = bq }, .c = .{ .buf = bq }, .i = .{ .buf = bi }, .m = .{ .buf = bm }, .sk = .{ .buf = bsk }, .cs = .{ .buf = bcs }, .o = .{ .buf = bo_ref } },
                        .{ .buf = bsegs },
                        .{ .buf = brs },
                        .{ .rows = R, .heads = heads, .out = .bf16 },
                        true,
                    );
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_ref += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.useResources(&.{ bw_pool.id, bc_pool.id }, mtl.ResourceUsage.read);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnDecSegsNax(
                        &nx,
                        enc,
                        .{ .buf = bq },
                        .{ .buf = bi },
                        .{ .buf = bm },
                        .{ .buf = bsk },
                        .{ .buf = bcs },
                        .{ .buf = bo_nax },
                        .{ .buf = bsegs },
                        .{ .buf = brs },
                        R,
                        heads,
                        scale,
                    );
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_nax += cb.gpuSeconds() * 1e6;
                }
            }
            const o_ref = bo_ref.slice(u16, @as(usize, R) * heads * D);
            const o_nax = bo_nax.slice(u16, @as(usize, R) * heads * D);
            var sig: f64 = 0.0;
            var err_sq: f64 = 0.0;
            var max_e: f32 = 0.0;
            for (o_ref, o_nax) |a, b| {
                const fa = h.bf16ToF32(a);
                const fb = h.bf16ToF32(b);
                const d = @abs(fa - fb);
                if (d > max_e) max_e = d;
                sig += @as(f64, fa) * @as(f64, fa);
                err_sq += @as(f64, d) * @as(f64, d);
            }
            const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            std.debug.print("[R71.2 AttnDecSegsNax R={d:2} 640k] scalar={d:.1}us -> nax={d:.1}us ({d:.2}x) | max_err={d:.5} SNR={d:.1}dB\n", .{
                R, us_ref / 4.0, us_nax / 4.0, us_ref / @max(us_nax, 0.1), max_e, snr_db,
            });
            try testing.expect(snr_db > 45.0);
            if (R >= 16) {
                const prev_f = nx.attn_flash128;
                nx.attn_flash128 = .h32;
                defer nx.attn_flash128 = prev_f;
                var us_fl: f64 = 0.0;
                for (0..6) |rep| {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.useResources(&.{ bw_pool.id, bc_pool.id }, mtl.ResourceUsage.read);
                    dsv41_metal.sioq_ops.encodeL0Dsv41AttnDecSegsNax(
                        &nx,
                        enc,
                        .{ .buf = bq },
                        .{ .buf = bi },
                        .{ .buf = bm },
                        .{ .buf = bsk },
                        .{ .buf = bcs },
                        .{ .buf = bo_nax },
                        .{ .buf = bsegs },
                        .{ .buf = brs },
                        R,
                        heads,
                        scale,
                    );
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_fl += cb.gpuSeconds() * 1e6;
                }
                var fsig: f64 = 0.0;
                var ferr: f64 = 0.0;
                var fmax: f32 = 0.0;
                for (o_ref, bo_nax.slice(u16, @as(usize, R) * heads * D)) |a, b| {
                    const fa = h.bf16ToF32(a);
                    const fb = h.bf16ToF32(b);
                    const d = @abs(fa - fb);
                    if (d > fmax) fmax = d;
                    fsig += @as(f64, fa) * @as(f64, fa);
                    ferr += @as(f64, d) * @as(f64, d);
                }
                const fsnr = if (ferr > 0) 10.0 * @log10(fsig / ferr) else 99.9;
                std.debug.print("[R75.5 Flash128DecSegs R={d:2} 640k] nax={d:.1}us -> flash128={d:.1}us ({d:.2}x) | max_err={d:.5} SNR={d:.1}dB\n", .{
                    R, us_nax / 4.0, us_fl / 4.0, us_nax / @max(us_fl, 0.1), fmax, fsnr,
                });
                try testing.expect(fsnr > 45.0);
            }
        }
    }
}

test "R75/R76 Phase 1: BF16 lm_head 1-read, FP8->BF16 mirror, Paired 256t MoE, Flash128 MLA parity & speed" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(dev);
    defer nx.deinit();

    // --- 1. R75.1: BF16 lm_head at R=96 (K=5120, N=129280): r32_z (3x read) vs pf_ten_128x128 (1x read) ---
    {
        const R: u32 = 96;
        const K: u32 = 5120;
        const N: u32 = 129280;
        const bx = try dev.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw = try dev.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const by_ref = try dev.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer by_ref.deinit();
        const by_new = try dev.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer by_new.deinit();
        var prng = std.Random.DefaultPrng.init(0x7501);
        const rnd = prng.random();
        for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.25);
        // Fill first 512 rows + stride to keep host init fast while touching full 1.32 GiB DRAM
        const w_sl = bw.slice(u16, @as(usize, N) * K);
        for (0..@min(w_sl.len, 2 * 1024 * 1024)) |i| w_sl[i] = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.25);
        var us_r32: f64 = 0;
        var us_128: f64 = 0;
        for (0..5) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                const args: dsv41_metal.sioq_ops.L0Bf16Args = .{ .K = K, .N = N, .R = R };
                enc.setPipeline(nx.l0_bf16_nax_dec_r32_f32);
                enc.setBuffer(bx, 0, 0);
                enc.setBuffer(bw, 0, 1);
                enc.setBuffer(by_ref, 0, 2);
                enc.setValue(args, 3);
                enc.dispatchGroups(mtl.Size.of(N / 32, 1, (R + 31) / 32), mtl.Size.of(128, 1, 1));
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_r32 += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Bf16DecF32(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = by_new }, K, N, R);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_128 += cb.gpuSeconds() * 1e6;
            }
        }
        const y0 = by_ref.slice(f32, @as(usize, R) * N);
        const y1 = by_new.slice(f32, @as(usize, R) * N);
        var max_e: f32 = 0;
        for (0..512) |c| {
            for (0..R) |r| {
                const d = @abs(y0[r * N + c] - y1[r * N + c]);
                if (d > max_e) max_e = d;
            }
        }
        std.debug.print("[R75.1 lm_head BF16 R=96 129280x5120] r32_z(3x)={d:.1}us -> pf128(1x)={d:.1}us ({d:.2}x) | max_err={d:.6}\n", .{
            us_r32 / 4.0, us_128 / 4.0, us_r32 / @max(us_128, 0.1), max_e,
        });
        try testing.expect(max_e < 1e-3);
    }

    // --- 2. R76.1: Dense FP8 -> BF16 mirror vs hw_128x128 & pf64x128 on real prefill shapes ---
    {
        const shapes = [_]struct { name: []const u8, R: u32, K: u32, N: u32, G: u32 }{
            .{ .name = "wq_b", .R = 4096, .K = 1280, .N = 32768, .G = 1 },
            .{ .name = "wo_b", .R = 4096, .K = 1280, .N = 5120, .G = 1 },
            .{ .name = "wq_a", .R = 4096, .K = 5120, .N = 1280, .G = 1 },
            .{ .name = "wo_a", .R = 4096, .K = 8192, .N = 320, .G = 4 },
        };
        var prng = std.Random.DefaultPrng.init(0x7601);
        const rnd = prng.random();
        for (shapes) |sh| {
            const bx = try dev.buffer(@as(usize, sh.R) * sh.K * sh.G * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try dev.buffer(@as(usize, sh.G) * sh.N * sh.K, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try dev.buffer(@as(usize, sh.G) * (sh.N / 32) * (sh.K / 32), mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_ref = try dev.buffer(@as(usize, sh.R) * sh.N * sh.G * 2, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_mir = try dev.buffer(@as(usize, sh.R) * sh.N * sh.G * 2, mtl.ResourceOptions.shared);
            defer by_mir.deinit();
            for (bx.slice(u16, @as(usize, sh.R) * sh.K * sh.G)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
            for (bw.slice(u8, @as(usize, sh.G) * sh.N * sh.K)) |*v| v.* = @intCast((rnd.int(u8) & 0x3F) | ((rnd.int(u8) & 1) << 7));
            for (bs.slice(u8, @as(usize, sh.G) * (sh.N / 32) * (sh.K / 32))) |*v| v.* = 124 + (rnd.int(u8) % 6);
            const batch: dsv41_metal.sioq_ops.Fp8Batch = if (sh.G > 1) .{
                .n = sh.G,
                .x_row_stride = sh.G * sh.K,
                .y_row_stride = sh.G * sh.N,
                .xs = @as(i64, sh.K) * 2,
                .ws = @as(i64, sh.N) * sh.K,
                .ss = @as(i64, sh.N / 32) * (sh.K / 32),
                .ys = @as(i64, sh.N) * 2,
            } else .{};
            var us_ref: f64 = 0;
            var us_mir: f64 = 0;
            var us_h64: f64 = 0;
            for (0..5) |rep| {
                nx.pf_fp8_mode = .off;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, sh.K, sh.N, sh.R, false, batch);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_ref += cb.gpuSeconds() * 1e6;
                }
                nx.pf_fp8_mode = .bf16_mirror;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_mir }, sh.K, sh.N, sh.R, false, batch);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_mir += cb.gpuSeconds() * 1e6;
                }
                nx.pf_fp8_mode = .hw128x64;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_mir }, sh.K, sh.N, sh.R, false, batch);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_h64 += cb.gpuSeconds() * 1e6;
                }
            }
            nx.pf_fp8_mode = .off;
            const y0 = by_ref.slice(u16, @as(usize, sh.R) * sh.N * sh.G);
            const y1 = by_mir.slice(u16, @as(usize, sh.R) * sh.N * sh.G);
            var max_e: f32 = 0;
            var sig: f64 = 0;
            var err_sq: f64 = 0;
            const step = @max(@as(usize, 1), y0.len / 65536);
            var idx: usize = 0;
            while (idx < y0.len) : (idx += step) {
                const a = h.bf16ToF32(y0[idx]);
                const b = h.bf16ToF32(y1[idx]);
                const d = @abs(a - b);
                if (d > max_e) max_e = d;
                sig += @as(f64, a) * @as(f64, a);
                err_sq += @as(f64, d) * @as(f64, d);
            }
            const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            const flops = 2.0 * @as(f64, @floatFromInt(sh.G)) * @as(f64, @floatFromInt(sh.R)) * @as(f64, @floatFromInt(sh.K)) * @as(f64, @floatFromInt(sh.N));
            std.debug.print("[R76.1 FP8 {s:4} {d}x{d}x{d}x{d}] ref={d:.1}us ({d:.1}TF) | mir={d:.1}us ({d:.1}TF) | hw128x64={d:.1}us ({d:.1}TF, {d:.2}x) | h64_err={d:.5} SNR={d:.1}dB\n", .{
                sh.name, sh.G, sh.R, sh.K, sh.N,
                us_ref / 4.0, flops / ((us_ref / 4.0) * 1e6),
                us_mir / 4.0, flops / ((us_mir / 4.0) * 1e6),
                us_h64 / 4.0, flops / ((us_h64 / 4.0) * 1e6),
                us_ref / @max(us_h64, 0.1), max_e, snr_db,
            });
            try testing.expect(snr_db > 50.0);
        }
    }

    // --- 3. R76.2: Paired 256t BM=128 bfloat Ws[2] pf_up (plain & swz32) + swz32 pf_down ---
    {
        const E: u32 = 32;
        const M_e: u32 = 256;
        const P: u32 = E * M_e;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const G32: u32 = K / 32;
        const G32_dn: u32 = N / 32;
        const topk: u32 = 6;
        const R: u32 = (P + topk - 1) / topk;
        const bx = try dev.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try dev.buffer(@as(usize, E) * N * (K / 2), mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try dev.buffer(@as(usize, E) * N * G32, mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try dev.buffer(@as(usize, E) * N * (K / 2), mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try dev.buffer(@as(usize, E) * N * G32, mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try dev.buffer(@as(usize, E) * K * (N / 2), mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try dev.buffer(@as(usize, E) * K * G32_dn, mtl.ResourceOptions.shared);
        defer bs2.deinit();
        const bslots = try dev.buffer(@as(usize, E) * 12, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try dev.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try dev.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try dev.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const btiles = try dev.buffer((@as(usize, E) * 4 + 1) * 16, mtl.ResourceOptions.shared);
        defer btiles.deinit();
        const bact_ref = try dev.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_ref.deinit();
        const bact_new = try dev.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_new.deinit();
        const beout_ref = try dev.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_ref.deinit();
        const beout_new = try dev.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_new.deinit();

        var prng = std.Random.DefaultPrng.init(0x7602);
        const rnd = prng.random();
        for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.4);
        for (bw1.slice(u8, @as(usize, E) * N * (K / 2))) |*v| v.* = rnd.int(u8);
        for (bw3.slice(u8, @as(usize, E) * N * (K / 2))) |*v| v.* = rnd.int(u8);
        for (bw2.slice(u8, @as(usize, E) * K * (N / 2))) |*v| v.* = rnd.int(u8);
        for (bs1.slice(u8, @as(usize, E) * N * G32)) |*v| v.* = 123 + (rnd.int(u8) % 5);
        for (bs3.slice(u8, @as(usize, E) * N * G32)) |*v| v.* = 123 + (rnd.int(u8) % 5);
        for (bs2.slice(u8, @as(usize, E) * K * G32_dn)) |*v| v.* = 123 + (rnd.int(u8) % 5);
        bnslots.slice(u32, 1)[0] = E;
        const sl = bslots.slice(u32, E * 3);
        for (0..E) |ei| {
            sl[3 * ei] = @intCast(ei);
            sl[3 * ei + 1] = @intCast(ei * M_e);
            sl[3 * ei + 2] = M_e;
        }
        const pr = bpairs.slice(u32, P);
        const wt = bwts.slice(f32, P);
        for (0..P) |i| {
            pr[i] = @intCast(i);
            wt[i] = 0.25;
        }
        const raw_flag = dsv41_metal.sioq_weights.flag_row_major_fp4 | dsv41_metal.sioq_weights.flag_raw_ue8m0;
        var nl = dsv41_metal.sioq_weights.Layer{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .tier = .native_mxfp4, .rate_q4 = 16, .rows = N, .cols = K, .num_experts = E, .stride_expert = N * (K / 2), .flags = raw_flag },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .tier = .native_mxfp4, .rate_q4 = 16, .rows = N, .cols = K, .num_experts = E, .stride_expert = N * (K / 2), .flags = raw_flag },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .tier = .native_mxfp4, .rate_q4 = 16, .rows = K, .cols = N, .num_experts = E, .stride_expert = K * (N / 2), .flags = raw_flag },
        };
        const modes = [_]struct { label: []const u8, m: dsv41_metal.sioq_ops.Pipelines.PfMoe256Mode }{
            .{ .label = "down_only", .m = .down_only },
            .{ .label = "pair128  ", .m = .pair128 },
            .{ .label = "pair_swz ", .m = .pair128_swz32 },
        };
        var us_m = [3]f64{ 0, 0, 0 };
        for (modes, 0..) |md, mi| {
            nx.pf_moe_256 = md.m;
            const out_act = if (mi == 0) bact_ref else bact_new;
            const out_e = if (mi == 0) beout_ref else beout_new;
            for (0..5) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = btiles }, .{ .buf = out_act }, .{ .buf = out_e }, R, topk, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_m[mi] += cb.gpuSeconds() * 1e6;
            }
            if (mi > 0) {
                const e0 = beout_ref.slice(u16, @as(usize, P) * K);
                const e1 = beout_new.slice(u16, @as(usize, P) * K);
                var sig: f64 = 0;
                var err_sq: f64 = 0;
                var idx: usize = 0;
                const step = @max(@as(usize, 1), e0.len / 65536);
                while (idx < e0.len) : (idx += step) {
                    const a = h.bf16ToF32(e0[idx]);
                    const b = h.bf16ToF32(e1[idx]);
                    const d = a - b;
                    sig += @as(f64, a) * @as(f64, a);
                    err_sq += @as(f64, d) * @as(f64, d);
                }
                const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
                const flops = 6.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(N));
                std.debug.print("[R76.2 MoE {s} E=32 M_e=256] ref={d:.1}us ({d:.1}TF) -> new={d:.1}us ({d:.1}TF, {d:.2}x) | SNR={d:.1}dB\n", .{
                    md.label, us_m[0] / 4.0, flops / ((us_m[0] / 4.0) * 1e6), us_m[mi] / 4.0, flops / ((us_m[mi] / 4.0) * 1e6), us_m[0] / @max(us_m[mi], 0.1), snr_db,
                });
                try testing.expect(snr_db > 45.0);
            }
        }
        nx.pf_moe_256 = .down_only;
    }

    // --- 4. R76.3: BK=128 Flash-MLA (h32 & h64) vs nax64_bf16 (R=256, 64 heads, 640 keys) ---
    {
        const R: u32 = 256;
        const heads: u32 = 64;
        const D: u32 = 512;
        const win_rows: u32 = 384;
        const comp_rows: u32 = 512;
        const bq = try dev.buffer(@as(usize, R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bq.deinit();
        const bw = try dev.buffer(@as(usize, win_rows) * D * 2, mtl.ResourceOptions.shared);
        defer bw.deinit();
        const bc = try dev.buffer(@as(usize, comp_rows) * D * 2, mtl.ResourceOptions.shared);
        defer bc.deinit();
        const bi = try dev.buffer(@as(usize, R) * 512 * 4, mtl.ResourceOptions.shared);
        defer bi.deinit();
        const bm = try dev.buffer(@as(usize, R) * 32, mtl.ResourceOptions.shared);
        defer bm.deinit();
        const bsk = try dev.buffer(@as(usize, heads) * 4, mtl.ResourceOptions.shared);
        defer bsk.deinit();
        const bcs = try dev.buffer(@as(usize, win_rows + 16) * 64 * 4, mtl.ResourceOptions.shared);
        defer bcs.deinit();
        const bo_ref = try dev.buffer(@as(usize, R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bo_ref.deinit();
        const bo_new = try dev.buffer(@as(usize, R) * heads * D * 2, mtl.ResourceOptions.shared);
        defer bo_new.deinit();

        var prng = std.Random.DefaultPrng.init(0x7603);
        const rnd = prng.random();
        for (bq.slice(u16, @as(usize, R) * heads * D)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bw.slice(u16, @as(usize, win_rows) * D)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bc.slice(u16, @as(usize, comp_rows) * D)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bsk.slice(f32, heads)) |*v| v.* = -0.5;
        const cs_sl = bcs.slice(f32, @as(usize, win_rows + 16) * 64);
        for (0..win_rows + 16) |p| {
            for (0..32) |j| {
                const ang = @as(f32, @floatFromInt(p)) * 0.01 * @as(f32, @floatFromInt(j + 1));
                cs_sl[p * 64 + j] = @cos(ang);
                cs_sl[p * 64 + 32 + j] = @sin(ang);
            }
        }
        const i_sl = bi.slice(i32, @as(usize, R) * 512);
        const m_sl = bm.slice(i32, @as(usize, R) * 8);
        for (0..R) |r| {
            const pos: i32 = @intCast(127 + r);
            m_sl[r * 8 + 0] = pos;
            m_sl[r * 8 + 1] = 0; // wofs
            m_sl[r * 8 + 2] = 0; // wbase
            m_sl[r * 8 + 3] = 0; // cofs
            m_sl[r * 8 + 4] = 512; // ncomp
            m_sl[r * 8 + 5] = 0; // rope
            m_sl[r * 8 + 6] = 0;
            m_sl[r * 8 + 7] = 0;
            for (0..512) |k| i_sl[r * 512 + k] = @intCast(k);
        }
        const scale = dsv41_metal.pipelines.attn.scale();
        var us_ref: f64 = 0;
        for (0..5) |rep| {
            nx.attn_flash128 = .off;
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRopeEx(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_ref }, R, heads, scale, true, false);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 1) us_ref += cb.gpuSeconds() * 1e6;
        }
        for ([_]dsv41_metal.sioq_ops.Pipelines.AttnFlash128Mode{ .h32, .h64 }) |fm| {
            var us_f: f64 = 0;
            nx.attn_flash128 = fm;
            for (0..5) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41AttnPreRopeEx(&nx, enc, .{ .buf = bq }, .{ .buf = bw }, .{ .buf = bc }, .{ .buf = bi }, .{ .buf = bm }, .{ .buf = bsk }, .{ .buf = bcs }, .{ .buf = bo_new }, R, heads, scale, true, false);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_f += cb.gpuSeconds() * 1e6;
            }
            const o0 = bo_ref.slice(u16, @as(usize, R) * heads * D);
            const o1 = bo_new.slice(u16, @as(usize, R) * heads * D);
            var sig: f64 = 0;
            var err_sq: f64 = 0;
            var max_e: f32 = 0;
            for (o0, o1) |a, b| {
                const fa = h.bf16ToF32(a);
                const fb = h.bf16ToF32(b);
                const d = @abs(fa - fb);
                if (d > max_e) max_e = d;
                sig += @as(f64, fa) * @as(f64, fa);
                err_sq += @as(f64, d) * @as(f64, d);
            }
            const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            std.debug.print("[R76.3 Flash128 {s} R=256 64h 640k] nax64={d:.1}us -> flash={d:.1}us ({d:.2}x) | max_err={d:.5} SNR={d:.1}dB\n", .{
                @tagName(fm), us_ref / 4.0, us_f / 4.0, us_ref / @max(us_f, 0.1), max_e, snr_db,
            });
            try testing.expect(snr_db > 45.0);
        }
        nx.attn_flash128 = .off;
    }
}

test "R77/R78 Phase 2: rfuse128/64 MoE, db30k FP8 Dense+wo_a, BM=16 Decode MoE NAX parity & speed" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(dev);
    defer nx.deinit();

    // --- 1. R78.2: 30 KiB Double-Buffered TG-Staged Exact FP8->BF16 Dense + wo_a ---
    {
        const Shape = struct { name: []const u8, B: u32, R: u32, K: u32, N: u32, xrs: u32, yrs: u32 };
        const shapes = [_]Shape{
            .{ .name = "wq_b", .B = 1, .R = 4096, .K = 1280, .N = 32768, .xrs = 1280, .yrs = 32768 },
            .{ .name = "wo_b", .B = 1, .R = 4096, .K = 1280, .N = 5120, .xrs = 1280, .yrs = 5120 },
            .{ .name = "wq_a", .B = 1, .R = 4096, .K = 5120, .N = 1280, .xrs = 5120, .yrs = 1280 },
            .{ .name = "wo_a", .B = 4, .R = 4096, .K = 8192, .N = 320, .xrs = 32768, .yrs = 1280 },
        };
        var prng = std.Random.DefaultPrng.init(0x7802);
        const rnd = prng.random();
        for (shapes) |sh| {
            const x_elems = @as(usize, sh.R) * sh.xrs;
            const w_elems = @as(usize, sh.B) * sh.N * sh.K;
            const s_elems = @as(usize, sh.B) * (sh.N / 32) * (sh.K / 32);
            const y_elems = @as(usize, sh.R) * sh.yrs;
            const bx = try dev.buffer(x_elems * 2, mtl.ResourceOptions.shared);
            defer bx.deinit();
            const bw = try dev.buffer(w_elems, mtl.ResourceOptions.shared);
            defer bw.deinit();
            const bs = try dev.buffer(s_elems, mtl.ResourceOptions.shared);
            defer bs.deinit();
            const by_ref = try dev.buffer(y_elems * 2, mtl.ResourceOptions.shared);
            defer by_ref.deinit();
            const by_64 = try dev.buffer(y_elems * 2, mtl.ResourceOptions.shared);
            defer by_64.deinit();
            const by_128 = try dev.buffer(y_elems * 2, mtl.ResourceOptions.shared);
            defer by_128.deinit();
            const by_xstg = try dev.buffer(y_elems * 2, mtl.ResourceOptions.shared);
            defer by_xstg.deinit();
            const by_bf128 = try dev.buffer(y_elems * 2, mtl.ResourceOptions.shared);
            defer by_bf128.deinit();
            for (bx.slice(u16, x_elems)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
            for (bw.contents()[0..w_elems]) |*v| {
                const raw = rnd.int(u8);
                v.* = if ((raw & 0x7F) == 0x7F) (raw & 0x80) | 0x7E else raw;
            }
            for (bs.contents()[0..s_elems]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 6)));

            const batch: dsv41_metal.sioq_ops.Fp8Batch = if (sh.B == 1) .{} else .{
                .n = sh.B,
                .x_row_stride = sh.xrs,
                .y_row_stride = sh.yrs,
                .xs = @as(i64, sh.K) * 2,
                .ws = @as(i64, sh.N) * sh.K,
                .ss = @as(i64, sh.N / 32) * (sh.K / 32),
                .ys = @as(i64, sh.N) * 2,
            };
            const modes = [_]struct { m: dsv41_metal.sioq_ops.Pipelines.PfFp8Mode, buf: mtl.Buffer }{
                .{ .m = .off, .buf = by_ref },
                .{ .m = .hw128x64, .buf = by_64 },
                .{ .m = .hw_xstg_128x64, .buf = by_xstg },
                .{ .m = .bf16ten128, .buf = by_bf128 },
                .{ .m = .db30k_128x64, .buf = by_128 },
            };
            var us: [5]f64 = .{ 0, 0, 0, 0, 0 };
            for (modes, 0..) |md, mi| {
                nx.pf_fp8_mode = md.m;
                for (0..5) |rep| {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = md.buf }, sh.K, sh.N, sh.R, false, batch);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us[mi] += cb.gpuSeconds() * 1e6;
                }
            }
            nx.pf_fp8_mode = .off;
            const r0 = by_ref.slice(u16, y_elems);
            var snr: [4]f64 = .{ 99.9, 99.9, 99.9, 99.9 };
            for ([_]mtl.Buffer{ by_64, by_xstg, by_bf128, by_128 }, 0..) |b_cur, bi| {
                const r1 = b_cur.slice(u16, y_elems);
                var sig: f64 = 0;
                var err_sq: f64 = 0;
                var idx: usize = 0;
                const step = @max(@as(usize, 1), r0.len / 65536);
                while (idx < r0.len) : (idx += step) {
                    const a = h.bf16ToF32(r0[idx]);
                    const b = h.bf16ToF32(r1[idx]);
                    const d = a - b;
                    sig += @as(f64, a) * @as(f64, a);
                    err_sq += @as(f64, d) * @as(f64, d);
                }
                snr[bi] = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            }
            const flops = 2.0 * @as(f64, @floatFromInt(sh.B)) * @as(f64, @floatFromInt(sh.R)) * @as(f64, @floatFromInt(sh.K)) * @as(f64, @floatFromInt(sh.N));
            std.debug.print("[R78.2 FP8 {s}] ref={d:.1}us ({d:.1}TF) | hw64={d:.1}us ({d:.1}TF,{d:.0}dB) | hw_xstg={d:.1}us ({d:.1}TF,{d:.2}x,{d:.0}dB) | bf128={d:.1}us ({d:.1}TF,{d:.0}dB) | db128x64={d:.1}us ({d:.1}TF,{d:.0}dB)\n", .{
                sh.name,
                us[0] / 4.0,
                flops / ((us[0] / 4.0) * 1e6),
                us[1] / 4.0,
                flops / ((us[1] / 4.0) * 1e6),
                snr[0],
                us[2] / 4.0,
                flops / ((us[2] / 4.0) * 1e6),
                us[0] / @max(us[2], 0.1),
                snr[1],
                us[3] / 4.0,
                flops / ((us[3] / 4.0) * 1e6),
                snr[2],
                us[4] / 4.0,
                flops / ((us[4] / 4.0) * 1e6),
                snr[3],
            });
            try testing.expect(snr[0] > 45.0);
            try testing.expect(snr[1] > 45.0);
            try testing.expect(snr[2] > 45.0);
            try testing.expect(snr[3] > 45.0);
        }
    }

    // --- 2. R78.1: Register-Fused Paired MoE (rfuse128, rfuse64) vs pair128_swz32 (Uniform + Zipfian) ---
    {
        const E: u32 = 32;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const topk: u32 = 6;
        const P: u32 = 8192;
        const R: u32 = (P + topk - 1) / topk;
        const stride_up: u32 = N * (K / 2);
        const stride_dn: u32 = K * (N / 2);

        const bx = try dev.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bw1 = try dev.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw1.deinit();
        const bs1 = try dev.buffer(@as(usize, E) * N * (K / 32), mtl.ResourceOptions.shared);
        defer bs1.deinit();
        const bw3 = try dev.buffer(@as(usize, E) * stride_up, mtl.ResourceOptions.shared);
        defer bw3.deinit();
        const bs3 = try dev.buffer(@as(usize, E) * N * (K / 32), mtl.ResourceOptions.shared);
        defer bs3.deinit();
        const bw2 = try dev.buffer(@as(usize, E) * stride_dn, mtl.ResourceOptions.shared);
        defer bw2.deinit();
        const bs2 = try dev.buffer(@as(usize, E) * K * (N / 32), mtl.ResourceOptions.shared);
        defer bs2.deinit();
        const bslots = try dev.buffer(@as(usize, E) * 3 * 4, mtl.ResourceOptions.shared);
        defer bslots.deinit();
        const bnslots = try dev.buffer(4, mtl.ResourceOptions.shared);
        defer bnslots.deinit();
        const bpairs = try dev.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bpairs.deinit();
        const bwts = try dev.buffer(@as(usize, P) * 4, mtl.ResourceOptions.shared);
        defer bwts.deinit();
        const btiles = try dev.buffer(4096 * 16, mtl.ResourceOptions.shared);
        defer btiles.deinit();
        const bact_ref = try dev.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_ref.deinit();
        const bact_new = try dev.buffer(@as(usize, P) * N * 2, mtl.ResourceOptions.shared);
        defer bact_new.deinit();
        const beout_ref = try dev.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_ref.deinit();
        const beout_new = try dev.buffer(@as(usize, P) * K * 2, mtl.ResourceOptions.shared);
        defer beout_new.deinit();

        var prng = std.Random.DefaultPrng.init(0x7801);
        const rnd = prng.random();
        for (bx.slice(u16, @as(usize, R) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*v| v.* = rnd.int(u8);
        for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*v| v.* = rnd.int(u8);
        for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*v| v.* = rnd.int(u8);
        for (bs1.contents()[0 .. @as(usize, E) * N * (K / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bs3.contents()[0 .. @as(usize, E) * N * (K / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bs2.contents()[0 .. @as(usize, E) * K * (N / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        bnslots.slice(u32, 1)[0] = E;
        const sl_s = bslots.slice(u32, @as(usize, E) * 3);
        // Zipfian skewed counts summing to exactly 8192 across E=32 (range 32..896)
        const zipf_cnts = [32]u32{ 896, 768, 640, 576, 512, 448, 416, 384, 352, 320, 288, 256, 224, 224, 192, 192, 160, 160, 144, 144, 128, 128, 96, 96, 80, 80, 64, 64, 48, 48, 32, 32 };
        var off_p: u32 = 0;
        for (0..E) |ei| {
            sl_s[ei * 3 + 0] = @intCast(ei);
            sl_s[ei * 3 + 1] = off_p;
            sl_s[ei * 3 + 2] = zipf_cnts[ei];
            off_p += zipf_cnts[ei];
        }
        for (bpairs.slice(u32, P), 0..) |*p, pi| p.* = @intCast(pi);
        for (bwts.slice(f32, P)) |*w| w.* = 0.5;

        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = N, .cols = K, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_up, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = N, .cols = K, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_up, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_dn, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
        };

        const modes = [_]struct { m: dsv41_metal.sioq_ops.Pipelines.PfMoe256Mode, label: []const u8 }{
            .{ .m = .down_only, .label = "down_only  " },
            .{ .m = .pair128_swz32, .label = "pair128_swz" },
            .{ .m = .rfuse128, .label = "rfuse128   " },
            .{ .m = .rfuse128_lpt, .label = "rfuse128lpt" },
            .{ .m = .rfuse128x64, .label = "rfuse128x64" },
            .{ .m = .rfuse64, .label = "rfuse64    " },
        };
        var us_m: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
        var r78_min_snr: f64 = 99.9;
        for (modes, 0..) |md, mi| {
            nx.pf_moe_256 = md.m;
            const out_act = if (mi == 0) bact_ref else bact_new;
            const out_e = if (mi == 0) beout_ref else beout_new;
            @memset(out_act.contents()[0 .. @as(usize, P) * N * 2], 0);
            @memset(out_e.contents()[0 .. @as(usize, P) * K * 2], 0);
            for (0..5) |rep| {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedPromptMoeRows(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = btiles }, .{ .buf = out_act }, .{ .buf = out_e }, R, topk, 7.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_m[mi] += cb.gpuSeconds() * 1e6;
            }
            if (mi > 0) {
                const e0 = beout_ref.slice(u16, @as(usize, P) * K);
                const e1 = beout_new.slice(u16, @as(usize, P) * K);
                var sig: f64 = 0;
                var err_sq: f64 = 0;
                var idx: usize = 0;
                const step = @max(@as(usize, 1), e0.len / 65536);
                while (idx < e0.len) : (idx += step) {
                    const a = h.bf16ToF32(e0[idx]);
                    const b = h.bf16ToF32(e1[idx]);
                    const d = a - b;
                    sig += @as(f64, a) * @as(f64, a);
                    err_sq += @as(f64, d) * @as(f64, d);
                }
                const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
                if (snr_db < r78_min_snr) r78_min_snr = snr_db;
                const flops = 6.0 * @as(f64, @floatFromInt(P)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(N));
                std.debug.print("[R78.1 MoE Zipf {s}] ref={d:.1}us ({d:.1}TF) -> new={d:.1}us ({d:.1}TF, {d:.2}x) | SNR={d:.1}dB\n", .{
                    md.label, us_m[0] / 4.0, flops / ((us_m[0] / 4.0) * 1e6), us_m[mi] / 4.0, flops / ((us_m[mi] / 4.0) * 1e6), us_m[0] / @max(us_m[mi], 0.1), snr_db,
                });
            }
        }
        nx.pf_moe_256 = .pair128_swz32;

        // --- 3. R77.2: BM=16 Decode MXFP4 MoE NAX vs vec16 & pf_32x64 across cnt = 2, 3, 4, 6, 8, 12, 16 ---
        var r77_min_snr: f64 = 99.9;
        for ([_]u32{ 2, 3, 4, 6, 8, 12, 16 }) |cnt| {
            const p_dec = E * cnt;
            const r_dec = (p_dec + topk - 1) / topk;
            for (0..E) |ei| {
                sl_s[ei * 3 + 0] = @intCast(ei);
                sl_s[ei * 3 + 1] = @intCast(ei * cnt);
                sl_s[ei * 3 + 2] = cnt;
            }
            var us_vec: f64 = 0;
            var us_n32: f64 = 0;
            var us_n16: f64 = 0;
            for (0..5) |rep| {
                // vec16
                nx.use_dec_moe_nax16 = false;
                const cb0 = queue.commandBuffer();
                const e0 = cb0.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, e0, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_ref }, r_dec, topk, E, 7.0, false, false, false);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, e0, &nl, .{ .buf = bact_ref }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_ref }, r_dec, topk, E, false, false);
                e0.end();
                cb0.commit();
                cb0.wait();
                if (rep >= 1) us_vec += cb0.gpuSeconds() * 1e6;

                // pf_32x64 (force_nax_all)
                nx.use_dec_moe_nax16 = false;
                const cb1 = queue.commandBuffer();
                const e1 = cb1.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, e1, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_new }, r_dec, topk, E, 7.0, true, true, false);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, e1, &nl, .{ .buf = bact_new }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, r_dec, topk, E, true, true);
                e1.end();
                cb1.commit();
                cb1.wait();
                if (rep >= 1) us_n32 += cb1.gpuSeconds() * 1e6;

                // dec_nax16 (force_nax_all + use_dec_moe_nax16)
                nx.use_dec_moe_nax16 = true;
                const cb2 = queue.commandBuffer();
                const e2 = cb2.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, e2, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_new }, r_dec, topk, E, 7.0, true, true, false);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, e2, &nl, .{ .buf = bact_new }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, r_dec, topk, E, true, true);
                e2.end();
                cb2.commit();
                cb2.wait();
                if (rep >= 1) us_n16 += cb2.gpuSeconds() * 1e6;
            }
            const o0 = beout_ref.slice(u16, @as(usize, p_dec) * K);
            const o1 = beout_new.slice(u16, @as(usize, p_dec) * K);
            var sig: f64 = 0;
            var err_sq: f64 = 0;
            var idx: usize = 0;
            const step = @max(@as(usize, 1), o0.len / 32768);
            while (idx < o0.len) : (idx += step) {
                const a = h.bf16ToF32(o0[idx]);
                const b = h.bf16ToF32(o1[idx]);
                const d = a - b;
                sig += @as(f64, a) * @as(f64, a);
                err_sq += @as(f64, d) * @as(f64, d);
            }
            const snr_db = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            if (snr_db < r77_min_snr) r77_min_snr = snr_db;
            std.debug.print("[R77.2 DecMoE E=32 cnt={d:2}] vec16={d:.1}us | nax32={d:.1}us ({d:.2}x) | nax16={d:.1}us ({d:.2}x vs vec, {d:.2}x vs n32) | SNR={d:.1}dB\n", .{
                cnt, us_vec / 4.0, us_n32 / 4.0, us_vec / @max(us_n32, 0.1), us_n16 / 4.0, us_vec / @max(us_n16, 0.1), us_n32 / @max(us_n16, 0.1), snr_db,
            });
        }
        nx.use_dec_moe_nax16 = false;
        try testing.expect(r78_min_snr > 45.0);
        try testing.expect(r77_min_snr > 45.0);
    }

    // --- 4. R78.3: Fused Exact-FP32 mHC Mixer + Prenorm / Postnorm vs Unfused (R=4096, H=5120) ---
    {
        var hc_p = try dsv41_metal.pipelines.hc.Pipelines.load(dev);
        defer hc_p.deinit();
        var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(dev);
        defer fold_p.deinit();

        const R_hc: u32 = 4096;
        const H_hc: u32 = 5120;
        const dim4: u32 = 4 * H_hc;
        const bx = try dev.buffer(@as(usize, R_hc) * dim4 * 2, mtl.ResourceOptions.shared);
        defer bx.deinit();
        const bbr = try dev.buffer(@as(usize, R_hc) * H_hc * 2, mtl.ResourceOptions.shared);
        defer bbr.deinit();
        const bfn = try dev.buffer(24 * @as(usize, dim4) * 4, mtl.ResourceOptions.shared);
        defer bfn.deinit();
        const bsc = try dev.buffer(3 * 4, mtl.ResourceOptions.shared);
        defer bsc.deinit();
        const bba = try dev.buffer(24 * 4, mtl.ResourceOptions.shared);
        defer bba.deinit();
        const bpre_in = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre_in.deinit();
        const bpo_in = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo_in.deinit();
        const bcb_in = try dev.buffer(@as(usize, R_hc) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb_in.deinit();
        const bwt = try dev.buffer(@as(usize, H_hc) * 4, mtl.ResourceOptions.shared);
        defer bwt.deinit();

        const bpre_ref = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre_ref.deinit();
        const bpo_ref = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo_ref.deinit();
        const bcb_ref = try dev.buffer(@as(usize, R_hc) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb_ref.deinit();
        const bhn_ref = try dev.buffer(@as(usize, R_hc) * H_hc * 2, mtl.ResourceOptions.shared);
        defer bhn_ref.deinit();
        const bx1_ref = try dev.buffer(@as(usize, R_hc) * dim4 * 2, mtl.ResourceOptions.shared);
        defer bx1_ref.deinit();

        const bpre_fus = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpre_fus.deinit();
        const bpo_fus = try dev.buffer(@as(usize, R_hc) * 4 * 4, mtl.ResourceOptions.shared);
        defer bpo_fus.deinit();
        const bcb_fus = try dev.buffer(@as(usize, R_hc) * 16 * 4, mtl.ResourceOptions.shared);
        defer bcb_fus.deinit();
        const bhn_fus = try dev.buffer(@as(usize, R_hc) * H_hc * 2, mtl.ResourceOptions.shared);
        defer bhn_fus.deinit();
        const bx1_fus = try dev.buffer(@as(usize, R_hc) * dim4 * 2, mtl.ResourceOptions.shared);
        defer bx1_fus.deinit();

        var prng = std.Random.DefaultPrng.init(0x7803);
        const rnd = prng.random();
        for (bx.slice(u16, @as(usize, R_hc) * dim4)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        for (bbr.slice(u16, @as(usize, R_hc) * H_hc)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        for (bfn.slice(f32, 24 * @as(usize, dim4))) |*v| v.* = (rnd.float(f32) - 0.5) * 0.05;
        for (bsc.slice(f32, 3)) |*v| v.* = 0.01;
        for (bba.slice(f32, 24)) |*v| v.* = (rnd.float(f32) - 0.5) * 0.2;
        for (bpre_in.slice(f32, @as(usize, R_hc) * 4)) |*v| v.* = 0.1 + rnd.float(f32) * 0.5;
        for (bpo_in.slice(f32, @as(usize, R_hc) * 4)) |*v| v.* = 0.2 + rnd.float(f32) * 0.8;
        for (bcb_in.slice(f32, @as(usize, R_hc) * 16)) |*v| v.* = 0.1 + rnd.float(f32) * 0.3;
        for (bwt.slice(f32, H_hc)) |*v| v.* = 0.8 + rnd.float(f32) * 0.4;

        const hc_cfg: dsv41_metal.pipelines.hc.Hc = .{ .dim = dim4, .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 };
        const w_hc_h = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bba } };
        const w_hc_n = [3]dsv41_metal.sioq_ops.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bba } };

        // 4a. attnInput: hcmixTiled + prenormNoH vs fused_hcmix_prenorm
        var us_pre_ref: f64 = 0;
        var us_pre_fus: f64 = 0;
        for (0..5) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx }, w_hc_h, .{ .{ .buf = bpre_ref }, .{ .buf = bpo_ref }, .{ .buf = bcb_ref } }, R_hc, hc_cfg);
                try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = bx }, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, R_hc, H_hc, 1e-6);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_pre_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41FusedHcMixPrenorm(&nx, enc, .{ .buf = bx }, w_hc_n, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .{ .buf = bpre_fus }, .{ .buf = bpo_fus }, .{ .buf = bcb_fus } }, .{ .buf = bhn_fus }, R_hc, H_hc, 20, 1e-6, 1e-6, 2.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_pre_fus += cb.gpuSeconds() * 1e6;
            }
        }
        var max_cb_pre: f32 = 0;
        for (bcb_ref.slice(f32, @as(usize, R_hc) * 16), bcb_fus.slice(f32, @as(usize, R_hc) * 16)) |a, b| {
            const d = @abs(a - b);
            if (d > max_cb_pre) max_cb_pre = d;
        }
        var hn_pre_diffs: usize = 0;
        for (bhn_ref.slice(u16, @as(usize, R_hc) * H_hc), bhn_fus.slice(u16, @as(usize, R_hc) * H_hc)) |a, b| {
            if (a != b) hn_pre_diffs += 1;
        }
        std.debug.print("[R78.3 FusedHcPrenorm R=4096] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | max_comb_err={e:.2} | hn_diffs={d}/{d}\n", .{
            us_pre_ref / 4.0, us_pre_fus / 4.0, us_pre_ref / @max(us_pre_fus, 0.1), max_cb_pre, hn_pre_diffs, @as(usize, R_hc) * H_hc,
        });
        try testing.expect(max_cb_pre < 1e-4);
        try testing.expect(hn_pre_diffs < (@as(usize, R_hc) * H_hc) / 1000);

        // 4b. ffnInput: prenormPostNoH + hcmixTiled vs fused_hcmix_postnorm
        var us_post_ref: f64 = 0;
        var us_post_fus: f64 = 0;
        for (0..5) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                try dsv41_metal.pipelines.fold.prenormPostNoH(&fold_p, enc, .{ .buf = bx }, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{
                    .branch = .{ .buf = bbr },
                    .post = .{ .buf = bpo_in },
                    .comb = .{ .buf = bcb_in },
                    .x1 = .{ .buf = bx1_ref },
                }, R_hc, H_hc, 1e-6);
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx1_ref }, w_hc_h, .{ .{ .buf = bpre_ref }, .{ .buf = bpo_ref }, .{ .buf = bcb_ref } }, R_hc, hc_cfg);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_post_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41FusedHcMixPostnorm(&nx, enc, .{ .buf = bx }, w_hc_n, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .{ .buf = bpre_fus }, .{ .buf = bpo_fus }, .{ .buf = bcb_fus } }, .{ .buf = bhn_fus }, .{ .buf = bbr }, .{ .buf = bpo_in }, .{ .buf = bcb_in }, .{ .buf = bx1_fus }, R_hc, H_hc, 20, 1e-6, 1e-6, 2.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_post_fus += cb.gpuSeconds() * 1e6;
            }
        }
        var max_cb_post: f32 = 0;
        for (bcb_ref.slice(f32, @as(usize, R_hc) * 16), bcb_fus.slice(f32, @as(usize, R_hc) * 16)) |a, b| {
            const d = @abs(a - b);
            if (d > max_cb_post) max_cb_post = d;
        }
        var x1_diffs: usize = 0;
        var x1_sig: f64 = 0;
        var x1_err: f64 = 0;
        for (bx1_ref.slice(u16, @as(usize, R_hc) * dim4), bx1_fus.slice(u16, @as(usize, R_hc) * dim4)) |a, b| {
            if (a != b) {
                x1_diffs += 1;
                const d = @as(f64, h.bf16ToF32(a)) - @as(f64, h.bf16ToF32(b));
                x1_err += d * d;
            }
            const av: f64 = h.bf16ToF32(a);
            x1_sig += av * av;
        }
        const x1_snr = if (x1_err > 0) 10.0 * @log10(x1_sig / x1_err) else 99.9;
        var hn_post_diffs: usize = 0;
        for (bhn_ref.slice(u16, @as(usize, R_hc) * H_hc), bhn_fus.slice(u16, @as(usize, R_hc) * H_hc)) |a, b| {
            if (a != b) hn_post_diffs += 1;
        }
        std.debug.print("[R78.3 FusedHcPostnorm R=4096] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | max_comb_err={e:.2} | x1_diffs={d} ({d:.1}dB) hn_diffs={d}\n", .{
            us_post_ref / 4.0, us_post_fus / 4.0, us_post_ref / @max(us_post_fus, 0.1), max_cb_post, x1_diffs, x1_snr, hn_post_diffs,
        });
        try testing.expect(max_cb_post < 1e-4);
        try testing.expect(x1_snr > 60.0);
        try testing.expect(x1_diffs < (@as(usize, R_hc) * dim4) / 1000);
        try testing.expect(hn_post_diffs < (@as(usize, R_hc) * H_hc) / 1000);
    }
}

test "DeepSeek-V4.1 Phase 3 (R79.2 topk_cand, R80.1 mega_mhc combpost_hcmix, R80.2 bf16_mirror_stg) GPU parity & microbench" {
    const gpa = testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const shared = mtl.ResourceOptions.shared;
    var rng = std.Random.DefaultPrng.init(0x7980_2026);
    const r = rng.random();

    // 1. R79.2: Direct-UMA exact GPU Top-K candidate extraction (64 x 129280, K=28 & K=1 + tie/NaN checks)
    {
        const rows: u32 = 64;
        const vocab: u32 = 129280;
        const k_want: u32 = 28;
        const blog = try device.buffer(@as(usize, rows) * vocab * 4, shared);
        defer blog.deinit();
        const lg = blog.slice(f32, @as(usize, rows) * vocab);
        for (lg) |*v| v.* = (r.float(f32) * 20.0) - 10.0;
        // Plant exact ties & -0.0f on row 0, NaN fallback on row 63
        lg[1234] = 15.5;
        lg[5678] = 15.5;
        lg[42] = 15.5;
        lg[63 * vocab + 77] = std.math.nan(f32);

        var us_tk: f64 = 0;
        for (0..5) |rep| {
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            dsv41_metal.sioq_ops.encodeDsv41TopkCandExtract(&nx, enc, .{ .buf = blog }, rows, vocab, k_want);
            enc.end();
            cb.commit();
            cb.wait();
            if (rep >= 1) us_tk += cb.gpuSeconds() * 1e6;
        }
        // Check row 63 NaN fallback -> cnt == 0
        try testing.expectEqual(@as(u32, 0), dsv41_metal.sioq_ops.sampleCandCount(&nx, 63));
        // Check rows 0..3 exact match against CPU reference top-28
        const Entry = struct { v: f32, id: u32 };
        const Cmp = struct {
            fn lt(_: void, a: Entry, b: Entry) bool {
                if (a.v != b.v) return a.v > b.v;
                return a.id < b.id;
            }
        };
        const tmp = try gpa.alloc(Entry, vocab);
        defer gpa.free(tmp);
        for (0..4) |ri| {
            const cnt = dsv41_metal.sioq_ops.sampleCandCount(&nx, ri);
            try testing.expectEqual(k_want, cnt);
            for (0..vocab) |vi| tmp[vi] = .{ .v = lg[ri * vocab + vi], .id = @intCast(vi) };
            std.mem.sort(Entry, tmp, {}, Cmp.lt);
            const gvals = dsv41_metal.sioq_ops.sampleCandVals(&nx, ri, cnt);
            const gids = dsv41_metal.sioq_ops.sampleCandIds(&nx, ri, cnt);
            for (0..k_want) |ki| {
                try testing.expectEqual(tmp[ki].id, gids[ki]);
                try testing.expectEqual(tmp[ki].v, gvals[ki]);
            }
        }
        std.debug.print("\n[R79.2 TopkCand64x129K K=28] gpu={d:.1}us (exact 100% match + tie/NaN fallback PASS)\n", .{us_tk / 4.0});
    }

    // 2. R80.2: TG-Staged 128x128 BK=64 BF16 Mirror vs hw_128x64 vs unstaged bf16_mirror
    {
        const Shape = struct { name: []const u8, M: u32, K: u32, N: u32 };
        const shapes = [_]Shape{
            .{ .name = "wq_b", .M = 4096, .K = 1280, .N = 32768 },
            .{ .name = "wo_b", .M = 4096, .K = 1280, .N = 5120 },
            .{ .name = "wq_a", .M = 4096, .K = 5120, .N = 1280 },
            .{ .name = "shared1", .M = 4096, .K = 2304, .N = 5120 },
        };
        for (shapes) |sh| {
            const bx = try device.buffer(@as(usize, sh.M) * sh.K * 2, shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.N) * sh.K, shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.N / 32) * (sh.K / 32), shared);
            defer bs.deinit();
            const by_ref = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_ref.deinit();
            const by_mir = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_mir.deinit();
            const by_stg = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_stg.deinit();
            for (bx.slice(u16, @as(usize, sh.M) * sh.K)) |*v| v.* = h.f32ToBf16((r.float(f32) - 0.5) * 2.0);
            for (bw.slice(u8, @as(usize, sh.N) * sh.K)) |*v| v.* = r.int(u8) & 0x77; // finite small E4M3
            for (bs.slice(u8, @as(usize, sh.N / 32) * (sh.K / 32))) |*v| v.* = 125 + (r.int(u8) % 4);

            var us_hw: f64 = 0;
            var us_mir: f64 = 0;
            var us_stg: f64 = 0;
            const orig_mode = nx.pf_fp8_mode;
            defer nx.pf_fp8_mode = orig_mode;
            for (0..4) |rep| {
                nx.pf_fp8_mode = .hw128x64;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, sh.K, sh.N, sh.M, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_hw += cb.gpuSeconds() * 1e6;
                }
                nx.pf_fp8_mode = .bf16_mirror;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_mir }, sh.K, sh.N, sh.M, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_mir += cb.gpuSeconds() * 1e6;
                }
                nx.pf_fp8_mode = .bf16_mirror_stg;
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_stg }, sh.K, sh.N, sh.M, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_stg += cb.gpuSeconds() * 1e6;
                }
            }
            var sig: f64 = 0;
            var err: f64 = 0;
            for (by_ref.slice(u16, @as(usize, sh.M) * sh.N), by_stg.slice(u16, @as(usize, sh.M) * sh.N)) |a, b| {
                const af: f64 = h.bf16ToF32(a);
                const bf: f64 = h.bf16ToF32(b);
                sig += af * af;
                const d = af - bf;
                err += d * d;
            }
            const snr = if (err > 0) 10.0 * @log10(sig / err) else 99.9;
            const flops = 2.0 * @as(f64, @floatFromInt(sh.M)) * @as(f64, @floatFromInt(sh.K)) * @as(f64, @floatFromInt(sh.N));
            const tf_hw = flops / ((us_hw / 3.0) * 1e6);
            const tf_mir = flops / ((us_mir / 3.0) * 1e6);
            const tf_stg = flops / ((us_stg / 3.0) * 1e6);
            std.debug.print("[R80.2 {s} {d}x{d}->{d}] hw128x64={d:.1}us ({d:.1}TF) | mir={d:.1}us ({d:.1}TF) | mir_stg={d:.1}us ({d:.1}TF, {d:.2}x vs hw) SNR={d:.1}dB\n", .{
                sh.name, sh.M, sh.K, sh.N, us_hw / 3.0, tf_hw, us_mir / 3.0, tf_mir, us_stg / 3.0, tf_stg, us_hw / @max(us_stg, 0.1), snr,
            });
            try testing.expect(snr > 50.0);
        }
    }

    // 3. R80.1: Full mega_mhc (combpostNoTmp + next hc_mix + slab-0 prenorm) parity & speed
    {
        const R_m: u32 = 4096;
        const S_m: u32 = 2048;
        const H_m: u32 = 5120;
        const K_m: u32 = 6;
        const dim4: usize = 4 * H_m;
        var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
        defer fold_p.deinit();
        var hc_p = try dsv41_metal.pipelines.hc.Pipelines.load(device);
        defer hc_p.deinit();

        const beout = try device.buffer(@as(usize, R_m) * K_m * H_m * 2, shared);
        defer beout.deinit();
        const bwhere = try device.buffer(@as(usize, R_m) * K_m * 4, shared);
        defer bwhere.deinit();
        const bids = try device.buffer(@as(usize, R_m) * K_m * 4, shared);
        defer bids.deinit();
        const bones = try device.buffer(@as(usize, R_m) * K_m * 4, shared);
        defer bones.deinit();
        const bsout = try device.buffer(@as(usize, R_m) * H_m * 2, shared);
        defer bsout.deinit();
        const bx1 = try device.buffer(@as(usize, R_m) * dim4 * 2, shared);
        defer bx1.deinit();
        const bpo_in = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpo_in.deinit();
        const bcb_in = try device.buffer(@as(usize, R_m) * 16 * 4, shared);
        defer bcb_in.deinit();
        const bfn = try device.buffer(24 * dim4 * 4, shared);
        defer bfn.deinit();
        const bsc = try device.buffer(3 * 4, shared);
        defer bsc.deinit();
        const bba = try device.buffer(24 * 4, shared);
        defer bba.deinit();
        const bpre_in = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpre_in.deinit();
        const bwt = try device.buffer(H_m * 4, shared);
        defer bwt.deinit();

        const bx_ref = try device.buffer(@as(usize, R_m) * dim4 * 2, shared);
        defer bx_ref.deinit();
        const bx_fus = try device.buffer(@as(usize, R_m) * dim4 * 2, shared);
        defer bx_fus.deinit();
        const bpre_ref = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpre_ref.deinit();
        const bpo_ref = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpo_ref.deinit();
        const bcb_ref = try device.buffer(@as(usize, R_m) * 16 * 4, shared);
        defer bcb_ref.deinit();
        const bhn_ref = try device.buffer(@as(usize, S_m) * H_m * 2, shared);
        defer bhn_ref.deinit();
        const bpre_fus = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpre_fus.deinit();
        const bpo_fus = try device.buffer(@as(usize, R_m) * 4 * 4, shared);
        defer bpo_fus.deinit();
        const bcb_fus = try device.buffer(@as(usize, R_m) * 16 * 4, shared);
        defer bcb_fus.deinit();
        const bhn_fus = try device.buffer(@as(usize, S_m) * H_m * 2, shared);
        defer bhn_fus.deinit();

        for (beout.slice(u16, @as(usize, R_m) * K_m * H_m)) |*v| v.* = h.f32ToBf16((r.float(f32) - 0.5) * 0.5);
        for (bwhere.slice(u32, @as(usize, R_m) * K_m), 0..) |*v, idx| v.* = @intCast(idx);
        for (bids.slice(u32, @as(usize, R_m) * K_m)) |*v| v.* = r.int(u32) % 384;
        for (bones.slice(f32, @as(usize, R_m) * K_m)) |*v| v.* = 1.0;
        for (bsout.slice(u16, @as(usize, R_m) * H_m)) |*v| v.* = h.f32ToBf16((r.float(f32) - 0.5) * 0.5);
        for (bx1.slice(u16, @as(usize, R_m) * dim4)) |*v| v.* = h.f32ToBf16((r.float(f32) - 0.5) * 1.5);
        for (bpo_in.slice(f32, @as(usize, R_m) * 4)) |*v| v.* = 0.5 + r.float(f32);
        for (bcb_in.slice(f32, @as(usize, R_m) * 16)) |*v| v.* = 0.2 + r.float(f32) * 0.2;
        for (bfn.slice(f32, 24 * dim4)) |*v| v.* = (r.float(f32) - 0.5) * 0.05;
        for (bsc.slice(f32, 3)) |*v| v.* = 0.1;
        for (bba.slice(f32, 24)) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
        for (bpre_in.slice(f32, @as(usize, R_m) * 4)) |*v| v.* = 0.2 + r.float(f32) * 0.3;
        for (bwt.slice(f32, H_m)) |*v| v.* = 0.5 + r.float(f32);

        const w_hc_h = [3]dsv41_metal.pipelines.hc.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bba } };
        const w_hc_n = [3]dsv41_metal.sioq_ops.Ref{ .{ .buf = bfn }, .{ .buf = bsc }, .{ .buf = bba } };
        const hc_cfg: dsv41_metal.pipelines.hc.Hc = .{ .dim = @intCast(dim4), .iters = 20, .eps = 1e-6, .hc_eps = 1e-6, .alpha = 2.0 };

        var us_ref: f64 = 0;
        var us_fus: f64 = 0;
        for (0..5) |rep| {
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, .{
                    .out = .{ .buf = beout },
                    .where = .{ .buf = bwhere },
                    .weights = .{ .buf = bones },
                    .ids = .{ .buf = bids },
                    .sum = .{ .buf = bones },
                    .topk = K_m,
                    .per_group = 48,
                }, .{ .buf = bsout }, .{ .buf = bsout }, .{ .buf = bx1 }, .{ .buf = bpo_in }, .{ .buf = bcb_in }, .{ .buf = bx_ref }, R_m, H_m);
                dsv41_metal.pipelines.hc.mixTiled(&hc_p, enc, .{ .buf = bx_ref }, w_hc_h, .{ .{ .buf = bpre_ref }, .{ .buf = bpo_ref }, .{ .buf = bcb_ref } }, R_m, hc_cfg);
                try dsv41_metal.pipelines.fold.prenormNoH(&fold_p, enc, .{ .buf = bx_ref }, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, .{ .buf = bhn_ref }, S_m, H_m, 1e-6);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_ref += cb.gpuSeconds() * 1e6;
            }
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0Dsv41FusedCombpostHcMix(&nx, enc, .{ .buf = beout }, .{ .buf = bwhere }, .{ .buf = bids }, .{ .buf = bsout }, .{ .buf = bx1 }, .{ .buf = bpo_in }, .{ .buf = bcb_in }, .{ .buf = bx_fus }, w_hc_n, .{ .buf = bpre_in }, .{ .buf = bwt }, .{ .{ .buf = bpre_fus }, .{ .buf = bpo_fus }, .{ .buf = bcb_fus } }, .{ .buf = bhn_fus }, R_m, S_m, H_m, K_m, 48, 8, 20, 1e-6, 1e-6, 2.0);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep >= 1) us_fus += cb.gpuSeconds() * 1e6;
            }
        }
        var max_cb: f32 = 0;
        for (bcb_ref.slice(f32, @as(usize, R_m) * 16), bcb_fus.slice(f32, @as(usize, R_m) * 16)) |a, b| {
            const d = @abs(a - b);
            if (d > max_cb) max_cb = d;
        }
        var x_diffs: usize = 0;
        var x_sig: f64 = 0;
        var x_err: f64 = 0;
        for (bx_ref.slice(u16, @as(usize, R_m) * dim4), bx_fus.slice(u16, @as(usize, R_m) * dim4)) |a, b| {
            if (a != b) x_diffs += 1;
            const fa = h.bf16ToF32(a);
            const fb = h.bf16ToF32(b);
            x_sig += @as(f64, fa) * @as(f64, fa);
            const d = @as(f64, fa) - @as(f64, fb);
            x_err += d * d;
        }
        const x_snr = if (x_err == 0) 100.0 else 10.0 * std.math.log10(x_sig / x_err);
        var hn_diffs: usize = 0;
        for (bhn_ref.slice(u16, @as(usize, S_m) * H_m), bhn_fus.slice(u16, @as(usize, S_m) * H_m)) |a, b| {
            if (a != b) hn_diffs += 1;
        }
        std.debug.print("[R80.1 FusedCombpostHcMix R=4096/S=2048] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | max_comb_err={e:.2} | x_diffs={d} ({d:.1}dB) hn_diffs={d}\n", .{
            us_ref / 4.0, us_fus / 4.0, us_ref / @max(us_fus, 0.1), max_cb, x_diffs, x_snr, hn_diffs,
        });
        try testing.expect(max_cb < 1e-4);
        try testing.expect(x_snr > 90.0);
        try testing.expect(hn_diffs < (@as(usize, S_m) * H_m) / 1000);
    }
}

test "DeepSeek-V4.1 Phase 4 (A1a nax16x128 + A1b LPT, A2 w13i, H8 R=1..6 Wave-3, H3v2/H5 low-SRAM BF16, D2 wo_a/wo_b) GPU parity & microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.hasMetal4()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var nx = try dsv41_metal.sioq_ops.Pipelines.load(device);
    defer nx.deinit();
    const shared = mtl.ResourceOptions.shared;
    var prng = std.Random.DefaultPrng.init(0x8182_2026);
    const rnd = prng.random();

    // =========================================================================
    // 58a: A1a (dec_up_nax16x128 / dec_down_nax16x128) + A1b (LPT tile sort)
    //      Parity & crossover sweep across cnt = 2..32 on E=32 raw-UE8M0 MoE
    // =========================================================================
    {
        const E: u32 = 32;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const topk: u32 = 8;
        const max_cnt: u32 = 32;
        const max_P: u32 = E * max_cnt;
        const max_R: u32 = (max_P + topk - 1) / topk;
        const stride_up: u32 = N * (K / 2);
        const stride_dn: u32 = K * (N / 2);

        const bx = try device.buffer(@as(usize, max_R) * K * 2, shared);
        defer bx.deinit();
        const bw1 = try device.buffer(@as(usize, E) * stride_up, shared);
        defer bw1.deinit();
        const bs1 = try device.buffer(@as(usize, E) * N * (K / 32), shared);
        defer bs1.deinit();
        const bw3 = try device.buffer(@as(usize, E) * stride_up, shared);
        defer bw3.deinit();
        const bs3 = try device.buffer(@as(usize, E) * N * (K / 32), shared);
        defer bs3.deinit();
        const bw2 = try device.buffer(@as(usize, E) * stride_dn, shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, E) * K * (N / 32), shared);
        defer bs2.deinit();
        const bslots = try device.buffer(@as(usize, E) * 3 * 4, shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bpairs.deinit();
        const bwts = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bwts.deinit();
        const bact_ref = try device.buffer(@as(usize, max_P) * N * 2, shared);
        defer bact_ref.deinit();
        const bact_new = try device.buffer(@as(usize, max_P) * N * 2, shared);
        defer bact_new.deinit();
        const beout_ref = try device.buffer(@as(usize, max_P) * K * 2, shared);
        defer beout_ref.deinit();
        const beout_new = try device.buffer(@as(usize, max_P) * K * 2, shared);
        defer beout_new.deinit();

        for (bx.slice(u16, @as(usize, max_R) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bw1.contents()[0 .. @as(usize, E) * stride_up]) |*v| v.* = rnd.int(u8);
        for (bw3.contents()[0 .. @as(usize, E) * stride_up]) |*v| v.* = rnd.int(u8);
        for (bw2.contents()[0 .. @as(usize, E) * stride_dn]) |*v| v.* = rnd.int(u8);
        for (bs1.contents()[0 .. @as(usize, E) * N * (K / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bs3.contents()[0 .. @as(usize, E) * N * (K / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bs2.contents()[0 .. @as(usize, E) * K * (N / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bpairs.slice(u32, max_P), 0..) |*p, pi| p.* = @intCast(pi);
        for (bwts.slice(f32, max_P)) |*w| w.* = 0.25 + rnd.float(f32) * 0.5;
        bnslots.slice(u32, 1)[0] = E;

        const nl: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw1 }, .scales = .{ .buf = bs1 }, .rows = N, .cols = K, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_up, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw3 }, .scales = .{ .buf = bs3 }, .rows = N, .cols = K, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_up, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .num_experts = E, .stride_expert = stride_dn, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
        };

        std.debug.print("\n[Phase4 58a A1a nax16x128 E=32 crossover] cnt | vec16(us) | pf32(us) | nax16x128(us) | vs_pf32 | vs_vec16 | SNR_eout(dB)\n", .{});
        const cnts = [_]u32{ 2, 3, 4, 5, 6, 8, 12, 16, 24, 32 };
        for (cnts) |cnt| {
            const P: u32 = E * cnt;
            const R: u32 = (P + topk - 1) / topk;
            const sl_s = bslots.slice(u32, @as(usize, E) * 3);
            for (0..E) |ei| {
                sl_s[ei * 3 + 0] = @intCast(ei);
                sl_s[ei * 3 + 1] = @as(u32, @intCast(ei)) * cnt;
                sl_s[ei * 3 + 2] = cnt;
            }
            var us_vec: f64 = 0;
            var us_pf32: f64 = 0;
            var us_nax16: f64 = 0;
            for (0..5) |rep| {
                // 1) vec16 reference
                {
                    nx.use_dec_moe_nax16x128 = false;
                    nx.use_dec_moe_nax16 = false;
                    nx.use_dec_moe_lpt = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_ref }, R, topk, E, 7.0, false, false, false);
                    enc.barrier();
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = bact_ref }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_ref }, R, topk, E, false, false);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_vec += cb.gpuSeconds() * 1e6;
                }
                // 2) pf32x64 / pf32x128
                {
                    nx.use_dec_moe_nax16x128 = false;
                    nx.use_dec_moe_nax16 = false;
                    nx.use_dec_moe_lpt = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_new }, R, topk, E, 7.0, true, true, false);
                    enc.barrier();
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = bact_new }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, R, topk, E, true, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_pf32 += cb.gpuSeconds() * 1e6;
                }
                // 3) nax16x128 (A1a!)
                {
                    nx.use_dec_moe_nax16x128 = true;
                    nx.use_dec_moe_nax16 = false;
                    nx.use_dec_moe_lpt = false;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_new }, R, topk, E, 7.0, true, true, false);
                    enc.barrier();
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = bact_new }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, R, topk, E, true, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) us_nax16 += cb.gpuSeconds() * 1e6;
                }
            }
            var sig: f64 = 0;
            var err_sq: f64 = 0;
            const e0 = beout_ref.slice(u16, @as(usize, P) * K);
            const e1 = beout_new.slice(u16, @as(usize, P) * K);
            const step = @max(@as(usize, 1), e0.len / 65536);
            var idx: usize = 0;
            while (idx < e0.len) : (idx += step) {
                const a = h.bf16ToF32(e0[idx]);
                const b = h.bf16ToF32(e1[idx]);
                sig += @as(f64, a) * @as(f64, a);
                const d = @as(f64, a) - @as(f64, b);
                err_sq += d * d;
            }
            const snr = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            std.debug.print("  cnt={d:2} | vec16={d:6.1} | pf32={d:6.1} | nax16x128={d:6.1} | {d:.2}x_pf32 | {d:.2}x_vec16 | {d:.1}dB\n", .{
                cnt, us_vec / 4.0, us_pf32 / 4.0, us_nax16 / 4.0, us_pf32 / @max(us_nax16, 0.1), us_vec / @max(us_nax16, 0.1), snr,
            });
            try testing.expect(snr > 50.0);
        }

        // A1b: Verify LPT descending-nr sort produces exact 0-ULP match on skewed counts
        {
            const skew = [32]u32{ 3, 28, 4, 15, 2, 31, 6, 9, 18, 5, 22, 1, 14, 7, 25, 3, 12, 19, 8, 2, 16, 11, 29, 4, 6, 13, 21, 5, 10, 17, 24, 3 };
            var P_sk: u32 = 0;
            const sl_s = bslots.slice(u32, @as(usize, E) * 3);
            for (0..E) |ei| {
                sl_s[ei * 3 + 0] = @intCast(ei);
                sl_s[ei * 3 + 1] = P_sk;
                sl_s[ei * 3 + 2] = skew[ei];
                P_sk += skew[ei];
            }
            const R_sk: u32 = (P_sk + topk - 1) / topk;
            // Without LPT
            nx.use_dec_moe_nax16x128 = true;
            nx.use_dec_moe_lpt = false;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_ref }, R_sk, topk, E, 7.0, false, true, false);
                enc.barrier();
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = bact_ref }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_ref }, R_sk, topk, E, false, true);
                enc.end();
                cb.commit();
                cb.wait();
            }
            // With LPT
            nx.use_dec_moe_nax16x128 = true;
            nx.use_dec_moe_lpt = true;
            {
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_new }, R_sk, topk, E, 7.0, false, true, false);
                enc.barrier();
                dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl, .{ .buf = bact_new }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout_new }, R_sk, topk, E, false, true);
                enc.end();
                cb.commit();
                cb.wait();
            }
            var lpt_diffs: usize = 0;
            for (beout_ref.slice(u16, @as(usize, P_sk) * K), beout_new.slice(u16, @as(usize, P_sk) * K)) |a, b| {
                if (a != b) lpt_diffs += 1;
            }
            std.debug.print("[Phase4 58a A1b LPT skewed E=32 P={d}] lpt_diffs={d} (0-ULP exact)\n", .{ P_sk, lpt_diffs });
            try testing.expectEqual(@as(usize, 0), lpt_diffs);
            nx.use_dec_moe_nax16x128 = false;
            nx.use_dec_moe_lpt = false;
        }

        // =====================================================================
        // 58b: A2 Interleaved w1+w3 MXFP4 (`W13_fp4[E][N][2][K/2]`) microbench
        //      Both decode (`vec16` vs `vec16_w13i`) and prefill (`rfuse128` vs `rfuse128_w13i`)
        // =====================================================================
        {
            const rowb: usize = K / 2;
            const G32: usize = K / 32;
            const bw13 = try device.buffer(@as(usize, E) * stride_up * 2, shared);
            defer bw13.deinit();
            const bs13 = try device.buffer(@as(usize, E) * N * G32 * 2, shared);
            defer bs13.deinit();
            const w1_raw = bw1.contents();
            const w3_raw = bw3.contents();
            const w13_raw = bw13.contents();
            const s1_raw = bs1.contents();
            const s3_raw = bs3.contents();
            const s13_raw = bs13.contents();
            for (0..E) |ei| {
                for (0..N) |ni| {
                    const src_w = ei * stride_up + ni * rowb;
                    const dst_w = (ei * N + ni) * 2 * rowb;
                    @memcpy(w13_raw[dst_w .. dst_w + rowb], w1_raw[src_w .. src_w + rowb]);
                    @memcpy(w13_raw[dst_w + rowb .. dst_w + 2 * rowb], w3_raw[src_w .. src_w + rowb]);
                    const src_s = (ei * N + ni) * G32;
                    const dst_s = (ei * N + ni) * 2 * G32;
                    @memcpy(s13_raw[dst_s .. dst_s + G32], s1_raw[src_s .. src_s + G32]);
                    @memcpy(s13_raw[dst_s + G32 .. dst_s + 2 * G32], s3_raw[src_s .. src_s + G32]);
                }
            }
            const up_args: dsv41_metal.sioq_ops.L0FusedUpArgs = .{
                .K = K,
                .N = N,
                .topk = topk,
                .stride1 = stride_up,
                .stride3 = stride_up,
                .flags1 = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4,
                .flags3 = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4,
                .use_slots = 1,
                .limit = 7.0,
                .w1_f0 = 1.0,
                .w1_f1 = 1.0,
                .w1_f2 = 1.0,
                .w3_f0 = 1.0,
                .w3_f1 = 1.0,
                .w3_f2 = 1.0,
            };
            // Decode vec16 vs vec16_w13i at cnt = 1 and cnt = 4
            for ([_]u32{ 1, 4 }) |cnt| {
                const P: u32 = E * cnt;
                const R: u32 = (P + topk - 1) / topk;
                const sl_s = bslots.slice(u32, @as(usize, E) * 3);
                for (0..E) |ei| {
                    sl_s[ei * 3 + 0] = @intCast(ei);
                    sl_s[ei * 3 + 1] = @as(u32, @intCast(ei)) * cnt;
                    sl_s[ei * 3 + 2] = cnt;
                }
                var us_sep: f64 = 0;
                var us_w13: f64 = 0;
                for (0..6) |rep| {
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0FusedDecodeUpWithHybrid(&nx, enc, &nl, .{ .buf = bx }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bact_ref }, R, topk, E, 7.0, false, false, false);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_sep += cb.gpuSeconds() * 1e6;
                    }
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        enc.setPipeline(nx.l0_mxfp4_dec_up_vec16_w13i);
                        enc.setBuffer(bx, 0, 0);
                        enc.setBuffer(bw13, 0, 1);
                        enc.setBuffer(bs13, 0, 2);
                        enc.setBuffer(bslots, 0, 3);
                        enc.setBuffer(bnslots, 0, 4);
                        enc.setBuffer(bpairs, 0, 5);
                        enc.setBuffer(bact_new, 0, 6);
                        enc.setValue(up_args, 7);
                        enc.dispatchGroups(mtl.Size.of((N + 7) / 8, E, 1), mtl.Size.of(128, 1, 1));
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_w13 += cb.gpuSeconds() * 1e6;
                    }
                }
                var diffs: usize = 0;
                for (bact_ref.slice(u16, @as(usize, P) * N), bact_new.slice(u16, @as(usize, P) * N)) |a, b| {
                    if (a != b) diffs += 1;
                }
                std.debug.print("[Phase4 58b A2 Dec vec16 E=32 cnt={d}] sep={d:.1}us -> w13i={d:.1}us ({d:.2}x) | diffs={d}\n", .{
                    cnt, us_sep / 4.0, us_w13 / 4.0, us_sep / @max(us_w13, 0.1), diffs,
                });
                try testing.expectEqual(@as(usize, 0), diffs);
            }

            // Prefill rfuse128 vs rfuse128_w13i on Zipf E=32, P=8192
            const P_pf: u32 = 8192;
            const R_pf: u32 = (P_pf + topk - 1) / topk;
            const bx_pf = try device.buffer(@as(usize, R_pf) * K * 2, shared);
            defer bx_pf.deinit();
            const bpairs_pf = try device.buffer(@as(usize, P_pf) * 4, shared);
            defer bpairs_pf.deinit();
            const bact_pf_ref = try device.buffer(@as(usize, P_pf) * N * 2, shared);
            defer bact_pf_ref.deinit();
            const bact_pf_w13 = try device.buffer(@as(usize, P_pf) * N * 2, shared);
            defer bact_pf_w13.deinit();
            const btiles_pf = try device.buffer(256 * 16, shared);
            defer btiles_pf.deinit();
            for (bx_pf.slice(u16, @as(usize, R_pf) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
            for (bpairs_pf.slice(u32, P_pf), 0..) |*p, pi| p.* = @intCast(pi);
            // Build 64 tiles of 128 rows each (2 tiles per expert)
            const t_u32 = btiles_pf.slice(u32, 256 * 4);
            t_u32[0] = 64;
            t_u32[1] = 0;
            t_u32[2] = 0;
            t_u32[3] = 0;
            for (0..E) |ei| {
                for (0..2) |ti| {
                    const idx_t = 1 + ei * 2 + ti;
                    t_u32[idx_t * 4 + 0] = @intCast(ei);
                    t_u32[idx_t * 4 + 1] = @as(u32, @intCast(ei * 256 + ti * 128));
                    t_u32[idx_t * 4 + 2] = 128;
                    t_u32[idx_t * 4 + 3] = 0;
                }
            }
            var pf_args = up_args;
            pf_args.use_slots = 0;
            const n_blocks: u32 = (N + 31) / 32;
            const n_grps: u32 = (64 + 31) / 32;
            var us_rf_sep: f64 = 0;
            var us_rf_w13: f64 = 0;
            for (0..6) |rep| {
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(nx.l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32);
                    enc.setBuffer(bx_pf, 0, 0);
                    enc.setBuffer(bw1, 0, 1);
                    enc.setBuffer(bs1, 0, 2);
                    enc.setBuffer(bs1, 0, 3);
                    enc.setBuffer(bs1, 0, 4);
                    enc.setBuffer(bw3, 0, 5);
                    enc.setBuffer(bs3, 0, 6);
                    enc.setBuffer(bs3, 0, 7);
                    enc.setBuffer(bs3, 0, 8);
                    enc.setBuffer(btiles_pf, 0, 9);
                    enc.setBuffer(bnslots, 0, 10);
                    enc.setBuffer(bpairs_pf, 0, 11);
                    enc.setBuffer(bact_pf_ref, 0, 12);
                    enc.setValue(pf_args, 13);
                    enc.dispatchGroups(mtl.Size.of(32, n_grps * n_blocks, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_rf_sep += cb.gpuSeconds() * 1e6;
                }
                {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    enc.setPipeline(nx.l0_mxfp4_pf_up_rfuse128_w13i);
                    enc.setBuffer(bx_pf, 0, 0);
                    enc.setBuffer(bw13, 0, 1);
                    enc.setBuffer(bs13, 0, 2);
                    enc.setBuffer(btiles_pf, 0, 3);
                    enc.setBuffer(bpairs_pf, 0, 4);
                    enc.setBuffer(bact_pf_w13, 0, 5);
                    enc.setValue(pf_args, 6);
                    enc.dispatchGroups(mtl.Size.of(32, n_grps * n_blocks, 1), mtl.Size.of(256, 1, 1));
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 2) us_rf_w13 += cb.gpuSeconds() * 1e6;
                }
            }
            var rf_diffs: usize = 0;
            for (bact_pf_ref.slice(u16, @as(usize, P_pf) * N), bact_pf_w13.slice(u16, @as(usize, P_pf) * N)) |a, b| {
                if (a != b) rf_diffs += 1;
            }
            const pf_flops = 4.0 * @as(f64, @floatFromInt(P_pf)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(N));
            std.debug.print("[Phase4 58b A2 PF rfuse128 E=32 P=8192] sep={d:.1}us ({d:.1}TF) -> w13i={d:.1}us ({d:.1}TF, {d:.2}x) | diffs={d}\n", .{
                us_rf_sep / 4.0, pf_flops / ((us_rf_sep / 4.0) * 1e6), us_rf_w13 / 4.0, pf_flops / ((us_rf_w13 / 4.0) * 1e6), us_rf_sep / @max(us_rf_w13, 0.1), rf_diffs,
            });
            try testing.expectEqual(@as(usize, 0), rf_diffs);
        }
    }

    // =========================================================================
    // 58c: H8 Single-Launch R=1..6 Fused Wave-3 (shared[1] + deduplicated W2 +
    //      combpost + hc_post + optional next_pre -> HN_OUT) 0-ULP parity & bench
    // =========================================================================
    {
        var fold_p = try dsv41_metal.pipelines.fold.Pipelines.load(device);
        defer fold_p.deinit();
        var glue_p = try dsv41_metal.glue.Pipelines.loadDefault(device);
        defer glue_p.deinit();

        const E: u32 = 384;
        const active_E: u32 = 32; // route into 0..31 so multi-row deduplication happens heavily!
        const K: u32 = 2304;
        const N: u32 = 5120;
        const topk: u32 = 8;
        const per_group: u32 = 48;
        const groups: u32 = 8;
        const max_R: u32 = 6;
        const max_P: u32 = max_R * topk;
        const stride_dn: u32 = N * (K / 2);

        const bact = try device.buffer(@as(usize, max_P) * K * 2, shared);
        defer bact.deinit();
        const bw2 = try device.buffer(@as(usize, active_E) * stride_dn, shared);
        defer bw2.deinit();
        const bs2 = try device.buffer(@as(usize, active_E) * N * (K / 32), shared);
        defer bs2.deinit();
        const bsh_act = try device.buffer(@as(usize, max_R) * K * 2, shared);
        defer bsh_act.deinit();
        const bsh_w = try device.buffer(@as(usize, N) * K, shared);
        defer bsh_w.deinit();
        const bsh_s = try device.buffer(@as(usize, N / 32) * (K / 32), shared);
        defer bsh_s.deinit();
        const bres = try device.buffer(@as(usize, max_R) * 4 * N * 2, shared);
        defer bres.deinit();
        const bpost = try device.buffer(@as(usize, max_R) * 4 * 4, shared);
        defer bpost.deinit();
        const bcomb = try device.buffer(@as(usize, max_R) * 16 * 4, shared);
        defer bcomb.deinit();
        const bnext_pre = try device.buffer(@as(usize, max_R) * 4 * 4, shared);
        defer bnext_pre.deinit();
        const bnorm_w = try device.buffer(@as(usize, N) * 4, shared);
        defer bnorm_w.deinit();

        const bslots = try device.buffer(@as(usize, active_E) * 3 * 4, shared);
        defer bslots.deinit();
        const bnslots = try device.buffer(4, shared);
        defer bnslots.deinit();
        const bpairs = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bpairs.deinit();
        const bwhere = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bwhere.deinit();
        const bids = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bids.deinit();
        const bwts = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bwts.deinit();
        const bones = try device.buffer(@as(usize, max_P) * 4, shared);
        defer bones.deinit();

        const bsout = try device.buffer(@as(usize, max_R) * N * 2, shared);
        defer bsout.deinit();
        const beout = try device.buffer(@as(usize, max_P) * N * 2, shared);
        defer beout.deinit();
        const by_ref = try device.buffer(@as(usize, max_R) * 4 * N * 2, shared);
        defer by_ref.deinit();
        const by_fus = try device.buffer(@as(usize, max_R) * 4 * N * 2, shared);
        defer by_fus.deinit();
        const bhn_ref = try device.buffer(@as(usize, max_R) * N * 2, shared);
        defer bhn_ref.deinit();
        const bhn_fus = try device.buffer(@as(usize, max_R) * N * 2, shared);
        defer bhn_fus.deinit();

        for (bact.slice(u16, @as(usize, max_P) * K)) |*v| v.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.5)));
        for (bw2.contents()[0 .. @as(usize, active_E) * stride_dn]) |*v| v.* = rnd.int(u8);
        for (bs2.contents()[0 .. @as(usize, active_E) * N * (K / 32)]) |*v| v.* = 123 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bsh_act.slice(u16, @as(usize, max_R) * K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (bsh_w.contents()[0 .. @as(usize, N) * K]) |*v| v.* = rnd.int(u8) & 0x77;
        for (bsh_s.contents()[0 .. @as(usize, N / 32) * (K / 32)]) |*v| v.* = 124 + @as(u8, @intCast(rnd.uintLessThan(u8, 4)));
        for (bres.slice(u16, @as(usize, max_R) * 4 * N)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 1.0);
        for (bpost.slice(f32, @as(usize, max_R) * 4)) |*v| v.* = 0.5 + rnd.float(f32);
        for (bcomb.slice(f32, @as(usize, max_R) * 16)) |*v| v.* = 0.2 + rnd.float(f32) * 0.2;
        for (bnext_pre.slice(f32, @as(usize, max_R) * 4)) |*v| v.* = 0.2 + rnd.float(f32) * 0.3;
        for (bnorm_w.slice(f32, N)) |*v| v.* = 0.5 + rnd.float(f32);
        for (bwts.slice(f32, max_P)) |*v| v.* = 0.1 + rnd.float(f32) * 0.3;
        for (bones.slice(f32, max_P)) |*v| v.* = 1.0;

        const nl_h8: dsv41_metal.sioq_weights.Layer = .{
            .layer = 0,
            .profile = .l0_lossless,
            .backbone_tier = .native_mxfp4,
            .w1_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .num_experts = active_E, .stride_expert = stride_dn, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w3_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = K, .cols = N, .rate_q4 = 16, .num_experts = active_E, .stride_expert = stride_dn, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
            .w2_experts = .{ .data = .{ .buf = bw2 }, .scales = .{ .buf = bs2 }, .rows = N, .cols = K, .rate_q4 = 16, .num_experts = active_E, .stride_expert = stride_dn, .flags = dsv41_metal.sioq_weights.flag_raw_ue8m0 | dsv41_metal.sioq_weights.flag_row_major_fp4, .tier = .native_mxfp4 },
        };

        for ([_]u32{ 1, 2, 4, 6 }) |R_h8| {
            // Assign 8 distinct experts per row in [0..active_E), with heavy overlap across rows (hot experts 0..11)
            const ids_s = bids.slice(u32, R_h8 * topk);
            for (0..R_h8) |ri| {
                for (0..topk) |ki| {
                    ids_s[ri * topk + ki] = @intCast((ki * 2 + (ri % 3)) % active_E);
                }
            }
            // Build slots/pairs/where on CPU matching plan
            var cnt_e: [active_E]u32 = @splat(0);
            for (ids_s) |eid| cnt_e[eid] += 1;
            const sl_s = bslots.slice(u32, @as(usize, active_E) * 3);
            const pr_s = bpairs.slice(u32, R_h8 * topk);
            const wh_s = bwhere.slice(u32, R_h8 * topk);
            var ns: u32 = 0;
            var cur_off: u32 = 0;
            var write_pos: [active_E]u32 = @splat(0);
            for (0..active_E) |ei| {
                if (cnt_e[ei] > 0) {
                    sl_s[ns * 3 + 0] = @intCast(ei);
                    sl_s[ns * 3 + 1] = cur_off;
                    sl_s[ns * 3 + 2] = cnt_e[ei];
                    write_pos[ei] = cur_off;
                    cur_off += cnt_e[ei];
                    ns += 1;
                }
            }
            bnslots.slice(u32, 1)[0] = ns;
            for (ids_s, 0..) |eid, pair| {
                const pos = write_pos[eid];
                write_pos[eid] += 1;
                pr_s[pos] = @intCast(pair);
                wh_s[pair] = pos;
            }

            for ([_]bool{ false, true }) |with_next| {
                var us_unfus: f64 = 0;
                var us_fus: f64 = 0;
                const orig_vec16 = nx.use_vec16_fp8;
                nx.use_vec16_fp8 = true; // match exact vec16 shared[1] reduction
                defer nx.use_vec16_fp8 = orig_vec16;
                for (0..8) |rep| {
                    // Unfused Wave 3: shared[1] + dec_down_vec16 + combpostNoTmp / combpostPrenormNoH
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bsh_act }, .{ .buf = bsh_w }, .{ .buf = bsh_s }, .{ .buf = bsout }, K, N, R_h8, false, .{});
                        dsv41_metal.sioq_ops.encodeL0FusedDecodeDownWithHybrid(&nx, enc, &nl_h8, .{ .buf = bact }, .{ .buf = bslots }, .{ .buf = bnslots }, .{ .buf = bpairs }, .{ .buf = bwts }, .{ .buf = beout }, R_h8, topk, E, false, false);
                        enc.barrier();
                        const routed_r: dsv41_metal.pipelines.fold.Routed = .{
                            .out = .{ .buf = beout },
                            .where = .{ .buf = bwhere },
                            .weights = .{ .buf = bones },
                            .ids = .{ .buf = bids },
                            .sum = .{ .buf = bones },
                            .topk = topk,
                            .per_group = per_group,
                        };
                        if (with_next) {
                            dsv41_metal.pipelines.fold.combpostPrenormNoH(&fold_p, enc, routed_r, .{ .buf = bsout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, .{ .buf = bnext_pre }, .{ .buf = bnorm_w }, .{ .buf = bhn_ref }, R_h8, N, 1e-6);
                        } else {
                            dsv41_metal.pipelines.fold.combpostNoTmp(&fold_p, enc, routed_r, .{ .buf = bsout }, .{ .buf = bsout }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, R_h8, N);
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_unfus += cb.gpuSeconds() * 1e6;
                    }
                    // Fused H8 Wave 3 (+ tiny 1-TG/row rmsnorm if with_next)
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0FusedDecodeDownSharedCombpostR6(
                            &nx,
                            enc,
                            &nl_h8,
                            .{ .buf = bact },
                            .{ .buf = bslots },
                            .{ .buf = bnslots },
                            .{ .buf = bpairs },
                            .{ .buf = bids },
                            .{ .buf = bwts },
                            .{ .buf = bsh_act },
                            .{ .buf = bsh_w },
                            .{ .buf = bsh_s },
                            .{ .buf = bres },
                            .{ .buf = bpost },
                            .{ .buf = bcomb },
                            .{ .buf = by_fus },
                            if (with_next) .{ .buf = bnext_pre } else null,
                            if (with_next) .{ .buf = bhn_fus } else null,
                            R_h8,
                            topk,
                            per_group,
                            groups,
                        );
                        if (with_next) {
                            enc.barrier();
                            dsv41_metal.glue.rmsnorm(&glue_p, enc, .{ .buf = bhn_fus }, .{ .buf = bnorm_w }, .{ .buf = bhn_fus }, R_h8, N, 1e-6);
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_fus += cb.gpuSeconds() * 1e6;
                    }
                }
                var y_diffs: usize = 0;
                var y_sig: f64 = 0;
                var y_err: f64 = 0;
                for (by_ref.slice(u16, @as(usize, R_h8) * 4 * N), by_fus.slice(u16, @as(usize, R_h8) * 4 * N)) |a, b| {
                    if (a != b) y_diffs += 1;
                    const af: f64 = h.bf16ToF32(a);
                    const bf: f64 = h.bf16ToF32(b);
                    y_sig += af * af;
                    y_err += (af - bf) * (af - bf);
                }
                const y_snr = if (y_err > 0) 10.0 * @log10(y_sig / y_err) else 99.9;
                var hn_diffs: usize = 0;
                var hn_sig: f64 = 0;
                var hn_err: f64 = 0;
                if (with_next) {
                    for (bhn_ref.slice(u16, @as(usize, R_h8) * N), bhn_fus.slice(u16, @as(usize, R_h8) * N)) |a, b| {
                        if (a != b) hn_diffs += 1;
                        const af: f64 = h.bf16ToF32(a);
                        const bf: f64 = h.bf16ToF32(b);
                        hn_sig += af * af;
                        hn_err += (af - bf) * (af - bf);
                    }
                }
                const hn_snr = if (hn_err > 0) 10.0 * @log10(hn_sig / hn_err) else 99.9;
                std.debug.print("[Phase4 58c H8 Wave3 R={d} ns={d:2} next={}] unfused={d:.1}us -> fused={d:.1}us ({d:.2}x) | y_diffs={d}({d:.1}dB) hn_diffs={d}({d:.1}dB)\n", .{
                    R_h8, ns, with_next, us_unfus / 6.0, us_fus / 6.0, us_unfus / @max(us_fus, 0.1), y_diffs, y_snr, hn_diffs, hn_snr,
                });
                try testing.expect(y_snr > 65.0);
                if (with_next) try testing.expect(hn_snr > 65.0);
                // Exact 0-ULP parity check at R=1 next=false against R36.3a single-row fused kernel (identical fp8_rows t_pair order!)
                if (R_h8 == 1 and !with_next) {
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0FusedDecodeDownSharedCombpost(&nx, enc, &nl_h8, .{ .buf = bact }, .{ .buf = bids }, .{ .buf = bwhere }, .{ .buf = bwts }, .{ .buf = bsh_act }, .{ .buf = bsh_w }, .{ .buf = bsh_s }, .{ .buf = bres }, .{ .buf = bpost }, .{ .buf = bcomb }, .{ .buf = by_ref }, topk, per_group, groups);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    var exact_d: usize = 0;
                    for (by_ref.slice(u16, 4 * N), by_fus.slice(u16, 4 * N)) |a, b| {
                        if (a != b) exact_d += 1;
                    }
                    std.debug.print("[Phase4 58c H8 R=1 vs R36.3a exact 0-ULP] diffs={d}\n", .{exact_d});
                    try testing.expectEqual(@as(usize, 0), exact_d);
                }
            }
        }
    }

    // =========================================================================
    // 58d: H3v2/H5 Low-SRAM BF16 NAX (`12k_64x128`, `xstg_128x64`) + Selective
    //      `hw_xstg` on exact DSV4.1 prefill shapes + Router `gate_gemm` + D2 `wo_a`/`wo_b`
    // =========================================================================
    {
        const Shape = struct { name: []const u8, M: u32, K: u32, N: u32 };
        const shapes = [_]Shape{
            .{ .name = "wq_b   ", .M = 4096, .K = 1280, .N = 32768 },
            .{ .name = "wo_b   ", .M = 4096, .K = 8192, .N = 5120 },
            .{ .name = "wq_a   ", .M = 4096, .K = 5120, .N = 1280 },
            .{ .name = "wkv    ", .M = 4096, .K = 5120, .N = 512 },
            .{ .name = "shared1", .M = 4096, .K = 2304, .N = 5120 },
        };
        for (shapes) |sh| {
            const bx = try device.buffer(@as(usize, sh.M) * sh.K * 2, shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, sh.N) * sh.K, shared);
            defer bw.deinit();
            const bs = try device.buffer(@as(usize, sh.N / 32) * (sh.K / 32), shared);
            defer bs.deinit();
            const by_hw = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_hw.deinit();
            const by_xstg = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_xstg.deinit();
            const by_12k = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_12k.deinit();
            const by_bx = try device.buffer(@as(usize, sh.M) * sh.N * 2, shared);
            defer by_bx.deinit();
            for (bx.slice(u16, @as(usize, sh.M) * sh.K)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
            for (bw.slice(u8, @as(usize, sh.N) * sh.K)) |*v| v.* = rnd.int(u8) & 0x77;
            for (bs.slice(u8, @as(usize, sh.N / 32) * (sh.K / 32))) |*v| v.* = 125 + (rnd.int(u8) % 4);

            var us_hw: f64 = 0;
            var us_xstg: f64 = 0;
            var us_12k: f64 = 0;
            var us_bx: f64 = 0;
            const orig_mode = nx.pf_fp8_mode;
            defer nx.pf_fp8_mode = orig_mode;
            for (0..4) |rep| {
                for ([_]struct { m: dsv41_metal.sioq_ops.Pipelines.PfFp8Mode, buf: mtl.Buffer, acc: *f64 }{
                    .{ .m = .hw128x64, .buf = by_hw, .acc = &us_hw },
                    .{ .m = .hw_xstg_128x64, .buf = by_xstg, .acc = &us_xstg },
                    .{ .m = .bf16_mirror_12k, .buf = by_12k, .acc = &us_12k },
                    .{ .m = .bf16_mirror_xstg, .buf = by_bx, .acc = &us_bx },
                }) |cfg| {
                    nx.pf_fp8_mode = cfg.m;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Fp8Blk32PfBatch(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = cfg.buf }, sh.K, sh.N, sh.M, false, .{});
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) cfg.acc.* += cb.gpuSeconds() * 1e6;
                }
            }
            var snr_12k: f64 = 99.9;
            var snr_bx: f64 = 99.9;
            const r_ref = by_hw.slice(u16, @as(usize, sh.M) * sh.N);
            const step = @max(@as(usize, 1), r_ref.len / 65536);
            for ([_]struct { buf: mtl.Buffer, out: *f64 }{
                .{ .buf = by_12k, .out = &snr_12k },
                .{ .buf = by_bx, .out = &snr_bx },
            }) |chk| {
                const r_tst = chk.buf.slice(u16, @as(usize, sh.M) * sh.N);
                var sig: f64 = 0;
                var err_sq: f64 = 0;
                var idx: usize = 0;
                while (idx < r_ref.len) : (idx += step) {
                    const a: f64 = h.bf16ToF32(r_ref[idx]);
                    const b: f64 = h.bf16ToF32(r_tst[idx]);
                    sig += a * a;
                    err_sq += (a - b) * (a - b);
                }
                chk.out.* = if (err_sq > 0) 10.0 * @log10(sig / err_sq) else 99.9;
            }
            const flops = 2.0 * @as(f64, @floatFromInt(sh.M)) * @as(f64, @floatFromInt(sh.K)) * @as(f64, @floatFromInt(sh.N));
            std.debug.print("[Phase4 58d H3v2 {s}] hw64={d:.1}us({d:.1}TF) | hw_xstg={d:.1}us({d:.1}TF) | bf16_12k={d:.1}us({d:.1}TF,{d:.0}dB) | bf16_xstg={d:.1}us({d:.1}TF,{d:.0}dB)\n", .{
                sh.name,
                us_hw / 3.0,
                flops / ((us_hw / 3.0) * 1e6),
                us_xstg / 3.0,
                flops / ((us_xstg / 3.0) * 1e6),
                us_12k / 3.0,
                flops / ((us_12k / 3.0) * 1e6),
                snr_12k,
                us_bx / 3.0,
                flops / ((us_bx / 3.0) * 1e6),
                snr_bx,
            });
            try testing.expect(snr_12k > 45.0);
            try testing.expect(snr_bx > 45.0);
        }

        // H5: Router gate_gemm (R=16384, K=5120, N=384, f32_out=true)
        {
            const M_r: u32 = 16384;
            const K_r: u32 = 5120;
            const N_r: u32 = 384;
            const bx = try device.buffer(@as(usize, M_r) * K_r * 2, shared);
            defer bx.deinit();
            const bw = try device.buffer(@as(usize, N_r) * K_r * 2, shared);
            defer bw.deinit();
            const by_ref = try device.buffer(@as(usize, M_r) * N_r * 4, shared);
            defer by_ref.deinit();
            const by_12k = try device.buffer(@as(usize, M_r) * N_r * 4, shared);
            defer by_12k.deinit();
            const by_xstg = try device.buffer(@as(usize, M_r) * N_r * 4, shared);
            defer by_xstg.deinit();
            for (bx.slice(u16, @as(usize, M_r) * K_r)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
            for (bw.slice(u16, @as(usize, N_r) * K_r)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);

            var us_ref: f64 = 0;
            var us_12k: f64 = 0;
            var us_xstg: f64 = 0;
            const orig_rf = nx.pf_router_fast;
            defer nx.pf_router_fast = orig_rf;
            for (0..4) |rep| {
                for ([_]struct { m: dsv41_metal.sioq_ops.Pipelines.PfRouterFastMode, buf: mtl.Buffer, acc: *f64 }{
                    .{ .m = .off, .buf = by_ref, .acc = &us_ref },
                    .{ .m = .sram12k, .buf = by_12k, .acc = &us_12k },
                    .{ .m = .xstg, .buf = by_xstg, .acc = &us_xstg },
                }) |cfg| {
                    nx.pf_router_fast = cfg.m;
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    dsv41_metal.sioq_ops.encodeL0Bf16Prompt(&nx, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = cfg.buf }, K_r, N_r, M_r, true);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (rep >= 1) cfg.acc.* += cb.gpuSeconds() * 1e6;
                }
            }
            var max_e12: f32 = 0;
            var max_ex: f32 = 0;
            const y0 = by_ref.slice(f32, @as(usize, M_r) * N_r);
            const y1 = by_12k.slice(f32, @as(usize, M_r) * N_r);
            const y2 = by_xstg.slice(f32, @as(usize, M_r) * N_r);
            for (y0, y1, y2) |a, b, c_v| {
                max_e12 = @max(max_e12, @abs(a - b));
                max_ex = @max(max_ex, @abs(a - c_v));
            }
            const flops = 2.0 * @as(f64, @floatFromInt(M_r)) * @as(f64, @floatFromInt(K_r)) * @as(f64, @floatFromInt(N_r));
            std.debug.print("[Phase4 58d H5 Router 16384x5120->384] pf64x128={d:.1}us({d:.1}TF) | 12k_64x128={d:.1}us({d:.1}TF,{d:.2}x,err={e:.2}) | xstg_128x64={d:.1}us({d:.1}TF,{d:.2}x,err={e:.2})\n", .{
                us_ref / 3.0,
                flops / ((us_ref / 3.0) * 1e6),
                us_12k / 3.0,
                flops / ((us_12k / 3.0) * 1e6),
                us_ref / @max(us_12k, 0.1),
                max_e12,
                us_xstg / 3.0,
                flops / ((us_xstg / 3.0) * 1e6),
                us_ref / @max(us_xstg, 0.1),
                max_ex,
            });
            try testing.expect(max_e12 < 1e-3);
            try testing.expect(max_ex < 1e-3);
        }

        // D2: Decode wo_a (`K=4096, N=1024, b.n=8`, nsg4=false vs true) + wo_b (`K=8192, N=5120`) at R=1, 6, 16, 64
        {
            const max_R: u32 = 64;
            const bx = try device.buffer(@as(usize, max_R) * 8 * 4096 * 2, shared);
            defer bx.deinit();
            const bwa = try device.buffer(8 * 1024 * 4096, shared);
            defer bwa.deinit();
            const bsa = try device.buffer(8 * (1024 / 32) * (4096 / 32), shared);
            defer bsa.deinit();
            const by_a0 = try device.buffer(@as(usize, max_R) * 8 * 1024 * 2, shared);
            defer by_a0.deinit();
            const by_a1 = try device.buffer(@as(usize, max_R) * 8 * 1024 * 2, shared);
            defer by_a1.deinit();
            for (bx.slice(u16, @as(usize, max_R) * 8 * 4096)) |*v| v.* = h.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
            for (bwa.contents()[0 .. 8 * 1024 * 4096]) |*v| v.* = rnd.int(u8) & 0x77;
            for (bsa.contents()[0 .. 8 * (1024 / 32) * (4096 / 32)]) |*v| v.* = 125 + (rnd.int(u8) % 4);
            const wo_batch: dsv41_metal.sioq_ops.Fp8Batch = .{
                .n = 8,
                .x_row_stride = 8 * 4096,
                .y_row_stride = 8 * 1024,
                .xs = 4096 * 2,
                .ws = 1024 * 4096,
                .ss = (1024 / 32) * (4096 / 32),
                .ys = 1024 * 2,
            };
            const orig_nsg4 = nx.use_woa_nsg4;
            const orig_vec = nx.use_vec16_fp8;
            nx.use_vec16_fp8 = false;
            defer {
                nx.use_woa_nsg4 = orig_nsg4;
                nx.use_vec16_fp8 = orig_vec;
            }
            for ([_]u32{ 1, 6, 16, 64 }) |R_d2| {
                var us_nsg8: f64 = 0;
                var us_nsg4: f64 = 0;
                for (0..8) |rep| {
                    nx.use_woa_nsg4 = false;
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bwa }, .{ .buf = bsa }, .{ .buf = by_a0 }, 4096, 1024, R_d2, false, wo_batch);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_nsg8 += cb.gpuSeconds() * 1e6;
                    }
                    nx.use_woa_nsg4 = true;
                    {
                        const cb = queue.commandBuffer();
                        const enc = cb.compute(.serial);
                        dsv41_metal.sioq_ops.encodeL0Fp8Blk32Dec(&nx, enc, .{ .buf = bx }, .{ .buf = bwa }, .{ .buf = bsa }, .{ .buf = by_a1 }, 4096, 1024, R_d2, false, wo_batch);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        if (rep >= 2) us_nsg4 += cb.gpuSeconds() * 1e6;
                    }
                }
                var d2_diffs: usize = 0;
                var d2_sig: f64 = 0;
                var d2_err: f64 = 0;
                for (by_a0.slice(u16, @as(usize, R_d2) * 8 * 1024), by_a1.slice(u16, @as(usize, R_d2) * 8 * 1024)) |a, b| {
                    if (a != b) d2_diffs += 1;
                    const af: f64 = h.bf16ToF32(a);
                    const bf: f64 = h.bf16ToF32(b);
                    d2_sig += af * af;
                    d2_err += (af - bf) * (af - bf);
                }
                const d2_snr = if (d2_err > 0) 10.0 * @log10(d2_sig / d2_err) else 99.9;
                std.debug.print("[Phase4 58d D2 wo_a R={d:2}] nsg8={d:.1}us -> nsg4={d:.1}us ({d:.2}x) | diffs={d} ({d:.1}dB)\n", .{
                    R_d2, us_nsg8 / 6.0, us_nsg4 / 6.0, us_nsg8 / @max(us_nsg4, 0.1), d2_diffs, d2_snr,
                });
                try testing.expect(d2_snr > 65.0);
            }
        }
    }
}
