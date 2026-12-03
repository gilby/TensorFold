//! GLM-5.3-Flash SIOQ v5 Metal 4.1 compute dispatchers:
//! - `dense`: unified ring128 & open_seg dense projection with fused 2D FWHT-128 bridge (SIOQ_TM = 1/2/4)
//! - `rotAddNorm`: fused residual += x; RMSNorm; D_R * H_128
//! - `moeDecode`: single-M=16 NAX grouped MoE decode with fused 2D FWHT-128 + clamped SwiGLU + pick scatter
//! - `moeSorted`: chunked prompt sorted-expert MoE dispatch with fused 2D FWHT-128 + clamped SwiGLU + pick scatter
//! - `encodeAttnSysk`, `encodeAttnK8V16`, `encodeAttnK4V8`, `encodeAttnFp16`: P9 Split-K 'sysk' & quantized KV decode
const std = @import("std");
const mtl = @import("metal");
const affine = @import("affine.zig");
const sioq = @import("sioq.zig");

const Ref = affine.Ref;
const Pipes = sioq.Pipes;
const GemmParams = sioq.GemmParams;
const RotAddNormParams = sioq.RotAddNormParams;
const RotBridgeArgs = sioq.RotBridgeArgs;
const JobBridgeArgs = sioq.JobBridgeArgs;
const AttnParams = sioq.AttnParams;

inline fn fwhtGrid(cols: u32, rows: u32) mtl.Size {
    const n_blk = (cols + 127) >> 7;
    const x_tgs = @max(@as(u32, 1), (n_blk + 3) >> 2);
    return mtl.Size.of(x_tgs, rows, 1);
}

/// Fused bf16 -> D_R * H_128 -> half into `out_half` (stride `ldo`).
pub fn bf16RotToHalf(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    in_bf16: Ref,
    out_half: Ref,
    rows: u32,
    cols: u32,
    ldx: u32,
    ldo: u32,
    rotated: bool,
    rot_seed_right: u64,
) void {
    e.setPipeline(p.bf16_rot_to_half);
    e.setBuffer(in_bf16.buf, in_bf16.off, 0);
    e.setBuffer(out_half.buf, out_half.off, 1);
    e.setValue(RotBridgeArgs{
        .rows = rows,
        .cols = cols,
        .ldx = ldx,
        .ldo = ldo,
        .seed0 = rot_seed_right,
        .flags = @intFromBool(rotated),
    }, 2);
    e.dispatchGroups(fwhtGrid(cols, rows), mtl.Size.of(128, 1, 1));
}

/// Fused dual-seed bf16 -> (D_R_gate * H_128 -> out_gate, D_R_up * H_128 -> out_up) in ONE read of `in_bf16`.
pub fn bf16Rot2ToHalf(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    in_bf16: Ref,
    out_gate_half: Ref,
    out_up_half: Ref,
    rows: u32,
    cols: u32,
    ldx: u32,
    ldo: u32,
    gate_rotated: bool,
    gate_seed_right: u64,
    up_rotated: bool,
    up_seed_right: u64,
) void {
    const flags: u32 = (@as(u32, @intFromBool(gate_rotated)) << 0) | (@as(u32, @intFromBool(up_rotated)) << 1);
    e.setPipeline(p.bf16_rot2_to_half);
    e.setBuffer(in_bf16.buf, in_bf16.off, 0);
    e.setBuffer(out_gate_half.buf, out_gate_half.off, 1);
    e.setBuffer(out_up_half.buf, out_up_half.off, 2);
    e.setValue(RotBridgeArgs{
        .rows = rows,
        .cols = cols,
        .ldx = ldx,
        .ldo = ldo,
        .seed0 = gate_seed_right,
        .seed1 = up_seed_right,
        .flags = flags,
    }, 3);
    e.dispatchGroups(fwhtGrid(cols, rows), mtl.Size.of(128, 1, 1));
}

/// Fused f32 -> H_128 * D_L -> bf16 into `out_bf16` (stride `ldo`).
pub fn f32UnrotToBf16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    in_f32: Ref,
    out_bf16: Ref,
    rows: u32,
    cols: u32,
    ldx: u32,
    ldo: u32,
    rotated: bool,
    rot_seed_left: u64,
) void {
    e.setPipeline(p.f32_unrot_to_bf16);
    e.setBuffer(in_f32.buf, in_f32.off, 0);
    e.setBuffer(out_bf16.buf, out_bf16.off, 1);
    e.setValue(RotBridgeArgs{
        .rows = rows,
        .cols = cols,
        .ldx = ldx,
        .ldo = ldo,
        .seed0 = rot_seed_left,
        .flags = @intFromBool(rotated),
    }, 2);
    e.dispatchGroups(fwhtGrid(cols, rows), mtl.Size.of(128, 1, 1));
}

/// Dense SIOQ v5 ring128 / open_seg projection with exact fused 2D FWHT-128 input/output rotations:
/// `in [rows, k]` (bf16, stride `ldx`) -> `out [rows, n]` (bf16, stride `ldo`).
pub fn dense(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    w: Ref,
    s: Ref,
    open_seeds: Ref,
    rate_q4: u16,
    flags: u32,
    rotated: bool,
    rot_seed_left: u64,
    rot_seed_right: u64,
    in: Ref,
    out: Ref,
    n: u32,
    k: u32,
    rows: u32,
    ldx: u32,
    ldo: u32,
) void {
    denseEx(p, e, w, s, open_seeds, rate_q4, flags, rotated, rot_seed_left, rot_seed_right, in, out, n, k, rows, ldx, ldo, true);
}

pub fn denseEx(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    w: Ref,
    s: Ref,
    open_seeds: Ref,
    rate_q4: u16,
    flags: u32,
    rotated: bool,
    rot_seed_left: u64,
    rot_seed_right: u64,
    in: Ref,
    out: Ref,
    n: u32,
    k: u32,
    rows: u32,
    ldx: u32,
    ldo: u32,
    prompt: bool,
) void {
    const x_rows: u32 = @intCast(@max(@as(usize, 1), p.x_half_elems / @max(@as(usize, k), 1)));
    const y_rows: u32 = @intCast(@max(@as(usize, 1), p.y_f32_elems / @max(@as(usize, n), 1)));
    const cap_r: u32 = if (prompt) @min(x_rows, y_rows) else @min(@min(x_rows, y_rows), 16);
    const max_r: u32 = @max(@as(u32, 1), cap_r);
    const is_open = (flags & sioq.flag_open_seg) != 0;
    const seeds_buf = if (is_open) open_seeds.buf else p.open_seeds_dummy;
    const seeds_off = if (is_open) open_seeds.off else 0;

    var row0: u32 = 0;
    while (row0 < rows) {
        const nb = @min(max_r, rows - row0);
        const in_off = in.at(@as(usize, row0) * ldx * 2);
        const out_off = out.at(@as(usize, row0) * ldo * 2);

        // 1. Fused bf16 -> D_R * H_128 -> fp16 in p.x_half_buf
        bf16RotToHalf(p, e, in_off, .{ .buf = p.x_half_buf }, nb, k, ldx, k, rotated, rot_seed_right);

        // 2. SIOQ v5 ring128 / open_seg Metal 4.1 NAX GEMM (M=16*SIOQ_TM, N=32, K=64)
        const tm = Pipes.tmValue(nb);
        const r_tile = tm * 16;
        const params: GemmParams = .{
            .M = nb,
            .N = n,
            .K = k,
            .R_tile = r_tile,
            .rate_q4 = rate_q4,
            .flags = flags,
        };
        e.setPipeline(p.densePipe(rate_q4, flags, nb));
        e.setBuffer(p.x_half_buf, 0, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(s.buf, s.off, 2);
        e.setBuffer(seeds_buf, seeds_off, 3);
        e.setBuffer(p.y_f32_buf, 0, 4);
        e.setValue(params, 5);
        e.dispatchGroups(mtl.Size.of(n / 32, (nb + r_tile - 1) / r_tile, 1), mtl.Size.of(128, 1, 1));

        // 3. Fused fp32 -> H_128 * D_L -> bf16 at destination stride ldo
        f32UnrotToBf16(p, e, .{ .buf = p.y_f32_buf }, out_off, nb, n, n, ldo, rotated, rot_seed_left);

        row0 += nb;
    }
}

/// Fused RotAddNorm: `residual += x_in; RMSNorm; D_R * H_128` (+ optional P3 INT8 output).
pub fn rotAddNorm(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    residual: Ref,
    x_in: Ref,
    norm_weight: Ref,
    signs_right: Ref,
    out_half: Ref,
    out_int8: Ref,
    out_row_scales: Ref,
    num_rows: u32,
    hidden_dim: u32,
    eps: f32,
    emit_int8: bool,
) void {
    const params: RotAddNormParams = .{
        .num_rows = num_rows,
        .hidden_dim = hidden_dim,
        .eps = eps,
        .emit_int8 = @intFromBool(emit_int8),
    };
    e.setPipeline(p.rot_add_norm);
    e.setBuffer(residual.buf, residual.off, 0);
    e.setBuffer(x_in.buf, x_in.off, 1);
    e.setBuffer(norm_weight.buf, norm_weight.off, 2);
    e.setBuffer(signs_right.buf, signs_right.off, 3);
    e.setBuffer(out_half.buf, out_half.off, 4);
    e.setBuffer(out_int8.buf, out_int8.off, 5);
    e.setBuffer(out_row_scales.buf, out_row_scales.off, 6);
    e.setValue(params, 7);
    e.dispatchGroups(mtl.Size.of(num_rows, 1, 1), mtl.Size.of(128, 1, 1));
}

pub const MoeDecodeArgs = struct {
    x_in: Ref,
    uids: Ref,
    umem: Ref,
    ucount: Ref,
    wts: Ref,
    ye: Ref,
    ys: ?Ref = null,
    branch: ?Ref = null,
    fuse_combine: bool = false,
};

const CombineFusion = struct {
    wts: Ref,
    ys: Ref,
    branch: Ref,
    topk: u32,
};

fn dispatchMoeGateUp(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    x_in: Ref,
    rows: u32,
    num_jobs: u32,
    x_already_rotated: bool,
    m64: bool,
) void {
    const rate_u16: u16 = @intFromEnum(nl.rate_q4);
    const rate_u32: u32 = rate_u16;
    const same_in_rot = (nl.gate_rotated == nl.up_rotated) and (!nl.gate_rotated or nl.gate_rot_right == nl.up_rot_right);

    const g_seeds = nl.gate_open_seeds orelse Ref{ .buf = p.open_seeds_dummy };
    const u_seeds = nl.up_open_seeds orelse Ref{ .buf = p.open_seeds_dummy };

    // 1. Rotate bf16 x_in -> fp16 p.x_half_buf (+ p.x_up_half_buf when D_R differs) in ONE launch
    if (!x_already_rotated) {
        if (same_in_rot) {
            bf16RotToHalf(p, e, x_in, .{ .buf = p.x_half_buf }, rows, nl.hidden, nl.hidden, nl.hidden, nl.gate_rotated, nl.gate_rot_right);
        } else {
            bf16Rot2ToHalf(
                p,
                e,
                x_in,
                .{ .buf = p.x_half_buf },
                .{ .buf = p.x_up_half_buf },
                rows,
                nl.hidden,
                nl.hidden,
                nl.hidden,
                nl.gate_rotated,
                nl.gate_rot_right,
                nl.up_rotated,
                nl.up_rot_right,
            );
        }
    }

    const x_up_buf = if (same_in_rot) p.x_half_buf else p.x_up_half_buf;

    // 2. Wave-packed single-dispatchIndirect Gate + Up when flags & expert strides match (100% of layers)
    const gu_params: GemmParams = .{
        .M = rows,
        .N = nl.inter,
        .K = nl.hidden,
        .R_tile = 16,
        .rate_q4 = rate_u32,
        .flags = nl.gate_flags,
        .stride_expert = nl.stride_gate,
        .num_jobs = num_jobs,
    };
    if (nl.gate_flags == nl.up_flags and nl.stride_gate == nl.stride_up) {
        e.setPipeline(p.moeDualPipe(rate_u16, nl.gate_flags, m64));
        e.setBuffer(p.x_half_buf, 0, 0);
        e.setBuffer(x_up_buf, 0, 1);
        e.setBuffer(nl.gate_w.buf, nl.gate_w.off, 2);
        e.setBuffer(nl.gate_s.buf, nl.gate_s.off, 3);
        e.setBuffer(g_seeds.buf, g_seeds.off, 4);
        e.setBuffer(nl.up_w.buf, nl.up_w.off, 5);
        e.setBuffer(nl.up_s.buf, nl.up_s.off, 6);
        e.setBuffer(u_seeds.buf, u_seeds.off, 7);
        e.setBuffer(p.jobs_buf, 0, 8);
        e.setBuffer(p.grouped_rows_buf, 0, 9);
        e.setBuffer(p.grouped_wts_buf, 0, 10);
        e.setBuffer(p.gate_f32_buf, 0, 11);
        e.setBuffer(p.up_f32_buf, 0, 12);
        e.setValue(gu_params, 13);
        e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.moePipe(rate_u16, nl.gate_flags, m64));
        e.setBuffer(p.x_half_buf, 0, 0);
        e.setBuffer(nl.gate_w.buf, nl.gate_w.off, 1);
        e.setBuffer(nl.gate_s.buf, nl.gate_s.off, 2);
        e.setBuffer(p.jobs_buf, 0, 3);
        e.setBuffer(p.grouped_rows_buf, 0, 4);
        e.setBuffer(p.grouped_wts_buf, 0, 5);
        e.setBuffer(p.gate_f32_buf, 0, 6);
        e.setValue(gu_params, 7);
        e.setBuffer(g_seeds.buf, g_seeds.off, 8);
        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));

        const up_params: GemmParams = .{
            .M = rows,
            .N = nl.inter,
            .K = nl.hidden,
            .R_tile = 16,
            .rate_q4 = rate_u32,
            .flags = nl.up_flags,
            .stride_expert = nl.stride_up,
            .num_jobs = num_jobs,
        };
        e.setPipeline(p.moePipe(rate_u16, nl.up_flags, m64));
        e.setBuffer(x_up_buf, 0, 0);
        e.setBuffer(nl.up_w.buf, nl.up_w.off, 1);
        e.setBuffer(nl.up_s.buf, nl.up_s.off, 2);
        e.setBuffer(p.jobs_buf, 0, 3);
        e.setBuffer(p.grouped_rows_buf, 0, 4);
        e.setBuffer(p.grouped_wts_buf, 0, 5);
        e.setBuffer(p.up_f32_buf, 0, 6);
        e.setValue(up_params, 7);
        e.setBuffer(u_seeds.buf, u_seeds.off, 8);
        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
    }
}

fn dispatchMoeCore(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    x_in: Ref,
    ye: Ref,
    rows: u32,
    active_slots: u32,
    num_jobs: u32,
    lim: f32,
    x_already_rotated: bool,
    m64: bool,
    comb: ?CombineFusion,
) void {
    const rate_u16: u16 = @intFromEnum(nl.rate_q4);
    const rate_u32: u32 = rate_u16;
    const d_seeds = nl.down_open_seeds orelse Ref{ .buf = p.open_seeds_dummy };

    dispatchMoeGateUp(p, e, nl, x_in, rows, num_jobs, x_already_rotated, m64);

    // 5. Single fused kernel: unrot(gate) + unrot(up) -> clamped fp32 SwiGLU -> rot(down) -> fp16 p.act_half_buf
    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(nl.gate_rotated)) << 0) |
        (@as(u32, @intFromBool(nl.up_rotated)) << 1) |
        (@as(u32, @intFromBool(nl.down_rotated)) << 2);
    e.setPipeline(p.rot_swiglu_rot_half);
    e.setBuffer(p.gate_f32_buf, 0, 0);
    e.setBuffer(p.up_f32_buf, 0, 1);
    e.setBuffer(p.act_half_buf, 0, 2);
    e.setValue(RotBridgeArgs{
        .rows = active_slots,
        .cols = nl.inter,
        .seed0 = nl.gate_rot_left,
        .seed1 = nl.up_rot_left,
        .seed2 = nl.down_rot_right,
        .lim = lim,
        .flags = swiglu_flags,
    }, 3);
    e.dispatchGroups(fwhtGrid(nl.inter, active_slots), mtl.Size.of(128, 1, 1));

    // 6. Down projection (SIOQ_FLAG_DIRECT_ROWS: reads p.act_half_buf[assign_idx, 0..inter] directly!)
    const down_params: GemmParams = .{
        .M = active_slots,
        .N = nl.hidden,
        .K = nl.inter,
        .R_tile = 16,
        .rate_q4 = rate_u32,
        .flags = nl.down_flags | sioq.flag_direct_rows,
        .stride_expert = nl.stride_down,
        .num_jobs = num_jobs,
    };
    e.setPipeline(p.moePipe(rate_u16, nl.down_flags, m64));
    e.setBuffer(p.act_half_buf, 0, 0);
    e.setBuffer(nl.down_w.buf, nl.down_w.off, 1);
    e.setBuffer(nl.down_s.buf, nl.down_s.off, 2);
    e.setBuffer(p.jobs_buf, 0, 3);
    e.setBuffer(p.grouped_rows_buf, 0, 4);
    e.setBuffer(p.grouped_wts_buf, 0, 5);
    e.setBuffer(p.y_f32_buf, 0, 6);
    e.setValue(down_params, 7);
    e.setBuffer(d_seeds.buf, d_seeds.off, 8);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));

    // 7. Fused exit: either direct weighted combine + ys -> branch (0-ULP, zero ye traffic!) or scatter to ye
    if (comb) |cf| {
        e.setPipeline(p.unrot_combine_branch);
        e.setBuffer(p.y_f32_buf, 0, 0);
        e.setBuffer(p.pick_to_assign_buf, 0, 1);
        e.setBuffer(cf.wts.buf, cf.wts.off, 2);
        e.setBuffer(cf.ys.buf, cf.ys.off, 3);
        e.setBuffer(cf.branch.buf, cf.branch.off, 4);
        e.setValue(RotBridgeArgs{
            .rows = rows,
            .cols = nl.hidden,
            .ldx = cf.topk,
            .seed0 = nl.down_rot_left,
            .flags = @intFromBool(nl.down_rotated),
        }, 5);
        e.dispatchGroups(fwhtGrid(nl.hidden, rows), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.unrot_scatter_ye);
        e.setBuffer(p.y_f32_buf, 0, 0);
        e.setBuffer(p.grouped_picks_buf, 0, 1);
        e.setBuffer(ye.buf, ye.off, 2);
        e.setValue(RotBridgeArgs{
            .rows = active_slots,
            .cols = nl.hidden,
            .seed0 = nl.down_rot_left,
            .flags = @intFromBool(nl.down_rotated),
        }, 3);
        e.dispatchGroups(fwhtGrid(nl.hidden, active_slots), mtl.Size.of(128, 1, 1));
    }
}

/// Decode row-by-expert grouped MoE using `moe_route.select`'s `(uids, umem, ucount)`
/// and `sioq_lane_moe_m16_indirect` (each active expert's weights read ONCE across all rows sharing it).
pub fn moeDecode(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    a: MoeDecodeArgs,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    const slots = rows * topk;

    // 1. Parallel 128-thread build of compact SioqMoeJob[] + grouped_*[] + indirect_args[12] + pick_to_assign[]
    e.setPipeline(p.build_decode_jobs);
    e.setBuffer(a.uids.buf, a.uids.off, 0);
    e.setBuffer(a.umem.buf, a.umem.off, 1);
    e.setBuffer(a.ucount.buf, a.ucount.off, 2);
    e.setBuffer(a.wts.buf, a.wts.off, 3);
    e.setBuffer(p.jobs_buf, 0, 4);
    e.setBuffer(p.grouped_rows_buf, 0, 5);
    e.setBuffer(p.grouped_wts_buf, 0, 6);
    e.setBuffer(p.grouped_picks_buf, 0, 7);
    e.setValue(JobBridgeArgs{ .rows = rows, .cols = nl.hidden, .s0 = nl.inter, .topk = topk, .experts = experts, .flags = 0 }, 8);
    e.setBuffer(p.indirect_buf, 0, 9);
    e.setBuffer(p.pick_to_assign_buf, 0, 10);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

    const comb: ?CombineFusion = if (a.fuse_combine and a.ys != null and a.branch != null) .{
        .wts = a.wts,
        .ys = a.ys.?,
        .branch = a.branch.?,
        .topk = topk,
    } else null;

    // 2. Full fused 2D-FWHT Gate + Up -> SwiGLU -> Down -> fused unrot + weighted combine (or scatter to ye)
    dispatchMoeCore(p, e, nl, a.x_in, a.ye, rows, slots, slots, lim, false, false, comb);
}

/// Decode SIOQ Gate + Up + SwiGLU -> pick-ordered bf16 `act_out` (for mixed SIOQ gate/up + Affine Q8G64 down_proj).
pub fn moeDecodeGateUpToBf16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    a: MoeDecodeArgs,
    act_out: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    const slots = rows * topk;

    e.setPipeline(p.build_decode_jobs);
    e.setBuffer(a.uids.buf, a.uids.off, 0);
    e.setBuffer(a.umem.buf, a.umem.off, 1);
    e.setBuffer(a.ucount.buf, a.ucount.off, 2);
    e.setBuffer(a.wts.buf, a.wts.off, 3);
    e.setBuffer(p.jobs_buf, 0, 4);
    e.setBuffer(p.grouped_rows_buf, 0, 5);
    e.setBuffer(p.grouped_wts_buf, 0, 6);
    e.setBuffer(p.grouped_picks_buf, 0, 7);
    e.setValue(JobBridgeArgs{ .rows = rows, .cols = nl.hidden, .s0 = nl.inter, .topk = topk, .experts = experts, .flags = 0 }, 8);
    e.setBuffer(p.indirect_buf, 0, 9);
    e.setBuffer(p.pick_to_assign_buf, 0, 10);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

    dispatchMoeGateUp(p, e, nl, a.x_in, rows, slots, false, false);

    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(nl.gate_rotated)) << 0) |
        (@as(u32, @intFromBool(nl.up_rotated)) << 1);
    e.setPipeline(p.rot_swiglu_scatter_bf16);
    e.setBuffer(p.gate_f32_buf, 0, 0);
    e.setBuffer(p.up_f32_buf, 0, 1);
    e.setBuffer(p.grouped_picks_buf, 0, 2);
    e.setBuffer(act_out.buf, act_out.off, 3);
    e.setValue(RotBridgeArgs{
        .rows = slots,
        .cols = nl.inter,
        .seed0 = nl.gate_rot_left,
        .seed1 = nl.up_rot_left,
        .lim = lim,
        .flags = swiglu_flags,
    }, 4);
    e.dispatchGroups(fwhtGrid(nl.inter, slots), mtl.Size.of(128, 1, 1));
}

/// Fused prompt-chunk sorted-expert SIOQ v5 dispatch with direct 0-ULP `unrot_combine_branch` into `branch`
/// (eliminates `[M*topk, hidden]` `p.yp` random scatter write + readback + `k.moe_combine` across all 42 MoE layers!).
pub fn moeSortedCombine(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    x_in: Ref,
    offsets: Ref,
    order: Ref,
    wts: Ref,
    ys: Ref,
    branch: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) bool {
    const total_slots = rows * topk;
    const cap_by_inter: u32 = @intCast(@max(@as(usize, 1), p.moe_inter_elems / @max(@as(usize, nl.inter), 1)));
    const cap_by_y: u32 = @intCast(@max(@as(usize, 1), p.y_f32_elems / @max(@as(usize, nl.hidden), 1)));
    const slot_chunk: u32 = @max(@as(u32, 1), @min(p.moe_slot_cap, @min(cap_by_inter, cap_by_y)));
    if (total_slots == 0 or total_slots > slot_chunk) return false;

    const same_in_rot = (nl.gate_rotated == nl.up_rotated) and (!nl.gate_rotated or nl.gate_rot_right == nl.up_rot_right);
    if (same_in_rot) {
        bf16RotToHalf(p, e, x_in, .{ .buf = p.x_half_buf }, rows, nl.hidden, nl.hidden, nl.hidden, nl.gate_rotated, nl.gate_rot_right);
    } else {
        bf16Rot2ToHalf(
            p,
            e,
            x_in,
            .{ .buf = p.x_half_buf },
            .{ .buf = p.x_up_half_buf },
            rows,
            nl.hidden,
            nl.hidden,
            nl.hidden,
            nl.gate_rotated,
            nl.gate_rot_right,
            nl.up_rotated,
            nl.up_rot_right,
        );
    }

    e.setPipeline(p.build_sorted_jobs);
    e.setBuffer(offsets.buf, offsets.off, 0);
    e.setBuffer(order.buf, order.off, 1);
    e.setBuffer(p.jobs_buf, 0, 2);
    e.setBuffer(p.grouped_rows_buf, 0, 3);
    e.setBuffer(p.grouped_wts_buf, 0, 4);
    e.setBuffer(p.grouped_picks_buf, 0, 5);
    e.setValue(JobBridgeArgs{ .rows = rows, .cols = nl.hidden, .s0 = 0, .s1 = total_slots, .topk = topk, .experts = experts, .max_jobs = nl.inter }, 6);
    e.setBuffer(p.indirect_buf, 0, 7);
    e.setBuffer(p.pick_to_assign_buf, 0, 8);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

    const comb: CombineFusion = .{
        .wts = wts,
        .ys = ys,
        .branch = branch,
        .topk = topk,
    };
    dispatchMoeCore(p, e, nl, x_in, branch, rows, total_slots, 8192, lim, true, true, comb);
    return true;
}

/// Prompt-chunk sorted-expert SIOQ v5 dispatch consuming `(offsets, order)` into `ye` (bf16 [rows*topk, hidden]).
/// Automatically slices large prompt chunks so scratch buffers never overflow for up to 16,384-row chunks.
pub fn moeSorted(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    x_in: Ref,
    offsets: Ref,
    order: Ref,
    ye: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    const total_slots = rows * topk;
    const same_in_rot = (nl.gate_rotated == nl.up_rotated) and (!nl.gate_rotated or nl.gate_rot_right == nl.up_rot_right);

    // Pre-rotate all `rows` of x_in ONCE across the entire layer (both Gate & Up seeds in ONE read of x_in!)
    if (same_in_rot) {
        bf16RotToHalf(p, e, x_in, .{ .buf = p.x_half_buf }, rows, nl.hidden, nl.hidden, nl.hidden, nl.gate_rotated, nl.gate_rot_right);
    } else {
        bf16Rot2ToHalf(
            p,
            e,
            x_in,
            .{ .buf = p.x_half_buf },
            .{ .buf = p.x_up_half_buf },
            rows,
            nl.hidden,
            nl.hidden,
            nl.hidden,
            nl.gate_rotated,
            nl.gate_rot_right,
            nl.up_rotated,
            nl.up_rot_right,
        );
    }

    const cap_by_inter: u32 = @intCast(@max(@as(usize, 1), p.moe_inter_elems / @max(@as(usize, nl.inter), 1)));
    const cap_by_y: u32 = @intCast(@max(@as(usize, 1), p.y_f32_elems / @max(@as(usize, nl.hidden), 1)));
    const slot_chunk: u32 = @max(@as(u32, 1), @min(p.moe_slot_cap, @min(cap_by_inter, cap_by_y)));

    var s0: u32 = 0;
    while (s0 < total_slots) {
        const s1 = @min(s0 + slot_chunk, total_slots);
        const cnt = s1 - s0;

        // 1. Parallel 256-thread build of compact SioqMoeJob[] + grouped_*[] + indirect_args[8] for slice [s0, s1)
        e.setPipeline(p.build_sorted_jobs);
        e.setBuffer(offsets.buf, offsets.off, 0);
        e.setBuffer(order.buf, order.off, 1);
        e.setBuffer(p.jobs_buf, 0, 2);
        e.setBuffer(p.grouped_rows_buf, 0, 3);
        e.setBuffer(p.grouped_wts_buf, 0, 4);
        e.setBuffer(p.grouped_picks_buf, 0, 5);
        e.setValue(JobBridgeArgs{ .rows = rows, .cols = nl.hidden, .s0 = s0, .s1 = s1, .topk = topk, .experts = experts, .max_jobs = nl.inter }, 6);
        e.setBuffer(p.indirect_buf, 0, 7);
        e.setBuffer(p.pick_to_assign_buf, 0, 8);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

        // 2. Full M=32 2-tile weight-reuse 2D-FWHT Gate + Up -> SwiGLU -> Down -> unrot + scatter to ye
        dispatchMoeCore(p, e, nl, x_in, ye, rows, cnt, 8192, lim, true, true, null);

        s0 = s1;
    }
}

/// Prompt-chunk sorted-expert SIOQ Gate + Up + SwiGLU -> sorted-order bf16 `act_out` (for mixed Affine Q8G64 down_proj).
pub fn moeSortedGateUpToBf16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    nl: *const sioq.Layer,
    x_in: Ref,
    offsets: Ref,
    order: Ref,
    act_out: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    const total_slots = rows * topk;
    const same_in_rot = (nl.gate_rotated == nl.up_rotated) and (!nl.gate_rotated or nl.gate_rot_right == nl.up_rot_right);

    if (same_in_rot) {
        bf16RotToHalf(p, e, x_in, .{ .buf = p.x_half_buf }, rows, nl.hidden, nl.hidden, nl.hidden, nl.gate_rotated, nl.gate_rot_right);
    } else {
        bf16Rot2ToHalf(
            p,
            e,
            x_in,
            .{ .buf = p.x_half_buf },
            .{ .buf = p.x_up_half_buf },
            rows,
            nl.hidden,
            nl.hidden,
            nl.hidden,
            nl.gate_rotated,
            nl.gate_rot_right,
            nl.up_rotated,
            nl.up_rot_right,
        );
    }

    const cap_by_inter: u32 = @intCast(@max(@as(usize, 1), p.moe_inter_elems / @max(@as(usize, nl.inter), 1)));
    const slot_chunk: u32 = @max(@as(u32, 1), @min(p.moe_slot_cap, cap_by_inter));
    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(nl.gate_rotated)) << 0) |
        (@as(u32, @intFromBool(nl.up_rotated)) << 1);

    var s0: u32 = 0;
    while (s0 < total_slots) {
        const s1 = @min(s0 + slot_chunk, total_slots);
        const cnt = s1 - s0;

        e.setPipeline(p.build_sorted_jobs);
        e.setBuffer(offsets.buf, offsets.off, 0);
        e.setBuffer(order.buf, order.off, 1);
        e.setBuffer(p.jobs_buf, 0, 2);
        e.setBuffer(p.grouped_rows_buf, 0, 3);
        e.setBuffer(p.grouped_wts_buf, 0, 4);
        e.setBuffer(p.grouped_picks_buf, 0, 5);
        e.setValue(JobBridgeArgs{ .rows = rows, .cols = nl.hidden, .s0 = s0, .s1 = s1, .topk = topk, .experts = experts, .max_jobs = nl.inter }, 6);
        e.setBuffer(p.indirect_buf, 0, 7);
        e.setBuffer(p.pick_to_assign_buf, 0, 8);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

        dispatchMoeGateUp(p, e, nl, x_in, rows, 8192, true, true);

        const out_slice = act_out.at(@as(usize, s0) * nl.inter * 2);
        e.setPipeline(p.rot_swiglu_bf16);
        e.setBuffer(p.gate_f32_buf, 0, 0);
        e.setBuffer(p.up_f32_buf, 0, 1);
        e.setBuffer(out_slice.buf, out_slice.off, 2);
        e.setValue(RotBridgeArgs{
            .rows = cnt,
            .cols = nl.inter,
            .seed0 = nl.gate_rot_left,
            .seed1 = nl.up_rot_left,
            .lim = lim,
            .flags = swiglu_flags,
        }, 3);
        e.dispatchGroups(fwhtGrid(nl.inter, cnt), mtl.Size.of(128, 1, 1));

        s0 = s1;
    }
}

// =========================================================================
// P9 Concurrency & Quantized KV Attention Dispatchers ('sysk', K8V16, K4V8)
// =========================================================================

/// Split-K shared `'sysk'` prefix attention (Stage 1 with `k_splits = 8` -> Stage 2 tail + exact fp32 merge).
pub fn encodeAttnSysk(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    q_all: Ref,
    k_sysk: Ref,
    v_sysk: Ref,
    k_tail: Ref,
    v_tail: Ref,
    tail_offsets: Ref,
    tail_lens: Ref,
    o_p: Ref,
    m_p: Ref,
    l_p: Ref,
    o_out: Ref,
    params: AttnParams,
) void {
    const k_splits = @max(@as(u32, 1), params.k_splits);
    var p_eff = params;
    p_eff.k_splits = k_splits;
    const gqa_group = params.num_q_heads / params.num_kv_heads;
    const seat_tiles = (params.num_seats + 15) / 16;

    // Stage 1: shared prefix attention across `k_splits` chunks (1x KV DRAM read across up to 16 seats)
    e.setPipeline(p.attn_sysk_stage1);
    e.setBuffer(q_all.buf, q_all.off, 0);
    e.setBuffer(k_sysk.buf, k_sysk.off, 1);
    e.setBuffer(v_sysk.buf, v_sysk.off, 2);
    e.setBuffer(o_p.buf, o_p.off, 3);
    e.setBuffer(m_p.buf, m_p.off, 4);
    e.setBuffer(l_p.buf, l_p.off, 5);
    e.setValue(p_eff, 6);
    e.dispatchGroups(mtl.Size.of(params.num_kv_heads, gqa_group, seat_tiles * k_splits), mtl.Size.of(128, 1, 1));

    // Stage 2: per-seat tail attention + exact fp32 online softmax merge across all `k_splits`
    e.setPipeline(p.attn_sysk_stage2);
    e.setBuffer(q_all.buf, q_all.off, 0);
    e.setBuffer(k_tail.buf, k_tail.off, 1);
    e.setBuffer(v_tail.buf, v_tail.off, 2);
    e.setBuffer(tail_offsets.buf, tail_offsets.off, 3);
    e.setBuffer(tail_lens.buf, tail_lens.off, 4);
    e.setBuffer(o_p.buf, o_p.off, 5);
    e.setBuffer(m_p.buf, m_p.off, 6);
    e.setBuffer(l_p.buf, l_p.off, 7);
    e.setBuffer(o_out.buf, o_out.off, 8);
    e.setValue(p_eff, 9);
    e.dispatchGroups(mtl.Size.of(params.num_q_heads, params.num_seats, 1), mtl.Size.of(128, 1, 1));
}

/// Group-32 INT8 Key + FP16 Value decode attention (`sioq_attn_k8v16_decode`).
pub fn encodeAttnK8V16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    q_f16: Ref,
    k_i8: Ref,
    k_scales: Ref,
    v_f16: Ref,
    seq_lens: Ref,
    o_out: Ref,
    params: AttnParams,
) void {
    e.setPipeline(p.attn_k8v16_decode);
    e.setBuffer(q_f16.buf, q_f16.off, 0);
    e.setBuffer(k_i8.buf, k_i8.off, 1);
    e.setBuffer(k_scales.buf, k_scales.off, 2);
    e.setBuffer(v_f16.buf, v_f16.off, 3);
    e.setBuffer(seq_lens.buf, seq_lens.off, 4);
    e.setBuffer(o_out.buf, o_out.off, 5);
    e.setValue(params, 6);
    e.dispatchGroups(mtl.Size.of(params.num_q_heads, params.num_seats, 1), mtl.Size.of(128, 1, 1));
}

/// Group-32 INT4 Key + INT8 Value decode attention (`sioq_attn_k4v8_decode`).
pub fn encodeAttnK4V8(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    q_f16: Ref,
    k_u4: Ref,
    k_scales: Ref,
    v_i8: Ref,
    v_scales: Ref,
    seq_lens: Ref,
    o_out: Ref,
    params: AttnParams,
) void {
    e.setPipeline(p.attn_k4v8_decode);
    e.setBuffer(q_f16.buf, q_f16.off, 0);
    e.setBuffer(k_u4.buf, k_u4.off, 1);
    e.setBuffer(k_scales.buf, k_scales.off, 2);
    e.setBuffer(v_i8.buf, v_i8.off, 3);
    e.setBuffer(v_scales.buf, v_scales.off, 4);
    e.setBuffer(seq_lens.buf, seq_lens.off, 5);
    e.setBuffer(o_out.buf, o_out.off, 6);
    e.setValue(params, 7);
    e.dispatchGroups(mtl.Size.of(params.num_q_heads, params.num_seats, 1), mtl.Size.of(128, 1, 1));
}

/// FP16 baseline decode attention (`sioq_attn_fp16_decode`).
pub fn encodeAttnFp16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    q_f16: Ref,
    k_f16: Ref,
    v_f16: Ref,
    seq_lens: Ref,
    o_out: Ref,
    params: AttnParams,
) void {
    e.setPipeline(p.attn_fp16_decode);
    e.setBuffer(q_f16.buf, q_f16.off, 0);
    e.setBuffer(k_f16.buf, k_f16.off, 1);
    e.setBuffer(v_f16.buf, v_f16.off, 2);
    e.setBuffer(seq_lens.buf, seq_lens.off, 3);
    e.setBuffer(o_out.buf, o_out.off, 4);
    e.setValue(params, 5);
    e.dispatchGroups(mtl.Size.of(params.num_q_heads, params.num_seats, 1), mtl.Size.of(128, 1, 1));
}

// =========================================================================
// Machd P0.3 Certified Exact Q8G64 Output Head & SLC-Resident FP4+FP16 Head
// =========================================================================

/// Fast SLC-resident M5 NAX `FP4+FP16` (`340.9 MiB`) head projection into `bf16` logits (`DFlash2` / `MTP` drafts).
pub fn fp4HeadBf16(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    fph: *const sioq.Fp4Head,
    x_in: Ref,
    y_out: Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
) void {
    if (rows == 0) return;
    const args: sioq.GlmFp4Args = .{
        .K = fph.k,
        .N = fph.n,
        .R = rows,
        .x_row_stride = ldx,
        .y_row_stride = ldo,
        .flags = 0,
    };
    e.setPipeline(p.fp4h_dec_bf16);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(fph.w.buf, fph.w.off, 1);
    e.setBuffer(fph.s.buf, fph.s.off, 2);
    e.setBuffer(y_out.buf, y_out.off, 3);
    e.setValue(args, 4);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_xnorm, 5);
    e.setBuffer(fph.err_l2.buf, fph.err_l2.off, 6);
    e.dispatchGroups(mtl.Size.of(fph.n / 32, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
}

/// Cauchy-Schwarz certified exact 0-ULP `8-bit/64` greedy output head (`rows <= 16`, zero host sync):
/// evaluates SLC-resident `FP4+FP16` upper bounds + 128 exact `8-bit/64` candidates, writing `picks_out` directly
/// when certified (`>99%` of steps), and arming zero-sync `dispatchIndirect` for `fallback_q8_pipe` + `argmax_pipe`
/// on `<1%` near-ties!
pub fn certHead(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    fph: *const sioq.Fp4Head,
    q8: affine.Affine,
    x_in: Ref,
    logits_out: Ref,
    picks_out: Ref,
    rows: u32,
    vocab: u32,
    argmax_pipe: mtl.Pipeline,
) bool {
    if (rows == 0 or rows > 16 or vocab != fph.n or q8.k != fph.k) return false;
    if (@as(usize, rows) * @as(usize, vocab) > p.y_f32_elems) return false;

    const args: sioq.GlmFp4Args = .{
        .K = fph.k,
        .N = vocab,
        .R = rows,
        .x_row_stride = fph.k,
        .y_row_stride = vocab,
        .flags = 1,
    };

    // Stage 0: L2 row norms `||x_r||_2` + reset `indirect[0..11] = 0` & `cert_stats[0] = 1`
    e.setPipeline(p.cert_xnorm);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_xnorm, 1);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_indirect, 2);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_stats, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));

    // Stage 1: SLC-resident M5 NAX FP4+FP16 upper bounds `UB[r, v]` into `p.y_f32_buf`
    e.setPipeline(p.fp4h_dec_f32);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(fph.w.buf, fph.w.off, 1);
    e.setBuffer(fph.s.buf, fph.s.off, 2);
    e.setBuffer(p.y_f32_buf, 0, 3);
    e.setValue(args, 4);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_xnorm, 5);
    e.setBuffer(fph.err_l2.buf, fph.err_l2.off, 6);
    e.dispatchGroups(mtl.Size.of(vocab / 32, 1, 1), mtl.Size.of(128, 1, 1));

    // Stage 2: Top-128 candidate shortlist + exact max UB across remaining `vocab - 128` tokens
    e.setPipeline(p.cert_shortlist128);
    e.setBuffer(p.y_f32_buf, 0, 0);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_cand_idx, 1);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_ub_out, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));

    // Stage 3: 0-ULP exact `tf_rp_rows<1, 1, 8, false>` dot products on ONLY the 128 shortlisted candidates
    e.setPipeline(p.cert_refine_q8g64);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(q8.w.buf, q8.w.off, 1);
    e.setBuffer(q8.s.buf, q8.s.off, 2);
    e.setBuffer(q8.b.buf, q8.b.off, 3);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_cand_idx, 4);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_cand_exact, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(32, rows, 1), mtl.Size.of(128, 1, 1));

    // Stage 4: Certify per row -> write `picks_out[r]` directly, compact uncertified `fb_rows[0..n_fb-1]`
    e.setPipeline(p.cert_decide);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_cand_idx, 0);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_cand_exact, 1);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_ub_out, 2);
    e.setBuffer(picks_out.buf, picks_out.off, 3);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_stats, 4);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_indirect, 5);
    e.setValue(args, 6);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_fb_rows, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

    // Stage 5: Zero-sync selective fallback ONLY on the `n_fb` uncertified rows (`{0,0,0}` no-op when `n_fb == 0`)
    e.setPipeline(p.cert_fallback_q8g64);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(q8.w.buf, q8.w.off, 1);
    e.setBuffer(q8.s.buf, q8.s.off, 2);
    e.setBuffer(q8.b.buf, q8.b.off, 3);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_fb_rows, 4);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_stats, 5);
    e.setBuffer(logits_out.buf, logits_out.off, 6);
    e.setValue(args, 7);
    e.dispatchIndirect(p.cert_meta_buf, sioq.cert_off_indirect, mtl.Size.of(64, 1, 1));

    e.setPipeline(argmax_pipe);
    e.setBuffer(logits_out.buf, logits_out.off, 0);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_fb_picks, 1);
    e.setBytes(std.mem.asBytes(&vocab), 2);
    e.dispatchIndirect(p.cert_meta_buf, sioq.cert_off_indirect + 16, mtl.Size.of(1024, 1, 1));

    e.setPipeline(p.cert_scatter_fb);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_fb_rows, 0);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_fb_picks, 1);
    e.setBuffer(p.cert_meta_buf, sioq.cert_off_stats, 2);
    e.setBuffer(picks_out.buf, picks_out.off, 3);
    e.dispatchIndirect(p.cert_meta_buf, sioq.cert_off_indirect + 32, mtl.Size.of(32, 1, 1));
    return true;
}
