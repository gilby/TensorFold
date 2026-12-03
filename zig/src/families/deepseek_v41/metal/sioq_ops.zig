//! DeepSeek-V4.1-Flash SIOQ v5 Metal 4.1 compute pipelines and dispatchers:
//! - 512 GiB L0 Lossless: `sioq_l0_fp8_{device_r16,reg_r64}`, `sioq_l0_mxfp4_{device_r16,reg_r64,moe_m16_indirect}`
//!   with inline prefix-masked popcount UE8M0 scale decode
//! - 256 GiB P1 3.00 bpw: `sioq_lane_{ring128,open}_*` & `sioq_lane_moe_m16_indirect` + fused 2D FWHT-128 bridge
//! - P3 Uniform-4b SWAR INT8: `sioq_p3_uniform4_int8_striped`
//! - P9 Concurrency & KV Attention: Split-K `'sysk'` (`K_SPLITS=8`), `K8V16`, `K4V8`, `FP16`, adaptive `r_verify(c)`
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fmt = @import("sioq_format");
const sioq_profile = @import("sioq_profile");
const sioq_weights = @import("sioq_weights.zig");
const glue = @import("glue.zig");

pub const Ref = glue.Ref;

pub const max_moe_rows: u32 = 1792;
pub const max_moe_slots: u32 = 14336; // Fits 1792 * 8 (supports topk <= 8 without GPU scratch overflow)
pub const max_hidden: usize = 5120;
pub const max_inter: usize = 3072;

/// Adaptive speculative verification depth `r_verify(c)` for DeepSeek-V4.1-Flash (DSpark + M=16 NAX).
pub fn rVerify(concurrency: u32) u32 {
    return sioq_profile.rVerify(concurrency, .deepseek_v41_flash);
}

/// Adaptive speculative draft tokens `r_verify(c) - 1` per seat for DeepSeek-V4.1-Flash.
pub fn draftTokens(concurrency: u32) u32 {
    return sioq_profile.draftTokens(concurrency, .deepseek_v41_flash);
}

/// Matches `zig/kernels/metal/sioq/sioq_common.h:SioqGemmParams` (48 bytes).
pub const GemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    R_tile: u32,
    row_offset: u32 = 0,
    rate_q4: u32 = @intFromEnum(fmt.RateQ4.r300),
    flags: u32 = 0,
    stride_expert: u32 = 0,
    num_jobs: u32 = 0,
    global_scale: f32 = 1.0,
    iters: u32 = 1,
    slice_bytes: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqUe8m0Dict` (4 bytes).
pub const Ue8m0Dict = extern struct {
    dict: [3]u8 = .{ 120, 121, 122 },
    pad: u8 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0FusedUpArgs` (64 bytes).
pub const L0FusedUpArgs = extern struct {
    K: u32,
    N: u32,
    topk: u32,
    stride1: u32,
    stride3: u32,
    flags1: u32,
    flags3: u32,
    use_slots: u32,
    limit: f32,
    w1_f0: f32,
    w1_f1: f32,
    w1_f2: f32,
    w3_f0: f32,
    w3_f1: f32,
    w3_f2: f32,
    pad0: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0FusedDownArgs` (32 bytes).
pub const L0FusedDownArgs = extern struct {
    K: u32,
    N: u32,
    stride2: u32,
    flags2: u32,
    use_slots: u32,
    w2_f0: f32,
    w2_f1: f32,
    w2_f2: f32,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0TileIndirectArgs` (16 bytes).
pub const L0TileIndirectArgs = extern struct {
    grid_x_up: u32,
    grid_x_down: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0HybridIndirectArgs` (32 bytes).
pub const L0HybridIndirectArgs = extern struct {
    grid_x_vec16_up: u32,
    grid_x_vec16_down: u32,
    grid_x_nax_up: u32,
    grid_x_nax_down: u32,
    thresh: u32,
    tile_r: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqTopkChunkArgs` (16 bytes).
pub const TopkChunkArgs = extern struct {
    width: u32,
    num_chunks: u32,
    chunk_size: u32,
    pad0: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0Fp8Blk32Args` (56 bytes).
pub const L0Fp8Blk32Args = extern struct {
    K: u32,
    N: u32,
    R: u32,
    x_row_stride: u32,
    y_row_stride: u32,
    pad0: u32 = 0,
    xs: i64 = 0,
    ws: i64 = 0,
    ss: i64 = 0,
    ys: i64 = 0,
};

pub const Fp8Batch = struct {
    n: u32 = 1,
    x_row_stride: u32 = 0,
    y_row_stride: u32 = 0,
    xs: i64 = 0,
    ws: i64 = 0,
    ss: i64 = 0,
    ys: i64 = 0,
    scale_guard: bool = false,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0Bf16Args` (16 bytes).
pub const L0Bf16Args = extern struct {
    K: u32,
    N: u32,
    R: u32,
    pad0: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqL0A8QuantArgs` (40 bytes).
pub const L0A8QuantArgs = extern struct {
    K: u32,
    R: u32,
    x_row_stride: u32,
    q_row_stride: u32,
    xs: i64 = 0,
    qs: i64 = 0,
    ss: i64 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqCertHeadArgs` (16 bytes).
pub const CertHeadArgs = extern struct {
    K: u32,
    N: u32,
    R: u32,
    flags: u32 = 0,
};

pub const max_cert_rows: u32 = 384;
pub const max_cert_vocab: usize = 131072;
pub const fp8_bf16_mirror_bytes: usize = 84 * 1024 * 1024; // 84 MiB: fits wq_b (80 MiB), shared w1+w3 (45 MiB), wo_a (20 MiB)

/// Matches `zig/kernels/metal/sioq/sioq_common.h:SioqMoeJob` (16 bytes).
pub const MoeJob = extern struct {
    expert_id: u32,
    token_offset: u32,
    token_count: u32,
    m_tiles: u32,
};

/// Matches `zig/kernels/metal/sioq/sioq_bridge.metal:SioqRotBridgeArgs` (48 bytes).
pub const RotBridgeArgs = extern struct {
    rows: u32,
    cols: u32,
    ldx: u32 = 0,
    ldo: u32 = 0,
    seed0: u64 = 0,
    seed1: u64 = 0,
    seed2: u64 = 0,
    lim: f32 = 0.0,
    flags: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_bridge.metal:SioqJobBridgeArgs` (32 bytes).
pub const JobBridgeArgs = extern struct {
    rows: u32,
    cols: u32 = 0,
    s0: u32 = 0,
    s1: u32 = 0,
    topk: u32 = 6,
    experts: u32 = 384,
    max_jobs: u32 = 0,
    flags: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_native_l0.metal:SioqMixedVec16Args` (24 bytes).
pub const MixedVec16Args = extern struct {
    K: u32,
    N: u32,
    num_jobs: u32,
    limit: f32,
    flags: u32 = 0,
    pad0: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_kv_sysk.metal:SioqAttnParams` (32 bytes).
pub const AttnParams = extern struct {
    num_seats: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    prefix_len: u32 = 0,
    max_seq_len: u32 = 0,
    attn_scale: f32 = 1.0,
    k_splits: u32 = sioq_profile.default_sysk_k_splits,
};

comptime {
    std.debug.assert(@sizeOf(GemmParams) == 48);
    std.debug.assert(@sizeOf(Ue8m0Dict) == 4);
    std.debug.assert(@sizeOf(L0FusedUpArgs) == 64);
    std.debug.assert(@sizeOf(L0FusedDownArgs) == 32);
    std.debug.assert(@sizeOf(L0TileIndirectArgs) == 16);
    std.debug.assert(@sizeOf(L0Fp8Blk32Args) == 56);
    std.debug.assert(@sizeOf(L0Bf16Args) == 16);
    std.debug.assert(@sizeOf(MoeJob) == 16);
    std.debug.assert(@sizeOf(RotBridgeArgs) == 48);
    std.debug.assert(@sizeOf(JobBridgeArgs) == 32);
    std.debug.assert(@sizeOf(AttnParams) == 32);
}

const mtl_data_type_uint: usize = 33; // MTLDataTypeUInt

fn compileSafe(device: mtl.Device, source: []const u8) !mtl.Library {
    const opts: mtl.CompileOptions = .{
        .math_mode = .safe,
        .math_functions = .fast,
        .language = mtl.types.languageVersion(4, 1),
    };
    return mtl.Library.fromSource(device, source, opts) catch
        mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
}

fn compileMetal32(device: mtl.Device, source: []const u8) !mtl.Library {
    const opts: mtl.CompileOptions = .{
        .math_mode = .safe,
        .math_functions = .fast,
        .language = mtl.types.languageVersion(3, 2),
    };
    return mtl.Library.fromSource(device, source, opts) catch
        mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
}

fn initTm(device: mtl.Device, lib: mtl.Library, name: []const u8, tm: u32) !mtl.Pipeline {
    if (tm == 0) return mtl.Pipeline.init(device, lib, name, false);
    const objc = mtl.objc;
    const pool = objc.Pool.push();
    defer pool.pop();

    const fcv = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLFunctionConstantValues"), "alloc", .{}), "init", .{});
    defer objc.release(fcv);
    var tm_val = tm;
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&tm_val)), mtl_data_type_uint, @as(usize, 0) });

    const fn_name = objc.string(name);
    defer objc.release(fn_name);
    var err: ?objc.Id = null;
    const func = objc.msg(?objc.Id, lib.id, "newFunctionWithName:constantValues:error:", .{ fn_name, fcv, &err }) orelse {
        std.log.err("dsv41 sioq: function {s} (SIOQ_TM={d}): {s}", .{ name, tm, objc.errorText(err) });
        return error.NoFunction;
    };
    defer objc.release(func);

    const desc = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
    defer objc.release(desc);
    objc.msg(void, desc, "setComputeFunction:", .{func});
    err = null;
    const pso = objc.msg(?objc.Id, device.id, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, @as(usize, 0), @as(?*anyopaque, null), &err }) orelse {
        std.log.err("dsv41 sioq: pipeline {s} (SIOQ_TM={d}): {s}", .{ name, tm, objc.errorText(err) });
        return error.PipelineBuild;
    };
    return .{ .id = pso };
}

pub const rate_names = [8][]const u8{ "200", "225", "250", "275", "300", "325", "350", "400" };

pub inline fn rateIdx(rate_q4: u16) usize {
    return switch (rate_q4) {
        8 => 0,
        9 => 1,
        10 => 2,
        11 => 3,
        12 => 4,
        13 => 5,
        14 => 6,
        16 => 7,
        else => 4,
    };
}

pub const Pipelines = struct {
    /// True on Apple M5+ (`device.tensorUnits()`) unless overridden with `TF_DSV41_FORCE_M3=1`.
    /// When false (Apple M1/M2/M3/M4), only Metal 3.2 `m3_*` pipelines are compiled and dispatched.
    has_nax: bool,

    // Pure Metal 3.2 non-NAX pipelines (always compiled on both M1-M4 and M5+ for A/B & parity)
    m3_make_decode_indirect: mtl.Pipeline,
    m3_make_pf_tiles: mtl.Pipeline,
    m3_make_hybrid_indirect: mtl.Pipeline,
    m3_mxfp4_dec_up_vec16: mtl.Pipeline,
    m3_mxfp4_dec_down_vec16: mtl.Pipeline,
    m3_mxfp4_dec_down_shared_combpost_vec16: mtl.Pipeline,
    m3_mxfp4_dec_down_shared_combpost_r6_vec16: mtl.Pipeline,
    m3_mxfp4_pf_up_sgm32x64: mtl.Pipeline,
    m3_mxfp4_pf_down_sgm32x64: mtl.Pipeline,
    m3_i8h_vec16_dec_f32: mtl.Pipeline,
    m3_fp4h_vec16_dec_f32: mtl.Pipeline,
    m3_topk_cand_extract: mtl.Pipeline,
    m3_route_hist_accum: mtl.Pipeline,
    m3_bf16_rot_to_half: mtl.Pipeline,
    m3_f32_unrot_to_bf16: mtl.Pipeline,
    m3_rot_swiglu_rot_half: mtl.Pipeline,
    m3_plan_to_jobs: mtl.Pipeline,
    m3_plan_to_jobs_mixed: mtl.Pipeline,
    m3_rot_swiglu_rot_half_mixed: mtl.Pipeline,
    m3_f32_unrot_to_bf16_mixed: mtl.Pipeline,
    m3_mxfp4_vec16_up_mixed: mtl.Pipeline,
    m3_mxfp4_vec16_down_mixed: mtl.Pipeline,
    m3_mxfp4_pf_up_sgm32x64_mixed: mtl.Pipeline,
    m3_mxfp4_pf_down_sgm32x64_mixed: mtl.Pipeline,
    m3_trellis_moe_indirect: mtl.Pipeline,
    m3_trellis_moe_mixed: mtl.Pipeline,
    m3_trellis_moe_dual_mixed: mtl.Pipeline,

    /// Indexed by [rate_idx][tm_idx]: tm_idx 0->16r, 1->32r, 2->64r. (Valid only when `has_nax == true`.)
    ring128: [8][3]mtl.Pipeline,
    open_seg: [8][3]mtl.Pipeline,
    moe_m16_indirect: mtl.Pipeline,
    moe_m16_mixed: mtl.Pipeline,
    moe_m16_dual_mixed: mtl.Pipeline,
    moe_m64_mixed: mtl.Pipeline,
    moe_m64_dual_mixed: mtl.Pipeline,
    probe_cb_layout: mtl.Pipeline,
    l0_fp8_device_r16: [3]mtl.Pipeline,
    l0_fp8_reg_r64: [3]mtl.Pipeline,
    l0_mxfp4_device_r16: mtl.Pipeline,
    l0_mxfp4_reg_r64: [3]mtl.Pipeline,
    l0_mxfp4_moe_m16_indirect: mtl.Pipeline,
    l0_mxfp4_moe_m16_mixed: mtl.Pipeline,
    l0_mxfp4_vec16_up_mixed: mtl.Pipeline,
    l0_mxfp4_vec16_down_mixed: mtl.Pipeline,
    l0_mxfp4_pf_up_64x64_mixed: mtl.Pipeline,
    l0_mxfp4_pf_down_64x64_mixed: mtl.Pipeline,
    l0_build_tiles_indirect: mtl.Pipeline,
    l0_make_decode_indirect: mtl.Pipeline,
    l0_make_decode_hybrid_indirect: mtl.Pipeline,
    l0_mxfp4_fused_up_nax: mtl.Pipeline,
    l0_mxfp4_fused_down_nax: mtl.Pipeline,
    l0_mxfp4_pf_up_32x64: mtl.Pipeline,
    l0_mxfp4_pf_down_32x128: mtl.Pipeline,
    l0_mxfp4_pf_up_64x64: mtl.Pipeline,
    l0_mxfp4_pf_up_ten64_128t: mtl.Pipeline,
    l0_mxfp4_pf_up_ten64_256t: mtl.Pipeline,
    l0_mxfp4_pf_down_64x128: mtl.Pipeline,
    l0_mxfp4_pf_up_64x64_hreg: mtl.Pipeline,
    l0_mxfp4_pf_down_64x128_hreg: mtl.Pipeline,
    l0_mxfp4_pf_up_staged_64x64: mtl.Pipeline,
    l0_mxfp4_pf_down_staged_64x64: mtl.Pipeline,
    l0_mxfp4_dec_up_one: mtl.Pipeline,
    l0_mxfp4_dec_up_rows: mtl.Pipeline,
    l0_mxfp4_dec_down_one: mtl.Pipeline,
    l0_mxfp4_dec_down_rows: mtl.Pipeline,
    l0_mxfp4_dec_up_vec16: mtl.Pipeline,
    l0_mxfp4_dec_down_vec16: mtl.Pipeline,
    l0_mxfp4_dec_down_shared_combpost_vec16: mtl.Pipeline,
    /// [0]=bf16, [1]=f32
    l0_fp8_blk32_dec1: [2]mtl.Pipeline,
    l0_fp8_blk32_dec: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_guard_bf16: mtl.Pipeline,
    l0_fp8_blk32_dec1_r1: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_r1: [2]mtl.Pipeline,
    l0_fp8_blk32_dec1_r8: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_r8: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_r16_flat: [2]mtl.Pipeline,
    l0_fp8_blk32_dec1_r32: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_r32: [2]mtl.Pipeline,
    l0_fp8_blk32_dec1_wide: [2]mtl.Pipeline,
    l0_fp8_blk32_dec_wide: [2]mtl.Pipeline,
    l0_fp8_blk32_nax64_dec: [2]mtl.Pipeline,
    l0_fp8_blk32_nax64_rope_dec_bf16: mtl.Pipeline,
    l0_fp8_blk32_nax64_rope_dec_r1_bf16: mtl.Pipeline,
    l0_fp8_blk32_nax64_rope_dec_r8_bf16: mtl.Pipeline,
    l0_fp8_blk32_nax64_rope_dec_r32_bf16: mtl.Pipeline,
    l0_fp8_blk32_vec16_dec: [2]mtl.Pipeline,
    l0_fp8_blk32_pf32x64: [2]mtl.Pipeline,
    l0_fp8_blk32_pf64x128: [2]mtl.Pipeline,
    l0_fp8_blk32_pf_ten_half: [2]mtl.Pipeline,
    l0_bf16_nax_dec_f32: mtl.Pipeline,
    l0_bf16_nax_dec_r16_f32: mtl.Pipeline,
    l0_bf16_nax_dec_r32_f32: mtl.Pipeline,
    l0_bf16_nax_dec_strided: [2]mtl.Pipeline,
    l0_bf16_nax_pf32x64: [2]mtl.Pipeline,
    l0_bf16_nax_pf64x128: [2]mtl.Pipeline,
    // Phase 1 (R75 / R76): Exact FP8->BF16 mirror + pure BF16 NAX GEMM + paired 256t MoE + Flash-128 MLA
    l0_fp8_blk32_dequant_bf16: mtl.Pipeline,
    l0_fp8_blk32_pf_hw_128x64: [2]mtl.Pipeline,
    l0_bf16_nax_pf_ten_128x128: [2]mtl.Pipeline,
    l0_bf16_nax_pf_ten_64x128: [2]mtl.Pipeline,
    l0_bf16_swiglu_pf_ten_128x64_bf16: mtl.Pipeline,
    l0_mxfp4_pf_up_staged256_pair_128x32_plain: mtl.Pipeline,
    l0_mxfp4_pf_up_staged256_pair_128x32_swz32: mtl.Pipeline,
    l0_mxfp4_pf_down_staged256_128x64_swz32: mtl.Pipeline,
    l0_dsv41_attn_pre_flash128_h32_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_flash128_h64_bf16: mtl.Pipeline,
    l0_dsv41_attn_dec_flash128_segs_h32_bf16: mtl.Pipeline,
    l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32: mtl.Pipeline,
    l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32: mtl.Pipeline,
    l0_mxfp4_pf_up_staged256_rfuse_64x64_swz32: mtl.Pipeline,
    l0_fp8_blk32_pf_db30k_64x128: mtl.Pipeline,
    l0_fp8_blk32_pf_db30k_128x64: mtl.Pipeline,
    l0_fp8_blk32_pf_hw_xstg_128x64: [2]mtl.Pipeline,
    l0_mxfp4_dec_up_nax16_64: mtl.Pipeline,
    l0_mxfp4_dec_down_nax16_128: mtl.Pipeline,
    l0_dsv41_fused_hcmix_prenorm: mtl.Pipeline,
    l0_dsv41_fused_hcmix_postnorm: mtl.Pipeline,
    l0_dsv41_fused_combpost_hcmix: mtl.Pipeline,
    l0_dsv41_topk_cand_extract: mtl.Pipeline,
    l0_bf16_nax_pf_stg_128x128: [2]mtl.Pipeline,
    // Phase 4 (R81/R82): A1a nax16x128 decode MoE, A2 interleaved w1+w3 bench, H8 R=1..6 Wave-3, H3v2/H5 low-SRAM BF16 NAX
    l0_mxfp4_dec_up_nax16x128: mtl.Pipeline,
    l0_mxfp4_dec_down_nax16x128: mtl.Pipeline,
    l0_mxfp4_dec_up_vec16_w13i: mtl.Pipeline,
    l0_mxfp4_pf_up_rfuse128_w13i: mtl.Pipeline,
    l0_mxfp4_dec_down_shared_combpost_r6_vec16: mtl.Pipeline,
    l0_bf16_nax_pf_12k_64x128: [2]mtl.Pipeline,
    l0_bf16_nax_pf_xstg_128x64: [2]mtl.Pipeline,
    l0_dsv41_attn_pre_nax16_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_nax32_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_nax64_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_nax64_a8_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_nax64_a8_pipe_bf16: mtl.Pipeline,
    l0_dsv41_attn_pre_nax64_a8_pipe_a8out: mtl.Pipeline,
    l0_dsv41_attn_pre_nax64_a8_i8pv_bf16: mtl.Pipeline,
    l0_dsv41_attn_dec_nax64_segs_bf16: mtl.Pipeline,
    l0_dsv41_attn_dec_nax32_segs_bf16: mtl.Pipeline,
    l0_dsv41_ix_scores_nax: mtl.Pipeline,
    l0_dsv41_ix_scores_nax_i8: mtl.Pipeline,
    l0_dsv41_ix_scores_nax_i8_bn64: mtl.Pipeline,
    l0_dsv41_route_gate_plan_nax: mtl.Pipeline,
    l0_dsv41_route_gate_plan_nax_r96: mtl.Pipeline,
    l0_dsv41_hc_mix_nax_bf16: mtl.Pipeline,
    l0_dsv41_hc_mix_nax_fp16: mtl.Pipeline,
    dfly2_save_sel: mtl.Pipeline,
    dfly2_save_hfn: mtl.Pipeline,
    dfly2_mtp_prep: mtl.Pipeline,
    dfly2_embed_init: mtl.Pipeline,
    dfly2_stage_attn: mtl.Pipeline,
    dfly2_hc_prep: mtl.Pipeline,
    dfly2_swiglu_unclamped: mtl.Pipeline,
    dfly2_hc_block_gated: mtl.Pipeline,
    dfly2_add3_bf16: mtl.Pipeline,
    dfly2_top512: mtl.Pipeline,
    dfly2_score_top512: mtl.Pipeline,
    dfly2_pick: mtl.Pipeline,
    l0_fp4h_blk32_dec1_f32: mtl.Pipeline,
    l0_fp4h_blk32_dec1_r32_f32: mtl.Pipeline,
    l0_fp4h_blk32_dec1_wide_f32: mtl.Pipeline,
    l0_fp4h_vec16_dec_f32: mtl.Pipeline,
    l0_i8h_vec16_dec_f32: mtl.Pipeline,
    l0_i8h_nax_dec_f32: mtl.Pipeline,
    l0_i8h_nax_dec_r32_f32: mtl.Pipeline,
    topk512_chunk: mtl.Pipeline,
    topk512_merge: mtl.Pipeline,
    route_hist_accum: mtl.Pipeline,
    l0_fp8_swiglu_dec_bf16: mtl.Pipeline,
    l0_fp8_swiglu_dec_r1_bf16: mtl.Pipeline,
    l0_fp8_swiglu_dec_r8_bf16: mtl.Pipeline,
    l0_fp8_swiglu_dec_r16_flat_bf16: mtl.Pipeline,
    l0_fp8_swiglu_dec_r32_bf16: mtl.Pipeline,
    l0_fp8_swiglu_vec16_dec_bf16: mtl.Pipeline,
    l0_fp8_swiglu_pf32x64_bf16: mtl.Pipeline,
    l0_fp8_swiglu_pf64x64_bf16: mtl.Pipeline,
    l0_fp8_swiglu_pf_hw128_bf16: mtl.Pipeline,
    l0_fp8_swiglu_pf_ten_half_64x64_bf16: mtl.Pipeline,
    l0_a8_quant_bf16: mtl.Pipeline,
    l0_fp8_to_i8_convert: mtl.Pipeline,
    l0_fp8_a8_pf64x128: [2]mtl.Pipeline,
    l0_fp8_a8_pf128x128: [2]mtl.Pipeline,
    l0_fp8_a8_pf_ten64: [2]mtl.Pipeline,
    l0_fp8_a8_pf_ten_64x64: [2]mtl.Pipeline,
    l0_fp8_a8_pf_ten_64x128_a8out: mtl.Pipeline,
    l0_fp8_a8_pf_ten128: [2]mtl.Pipeline,
    l0_fp8_a8_pf_staged128: [2]mtl.Pipeline,
    l0_fp8_a8_swiglu_pf64x64_bf16: mtl.Pipeline,
    l0_fp8_a8_swiglu_pf_ten64_bf16: mtl.Pipeline,
    l0_fp8_a8_swiglu_pf_ten64_a8out: mtl.Pipeline,
    l0_mxfp4_a8_pf_up_64x64: mtl.Pipeline,
    l0_mxfp4_a8_pf_down_64x128: mtl.Pipeline,
    l0_mxfp4_a8_pf_up_staged_64x64: mtl.Pipeline,
    l0_mxfp4_a8_pf_down_staged_64x64: mtl.Pipeline,
    l0_mxfp4_pf_up_staged16_64x32: mtl.Pipeline,
    l0_gather_x_half: mtl.Pipeline,
    l0_mxfp4_pf_up_gathered_64x64: mtl.Pipeline,
    l0_mxfp4_pf_down_staged_128x64: mtl.Pipeline,
    l0_gather_x_bf16: mtl.Pipeline,
    l0_mxfp4_pf_down_staged256_128x64: mtl.Pipeline,
    l0_mxfp4_pf_up_gathered256_64x64: mtl.Pipeline,
    l0_mxfp4_pf_up_gathered256_128x64: mtl.Pipeline,
    l0_mxfp4_pf_up_w1_silu_staged256_128x64: mtl.Pipeline,
    l0_mxfp4_pf_up_w3_mul_staged256_128x64: mtl.Pipeline,
    l0_mxfp4_pf_up_64x64_256t: mtl.Pipeline,
    l0_fp8_blk32_pf_staged256_128x64: [2]mtl.Pipeline,
    l0_fp8_blk32_pf_hw_128x128: [2]mtl.Pipeline,
    l0_fp8_blk32_pf_bf16ten_64x128: [2]mtl.Pipeline,
    l0_fp8_blk32_pf_bf16ten_128x128: [2]mtl.Pipeline,
    l0_mxfp4_pf_up_otf256_64x64_db: mtl.Pipeline,
    l0_mxfp4_pf_up_otf256_64x64_pad: mtl.Pipeline,
    l0_mxfp4_pf_up_otf256_64x64_half: mtl.Pipeline,
    l0_mxfp4_pf_up_128x64_256t: mtl.Pipeline,
    l0_mxfp4_pf_up_64x128_256t: mtl.Pipeline,
    l0_build_hybrid_pf_tiles: mtl.Pipeline,
    l0_mxfp4_pf_up_w1_silu_otf256_128x64: mtl.Pipeline,
    l0_mxfp4_pf_up_w3_mul_otf256_128x64: mtl.Pipeline,
    dfly2_qkv_norm_rope: mtl.Pipeline,
    dfly2_hc_guq_swiglu_qnorm: mtl.Pipeline,
    dfly2_kv_norm_rope_bgate: mtl.Pipeline,
    cert_head_xnorm: mtl.Pipeline,
    cert_head_shortlist128: mtl.Pipeline,
    cert_head_refine_bf16: mtl.Pipeline,
    cert_head_decide: mtl.Pipeline,
    p3_uniform4_int8_striped: [3]mtl.Pipeline,

    // Fused 2D FWHT-128 bridge & DSV4.1 plan->jobs kernels
    bf16_rot_to_half: mtl.Pipeline,
    f32_unrot_to_bf16: mtl.Pipeline,
    f32_unrot_to_bf16_mixed: mtl.Pipeline,
    rot_swiglu_rot_half: mtl.Pipeline,
    rot_swiglu_rot_half_mixed: mtl.Pipeline,
    plan_to_jobs: mtl.Pipeline,
    plan_to_jobs_mixed: mtl.Pipeline,

    // P9 Split-K 'sysk' (K_SPLITS=8) & quantized KV decode attention pipelines
    attn_sysk_stage1: mtl.Pipeline,
    attn_sysk_stage2: mtl.Pipeline,
    attn_k8v16_decode: mtl.Pipeline,
    attn_k4v8_decode: mtl.Pipeline,
    attn_fp16_decode: mtl.Pipeline,

    // Private GPU scratch buffers for MoE & dense bridges
    x_half_buf: mtl.Buffer,
    gate_f32_buf: mtl.Buffer,
    up_f32_buf: mtl.Buffer,
    act_half_buf: mtl.Buffer,
    y_f32_buf: mtl.Buffer,
    jobs_buf: mtl.Buffer,
    grouped_rows_buf: mtl.Buffer,
    grouped_wts_ones_buf: mtl.Buffer,
    grouped_wts_route_buf: mtl.Buffer,
    slot_is_rot_buf: mtl.Buffer,
    indirect_buf: mtl.Buffer,
    small_slots_buf: mtl.Buffer,
    dec_tiles_buf: mtl.Buffer,
    topk_cand_buf: mtl.Buffer,
    route_hist_buf: ?mtl.Buffer,
    dummy_buf: mtl.Buffer,
    zero_sout_buf: mtl.Buffer,
    cert_ub_buf: mtl.Buffer,
    cert_scratch_buf: mtl.Buffer,
    sample_cand_buf: mtl.Buffer,
    fp8_bf16_buf: mtl.Buffer,
    use_vec16_moe: bool,
    use_vec16_fp8: bool,
    use_swiglu_vec16: bool,
    moe_nax_min: u32,
    moe_hybrid_thresh: u32,
    attn_dec_nax_min: u32,
    use_attn_nax64: bool,
    prefill_a8: bool,
    prefill_a8_moe: A8MoeMode,
    prefill_a8_attn: bool,
    use_pf_moe_hreg: bool,
    use_pf_moe_staged: bool,
    use_pf_moe_up_staged: bool,
    use_pf_moe_up_staged16: bool,
    use_a8_moe_staged: bool,
    use_pf_moe_gathered_up: bool,
    use_pf_moe_down128: bool,
    pf_moe_256: PfMoe256Mode,
    pf_fp8_mode: PfFp8Mode,
    a8_pf_mode: A8PfMode,
    use_pf_auto_hw128: bool,
    use_a8_auto_ten: bool,
    use_a8_ten64x64: bool,
    use_a8_fused_out: bool,
    use_a8_swiglu_fused_out: bool,
    use_a8_swiglu_ten64: bool,
    use_fp8_swiglu_hw128: bool,
    use_fp8_swiglu_ten_half: bool,
    pf_moe_up_ten: PfMoeUpTenMode,
    hc_nax_mode: HcNaxMode,
    use_ix_nax: bool,
    use_ix_i8: bool,
    use_ix_bn64: bool,
    use_route_nax: bool,
    use_attn_a8_pipe: bool,
    use_attn_a8_i8pv: bool,
    use_fused_down_comb: bool,
    dec_nax_proj: bool,
    dec_nax_min: u32,
    dec_nax_min_n: u32,
    use_nax64_dec: bool,
    use_nax_r1_fast: bool,
    use_nax_r8_fast: bool,
    use_nax_r16_flat: bool,
    use_nax_r32_fast: bool,
    nax_r32_max: u32,
    use_head_fast: bool,
    fp4h_nax_min: u32,
    use_woa_nsg4: bool,
    use_fast_mixed: bool,
    i8h_vec16_max: u32,
    use_bf16_swiglu_mirror: bool,
    attn_flash128: AttnFlash128Mode,
    use_dec_moe_nax16: bool,
    use_pf_auto_woa_xstg: bool,
    use_pf_auto_small_n_xstg: bool,
    use_fused_hc_norm: bool,
    use_fused_combpost_hc: bool,
    use_pf_concurrent_moe: bool,
    use_gpu_topk_sample: bool,
    use_dec_moe_nax16x128: bool,
    use_dec_moe_lpt: bool,
    use_fused_down_comb_r6: bool,
    use_pf_auto_wqawob_xstg: bool,
    pf_router_fast: PfRouterFastMode,

    pub const A8MoeMode = enum { auto, off, on };
    pub const PfMoe256Mode = enum { off, down_only, hybrid, up64x128, up256_down, up128_256t, up64, up128, split128, otf64_db, otf64_pad, otf64_half, otf128_split, pair128, pair128_swz32, rfuse128, rfuse128_lpt, rfuse128x64, rfuse64, rfuse64_lpt };
    pub const PfFp8Mode = enum { off, staged256, hw128, hw128x64, hw_xstg_128x64, bf16ten64, bf16ten128, ten_half, bf16_mirror, bf16_mirror_stg, bf16_mirror_12k, bf16_mirror_xstg, db30k_64x128, db30k_128x64, db30k_auto };
    pub const PfRouterFastMode = enum { off, sram12k, xstg };
    pub const PfMoeUpTenMode = enum { off, ten128, ten256 };
    pub const A8PfMode = enum { off, pf128, ten64, ten128, staged128 };
    pub const HcNaxMode = enum { off, bf16, fp16 };
    pub const AttnFlash128Mode = enum { off, h32, h64 };

    /// R48.2/R67/R75.4/R79.1: Whether dense FP8 decode projections use M5 NAX for `rows` (`DEC_NAX_PROJ=1` -> all `R=1..384`;
    /// `DEC_HYBRID_NAX=1` -> `R >= 5` M5 NAX while keeping 950 GB/s `fp8_rows` at `R <= 4`).
    pub inline fn useDecNaxProj(self: *const Pipelines, rows: u32) bool {
        return self.has_nax and self.dec_nax_min > 0 and rows >= self.dec_nax_min and rows <= 384;
    }

    pub inline fn useA8Moe(self: *const Pipelines, rows: u32) bool {
        return switch (self.prefill_a8_moe) {
            .on => true,
            .off => false,
            .auto => rows >= 8192,
        };
    }

    pub inline fn tmIdx(rows: u32) usize {
        if (rows <= 16) return 0;
        if (rows <= 32) return 1;
        return 2;
    }

    pub inline fn tmValue(rows: u32) u32 {
        if (rows <= 16) return 1;
        if (rows <= 32) return 2;
        return 4;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const force_m3 = if (std.c.getenv("TF_DSV41_FORCE_M3")) |v| v[0] != '0' else false;
        const has_nax = device.tensorUnits() and !force_m3;

        var p: Pipelines = undefined;
        p.has_nax = has_nax;
        var built: [512]mtl.Pipeline = undefined;
        var n_built: usize = 0;
        errdefer for (built[0..n_built]) |pl| pl.deinit();

        const add = struct {
            fn f(dev: mtl.Device, lib: mtl.Library, name: []const u8, tm: u32, arr: *[512]mtl.Pipeline, cnt: *usize) !mtl.Pipeline {
                const pl = try initTm(dev, lib, name, tm);
                arr[cnt.*] = pl;
                cnt.* += 1;
                return pl;
            }
        }.f;

        // Always compile pure Metal 3.2 pipelines (works on M1/M2/M3/M4 and M5+)
        const m3_lib = try compileMetal32(device, sources.sioq.m3_simd);
        defer m3_lib.deinit();
        p.m3_make_decode_indirect = try add(device, m3_lib, "sioq_m3_make_decode_indirect", 0, &built, &n_built);
        p.m3_make_pf_tiles = try add(device, m3_lib, "sioq_m3_make_pf_tiles", 0, &built, &n_built);
        p.m3_make_hybrid_indirect = try add(device, m3_lib, "sioq_m3_make_hybrid_indirect", 0, &built, &n_built);
        p.m3_mxfp4_dec_up_vec16 = try add(device, m3_lib, "sioq_m3_mxfp4_dec_up_vec16", 0, &built, &n_built);
        p.m3_mxfp4_dec_down_vec16 = try add(device, m3_lib, "sioq_m3_mxfp4_dec_down_vec16", 0, &built, &n_built);
        p.m3_mxfp4_dec_down_shared_combpost_vec16 = try add(device, m3_lib, "sioq_m3_mxfp4_dec_down_shared_combpost_vec16", 0, &built, &n_built);
        p.m3_mxfp4_dec_down_shared_combpost_r6_vec16 = try add(device, m3_lib, "sioq_m3_mxfp4_dec_down_shared_combpost_r6_vec16", 0, &built, &n_built);
        p.m3_mxfp4_pf_up_sgm32x64 = try add(device, m3_lib, "sioq_m3_mxfp4_pf_up_sgm32x64", 0, &built, &n_built);
        p.m3_mxfp4_pf_down_sgm32x64 = try add(device, m3_lib, "sioq_m3_mxfp4_pf_down_sgm32x64", 0, &built, &n_built);
        p.m3_i8h_vec16_dec_f32 = try add(device, m3_lib, "sioq_m3_i8h_vec16_dec_f32", 0, &built, &n_built);
        p.m3_fp4h_vec16_dec_f32 = try add(device, m3_lib, "sioq_m3_fp4h_vec16_dec_f32", 0, &built, &n_built);
        p.m3_topk_cand_extract = try add(device, m3_lib, "sioq_m3_topk_cand_extract", 0, &built, &n_built);
        p.m3_route_hist_accum = try add(device, m3_lib, "sioq_m3_route_hist_accum", 0, &built, &n_built);
        p.m3_bf16_rot_to_half = try add(device, m3_lib, "sioq_m3_bf16_rot_to_half", 0, &built, &n_built);
        p.m3_f32_unrot_to_bf16 = try add(device, m3_lib, "sioq_m3_f32_unrot_to_bf16", 0, &built, &n_built);
        p.m3_rot_swiglu_rot_half = try add(device, m3_lib, "sioq_m3_rot_swiglu_rot_half", 0, &built, &n_built);
        p.m3_plan_to_jobs = try add(device, m3_lib, "sioq_m3_dsv41_plan_to_jobs", 0, &built, &n_built);
        p.m3_plan_to_jobs_mixed = try add(device, m3_lib, "sioq_m3_dsv41_plan_to_jobs_mixed", 0, &built, &n_built);
        p.m3_rot_swiglu_rot_half_mixed = try add(device, m3_lib, "sioq_m3_rot_swiglu_rot_half_mixed", 0, &built, &n_built);
        p.m3_f32_unrot_to_bf16_mixed = try add(device, m3_lib, "sioq_m3_f32_unrot_to_bf16_mixed", 0, &built, &n_built);
        p.m3_mxfp4_vec16_up_mixed = try add(device, m3_lib, "sioq_m3_mxfp4_vec16_up_mixed", 0, &built, &n_built);
        p.m3_mxfp4_vec16_down_mixed = try add(device, m3_lib, "sioq_m3_mxfp4_vec16_down_mixed", 0, &built, &n_built);
        p.m3_mxfp4_pf_up_sgm32x64_mixed = try add(device, m3_lib, "sioq_m3_mxfp4_pf_up_sgm32x64_mixed", 0, &built, &n_built);
        p.m3_mxfp4_pf_down_sgm32x64_mixed = try add(device, m3_lib, "sioq_m3_mxfp4_pf_down_sgm32x64_mixed", 0, &built, &n_built);
        p.m3_trellis_moe_indirect = try add(device, m3_lib, "sioq_m3_trellis_moe_indirect", 0, &built, &n_built);
        p.m3_trellis_moe_mixed = try add(device, m3_lib, "sioq_m3_trellis_moe_mixed", 0, &built, &n_built);
        p.m3_trellis_moe_dual_mixed = try add(device, m3_lib, "sioq_m3_trellis_moe_dual_mixed", 0, &built, &n_built);

        if (has_nax) {
            const lane_lib = try compileSafe(device, sources.sioq.lane);
            defer lane_lib.deinit();
            const l0_lib = try compileSafe(device, sources.sioq.native_l0);
            defer l0_lib.deinit();
            const p3_lib = try compileSafe(device, sources.sioq.int8_p3);
            defer p3_lib.deinit();
            const br_lib = try compileSafe(device, sources.sioq.bridge);
            defer br_lib.deinit();
            const kv_lib = try compileSafe(device, sources.sioq.kv_sysk);
            defer kv_lib.deinit();

            const tms = [3]u32{ 1, 2, 4 };
        inline for (rate_names, 0..) |rn, ri| {
            for (tms, 0..) |tm, ti| {
                p.ring128[ri][ti] = try add(device, lane_lib, "sioq_lane_ring128_" ++ rn, tm, &built, &n_built);
                p.open_seg[ri][ti] = try add(device, lane_lib, "sioq_lane_open_" ++ rn, tm, &built, &n_built);
            }
        }
        for (tms, 0..) |tm, i| {
            p.l0_fp8_device_r16[i] = try add(device, l0_lib, "sioq_l0_fp8_device_r16", tm, &built, &n_built);
            p.l0_fp8_reg_r64[i] = try add(device, l0_lib, "sioq_l0_fp8_reg_r64", tm, &built, &n_built);
            p.l0_mxfp4_reg_r64[i] = try add(device, l0_lib, "sioq_l0_mxfp4_reg_r64", tm, &built, &n_built);
            p.p3_uniform4_int8_striped[i] = try add(device, p3_lib, "sioq_p3_uniform4_int8_striped", tm, &built, &n_built);
        }
        p.moe_m16_indirect = try add(device, lane_lib, "sioq_lane_moe_m16_indirect", 1, &built, &n_built);
        p.moe_m16_mixed = try add(device, lane_lib, "sioq_lane_moe_m16_mixed", 1, &built, &n_built);
        p.moe_m16_dual_mixed = try add(device, lane_lib, "sioq_lane_moe_m16_dual_mixed", 1, &built, &n_built);
        p.moe_m64_mixed = try add(device, lane_lib, "sioq_lane_moe_m64_mixed", 1, &built, &n_built);
        p.moe_m64_dual_mixed = try add(device, lane_lib, "sioq_lane_moe_m64_dual_mixed", 1, &built, &n_built);
        p.probe_cb_layout = try add(device, lane_lib, "sioq_probe_cb_layout", 0, &built, &n_built);
        p.l0_mxfp4_device_r16 = try add(device, l0_lib, "sioq_l0_mxfp4_device_r16", 1, &built, &n_built);
        p.l0_mxfp4_moe_m16_indirect = try add(device, l0_lib, "sioq_l0_mxfp4_moe_m16_indirect", 1, &built, &n_built);
        p.l0_mxfp4_moe_m16_mixed = try add(device, l0_lib, "sioq_l0_mxfp4_moe_m16_mixed", 1, &built, &n_built);
        p.l0_mxfp4_vec16_up_mixed = try add(device, l0_lib, "sioq_l0_mxfp4_vec16_up_mixed", 0, &built, &n_built);
        p.l0_mxfp4_vec16_down_mixed = try add(device, l0_lib, "sioq_l0_mxfp4_vec16_down_mixed", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_64x64_mixed = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_64x64_mixed", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_64x64_mixed = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_64x64_mixed", 0, &built, &n_built);
        p.l0_build_tiles_indirect = try add(device, l0_lib, "sioq_l0_build_tiles_indirect", 0, &built, &n_built);
        p.l0_make_decode_indirect = try add(device, l0_lib, "sioq_l0_make_decode_indirect", 0, &built, &n_built);
        p.l0_make_decode_hybrid_indirect = try add(device, l0_lib, "sioq_l0_make_decode_hybrid_indirect", 0, &built, &n_built);
        p.l0_mxfp4_fused_up_nax = try add(device, l0_lib, "sioq_l0_mxfp4_fused_up_nax", 0, &built, &n_built);
        p.l0_mxfp4_fused_down_nax = try add(device, l0_lib, "sioq_l0_mxfp4_fused_down_nax", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_32x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_32x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_32x128 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_32x128", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_64x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_ten64_128t = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_ten64_128t", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_ten64_256t = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_ten64_256t", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_64x128 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_64x128", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_64x64_hreg = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_64x64_hreg", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_64x128_hreg = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_64x128_hreg", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged_64x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_staged_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_staged_64x64", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_one = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_one", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_rows = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_rows", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_one = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_one", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_rows = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_rows", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_vec16 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_vec16", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_vec16 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_vec16", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_shared_combpost_vec16 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_shared_combpost_vec16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_guard_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_guard_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r1[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r1_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r1[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r1_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r1[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r1_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r1[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r1_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r8[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r8_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r8[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r8_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r8[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r8_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r8[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r8_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r16_flat[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r16_flat_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r16_flat[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r16_flat_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r32[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r32_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_r32[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_r32_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r32[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r32_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_r32[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_r32_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_wide[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_wide_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec1_wide[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec1_wide_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_wide[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_wide_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_dec_wide[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_dec_wide_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_dec[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_dec[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_dec_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_rope_dec_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_rope_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_rope_dec_r1_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_rope_dec_r1_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_rope_dec_r8_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_rope_dec_r8_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_nax64_rope_dec_r32_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax64_rope_dec_r32_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_vec16_dec[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_vec16_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_vec16_dec[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_vec16_dec_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf32x64[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf32x64_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf32x64[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf32x64_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf64x128[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf64x128[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf64x128_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_ten_half[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_ten_half_64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_ten_half[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_ten_half_64x128_f32", 0, &built, &n_built);
        p.l0_bf16_nax_dec_f32 = try add(device, l0_lib, "sioq_l0_bf16_nax_dec_f32", 0, &built, &n_built);
        p.l0_bf16_nax_dec_r16_f32 = try add(device, l0_lib, "sioq_l0_bf16_nax_dec_r16_f32", 0, &built, &n_built);
        p.l0_bf16_nax_dec_r32_f32 = try add(device, l0_lib, "sioq_l0_bf16_nax_dec_r32_f32", 0, &built, &n_built);
        p.l0_bf16_nax_dec_strided[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_dec_strided_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_dec_strided[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_dec_strided_f32", 0, &built, &n_built);
        p.l0_bf16_nax_pf32x64[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf32x64_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf32x64[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf32x64_f32", 0, &built, &n_built);
        p.l0_bf16_nax_pf64x128[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf64x128_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf64x128[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf64x128_f32", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax16_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax16_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax32_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax32_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax64_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax64_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax64_a8_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax64_a8_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax64_a8_pipe_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax64_a8_pipe_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax64_a8_pipe_a8out = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax64_a8_pipe_a8out", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_nax64_a8_i8pv_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_nax64_a8_i8pv_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_dec_nax64_segs_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_dec_nax64_segs_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_dec_nax32_segs_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_dec_nax32_segs_bf16", 0, &built, &n_built);
        p.l0_dsv41_ix_scores_nax = try add(device, l0_lib, "sioq_dsv41_ix_scores_nax", 0, &built, &n_built);
        p.l0_dsv41_ix_scores_nax_i8 = try add(device, l0_lib, "sioq_dsv41_ix_scores_nax_i8", 0, &built, &n_built);
        p.l0_dsv41_ix_scores_nax_i8_bn64 = try add(device, l0_lib, "sioq_dsv41_ix_scores_nax_i8_bn64", 0, &built, &n_built);
        p.l0_dsv41_route_gate_plan_nax = try add(device, l0_lib, "sioq_dsv41_route_gate_plan_nax", 0, &built, &n_built);
        p.l0_dsv41_route_gate_plan_nax_r96 = try add(device, l0_lib, "sioq_dsv41_route_gate_plan_nax_r96", 0, &built, &n_built);
        p.l0_dsv41_hc_mix_nax_bf16 = try add(device, l0_lib, "sioq_dsv41_hc_mix_nax_bf16", 0, &built, &n_built);
        p.l0_dsv41_hc_mix_nax_fp16 = try add(device, l0_lib, "sioq_dsv41_hc_mix_nax_fp16", 0, &built, &n_built);
        p.dfly2_save_sel = try add(device, l0_lib, "sioq_dfly2_save_sel", 0, &built, &n_built);
        p.dfly2_save_hfn = try add(device, l0_lib, "sioq_dfly2_save_hfn", 0, &built, &n_built);
        p.dfly2_mtp_prep = try add(device, l0_lib, "sioq_dfly2_mtp_prep", 0, &built, &n_built);
        p.dfly2_embed_init = try add(device, l0_lib, "sioq_dfly2_embed_init", 0, &built, &n_built);
        p.dfly2_stage_attn = try add(device, l0_lib, "sioq_dfly2_stage_attn", 0, &built, &n_built);
        p.dfly2_hc_prep = try add(device, l0_lib, "sioq_dfly2_hc_prep", 0, &built, &n_built);
        p.dfly2_swiglu_unclamped = try add(device, l0_lib, "sioq_dfly2_swiglu_unclamped", 0, &built, &n_built);
        p.dfly2_hc_block_gated = try add(device, l0_lib, "sioq_dfly2_hc_block_gated", 0, &built, &n_built);
        p.dfly2_add3_bf16 = try add(device, l0_lib, "sioq_dfly2_add3_bf16", 0, &built, &n_built);
        p.dfly2_top512 = try add(device, l0_lib, "sioq_dfly2_top512", 0, &built, &n_built);
        p.dfly2_score_top512 = try add(device, l0_lib, "sioq_dfly2_score_top512", 0, &built, &n_built);
        p.dfly2_pick = try add(device, l0_lib, "sioq_dfly2_pick", 0, &built, &n_built);
        p.l0_fp4h_blk32_dec1_f32 = try add(device, l0_lib, "sioq_l0_fp4h_blk32_nax_dec1_f32", 0, &built, &n_built);
        p.l0_fp4h_blk32_dec1_r32_f32 = try add(device, l0_lib, "sioq_l0_fp4h_blk32_nax_dec1_r32_f32", 0, &built, &n_built);
        p.l0_fp4h_blk32_dec1_wide_f32 = try add(device, l0_lib, "sioq_l0_fp4h_blk32_nax_dec1_wide_f32", 0, &built, &n_built);
        p.l0_fp4h_vec16_dec_f32 = try add(device, l0_lib, "sioq_l0_fp4h_vec16_dec_f32", 0, &built, &n_built);
        p.l0_i8h_vec16_dec_f32 = try add(device, l0_lib, "sioq_l0_i8h_vec16_dec_f32", 0, &built, &n_built);
        p.l0_i8h_nax_dec_f32 = try add(device, l0_lib, "sioq_l0_i8h_nax_dec_f32", 0, &built, &n_built);
        p.l0_i8h_nax_dec_r32_f32 = try add(device, l0_lib, "sioq_l0_i8h_nax_dec_r32_f32", 0, &built, &n_built);
        p.topk512_chunk = try add(device, l0_lib, "sioq_topk512_chunk", 0, &built, &n_built);
        p.topk512_merge = try add(device, l0_lib, "sioq_topk512_merge", 0, &built, &n_built);
        p.route_hist_accum = try add(device, l0_lib, "sioq_route_hist_accum", 0, &built, &n_built);
        p.l0_fp8_swiglu_dec_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_dec_r1_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_dec_r1_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_dec_r8_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_dec_r8_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_dec_r16_flat_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_dec_r16_flat_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_dec_r32_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_dec_r32_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_vec16_dec_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_vec16_dec_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_pf32x64_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_pf32x64_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_pf64x64_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_pf64x64_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_pf_hw128_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_pf_hw128_bf16", 0, &built, &n_built);
        p.l0_fp8_swiglu_pf_ten_half_64x64_bf16 = try add(device, l0_lib, "sioq_l0_fp8_swiglu_pf_ten_half_64x64_bf16", 0, &built, &n_built);
        p.l0_a8_quant_bf16 = try add(device, l0_lib, "sioq_l0_a8_quant_bf16", 0, &built, &n_built);
        p.l0_fp8_to_i8_convert = try add(device, l0_lib, "sioq_l0_fp8_to_i8_convert", 0, &built, &n_built);
        p.l0_fp8_a8_pf64x128[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf64x128[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf64x128_f32", 0, &built, &n_built);
        p.l0_fp8_a8_pf128x128[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf128x128_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf128x128[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf128x128_f32", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten64[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten64[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_64x128_f32", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten_64x64[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_64x64_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten_64x64[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_64x64_f32", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten_64x128_a8out = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_64x128_a8out", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten128[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_128x128_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf_ten128[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_ten_128x128_f32", 0, &built, &n_built);
        p.l0_fp8_a8_pf_staged128[0] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_staged128_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_pf_staged128[1] = try add(device, l0_lib, "sioq_l0_fp8_a8_pf_staged128_f32", 0, &built, &n_built);
        p.l0_fp8_a8_swiglu_pf64x64_bf16 = try add(device, l0_lib, "sioq_l0_fp8_a8_swiglu_pf64x64_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_swiglu_pf_ten64_bf16 = try add(device, l0_lib, "sioq_l0_fp8_a8_swiglu_pf_ten64_bf16", 0, &built, &n_built);
        p.l0_fp8_a8_swiglu_pf_ten64_a8out = try add(device, l0_lib, "sioq_l0_fp8_a8_swiglu_pf_ten64_a8out", 0, &built, &n_built);
        p.l0_mxfp4_a8_pf_up_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_a8_pf_up_64x64", 0, &built, &n_built);
        p.l0_mxfp4_a8_pf_down_64x128 = try add(device, l0_lib, "sioq_l0_mxfp4_a8_pf_down_64x128", 0, &built, &n_built);
        p.l0_mxfp4_a8_pf_up_staged_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_a8_pf_up_staged_64x64", 0, &built, &n_built);
        p.l0_mxfp4_a8_pf_down_staged_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_a8_pf_down_staged_64x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged16_64x32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged16_64x32", 0, &built, &n_built);
        p.l0_gather_x_half = try add(device, l0_lib, "sioq_l0_gather_x_half", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_gathered_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_gathered_64x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_staged_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_staged_128x64", 0, &built, &n_built);
        p.l0_gather_x_bf16 = try add(device, l0_lib, "sioq_l0_gather_x_bf16", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_staged256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_staged256_128x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_gathered256_64x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_gathered256_64x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_gathered256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_gathered256_128x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_w1_silu_staged256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_w1_silu_staged256_128x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_w3_mul_staged256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_w3_mul_staged256_128x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_64x64_256t = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_64x64_256t", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_staged256_128x64[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_staged256_128x64_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_staged256_128x64[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_staged256_128x64_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_128x128[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_128x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_128x128[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_128x128_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_bf16ten_64x128[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_bf16ten_64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_bf16ten_64x128[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_bf16ten_64x128_f32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_bf16ten_128x128[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_bf16ten_128x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_bf16ten_128x128[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_bf16ten_128x128_f32", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_otf256_64x64_db = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_otf256_64x64_db", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_otf256_64x64_pad = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_otf256_64x64_pad", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_otf256_64x64_half = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_otf256_64x64_half", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_128x64_256t = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_128x64_256t", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_64x128_256t = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_64x128_256t", 0, &built, &n_built);
        p.l0_build_hybrid_pf_tiles = try add(device, l0_lib, "sioq_l0_build_hybrid_pf_tiles", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_w1_silu_otf256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_w1_silu_otf256_128x64", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_w3_mul_otf256_128x64 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_w3_mul_otf256_128x64", 0, &built, &n_built);
        p.dfly2_qkv_norm_rope = try add(device, l0_lib, "sioq_dfly2_qkv_norm_rope", 0, &built, &n_built);
        p.dfly2_hc_guq_swiglu_qnorm = try add(device, l0_lib, "sioq_dfly2_hc_guq_swiglu_qnorm", 0, &built, &n_built);
        p.dfly2_kv_norm_rope_bgate = try add(device, l0_lib, "sioq_dfly2_kv_norm_rope_bgate", 0, &built, &n_built);
        p.cert_head_xnorm = try add(device, l0_lib, "sioq_cert_head_xnorm", 0, &built, &n_built);
        p.cert_head_shortlist128 = try add(device, l0_lib, "sioq_cert_head_shortlist128", 0, &built, &n_built);
        p.cert_head_refine_bf16 = try add(device, l0_lib, "sioq_cert_head_refine_bf16", 0, &built, &n_built);
        p.cert_head_decide = try add(device, l0_lib, "sioq_cert_head_decide", 0, &built, &n_built);
        p.l0_fp8_blk32_dequant_bf16 = try add(device, l0_lib, "sioq_l0_fp8_blk32_dequant_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_128x64[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_128x64_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_128x64[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_128x64_f32", 0, &built, &n_built);
        p.l0_bf16_nax_pf_ten_128x128[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_ten_128x128_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_ten_128x128[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_ten_128x128_f32", 0, &built, &n_built);
        p.l0_bf16_nax_pf_ten_64x128[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_ten_64x128_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_ten_64x128[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_ten_64x128_f32", 0, &built, &n_built);
        p.l0_bf16_swiglu_pf_ten_128x64_bf16 = try add(device, l0_lib, "sioq_l0_bf16_swiglu_pf_ten_128x64_bf16", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged256_pair_128x32_plain = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged256_pair_128x32_plain", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged256_pair_128x32_swz32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged256_pair_128x32_swz32", 0, &built, &n_built);
        p.l0_mxfp4_pf_down_staged256_128x64_swz32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_down_staged256_128x64_swz32", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_flash128_h32_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_flash128_h32_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_pre_flash128_h64_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_pre_flash128_h64_bf16", 0, &built, &n_built);
        p.l0_dsv41_attn_dec_flash128_segs_h32_bf16 = try add(device, l0_lib, "sioq_dsv41_attn_dec_flash128_segs_h32_bf16", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_staged256_rfuse_64x64_swz32 = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_staged256_rfuse_64x64_swz32", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_db30k_64x128 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_db30k_64x128_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_db30k_128x64 = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_db30k_128x64_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_xstg_128x64[0] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_xstg_128x64_bf16", 0, &built, &n_built);
        p.l0_fp8_blk32_pf_hw_xstg_128x64[1] = try add(device, l0_lib, "sioq_l0_fp8_blk32_nax_pf_hw_xstg_128x64_f32", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_nax16_64 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_nax16_64", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_nax16_128 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_nax16_128", 0, &built, &n_built);
        p.l0_dsv41_fused_hcmix_prenorm = try add(device, l0_lib, "sioq_dsv41_fused_hcmix_prenorm_bf16", 0, &built, &n_built);
        p.l0_dsv41_fused_hcmix_postnorm = try add(device, l0_lib, "sioq_dsv41_fused_hcmix_postnorm_bf16", 0, &built, &n_built);
        p.l0_dsv41_fused_combpost_hcmix = try add(device, l0_lib, "sioq_dsv41_fused_combpost_hcmix_bf16", 0, &built, &n_built);
        p.l0_dsv41_topk_cand_extract = try add(device, l0_lib, "sioq_dsv41_topk_cand_extract", 0, &built, &n_built);
        p.l0_bf16_nax_pf_stg_128x128[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_stg_128x128_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_stg_128x128[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_stg_128x128_f32", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_nax16x128 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_nax16x128", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_nax16x128 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_nax16x128", 0, &built, &n_built);
        p.l0_mxfp4_dec_up_vec16_w13i = try add(device, l0_lib, "sioq_l0_mxfp4_dec_up_vec16_w13i", 0, &built, &n_built);
        p.l0_mxfp4_pf_up_rfuse128_w13i = try add(device, l0_lib, "sioq_l0_mxfp4_pf_up_rfuse128_w13i", 0, &built, &n_built);
        p.l0_mxfp4_dec_down_shared_combpost_r6_vec16 = try add(device, l0_lib, "sioq_l0_mxfp4_dec_down_shared_combpost_r6_vec16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_12k_64x128[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_12k_64x128_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_12k_64x128[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_12k_64x128_f32", 0, &built, &n_built);
        p.l0_bf16_nax_pf_xstg_128x64[0] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_xstg_128x64_bf16", 0, &built, &n_built);
        p.l0_bf16_nax_pf_xstg_128x64[1] = try add(device, l0_lib, "sioq_l0_bf16_nax_pf_xstg_128x64_f32", 0, &built, &n_built);

        p.bf16_rot_to_half = try add(device, br_lib, "sioq_bf16_rot_to_half", 0, &built, &n_built);
        p.f32_unrot_to_bf16 = try add(device, br_lib, "sioq_f32_unrot_to_bf16", 0, &built, &n_built);
        p.f32_unrot_to_bf16_mixed = try add(device, br_lib, "sioq_f32_unrot_to_bf16_mixed", 0, &built, &n_built);
        p.rot_swiglu_rot_half = try add(device, br_lib, "sioq_rot_swiglu_rot_half", 0, &built, &n_built);
        p.rot_swiglu_rot_half_mixed = try add(device, br_lib, "sioq_rot_swiglu_rot_half_mixed", 0, &built, &n_built);
        p.plan_to_jobs = try add(device, br_lib, "sioq_dsv41_plan_to_jobs", 0, &built, &n_built);
        p.plan_to_jobs_mixed = try add(device, br_lib, "sioq_dsv41_plan_to_jobs_mixed", 0, &built, &n_built);

        p.attn_sysk_stage1 = try add(device, kv_lib, "sioq_attn_sysk_stage1", 0, &built, &n_built);
        p.attn_sysk_stage2 = try add(device, kv_lib, "sioq_attn_sysk_stage2_merge", 0, &built, &n_built);
        p.attn_k8v16_decode = try add(device, kv_lib, "sioq_attn_k8v16_decode", 0, &built, &n_built);
        p.attn_k4v8_decode = try add(device, kv_lib, "sioq_attn_k4v8_decode", 0, &built, &n_built);
        p.attn_fp16_decode = try add(device, kv_lib, "sioq_attn_fp16_decode", 0, &built, &n_built);
        } else {
            std.log.info("dsv41 sioq: Metal 3.2 non-NAX path active (vec16 decode + fused Wave-3 + sgm32x64 prefill + SIOQ-256G trellis/FWHT)", .{});
        }

        const priv = mtl.ResourceOptions.private;
        const nax_sz = struct {
            fn f(en: bool, bytes: usize) usize {
                return if (en) bytes else 256;
            }
        }.f;
        p.x_half_buf = try device.buffer(@as(usize, max_moe_rows) * max_hidden * 2, priv);
        errdefer p.x_half_buf.deinit();
        p.gate_f32_buf = try device.buffer(@as(usize, max_moe_slots) * max_inter * 4, priv);
        errdefer p.gate_f32_buf.deinit();
        p.up_f32_buf = try device.buffer(@as(usize, max_moe_slots) * max_inter * 4, priv);
        errdefer p.up_f32_buf.deinit();
        p.act_half_buf = try device.buffer(@as(usize, max_moe_slots) * max_inter * 2, priv);
        errdefer p.act_half_buf.deinit();
        p.y_f32_buf = try device.buffer(@as(usize, max_moe_slots) * max_hidden * 4, priv);
        errdefer p.y_f32_buf.deinit();
        p.jobs_buf = try device.buffer(@as(usize, 1024) * @sizeOf(MoeJob), priv);
        errdefer p.jobs_buf.deinit();
        p.grouped_rows_buf = try device.buffer(@as(usize, max_moe_slots) * 4, priv);
        errdefer p.grouped_rows_buf.deinit();
        p.grouped_wts_ones_buf = try device.buffer(@as(usize, max_moe_slots) * 4, priv);
        errdefer p.grouped_wts_ones_buf.deinit();
        p.grouped_wts_route_buf = try device.buffer(@as(usize, max_moe_slots) * 4, priv);
        errdefer p.grouped_wts_route_buf.deinit();
        p.slot_is_rot_buf = try device.buffer(@as(usize, max_moe_slots) * 4, priv);
        errdefer p.slot_is_rot_buf.deinit();
        p.indirect_buf = try device.buffer(96, priv);
        errdefer p.indirect_buf.deinit();
        p.small_slots_buf = try device.buffer(@as(usize, max_moe_slots) * 12, priv);
        errdefer p.small_slots_buf.deinit();
        // Sized to worst-case max_moe_slots + 1 (tile_r=1 / force_nax_all up to max_moe_rows=1792, topk=8);
        // decode R <= 96 typically uses <= 408 tiles.
        p.dec_tiles_buf = try device.buffer(@as(usize, max_moe_slots + 1) * 16, priv);
        errdefer p.dec_tiles_buf.deinit();
        p.topk_cand_buf = try device.buffer(nax_sz(has_nax, 384 * 16 * 512 * 8), priv);
        errdefer p.topk_cand_buf.deinit();
        p.route_hist_buf = if (std.c.getenv("TF_DSV41_ROUTE_HIST") != null) blk_rh: {
            const rh = try device.buffer(40 * 384 * 4, mtl.ResourceOptions.shared);
            @memset(rh.contents()[0 .. 40 * 384 * 4], 0);
            break :blk_rh rh;
        } else null;
        errdefer if (p.route_hist_buf) |rh| rh.deinit();
        p.dummy_buf = try device.buffer(256, priv);
        errdefer p.dummy_buf.deinit();
        const zs_bytes = @as(usize, max_moe_rows) * max_hidden * 2;
        p.zero_sout_buf = try device.buffer(zs_bytes, mtl.ResourceOptions.shared);
        errdefer p.zero_sout_buf.deinit();
        @memset(p.zero_sout_buf.contents()[0..zs_bytes], 0);
        p.cert_ub_buf = try device.buffer(nax_sz(has_nax, @as(usize, max_cert_rows) * max_cert_vocab * 4), priv);
        errdefer p.cert_ub_buf.deinit();
        p.cert_scratch_buf = try device.buffer(524288, mtl.ResourceOptions.shared);
        errdefer p.cert_scratch_buf.deinit();
        @memset(p.cert_scratch_buf.contents()[0..524288], 0);
        p.sample_cand_buf = try device.buffer(sample_cand_buf_bytes, mtl.ResourceOptions.shared);
        errdefer p.sample_cand_buf.deinit();
        @memset(p.sample_cand_buf.contents()[0..sample_cand_buf_bytes], 0);
        p.fp8_bf16_buf = try device.buffer(nax_sz(has_nax, fp8_bf16_mirror_bytes), priv);
        errdefer p.fp8_bf16_buf.deinit();
        p.use_vec16_moe = if (std.c.getenv("TF_DSV41_VEC16_MOE")) |v| v[0] != '0' else true;
        p.use_vec16_fp8 = if (std.c.getenv("TF_DSV41_VEC16_FP8")) |v| v[0] != '0' else false;
        p.use_swiglu_vec16 = if (std.c.getenv("TF_DSV41_SWIGLU_VEC16")) |v| v[0] != '0' else false;
        p.moe_nax_min = blk: {
            if (std.c.getenv("TF_DSV41_MOE_NAX_MIN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk v else |_| {}
            }
            // R56.3 / R71 empirical M5 Ultra truth: vec16 single-wave wins at R=1..16 (57.77 vs 63.93 ms);
            // hybrid NAX with fused RouteNaxR96 (ht=5, 0 extra barriers) wins massively at R >= 17 (146.13 -> 98.31 ms @ R=64!).
            break :blk 17;
        };
        p.moe_hybrid_thresh = blk_ht: {
            if (std.c.getenv("TF_DSV41_MOE_HYBRID_THRESH")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_ht v else |_| {}
            }
            // R71.1: Promote every expert with cnt >= 5 to single-pass M5 NAX (proven global optimum on M5 Ultra: decode 64 rows 169.4 -> 114.7 ms!).
            break :blk_ht 5;
        };
        p.attn_dec_nax_min = blk_adn: {
            if (std.c.getenv("TF_DSV41_ATTN_DEC_NAX_MIN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_adn v else |_| {}
            }
            // R71.2: Use one-pass M5 NAX sparse MLA decode at R >= 16 (nax32 for R < 40, nax64 for R >= 40; 0 disables).
            break :blk_adn 16;
        };
        p.use_attn_nax64 = if (std.c.getenv("TF_DSV41_ATTN_NAX64")) |v| v[0] != '0' else true;
        p.prefill_a8 = blk: {
            if (std.c.getenv("TF_DSV41_PREFILL_MODE")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                break :blk std.mem.eql(u8, s, "a8") or std.mem.eql(u8, s, "int8");
            }
            break :blk false;
        };
        p.prefill_a8_moe = blk_a8m: {
            if (std.c.getenv("TF_DSV41_A8_MOE")) |v| {
                if (v[0] == '0') break :blk_a8m .off;
                if (v[0] == '1') break :blk_a8m .on;
                if (v[0] == 'a') break :blk_a8m .auto;
            }
            // Empirical M5 Ultra truth (R29): exact device fp4 MoE at PF_PASS_SIZE=16384 beats A8 MoE by +150-200 tok/s with 0 MoE error!
            break :blk_a8m .off;
        };
        // R45: Inside opt-in `TF_DSV41_PREFILL_MODE=a8`, `a8_attn` (`int8 Q*K^T` NAX64 MLA) lifts 17K/33K prefill
        // from 3,533/3,685 -> 3,729/3,886 tok/s (+5.5%, +11.6% over exact) with 0/44 top-1 flips (KL=0.0054, same SHA).
        p.prefill_a8_attn = if (std.c.getenv("TF_DSV41_A8_ATTN")) |v| v[0] != '0' else true;
        p.use_pf_moe_hreg = if (std.c.getenv("TF_DSV41_PF_MOE_HREG")) |v| v[0] != '0' else false;
        p.use_pf_moe_staged = if (std.c.getenv("TF_DSV41_PF_MOE_STAGED")) |v| v[0] != '0' else true;
        // R40.1: opt-in staged gate+up (27 KiB TG-SRAM; device-FP4 zero-barrier pf_up_64x64 stays faster at 66.4 vs 63.9 TF)
        p.use_pf_moe_up_staged = if (std.c.getenv("TF_DSV41_PF_MOE_UP_STAGED")) |v| v[0] != '0' else false;
        // R45.2: opt-in 16.0 KiB 2-TG/core exact staged gate+up (64x32x64, 128t)
        p.use_pf_moe_up_staged16 = if (std.c.getenv("TF_DSV41_PF_MOE_UP_STAGED16")) |v| v[0] != '0' else false;
        // R45.1: staged TG-SRAM 16x32x64 INT8 A8 MXFP4 MoE (default on when A8_MOE is enabled)
        p.use_a8_moe_staged = if (std.c.getenv("TF_DSV41_A8_MOE_STAGED")) |v| v[0] != '0' else true;
        // R45.3: Gather-X + 18 KiB 1-barrier exact staged up + BM=128 staged down (opt-in until verified faster)
        p.use_pf_moe_gathered_up = if (std.c.getenv("TF_DSV41_PF_MOE_GATHERED_UP")) |v| v[0] != '0' else false;
        p.use_pf_moe_down128 = if (std.c.getenv("TF_DSV41_PF_MOE_DOWN128")) |v| v[0] != '0' else false;
        // R47.1: 256-thread high-AI staged MXFP4 prefill MoE (WM=4 x WN=2, 18 KiB TG-SRAM, zero spill).
        // Default `.down_only`: `pf_down_staged256_128x64` (84.9 TF, 0.000e0 rel_l2, -101ms @ 17K / -181ms @ 33K exact!).
        p.pf_moe_256 = blk_pf256: {
            if (std.c.getenv("TF_DSV41_PF_MOE_256")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_pf256 .off;
                if (std.mem.eql(u8, s, "down") or std.mem.eql(u8, s, "down_only") or std.mem.eql(u8, s, "1")) break :blk_pf256 .down_only;
                if (std.mem.eql(u8, s, "up256")) break :blk_pf256 .up256_down;
                if (std.mem.eql(u8, s, "up64")) break :blk_pf256 .up64;
                if (std.mem.eql(u8, s, "up128")) break :blk_pf256 .up128;
                if (std.mem.eql(u8, s, "split128")) break :blk_pf256 .split128;
                if (std.mem.eql(u8, s, "otf64db")) break :blk_pf256 .otf64_db;
                if (std.mem.eql(u8, s, "otf64pad")) break :blk_pf256 .otf64_pad;
                if (std.mem.eql(u8, s, "otf64half")) break :blk_pf256 .otf64_half;
                if (std.mem.eql(u8, s, "up128_256t")) break :blk_pf256 .up128_256t;
                if (std.mem.eql(u8, s, "hybrid")) break :blk_pf256 .hybrid;
                if (std.mem.eql(u8, s, "up64x128")) break :blk_pf256 .up64x128;
                if (std.mem.eql(u8, s, "otf128")) break :blk_pf256 .otf128_split;
                if (std.mem.eql(u8, s, "pair128")) break :blk_pf256 .pair128;
                if (std.mem.eql(u8, s, "pair128_swz32")) break :blk_pf256 .pair128_swz32;
                if (std.mem.eql(u8, s, "rfuse128")) break :blk_pf256 .rfuse128;
                if (std.mem.eql(u8, s, "rfuse128_lpt")) break :blk_pf256 .rfuse128_lpt;
                if (std.mem.eql(u8, s, "rfuse128x64")) break :blk_pf256 .rfuse128x64;
                if (std.mem.eql(u8, s, "rfuse64")) break :blk_pf256 .rfuse64;
                if (std.mem.eql(u8, s, "rfuse64_lpt")) break :blk_pf256 .rfuse64_lpt;
            }
            // R78.1a: Register-fused paired gate+up (`rfuse128`, 8x1 SGs, zero SwiGLU TG spill/barrier: 87.6 TF vs 85.3 TF pair128, 114.9 dB exact!)
            break :blk_pf256 .rfuse128;
        };
        p.pf_fp8_mode = blk_pffp8: {
            if (std.c.getenv("TF_DSV41_PF_FP8_256")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_pffp8 .off;
                if (std.mem.eql(u8, s, "staged") or std.mem.eql(u8, s, "1")) break :blk_pffp8 .staged256;
                if (std.mem.eql(u8, s, "hw128")) break :blk_pffp8 .hw128;
                if (std.mem.eql(u8, s, "hw128x64")) break :blk_pffp8 .hw128x64;
                if (std.mem.eql(u8, s, "hw_xstg")) break :blk_pffp8 .hw_xstg_128x64;
                if (std.mem.eql(u8, s, "bf64")) break :blk_pffp8 .bf16ten64;
                if (std.mem.eql(u8, s, "bf128")) break :blk_pffp8 .bf16ten128;
                if (std.mem.eql(u8, s, "ten_half")) break :blk_pffp8 .ten_half;
                if (std.mem.eql(u8, s, "bf16_mirror") or std.mem.eql(u8, s, "mirror")) break :blk_pffp8 .bf16_mirror;
                if (std.mem.eql(u8, s, "bf16_mirror_stg") or std.mem.eql(u8, s, "mirror_stg")) break :blk_pffp8 .bf16_mirror_stg;
                if (std.mem.eql(u8, s, "bf16_mirror_12k") or std.mem.eql(u8, s, "mirror_12k")) break :blk_pffp8 .bf16_mirror_12k;
                if (std.mem.eql(u8, s, "bf16_mirror_xstg") or std.mem.eql(u8, s, "mirror_xstg")) break :blk_pffp8 .bf16_mirror_xstg;
                if (std.mem.eql(u8, s, "db30k_64x128")) break :blk_pffp8 .db30k_64x128;
                if (std.mem.eql(u8, s, "db30k_128x64")) break :blk_pffp8 .db30k_128x64;
                if (std.mem.eql(u8, s, "db30k_auto")) break :blk_pffp8 .db30k_auto;
            }
            break :blk_pffp8 .off;
        };
        p.a8_pf_mode = blk_a8pf: {
            if (std.c.getenv("TF_DSV41_A8_PF_MODE")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_a8pf .off;
                if (std.mem.eql(u8, s, "pf128")) break :blk_a8pf .pf128;
                if (std.mem.eql(u8, s, "ten64")) break :blk_a8pf .ten64;
                if (std.mem.eql(u8, s, "ten128")) break :blk_a8pf .ten128;
                if (std.mem.eql(u8, s, "staged128")) break :blk_a8pf .staged128;
            }
            break :blk_a8pf .off;
        };
        p.use_pf_auto_hw128 = if (std.c.getenv("TF_DSV41_EXACT_AUTO_HW128")) |v| v[0] != '0' else true;
        p.use_a8_auto_ten = if (std.c.getenv("TF_DSV41_A8_AUTO_TEN")) |v| v[0] != '0' else true;
        p.use_a8_ten64x64 = if (std.c.getenv("TF_DSV41_A8_TEN64X64")) |v| v[0] != '0' else true;
        p.use_a8_fused_out = if (std.c.getenv("TF_DSV41_A8_FUSED_OUT")) |v| v[0] != '0' else true;
        // R60.2a: SwiGLU->A8 fused epilogue adds reg pressure on 64-float cur_g/u (1902 vs 1799us unfused -> keep opt-in)
        p.use_a8_swiglu_fused_out = if (std.c.getenv("TF_DSV41_A8_SWIGLU_FUSED_OUT")) |v| v[0] != '0' else false;
        p.use_a8_swiglu_ten64 = if (std.c.getenv("TF_DSV41_A8_SWIGLU_TEN64")) |v| v[0] != '0' else true;
        p.use_fp8_swiglu_hw128 = if (std.c.getenv("TF_DSV41_FP8_SWIGLU_HW128")) |v| v[0] != '0' else false;
        p.use_fp8_swiglu_ten_half = if (std.c.getenv("TF_DSV41_FP8_SWIGLU_TEN_HALF")) |v| v[0] != '0' else false;
        p.pf_moe_up_ten = blk_upt: {
            if (std.c.getenv("TF_DSV41_PF_MOE_UP_TEN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "128")) break :blk_upt .ten128;
                if (std.mem.eql(u8, s, "256") or std.mem.eql(u8, s, "1")) break :blk_upt .ten256;
            }
            break :blk_upt .off;
        };
        p.hc_nax_mode = blk_hcn: {
            if (std.c.getenv("TF_DSV41_HC_NAX")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_hcn .off;
                if (std.mem.eql(u8, s, "bf16")) break :blk_hcn .bf16;
                if (std.mem.eql(u8, s, "fp16") or std.mem.eql(u8, s, "1")) break :blk_hcn .fp16;
            }
            break :blk_hcn .off;
        };
        p.use_ix_nax = if (std.c.getenv("TF_DSV41_IX_NAX")) |v| v[0] != '0' else true;
        // R54.3: 0-ULP bit-exact `int8 x int8 -> int32` FP4 Indexer Scores (1.11x faster, 5.0 KiB SRAM!)
        p.use_ix_i8 = if (std.c.getenv("TF_DSV41_IX_I8")) |v| v[0] != '0' else true;
        p.use_ix_bn64 = if (std.c.getenv("TF_DSV41_IX_BN64")) |v| v[0] != '0' else false;
        // R56.2: M5 NAX 16x32x32 single-launch Gate+Route+Plan for Class B / HYBRID_NAX (`R<=16`, 0-ULP R=1..16 invariant!)
        p.use_route_nax = if (std.c.getenv("TF_DSV41_ROUTE_NAX")) |v| v[0] != '0' else true;
        // R54.1: Software-pipelined `exp2` K=32 A8 NAX64 MLA (1.11x faster, >88 dB vs a8!)
        p.use_attn_a8_pipe = if (std.c.getenv("TF_DSV41_ATTN_A8_PIPE")) |v| v[0] != '0' else true;
        // R54.2: Full INT8 Q*K^T + INT8 P*V 24.25 KiB 3-barrier pipelined NAX64 MLA (opt-in pending live SHA/KL)
        p.use_attn_a8_i8pv = if (std.c.getenv("TF_DSV41_ATTN_A8_I8PV")) |v| v[0] != '0' else false;
        p.use_fused_down_comb = if (std.c.getenv("TF_DSV41_FUSED_DOWN_COMB")) |v| v[0] != '0' else false;
        p.dec_nax_proj = if (std.c.getenv("TF_DSV41_DEC_NAX_PROJ")) |v| v[0] != '0' else false;
        p.dec_nax_min = blk_dnm: {
            if (std.c.getenv("TF_DSV41_DEC_NAX_MIN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_dnm v else |_| {}
            }
            if (p.dec_nax_proj) break :blk_dnm 1;
            if (std.c.getenv("TF_DSV41_DEC_HYBRID_NAX")) |v| {
                if (v[0] != '0') break :blk_dnm 5;
            }
            break :blk_dnm 0;
        };
        p.dec_nax_min_n = blk_dnmn: {
            if (std.c.getenv("TF_DSV41_DEC_NAX_MIN_N")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_dnmn v else |_| {}
            }
            // R56.1: DSV41 q_lora_rank=1280 (wq_a) and head_dim=512 (wkv); enabling min_n=512 moves BOTH onto M5 NAX
            // (eliminates 2.45ms fp8_tile_r16_c8 + fp8_wb_r16 at R=16 on Class B & HYBRID_NAX; 56 concurrent TGs hide R=1)!
            break :blk_dnmn 512;
        };
        p.use_nax64_dec = if (std.c.getenv("TF_DSV41_NAX64_DEC")) |v| v[0] != '0' else true;
        p.use_nax_r1_fast = if (std.c.getenv("TF_DSV41_NAX_R1_FAST")) |v| v[0] != '0' else true;
        p.use_nax_r8_fast = if (std.c.getenv("TF_DSV41_NAX_R8_FAST")) |v| v[0] != '0' else true;
        p.use_nax_r16_flat = if (std.c.getenv("TF_DSV41_NAX_R16_FLAT")) |v| v[0] != '0' else true;
        p.use_nax_r32_fast = if (std.c.getenv("TF_DSV41_NAX_R32_FAST")) |v| v[0] != '0' else true;
        p.nax_r32_max = blk_r32m: {
            if (std.c.getenv("TF_DSV41_NAX_R32_MAX")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_r32m v else |_| {}
            }
            // R67.1-5 / R79.1: r32_z stays 1.1-1.7x faster than dec_wide on L2-fitting FP8 & FP4H up to R=384;
            // only 1.32 GiB BF16 lm_head overflows SLC (handled directly by R75.1 pf_ten_128x128_f32!).
            break :blk_r32m 384;
        };
        p.use_head_fast = if (std.c.getenv("TF_DSV41_HEAD_FAST")) |v| v[0] != '0' else true;
        // R59.2: DSpark FP4H head NAX cutoff (branch-free dec1 wins at R>=3: 467 vs 479us @ R=3, 474 vs 789us @ R=5!)
        p.fp4h_nax_min = blk_fp4m: {
            if (std.c.getenv("TF_DSV41_FP4H_NAX_MIN")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_fp4m v else |_| {}
            }
            break :blk_fp4m 3;
        };
        p.use_woa_nsg4 = if (std.c.getenv("TF_DSV41_WOA_NSG4")) |v| v[0] != '0' else true;
        p.use_fast_mixed = if (std.c.getenv("TF_DSV41_FAST_MIXED")) |v| v[0] != '0' else true;
        p.i8h_vec16_max = blk_i8m: {
            if (std.c.getenv("TF_DSV41_I8H_VEC16_MAX")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| break :blk_i8m v else |_| {}
            }
            // R33.3: l0_i8h_nax_dec_f32 reads 703 MiB once in ~0.86ms for R=1..16 vs vec16's 1.49ms at R=4..6!
            break :blk_i8m 2;
        };
        p.use_bf16_swiglu_mirror = if (std.c.getenv("TF_DSV41_PF_BF16_SWIGLU")) |v| v[0] != '0' else (p.pf_fp8_mode == .bf16_mirror);
        p.attn_flash128 = blk_f128: {
            if (std.c.getenv("TF_DSV41_ATTN_FLASH128")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_f128 .off;
                if (std.mem.eql(u8, s, "h32") or std.mem.eql(u8, s, "32")) break :blk_f128 .h32;
                if (std.mem.eql(u8, s, "h64") or std.mem.eql(u8, s, "64") or std.mem.eql(u8, s, "1")) break :blk_f128 .h64;
            }
            break :blk_f128 .h32;
        };
        p.use_dec_moe_nax16 = if (std.c.getenv("TF_DSV41_DEC_MOE_NAX16")) |v| v[0] != '0' else false;
        p.use_pf_auto_woa_xstg = if (std.c.getenv("TF_DSV41_EXACT_AUTO_WOA_XSTG")) |v| v[0] != '0' else true;
        p.use_pf_auto_small_n_xstg = if (std.c.getenv("TF_DSV41_EXACT_AUTO_SMALLN_XSTG")) |v| v[0] != '0' else false;
        p.use_fused_hc_norm = if (std.c.getenv("TF_DSV41_FUSED_HC_NORM")) |v| v[0] != '0' else true;
        p.use_fused_combpost_hc = if (std.c.getenv("TF_DSV41_FUSED_COMBPOST_HC")) |v| v[0] != '0' else false;
        p.use_pf_concurrent_moe = if (std.c.getenv("TF_DSV41_PF_CONCURRENT_MOE")) |v| v[0] != '0' else false;
        p.use_gpu_topk_sample = if (std.c.getenv("TF_DSV41_GPU_TOPK_SAMPLE")) |v| v[0] != '0' else true;
        p.use_dec_moe_nax16x128 = if (std.c.getenv("TF_DSV41_DEC_MOE_NAX16X128")) |v| v[0] != '0' else true;
        p.use_dec_moe_lpt = if (std.c.getenv("TF_DSV41_DEC_MOE_LPT")) |v| v[0] != '0' else false;
        p.use_fused_down_comb_r6 = if (std.c.getenv("TF_DSV41_FUSED_DOWN_COMB_R6")) |v| v[0] != '0' else false;
        p.use_pf_auto_wqawob_xstg = if (std.c.getenv("TF_DSV41_EXACT_AUTO_WQAWOB_XSTG")) |v| v[0] != '0' else false;
        p.pf_router_fast = blk_prf: {
            if (std.c.getenv("TF_DSV41_PF_ROUTER_FAST")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) break :blk_prf .off;
                if (std.mem.eql(u8, s, "12k") or std.mem.eql(u8, s, "1")) break :blk_prf .sram12k;
                if (std.mem.eql(u8, s, "xstg")) break :blk_prf .xstg;
            }
            break :blk_prf .off;
        };
        if (!has_nax) {
            // Force all M5-NAX-only paths off on M1/M2/M3/M4 Metal 3.2 GPUs,
            // while enabling pure Metal 3.2 fused Wave-3 (`R=1..6`) & fast mixed-bank SIOQ-256G!
            p.dec_nax_proj = false;
            p.dec_nax_min = 0;
            p.use_route_nax = false;
            p.use_ix_nax = false;
            p.hc_nax_mode = .off;
            p.use_fused_hc_norm = false;
            p.use_fused_combpost_hc = false;
            p.use_pf_concurrent_moe = false;
            p.prefill_a8 = false;
            p.use_fused_down_comb = if (std.c.getenv("TF_DSV41_FUSED_DOWN_COMB")) |v| v[0] != '0' else true;
            p.use_fused_down_comb_r6 = if (std.c.getenv("TF_DSV41_FUSED_DOWN_COMB_R6")) |v| v[0] != '0' else true;
            p.use_fast_mixed = true;
            p.use_dec_moe_nax16 = false;
            p.use_dec_moe_nax16x128 = false;
            p.attn_dec_nax_min = 0;
            p.fp4h_nax_min = std.math.maxInt(u32);
            p.i8h_vec16_max = std.math.maxInt(u32);
            if (std.c.getenv("TF_DSV41_MOE_HYBRID_THRESH") == null) p.moe_hybrid_thresh = 9;
        }
        return p;
    }

    pub fn deinit(self: *Pipelines) void {
        self.m3_make_decode_indirect.deinit();
        self.m3_make_pf_tiles.deinit();
        self.m3_make_hybrid_indirect.deinit();
        self.m3_mxfp4_dec_up_vec16.deinit();
        self.m3_mxfp4_dec_down_vec16.deinit();
        self.m3_mxfp4_dec_down_shared_combpost_vec16.deinit();
        self.m3_mxfp4_dec_down_shared_combpost_r6_vec16.deinit();
        self.m3_mxfp4_pf_up_sgm32x64.deinit();
        self.m3_mxfp4_pf_down_sgm32x64.deinit();
        self.m3_i8h_vec16_dec_f32.deinit();
        self.m3_fp4h_vec16_dec_f32.deinit();
        self.m3_topk_cand_extract.deinit();
        self.m3_route_hist_accum.deinit();
        self.m3_bf16_rot_to_half.deinit();
        self.m3_f32_unrot_to_bf16.deinit();
        self.m3_rot_swiglu_rot_half.deinit();
        self.m3_plan_to_jobs.deinit();
        self.m3_plan_to_jobs_mixed.deinit();
        self.m3_rot_swiglu_rot_half_mixed.deinit();
        self.m3_f32_unrot_to_bf16_mixed.deinit();
        self.m3_mxfp4_vec16_up_mixed.deinit();
        self.m3_mxfp4_vec16_down_mixed.deinit();
        self.m3_mxfp4_pf_up_sgm32x64_mixed.deinit();
        self.m3_mxfp4_pf_down_sgm32x64_mixed.deinit();
        self.m3_trellis_moe_indirect.deinit();
        self.m3_trellis_moe_mixed.deinit();
        self.m3_trellis_moe_dual_mixed.deinit();
        if (self.has_nax) {
            for (&self.ring128) |*arr| for (arr) |pl| pl.deinit();
        for (&self.open_seg) |*arr| for (arr) |pl| pl.deinit();
        inline for (.{ &self.l0_fp8_device_r16, &self.l0_fp8_reg_r64, &self.l0_mxfp4_reg_r64, &self.p3_uniform4_int8_striped }) |arr| {
            for (arr) |pl| pl.deinit();
        }
        self.moe_m16_indirect.deinit();
        self.moe_m16_mixed.deinit();
        self.moe_m16_dual_mixed.deinit();
        self.moe_m64_mixed.deinit();
        self.moe_m64_dual_mixed.deinit();
        self.probe_cb_layout.deinit();
        self.l0_mxfp4_device_r16.deinit();
        self.l0_mxfp4_moe_m16_indirect.deinit();
        self.l0_mxfp4_moe_m16_mixed.deinit();
        self.l0_mxfp4_vec16_up_mixed.deinit();
        self.l0_mxfp4_vec16_down_mixed.deinit();
        self.l0_mxfp4_pf_up_64x64_mixed.deinit();
        self.l0_mxfp4_pf_down_64x64_mixed.deinit();
        self.l0_build_tiles_indirect.deinit();
        self.l0_make_decode_indirect.deinit();
        self.l0_make_decode_hybrid_indirect.deinit();
        self.l0_mxfp4_fused_up_nax.deinit();
        self.l0_mxfp4_fused_down_nax.deinit();
        self.l0_mxfp4_pf_up_32x64.deinit();
        self.l0_mxfp4_pf_down_32x128.deinit();
        self.l0_mxfp4_pf_up_64x64.deinit();
        self.l0_mxfp4_pf_up_ten64_128t.deinit();
        self.l0_mxfp4_pf_up_ten64_256t.deinit();
        self.l0_mxfp4_pf_down_64x128.deinit();
        self.l0_mxfp4_pf_up_64x64_hreg.deinit();
        self.l0_mxfp4_pf_down_64x128_hreg.deinit();
        self.l0_mxfp4_pf_up_staged_64x64.deinit();
        self.l0_mxfp4_pf_down_staged_64x64.deinit();
        self.l0_mxfp4_dec_up_one.deinit();
        self.l0_mxfp4_dec_up_rows.deinit();
        self.l0_mxfp4_dec_down_one.deinit();
        self.l0_mxfp4_dec_down_rows.deinit();
        self.l0_mxfp4_dec_up_vec16.deinit();
        self.l0_mxfp4_dec_down_vec16.deinit();
        self.l0_mxfp4_dec_down_shared_combpost_vec16.deinit();
        for (self.l0_fp8_blk32_dec1) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec) |pl| pl.deinit();
        self.l0_fp8_blk32_dec_guard_bf16.deinit();
        for (self.l0_fp8_blk32_dec1_r1) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec_r1) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec1_r8) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec_r8) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec_r16_flat) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec1_r32) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec_r32) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec1_wide) |pl| pl.deinit();
        for (self.l0_fp8_blk32_dec_wide) |pl| pl.deinit();
        for (self.l0_fp8_blk32_nax64_dec) |pl| pl.deinit();
        self.l0_fp8_blk32_nax64_rope_dec_bf16.deinit();
        self.l0_fp8_blk32_nax64_rope_dec_r1_bf16.deinit();
        self.l0_fp8_blk32_nax64_rope_dec_r8_bf16.deinit();
        self.l0_fp8_blk32_nax64_rope_dec_r32_bf16.deinit();
        for (self.l0_fp8_blk32_vec16_dec) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf32x64) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf64x128) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf_ten_half) |pl| pl.deinit();
        self.l0_bf16_nax_dec_f32.deinit();
        self.l0_bf16_nax_dec_r16_f32.deinit();
        self.l0_bf16_nax_dec_r32_f32.deinit();
        for (self.l0_bf16_nax_dec_strided) |pl| pl.deinit();
        for (self.l0_bf16_nax_pf32x64) |pl| pl.deinit();
        for (self.l0_bf16_nax_pf64x128) |pl| pl.deinit();
        self.l0_dsv41_attn_pre_nax16_bf16.deinit();
        self.l0_dsv41_attn_pre_nax32_bf16.deinit();
        self.l0_dsv41_attn_pre_nax64_bf16.deinit();
        self.l0_dsv41_attn_pre_nax64_a8_bf16.deinit();
        self.l0_dsv41_attn_pre_nax64_a8_pipe_bf16.deinit();
        self.l0_dsv41_attn_pre_nax64_a8_pipe_a8out.deinit();
        self.l0_dsv41_attn_pre_nax64_a8_i8pv_bf16.deinit();
        self.l0_dsv41_attn_dec_nax64_segs_bf16.deinit();
        self.l0_dsv41_attn_dec_nax32_segs_bf16.deinit();
        self.l0_dsv41_ix_scores_nax.deinit();
        self.l0_dsv41_ix_scores_nax_i8.deinit();
        self.l0_dsv41_ix_scores_nax_i8_bn64.deinit();
        self.l0_dsv41_route_gate_plan_nax.deinit();
        self.l0_dsv41_route_gate_plan_nax_r96.deinit();
        self.l0_dsv41_hc_mix_nax_bf16.deinit();
        self.l0_dsv41_hc_mix_nax_fp16.deinit();
        self.dfly2_save_sel.deinit();
        self.dfly2_save_hfn.deinit();
        self.dfly2_mtp_prep.deinit();
        self.dfly2_embed_init.deinit();
        self.dfly2_stage_attn.deinit();
        self.dfly2_hc_prep.deinit();
        self.dfly2_swiglu_unclamped.deinit();
        self.dfly2_hc_block_gated.deinit();
        self.dfly2_add3_bf16.deinit();
        self.dfly2_top512.deinit();
        self.dfly2_score_top512.deinit();
        self.dfly2_pick.deinit();
        self.l0_fp4h_blk32_dec1_f32.deinit();
        self.l0_fp4h_blk32_dec1_r32_f32.deinit();
        self.l0_fp4h_blk32_dec1_wide_f32.deinit();
        self.l0_fp4h_vec16_dec_f32.deinit();
        self.l0_i8h_vec16_dec_f32.deinit();
        self.l0_i8h_nax_dec_f32.deinit();
        self.l0_i8h_nax_dec_r32_f32.deinit();
        self.topk512_chunk.deinit();
        self.topk512_merge.deinit();
        self.route_hist_accum.deinit();
        self.l0_fp8_swiglu_dec_bf16.deinit();
        self.l0_fp8_swiglu_dec_r1_bf16.deinit();
        self.l0_fp8_swiglu_dec_r8_bf16.deinit();
        self.l0_fp8_swiglu_dec_r16_flat_bf16.deinit();
        self.l0_fp8_swiglu_dec_r32_bf16.deinit();
        self.l0_fp8_swiglu_vec16_dec_bf16.deinit();
        self.l0_fp8_swiglu_pf32x64_bf16.deinit();
        self.l0_fp8_swiglu_pf64x64_bf16.deinit();
        self.l0_fp8_swiglu_pf_hw128_bf16.deinit();
        self.l0_fp8_swiglu_pf_ten_half_64x64_bf16.deinit();
        self.l0_a8_quant_bf16.deinit();
        self.l0_fp8_to_i8_convert.deinit();
        for (self.l0_fp8_a8_pf64x128) |pl| pl.deinit();
        for (self.l0_fp8_a8_pf128x128) |pl| pl.deinit();
        for (self.l0_fp8_a8_pf_ten64) |pl| pl.deinit();
        for (self.l0_fp8_a8_pf_ten_64x64) |pl| pl.deinit();
        self.l0_fp8_a8_pf_ten_64x128_a8out.deinit();
        for (self.l0_fp8_a8_pf_ten128) |pl| pl.deinit();
        for (self.l0_fp8_a8_pf_staged128) |pl| pl.deinit();
        self.l0_fp8_a8_swiglu_pf64x64_bf16.deinit();
        self.l0_fp8_a8_swiglu_pf_ten64_bf16.deinit();
        self.l0_fp8_a8_swiglu_pf_ten64_a8out.deinit();
        self.l0_mxfp4_a8_pf_up_64x64.deinit();
        self.l0_mxfp4_a8_pf_down_64x128.deinit();
        self.l0_mxfp4_a8_pf_up_staged_64x64.deinit();
        self.l0_mxfp4_a8_pf_down_staged_64x64.deinit();
        self.l0_mxfp4_pf_up_staged16_64x32.deinit();
        self.l0_gather_x_half.deinit();
        self.l0_mxfp4_pf_up_gathered_64x64.deinit();
        self.l0_mxfp4_pf_down_staged_128x64.deinit();
        self.l0_gather_x_bf16.deinit();
        self.l0_mxfp4_pf_down_staged256_128x64.deinit();
        self.l0_mxfp4_pf_up_gathered256_64x64.deinit();
        self.l0_mxfp4_pf_up_gathered256_128x64.deinit();
        self.l0_mxfp4_pf_up_w1_silu_staged256_128x64.deinit();
        self.l0_mxfp4_pf_up_w3_mul_staged256_128x64.deinit();
        self.l0_mxfp4_pf_up_64x64_256t.deinit();
        for (self.l0_fp8_blk32_pf_staged256_128x64) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf_hw_128x128) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf_bf16ten_64x128) |pl| pl.deinit();
        for (self.l0_fp8_blk32_pf_bf16ten_128x128) |pl| pl.deinit();
        self.l0_mxfp4_pf_up_otf256_64x64_db.deinit();
        self.l0_mxfp4_pf_up_otf256_64x64_pad.deinit();
        self.l0_mxfp4_pf_up_otf256_64x64_half.deinit();
        self.l0_mxfp4_pf_up_128x64_256t.deinit();
        self.l0_mxfp4_pf_up_64x128_256t.deinit();
        self.l0_build_hybrid_pf_tiles.deinit();
        self.l0_mxfp4_pf_up_w1_silu_otf256_128x64.deinit();
        self.l0_mxfp4_pf_up_w3_mul_otf256_128x64.deinit();
        self.dfly2_qkv_norm_rope.deinit();
        self.dfly2_hc_guq_swiglu_qnorm.deinit();
        self.dfly2_kv_norm_rope_bgate.deinit();
        self.cert_head_xnorm.deinit();
        self.cert_head_shortlist128.deinit();
        self.cert_head_refine_bf16.deinit();
        self.cert_head_decide.deinit();
        self.l0_fp8_blk32_dequant_bf16.deinit();
        for (self.l0_fp8_blk32_pf_hw_128x64) |pl| pl.deinit();
        for (self.l0_bf16_nax_pf_ten_128x128) |pl| pl.deinit();
        for (self.l0_bf16_nax_pf_ten_64x128) |pl| pl.deinit();
        self.l0_bf16_swiglu_pf_ten_128x64_bf16.deinit();
        self.l0_mxfp4_pf_up_staged256_pair_128x32_plain.deinit();
        self.l0_mxfp4_pf_up_staged256_pair_128x32_swz32.deinit();
        self.l0_mxfp4_pf_down_staged256_128x64_swz32.deinit();
        self.l0_dsv41_attn_pre_flash128_h32_bf16.deinit();
        self.l0_dsv41_attn_pre_flash128_h64_bf16.deinit();
        self.l0_dsv41_attn_dec_flash128_segs_h32_bf16.deinit();
        self.l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32.deinit();
        self.l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32.deinit();
        self.l0_mxfp4_pf_up_staged256_rfuse_64x64_swz32.deinit();
        self.l0_fp8_blk32_pf_db30k_64x128.deinit();
        self.l0_fp8_blk32_pf_db30k_128x64.deinit();
        for (self.l0_fp8_blk32_pf_hw_xstg_128x64) |pipe| pipe.deinit();
        self.l0_mxfp4_dec_up_nax16_64.deinit();
        self.l0_mxfp4_dec_down_nax16_128.deinit();
        self.l0_dsv41_fused_hcmix_prenorm.deinit();
        self.l0_dsv41_fused_hcmix_postnorm.deinit();
        self.l0_dsv41_fused_combpost_hcmix.deinit();
        self.l0_dsv41_topk_cand_extract.deinit();
        for (&self.l0_bf16_nax_pf_stg_128x128) |pl| pl.deinit();
        self.l0_mxfp4_dec_up_nax16x128.deinit();
        self.l0_mxfp4_dec_down_nax16x128.deinit();
        self.l0_mxfp4_dec_up_vec16_w13i.deinit();
        self.l0_mxfp4_pf_up_rfuse128_w13i.deinit();
        self.l0_mxfp4_dec_down_shared_combpost_r6_vec16.deinit();
        for (&self.l0_bf16_nax_pf_12k_64x128) |pl| pl.deinit();
        for (&self.l0_bf16_nax_pf_xstg_128x64) |pl| pl.deinit();
        self.bf16_rot_to_half.deinit();
        self.f32_unrot_to_bf16.deinit();
        self.f32_unrot_to_bf16_mixed.deinit();
        self.rot_swiglu_rot_half.deinit();
        self.rot_swiglu_rot_half_mixed.deinit();
        self.plan_to_jobs.deinit();
        self.plan_to_jobs_mixed.deinit();
        self.attn_sysk_stage1.deinit();
        self.attn_sysk_stage2.deinit();
        self.attn_k8v16_decode.deinit();
        self.attn_k4v8_decode.deinit();
        self.attn_fp16_decode.deinit();
        }
        self.x_half_buf.deinit();
        self.gate_f32_buf.deinit();
        self.up_f32_buf.deinit();
        self.act_half_buf.deinit();
        self.y_f32_buf.deinit();
        self.jobs_buf.deinit();
        self.grouped_rows_buf.deinit();
        self.grouped_wts_ones_buf.deinit();
        self.grouped_wts_route_buf.deinit();
        self.slot_is_rot_buf.deinit();
        self.indirect_buf.deinit();
        self.small_slots_buf.deinit();
        self.dec_tiles_buf.deinit();
        self.topk_cand_buf.deinit();
        if (self.route_hist_buf) |rh| rh.deinit();
        self.dummy_buf.deinit();
        self.zero_sout_buf.deinit();
        self.cert_ub_buf.deinit();
        self.cert_scratch_buf.deinit();
        self.sample_cand_buf.deinit();
        self.fp8_bf16_buf.deinit();
    }
};

inline fn fwhtGrid(cols: u32, rows: u32) mtl.Size {
    const n_blk = (cols + 127) >> 7;
    const x_tgs = @max(@as(u32, 1), (n_blk + 3) >> 2);
    return mtl.Size.of(x_tgs, rows, 1);
}

/// Fused bf16 -> D_R * H_128 -> half.
pub fn encodeBf16RotToHalf(p: *const Pipelines, e: mtl.ComputeEncoder, in_bf16: Ref, out_half: Ref, rows: u32, cols: u32, rotated: bool, seed_right: u64) void {
    e.setPipeline(if (p.has_nax) p.bf16_rot_to_half else p.m3_bf16_rot_to_half);
    e.setBuffer(in_bf16.buf, in_bf16.off, 0);
    e.setBuffer(out_half.buf, out_half.off, 1);
    e.setValue(RotBridgeArgs{ .rows = rows, .cols = cols, .ldx = cols, .ldo = cols, .seed0 = seed_right, .flags = @intFromBool(rotated) }, 2);
    e.dispatchGroups(fwhtGrid(cols, rows), mtl.Size.of(128, 1, 1));
}

/// Fused f32 -> H_128 * D_L -> bf16.
pub fn encodeF32UnrotToBf16(p: *const Pipelines, e: mtl.ComputeEncoder, in_f32: Ref, out_bf16: Ref, rows: u32, cols: u32, rotated: bool, seed_left: u64) void {
    e.setPipeline(if (p.has_nax) p.f32_unrot_to_bf16 else p.m3_f32_unrot_to_bf16);
    e.setBuffer(in_f32.buf, in_f32.off, 0);
    e.setBuffer(out_bf16.buf, out_bf16.off, 1);
    e.setValue(RotBridgeArgs{ .rows = rows, .cols = cols, .ldx = cols, .ldo = cols, .seed0 = seed_left, .flags = @intFromBool(rotated) }, 2);
    e.dispatchGroups(fwhtGrid(cols, rows), mtl.Size.of(128, 1, 1));
}

/// C2 Hybrid L0 FP8 projection: device operand for R <= 16, register-decoded reuse for R >= 32.
pub fn encodeL0Fp8(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    c_f32: Ref,
    rows: u32,
) void {
    const ti = Pipelines.tmIdx(rows);
    const r_tile = Pipelines.tmValue(rows) * 16;
    const pipe = if (rows <= 16) p.l0_fp8_device_r16[ti] else p.l0_fp8_reg_r64[ti];
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = r_tile,
        .flags = w.flags,
        .global_scale = w.global_scale,
    };
    e.setPipeline(pipe);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(c_f32.buf, c_f32.off, 3);
    e.setValue(params, 4);
    e.dispatchGroups(mtl.Size.of(w.rows / 32, (rows + r_tile - 1) / r_tile, 1), mtl.Size.of(128, 1, 1));
}

/// C2 Hybrid L0 MXFP4 + packed UE8M0 projection: device operand for R <= 16, register-decoded reuse for R >= 32.
pub fn encodeL0Mxfp4(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    c_f32: Ref,
    rows: u32,
) void {
    const ti = Pipelines.tmIdx(rows);
    const r_tile = Pipelines.tmValue(rows) * 16;
    const pipe = if (rows <= 16) p.l0_mxfp4_device_r16 else p.l0_mxfp4_reg_r64[ti];
    const dict: Ue8m0Dict = .{ .dict = w.ue8m0_dict };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = r_tile,
        .flags = w.flags,
        .global_scale = w.global_scale,
    };
    const exc_ref = if (w.ue8m0_exc_in_aux) (w.aux orelse w.scales) else w.scales;
    e.setPipeline(pipe);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off + w.ue8m0_words_off, 2);
    e.setBuffer(w.scales.buf, w.scales.off + w.ue8m0_sb_off, 3);
    e.setBuffer(exc_ref.buf, exc_ref.off + w.ue8m0_exc_off, 4);
    e.setValue(dict, 5);
    e.setBuffer(c_f32.buf, c_f32.off, 6);
    e.setValue(params, 7);
    e.dispatchGroups(mtl.Size.of(w.rows / 32, (rows + r_tile - 1) / r_tile, 1), mtl.Size.of(128, 1, 1));
}

/// P1 ring128 / open_seg dense projection across all 8 quarter-step rates.
pub fn encodeRing128(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    c_f32: Ref,
    rows: u32,
) void {
    const ri = rateIdx(w.rate_q4);
    const ti = Pipelines.tmIdx(rows);
    const r_tile = Pipelines.tmValue(rows) * 16;
    const is_open = (w.flags & sioq_weights.flag_open_seg) != 0;
    const pipe = if (is_open) p.open_seg[ri][ti] else p.ring128[ri][ti];
    const seeds_ref = if (is_open) (w.aux orelse Ref{ .buf = p.dummy_buf }) else Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = r_tile,
        .rate_q4 = w.rate_q4,
        .flags = w.flags,
    };
    e.setPipeline(pipe);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(seeds_ref.buf, seeds_ref.off, 3);
    e.setBuffer(c_f32.buf, c_f32.off, 4);
    e.setValue(params, 5);
    e.dispatchGroups(mtl.Size.of(w.rows / 32, (rows + r_tile - 1) / r_tile, 1), mtl.Size.of(128, 1, 1));
}

/// Profile P3 pre-striped uniform-4b SWAR INT8 GEMM (`sioq_p3_uniform4_int8_striped`, enforces K <= 131,008).
pub fn encodeP3Int8(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_i8: Ref,
    act_row_scales: Ref,
    w: sioq_weights.TensorView,
    c_f32: Ref,
    rows: u32,
) error{Overflow}!void {
    if (w.cols > fmt.int8_k_max) return error.Overflow;
    const ti = Pipelines.tmIdx(rows);
    const r_tile = Pipelines.tmValue(rows) * 16;
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = r_tile,
        .flags = w.flags,
    };
    e.setPipeline(p.p3_uniform4_int8_striped[ti]);
    e.setBuffer(a_i8.buf, a_i8.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(act_row_scales.buf, act_row_scales.off, 2);
    e.setBuffer(w.scales.buf, w.scales.off, 3);
    e.setBuffer(c_f32.buf, c_f32.off, 4);
    e.setValue(params, 5);
    e.dispatchGroups(mtl.Size.of(w.rows / 32, (rows + r_tile - 1) / r_tile, 1), mtl.Size.of(128, 1, 1));
}

/// Single M=16 NAX grouped MoE indirect dispatch for P1 ring128 / open_seg expert bank.
pub fn encodeMoeGrouped(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_f32: Ref,
    rows: u32,
    num_jobs: u32,
    extra_flags: u32,
) void {
    const seeds_ref = w.aux orelse Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = 16,
        .rate_q4 = w.rate_q4,
        .flags = w.flags | extra_flags,
        .stride_expert = w.stride_expert,
        .num_jobs = num_jobs,
    };
    e.setPipeline(if (p.has_nax) p.moe_m16_indirect else p.m3_trellis_moe_indirect);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(jobs.buf, jobs.off, 3);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 4);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 5);
    e.setBuffer(c_f32.buf, c_f32.off, 6);
    e.setValue(params, 7);
    e.setBuffer(seeds_ref.buf, seeds_ref.off, 8);
    e.dispatchGroups(mtl.Size.of((w.rows + 31) / 32, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// Single M=16 NAX grouped MoE indirect dispatch for 512 GiB L0 lossless MXFP4 + packed UE8M0 expert bank.
pub fn encodeL0Mxfp4MoeGrouped(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_f32: Ref,
    rows: u32,
    num_jobs: u32,
    extra_flags: u32,
) void {
    const dict: Ue8m0Dict = .{ .dict = w.ue8m0_dict };
    const exc_ref = if (w.ue8m0_exc_in_aux) (w.aux orelse w.scales) else w.scales;
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = 16,
        .flags = w.flags | extra_flags,
        .stride_expert = w.stride_expert,
        .num_jobs = num_jobs,
        .global_scale = w.global_scale,
    };
    e.setPipeline(p.l0_mxfp4_moe_m16_indirect);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off + w.ue8m0_words_off, 2);
    e.setBuffer(w.scales.buf, w.scales.off + w.ue8m0_sb_off, 3);
    e.setBuffer(exc_ref.buf, exc_ref.off + w.ue8m0_exc_off, 4);
    e.setValue(dict, 5);
    e.setBuffer(jobs.buf, jobs.off, 6);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 7);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 8);
    e.setBuffer(c_f32.buf, c_f32.off, 9);
    e.setValue(params, 10);
    e.dispatchGroups(mtl.Size.of(w.rows / 32, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// Whether this layer can run the Round-1 fused direct-bf16 L0 MXFP4 fast-path (B1+B2+B3).
pub inline fn canUseL0Fused(nl: *const sioq_weights.Layer) bool {
    const w1 = nl.w1_experts orelse return false;
    const w3 = nl.w3_experts orelse return false;
    const w2 = nl.w2_experts orelse return false;
    const is_l0 = nl.usesL0Mxfp4() or w1.tier == .native_mxfp4;
    return is_l0 and !w1.rotated and !w3.rotated and !w2.rotated;
}

inline fn fusedUpArgs(w1: sioq_weights.TensorView, w3: sioq_weights.TensorView, topk: u32, use_slots: bool, swiglu_limit: f32) L0FusedUpArgs {
    return .{
        .K = w1.cols,
        .N = w1.rows,
        .topk = topk,
        .stride1 = w1.stride_expert,
        .stride3 = w3.stride_expert,
        .flags1 = w1.flags,
        .flags3 = w3.flags,
        .use_slots = @intFromBool(use_slots),
        .limit = swiglu_limit,
        .w1_f0 = fmt.ue8m0ToF32(w1.ue8m0_dict[0]),
        .w1_f1 = fmt.ue8m0ToF32(w1.ue8m0_dict[1]),
        .w1_f2 = fmt.ue8m0ToF32(w1.ue8m0_dict[2]),
        .w3_f0 = fmt.ue8m0ToF32(w3.ue8m0_dict[0]),
        .w3_f1 = fmt.ue8m0ToF32(w3.ue8m0_dict[1]),
        .w3_f2 = fmt.ue8m0ToF32(w3.ue8m0_dict[2]),
    };
}

inline fn fusedDownArgs(w2: sioq_weights.TensorView, use_slots: bool) L0FusedDownArgs {
    return .{
        .K = w2.cols,
        .N = w2.rows,
        .stride2 = w2.stride_expert,
        .flags2 = w2.flags,
        .use_slots = @intFromBool(use_slots),
        .w2_f0 = fmt.ue8m0ToF32(w2.ue8m0_dict[0]),
        .w2_f1 = fmt.ue8m0ToF32(w2.ue8m0_dict[1]),
        .w2_f2 = fmt.ue8m0ToF32(w2.ue8m0_dict[2]),
    };
}

fn bindFusedUpPipe(
    pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    hn2_bf16: Ref,
    w1: sioq_weights.TensorView,
    w3: sioq_weights.TensorView,
    slots_or_tiles: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    args: L0FusedUpArgs,
) void {
    const exc1 = if (w1.ue8m0_exc_in_aux) (w1.aux orelse w1.scales) else w1.scales;
    const exc3 = if (w3.ue8m0_exc_in_aux) (w3.aux orelse w3.scales) else w3.scales;
    e.setPipeline(pipe);
    e.setBuffer(hn2_bf16.buf, hn2_bf16.off, 0);
    e.setBuffer(w1.data.buf, w1.data.off, 1);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_words_off, 2);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_sb_off, 3);
    e.setBuffer(exc1.buf, exc1.off + w1.ue8m0_exc_off, 4);
    e.setBuffer(w3.data.buf, w3.data.off, 5);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_words_off, 6);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_sb_off, 7);
    e.setBuffer(exc3.buf, exc3.off + w3.ue8m0_exc_off, 8);
    e.setBuffer(slots_or_tiles.buf, slots_or_tiles.off, 9);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 10);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 11);
    e.setBuffer(act_half.buf, act_half.off, 12);
    e.setValue(args, 13);
}

fn bindFusedDownPipe(
    pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    act_half: Ref,
    w2: sioq_weights.TensorView,
    slots_or_tiles: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    args: L0FusedDownArgs,
) void {
    const exc2 = if (w2.ue8m0_exc_in_aux) (w2.aux orelse w2.scales) else w2.scales;
    e.setPipeline(pipe);
    e.setBuffer(act_half.buf, act_half.off, 0);
    e.setBuffer(w2.data.buf, w2.data.off, 1);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_words_off, 2);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_sb_off, 3);
    e.setBuffer(exc2.buf, exc2.off + w2.ue8m0_exc_off, 4);
    e.setBuffer(slots_or_tiles.buf, slots_or_tiles.off, 5);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 6);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 7);
    e.setBuffer(route_wts.buf, route_wts.off, 8);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 9);
    e.setValue(args, 10);
}

inline fn useHybridDecodeMoe(p: *const Pipelines, rows: u32, use_simd_dec: bool) bool {
    return use_simd_dec and p.use_vec16_moe and p.moe_nax_min > 0 and p.moe_hybrid_thresh > 0 and rows >= p.moe_nax_min;
}

pub fn willUseHybridDecodeMoe(p: *const Pipelines, nl: *const sioq_weights.Layer, rows: u32) bool {
    const w1 = nl.w1_experts orelse return false;
    const w3 = nl.w3_experts orelse return false;
    const w2 = nl.w2_experts orelse return false;
    const use_simd_dec = (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
    return useHybridDecodeMoe(p, rows, use_simd_dec);
}

/// Round-2/26 decode Wave 2: coalesced SIMD matvec (`dec_up_vec16`) for `cnt < moe_hybrid_thresh` (0-ULP)
/// + C1 hybrid M5 NAX `pf_up_32x64` indirect dispatch for `cnt >= moe_hybrid_thresh`!
pub fn encodeL0FusedDecodeUp(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
) void {
    encodeL0FusedDecodeUpFull(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, act_half, rows, topk, experts, swiglu_limit, false, true, false);
}

pub fn encodeL0FusedDecodeUpHybridReady(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    hybrid_indirect_ready: bool,
) void {
    encodeL0FusedDecodeUpFull(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, act_half, rows, topk, experts, swiglu_limit, false, true, hybrid_indirect_ready);
}

pub fn encodeL0FusedDecodeUpWithHybrid(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    force_nax_all: bool,
    allow_hybrid: bool,
    hybrid_indirect_ready: bool,
) void {
    encodeL0FusedDecodeUpFull(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, act_half, rows, topk, experts, swiglu_limit, force_nax_all, allow_hybrid, hybrid_indirect_ready);
}

pub fn encodeL0FusedDecodeUpEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    force_nax_all: bool,
) void {
    encodeL0FusedDecodeUpFull(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, act_half, rows, topk, experts, swiglu_limit, force_nax_all, true, false);
}

inline fn hybridGridXUp(p: *const Pipelines, w1_rows: u32) u32 {
    return if (p.use_dec_moe_nax16x128) (w1_rows + 127) / 128 else (w1_rows + 63) / 64;
}

inline fn hybridTileR(p: *const Pipelines) u32 {
    const base: u32 = if (p.use_dec_moe_nax16x128 or p.use_dec_moe_nax16) 16 else 32;
    return base | (if (p.use_dec_moe_lpt) @as(u32, 0x80000000) else 0);
}

fn encodeL0FusedDecodeUpFull(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    act_half: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    force_nax_all: bool,
    allow_hybrid: bool,
    hybrid_indirect_ready: bool,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    const max_jobs = @min(experts, rows * topk);
    const use_simd_dec = (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
    if (!p.has_nax) {
        const use_m3_hyb = force_nax_all or !use_simd_dec or (allow_hybrid and useHybridDecodeMoe(p, rows, use_simd_dec));
        if (use_m3_hyb) {
            e.setPipeline(p.m3_make_hybrid_indirect);
            e.setBuffer(plan_slots.buf, plan_slots.off, 0);
            e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
            e.setBuffer(p.small_slots_buf, 0, 2);
            e.setBuffer(p.dec_tiles_buf, 0, 3);
            e.setBuffer(p.indirect_buf, 0, 4);
            e.setValue(L0HybridIndirectArgs{
                .grid_x_vec16_up = (w1.rows + 7) / 8,
                .grid_x_vec16_down = (w2.rows + 7) / 8,
                .grid_x_nax_up = (w1.rows + 63) / 64,
                .grid_x_nax_down = (w2.rows + 63) / 64,
                .thresh = if (force_nax_all or !use_simd_dec) 1 else p.moe_hybrid_thresh,
                .tile_r = 32,
            }, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
            e.barrier();

            const small_ref: Ref = .{ .buf = p.small_slots_buf };
            const tiles_ref: Ref = .{ .buf = p.dec_tiles_buf };
            if (!force_nax_all and use_simd_dec) {
                bindFusedUpPipe(p.m3_mxfp4_dec_up_vec16, e, hn2_bf16, w1, w3, small_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, true, swiglu_limit));
                e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
            }
            bindFusedUpPipe(p.m3_mxfp4_pf_up_sgm32x64, e, hn2_bf16, w1, w3, tiles_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(128, 1, 1));
            return;
        }
        const m3_args = fusedUpArgs(w1, w3, topk, true, swiglu_limit);
        if (rows > 1) {
            e.setPipeline(p.m3_make_decode_indirect);
            e.setBuffer(plan_nslots.buf, plan_nslots.off, 0);
            e.setBuffer(p.indirect_buf, 0, 1);
            e.setValue(L0TileIndirectArgs{
                .grid_x_up = (w1.rows + 7) / 8,
                .grid_x_down = (w2.rows + 7) / 8,
                .pad0 = (w2.rows + 63) / 64,
            }, 2);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
        }
        bindFusedUpPipe(p.m3_mxfp4_dec_up_vec16, e, hn2_bf16, w1, w3, plan_slots, plan_nslots, plan_pairs, act_half, m3_args);
        e.dispatchGroups(mtl.Size.of((w1.rows + 7) / 8, max_jobs, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if ((force_nax_all and use_simd_dec) or (allow_hybrid and useHybridDecodeMoe(p, rows, use_simd_dec))) {
        if (!hybrid_indirect_ready) {
            e.setPipeline(p.l0_make_decode_hybrid_indirect);
            e.setBuffer(plan_slots.buf, plan_slots.off, 0);
            e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
            e.setBuffer(p.small_slots_buf, 0, 2);
            e.setBuffer(p.dec_tiles_buf, 0, 3);
            e.setBuffer(p.indirect_buf, 0, 4);
            e.setValue(L0HybridIndirectArgs{
                .grid_x_vec16_up = (w1.rows + 7) / 8,
                .grid_x_vec16_down = (w2.rows + 7) / 8,
                .grid_x_nax_up = hybridGridXUp(p, w1.rows),
                .grid_x_nax_down = (w2.rows + 127) / 128,
                .thresh = if (force_nax_all) 1 else p.moe_hybrid_thresh,
                .tile_r = hybridTileR(p),
            }, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
            e.barrier();
        }

        const small_ref: Ref = .{ .buf = p.small_slots_buf };
        const tiles_ref: Ref = .{ .buf = p.dec_tiles_buf };
        if (!force_nax_all) {
            bindFusedUpPipe(p.l0_mxfp4_dec_up_vec16, e, hn2_bf16, w1, w3, small_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, true, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
        }
        if (p.use_dec_moe_nax16x128) {
            bindFusedUpPipe(p.l0_mxfp4_dec_up_nax16x128, e, hn2_bf16, w1, w3, tiles_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(128, 1, 1));
        } else if (p.use_dec_moe_nax16) {
            bindFusedUpPipe(p.l0_mxfp4_dec_up_nax16_64, e, hn2_bf16, w1, w3, tiles_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(64, 1, 1));
        } else {
            bindFusedUpPipe(p.l0_mxfp4_pf_up_32x64, e, hn2_bf16, w1, w3, tiles_ref, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(128, 1, 1));
        }
        return;
    }
    const args = fusedUpArgs(w1, w3, topk, true, swiglu_limit);
    if (rows > 1) {
        e.setPipeline(p.l0_make_decode_indirect);
        e.setBuffer(plan_nslots.buf, plan_nslots.off, 0);
        e.setBuffer(p.indirect_buf, 0, 1);
        e.setValue(L0TileIndirectArgs{
            .grid_x_up = if (use_simd_dec and p.use_vec16_moe) (w1.rows + 7) / 8 else w1.rows / 32,
            .grid_x_down = if (use_simd_dec and p.use_vec16_moe) (w2.rows + 7) / 8 else if (use_simd_dec) w2.rows / 32 else (w2.rows + 63) / 64,
            .pad0 = (w2.rows + 63) / 64,
        }, 2);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    }
    if (use_simd_dec) {
        if (p.use_vec16_moe) {
            bindFusedUpPipe(p.l0_mxfp4_dec_up_vec16, e, hn2_bf16, w1, w3, plan_slots, plan_nslots, plan_pairs, act_half, args);
            e.dispatchGroups(mtl.Size.of((w1.rows + 7) / 8, max_jobs, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        bindFusedUpPipe(p.l0_mxfp4_dec_up_one, e, hn2_bf16, w1, w3, plan_slots, plan_nslots, plan_pairs, act_half, args);
        e.dispatchGroups(mtl.Size.of(w1.rows / 32, max_jobs, 1), mtl.Size.of(256, 1, 1));
        if (rows > 1) {
            bindFusedUpPipe(p.l0_mxfp4_dec_up_rows, e, hn2_bf16, w1, w3, plan_slots, plan_nslots, plan_pairs, act_half, args);
            e.dispatchGroups(mtl.Size.of(w1.rows / 32, max_jobs, 1), mtl.Size.of(256, 1, 1));
        }
        return;
    }
    bindFusedUpPipe(p.l0_mxfp4_fused_up_nax, e, hn2_bf16, w1, w3, plan_slots, plan_nslots, plan_pairs, act_half, args);
    e.dispatchGroups(mtl.Size.of(w1.rows / 32, max_jobs, 1), mtl.Size.of(512, 1, 1));
}

/// Round-2/26 decode Wave 3: coalesced SIMD matvec (`dec_down_vec16`) + C1 hybrid M5 NAX `pf_down_32x128` (`cnt >= moe_nax_min`).
pub fn encodeL0FusedDecodeDown(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
) void {
    encodeL0FusedDecodeDownWithHybrid(p, e, nl, act_half, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, rows, topk, experts, false, true);
}

pub fn encodeL0FusedDecodeDownEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    force_nax_all: bool,
) void {
    encodeL0FusedDecodeDownWithHybrid(p, e, nl, act_half, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, rows, topk, experts, force_nax_all, true);
}

pub fn encodeL0FusedDecodeDownWithHybrid(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    force_nax_all: bool,
    allow_hybrid: bool,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    const max_jobs = @min(experts, rows * topk);
    const use_simd_dec = (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
    if (!p.has_nax) {
        const use_m3_hyb = force_nax_all or !use_simd_dec or (allow_hybrid and useHybridDecodeMoe(p, rows, use_simd_dec));
        if (use_m3_hyb) {
            const small_ref: Ref = .{ .buf = p.small_slots_buf };
            const tiles_ref: Ref = .{ .buf = p.dec_tiles_buf };
            if (!force_nax_all and use_simd_dec) {
                bindFusedDownPipe(p.m3_mxfp4_dec_down_vec16, e, act_half, w2, small_ref, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, true));
                e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
            }
            bindFusedDownPipe(p.m3_mxfp4_pf_down_sgm32x64, e, act_half, w2, tiles_ref, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
            e.dispatchIndirect(p.indirect_buf, 48, mtl.Size.of(128, 1, 1));
            return;
        }
        const m3_args = fusedDownArgs(w2, true);
        bindFusedDownPipe(p.m3_mxfp4_dec_down_vec16, e, act_half, w2, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, m3_args);
        if (rows > 1) {
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of((w2.rows + 7) / 8, max_jobs, 1), mtl.Size.of(128, 1, 1));
        }
        return;
    }
    if ((force_nax_all and use_simd_dec) or (allow_hybrid and useHybridDecodeMoe(p, rows, use_simd_dec))) {
        const small_ref: Ref = .{ .buf = p.small_slots_buf };
        const tiles_ref: Ref = .{ .buf = p.dec_tiles_buf };
        if (!force_nax_all) {
            bindFusedDownPipe(p.l0_mxfp4_dec_down_vec16, e, act_half, w2, small_ref, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, true));
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
        }
        const down_pipe = if (p.use_dec_moe_nax16x128)
            p.l0_mxfp4_dec_down_nax16x128
        else if (p.use_dec_moe_nax16)
            p.l0_mxfp4_dec_down_nax16_128
        else
            p.l0_mxfp4_pf_down_32x128;
        bindFusedDownPipe(down_pipe, e, act_half, w2, tiles_ref, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
        e.dispatchIndirect(p.indirect_buf, 48, mtl.Size.of(128, 1, 1));
        return;
    }
    const args = fusedDownArgs(w2, true);
    if (use_simd_dec) {
        if (p.use_vec16_moe) {
            bindFusedDownPipe(p.l0_mxfp4_dec_down_vec16, e, act_half, w2, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, args);
            if (rows > 1) {
                e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of((w2.rows + 7) / 8, max_jobs, 1), mtl.Size.of(128, 1, 1));
            }
            return;
        }
        bindFusedDownPipe(p.l0_mxfp4_dec_down_one, e, act_half, w2, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, args);
        if (rows > 1) {
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
            bindFusedDownPipe(p.l0_mxfp4_dec_down_rows, e, act_half, w2, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, args);
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of(w2.rows / 32, max_jobs, 1), mtl.Size.of(256, 1, 1));
        }
        return;
    }
    bindFusedDownPipe(p.l0_mxfp4_fused_down_nax, e, act_half, w2, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, args);
    if (rows > 1) {
        e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(512, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((w2.rows + 63) / 64, max_jobs, 1), mtl.Size.of(512, 1, 1));
    }
}

pub const L0FusedDownCombArgs = extern struct {
    K: u32,
    N: u32,
    stride2: u32,
    flags2: u32,
    w2_f0: f32,
    w2_f1: f32,
    w2_f2: f32,
    topk: u32,
    per_group: u32,
    groups: u32,
    has_shared: u32,
    pad0: u32 = 0,
};

pub fn canUseFusedDownSharedCombpost(p: *const Pipelines, nl: *const sioq_weights.Layer, rows: u32, k: u32) bool {
    if (rows != 1 or (p.has_nax and !p.use_vec16_moe) or k > 4096 or (k & 31) != 0) return false;
    const w1 = nl.w1_experts orelse return false;
    const w3 = nl.w3_experts orelse return false;
    const w2 = nl.w2_experts orelse return false;
    return (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
}

/// Round-23 D1: Single-launch R==1 Wave 3 (shared[1] FP8 + all topk routed MXFP4 w2 + combpost + hc_post -> Y_out).
/// Zero s.eout / s.sout HBM traffic, -40 barriers/tok, 0-ULP bit-equal to R>1!
pub fn encodeL0FusedDecodeDownSharedCombpost(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    ids: Ref,
    where: Ref,
    route_wts: Ref,
    sh_act: Ref,
    sh_w: ?Ref,
    sh_s: ?Ref,
    res: Ref,
    post: Ref,
    comb: Ref,
    y_out: Ref,
    topk: u32,
    per_group: u32,
    groups: u32,
) void {
    const w2 = nl.w2_experts.?;
    const exc2 = if (w2.ue8m0_exc_in_aux) (w2.aux orelse w2.scales) else w2.scales;
    const has_sh = sh_w != null and sh_s != null;
    const sw = sh_w orelse Ref{ .buf = p.dummy_buf };
    const ss = sh_s orelse Ref{ .buf = p.dummy_buf };
    const args: L0FusedDownCombArgs = .{
        .K = w2.cols,
        .N = w2.rows,
        .stride2 = w2.stride_expert,
        .flags2 = w2.flags,
        .w2_f0 = fmt.ue8m0ToF32(w2.ue8m0_dict[0]),
        .w2_f1 = fmt.ue8m0ToF32(w2.ue8m0_dict[1]),
        .w2_f2 = fmt.ue8m0ToF32(w2.ue8m0_dict[2]),
        .topk = topk,
        .per_group = per_group,
        .groups = groups,
        .has_shared = @intFromBool(has_sh),
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_dec_down_shared_combpost_vec16 else p.m3_mxfp4_dec_down_shared_combpost_vec16);
    e.setBuffer(act_half.buf, act_half.off, 0);
    e.setBuffer(w2.data.buf, w2.data.off, 1);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_words_off, 2);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_sb_off, 3);
    e.setBuffer(exc2.buf, exc2.off + w2.ue8m0_exc_off, 4);
    e.setBuffer(ids.buf, ids.off, 5);
    e.setBuffer(where.buf, where.off, 6);
    e.setBuffer(route_wts.buf, route_wts.off, 7);
    e.setBuffer(sh_act.buf, sh_act.off, 8);
    e.setBuffer(sw.buf, sw.off, 9);
    e.setBuffer(ss.buf, ss.off, 10);
    e.setBuffer(res.buf, res.off, 11);
    e.setBuffer(post.buf, post.off, 12);
    e.setBuffer(comb.buf, comb.off, 13);
    e.setBuffer(y_out.buf, y_out.off, 14);
    e.setValue(args, 15);
    e.dispatchGroups(mtl.Size.of((w2.rows + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
}

pub const L0FusedDownCombR6Args = extern struct {
    K: u32,
    N: u32,
    stride2: u32,
    flags2: u32,
    w2_f0: f32,
    w2_f1: f32,
    w2_f2: f32,
    rows: u32,
    topk: u32,
    per_group: u32,
    groups: u32,
    has_shared: u32,
    has_next_pre: u32,
    pad0: u32 = 0,
};

pub fn canUseFusedDownSharedCombpostR6(p: *const Pipelines, nl: *const sioq_weights.Layer, rows: u32, k: u32) bool {
    if (rows == 0 or rows > 6 or (p.has_nax and !p.use_vec16_moe) or k > 4096 or (k & 31) != 0) return false;
    const w1 = nl.w1_experts orelse return false;
    const w3 = nl.w3_experts orelse return false;
    const w2 = nl.w2_experts orelse return false;
    return (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
}

/// Phase 4 (H8): Single-launch R=1..6 Wave 3 (shared[1] + deduplicated unique routed W2 + combpost + hc_post + optional next_pre -> HN_OUT).
/// 0-ULP bit-equal across ALL 40/40 layers, eliminates s.eout/s.sout HBM round-trips and 80 dispatches/round at c=1!
pub fn encodeL0FusedDecodeDownSharedCombpostR6(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    ids: Ref,
    route_wts: Ref,
    sh_act: Ref,
    sh_w: ?Ref,
    sh_s: ?Ref,
    res: Ref,
    post: Ref,
    comb: Ref,
    y_out: Ref,
    next_pre: ?Ref,
    hn_out: ?Ref,
    rows: u32,
    topk: u32,
    per_group: u32,
    groups: u32,
) void {
    const w2 = nl.w2_experts.?;
    const exc2 = if (w2.ue8m0_exc_in_aux) (w2.aux orelse w2.scales) else w2.scales;
    const has_sh = sh_w != null and sh_s != null;
    const sw = sh_w orelse Ref{ .buf = p.dummy_buf };
    const ss = sh_s orelse Ref{ .buf = p.dummy_buf };
    const has_np = next_pre != null and hn_out != null;
    const np = next_pre orelse Ref{ .buf = p.dummy_buf };
    const ho = hn_out orelse Ref{ .buf = p.dummy_buf };
    const args: L0FusedDownCombR6Args = .{
        .K = w2.cols,
        .N = w2.rows,
        .stride2 = w2.stride_expert,
        .flags2 = w2.flags,
        .w2_f0 = fmt.ue8m0ToF32(w2.ue8m0_dict[0]),
        .w2_f1 = fmt.ue8m0ToF32(w2.ue8m0_dict[1]),
        .w2_f2 = fmt.ue8m0ToF32(w2.ue8m0_dict[2]),
        .rows = rows,
        .topk = topk,
        .per_group = per_group,
        .groups = groups,
        .has_shared = @intFromBool(has_sh),
        .has_next_pre = @intFromBool(has_np),
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_dec_down_shared_combpost_r6_vec16 else p.m3_mxfp4_dec_down_shared_combpost_r6_vec16);
    e.setBuffer(act_half.buf, act_half.off, 0);
    e.setBuffer(w2.data.buf, w2.data.off, 1);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_words_off, 2);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_sb_off, 3);
    e.setBuffer(exc2.buf, exc2.off + w2.ue8m0_exc_off, 4);
    e.setBuffer(plan_slots.buf, plan_slots.off, 5);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 6);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 7);
    e.setBuffer(ids.buf, ids.off, 8);
    e.setBuffer(route_wts.buf, route_wts.off, 9);
    e.setBuffer(sh_act.buf, sh_act.off, 10);
    e.setBuffer(sw.buf, sw.off, 11);
    e.setBuffer(ss.buf, ss.off, 12);
    e.setBuffer(res.buf, res.off, 13);
    e.setBuffer(post.buf, post.off, 14);
    e.setBuffer(comb.buf, comb.off, 15);
    e.setBuffer(y_out.buf, y_out.off, 16);
    e.setBuffer(np.buf, np.off, 17);
    e.setBuffer(ho.buf, ho.off, 18);
    e.setValue(args, 19);
    e.dispatchGroups(mtl.Size.of((w2.rows + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
}

/// Round-2 full-chunk prompt prefill: register-optimized 1-col/lane NAX `fused_up_nax` + `fused_down_nax`,
/// zero 64-row chunking, direct bf16->half->bf16, GPU tile table + indirect dispatch (`0` empty TGs).
pub fn encodeL0FusedPromptMoe(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    xtiles: Ref,
    act_half: Ref,
    eout_bf16: Ref,
    topk: u32,
    swiglu_limit: f32,
) void {
    encodeL0FusedPromptMoeRows(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, route_wts, xtiles, act_half, eout_bf16, 0, topk, swiglu_limit);
}

/// Round-7/10 zero-TG, zero-barrier 2x2 spatial NAX prompt MoE (`32`-row tiles for `rows < 256`, `64`-row `TM_SG=2` tiles for `rows >= 256`!).
pub fn encodeL0FusedPromptMoeRows(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    xtiles: Ref,
    act_half: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    swiglu_limit: f32,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    if (!p.has_nax) {
        e.setPipeline(p.m3_make_pf_tiles);
        e.setBuffer(plan_slots.buf, plan_slots.off, 0);
        e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
        e.setBuffer(xtiles.buf, xtiles.off, 2);
        e.setBuffer(p.indirect_buf, 0, 3);
        e.setValue(L0TileIndirectArgs{
            .grid_x_up = (w1.rows + 63) / 64,
            .grid_x_down = (w2.rows + 63) / 64,
            .pad0 = 0,
            .pad1 = 32,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        bindFusedUpPipe(p.m3_mxfp4_pf_up_sgm32x64, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
        e.barrier();

        bindFusedDownPipe(p.m3_mxfp4_pf_down_sgm32x64, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
        e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
        return;
    }
    const use_spatial_pf = (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;

    if (use_spatial_pf) {
        const use_64 = rows >= 256;
        const legacy_pf_override = p.use_pf_moe_hreg or p.use_pf_moe_up_staged or p.use_pf_moe_up_staged16 or p.use_pf_moe_gathered_up or p.use_pf_moe_down128;
        if (use_64 and p.use_pf_moe_staged and p.pf_moe_256 != .off and !legacy_pf_override and
            (w1.cols % 64 == 0) and (w1.rows % 64 == 0) and
            (w2.cols % 64 == 0) and (w2.rows % 64 == 0))
        {
            if (p.pf_moe_256 == .hybrid) {
                const HybridPfTileArgs = extern struct {
                    grid_x_up_big: u32,
                    grid_x_down_big: u32,
                    grid_x_up_small: u32,
                    grid_x_down_small: u32,
                };
                const small_ref: Ref = .{ .buf = p.dec_tiles_buf };
                e.setPipeline(p.l0_build_hybrid_pf_tiles);
                e.setBuffer(plan_slots.buf, plan_slots.off, 0);
                e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
                e.setBuffer(xtiles.buf, xtiles.off, 2);
                e.setBuffer(small_ref.buf, small_ref.off, 3);
                e.setBuffer(p.indirect_buf, 0, 4);
                e.setValue(HybridPfTileArgs{
                    .grid_x_up_big = (w1.rows + 63) / 64,
                    .grid_x_down_big = (w2.rows + 63) / 64,
                    .grid_x_up_small = (w1.rows + 63) / 64,
                    .grid_x_down_small = (w2.rows + 63) / 64,
                }, 5);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

                const up_args = fusedUpArgs(w1, w3, topk, false, swiglu_limit);
                bindFusedUpPipe(p.l0_mxfp4_pf_up_128x64_256t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                bindFusedUpPipe(p.l0_mxfp4_pf_up_64x64, e, hn2_bf16, w1, w3, small_ref, plan_nslots, plan_pairs, act_half, up_args);
                e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(128, 1, 1));

                const dn_args = fusedDownArgs(w2, false);
                bindFusedDownPipe(p.l0_mxfp4_pf_down_staged256_128x64, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, dn_args);
                e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
                bindFusedDownPipe(p.l0_mxfp4_pf_down_staged_64x64, e, act_half, w2, small_ref, plan_nslots, plan_pairs, route_wts, eout_bf16, dn_args);
                e.dispatchIndirect(p.indirect_buf, 48, mtl.Size.of(128, 1, 1));
                return;
            }
            const GatherXArgs = extern struct { P: u32, K: u32, topk: u32, pad0: u32 = 0 };
            const total_pairs = rows * topk;
            const up_tile_m: u32 = switch (p.pf_moe_256) {
                .split128, .up128, .otf128_split, .up128_256t, .pair128, .pair128_swz32, .rfuse128, .rfuse128_lpt, .rfuse128x64 => 128,
                .up64, .up64x128, .down_only, .up256_down, .otf64_db, .otf64_pad, .otf64_half, .rfuse64, .rfuse64_lpt => 64,
                .off, .hybrid => unreachable,
            };
            const use_swz32 = p.pf_moe_256 == .pair128_swz32 or p.pf_moe_256 == .rfuse128 or p.pf_moe_256 == .rfuse128_lpt or p.pf_moe_256 == .rfuse128x64 or p.pf_moe_256 == .rfuse64 or p.pf_moe_256 == .rfuse64_lpt;
            const use_lpt = p.pf_moe_256 == .rfuse128_lpt or p.pf_moe_256 == .rfuse64_lpt;
            e.setPipeline(p.l0_build_tiles_indirect);
            e.setBuffer(plan_slots.buf, plan_slots.off, 0);
            e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
            e.setBuffer(xtiles.buf, xtiles.off, 2);
            e.setBuffer(p.indirect_buf, 0, 3);
            e.setValue(L0TileIndirectArgs{
                .grid_x_up = if (p.pf_moe_256 == .up64x128) (w1.rows + 127) / 128 else if (p.pf_moe_256 == .pair128 or p.pf_moe_256 == .pair128_swz32 or p.pf_moe_256 == .rfuse128 or p.pf_moe_256 == .rfuse128_lpt) (w1.rows + 31) / 32 else (w1.rows + 63) / 64,
                .grid_x_down = (w2.rows + 63) / 64,
                .pad0 = (if (use_swz32) @as(u32, 3) else 0) | (if (use_lpt) @as(u32, 4) else 0),
                .pad1 = up_tile_m,
            }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

            const needs_gather_x = switch (p.pf_moe_256) {
                .up64, .up128, .split128 => true,
                .down_only, .up64x128, .up256_down, .up128_256t, .otf64_db, .otf64_pad, .otf64_half, .otf128_split, .pair128, .pair128_swz32, .rfuse128, .rfuse128_lpt, .rfuse128x64, .rfuse64, .rfuse64_lpt => false,
                .off, .hybrid => unreachable,
            };
            if (needs_gather_x) {
                e.setPipeline(p.l0_gather_x_bf16);
                e.setBuffer(hn2_bf16.buf, hn2_bf16.off, 0);
                e.setBuffer(plan_pairs.buf, plan_pairs.off, 1);
                e.setBuffer(eout_bf16.buf, eout_bf16.off, 2);
                e.setValue(GatherXArgs{ .P = total_pairs, .K = w1.cols, .topk = topk }, 3);
                e.dispatchGroups(mtl.Size.of((w1.cols / 4 + 255) / 256, total_pairs, 1), mtl.Size.of(256, 1, 1));
            }

            const up_args = fusedUpArgs(w1, w3, topk, false, swiglu_limit);
            switch (p.pf_moe_256) {
                .up64x128 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_64x128_256t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .split128 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_w1_silu_staged256_128x64, e, eout_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_w3_mul_staged256_128x64, e, eout_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .otf128_split => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_w1_silu_otf256_128x64, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_w3_mul_otf256_128x64, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .otf64_db => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_otf256_64x64_db, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .otf64_pad => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_otf256_64x64_pad, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .otf64_half => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_otf256_64x64_half, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .up128_256t => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_128x64_256t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .up128 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_gathered256_128x64, e, eout_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .up64 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_gathered256_64x64, e, eout_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .up256_down => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_64x64_256t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .pair128 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_staged256_pair_128x32_plain, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .pair128_swz32 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_staged256_pair_128x32_swz32, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .rfuse128, .rfuse128_lpt => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .rfuse128x64 => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .rfuse64, .rfuse64_lpt => {
                    bindFusedUpPipe(p.l0_mxfp4_pf_up_staged256_rfuse_64x64_swz32, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                },
                .down_only => switch (p.pf_moe_up_ten) {
                    .ten256 => {
                        bindFusedUpPipe(p.l0_mxfp4_pf_up_ten64_256t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
                    },
                    .ten128 => {
                        bindFusedUpPipe(p.l0_mxfp4_pf_up_ten64_128t, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
                    },
                    .off => {
                        bindFusedUpPipe(p.l0_mxfp4_pf_up_64x64, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
                        e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
                    },
                },
                .off, .hybrid => unreachable,
            }

            if (up_tile_m != 128) {
                e.setPipeline(p.l0_build_tiles_indirect);
                e.setBuffer(plan_slots.buf, plan_slots.off, 0);
                e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
                e.setBuffer(xtiles.buf, xtiles.off, 2);
                e.setBuffer(p.indirect_buf, 0, 3);
                e.setValue(L0TileIndirectArgs{
                    .grid_x_up = (w1.rows + 63) / 64,
                    .grid_x_down = (w2.rows + 63) / 64,
                    .pad0 = (if (use_swz32) @as(u32, 3) else 0) | (if (use_lpt) @as(u32, 4) else 0),
                    .pad1 = 128,
                }, 4);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
            }
            const down_pipe = if (use_swz32) p.l0_mxfp4_pf_down_staged256_128x64_swz32 else p.l0_mxfp4_pf_down_staged256_128x64;
            bindFusedDownPipe(down_pipe, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
            return;
        }
        const use_gathered_up = use_64 and p.use_pf_moe_gathered_up and !p.use_pf_moe_hreg and (w1.cols % 64 == 0) and (w1.rows % 64 == 0);
        const use_staged_up16 = !use_gathered_up and use_64 and p.use_pf_moe_up_staged16 and !p.use_pf_moe_hreg and (w1.cols % 64 == 0) and (w1.rows % 32 == 0);
        const use_staged_up = !use_gathered_up and !use_staged_up16 and use_64 and p.use_pf_moe_up_staged and !p.use_pf_moe_hreg and (w1.cols % 64 == 0) and (w1.rows % 64 == 0);
        const use_down128 = use_64 and p.use_pf_moe_down128 and !p.use_pf_moe_hreg and (w2.cols % 64 == 0) and (w2.rows % 64 == 0);
        const use_staged_down = !use_down128 and use_64 and p.use_pf_moe_staged and !p.use_pf_moe_hreg and (w2.cols % 64 == 0) and (w2.rows % 64 == 0);
        e.setPipeline(p.l0_build_tiles_indirect);
        e.setBuffer(plan_slots.buf, plan_slots.off, 0);
        e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
        e.setBuffer(xtiles.buf, xtiles.off, 2);
        e.setBuffer(p.indirect_buf, 0, 3);
        e.setValue(L0TileIndirectArgs{
            .grid_x_up = if (use_staged_up16) (w1.rows + 31) / 32 else (w1.rows + 63) / 64,
            .grid_x_down = if (use_staged_down or use_down128) (w2.rows + 63) / 64 else (w2.rows + 127) / 128,
            .pad1 = if (use_64) 64 else 32,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

        if (use_gathered_up) {
            const GatherXArgs = extern struct { P: u32, K: u32, topk: u32, pad0: u32 = 0 };
            const total_pairs = rows * topk;
            e.setPipeline(p.l0_gather_x_half);
            e.setBuffer(hn2_bf16.buf, hn2_bf16.off, 0);
            e.setBuffer(plan_pairs.buf, plan_pairs.off, 1);
            e.setBuffer(eout_bf16.buf, eout_bf16.off, 2);
            e.setValue(GatherXArgs{ .P = total_pairs, .K = w1.cols, .topk = topk }, 3);
            e.dispatchGroups(mtl.Size.of((w1.cols / 4 + 255) / 256, total_pairs, 1), mtl.Size.of(256, 1, 1));
            bindFusedUpPipe(p.l0_mxfp4_pf_up_gathered_64x64, e, eout_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));
        } else {
            const up_64 = if (use_staged_up16) p.l0_mxfp4_pf_up_staged16_64x32 else if (use_staged_up) p.l0_mxfp4_pf_up_staged_64x64 else if (p.use_pf_moe_hreg) p.l0_mxfp4_pf_up_64x64_hreg else p.l0_mxfp4_pf_up_64x64;
            bindFusedUpPipe(if (use_64) up_64 else p.l0_mxfp4_pf_up_32x64, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
            e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(if (use_staged_up) 256 else 128, 1, 1));
        }

        if (use_down128) {
            e.setPipeline(p.l0_build_tiles_indirect);
            e.setBuffer(plan_slots.buf, plan_slots.off, 0);
            e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
            e.setBuffer(xtiles.buf, xtiles.off, 2);
            e.setBuffer(p.indirect_buf, 0, 3);
            e.setValue(L0TileIndirectArgs{
                .grid_x_up = (w1.rows + 63) / 64,
                .grid_x_down = (w2.rows + 63) / 64,
                .pad1 = 128,
            }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
            bindFusedDownPipe(p.l0_mxfp4_pf_down_staged_128x64, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
        } else {
            const dn_64 = if (use_staged_down) p.l0_mxfp4_pf_down_staged_64x64 else if (p.use_pf_moe_hreg) p.l0_mxfp4_pf_down_64x128_hreg else p.l0_mxfp4_pf_down_64x128;
            bindFusedDownPipe(if (use_64) dn_64 else p.l0_mxfp4_pf_down_32x128, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
            e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
        }
        return;
    }

    // 1. Build 16-row tile table in `xtiles` + exact indirect grid args in `p.indirect_buf`
    e.setPipeline(p.l0_build_tiles_indirect);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(xtiles.buf, xtiles.off, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(L0TileIndirectArgs{
        .grid_x_up = w1.rows / 32,
        .grid_x_down = (w2.rows + 63) / 64,
    }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    // 2. Fused Gate + Up + Clamped SwiGLU -> half `act_half` via indirect dispatch
    bindFusedUpPipe(p.l0_mxfp4_fused_up_nax, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, fusedUpArgs(w1, w3, topk, false, swiglu_limit));
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(512, 1, 1));

    // 3. Fused Down (`N=64` cols/TG) -> weighted bf16 `eout_bf16` via indirect dispatch
    bindFusedDownPipe(p.l0_mxfp4_fused_down_nax, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, fusedDownArgs(w2, false));
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(512, 1, 1));
}

/// Round-3/8/9 M5 NAX `half x device metal_fp8_e4m3_format` dense/batched decode GEMM (`R = 1..64`, single weight read, exact 0-ULP invariance).
pub fn encodeL0Fp8Blk32Dec(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    const x_stride: usize = if (b.x_row_stride != 0) b.x_row_stride else k;
    const y_stride: usize = if (b.y_row_stride != 0) b.y_row_stride else n;
    const f_idx: usize = @intFromBool(f32_out);
    if (p.use_vec16_fp8 and rows <= 64 and k % 32 == 0 and n % 8 == 0) {
        const args: L0Fp8Blk32Args = .{
            .K = k,
            .N = n,
            .R = rows,
            .x_row_stride = @intCast(x_stride),
            .y_row_stride = @intCast(y_stride),
            .pad0 = if (b.scale_guard) 4 else 0,
            .xs = b.xs,
            .ws = b.ws,
            .ss = b.ss,
            .ys = b.ys,
        };
        e.setPipeline(p.l0_fp8_blk32_vec16_dec[f_idx]);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w_fp8.buf, w_fp8.off, 1);
        e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
        e.setBuffer(y_out.buf, y_out.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, b.n, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    // Note (R44.1 microbench): nax64 (NSG=4, 16 KiB TG) wins on wide N>=16384 projections
    // like wq_b (N=32768 -> 512 TGs, used via encodeL0Fp8Blk32Nax64RopeDec), whereas
    // N=5120..8192 (wo_b/wo_a/ix_wq_b) stay 1.8x faster on nax32 (NSG=8, 160+ TGs).
    const use_dec1 = !b.scale_guard and ((k <= 2048 and (n / 32) * b.n >= 512) or (n / 32) * b.n >= 2048 or (p.use_woa_nsg4 and b.n > 1 and (n / 32) * b.n >= 256));
    if (rows <= 16) {
        const args: L0Fp8Blk32Args = .{
            .K = k,
            .N = n,
            .R = rows,
            .x_row_stride = @intCast(x_stride),
            .y_row_stride = @intCast(y_stride),
            .pad0 = if (b.scale_guard) 4 else 0,
            .xs = b.xs,
            .ws = b.ws,
            .ss = b.ss,
            .ys = b.ys,
        };
        if (p.use_nax_r1_fast and rows == 1 and !b.scale_guard) {
            e.setPipeline(if (use_dec1) p.l0_fp8_blk32_dec1_r1[f_idx] else p.l0_fp8_blk32_dec_r1[f_idx]);
        } else if (p.use_nax_r8_fast and rows >= 2 and rows <= 8 and !b.scale_guard) {
            e.setPipeline(if (use_dec1) p.l0_fp8_blk32_dec1_r8[f_idx] else p.l0_fp8_blk32_dec_r8[f_idx]);
        } else if (b.scale_guard and !f32_out) {
            e.setPipeline(p.l0_fp8_blk32_dec_guard_bf16);
        } else if (p.use_nax_r16_flat and !use_dec1 and !b.scale_guard) {
            e.setPipeline(p.l0_fp8_blk32_dec_r16_flat[f_idx]);
        } else {
            e.setPipeline(if (use_dec1) p.l0_fp8_blk32_dec1[f_idx] else p.l0_fp8_blk32_dec[f_idx]);
        }
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w_fp8.buf, w_fp8.off, 1);
        e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
        e.setBuffer(y_out.buf, y_out.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(n / 32, b.n, 1), mtl.Size.of(if (use_dec1) 128 else 256, 1, 1));
        return;
    }
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = @intCast(x_stride),
        .y_row_stride = @intCast(y_stride),
        .pad0 = if (b.scale_guard) 4 else 0,
        .xs = b.xs,
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
    };
    const use_r32_z = p.use_nax_r32_fast and !b.scale_guard and rows <= p.nax_r32_max;
    if (use_r32_z) {
        e.setPipeline(if (use_dec1) p.l0_fp8_blk32_dec1_r32[f_idx] else p.l0_fp8_blk32_dec_r32[f_idx]);
    } else {
        e.setPipeline(if (use_dec1) p.l0_fp8_blk32_dec1_wide[f_idx] else p.l0_fp8_blk32_dec_wide[f_idx]);
    }
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp8.buf, w_fp8.off, 1);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
    e.setBuffer(y_out.buf, y_out.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(n / 32, b.n, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(if (use_dec1) 128 else 256, 1, 1));
}

/// R44.1: N=64 (2-tile shared `left`, NSG=4, 1 barrier) M5 NAX FP8 decode GEMM (`R = 1..64`, 0-ULP batch-invariant).
pub fn encodeL0Fp8Blk32Nax64Dec(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    const x_stride: usize = if (b.x_row_stride != 0) b.x_row_stride else k;
    const y_stride: usize = if (b.y_row_stride != 0) b.y_row_stride else n;
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = @intCast(x_stride),
        .y_row_stride = @intCast(y_stride),
        .pad0 = if (b.scale_guard) 4 else 0,
        .xs = b.xs,
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
    };
    e.setPipeline(p.l0_fp8_blk32_nax64_dec[@intFromBool(f32_out)]);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp8.buf, w_fp8.off, 1);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
    e.setBuffer(y_out.buf, y_out.off, 3);
    e.setValue(args, 4);
    e.setBuffer(p.dummy_buf, 0, 5);
    e.setBuffer(p.dummy_buf, 0, 6);
    e.dispatchGroups(mtl.Size.of(n / 64, b.n, 1), mtl.Size.of(128, 1, 1));
}

/// R44.1: N=64 M5 NAX `wq_b` + fused exact `D=512` Q-RoPE epilogue (`R = 1..64`, 0-ULP batch-invariant, eliminates 40 rope launches + barriers).
pub fn encodeL0Fp8Blk32Nax64RopeDec(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_bf16: Ref,
    pos: Ref,
    cs_tab: Ref,
    k: u32,
    n: u32,
    rows: u32,
    positions: u32,
) void {
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = k,
        .y_row_stride = n,
        .pad0 = positions,
    };
    const use_r32_z = p.use_nax_r32_fast and rows >= 17 and rows <= p.nax_r32_max;
    e.setPipeline(if (p.use_nax_r1_fast and rows == 1)
        p.l0_fp8_blk32_nax64_rope_dec_r1_bf16
    else if (p.use_nax_r8_fast and rows >= 2 and rows <= 8)
        p.l0_fp8_blk32_nax64_rope_dec_r8_bf16
    else if (use_r32_z)
        p.l0_fp8_blk32_nax64_rope_dec_r32_bf16
    else
        p.l0_fp8_blk32_nax64_rope_dec_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp8.buf, w_fp8.off, 1);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
    e.setBuffer(y_bf16.buf, y_bf16.off, 3);
    e.setValue(args, 4);
    e.setBuffer(pos.buf, pos.off, 5);
    e.setBuffer(cs_tab.buf, cs_tab.off, 6);
    e.dispatchGroups(mtl.Size.of(n / 64, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(128, 1, 1));
}

/// Round-9 M5 NAX 16-head 64:1 MQA Flash-Attention (`sioq_dsv41_attn_pre_nax16_bf16`, 16 heads/TG, 8 KiB TG SRAM).
pub fn encodeL0Dsv41AttnPre16(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
) void {
    encodeL0Dsv41AttnPre16Rope(p, e, q, w, c, i, m, sk, cs, o, rows, heads, scale, false);
}

pub fn encodeL0Dsv41AttnPre16Rope(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
    in_reg_q_rope: bool,
) void {
    const Dsv41AttnArgs = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
    e.setPipeline(p.l0_dsv41_attn_pre_nax16_bf16);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(c.buf, c.off, 2);
    e.setBuffer(i.buf, i.off, 3);
    e.setBuffer(m.buf, m.off, 4);
    e.setBuffer(sk.buf, sk.off, 5);
    e.setBuffer(cs.buf, cs.off, 6);
    e.setBuffer(o.buf, o.off, 7);
    e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 8);
    e.dispatchGroups(mtl.Size.of(rows, (heads + 15) / 16, 1), mtl.Size.of(128, 1, 1));
}

/// Round-10 M5 NAX 32-head Single-Read 64:1 MQA Flash-Attention (`sioq_dsv41_attn_pre_nax32_bf16`, 32 heads/TG, 4.0x fewer KV device reads!).
pub fn encodeL0Dsv41AttnPre(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
) void {
    encodeL0Dsv41AttnPreRope(p, e, q, w, c, i, m, sk, cs, o, rows, heads, scale, false);
}

/// Round-19 M5 NAX 32-head Single-Read 64:1 MQA Flash-Attention with optional in-register forward `Q` RoPE (`in_reg_q_rope`).
pub fn encodeL0Dsv41AttnPreRope(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
    in_reg_q_rope: bool,
) void {
    encodeL0Dsv41AttnPreRopeEx(p, e, q, w, c, i, m, sk, cs, o, rows, heads, scale, in_reg_q_rope, true);
}

pub fn encodeL0Dsv41AttnPreRopeEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
    in_reg_q_rope: bool,
    allow_a8: bool,
) void {
    if (heads <= 16) return encodeL0Dsv41AttnPre16Rope(p, e, q, w, c, i, m, sk, cs, o, rows, heads, scale, in_reg_q_rope);
    const Dsv41AttnArgs = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
    if (p.use_attn_nax64 and heads > 32) {
        if (p.attn_flash128 != .off and rows >= 16) {
            const is_h64 = (p.attn_flash128 == .h64);
            e.setPipeline(if (is_h64) p.l0_dsv41_attn_pre_flash128_h64_bf16 else p.l0_dsv41_attn_pre_flash128_h32_bf16);
            e.setBuffer(q.buf, q.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(c.buf, c.off, 2);
            e.setBuffer(i.buf, i.off, 3);
            e.setBuffer(m.buf, m.off, 4);
            e.setBuffer(sk.buf, sk.off, 5);
            e.setBuffer(cs.buf, cs.off, 6);
            e.setBuffer(o.buf, o.off, 7);
            e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 8);
            e.setBuffer(p.dummy_buf, 0, 9);
            e.setBuffer(p.dummy_buf, 0, 10);
            if (is_h64) {
                e.dispatchGroups(mtl.Size.of(rows, (heads + 63) / 64, 1), mtl.Size.of(512, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(rows, (heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
            }
            return;
        }
        const pl = if (allow_a8 and p.prefill_a8 and p.prefill_a8_attn)
            (if (p.use_attn_a8_i8pv) p.l0_dsv41_attn_pre_nax64_a8_i8pv_bf16 else if (p.use_attn_a8_pipe) p.l0_dsv41_attn_pre_nax64_a8_pipe_bf16 else p.l0_dsv41_attn_pre_nax64_a8_bf16)
        else
            p.l0_dsv41_attn_pre_nax64_bf16;
        e.setPipeline(pl);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(c.buf, c.off, 2);
        e.setBuffer(i.buf, i.off, 3);
        e.setBuffer(m.buf, m.off, 4);
        e.setBuffer(sk.buf, sk.off, 5);
        e.setBuffer(cs.buf, cs.off, 6);
        e.setBuffer(o.buf, o.off, 7);
        e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 8);
        e.dispatchGroups(mtl.Size.of(rows, (heads + 63) / 64, 1), mtl.Size.of(512, 1, 1));
        return;
    }
    e.setPipeline(p.l0_dsv41_attn_pre_nax32_bf16);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(c.buf, c.off, 2);
    e.setBuffer(i.buf, i.off, 3);
    e.setBuffer(m.buf, m.off, 4);
    e.setBuffer(sk.buf, sk.off, 5);
    e.setBuffer(cs.buf, cs.off, 6);
    e.setBuffer(o.buf, o.off, 7);
    e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 8);
    e.dispatchGroups(mtl.Size.of(rows, (heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
}

/// R60.2c: Direct-A8-Output Prefill MLA (`sioq_dsv41_attn_pre_nax64_a8_pipe_a8out`, 0-ULP vs attn_bf16 + a8_quant!).
/// Writes `oq_i8` (`134 MiB`) + `os_f32` (`16.8 MiB`) directly, deleting `s.o` 268 MiB write + `a8_quant(s.o)`!
pub fn encodeL0Dsv41AttnPreRopeA8Out(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    oq: Ref,
    os: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
    in_reg_q_rope: bool,
) void {
    const Dsv41AttnArgs = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
    e.setPipeline(p.l0_dsv41_attn_pre_nax64_a8_pipe_a8out);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(c.buf, c.off, 2);
    e.setBuffer(i.buf, i.off, 3);
    e.setBuffer(m.buf, m.off, 4);
    e.setBuffer(sk.buf, sk.off, 5);
    e.setBuffer(cs.buf, cs.off, 6);
    e.setBuffer(oq.buf, oq.off, 7);
    e.setBuffer(os.buf, os.off, 8);
    e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 9);
    e.dispatchGroups(mtl.Size.of(rows, (heads + 63) / 64, 1), mtl.Size.of(512, 1, 1));
}

pub fn encodeL0Dsv41AttnPre32Rope(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
    in_reg_q_rope: bool,
) void {
    const Dsv41AttnArgs = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
    e.setPipeline(p.l0_dsv41_attn_pre_nax32_bf16);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(c.buf, c.off, 2);
    e.setBuffer(i.buf, i.off, 3);
    e.setBuffer(m.buf, m.off, 4);
    e.setBuffer(sk.buf, sk.off, 5);
    e.setBuffer(cs.buf, cs.off, 6);
    e.setBuffer(o.buf, o.off, 7);
    e.setValue(Dsv41AttnArgs{ .rows = rows, .heads = heads, .scale = scale, .pad = @intFromBool(in_reg_q_rope) }, 8);
    e.dispatchGroups(mtl.Size.of(rows, (heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
}

/// Lossless M5 NAX BF16 strided/batched decode GEMM (`R = 1..64`, supports `wo_a` 8-group strided batching!).
pub fn encodeL0Bf16DecStrided(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_bf16: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = if (b.x_row_stride != 0) b.x_row_stride else k,
        .y_row_stride = if (b.y_row_stride != 0) b.y_row_stride else n,
        .xs = b.xs,
        .ws = b.ws,
        .ss = 0,
        .ys = b.ys,
    };
    e.setPipeline(p.l0_bf16_nax_dec_strided[@intFromBool(f32_out)]);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(y_out.buf, y_out.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(n / 32, b.n, 1), mtl.Size.of(128, 1, 1));
}

/// Round-4 M5 NAX `bfloat x device bfloat -> float` decode GEMM (4 SGs/TG, 8 KiB TG, 1 barrier, reads 1.32 GB lm_head ONCE for R = 1..16, 0-ULP).
pub fn encodeL0Bf16DecF32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_bf16: Ref,
    y_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
) void {
    // R75.1: Single-read 256t BM=128xBN=128xBK=64 pure BF16 NAX for R > 64 (reads 1.32 GiB lm_head ONCE vs 3x in r32_z: 4.66 -> ~1.5ms, 0-ULP!)
    if (p.use_head_fast and rows > 64 and k % 32 == 0) {
        const pf_args: L0Fp8Blk32Args = .{
            .K = k,
            .N = n,
            .R = rows,
            .x_row_stride = k,
            .y_row_stride = n,
        };
        e.setPipeline(p.l0_bf16_nax_pf_ten_128x128[1]);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w_bf16.buf, w_bf16.off, 1);
        e.setBuffer(y_f32.buf, y_f32.off, 2);
        e.setValue(pf_args, 3);
        e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    const args: L0Bf16Args = .{ .K = k, .N = n, .R = rows };
    const use_r32_z = p.use_head_fast and rows >= 17 and rows <= 32;
    e.setPipeline(if (p.use_head_fast and rows <= 16)
        p.l0_bf16_nax_dec_r16_f32
    else if (use_r32_z)
        p.l0_bf16_nax_dec_r32_f32
    else
        p.l0_bf16_nax_dec_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(y_f32.buf, y_f32.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(n / 32, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(128, 1, 1));
}

/// Round-20 zero-barrier spatial M5 NAX `bfloat x device bfloat` prompt GEMM (`0-ULP` batch-invariant across all `rows = 1..4096`).
pub fn encodeL0Bf16Prompt(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_bf16: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
) void {
    const out_idx: usize = @intFromBool(f32_out);
    if (p.pf_router_fast != .off and rows >= 256 and k % 32 == 0) {
        const b_args: L0Fp8Blk32Args = .{
            .K = k,
            .N = n,
            .R = rows,
            .x_row_stride = k,
            .y_row_stride = n,
        };
        if (p.pf_router_fast == .xstg) {
            e.setPipeline(p.l0_bf16_nax_pf_xstg_128x64[out_idx]);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_bf16.buf, w_bf16.off, 1);
            e.setBuffer(y_out.buf, y_out.off, 2);
            e.setValue(b_args, 3);
            e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        e.setPipeline(p.l0_bf16_nax_pf_12k_64x128[out_idx]);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w_bf16.buf, w_bf16.off, 1);
        e.setBuffer(y_out.buf, y_out.off, 2);
        e.setValue(b_args, 3);
        e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    const args: L0Bf16Args = .{ .K = k, .N = n, .R = rows };
    const gx_big = (n + 127) / 128;
    const gy_big = (rows + 63) / 64;
    const use_big = rows > 32 and gx_big * gy_big >= 160;
    e.setPipeline(if (use_big) p.l0_bf16_nax_pf64x128[out_idx] else p.l0_bf16_nax_pf32x64[out_idx]);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(y_out.buf, y_out.off, 2);
    e.setValue(args, 3);
    if (use_big) {
        e.dispatchGroups(mtl.Size.of(gx_big, gy_big, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
    }
}

/// Round-3 M5 NAX `half x device metal_fp8_e4m3_format` prompt/prefill GEMM (zero TG memory, zero barriers, batched).
pub fn encodeL0Fp8Blk32Prompt(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    if (rows <= 64) {
        return encodeL0Fp8Blk32Dec(p, e, x_bf16, w_fp8, s_ue8m0, y_out, k, n, rows, f32_out, b);
    }
    encodeL0Fp8Blk32PfBatch(p, e, x_bf16, w_fp8, s_ue8m0, y_out, k, n, rows, f32_out, b);
}

/// R33.1: Always-spatial NAX `pf32x64`/`pf64x128` FP8 GEMM (0-ULP batch-size invariant across ALL `rows = 1..448`).
pub fn encodeL0Fp8Blk32PfBatch(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = if (b.x_row_stride != 0) b.x_row_stride else k,
        .y_row_stride = if (b.y_row_stride != 0) b.y_row_stride else n,
        .xs = b.xs,
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
    };
    const out_idx: usize = @intFromBool(f32_out);
    // R50.1/R50.3: Exact dense FP8 prompt MMA variants (256t / direct bfloat-tensor)
    switch (p.pf_fp8_mode) {
        .off => {},
        .staged256 => if (rows >= 128 and (k & 63) == 0) {
            const gx256 = (n + 63) / 64;
            const gy256 = (rows + 127) / 128;
            if (gx256 * gy256 * b.n >= 64) {
                e.setPipeline(p.l0_fp8_blk32_pf_staged256_128x64[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx256, gy256, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .hw128 => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_blk32_pf_hw_128x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .hw128x64 => if (rows >= 128) {
            const gx = (n + 63) / 64;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_blk32_pf_hw_128x64[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .bf16ten64 => {
            const gx = (n + 127) / 128;
            const gy = (rows + 63) / 64;
            if (gx * gy * b.n >= 64) {
                e.setPipeline(p.l0_fp8_blk32_pf_bf16ten_64x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(128, 1, 1));
                return;
            }
        },
        .bf16ten128 => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_blk32_pf_bf16ten_128x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .ten_half => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 63) / 64;
            e.setPipeline(p.l0_fp8_blk32_pf_ten_half[out_idx]);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(128, 1, 1));
            return;
        },
        .bf16_mirror => {
            // R76.1: Exact FP8 E4M3+UE8M0 -> BF16 dequant once + pure BF16xBF16 BK=64 swizzled NAX GEMM (mlx-serve DENSE_ROWS pattern, 100% lossless!)
            const w_bf16_bytes: usize = @as(usize, b.n) * @as(usize, n) * @as(usize, k) * 2;
            if (rows >= 512 and k % 32 == 0 and w_bf16_bytes <= fp8_bf16_mirror_bytes) {
                const w_grp_bytes: i64 = @as(i64, n) * @as(i64, k) * 2;
                const deq_args: L0Fp8Blk32Args = .{
                    .K = k,
                    .N = n,
                    .R = rows,
                    .x_row_stride = args.x_row_stride,
                    .y_row_stride = args.y_row_stride,
                    .xs = 0,
                    .ws = b.ws,
                    .ss = b.ss,
                    .ys = w_grp_bytes,
                };
                e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
                e.setBuffer(w_fp8.buf, w_fp8.off, 0);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 1);
                e.setBuffer(p.fp8_bf16_buf, 0, 2);
                e.setValue(deq_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, b.n), mtl.Size.of(256, 1, 1));

                var gemm_args = args;
                gemm_args.ws = w_grp_bytes;
                const gx128 = (n + 127) / 128;
                const gy128 = (rows + 127) / 128;
                const use_128 = gx128 * gy128 * b.n >= 40;
                e.setPipeline(if (use_128) p.l0_bf16_nax_pf_ten_128x128[out_idx] else p.l0_bf16_nax_pf_ten_64x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(p.fp8_bf16_buf, 0, 1);
                e.setBuffer(y_out.buf, y_out.off, 2);
                e.setValue(gemm_args, 3);
                if (use_128) {
                    e.dispatchGroups(mtl.Size.of(gx128, gy128, b.n), mtl.Size.of(256, 1, 1));
                } else {
                    e.dispatchGroups(mtl.Size.of(gx128, (rows + 63) / 64, b.n), mtl.Size.of(128, 1, 1));
                }
                return;
            }
        },
        .bf16_mirror_stg => {
            // R80.2 (H3): Exact FP8 E4M3+UE8M0 -> BF16 dequant once + 32 KiB TG-staged 128x128 BK=64 BF16 NAX GEMM!
            const w_bf16_bytes: usize = @as(usize, b.n) * @as(usize, n) * @as(usize, k) * 2;
            if (rows >= 512 and k % 64 == 0 and w_bf16_bytes <= fp8_bf16_mirror_bytes) {
                const w_grp_bytes: i64 = @as(i64, n) * @as(i64, k) * 2;
                const deq_args: L0Fp8Blk32Args = .{
                    .K = k,
                    .N = n,
                    .R = rows,
                    .x_row_stride = args.x_row_stride,
                    .y_row_stride = args.y_row_stride,
                    .xs = 0,
                    .ws = b.ws,
                    .ss = b.ss,
                    .ys = w_grp_bytes,
                };
                e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
                e.setBuffer(w_fp8.buf, w_fp8.off, 0);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 1);
                e.setBuffer(p.fp8_bf16_buf, 0, 2);
                e.setValue(deq_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, b.n), mtl.Size.of(256, 1, 1));

                var gemm_args = args;
                gemm_args.ws = w_grp_bytes;
                const gx128 = (n + 127) / 128;
                const gy128 = (rows + 127) / 128;
                e.setPipeline(p.l0_bf16_nax_pf_stg_128x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(p.fp8_bf16_buf, 0, 1);
                e.setBuffer(y_out.buf, y_out.off, 2);
                e.setValue(gemm_args, 3);
                e.dispatchGroups(mtl.Size.of(gx128, gy128, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .bf16_mirror_12k => {
            // Phase 4 (H3v2): Exact FP8 E4M3+UE8M0 -> BF16 dequant once + 15 KiB 2-TG/core 64x128 BK=32 SWZ=8 BF16 NAX GEMM!
            const w_bf16_bytes: usize = @as(usize, b.n) * @as(usize, n) * @as(usize, k) * 2;
            if (rows >= 512 and k % 32 == 0 and args.x_row_stride % 8 == 0 and w_bf16_bytes <= fp8_bf16_mirror_bytes) {
                const w_grp_bytes: i64 = @as(i64, n) * @as(i64, k) * 2;
                const deq_args: L0Fp8Blk32Args = .{
                    .K = k,
                    .N = n,
                    .R = rows,
                    .x_row_stride = args.x_row_stride,
                    .y_row_stride = args.y_row_stride,
                    .xs = 0,
                    .ws = b.ws,
                    .ss = b.ss,
                    .ys = w_grp_bytes,
                };
                e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
                e.setBuffer(w_fp8.buf, w_fp8.off, 0);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 1);
                e.setBuffer(p.fp8_bf16_buf, 0, 2);
                e.setValue(deq_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, b.n), mtl.Size.of(256, 1, 1));

                var gemm_args = args;
                gemm_args.ws = w_grp_bytes;
                e.setPipeline(p.l0_bf16_nax_pf_12k_64x128[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(p.fp8_bf16_buf, 0, 1);
                e.setBuffer(y_out.buf, y_out.off, 2);
                e.setValue(gemm_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 63) / 64, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .bf16_mirror_xstg => {
            // Phase 4 (H3v2): Exact FP8 E4M3+UE8M0 -> BF16 dequant once + 20 KiB DB X-staged 128x64 BK=32 SWZ=8 BF16 NAX GEMM!
            const w_bf16_bytes: usize = @as(usize, b.n) * @as(usize, n) * @as(usize, k) * 2;
            if (rows >= 512 and k % 32 == 0 and args.x_row_stride % 8 == 0 and w_bf16_bytes <= fp8_bf16_mirror_bytes) {
                const w_grp_bytes: i64 = @as(i64, n) * @as(i64, k) * 2;
                const deq_args: L0Fp8Blk32Args = .{
                    .K = k,
                    .N = n,
                    .R = rows,
                    .x_row_stride = args.x_row_stride,
                    .y_row_stride = args.y_row_stride,
                    .xs = 0,
                    .ws = b.ws,
                    .ss = b.ss,
                    .ys = w_grp_bytes,
                };
                e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
                e.setBuffer(w_fp8.buf, w_fp8.off, 0);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 1);
                e.setBuffer(p.fp8_bf16_buf, 0, 2);
                e.setValue(deq_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, b.n), mtl.Size.of(256, 1, 1));

                var gemm_args = args;
                gemm_args.ws = w_grp_bytes;
                e.setPipeline(p.l0_bf16_nax_pf_xstg_128x64[out_idx]);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(p.fp8_bf16_buf, 0, 1);
                e.setBuffer(y_out.buf, y_out.off, 2);
                e.setValue(gemm_args, 3);
                e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 127) / 128, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .hw_xstg_128x64 => if (rows >= 128 and k % 32 == 0) {
            const gx = (n + 63) / 64;
            const gy = (rows + 127) / 128;
            e.setPipeline(p.l0_fp8_blk32_pf_hw_xstg_128x64[out_idx]);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        },
        .db30k_64x128 => if (!f32_out and rows >= 128 and k % 32 == 0) {
            const gx = (n + 127) / 128;
            const gy = (rows + 63) / 64;
            e.setPipeline(p.l0_fp8_blk32_pf_db30k_64x128);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        },
        .db30k_128x64 => if (!f32_out and rows >= 128 and k % 32 == 0) {
            const gx = (n + 63) / 64;
            const gy = (rows + 127) / 128;
            e.setPipeline(p.l0_fp8_blk32_pf_db30k_128x64);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        },
        .db30k_auto => if (!f32_out and rows >= 512 and k % 32 == 0) {
            const use_128x64 = (n <= 1280 or b.n > 1);
            const gx = if (use_128x64) (n + 63) / 64 else (n + 127) / 128;
            const gy = if (use_128x64) (rows + 127) / 128 else (rows + 63) / 64;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(if (use_128x64) p.l0_fp8_blk32_pf_db30k_128x64 else p.l0_fp8_blk32_pf_db30k_64x128);
                e.setBuffer(x_bf16.buf, x_bf16.off, 0);
                e.setBuffer(w_fp8.buf, w_fp8.off, 1);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
                e.setBuffer(y_out.buf, y_out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
    }
    // R76.1 / R78.2b: Auto-selective Exact FP8 prefill:
    //   - Non-batched (`b.n == 1`, `rows >= 512`): `hw_128x64` (104.6 TF wq_b, 100.5 TF wo_b, 93.4 TF wq_a, 0-ULP!)
    //   - Strided batched `wo_a` (`b.n > 1`, `rows >= 512`): `hw_xstg_128x64` (58.5 TF vs 38.3 TF pf64x128 = 1.53x faster, 100 dB 0-ULP!)
    if (p.pf_fp8_mode == .off and p.use_pf_auto_hw128 and rows >= 512) {
        const gx = (n + 63) / 64;
        const gy = (rows + 127) / 128;
        if (b.n == 1 and gx * gy >= 40) {
            const use_wqawob_xstg = p.use_pf_auto_wqawob_xstg and k % 32 == 0 and ((k == 5120 and n <= 1280) or (k == 8192 and n == 5120));
            const use_small_n_xstg = p.use_pf_auto_small_n_xstg and k % 32 == 0 and n <= 5120;
            e.setPipeline(if (use_wqawob_xstg or use_small_n_xstg) p.l0_fp8_blk32_pf_hw_xstg_128x64[out_idx] else p.l0_fp8_blk32_pf_hw_128x64[out_idx]);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        }
        if (b.n > 1 and p.use_pf_auto_woa_xstg and k % 32 == 0 and gx * gy * b.n >= 40) {
            e.setPipeline(p.l0_fp8_blk32_pf_hw_xstg_128x64[out_idx]);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(w_fp8.buf, w_fp8.off, 1);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
            e.setBuffer(y_out.buf, y_out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    const gx_big = (n + 127) / 128;
    const gy_big = (rows + 63) / 64;
    const use_big = gx_big * gy_big * b.n >= 160;
    e.setPipeline(if (use_big) p.l0_fp8_blk32_pf64x128[out_idx] else p.l0_fp8_blk32_pf32x64[out_idx]);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp8.buf, w_fp8.off, 1);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 2);
    e.setBuffer(y_out.buf, y_out.off, 3);
    e.setValue(args, 4);
    if (use_big) {
        e.dispatchGroups(mtl.Size.of(gx_big, gy_big, b.n), mtl.Size.of(128, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, b.n), mtl.Size.of(128, 1, 1));
    }
}

/// Round-25 P6: One-time GPU converter `W_fp8 [bytes] -> W_i8 [bytes]` for 292 TFLOPS `--prompt-precision int8`.
pub fn encodeL0Fp8ToI8Convert(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    src_fp8: Ref,
    dst_i8: Ref,
    bytes: usize,
) void {
    const nvec4: u64 = @intCast(bytes / 4);
    e.setPipeline(p.l0_fp8_to_i8_convert);
    e.setBuffer(src_fp8.buf, src_fp8.off, 0);
    e.setBuffer(dst_i8.buf, dst_i8.off, 1);
    e.setValue(nvec4, 2);
    e.dispatchThreads(mtl.Size.of(@intCast(nvec4), 1, 1), mtl.Size.of(256, 1, 1));
}

/// Round-25 P6: Per-row-per-32-group `bfloat -> int8 + f32 scale` quantizer for opt-in `--prompt-precision int8` (`A8`).
pub fn encodeL0A8Quant(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    q_i8: Ref,
    s_f32: Ref,
    k: u32,
    rows: u32,
    b: Fp8Batch,
) void {
    const x_stride = if (b.x_row_stride != 0) b.x_row_stride else k;
    const args: L0A8QuantArgs = .{
        .K = k,
        .R = rows,
        .x_row_stride = x_stride,
        .q_row_stride = x_stride,
        .xs = b.xs,
        .qs = @divExact(b.xs, 2),
        .ss = @divExact(b.xs, 16), // (xs/2 bytes / 32) * 4 bytes = xs / 16
    };
    e.setPipeline(p.l0_a8_quant_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(q_i8.buf, q_i8.off, 1);
    e.setBuffer(s_f32.buf, s_f32.off, 2);
    e.setValue(args, 3);
    const groups = k / 32;
    e.dispatchGroups(mtl.Size.of((groups + 31) / 32, rows, b.n), mtl.Size.of(128, 1, 1));
}

/// Round-25 P6: Opt-in `int8 x int8 -> int32` NAX dense FP8 prompt GEMM (zero TG SRAM, zero barriers, 220-338 TFLOPS).
pub fn encodeL0Fp8A8Prompt(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q_i8: Ref,
    x_sc: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    y_out: Ref,
    k: u32,
    n: u32,
    rows: u32,
    f32_out: bool,
    b: Fp8Batch,
) void {
    const x_stride = if (b.x_row_stride != 0) b.x_row_stride else k;
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = x_stride,
        .y_row_stride = if (b.y_row_stride != 0) b.y_row_stride else n,
        .pad0 = @intCast(@divExact(b.xs, 16)),
        .xs = @divExact(b.xs, 2),
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
    };
    const out_idx: usize = @intFromBool(f32_out);
    switch (p.a8_pf_mode) {
        .off => {},
        .pf128 => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_a8_pf128x128[out_idx]);
                e.setBuffer(q_i8.buf, q_i8.off, 0);
                e.setBuffer(x_sc.buf, x_sc.off, 1);
                e.setBuffer(w_fp8.buf, w_fp8.off, 2);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
                e.setBuffer(y_out.buf, y_out.off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .ten64 => {
            const gx = (n + 127) / 128;
            const gy = (rows + 63) / 64;
            e.setPipeline(p.l0_fp8_a8_pf_ten64[out_idx]);
            e.setBuffer(q_i8.buf, q_i8.off, 0);
            e.setBuffer(x_sc.buf, x_sc.off, 1);
            e.setBuffer(w_fp8.buf, w_fp8.off, 2);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
            e.setBuffer(y_out.buf, y_out.off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(128, 1, 1));
            return;
        },
        .ten128 => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_a8_pf_ten128[out_idx]);
                e.setBuffer(q_i8.buf, q_i8.off, 0);
                e.setBuffer(x_sc.buf, x_sc.off, 1);
                e.setBuffer(w_fp8.buf, w_fp8.off, 2);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
                e.setBuffer(y_out.buf, y_out.off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
        .staged128 => if (rows >= 128) {
            const gx = (n + 127) / 128;
            const gy = (rows + 127) / 128;
            if (gx * gy * b.n >= 40) {
                e.setPipeline(p.l0_fp8_a8_pf_staged128[out_idx]);
                e.setBuffer(q_i8.buf, q_i8.off, 0);
                e.setBuffer(x_sc.buf, x_sc.off, 1);
                e.setBuffer(w_fp8.buf, w_fp8.off, 2);
                e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
                e.setBuffer(y_out.buf, y_out.off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
                return;
            }
        },
    }
    if (p.pf_fp8_mode == .hw128 and rows >= 128) {
        const gx = (n + 127) / 128;
        const gy = (rows + 127) / 128;
        if (gx * gy * b.n >= 40) {
            e.setPipeline(p.l0_fp8_a8_pf128x128[out_idx]);
            e.setBuffer(q_i8.buf, q_i8.off, 0);
            e.setBuffer(x_sc.buf, x_sc.off, 1);
            e.setBuffer(w_fp8.buf, w_fp8.off, 2);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
            e.setBuffer(y_out.buf, y_out.off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    // R57.2 / R60.1: Auto-selective A8 `ten64` (double-buffered TG-SRAM Xs + DevI8T W, 0-ULP!)
    //   - wide/batched shapes (`n >= 5120 or b.n > 1`): `ten_64x128`
    //   - narrow shapes (`n < 5120 and b.n == 1`, e.g. `wkv/wq_a/ix_wqb`): `ten_64x64` (2x TGs, half regs)
    if (p.a8_pf_mode == .off and p.use_a8_auto_ten and rows >= 256) {
        if (n >= 5120 or b.n > 1) {
            const gx = (n + 127) / 128;
            const gy = (rows + 63) / 64;
            e.setPipeline(p.l0_fp8_a8_pf_ten64[out_idx]);
            e.setBuffer(q_i8.buf, q_i8.off, 0);
            e.setBuffer(x_sc.buf, x_sc.off, 1);
            e.setBuffer(w_fp8.buf, w_fp8.off, 2);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
            e.setBuffer(y_out.buf, y_out.off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(128, 1, 1));
            return;
        } else if (p.use_a8_ten64x64 and n >= 2048) {
            const gx = (n + 63) / 64;
            const gy = (rows + 63) / 64;
            e.setPipeline(p.l0_fp8_a8_pf_ten_64x64[out_idx]);
            e.setBuffer(q_i8.buf, q_i8.off, 0);
            e.setBuffer(x_sc.buf, x_sc.off, 1);
            e.setBuffer(w_fp8.buf, w_fp8.off, 2);
            e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
            e.setBuffer(y_out.buf, y_out.off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(gx, gy, b.n), mtl.Size.of(128, 1, 1));
            return;
        }
    }
    e.setPipeline(p.l0_fp8_a8_pf64x128[out_idx]);
    e.setBuffer(q_i8.buf, q_i8.off, 0);
    e.setBuffer(x_sc.buf, x_sc.off, 1);
    e.setBuffer(w_fp8.buf, w_fp8.off, 2);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
    e.setBuffer(y_out.buf, y_out.off, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 63) / 64, b.n), mtl.Size.of(128, 1, 1));
}

/// R60.2b: Direct-A8-Output batched FP8 A8 GEMM (`wo_a -> oa_a8`, deletes `s.ob` write + `a8_quant`, 0-ULP!).
pub fn encodeL0Fp8A8PromptA8Out(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q_i8: Ref,
    x_sc: Ref,
    w_fp8: Ref,
    s_ue8m0: Ref,
    yq_i8: Ref,
    ys_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
    b: Fp8Batch,
) void {
    const x_stride = if (b.x_row_stride != 0) b.x_row_stride else k;
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = x_stride,
        .y_row_stride = if (b.y_row_stride != 0) b.y_row_stride else n,
        .pad0 = @intCast(@divExact(b.xs, 16)),
        .xs = @divExact(b.xs, 2),
        .ws = b.ws,
        .ss = b.ss,
        .ys = @divExact(b.ys, 2), // bf16 batch stride / 2 = int8 batch stride (YS stride is ys/8 in kernel)
    };
    e.setPipeline(p.l0_fp8_a8_pf_ten_64x128_a8out);
    e.setBuffer(q_i8.buf, q_i8.off, 0);
    e.setBuffer(x_sc.buf, x_sc.off, 1);
    e.setBuffer(w_fp8.buf, w_fp8.off, 2);
    e.setBuffer(s_ue8m0.buf, s_ue8m0.off, 3);
    e.setBuffer(yq_i8.buf, yq_i8.off, 4);
    e.setBuffer(ys_f32.buf, ys_f32.off, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 63) / 64, b.n), mtl.Size.of(128, 1, 1));
}

/// R60.2a: Direct-A8-Output Shared SwiGLU (`hq2_a8 -> sact_a8`, deletes `s.sact` 151 MiB/L + `a8_quant`, 0-ULP!).
pub fn encodeL0Fp8A8SwigluPromptA8Out(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q_i8: Ref,
    x_sc: Ref,
    w1_fp8: Ref,
    s1_ue8m0: Ref,
    w3_fp8: Ref,
    s3_ue8m0: Ref,
    yq_i8: Ref,
    ys_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
    swiglu_limit: f32,
) void {
    e.setPipeline(p.l0_fp8_a8_swiglu_pf_ten64_a8out);
    e.setBuffer(q_i8.buf, q_i8.off, 0);
    e.setBuffer(x_sc.buf, x_sc.off, 1);
    e.setBuffer(w1_fp8.buf, w1_fp8.off, 2);
    e.setBuffer(s1_ue8m0.buf, s1_ue8m0.off, 3);
    e.setBuffer(w3_fp8.buf, w3_fp8.off, 4);
    e.setBuffer(s3_ue8m0.buf, s3_ue8m0.off, 5);
    e.setBuffer(yq_i8.buf, yq_i8.off, 6);
    e.setBuffer(ys_f32.buf, ys_f32.off, 7);
    e.setValue(L0Fp8SwigluArgs{ .K = k, .N = n, .R = rows, .limit = swiglu_limit }, 8);
    e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
}

/// Round-25 P6: Opt-in `int8 x int8 -> int32` NAX fused `shared[0] + shared[2] + SwiGLU` prompt kernel.
pub fn encodeL0Fp8A8SwigluPrompt(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q_i8: Ref,
    x_sc: Ref,
    w1_fp8: Ref,
    s1_ue8m0: Ref,
    w3_fp8: Ref,
    s3_ue8m0: Ref,
    y_act: Ref,
    k: u32,
    n: u32,
    rows: u32,
    swiglu_limit: f32,
) void {
    e.setPipeline(if (p.use_a8_swiglu_ten64 and rows >= 256) p.l0_fp8_a8_swiglu_pf_ten64_bf16 else p.l0_fp8_a8_swiglu_pf64x64_bf16);
    e.setBuffer(q_i8.buf, q_i8.off, 0);
    e.setBuffer(x_sc.buf, x_sc.off, 1);
    e.setBuffer(w1_fp8.buf, w1_fp8.off, 2);
    e.setBuffer(s1_ue8m0.buf, s1_ue8m0.off, 3);
    e.setBuffer(w3_fp8.buf, w3_fp8.off, 4);
    e.setBuffer(s3_ue8m0.buf, s3_ue8m0.off, 5);
    e.setBuffer(y_act.buf, y_act.off, 6);
    e.setValue(L0Fp8SwigluArgs{ .K = k, .N = n, .R = rows, .limit = swiglu_limit }, 7);
    e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
}

/// Round-25 P6: Opt-in `int8 x int8 -> int32` NAX routed MXFP4 MoE (`2*fp4` exact int8, fused SwiGLU + in-reg int8 quant!).
pub fn encodeL0FusedPromptMoeA8(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    x_i8: Ref,
    x_sc: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    xtiles: Ref,
    act_i8: Ref,
    act_sc: Ref,
    eout_bf16: Ref,
    topk: u32,
    swiglu_limit: f32,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    const exc1 = if (w1.ue8m0_exc_in_aux) (w1.aux orelse w1.scales) else w1.scales;
    const exc3 = if (w3.ue8m0_exc_in_aux) (w3.aux orelse w3.scales) else w3.scales;
    const exc2 = if (w2.ue8m0_exc_in_aux) (w2.aux orelse w2.scales) else w2.scales;

    e.setPipeline(p.l0_build_tiles_indirect);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(xtiles.buf, xtiles.off, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(L0TileIndirectArgs{
        .grid_x_up = (w1.rows + 63) / 64,
        .grid_x_down = (w2.rows + 127) / 128,
        .pad1 = 64,
    }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    e.setPipeline(p.l0_mxfp4_a8_pf_up_64x64);
    e.setBuffer(x_i8.buf, x_i8.off, 0);
    e.setBuffer(x_sc.buf, x_sc.off, 1);
    e.setBuffer(w1.data.buf, w1.data.off, 2);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_words_off, 3);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_sb_off, 4);
    e.setBuffer(exc1.buf, exc1.off + w1.ue8m0_exc_off, 5);
    e.setBuffer(w3.data.buf, w3.data.off, 6);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_words_off, 7);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_sb_off, 8);
    e.setBuffer(exc3.buf, exc3.off + w3.ue8m0_exc_off, 9);
    e.setBuffer(xtiles.buf, xtiles.off, 10);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 11);
    e.setBuffer(act_i8.buf, act_i8.off, 12);
    e.setBuffer(act_sc.buf, act_sc.off, 13);
    e.setValue(fusedUpArgs(w1, w3, topk, false, swiglu_limit), 14);
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(128, 1, 1));

    e.setPipeline(p.l0_mxfp4_a8_pf_down_64x128);
    e.setBuffer(act_i8.buf, act_i8.off, 0);
    e.setBuffer(act_sc.buf, act_sc.off, 1);
    e.setBuffer(w2.data.buf, w2.data.off, 2);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_words_off, 3);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_sb_off, 4);
    e.setBuffer(exc2.buf, exc2.off + w2.ue8m0_exc_off, 5);
    e.setBuffer(xtiles.buf, xtiles.off, 6);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 7);
    e.setBuffer(route_wts.buf, route_wts.off, 8);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 9);
    e.setValue(fusedDownArgs(w2, false), 10);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
}

/// R45.1: Staged TG-SRAM `16x32x64` (`K=64`) INT8 `A8` routed MXFP4 MoE (fuses `X_bf16 -> Xs_i8` directly in `up_staged`).
pub fn encodeL0FusedPromptMoeA8Staged(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    x_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    xtiles: Ref,
    act_i8: Ref,
    act_sc: Ref,
    eout_bf16: Ref,
    topk: u32,
    swiglu_limit: f32,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    const exc1 = if (w1.ue8m0_exc_in_aux) (w1.aux orelse w1.scales) else w1.scales;
    const exc3 = if (w3.ue8m0_exc_in_aux) (w3.aux orelse w3.scales) else w3.scales;
    const exc2 = if (w2.ue8m0_exc_in_aux) (w2.aux orelse w2.scales) else w2.scales;

    e.setPipeline(p.l0_build_tiles_indirect);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(xtiles.buf, xtiles.off, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(L0TileIndirectArgs{
        .grid_x_up = (w1.rows + 63) / 64,
        .grid_x_down = (w2.rows + 63) / 64,
        .pad1 = 64,
    }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    e.setPipeline(p.l0_mxfp4_a8_pf_up_staged_64x64);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w1.data.buf, w1.data.off, 1);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_words_off, 2);
    e.setBuffer(w1.scales.buf, w1.scales.off + w1.ue8m0_sb_off, 3);
    e.setBuffer(exc1.buf, exc1.off + w1.ue8m0_exc_off, 4);
    e.setBuffer(w3.data.buf, w3.data.off, 5);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_words_off, 6);
    e.setBuffer(w3.scales.buf, w3.scales.off + w3.ue8m0_sb_off, 7);
    e.setBuffer(exc3.buf, exc3.off + w3.ue8m0_exc_off, 8);
    e.setBuffer(xtiles.buf, xtiles.off, 9);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 10);
    e.setBuffer(act_i8.buf, act_i8.off, 11);
    e.setBuffer(act_sc.buf, act_sc.off, 12);
    e.setValue(fusedUpArgs(w1, w3, topk, false, swiglu_limit), 13);
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));

    e.setPipeline(p.l0_mxfp4_a8_pf_down_staged_64x64);
    e.setBuffer(act_i8.buf, act_i8.off, 0);
    e.setBuffer(act_sc.buf, act_sc.off, 1);
    e.setBuffer(w2.data.buf, w2.data.off, 2);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_words_off, 3);
    e.setBuffer(w2.scales.buf, w2.scales.off + w2.ue8m0_sb_off, 4);
    e.setBuffer(exc2.buf, exc2.off + w2.ue8m0_exc_off, 5);
    e.setBuffer(xtiles.buf, xtiles.off, 6);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 7);
    e.setBuffer(route_wts.buf, route_wts.off, 8);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 9);
    e.setValue(fusedDownArgs(w2, false), 10);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(128, 1, 1));
}

/// Complete DeepSeek-V4.1-Flash SIOQ v5 routed MoE block:
/// `plan (slots, nslots, pairs, wts)` -> `w1` (Gate) + `w3` (Up) -> fused 2D-FWHT clamped `SwiGLU`
/// -> `w2` (Down, weighted by route weights) -> un-rotated `bf16 eout [rows * topk, hidden]` in pair order.
/// Supports BOTH 512 GiB `L0` lossless MXFP4+UE8M0 AND 256 GiB `P1` 3.00 bpw ring128/open_seg with 2D FWHT-128!
pub fn encodeMoeBlock(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    concurrent_encoder: bool,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    if (nl.usesMixedBank() or w1.tier == .mixed_expert_bank) {
        encodeMixedBankMoeBlock(p, e, nl, hn2_bf16, plan_slots, plan_nslots, plan_pairs, route_wts, eout_bf16, rows, topk, experts, swiglu_limit, concurrent_encoder);
        return;
    }
    const total_slots = rows * topk;
    const max_jobs = @min(experts, total_slots);
    const use_l0 = nl.usesL0Mxfp4() or w1.tier == .native_mxfp4;

    // 1. Convert DSV4.1 route_plan (slots, nslots, pairs, wts) -> SioqMoeJob[] + grouped_rows[] + grouped_wts_{ones,route}[]
    e.setPipeline(if (p.has_nax) p.plan_to_jobs else p.m3_plan_to_jobs);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 2);
    e.setBuffer(route_wts.buf, route_wts.off, 3);
    e.setBuffer(p.jobs_buf, 0, 4);
    e.setBuffer(p.grouped_rows_buf, 0, 5);
    e.setBuffer(p.grouped_wts_ones_buf, 0, 6);
    e.setBuffer(p.grouped_wts_route_buf, 0, 7);
    e.setValue(JobBridgeArgs{ .rows = rows, .cols = w1.cols, .topk = topk, .experts = experts, .max_jobs = max_jobs }, 8);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

    // 2. Fused bf16 -> D_R_w1 * H_128 -> half in p.x_half_buf
    encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w1.cols, w1.rotated, w1.rot_seed_right);
    if (concurrent_encoder) e.barrier();

    const jobs_ref: Ref = .{ .buf = p.jobs_buf };
    const rows_ref: Ref = .{ .buf = p.grouped_rows_buf };
    const ones_ref: Ref = .{ .buf = p.grouped_wts_ones_buf };
    const rwts_ref: Ref = .{ .buf = p.grouped_wts_route_buf };

    // 3. Gate (w1) projection -> p.gate_f32_buf
    if (use_l0) {
        encodeL0Mxfp4MoeGrouped(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
    } else {
        encodeMoeGrouped(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
    }

    // 4. Re-rotate x_in only if Up (w3) uses a distinct right rotation seed
    const same_in_rot = (w1.rotated == w3.rotated) and (!w1.rotated or w1.rot_seed_right == w3.rot_seed_right);
    if (!same_in_rot) {
        if (concurrent_encoder) e.barrier();
        encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w3.cols, w3.rotated, w3.rot_seed_right);
        if (concurrent_encoder) e.barrier();
    }

    // 5. Up (w3) projection -> p.up_f32_buf
    if (use_l0) {
        encodeL0Mxfp4MoeGrouped(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
    } else {
        encodeMoeGrouped(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
    }
    if (concurrent_encoder) e.barrier();

    // 6. Single fused kernel: unrot(w1) + unrot(w3) -> clamped fp32 SwiGLU -> rot(w2) -> half p.act_half_buf
    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(w1.rotated)) << 0) |
        (@as(u32, @intFromBool(w3.rotated)) << 1) |
        (@as(u32, @intFromBool(w2.rotated)) << 2);
    e.setPipeline(if (p.has_nax) p.rot_swiglu_rot_half else p.m3_rot_swiglu_rot_half);
    e.setBuffer(p.gate_f32_buf, 0, 0);
    e.setBuffer(p.up_f32_buf, 0, 1);
    e.setBuffer(p.act_half_buf, 0, 2);
    e.setValue(RotBridgeArgs{
        .rows = total_slots,
        .cols = w1.rows,
        .seed0 = w1.rot_seed_left,
        .seed1 = w3.rot_seed_left,
        .seed2 = w2.rot_seed_right,
        .lim = swiglu_limit,
        .flags = swiglu_flags,
    }, 3);
    e.dispatchGroups(fwhtGrid(w1.rows, total_slots), mtl.Size.of(128, 1, 1));
    if (concurrent_encoder) e.barrier();

    // 7. Down (w2) projection with SIOQ_FLAG_DIRECT_ROWS & routing weights -> p.y_f32_buf
    if (use_l0) {
        encodeL0Mxfp4MoeGrouped(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
    } else {
        encodeMoeGrouped(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
    }
    if (concurrent_encoder) e.barrier();

    // 8. Fused unrot(H_128 * D_L_w2) + f32 -> bf16 eout [total_slots, hidden] in pair order (matches combpost / combine!)
    encodeF32UnrotToBf16(p, e, .{ .buf = p.y_f32_buf }, eout_bf16, total_slots, w2.rows, w2.rotated, w2.rot_seed_left);
}

/// R46.2: Live GPU grouped dispatch for hot MXFP4 experts inside a `Tier.mixed_expert_bank` (`var_hot_v61`) tensor.
pub fn encodeL0Mxfp4MoeMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_f32: Ref,
    rows: u32,
    num_jobs: u32,
    extra_flags: u32,
) void {
    const tier_ref = w.aux orelse Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = 16,
        .flags = w.flags | extra_flags,
        .stride_expert = 0,
        .num_jobs = num_jobs,
        .global_scale = w.global_scale,
    };
    e.setPipeline(p.l0_mxfp4_moe_m16_mixed);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(tier_ref.buf, tier_ref.off, 3);
    e.setBuffer(jobs.buf, jobs.off, 4);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 5);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 6);
    e.setBuffer(c_f32.buf, c_f32.off, 7);
    e.setValue(params, 8);
    e.dispatchGroups(mtl.Size.of((w.rows + 31) / 32, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// R46.2: Live GPU grouped dispatch for cold trellis (`3.00b` / `2.50b` ring128/open) experts inside a `Tier.mixed_expert_bank`.
pub fn encodeRing128MoeMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_f32: Ref,
    rows: u32,
    num_jobs: u32,
    extra_flags: u32,
) void {
    const tier_ref = w.aux orelse Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = 16,
        .rate_q4 = w.rate_q4,
        .flags = w.flags | extra_flags,
        .stride_expert = 0,
        .num_jobs = num_jobs,
    };
    e.setPipeline(if (p.has_nax) p.moe_m16_mixed else p.m3_trellis_moe_mixed);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(jobs.buf, jobs.off, 3);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 4);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 5);
    e.setBuffer(c_f32.buf, c_f32.off, 6);
    e.setValue(params, 7);
    e.setBuffer(p.dummy_buf, 0, 8);
    e.setBuffer(tier_ref.buf, tier_ref.off, 9);
    e.dispatchGroups(mtl.Size.of((w.rows + 31) / 32, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeRing128MoeMixedM64(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_half: Ref,
    w: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_f32: Ref,
    rows: u32,
    num_jobs: u32,
    extra_flags: u32,
) void {
    const tier_ref = w.aux orelse Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w.rows,
        .K = w.cols,
        .R_tile = 64,
        .rate_q4 = w.rate_q4,
        .flags = w.flags | extra_flags,
        .stride_expert = 0,
        .num_jobs = num_jobs,
    };
    e.setPipeline(if (p.has_nax) p.moe_m64_mixed else p.m3_trellis_moe_mixed);
    e.setBuffer(a_half.buf, a_half.off, 0);
    e.setBuffer(w.data.buf, w.data.off, 1);
    e.setBuffer(w.scales.buf, w.scales.off, 2);
    e.setBuffer(jobs.buf, jobs.off, 3);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 4);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 5);
    e.setBuffer(c_f32.buf, c_f32.off, 6);
    e.setValue(params, 7);
    e.setBuffer(p.dummy_buf, 0, 8);
    e.setBuffer(tier_ref.buf, tier_ref.off, 9);
    e.dispatchGroups(mtl.Size.of((w.rows + 31) / 32, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeRing128MoeDualMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    a_gate: Ref,
    a_up: Ref,
    w1: sioq_weights.TensorView,
    w3: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    grouped_weights: Ref,
    c_gate: Ref,
    c_up: Ref,
    rows: u32,
    num_jobs: u32,
    use_m64: bool,
) void {
    const t1 = w1.aux orelse Ref{ .buf = p.dummy_buf };
    const t3 = w3.aux orelse Ref{ .buf = p.dummy_buf };
    const params: GemmParams = .{
        .M = rows,
        .N = w1.rows,
        .K = w1.cols,
        .R_tile = if (use_m64) 64 else 16,
        .rate_q4 = w1.rate_q4,
        .flags = w1.flags,
        .stride_expert = 0,
        .num_jobs = num_jobs,
    };
    e.setPipeline(if (p.has_nax) (if (use_m64) p.moe_m64_dual_mixed else p.moe_m16_dual_mixed) else p.m3_trellis_moe_dual_mixed);
    e.setBuffer(a_gate.buf, a_gate.off, 0);
    e.setBuffer(a_up.buf, a_up.off, 1);
    e.setBuffer(w1.data.buf, w1.data.off, 2);
    e.setBuffer(w1.scales.buf, w1.scales.off, 3);
    e.setBuffer(p.dummy_buf, 0, 4);
    e.setBuffer(t1.buf, t1.off, 5);
    e.setBuffer(w3.data.buf, w3.data.off, 6);
    e.setBuffer(w3.scales.buf, w3.scales.off, 7);
    e.setBuffer(p.dummy_buf, 0, 8);
    e.setBuffer(t3.buf, t3.off, 9);
    e.setBuffer(jobs.buf, jobs.off, 10);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 11);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 12);
    e.setBuffer(c_gate.buf, c_gate.off, 13);
    e.setBuffer(c_up.buf, c_up.off, 14);
    e.setValue(params, 15);
    e.dispatchGroups(mtl.Size.of(2 * ((w1.rows + 31) / 32), num_jobs, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeL0Mxfp4Vec16UpMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w1: sioq_weights.TensorView,
    w3: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    act_half: Ref,
    num_jobs: u32,
    swiglu_limit: f32,
) void {
    const t1 = w1.aux orelse Ref{ .buf = p.dummy_buf };
    const t3 = w3.aux orelse Ref{ .buf = p.dummy_buf };
    const args: MixedVec16Args = .{
        .K = w1.cols,
        .N = w1.rows,
        .num_jobs = num_jobs,
        .limit = swiglu_limit,
        .flags = w1.flags,
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_vec16_up_mixed else p.m3_mxfp4_vec16_up_mixed);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w1.data.buf, w1.data.off, 1);
    e.setBuffer(w1.scales.buf, w1.scales.off, 2);
    e.setBuffer(t1.buf, t1.off, 3);
    e.setBuffer(w3.data.buf, w3.data.off, 4);
    e.setBuffer(w3.scales.buf, w3.scales.off, 5);
    e.setBuffer(t3.buf, t3.off, 6);
    e.setBuffer(jobs.buf, jobs.off, 7);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 8);
    e.setBuffer(act_half.buf, act_half.off, 9);
    e.setValue(args, 10);
    e.dispatchGroups(mtl.Size.of((w1.rows + 7) / 8, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeL0Mxfp4Vec16DownMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_half: Ref,
    w2: sioq_weights.TensorView,
    jobs: Ref,
    grouped_weights: Ref,
    eout_bf16: Ref,
    num_jobs: u32,
) void {
    const t2 = w2.aux orelse Ref{ .buf = p.dummy_buf };
    const args: MixedVec16Args = .{
        .K = w2.cols,
        .N = w2.rows,
        .num_jobs = num_jobs,
        .limit = 0.0,
        .flags = w2.flags,
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_vec16_down_mixed else p.m3_mxfp4_vec16_down_mixed);
    e.setBuffer(act_half.buf, act_half.off, 0);
    e.setBuffer(w2.data.buf, w2.data.off, 1);
    e.setBuffer(w2.scales.buf, w2.scales.off, 2);
    e.setBuffer(t2.buf, t2.off, 3);
    e.setBuffer(jobs.buf, jobs.off, 4);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 5);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of((w2.rows + 7) / 8, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// R52.1: Fast Tier-2 `var_hot_v61` Prefill Hot-Path (`R > 32`): direct `hn2_bf16` -> fused `w1+w3+SwiGLU` -> `act_half` (0 cast, 0 bridge!).
pub fn encodeL0Mxfp4PfUpMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w1: sioq_weights.TensorView,
    w3: sioq_weights.TensorView,
    jobs: Ref,
    grouped_rows: Ref,
    act_half: Ref,
    num_jobs: u32,
    swiglu_limit: f32,
) void {
    const t1 = w1.aux orelse Ref{ .buf = p.dummy_buf };
    const t3 = w3.aux orelse Ref{ .buf = p.dummy_buf };
    const args: MixedVec16Args = .{
        .K = w1.cols,
        .N = w1.rows,
        .num_jobs = num_jobs,
        .limit = swiglu_limit,
        .flags = w1.flags,
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_pf_up_64x64_mixed else p.m3_mxfp4_pf_up_sgm32x64_mixed);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w1.data.buf, w1.data.off, 1);
    e.setBuffer(w1.scales.buf, w1.scales.off, 2);
    e.setBuffer(t1.buf, t1.off, 3);
    e.setBuffer(w3.data.buf, w3.data.off, 4);
    e.setBuffer(w3.scales.buf, w3.scales.off, 5);
    e.setBuffer(t3.buf, t3.off, 6);
    e.setBuffer(jobs.buf, jobs.off, 7);
    e.setBuffer(grouped_rows.buf, grouped_rows.off, 8);
    e.setBuffer(act_half.buf, act_half.off, 9);
    e.setValue(args, 10);
    e.dispatchGroups(mtl.Size.of((w1.rows + 63) / 64, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// R52.1: Fast Tier-2 `var_hot_v61` Prefill Hot-Path (`R > 32`): direct `act_half` -> weighted `w2` -> `eout_bf16` (0 y_f32 round-trip!).
pub fn encodeL0Mxfp4PfDownMixed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_half: Ref,
    w2: sioq_weights.TensorView,
    jobs: Ref,
    grouped_weights: Ref,
    eout_bf16: Ref,
    num_jobs: u32,
) void {
    const t2 = w2.aux orelse Ref{ .buf = p.dummy_buf };
    const args: MixedVec16Args = .{
        .K = w2.cols,
        .N = w2.rows,
        .num_jobs = num_jobs,
        .limit = 0.0,
        .flags = w2.flags,
    };
    e.setPipeline(if (p.has_nax) p.l0_mxfp4_pf_down_64x64_mixed else p.m3_mxfp4_pf_down_sgm32x64_mixed);
    e.setBuffer(act_half.buf, act_half.off, 0);
    e.setBuffer(w2.data.buf, w2.data.off, 1);
    e.setBuffer(w2.scales.buf, w2.scales.off, 2);
    e.setBuffer(t2.buf, t2.off, 3);
    e.setBuffer(jobs.buf, jobs.off, 4);
    e.setBuffer(grouped_weights.buf, grouped_weights.off, 5);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of((w2.rows + 63) / 64, num_jobs, 1), mtl.Size.of(128, 1, 1));
}

/// R46.2 / R49 / R52.1: Complete live `SIOQ v6.1` `Tier.mixed_expert_bank` (`var_hot_v61`: hot MXFP4 + mid 3.00b + cold 2.50b) MoE block!
/// Zero CPU round-trips: R49/R52.1 fast path uses direct `vec16` (R <= 32) or direct `pf_64x64` NAX (R > 32) fused
/// SwiGLU/down for hot MXFP4 experts (skipping BOTH Phase-A cast & both bridges on hot slots!), dual single-launch
/// `w1+w3` for cold trellis experts, and `M=64` for cold prompt MoE (`R>=256`).
pub fn encodeMixedBankMoeBlock(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_slots: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    eout_bf16: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    swiglu_limit: f32,
    concurrent_encoder: bool,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const w2 = nl.w2_experts.?;
    const total_slots = rows * topk;
    const max_jobs = @min(experts, total_slots);
    const tier_ref = w1.aux orelse Ref{ .buf = p.dummy_buf };

    // 1. Build SioqMoeJob[] + grouped_*[] + per-slot `slot_is_rot[]` (0 = hot MXFP4, 1 = cold trellis)
    e.setPipeline(if (p.has_nax) p.plan_to_jobs_mixed else p.m3_plan_to_jobs_mixed);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(plan_pairs.buf, plan_pairs.off, 2);
    e.setBuffer(route_wts.buf, route_wts.off, 3);
    e.setBuffer(tier_ref.buf, tier_ref.off, 4);
    e.setBuffer(p.jobs_buf, 0, 5);
    e.setBuffer(p.grouped_rows_buf, 0, 6);
    e.setBuffer(p.grouped_wts_ones_buf, 0, 7);
    e.setBuffer(p.grouped_wts_route_buf, 0, 8);
    e.setBuffer(p.slot_is_rot_buf, 0, 9);
    e.setValue(JobBridgeArgs{ .rows = rows, .cols = w1.cols, .topk = topk, .experts = experts, .max_jobs = max_jobs }, 10);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

    const jobs_ref: Ref = .{ .buf = p.jobs_buf };
    const rows_ref: Ref = .{ .buf = p.grouped_rows_buf };
    const ones_ref: Ref = .{ .buf = p.grouped_wts_ones_buf };
    const rwts_ref: Ref = .{ .buf = p.grouped_wts_route_buf };
    const same_in_rot = (w1.rotated == w3.rotated) and (!w1.rotated or w1.rot_seed_right == w3.rot_seed_right);

    if (p.use_fast_mixed and (w1.cols % 32 == 0) and (w2.cols % 32 == 0)) {
        // Empirical M5 Ultra cutoffs (R49 + R52.1):
        //   - Hot MXFP4: direct `vec16` (R <= 64) or direct `pf_64x64` NAX (R > 64) — ZERO Phase-A cast,
        //     ZERO gate/up/y_f32 round-trip, and BOTH bridges skip hot slots (`skip_hot_bit = 8`)!
        //   - Cold trellis: `m16` has 2x fewer regs/SG when `token_count <= 16`; `m64` activates at `R >= 512`!
        const use_hot_vec16 = rows <= 64;
        const use_m64_cold = rows >= 512;
        if (concurrent_encoder) e.barrier();

        // Wave 2 (Concurrent!):
        //   - Hot MXFP4: direct fused w1+w3+SwiGLU from `hn2_bf16` -> `act_half_buf` (0 cast, 0 bridge!)
        //   - Cold trellis input prep: FWHT rotate `hn2_bf16` -> `x_half_buf`
        if (use_hot_vec16) {
            encodeL0Mxfp4Vec16UpMixed(p, e, hn2_bf16, w1, w3, jobs_ref, rows_ref, .{ .buf = p.act_half_buf }, max_jobs, swiglu_limit);
        } else {
            encodeL0Mxfp4PfUpMixed(p, e, hn2_bf16, w1, w3, jobs_ref, rows_ref, .{ .buf = p.act_half_buf }, max_jobs, swiglu_limit);
        }
        encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w1.cols, w1.rotated, w1.rot_seed_right);
        if (concurrent_encoder) e.barrier();

        // Wave 3: Cold trellis w1 + w3 (single dual launch when `same_in_rot`, M64 at R>=256!)
        if (same_in_rot) {
            encodeRing128MoeDualMixed(p, e, .{ .buf = p.x_half_buf }, .{ .buf = p.x_half_buf }, w1, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, .{ .buf = p.up_f32_buf }, rows, max_jobs, use_m64_cold);
        } else {
            if (use_m64_cold) {
                encodeRing128MoeMixedM64(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
            } else {
                encodeRing128MoeMixed(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
            }
            if (concurrent_encoder) e.barrier();
            encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w3.cols, w3.rotated, w3.rot_seed_right);
            if (concurrent_encoder) e.barrier();
            if (use_m64_cold) {
                encodeRing128MoeMixedM64(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
            } else {
                encodeRing128MoeMixed(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
            }
        }
        if (concurrent_encoder) e.barrier();

        // Wave 4: Mixed SwiGLU bridge (bit 3 = 8u -> SKIPS all hot MXFP4 slots!)
        const skip_hot_bit: u32 = 8;
        const swiglu_flags: u32 =
            (@as(u32, @intFromBool(w1.rotated)) << 0) |
            (@as(u32, @intFromBool(w3.rotated)) << 1) |
            (@as(u32, @intFromBool(w2.rotated)) << 2) |
            skip_hot_bit;
        e.setPipeline(if (p.has_nax) p.rot_swiglu_rot_half_mixed else p.m3_rot_swiglu_rot_half_mixed);
        e.setBuffer(p.gate_f32_buf, 0, 0);
        e.setBuffer(p.up_f32_buf, 0, 1);
        e.setBuffer(p.act_half_buf, 0, 2);
        e.setBuffer(p.slot_is_rot_buf, 0, 3);
        e.setValue(RotBridgeArgs{
            .rows = total_slots,
            .cols = w1.rows,
            .seed0 = w1.rot_seed_left,
            .seed1 = w3.rot_seed_left,
            .seed2 = w2.rot_seed_right,
            .lim = swiglu_limit,
            .flags = swiglu_flags,
        }, 4);
        e.dispatchGroups(fwhtGrid(w1.rows, total_slots), mtl.Size.of(128, 1, 1));
        if (concurrent_encoder) e.barrier();

        // Wave 5 (Concurrent!):
        //   - Hot MXFP4: direct `vec16` (R <= 32) or direct `pf_64x64` NAX (R > 32) down -> `eout_bf16`
        //   - Cold trellis: `m16`/`m64` down -> `y_f32_buf`
        if (use_hot_vec16) {
            encodeL0Mxfp4Vec16DownMixed(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rwts_ref, eout_bf16, max_jobs);
        } else {
            encodeL0Mxfp4PfDownMixed(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rwts_ref, eout_bf16, max_jobs);
        }
        if (use_m64_cold) {
            encodeRing128MoeMixedM64(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
        } else {
            encodeRing128MoeMixed(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
        }
        if (concurrent_encoder) e.barrier();

        // Wave 6: Mixed output bridge (bit 3 = 8u -> SKIPS all hot MXFP4 slots!)
        e.setPipeline(if (p.has_nax) p.f32_unrot_to_bf16_mixed else p.m3_f32_unrot_to_bf16_mixed);
        e.setBuffer(p.y_f32_buf, 0, 0);
        e.setBuffer(eout_bf16.buf, eout_bf16.off, 1);
        e.setBuffer(p.slot_is_rot_buf, 0, 2);
        e.setValue(RotBridgeArgs{
            .rows = total_slots,
            .cols = w2.rows,
            .ldx = w2.rows,
            .ldo = w2.rows,
            .seed0 = w2.rot_seed_left,
            .flags = @as(u32, @intFromBool(w2.rotated)) | skip_hot_bit,
        }, 3);
        e.dispatchGroups(fwhtGrid(w2.rows, total_slots), mtl.Size.of(128, 1, 1));
        return;
    }

    // Legacy R46.2 path (`TF_DSV41_FAST_MIXED=0`, kept for A/B comparison)
    // 2. Phase A (Hot MXFP4 experts): raw half X -> w1 & w3
    encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w1.cols, false, 0);
    if (concurrent_encoder) e.barrier();
    encodeL0Mxfp4MoeMixed(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
    encodeL0Mxfp4MoeMixed(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
    if (concurrent_encoder) e.barrier();

    // 3. Phase B (Cold trellis 3.00b/2.50b experts): FWHT-rotated half X -> w1 & w3
    encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w1.cols, w1.rotated, w1.rot_seed_right);
    if (concurrent_encoder) e.barrier();
    encodeRing128MoeMixed(p, e, .{ .buf = p.x_half_buf }, w1, jobs_ref, rows_ref, ones_ref, .{ .buf = p.gate_f32_buf }, rows, max_jobs, 0);
    if (!same_in_rot) {
        if (concurrent_encoder) e.barrier();
        encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, w3.cols, w3.rotated, w3.rot_seed_right);
        if (concurrent_encoder) e.barrier();
    }
    encodeRing128MoeMixed(p, e, .{ .buf = p.x_half_buf }, w3, jobs_ref, rows_ref, ones_ref, .{ .buf = p.up_f32_buf }, rows, max_jobs, 0);
    if (concurrent_encoder) e.barrier();

    // 4. Phase C: Mixed SwiGLU bridge (hot MXFP4 skips FWHT; cold trellis runs unrot(w1,w3) -> SwiGLU -> rot(w2))
    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(w1.rotated)) << 0) |
        (@as(u32, @intFromBool(w3.rotated)) << 1) |
        (@as(u32, @intFromBool(w2.rotated)) << 2);
    e.setPipeline(p.rot_swiglu_rot_half_mixed);
    e.setBuffer(p.gate_f32_buf, 0, 0);
    e.setBuffer(p.up_f32_buf, 0, 1);
    e.setBuffer(p.act_half_buf, 0, 2);
    e.setBuffer(p.slot_is_rot_buf, 0, 3);
    e.setValue(RotBridgeArgs{
        .rows = total_slots,
        .cols = w1.rows,
        .seed0 = w1.rot_seed_left,
        .seed1 = w3.rot_seed_left,
        .seed2 = w2.rot_seed_right,
        .lim = swiglu_limit,
        .flags = swiglu_flags,
    }, 4);
    e.dispatchGroups(fwhtGrid(w1.rows, total_slots), mtl.Size.of(128, 1, 1));
    if (concurrent_encoder) e.barrier();

    // 5. Phase D: Down (w2) projection — hot MXFP4 + cold trellis into p.y_f32_buf (disjoint slots!)
    encodeL0Mxfp4MoeMixed(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
    encodeRing128MoeMixed(p, e, .{ .buf = p.act_half_buf }, w2, jobs_ref, rows_ref, rwts_ref, .{ .buf = p.y_f32_buf }, total_slots, max_jobs, sioq_weights.flag_direct_rows);
    if (concurrent_encoder) e.barrier();

    // 6. Phase E: Mixed output bridge (hot MXFP4 casts f32->bf16; cold trellis runs unrot(H_128*D_L_w2) -> bf16)
    e.setPipeline(p.f32_unrot_to_bf16_mixed);
    e.setBuffer(p.y_f32_buf, 0, 0);
    e.setBuffer(eout_bf16.buf, eout_bf16.off, 1);
    e.setBuffer(p.slot_is_rot_buf, 0, 2);
    e.setValue(RotBridgeArgs{
        .rows = total_slots,
        .cols = w2.rows,
        .ldx = w2.rows,
        .ldo = w2.rows,
        .seed0 = w2.rot_seed_left,
        .flags = @intFromBool(w2.rotated),
    }, 3);
    e.dispatchGroups(fwhtGrid(w2.rows, total_slots), mtl.Size.of(128, 1, 1));
}

/// Complete SIOQ v5 shared expert: `w1 + w3 -> SwiGLU -> w2 -> bf16 sout` (when shared weights live in `.sioq`).
pub fn encodeSharedExpert(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    sout_bf16: Ref,
    rows: u32,
    swiglu_limit: f32,
    concurrent_encoder: bool,
) void {
    const sw1 = nl.shared_w1.?;
    const sw3 = nl.shared_w3.?;
    const sw2 = nl.shared_w2.?;

    encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, sw1.cols, sw1.rotated, sw1.rot_seed_right);
    if (concurrent_encoder) e.barrier();

    const dispatchDense = struct {
        fn f(pp: *const Pipelines, enc: mtl.ComputeEncoder, a_h: Ref, w: sioq_weights.TensorView, out_f: Ref, r: u32) void {
            switch (w.tier) {
                .native_fp8_e4m3 => encodeL0Fp8(pp, enc, a_h, w, out_f, r),
                .native_mxfp4 => encodeL0Mxfp4(pp, enc, a_h, w, out_f, r),
                else => encodeRing128(pp, enc, a_h, w, out_f, r),
            }
        }
    }.f;

    dispatchDense(p, e, .{ .buf = p.x_half_buf }, sw1, .{ .buf = p.gate_f32_buf }, rows);
    if (sw1.rotated != sw3.rotated or (sw1.rotated and sw1.rot_seed_right != sw3.rot_seed_right)) {
        if (concurrent_encoder) e.barrier();
        encodeBf16RotToHalf(p, e, hn2_bf16, .{ .buf = p.x_half_buf }, rows, sw3.cols, sw3.rotated, sw3.rot_seed_right);
        if (concurrent_encoder) e.barrier();
    }
    dispatchDense(p, e, .{ .buf = p.x_half_buf }, sw3, .{ .buf = p.up_f32_buf }, rows);
    if (concurrent_encoder) e.barrier();

    const swiglu_flags: u32 =
        (@as(u32, @intFromBool(sw1.rotated)) << 0) |
        (@as(u32, @intFromBool(sw3.rotated)) << 1) |
        (@as(u32, @intFromBool(sw2.rotated)) << 2);
    e.setPipeline(if (p.has_nax) p.rot_swiglu_rot_half else p.m3_rot_swiglu_rot_half);
    e.setBuffer(p.gate_f32_buf, 0, 0);
    e.setBuffer(p.up_f32_buf, 0, 1);
    e.setBuffer(p.act_half_buf, 0, 2);
    e.setValue(RotBridgeArgs{
        .rows = rows,
        .cols = sw1.rows,
        .seed0 = sw1.rot_seed_left,
        .seed1 = sw3.rot_seed_left,
        .seed2 = sw2.rot_seed_right,
        .lim = swiglu_limit,
        .flags = swiglu_flags,
    }, 3);
    e.dispatchGroups(fwhtGrid(sw1.rows, rows), mtl.Size.of(128, 1, 1));
    if (concurrent_encoder) e.barrier();

    dispatchDense(p, e, .{ .buf = p.act_half_buf }, sw2, .{ .buf = p.y_f32_buf }, rows);
    if (concurrent_encoder) e.barrier();

    encodeF32UnrotToBf16(p, e, .{ .buf = p.y_f32_buf }, sout_bf16, rows, sw2.rows, sw2.rotated, sw2.rot_seed_left);
}

// =========================================================================
// P9 Concurrency & Quantized KV Attention Dispatchers ('sysk', K8V16, K4V8)
// =========================================================================

pub fn encodeAttnSysk(
    p: *const Pipelines,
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
    concurrent_encoder: bool,
) void {
    const k_splits = @max(@as(u32, 1), params.k_splits);
    var p_eff = params;
    p_eff.k_splits = k_splits;
    const gqa_group = params.num_q_heads / params.num_kv_heads;
    const seat_tiles = (params.num_seats + 15) / 16;

    e.setPipeline(p.attn_sysk_stage1);
    e.setBuffer(q_all.buf, q_all.off, 0);
    e.setBuffer(k_sysk.buf, k_sysk.off, 1);
    e.setBuffer(v_sysk.buf, v_sysk.off, 2);
    e.setBuffer(o_p.buf, o_p.off, 3);
    e.setBuffer(m_p.buf, m_p.off, 4);
    e.setBuffer(l_p.buf, l_p.off, 5);
    e.setValue(p_eff, 6);
    e.dispatchGroups(mtl.Size.of(params.num_kv_heads, gqa_group, seat_tiles * k_splits), mtl.Size.of(128, 1, 1));
    if (concurrent_encoder) e.barrier();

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

pub fn encodeAttnK8V16(p: *const Pipelines, e: mtl.ComputeEncoder, q_f16: Ref, k_i8: Ref, k_scales: Ref, v_f16: Ref, seq_lens: Ref, o_out: Ref, params: AttnParams) void {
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

pub fn encodeAttnK4V8(p: *const Pipelines, e: mtl.ComputeEncoder, q_f16: Ref, k_u4: Ref, k_scales: Ref, v_i8: Ref, v_scales: Ref, seq_lens: Ref, o_out: Ref, params: AttnParams) void {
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

pub fn encodeAttnFp16(p: *const Pipelines, e: mtl.ComputeEncoder, q_f16: Ref, k_f16: Ref, v_f16: Ref, seq_lens: Ref, o_out: Ref, params: AttnParams) void {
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
// Round-12 DFly2-B6 (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) ABI & Helpers
// =========================================================================

pub const dfly_ring_rows: usize = 256;
pub const dfly_target_layers = [3]u32{ 28, 32, 36 };

pub inline fn dflyStageOf(layer: u32) ?u32 {
    inline for (dfly_target_layers, 0..) |tl, si| {
        if (layer == tl) return @intCast(si);
    }
    return null;
}

pub const Dfly2SaveArgs = extern struct {
    p0: u32,
    rows: u32,
    stage: u32,
    stride_in: u32,
};

pub const Dfly2AskPlan = extern struct {
    win_addr: [3]u64 = .{ 0, 0, 0 },
    pool_addr: u64 = 0,
    sel_addr: u64 = 0,
    hfn_addr: u64 = 0,
    seed: u64 = 0,
    pos0: u64 = 0,
    p: u32 = 0,
    nw: u32 = 192,
    anchor: u32 = 0,
    sampled: u32 = 0,
    temp: f32 = 1.0,
    pad0: u32 = 0,
};

pub const Dfly2PrepArgs = extern struct {
    asks: u32,
    block_size: u32,
    hidden: u32,
    vocab: u32,
    mask_token: u32,
    step: u32 = 0,
    eps: f32,
    pad0: u32 = 0,
};

pub const Dfly2AttnArgs = extern struct {
    rows: u32,
    heads: u32,
    block_size: u32,
    stage: u32,
    with_block: u32,
    apply_inv_rope: u32,
    step: u32 = 0,
    scale: f32,
};

pub const Dfly2BlockGatedArgs = extern struct {
    asks: u32,
    heads: u32,
    max_asks: u32,
    step: u32,
    scale: f32,
    pad0: u32 = 0,
};

pub const Dfly2Add3Args = extern struct {
    asks: u32,
    block_size: u32,
    step: u32,
    hidden: u32,
};

pub const Dfly2TopArgs = extern struct {
    asks: u32,
    block_size: u32,
    drafts_per_ask: u32,
    vocab: u32,
};

pub const Dfly2ScoreArgs = extern struct {
    asks: u32,
    block_size: u32,
    drafts_per_ask: u32,
    draft_idx: u32,
    hidden: u32,
    vocab: u32,
};

pub const Dfly2PickArgs = extern struct {
    asks: u32,
    drafts_per_ask: u32,
    draft_idx: u32,
    vocab: u32,
    block_size: u32 = 0,
    step: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Dfly2SaveArgs) == 16);
    std.debug.assert(@sizeOf(Dfly2AskPlan) == 88);
    std.debug.assert(@sizeOf(Dfly2PrepArgs) == 32);
    std.debug.assert(@sizeOf(Dfly2AttnArgs) == 32);
    std.debug.assert(@sizeOf(Dfly2BlockGatedArgs) == 24);
    std.debug.assert(@sizeOf(Dfly2Add3Args) == 16);
    std.debug.assert(@sizeOf(Dfly2TopArgs) == 16);
    std.debug.assert(@sizeOf(Dfly2ScoreArgs) == 24);
    std.debug.assert(@sizeOf(Dfly2PickArgs) == 24);
}

pub const L0Fp8SwigluArgs = extern struct {
    K: u32,
    N: u32,
    R: u32,
    limit: f32,
};

pub const Dfly2QkvNormArgs = extern struct {
    rows: u32,
    q_dim: u32,
    kv_dim: u32,
    eps: f32,
};

pub const Dfly2HcGuqArgs = extern struct {
    asks: u32,
    hidden: u32,
    q_dim: u32,
    eps: f32,
};

pub const Dfly2KvBgateArgs = extern struct {
    rows: u32,
    in_stride: u32,
    kv_dim: u32,
    bgate_dim: u32,
    eps: f32,
    pad0: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(L0Fp8SwigluArgs) == 16);
    std.debug.assert(@sizeOf(Dfly2QkvNormArgs) == 16);
    std.debug.assert(@sizeOf(Dfly2HcGuqArgs) == 16);
    std.debug.assert(@sizeOf(Dfly2KvBgateArgs) == 24);
}

pub fn encodeL0Fp4hBlk32DecF32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp4: Ref,
    s_f16: Ref,
    y_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
) void {
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = k,
        .y_row_stride = n,
    };
    const use_r32_z = p.use_head_fast and rows >= 17 and rows <= p.nax_r32_max;
    e.setPipeline(if (rows <= 16)
        p.l0_fp4h_blk32_dec1_f32
    else if (use_r32_z)
        p.l0_fp4h_blk32_dec1_r32_f32
    else
        p.l0_fp4h_blk32_dec1_wide_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp4.buf, w_fp4.off, 1);
    e.setBuffer(s_f16.buf, s_f16.off, 2);
    e.setBuffer(y_f32.buf, y_f32.off, 3);
    e.setValue(args, 4);
    e.setBuffer(p.dummy_buf, 0, 5);
    e.setBuffer(p.dummy_buf, 0, 6);
    e.setBuffer(p.dummy_buf, 0, 7);
    e.dispatchGroups(mtl.Size.of(n / 32, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeL0Fp4hVec16DecF32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_fp4: Ref,
    s_f16: Ref,
    y_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
) void {
    if (p.has_nax and rows >= p.fp4h_nax_min) return encodeL0Fp4hBlk32DecF32(p, e, x_bf16, w_fp4, s_f16, y_f32, k, n, rows);
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = k,
        .y_row_stride = n,
    };
    e.setPipeline(if (p.has_nax) p.l0_fp4h_vec16_dec_f32 else p.m3_fp4h_vec16_dec_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_fp4.buf, w_fp4.off, 1);
    e.setBuffer(s_f16.buf, s_f16.off, 2);
    e.setBuffer(y_f32.buf, y_f32.off, 3);
    e.setValue(args, 4);
    e.setBuffer(p.dummy_buf, 0, 5);
    e.setBuffer(p.dummy_buf, 0, 6);
    e.setBuffer(p.dummy_buf, 0, 7);
    e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
}

pub const cert_indirect_off: usize = 0;
pub const cert_ok_off: usize = 256;
pub const cert_choice_off: usize = 512;      // 384 * 4 = 1,536 B -> [512..2048)
pub const cert_xnorm_off: usize = 2048;      // 384 * 4 = 1,536 B -> [2048..3584)
pub const cert_ub_out_off: usize = 4096;     // 384 * 4 = 1,536 B -> [4096..5632)
pub const cert_cand_idx_off: usize = 8192;   // 384 * 128 * 4 = 196,608 B -> [8192..204800)
pub const cert_cand_exact_off: usize = 204800; // 384 * 128 * 4 = 196,608 B -> [204800..401408)

pub inline fn certOk(p: *const Pipelines) bool {
    const ptr: [*]const u32 = @ptrCast(@alignCast(p.cert_scratch_buf.contents() + cert_ok_off));
    return ptr[0] != 0;
}

pub inline fn certChoice(p: *const Pipelines, row: usize) u32 {
    const ptr: [*]const u32 = @ptrCast(@alignCast(p.cert_scratch_buf.contents() + cert_choice_off));
    return ptr[row];
}

pub inline fn certStats(p: *const Pipelines) [2]u32 {
    const ptr: [*]const u32 = @ptrCast(@alignCast(p.cert_scratch_buf.contents() + cert_ok_off));
    return .{ ptr[1], ptr[2] };
}

/// Adaptive profitability gate: only arm `CERT_HEAD` on `R == 1` when rolling certification rate >= 75%.
pub inline fn certAdaptiveOk(p: *const Pipelines) bool {
    if (!p.has_nax) return false;
    const st = certStats(p);
    const tot = st[0] + st[1];
    if (tot < 16) return true;
    return @as(u64, st[0]) * 4 >= @as(u64, tot) * 3;
}

/// Round-17 Cauchy-Schwarz Certified Two-Stage Exact BF16 Output Head (`CERT_HEAD`):
/// - Reads `284 MiB` SLC-resident `FP4+FP16` proxy head + `1 MiB` (`128` rows/row) exact `BF16` head instead of `1.32 GB`!
/// - Zero CPU sync: on `<0.1%` near-ties (`best_exact <= ub_out`), `dispatchIndirect` launches full `l0_bf16_nax_dec_f32`!
/// Direct 16-lane / NAX INT8 output head (`rows <= 8` -> `vec16`, `rows > 8` -> `nax`, used by DSpark drafter head).
pub fn encodeL0I8hDecF32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_i8: Ref,
    s_f16: Ref,
    y_f32: Ref,
    k: u32,
    n: u32,
    rows: u32,
) void {
    const args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = k,
        .y_row_stride = n,
        .pad0 = 0,
    };
    const use_vec16 = !p.has_nax or rows <= p.i8h_vec16_max;
    const use_r32_z = p.has_nax and !use_vec16 and p.use_head_fast and rows >= 17;
    e.setPipeline(if (!p.has_nax)
        p.m3_i8h_vec16_dec_f32
    else if (use_vec16)
        p.l0_i8h_vec16_dec_f32
    else if (use_r32_z)
        p.l0_i8h_nax_dec_r32_f32
    else
        p.l0_i8h_nax_dec_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_i8.buf, w_i8.off, 1);
    e.setBuffer(s_f16.buf, s_f16.off, 2);
    e.setBuffer(y_f32.buf, y_f32.off, 3);
    e.setValue(args, 4);
    e.setBuffer(p.dummy_buf, 0, 5);
    e.setBuffer(p.dummy_buf, 0, 6);
    e.setBuffer(p.dummy_buf, 0, 7);
    e.dispatchGroups(mtl.Size.of(if (use_vec16) (n + 7) / 8 else n / 32, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeCertHead(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_bf16: Ref,
    w_fp4: Ref,
    s_f16: Ref,
    err_l2: Ref,
    y_logits: Ref,
    k: u32,
    n: u32,
    rows: u32,
    scatter_logits: bool,
) void {
    encodeCertHeadEx(p, e, x_bf16, w_bf16, w_fp4, s_f16, err_l2, y_logits, k, n, rows, scatter_logits, false);
}

pub fn encodeCertHeadEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w_bf16: Ref,
    w_proxy: Ref,
    s_f16: Ref,
    err_l2: Ref,
    y_logits: Ref,
    k: u32,
    n: u32,
    rows: u32,
    scatter_logits: bool,
    is_i8: bool,
) void {
    const cargs: CertHeadArgs = .{ .K = k, .N = n, .R = rows, .flags = @as(u32, @intFromBool(scatter_logits)) | (if (p.use_head_fast) @as(u32, 2) else 0) };
    // Stage 0: compute `x_norm[r]` + reset `cert_ok[0] = 1` & `indirect = {0, 0, 0}`
    e.setPipeline(p.cert_head_xnorm);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(p.cert_scratch_buf, cert_xnorm_off, 1);
    e.setBuffer(p.cert_scratch_buf, cert_indirect_off, 2);
    e.setBuffer(p.cert_scratch_buf, cert_ok_off, 3);
    e.setValue(cargs, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    // Stage 1: compute `ub[r, v] = W_hat_v . x_r + x_norm[r] * err_l2[v]` (+ optional `-INFINITY` init in `y_logits`)
    const ub_args: L0Fp8Blk32Args = .{
        .K = k,
        .N = n,
        .R = rows,
        .x_row_stride = k,
        .y_row_stride = n,
        .pad0 = 1 | (if (scatter_logits) @as(u32, 2) else @as(u32, 0)),
    };
    const use_vec16 = if (is_i8) (rows <= p.i8h_vec16_max) else (rows <= 5);
    const use_r32_z = !use_vec16 and p.use_head_fast and rows >= 17;
    if (is_i8) {
        e.setPipeline(if (use_vec16)
            p.l0_i8h_vec16_dec_f32
        else if (use_r32_z)
            p.l0_i8h_nax_dec_r32_f32
        else
            p.l0_i8h_nax_dec_f32);
    } else if (use_vec16) {
        e.setPipeline(p.l0_fp4h_vec16_dec_f32);
    } else {
        e.setPipeline(if (rows <= 16)
            p.l0_fp4h_blk32_dec1_f32
        else if (use_r32_z)
            p.l0_fp4h_blk32_dec1_r32_f32
        else
            p.l0_fp4h_blk32_dec1_wide_f32);
    }
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_proxy.buf, w_proxy.off, 1);
    e.setBuffer(s_f16.buf, s_f16.off, 2);
    e.setBuffer(p.cert_ub_buf, 0, 3);
    e.setValue(ub_args, 4);
    e.setBuffer(p.cert_scratch_buf, cert_xnorm_off, 5);
    e.setBuffer(err_l2.buf, err_l2.off, 6);
    e.setBuffer(y_logits.buf, y_logits.off, 7);
    e.dispatchGroups(mtl.Size.of(if (use_vec16) (n + 7) / 8 else n / 32, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(128, 1, 1));
    e.barrier();

    // Stage 2: shortlist 128 top-UB candidates (`4` per simdgroup, mod-1024 strided) + exact `ub_out[r]`
    e.setPipeline(p.cert_head_shortlist128);
    e.setBuffer(p.cert_ub_buf, 0, 0);
    e.setBuffer(p.cert_scratch_buf, cert_cand_idx_off, 1);
    e.setBuffer(p.cert_scratch_buf, cert_ub_out_off, 2);
    e.setValue(cargs, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    e.barrier();

    // Stage 3: 0-ULP exact M5 NAX `bfloat x bfloat -> float` dot products on ONLY the 128 candidates!
    e.setPipeline(p.cert_head_refine_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(p.cert_scratch_buf, cert_cand_idx_off, 2);
    e.setBuffer(p.cert_scratch_buf, cert_cand_exact_off, 3);
    e.setBuffer(y_logits.buf, y_logits.off, 4);
    e.setValue(cargs, 5);
    e.dispatchGroups(mtl.Size.of(4, rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();

    // Stage 4: verify `best_exact > ub_out[r]` for all `r`; arm `indirect` if any row needs exact full fallback
    e.setPipeline(p.cert_head_decide);
    e.setBuffer(p.cert_scratch_buf, cert_cand_idx_off, 0);
    e.setBuffer(p.cert_scratch_buf, cert_cand_exact_off, 1);
    e.setBuffer(p.cert_scratch_buf, cert_ub_out_off, 2);
    e.setBuffer(p.cert_scratch_buf, cert_choice_off, 3);
    e.setBuffer(p.cert_scratch_buf, cert_ok_off, 4);
    e.setBuffer(p.cert_scratch_buf, cert_indirect_off, 5);
    e.setValue(cargs, 6);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
    e.barrier();

    // Stage 5: zero-sync GPU fallback (`{0, 0, 0}` = 0 TGs when certified!)
    const bf_args: L0Bf16Args = .{ .K = k, .N = n, .R = rows };
    e.setPipeline(if (p.use_head_fast and rows <= 16)
        p.l0_bf16_nax_dec_r16_f32
    else if (p.use_head_fast and ((rows >= 17 and rows <= 32) or rows > 64))
        p.l0_bf16_nax_dec_r32_f32
    else
        p.l0_bf16_nax_dec_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(y_logits.buf, y_logits.off, 2);
    e.setValue(bf_args, 3);
    e.dispatchIndirect(p.cert_scratch_buf, cert_indirect_off, mtl.Size.of(128, 1, 1));
}

pub fn encodeL0Fp8SwigluDec(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w1_fp8: Ref,
    s1_ue: Ref,
    w3_fp8: Ref,
    s3_ue: Ref,
    y_act: Ref,
    k: u32,
    n: u32,
    rows: u32,
    limit: f32,
) void {
    const args: L0Fp8SwigluArgs = .{ .K = k, .N = n, .R = rows, .limit = limit };
    if (((p.use_swiglu_vec16 and rows <= 16) or (p.use_vec16_fp8 and rows <= 64)) and k % 32 == 0 and n % 8 == 0) {
        e.setPipeline(p.l0_fp8_swiglu_vec16_dec_bf16);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w1_fp8.buf, w1_fp8.off, 1);
        e.setBuffer(s1_ue.buf, s1_ue.off, 2);
        e.setBuffer(w3_fp8.buf, w3_fp8.off, 3);
        e.setBuffer(s3_ue.buf, s3_ue.off, 4);
        e.setBuffer(y_act.buf, y_act.off, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    const use_r32_z = rows >= 17 and rows <= p.nax_r32_max and p.use_nax_r32_fast;
    e.setPipeline(if (rows == 1 and p.use_nax_r1_fast)
        p.l0_fp8_swiglu_dec_r1_bf16
    else if (rows >= 2 and rows <= 8 and p.use_nax_r8_fast)
        p.l0_fp8_swiglu_dec_r8_bf16
    else if (rows <= 16 and p.use_nax_r16_flat)
        p.l0_fp8_swiglu_dec_r16_flat_bf16
    else if (use_r32_z)
        p.l0_fp8_swiglu_dec_r32_bf16
    else
        p.l0_fp8_swiglu_dec_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w1_fp8.buf, w1_fp8.off, 1);
    e.setBuffer(s1_ue.buf, s1_ue.off, 2);
    e.setBuffer(w3_fp8.buf, w3_fp8.off, 3);
    e.setBuffer(s3_ue.buf, s3_ue.off, 4);
    e.setBuffer(y_act.buf, y_act.off, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(n / 32, 1, if (use_r32_z) (rows + 31) / 32 else 1), mtl.Size.of(256, 1, 1));
}

/// Round-19 zero-barrier spatial prompt fused `w1 + w3 + Clamped SwiGLU` (`rows <= 64` -> `encodeL0Fp8SwigluDec`, `rows > 64` -> `pf32x64` / `pf64x64`).
pub fn encodeL0Fp8SwigluPrompt(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w1_fp8: Ref,
    s1_ue: Ref,
    w3_fp8: Ref,
    s3_ue: Ref,
    y_act: Ref,
    k: u32,
    n: u32,
    rows: u32,
    limit: f32,
) void {
    if (rows <= 64) {
        return encodeL0Fp8SwigluDec(p, e, x_bf16, w1_fp8, s1_ue, w3_fp8, s3_ue, y_act, k, n, rows, limit);
    }
    encodeL0Fp8SwigluPfBatch(p, e, x_bf16, w1_fp8, s1_ue, w3_fp8, s3_ue, y_act, k, n, rows, limit);
}

/// R33.1: Always-spatial NAX `pf32x64`/`pf64x64` fused SwiGLU (0-ULP batch-size invariant across ALL `rows = 1..448`).
pub fn encodeL0Fp8SwigluPfBatch(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    w1_fp8: Ref,
    s1_ue: Ref,
    w3_fp8: Ref,
    s3_ue: Ref,
    y_act: Ref,
    k: u32,
    n: u32,
    rows: u32,
    limit: f32,
) void {
    const args: L0Fp8SwigluArgs = .{ .K = k, .N = n, .R = rows, .limit = limit };
    const gx = (n + 63) / 64;
    if (p.use_bf16_swiglu_mirror and rows >= 512 and k % 64 == 0 and (@as(usize, n) * @as(usize, k) * 4) <= fp8_bf16_mirror_bytes) {
        const half_bytes: usize = @as(usize, n) * @as(usize, k) * 2;
        const deq_args: L0Fp8Blk32Args = .{ .K = k, .N = n, .R = rows, .x_row_stride = k, .y_row_stride = n };
        e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
        e.setBuffer(w1_fp8.buf, w1_fp8.off, 0);
        e.setBuffer(s1_ue.buf, s1_ue.off, 1);
        e.setBuffer(p.fp8_bf16_buf, 0, 2);
        e.setValue(deq_args, 3);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));

        e.setPipeline(p.l0_fp8_blk32_dequant_bf16);
        e.setBuffer(w3_fp8.buf, w3_fp8.off, 0);
        e.setBuffer(s3_ue.buf, s3_ue.off, 1);
        e.setBuffer(p.fp8_bf16_buf, half_bytes, 2);
        e.setValue(deq_args, 3);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));

        e.setPipeline(p.l0_bf16_swiglu_pf_ten_128x64_bf16);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(p.fp8_bf16_buf, 0, 1);
        e.setBuffer(p.fp8_bf16_buf, half_bytes, 2);
        e.setBuffer(y_act.buf, y_act.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(gx, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    if (p.use_fp8_swiglu_ten_half and rows >= 256) {
        e.setPipeline(p.l0_fp8_swiglu_pf_ten_half_64x64_bf16);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w1_fp8.buf, w1_fp8.off, 1);
        e.setBuffer(s1_ue.buf, s1_ue.off, 2);
        e.setBuffer(w3_fp8.buf, w3_fp8.off, 3);
        e.setBuffer(s3_ue.buf, s3_ue.off, 4);
        e.setBuffer(y_act.buf, y_act.off, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of(gx, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if (p.use_fp8_swiglu_hw128 and rows >= 1024 and gx * ((rows + 127) / 128) >= 64) {
        e.setPipeline(p.l0_fp8_swiglu_pf_hw128_bf16);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(w1_fp8.buf, w1_fp8.off, 1);
        e.setBuffer(s1_ue.buf, s1_ue.off, 2);
        e.setBuffer(w3_fp8.buf, w3_fp8.off, 3);
        e.setBuffer(s3_ue.buf, s3_ue.off, 4);
        e.setBuffer(y_act.buf, y_act.off, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of(gx, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    const gy_big = (rows + 63) / 64;
    const use_big = gx * gy_big >= 160;
    e.setPipeline(if (use_big) p.l0_fp8_swiglu_pf64x64_bf16 else p.l0_fp8_swiglu_pf32x64_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w1_fp8.buf, w1_fp8.off, 1);
    e.setBuffer(s1_ue.buf, s1_ue.off, 2);
    e.setBuffer(w3_fp8.buf, w3_fp8.off, 3);
    e.setBuffer(s3_ue.buf, s3_ue.off, 4);
    e.setBuffer(y_act.buf, y_act.off, 5);
    e.setValue(args, 6);
    if (use_big) {
        e.dispatchGroups(mtl.Size.of(gx, gy_big, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of(gx, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
    }
}

/// D6: 2-stage chunk-bounded exact Top-512 past `16,384` keys (0-ULP identical to `tf_topk512`!).
/// Returns `true` when encoded, `false` when caller should fall back to single-stage `tf_topk512`.
pub fn encodeTopk512Chunked(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    scores: Ref,
    visible: Ref,
    selected: Ref,
    rows: u32,
    width: u32,
) bool {
    if (!p.has_nax) return false;
    const chunk_size: u32 = 16384;
    if (width <= chunk_size or rows == 0 or rows > 384) return false;
    const num_chunks: u32 = (width + chunk_size - 1) / chunk_size;
    if (num_chunks > 16) return false;
    const args: TopkChunkArgs = .{ .width = width, .num_chunks = num_chunks, .chunk_size = chunk_size };
    e.setPipeline(p.topk512_chunk);
    e.setValue(args, 0);
    e.setBuffer(scores.buf, scores.off, 1);
    e.setBuffer(visible.buf, visible.off, 2);
    e.setBuffer(p.topk_cand_buf, 0, 3);
    e.dispatchGroups(mtl.Size.of(num_chunks, rows, 1), mtl.Size.of(1024, 1, 1));
    e.barrier();
    e.setPipeline(p.topk512_merge);
    e.setValue(args, 0);
    e.setBuffer(p.topk_cand_buf, 0, 1);
    e.setBuffer(visible.buf, visible.off, 2);
    e.setBuffer(selected.buf, selected.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    return true;
}

pub fn encodeRouteHistAccum(p: *const Pipelines, e: mtl.ComputeEncoder, plan_slots: Ref, plan_nslots: Ref, layer: u32) void {
    const rh = p.route_hist_buf orelse return;
    if (layer >= 40) return;
    e.setPipeline(if (p.has_nax) p.route_hist_accum else p.m3_route_hist_accum);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(rh, 0, 2);
    const base: u32 = layer * 384;
    e.setValue(base, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn flushRouteHist(p: *const Pipelines) void {
    const rh = p.route_hist_buf orelse return;
    const raw = std.c.getenv("TF_DSV41_ROUTE_HIST") orelse return;
    const fd = std.c.open(raw, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o644));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    const bytes = rh.contents()[0 .. 40 * 384 * 4];
    var written: usize = 0;
    while (written < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + written, bytes.len - written);
        if (n <= 0) break;
        written += @intCast(n);
    }
}

pub fn loadRefTopk512(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, sources.dsv41.topk512, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_topk512", false);
}

pub fn encodeDfly2SaveSel(p: *const Pipelines, e: mtl.ComputeEncoder, src_sel: Ref, dst_ring: mtl.Buffer, p0: u32, rows: u32, stage: u32) void {
    if (rows == 0) return;
    e.setPipeline(p.dfly2_save_sel);
    e.setBuffer(src_sel.buf, src_sel.off, 0);
    e.setBuffer(dst_ring, 0, 1);
    e.setValue(Dfly2SaveArgs{ .p0 = p0, .rows = rows, .stage = stage, .stride_in = 512 }, 2);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeDfly2SaveHfn(p: *const Pipelines, e: mtl.ComputeEncoder, src_hfn: Ref, dst_ring: mtl.Buffer, p0: u32, rows: u32, hidden: u32) void {
    if (rows == 0) return;
    e.setPipeline(p.dfly2_save_hfn);
    e.setBuffer(src_hfn.buf, src_hfn.off, 0);
    e.setBuffer(dst_ring, 0, 1);
    e.setValue(Dfly2SaveArgs{ .p0 = p0, .rows = rows, .stage = 0, .stride_in = hidden }, 2);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const IxNaxArgs = extern struct {
    rows: u32,
    keys: u32,
    start: u32,
    ratio: u32,
    chunk: u32,
    out_stride: u32,
    w_stride: u32,
    ik_stride: u32,
    mask_stride: u32,
    w_scale: f32,
};

/// R41.2: 0-ULP bit-exact M5 NAX 16x32x32 FP4 Indexer Scores (`sioq_dsv41_ix_scores_nax`).
pub fn encodeL0Dsv41IxScoresNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    qs: Ref,
    w: Ref,
    ik: Ref,
    s: Ref,
    cm: Ref,
    rows: u32,
    keys: u32,
    start: u32,
    ratio: u32,
    mask_stride: u32,
) void {
    if (rows == 0 or keys == 0) return;
    const row_groups = (rows + 63) / 64;
    const target_groups: u32 = 4000;
    const chunks_want = target_groups / row_groups + 1;
    const use_bn64 = p.use_ix_i8 and p.use_ix_bn64 and keys >= 64;
    const align_k: u32 = if (use_bn64) 64 else 32;
    const raw_chunk = @min(keys, std.math.clamp(((keys / chunks_want) + align_k - 1) / align_k * align_k, align_k, 1024));
    const args = IxNaxArgs{
        .rows = rows,
        .keys = keys,
        .start = start,
        .ratio = ratio,
        .chunk = raw_chunk,
        .out_stride = keys,
        .w_stride = 32,
        .ik_stride = 68,
        .mask_stride = mask_stride,
        .w_scale = 0x1p-6,
    };
    e.setPipeline(if (use_bn64) p.l0_dsv41_ix_scores_nax_i8_bn64 else if (p.use_ix_i8) p.l0_dsv41_ix_scores_nax_i8 else p.l0_dsv41_ix_scores_nax);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(qs.buf, qs.off, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(ik.buf, ik.off, 3);
    e.setBuffer(s.buf, s.off, 4);
    e.setBuffer(cm.buf, cm.off, 5);
    e.setValue(args, 6);
    const chunks = (keys + raw_chunk - 1) / raw_chunk;
    e.dispatchGroups(mtl.Size.of(chunks, row_groups, 1), mtl.Size.of(128, 1, 1));
}

pub const RouteNaxArgs = extern struct {
    rows: i32,
    topk: i32,
    e: u32,
    k: u32,
    ks_splits: u32,
    scale: f32,
    eps: f32,
    grid_x_vec16_up: u32 = 0,
    grid_x_vec16_down: u32 = 0,
    grid_x_nax_up: u32 = 0,
    grid_x_nax_down: u32 = 0,
    hybrid_thresh: u32 = 0,
    tile_r: u32 = 32,
    pad: u32 = 0,
};

/// R56.2 v2: Zero-spill M5 NAX 16x16x32 single-launch Gate+Route+Plan (`R <= 16`, `E <= 512`, `0-ULP` R=1..16 invariant).
pub fn encodeL0Dsv41RouteGatePlanNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits: Ref,
    bias: Ref,
    bias_vl: Ref,
    image: Ref,
    picks: Ref,
    weights: Ref,
    plan: [4]Ref,
    x: Ref,
    gate: Ref,
    sync: Ref,
    rows: u32,
    k: u32,
    experts: u32,
    topk: u32,
    scale: f32,
) void {
    encodeL0Dsv41RouteGatePlanNaxEx(p, e, logits, bias, bias_vl, image, picks, weights, plan, x, gate, sync, rows, k, experts, topk, scale, 0, 0, false);
}

pub fn encodeL0Dsv41RouteGatePlanNaxEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits: Ref,
    bias: Ref,
    bias_vl: Ref,
    image: Ref,
    picks: Ref,
    weights: Ref,
    plan: [4]Ref,
    x: Ref,
    gate: Ref,
    sync: Ref,
    rows: u32,
    k: u32,
    experts: u32,
    topk: u32,
    scale: f32,
    w1_rows: u32,
    w2_rows: u32,
    emit_hybrid: bool,
) void {
    const n_tiles = (experts + 15) / 16;
    const ks_splits: u32 = if (n_tiles >= 16) 2 else 4;
    const args: RouteNaxArgs = .{
        .rows = @intCast(rows),
        .topk = @intCast(topk),
        .e = experts,
        .k = k,
        .ks_splits = ks_splits,
        .scale = scale,
        .eps = 1e-20,
        .grid_x_vec16_up = (w1_rows + 7) / 8,
        .grid_x_vec16_down = (w2_rows + 7) / 8,
        .grid_x_nax_up = hybridGridXUp(p, w1_rows),
        .grid_x_nax_down = (w2_rows + 127) / 128,
        .hybrid_thresh = if (emit_hybrid) p.moe_hybrid_thresh else 0,
        .tile_r = hybridTileR(p),
    };
    e.setPipeline(p.l0_dsv41_route_gate_plan_nax);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(bias.buf, bias.off, 1);
    e.setBuffer(bias_vl.buf, bias_vl.off, 2);
    e.setBuffer(image.buf, image.off, 3);
    e.setBuffer(picks.buf, picks.off, 4);
    e.setBuffer(weights.buf, weights.off, 5);
    e.setBuffer(plan[0].buf, plan[0].off, 6);
    e.setBuffer(plan[1].buf, plan[1].off, 7);
    e.setBuffer(plan[2].buf, plan[2].off, 8);
    e.setBuffer(plan[3].buf, plan[3].off, 9);
    e.setBuffer(x.buf, x.off, 10);
    e.setBuffer(gate.buf, gate.off, 11);
    e.setBuffer(sync.buf, sync.off, 12);
    e.setBuffer(p.small_slots_buf, 0, 13);
    e.setBuffer(p.dec_tiles_buf, 0, 14);
    e.setBuffer(p.indirect_buf, 0, 15);
    e.setValue(args, 16);
    e.dispatchGroups(mtl.Size.of(n_tiles * ks_splits, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const RouteNaxR96Args = extern struct {
    rows: i32,
    topk: i32,
    e: u32,
    k: u32,
    scale: f32,
    eps: f32,
    grid_x_vec16_up: u32,
    grid_x_vec16_down: u32,
    grid_x_nax_up: u32,
    grid_x_nax_down: u32,
    hybrid_thresh: u32,
    tile_r: u32,
};

/// R71.3: M5 NAX 16x16x32 Gate+Route+Plan+HybridIndirect (`R = 1..96`, `E <= 384`, `topk <= 8`).
pub fn encodeL0Dsv41RouteGatePlanNaxR96(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits: Ref,
    bias: Ref,
    bias_vl: Ref,
    image: Ref,
    picks: Ref,
    weights: Ref,
    plan: [4]Ref,
    x: Ref,
    gate: Ref,
    sync: Ref,
    rows: u32,
    k: u32,
    experts: u32,
    topk: u32,
    scale: f32,
    w1_rows: u32,
    w2_rows: u32,
    emit_hybrid: bool,
) void {
    const n_tiles = (experts + 15) / 16;
    const r_slabs = (rows + 15) / 16;
    const args: RouteNaxR96Args = .{
        .rows = @intCast(rows),
        .topk = @intCast(topk),
        .e = experts,
        .k = k,
        .scale = scale,
        .eps = 1e-20,
        .grid_x_vec16_up = (w1_rows + 7) / 8,
        .grid_x_vec16_down = (w2_rows + 7) / 8,
        .grid_x_nax_up = hybridGridXUp(p, w1_rows),
        .grid_x_nax_down = (w2_rows + 127) / 128,
        .hybrid_thresh = if (emit_hybrid) p.moe_hybrid_thresh else 0,
        .tile_r = hybridTileR(p),
    };
    e.setPipeline(p.l0_dsv41_route_gate_plan_nax_r96);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(bias.buf, bias.off, 1);
    e.setBuffer(bias_vl.buf, bias_vl.off, 2);
    e.setBuffer(image.buf, image.off, 3);
    e.setBuffer(picks.buf, picks.off, 4);
    e.setBuffer(weights.buf, weights.off, 5);
    e.setBuffer(plan[0].buf, plan[0].off, 6);
    e.setBuffer(plan[1].buf, plan[1].off, 7);
    e.setBuffer(plan[2].buf, plan[2].off, 8);
    e.setBuffer(plan[3].buf, plan[3].off, 9);
    e.setBuffer(x.buf, x.off, 10);
    e.setBuffer(gate.buf, gate.off, 11);
    e.setBuffer(sync.buf, sync.off, 12);
    e.setBuffer(p.small_slots_buf, 0, 13);
    e.setBuffer(p.dec_tiles_buf, 0, 14);
    e.setBuffer(p.indirect_buf, 0, 15);
    e.setValue(args, 16);
    e.dispatchGroups(mtl.Size.of(n_tiles * r_slabs, 1, 1), mtl.Size.of(256, 1, 1));
}

/// R71.2: One-Pass M5 NAX Multi-Slot Sparse MLA Decode (`nax32` for `R < 40`, `nax64` for `R >= 40`).
pub fn encodeL0Dsv41AttnDecSegsNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    i: Ref,
    m: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    segs_ref: Ref,
    slots_ref: Ref,
    rows: u32,
    heads: u32,
    scale: f32,
) void {
    const args: extern struct { rows: u32, heads: u32, scale: f32, pad: u32 } = .{
        .rows = rows,
        .heads = heads,
        .scale = scale,
        .pad = 0,
    };
    if (p.attn_flash128 != .off and heads > 32 and rows >= 16) {
        e.setPipeline(p.l0_dsv41_attn_dec_flash128_segs_h32_bf16);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(q.buf, q.off, 1);
        e.setBuffer(q.buf, q.off, 2);
        e.setBuffer(i.buf, i.off, 3);
        e.setBuffer(m.buf, m.off, 4);
        e.setBuffer(sk.buf, sk.off, 5);
        e.setBuffer(cs.buf, cs.off, 6);
        e.setBuffer(o.buf, o.off, 7);
        e.setValue(args, 8);
        e.setBuffer(segs_ref.buf, segs_ref.off, 9);
        e.setBuffer(slots_ref.buf, slots_ref.off, 10);
        e.dispatchGroups(mtl.Size.of(rows, (heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    const use_nax64 = p.use_attn_nax64 and heads > 32 and rows >= 40;
    e.setPipeline(if (use_nax64) p.l0_dsv41_attn_dec_nax64_segs_bf16 else p.l0_dsv41_attn_dec_nax32_segs_bf16);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(q.buf, q.off, 1);
    e.setBuffer(q.buf, q.off, 2);
    e.setBuffer(i.buf, i.off, 3);
    e.setBuffer(m.buf, m.off, 4);
    e.setBuffer(sk.buf, sk.off, 5);
    e.setBuffer(cs.buf, cs.off, 6);
    e.setBuffer(o.buf, o.off, 7);
    e.setValue(args, 8);
    e.setBuffer(segs_ref.buf, segs_ref.off, 9);
    e.setBuffer(slots_ref.buf, slots_ref.off, 10);
    if (use_nax64) {
        e.dispatchGroups(mtl.Size.of(rows, (heads + 63) / 64, 1), mtl.Size.of(512, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of(rows, (heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
    }
}

pub const HcMixNaxArgs = extern struct {
    dim: u32,
    rows: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
};

/// R58.1: M5 NAX 16x32x32 Hyper-Connection Mixer (`BM=64, BK=128`, 4x fewer FN loads, 12x fewer MMA ops!).
pub fn encodeL0Dsv41HcMixNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    w: [3]Ref,
    out: [3]Ref,
    rows: u32,
    dim: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
) void {
    const pipe = switch (p.hc_nax_mode) {
        .bf16 => p.l0_dsv41_hc_mix_nax_bf16,
        .fp16 => p.l0_dsv41_hc_mix_nax_fp16,
        .off => return,
    };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w[0].buf, w[0].off, 1);
    e.setBuffer(w[1].buf, w[1].off, 2);
    e.setBuffer(w[2].buf, w[2].off, 3);
    e.setBuffer(out[0].buf, out[0].off, 4);
    e.setBuffer(out[1].buf, out[1].off, 5);
    e.setBuffer(out[2].buf, out[2].off, 6);
    e.setValue(HcMixNaxArgs{ .dim = dim, .rows = rows, .iters = iters, .eps = eps, .hc_eps = hc_eps, .alpha = alpha }, 7);
    e.dispatchGroups(mtl.Size.of((rows + 31) / 32, 1, 1), mtl.Size.of(128, 1, 1));
}

pub const FusedHcNormArgs = extern struct {
    H: u32,
    rows: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
};

/// R78.3: Fused Exact-FP32 `hc_mix` + `hc_pre` + `RMSNorm` (reads 671 MB `X` ONCE instead of twice!).
pub fn encodeL0Dsv41FusedHcMixPrenorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    w_hc: [3]Ref,
    pre_in: Ref,
    norm_w: Ref,
    out_mix: [3]Ref,
    hn_out: Ref,
    rows: u32,
    hidden: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
) void {
    e.setPipeline(p.l0_dsv41_fused_hcmix_prenorm);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w_hc[0].buf, w_hc[0].off, 1);
    e.setBuffer(w_hc[1].buf, w_hc[1].off, 2);
    e.setBuffer(w_hc[2].buf, w_hc[2].off, 3);
    e.setBuffer(pre_in.buf, pre_in.off, 4);
    e.setBuffer(norm_w.buf, norm_w.off, 5);
    e.setBuffer(out_mix[0].buf, out_mix[0].off, 6);
    e.setBuffer(out_mix[1].buf, out_mix[1].off, 7);
    e.setBuffer(out_mix[2].buf, out_mix[2].off, 8);
    e.setBuffer(hn_out.buf, hn_out.off, 9);
    e.setBuffer(p.dummy_buf, 0, 10);
    e.setBuffer(p.dummy_buf, 0, 11);
    e.setBuffer(p.dummy_buf, 0, 12);
    e.setBuffer(p.dummy_buf, 0, 13);
    e.setValue(FusedHcNormArgs{ .H = hidden, .rows = rows, .iters = iters, .eps = eps, .hc_eps = hc_eps, .alpha = alpha }, 14);
    e.dispatchGroups(mtl.Size.of((rows + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
}

/// R78.3: Fused Exact-FP32 `hc_post` + `X1` store + `hc_mix(X1)` + `hc_pre(X1)` + `RMSNorm` (deletes 671 MB `X1` read!).
pub fn encodeL0Dsv41FusedHcMixPostnorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    w_hc: [3]Ref,
    pre_in: Ref,
    norm_w: Ref,
    out_mix: [3]Ref,
    hn_out: Ref,
    br: Ref,
    po_in: Ref,
    cb_in: Ref,
    x1_out: Ref,
    rows: u32,
    hidden: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
) void {
    e.setPipeline(p.l0_dsv41_fused_hcmix_postnorm);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w_hc[0].buf, w_hc[0].off, 1);
    e.setBuffer(w_hc[1].buf, w_hc[1].off, 2);
    e.setBuffer(w_hc[2].buf, w_hc[2].off, 3);
    e.setBuffer(pre_in.buf, pre_in.off, 4);
    e.setBuffer(norm_w.buf, norm_w.off, 5);
    e.setBuffer(out_mix[0].buf, out_mix[0].off, 6);
    e.setBuffer(out_mix[1].buf, out_mix[1].off, 7);
    e.setBuffer(out_mix[2].buf, out_mix[2].off, 8);
    e.setBuffer(hn_out.buf, hn_out.off, 9);
    e.setBuffer(br.buf, br.off, 10);
    e.setBuffer(po_in.buf, po_in.off, 11);
    e.setBuffer(cb_in.buf, cb_in.off, 12);
    e.setBuffer(x1_out.buf, x1_out.off, 13);
    e.setValue(FusedHcNormArgs{ .H = hidden, .rows = rows, .iters = iters, .eps = eps, .hc_eps = hc_eps, .alpha = alpha }, 14);
    e.dispatchGroups(mtl.Size.of((rows + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const sample_cand_stride: usize = 72;
pub const sample_cand_cnt_off: usize = 0; // 384 * 4 = 1,536 B
pub const sample_cand_vals_off: usize = 4096; // 384 * 72 * 4 = 110,592 B -> [4096..114688)
pub const sample_cand_ids_off: usize = 114688; // 384 * 72 * 4 = 110,592 B -> [114688..225280)
pub const sample_cand_buf_bytes: usize = 262144; // 256 KiB shared UMA

pub const TopkCandArgs = extern struct {
    vocab: u32,
    k_want: u32,
    k_stride: u32,
    pad0: u32 = 0,
};

/// R79.2: Direct-UMA exact GPU Top-K candidate extraction after lm_head (1.85 ms -> ~0.02 ms CPU choose!).
pub fn encodeDsv41TopkCandExtract(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits: Ref,
    rows: u32,
    vocab: u32,
    k_want: u32,
) void {
    if (rows == 0 or rows > max_cert_rows or k_want == 0) return;
    const kw = @min(k_want, @as(u32, sample_cand_stride));
    e.setPipeline(if (p.has_nax) p.l0_dsv41_topk_cand_extract else p.m3_topk_cand_extract);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(p.sample_cand_buf, sample_cand_cnt_off, 1);
    e.setBuffer(p.sample_cand_buf, sample_cand_vals_off, 2);
    e.setBuffer(p.sample_cand_buf, sample_cand_ids_off, 3);
    e.setValue(TopkCandArgs{ .vocab = vocab, .k_want = kw, .k_stride = @intCast(sample_cand_stride) }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub inline fn sampleCandCount(p: *const Pipelines, row: usize) u32 {
    const ptr: [*]const u32 = @ptrCast(@alignCast(p.sample_cand_buf.contents() + sample_cand_cnt_off));
    return ptr[row];
}

pub inline fn sampleCandVals(p: *const Pipelines, row: usize, cnt: usize) []const f32 {
    const ptr: [*]const f32 = @ptrCast(@alignCast(p.sample_cand_buf.contents() + sample_cand_vals_off));
    return ptr[row * sample_cand_stride ..][0..cnt];
}

pub inline fn sampleCandIds(p: *const Pipelines, row: usize, cnt: usize) []const u32 {
    const ptr: [*]const u32 = @ptrCast(@alignCast(p.sample_cand_buf.contents() + sample_cand_ids_off));
    return ptr[row * sample_cand_stride ..][0..cnt];
}

pub const FusedCombpostHcArgs = extern struct {
    H: u32,
    rows: u32,
    slab_rows: u32,
    topk: u32,
    per_group: u32,
    groups: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
};

/// R80.1 (D3 Full mega_mhc): Fused `combpostNoTmp` + next layer `hc_mix` + slab-0 `hc_pre + RMSNorm`.
pub fn encodeL0Dsv41FusedCombpostHcMix(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    eout: Ref,
    where: Ref,
    ids: Ref,
    sout: Ref,
    x1: Ref,
    po_in: Ref,
    cb_in: Ref,
    x_out: Ref,
    next_hc_attn: [3]Ref,
    next_pre_in: Ref,
    next_attn_norm: Ref,
    next_mix_a: [3]Ref,
    next_hn: Ref,
    rows: u32,
    slab_rows: u32,
    hidden: u32,
    topk: u32,
    per_group: u32,
    groups: u32,
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
) void {
    e.setPipeline(p.l0_dsv41_fused_combpost_hcmix);
    e.setBuffer(eout.buf, eout.off, 0);
    e.setBuffer(where.buf, where.off, 1);
    e.setBuffer(ids.buf, ids.off, 2);
    e.setBuffer(sout.buf, sout.off, 3);
    e.setBuffer(x1.buf, x1.off, 4);
    e.setBuffer(po_in.buf, po_in.off, 5);
    e.setBuffer(cb_in.buf, cb_in.off, 6);
    e.setBuffer(x_out.buf, x_out.off, 7);
    e.setBuffer(next_hc_attn[0].buf, next_hc_attn[0].off, 8);
    e.setBuffer(next_hc_attn[1].buf, next_hc_attn[1].off, 9);
    e.setBuffer(next_hc_attn[2].buf, next_hc_attn[2].off, 10);
    e.setBuffer(next_pre_in.buf, next_pre_in.off, 11);
    e.setBuffer(next_attn_norm.buf, next_attn_norm.off, 12);
    e.setBuffer(next_mix_a[0].buf, next_mix_a[0].off, 13);
    e.setBuffer(next_mix_a[1].buf, next_mix_a[1].off, 14);
    e.setBuffer(next_mix_a[2].buf, next_mix_a[2].off, 15);
    e.setBuffer(next_hn.buf, next_hn.off, 16);
    e.setValue(FusedCombpostHcArgs{
        .H = hidden,
        .rows = rows,
        .slab_rows = slab_rows,
        .topk = topk,
        .per_group = per_group,
        .groups = groups,
        .iters = iters,
        .eps = eps,
        .hc_eps = hc_eps,
        .alpha = alpha,
    }, 17);
    e.dispatchGroups(mtl.Size.of((rows + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
}

/// R80.3 (H7): Whether `encodeL0FusedPromptMoeConcurrent` fast path applies for concurrent routed || shared overlap.
pub fn canUseConcurrentPromptMoe(p: *const Pipelines, nl: *const sioq_weights.Layer, rows: u32) bool {
    if (!p.has_nax or !p.use_pf_concurrent_moe or rows < 256 or !p.use_pf_moe_staged) return false;
    if (p.pf_moe_256 != .rfuse128 and p.pf_moe_256 != .rfuse128_lpt and p.pf_moe_256 != .rfuse128x64 and p.pf_moe_256 != .pair128_swz32) return false;
    if (p.use_pf_moe_hreg or p.use_pf_moe_up_staged or p.use_pf_moe_up_staged16 or p.use_pf_moe_gathered_up or p.use_pf_moe_down128) return false;
    const w1 = nl.w1_experts orelse return false;
    const w3 = nl.w3_experts orelse return false;
    const w2 = nl.w2_experts orelse return false;
    const all_rm = (w1.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w3.flags & sioq_weights.flag_row_major_fp4) != 0 and
        (w2.flags & sioq_weights.flag_row_major_fp4) != 0;
    return all_rm and (w1.cols % 64 == 0) and (w1.rows % 64 == 0) and (w2.cols % 64 == 0) and (w2.rows % 64 == 0);
}

/// R80.3 (H7): Build indirect tiles on serial encoder, then execute routed Up || shared SwiGLU and routed Down || shared[1] concurrently!
pub fn encodeL0FusedPromptMoeBuildTiles(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    plan_slots: Ref,
    plan_nslots: Ref,
    xtiles: Ref,
) void {
    const w1 = nl.w1_experts.?;
    const w2 = nl.w2_experts.?;
    const use_lpt = p.pf_moe_256 == .rfuse128_lpt;
    e.setPipeline(p.l0_build_tiles_indirect);
    e.setBuffer(plan_slots.buf, plan_slots.off, 0);
    e.setBuffer(plan_nslots.buf, plan_nslots.off, 1);
    e.setBuffer(xtiles.buf, xtiles.off, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(L0TileIndirectArgs{
        .grid_x_up = if (p.pf_moe_256 == .rfuse128x64) (w1.rows + 63) / 64 else (w1.rows + 31) / 32,
        .grid_x_down = (w2.rows + 63) / 64,
        .pad0 = @as(u32, 3) | (if (use_lpt) @as(u32, 4) else 0),
        .pad1 = 128,
    }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeL0FusedPromptMoeUpOnly(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    hn2_bf16: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    xtiles: Ref,
    act_half: Ref,
    topk: u32,
    swiglu_limit: f32,
) void {
    const w1 = nl.w1_experts.?;
    const w3 = nl.w3_experts.?;
    const up_args = fusedUpArgs(w1, w3, topk, false, swiglu_limit);
    const up_pipe = switch (p.pf_moe_256) {
        .pair128_swz32 => p.l0_mxfp4_pf_up_staged256_pair_128x32_swz32,
        .rfuse128x64 => p.l0_mxfp4_pf_up_staged256_rfuse_128x64_swz32,
        else => p.l0_mxfp4_pf_up_staged256_rfuse_128x32_swz32,
    };
    bindFusedUpPipe(up_pipe, e, hn2_bf16, w1, w3, xtiles, plan_nslots, plan_pairs, act_half, up_args);
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
}

pub fn encodeL0FusedPromptMoeDownOnly(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    nl: *const sioq_weights.Layer,
    act_half: Ref,
    plan_nslots: Ref,
    plan_pairs: Ref,
    route_wts: Ref,
    xtiles: Ref,
    eout_bf16: Ref,
) void {
    const w2 = nl.w2_experts.?;
    const dn_args = fusedDownArgs(w2, false);
    bindFusedDownPipe(p.l0_mxfp4_pf_down_staged256_128x64_swz32, e, act_half, w2, xtiles, plan_nslots, plan_pairs, route_wts, eout_bf16, dn_args);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
}

test "DeepSeek-V4.1 SIOQ Metal 4.1 ABI, TM routing, and P9 adaptive r_verify" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(GemmParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(Ue8m0Dict));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeJob));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(RotBridgeArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(JobBridgeArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(AttnParams));
    try std.testing.expectEqual(@as(usize, 0), Pipelines.tmIdx(16));
    try std.testing.expectEqual(@as(usize, 1), Pipelines.tmIdx(32));
    try std.testing.expectEqual(@as(usize, 2), Pipelines.tmIdx(64));
    try std.testing.expectEqual(@as(u32, 8), rVerify(1));
    try std.testing.expectEqual(@as(u32, 4), rVerify(4));
    try std.testing.expectEqual(@as(u32, 1), rVerify(16));
}
