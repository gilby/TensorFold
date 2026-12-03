//! Hardware-aware SIOQ v5 profile selector and binary-GiB residency planner for
//! Apple M5 Ultra (512 GiB & 256 GiB) and generic Apple Silicon hosts across
//! GLM-5.3-Flash and DeepSeek-V4.1-Flash.
const std = @import("std");
const builtin = @import("builtin");
const fmt = @import("sioq_format");

pub const gib: f64 = 1024.0 * 1024.0 * 1024.0;
pub const l0_mxfp4_packed_bpw: f64 = 4.0720; // 4.000 bpw FP4 codes + 0.072 bpw Top-3 popcount UE8M0
pub const tile_scale_bpw: f64 = 0.001; // 1 fp16 scale per 128x128 tile
pub const oq4e_glm_baseline_gib: f64 = 173.38; // GLM-5.3-Flash oQ4e resident baseline for comparison

pub const HardwareTier = enum {
    m5_ultra_512g,
    m5_ultra_256g,
    generic,
};

pub const ModelKind = enum {
    glm_53_flash,
    deepseek_v41_flash,
};

pub const EngramMode = enum {
    none,
    resident_tans, // 512 GiB: full tANS Engram resident in unified RAM (0 NVMe I/O)
    nvme_tans_qd8, // 256 GiB: QD=8 async NVMe tANS row-framed lookup (~0.61 ms/layer)
};

pub const KvQuant = enum {
    fp16,
    k8v16, // Group-32 INT8 key + FP16 value decode attention
    k4v8, // Group-32 INT4 key + INT8 value decode attention (high-concurrency / long-context)
};

/// Default Split-K partition count for P9 shared `'sysk'` prefix attention.
pub const default_sysk_k_splits: u32 = 8;

/// Adaptive speculative verification depth `r_verify(c)` for concurrency `c` seats.
/// Keeps total active verify rows `c * r_verify(c)` aligned to Apple M5 NAX `M=16` tiles
/// while preventing speculative draft overhead from spilling past optimal latency at high concurrency.
pub fn rVerify(concurrency: u32, model: ModelKind) u32 {
    const c = @max(concurrency, 1);
    const max_r: u32 = switch (model) {
        .glm_53_flash => 16, // DFlash2 up to 16 verify rows (15 drafts + 1 anchor)
        .deepseek_v41_flash => 8, // DSpark block=7 + 1 anchor
    };
    const per_seat: u32 = @max(@as(u32, 1), 16 / c);
    return @min(max_r, per_seat);
}

/// Adaptive speculative draft token count `r_verify(c) - 1` per seat at concurrency `c`.
pub fn draftTokens(concurrency: u32, model: ModelKind) u32 {
    return rVerify(concurrency, model) - 1;
}

pub const HardwareSpec = struct {
    tier: HardwareTier,
    ram_gib: f64,
    wired_limit_gib: f64,
    bandwidth_gbs: f64,
    gpu_cores: u32,

    pub fn maxBufferGib(self: HardwareSpec) f64 {
        return 0.75 * self.wired_limit_gib;
    }

    pub fn shardCapBytes(self: HardwareSpec) u64 {
        const cap_gib = @min(@as(f64, 16.0), self.maxBufferGib());
        return @intFromFloat(cap_gib * gib);
    }
};

pub const ResidencyBudget = struct {
    backbone_weights_gib: f64,
    mtp_weights_gib: f64,
    non_expert_gib: f64,
    engram_resident_gib: f64,
    drafter_gib: f64,
    kv_cache_gib: f64,
    wired_limit_gib: f64,

    pub fn weightsResidentGib(self: ResidencyBudget) f64 {
        return self.backbone_weights_gib + self.mtp_weights_gib + self.non_expert_gib + self.engram_resident_gib;
    }

    pub fn totalWiredGib(self: ResidencyBudget) f64 {
        return self.weightsResidentGib() + self.drafter_gib + self.kv_cache_gib;
    }

    pub fn headroomGib(self: ResidencyBudget) f64 {
        return self.wired_limit_gib - self.totalWiredGib();
    }

    pub fn fitsWiredLimit(self: ResidencyBudget) bool {
        return self.totalWiredGib() <= self.wired_limit_gib;
    }
};

pub const ProfilePlan = struct {
    hardware: HardwareSpec,
    model: ModelKind,
    profile: fmt.Profile,
    backbone_tier: fmt.Tier,
    non_expert_tier: fmt.Tier,
    backbone_rate: ?fmt.RateQ4,
    mtp_lossless: bool,
    engram_mode: EngramMode,
    nvme_qd: u32,
    nvme_ms_per_layer: f64,
    decode_expert_grouping: bool,
    kv_seats_min: u32,
    kv_seats_max: u32,
    kv_context_tokens: u32,
    kv_quant: KvQuant = .k8v16,
    sysk_k_splits: u32 = default_sysk_k_splits,
    budget: ResidencyBudget,

    pub fn verifyDepth(self: ProfilePlan, active_seats: u32) u32 {
        return rVerify(active_seats, self.model);
    }

    pub fn draftDepth(self: ProfilePlan, active_seats: u32) u32 {
        return draftTokens(active_seats, self.model);
    }
};

/// Exact binary GiB for `params_billions` * 1e9 weights at `bpw` bits/weight.
pub fn paramsBToGib(params_billions: f64, bpw: f64) f64 {
    return (params_billions * 1.0e9 * bpw) / (8.0 * gib);
}

pub fn hardwareSpec(tier: HardwareTier) HardwareSpec {
    return switch (tier) {
        .m5_ultra_512g => .{
            .tier = .m5_ultra_512g,
            .ram_gib = 512.0,
            .wired_limit_gib = 480.0,
            .bandwidth_gbs = 1229.0,
            .gpu_cores = 80,
        },
        .m5_ultra_256g => .{
            .tier = .m5_ultra_256g,
            .ram_gib = 256.0,
            .wired_limit_gib = 243.2,
            .bandwidth_gbs = 1229.0,
            .gpu_cores = 80,
        },
        .generic => .{
            .tier = .generic,
            .ram_gib = 128.0,
            .wired_limit_gib = 116.0,
            .bandwidth_gbs = 614.4,
            .gpu_cores = 40,
        },
    };
}

/// Classify a host by physical RAM bytes (and whether an Ultra-class GPU is present).
pub fn detectHardware(ram_bytes: u64, is_ultra: bool) HardwareTier {
    const ram_gib = @as(f64, @floatFromInt(ram_bytes)) / gib;
    if (is_ultra and ram_gib >= 448.0) return .m5_ultra_512g;
    if (is_ultra and ram_gib >= 224.0) return .m5_ultra_256g;
    if (ram_gib >= 448.0) return .m5_ultra_512g;
    if (ram_gib >= 224.0) return .m5_ultra_256g;
    return .generic;
}

/// Query macOS `hw.memsize` via sysctl (returns `.generic` on non-macOS hosts).
pub fn detectHost(gpu_name: ?[]const u8) HardwareTier {
    const is_ultra = if (gpu_name) |n| std.mem.indexOf(u8, n, "Ultra") != null else false;
    if (builtin.os.tag == .macos) {
        var mem: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and mem > 0) {
            return detectHardware(mem, is_ultra);
        }
    }
    return .generic;
}

/// Select the canonical SIOQ v6 execution & residency plan for `(model, tier)`:
/// - DeepSeek-V4.1-Flash 512 GiB: L0 v6 (I8Head 703 MiB + DRAFT_FP4 3.22 GiB + exact wo_a MXFP8 -1.29 GiB + MADV_WILLNEED NVMe Engram)
/// - DeepSeek-V4.1-Flash 256 GiB: Histogram-guided 3-tier mixed (15% MXFP4 + 25% 3.00b + 60% 2.50b = 2.862 avg / 3.846 active bpw, +2.55 dB vs EXL3)
/// - GLM-5.3-Flash: delegates to `select`.
pub fn selectV6(model: ModelKind, tier: HardwareTier) ProfilePlan {
    const hw = hardwareSpec(tier);
    return switch (model) {
        .deepseek_v41_flash => switch (tier) {
            .m5_ultra_512g => blk: {
                const backbone = paramsBToGib(543.582, l0_mxfp4_packed_bpw); // 257.69 GiB
                const mtp = paramsBToGib(13.590, l0_mxfp4_packed_bpw) * 0.50; // 3.22 GiB DRAFT_FP4
                const non_exp = 10.45 - 1.29 + 0.687; // 9.85 GiB (exact wo_a MXFP8 + permanent I8Head)
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .l0_lossless,
                    .backbone_tier = .native_mxfp4,
                    .non_expert_tier = .native_fp8_e4m3,
                    .backbone_rate = null,
                    .mtp_lossless = true,
                    .engram_mode = .nvme_tans_qd8,
                    .nvme_qd = 8,
                    .nvme_ms_per_layer = 0.14, // MADV_WILLNEED ahead-prefetch
                    .decode_expert_grouping = true,
                    .kv_seats_min = 1,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 1048576,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = mtp,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.0,
                        .kv_cache_gib = 2.67,
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
            .m5_ultra_256g, .generic => blk: {
                // Histogram-guided 3-tier mixed: 15% MXFP4 + 25% 3.00b + 60% 2.50b = 2.862 bpw avg (3.846 active)
                const mixed_bpw = 0.15 * l0_mxfp4_packed_bpw + 0.25 * 3.001 + 0.60 * 2.501;
                const backbone = paramsBToGib(543.582, mixed_bpw); // 181.09 GiB
                const mtp = paramsBToGib(13.590, l0_mxfp4_packed_bpw) * 0.50; // 3.22 GiB DRAFT_FP4
                const non_exp = 10.45 - 1.29 + 0.687; // 9.85 GiB
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .p1_mixed_v6,
                    .backbone_tier = .mixed_expert_bank,
                    .non_expert_tier = .native_fp8_e4m3,
                    .backbone_rate = .r300,
                    .mtp_lossless = true,
                    .engram_mode = .nvme_tans_qd8,
                    .nvme_qd = 8,
                    .nvme_ms_per_layer = 0.14,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 1,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 1048576,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = mtp,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.0,
                        .kv_cache_gib = 2.67,
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
        },
        .glm_53_flash => select(model, tier),
    };
}

/// Select the canonical SIOQ v5 execution & residency plan for `(model, tier)`.
pub fn select(model: ModelKind, tier: HardwareTier) ProfilePlan {
    const hw = hardwareSpec(tier);
    return switch (model) {
        .deepseek_v41_flash => switch (tier) {
            .m5_ultra_512g => blk: {
                // L0 lossless: FP8 + MXFP4 + packed UE8M0 + resident tANS Engram (~433.0 GiB), 0 NVMe I/O, 1M+ CSA2 KV
                const backbone = paramsBToGib(543.582, l0_mxfp4_packed_bpw); // 257.69 GiB
                const mtp = paramsBToGib(13.590, l0_mxfp4_packed_bpw); // 6.44 GiB
                const non_exp = 10.45;
                const engram_tans = 158.42; // ~0.8377x tANS compression on 189.12 GiB raw Engram
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .l0_lossless,
                    .backbone_tier = .native_mxfp4,
                    .non_expert_tier = .native_fp8_e4m3,
                    .backbone_rate = null,
                    .mtp_lossless = true,
                    .engram_mode = .resident_tans,
                    .nvme_qd = 0,
                    .nvme_ms_per_layer = 0.0,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 1,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 1048576,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = mtp,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = engram_tans,
                        .drafter_gib = 0.0,
                        .kv_cache_gib = 2.67, // 1M CSA2 KV
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
            .m5_ultra_256g, .generic => blk: {
                // P1 3.00 bpw ring128 backbone + lossless L0 DSpark MTP (206.8 GiB resident)
                // + 1M CSA2 KV (2.67 GiB) + QD=8 async NVMe tANS Engram (0.61 ms/layer)
                const rate = fmt.RateQ4.r300;
                const backbone = paramsBToGib(543.582, rate.bpw() + tile_scale_bpw); // 189.91 GiB
                const mtp = paramsBToGib(13.590, l0_mxfp4_packed_bpw); // 6.44 GiB
                const non_exp = 10.45;
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .p1_trellis,
                    .backbone_tier = .trellis_ring128,
                    .non_expert_tier = .native_fp8_e4m3,
                    .backbone_rate = rate,
                    .mtp_lossless = true,
                    .engram_mode = .nvme_tans_qd8,
                    .nvme_qd = 8,
                    .nvme_ms_per_layer = 0.61,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 1,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 1048576,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = mtp,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.0,
                        .kv_cache_gib = 2.67, // 1M CSA2 KV
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
        },
        .glm_53_flash => switch (tier) {
            .m5_ultra_512g => blk: {
                // P1 4.00 bpw ring128 (155.2 GiB resident) + 0.57 GiB P1 3.00b DFlash2 + c=16 x 256K KV
                const rate = fmt.RateQ4.r400;
                const backbone = paramsBToGib(304.41, rate.bpw() + tile_scale_bpw); // 141.79 GiB
                const non_exp = 13.43;
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .p1_trellis,
                    .backbone_tier = .trellis_ring128,
                    .non_expert_tier = .trellis_ring128,
                    .backbone_rate = rate,
                    .mtp_lossless = false,
                    .engram_mode = .none,
                    .nvme_qd = 0,
                    .nvme_ms_per_layer = 0.0,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 16,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 262144,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = 0.0,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.57, // P1 3.00b DFlash2 drafter
                        .kv_cache_gib = 16.0 * 2.0 * 2.52, // c=16 x 256K GQA hybrid KV = 80.64 GiB
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
            .m5_ultra_256g => blk: {
                // P1 3.00 bpw ring128 (119.78 GiB resident, +53.6 GiB freed vs oQ4e) + 0.57 GiB DFlash2 + c=8..16 x 128K KV
                const rate = fmt.RateQ4.r300;
                const backbone = paramsBToGib(304.41, rate.bpw() + tile_scale_bpw); // 106.35 GiB
                const non_exp = 13.43;
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .p1_trellis,
                    .backbone_tier = .trellis_ring128,
                    .non_expert_tier = .trellis_ring128,
                    .backbone_rate = rate,
                    .mtp_lossless = false,
                    .engram_mode = .none,
                    .nvme_qd = 0,
                    .nvme_ms_per_layer = 0.0,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 8,
                    .kv_seats_max = 16,
                    .kv_context_tokens = 131072,
                    .kv_quant = .k4v8,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = 0.0,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.57,
                        .kv_cache_gib = 16.0 * 2.52, // c=16 x 128K = 40.32 GiB
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
            .generic => blk: {
                // 128 GiB fallback: 2.50 bpw ring128
                const rate = fmt.RateQ4.r250;
                const backbone = paramsBToGib(304.41, rate.bpw() + tile_scale_bpw);
                const non_exp = 13.43;
                break :blk .{
                    .hardware = hw,
                    .model = model,
                    .profile = .p1_trellis,
                    .backbone_tier = .trellis_ring128,
                    .non_expert_tier = .trellis_ring128,
                    .backbone_rate = rate,
                    .mtp_lossless = false,
                    .engram_mode = .none,
                    .nvme_qd = 0,
                    .nvme_ms_per_layer = 0.0,
                    .decode_expert_grouping = true,
                    .kv_seats_min = 1,
                    .kv_seats_max = 4,
                    .kv_context_tokens = 65536,
                    .budget = .{
                        .backbone_weights_gib = backbone,
                        .mtp_weights_gib = 0.0,
                        .non_expert_gib = non_exp,
                        .engram_resident_gib = 0.0,
                        .drafter_gib = 0.57,
                        .kv_cache_gib = 4.0 * 1.26,
                        .wired_limit_gib = hw.wired_limit_gib,
                    },
                };
            },
        },
    };
}

// =========================================================================
// Unit Tests: Exact Binary-GiB Residency Budgets vs 512 GiB & 256 GiB Limits
// =========================================================================

const testing = std.testing;

test "SIOQ profile: hardware tier detection for 512 GiB, 256 GiB, and generic" {
    try testing.expectEqual(HardwareTier.m5_ultra_512g, detectHardware(@as(u64, 512) << 30, true));
    try testing.expectEqual(HardwareTier.m5_ultra_256g, detectHardware(@as(u64, 256) << 30, true));
    try testing.expectEqual(HardwareTier.generic, detectHardware(@as(u64, 128) << 30, false));
}

test "SIOQ profile: DeepSeek-V4.1-Flash 512 GiB L0 lossless fits 480 GiB wired with 0 NVMe I/O" {
    const plan = select(.deepseek_v41_flash, .m5_ultra_512g);
    try testing.expectEqual(fmt.Profile.l0_lossless, plan.profile);
    try testing.expectEqual(fmt.Tier.native_mxfp4, plan.backbone_tier);
    try testing.expectEqual(EngramMode.resident_tans, plan.engram_mode);
    try testing.expectEqual(@as(u32, 0), plan.nvme_qd);
    try testing.expectEqual(@as(f64, 0.0), plan.nvme_ms_per_layer);
    try testing.expectEqual(@as(u32, 1048576), plan.kv_context_tokens);
    try testing.expectApproxEqAbs(@as(f64, 433.0), plan.budget.weightsResidentGib(), 0.25);
    try testing.expect(plan.budget.fitsWiredLimit());
    try testing.expect(plan.budget.totalWiredGib() <= 480.0);
    try testing.expect(plan.budget.headroomGib() > 40.0);
}

test "SIOQ profile: DeepSeek-V4.1-Flash 256 GiB P1 3.00b ring128 + L0 MTP + QD=8 NVMe fits 243.2 GiB wired" {
    const plan = select(.deepseek_v41_flash, .m5_ultra_256g);
    try testing.expectEqual(fmt.Profile.p1_trellis, plan.profile);
    try testing.expectEqual(fmt.Tier.trellis_ring128, plan.backbone_tier);
    try testing.expectEqual(fmt.RateQ4.r300, plan.backbone_rate.?);
    try testing.expect(plan.mtp_lossless);
    try testing.expectEqual(EngramMode.nvme_tans_qd8, plan.engram_mode);
    try testing.expectEqual(@as(u32, 8), plan.nvme_qd);
    try testing.expectApproxEqAbs(@as(f64, 0.61), plan.nvme_ms_per_layer, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 206.8), plan.budget.weightsResidentGib(), 0.15);
    try testing.expectApproxEqAbs(@as(f64, 2.67), plan.budget.kv_cache_gib, 1e-6);
    try testing.expect(plan.budget.fitsWiredLimit());
    try testing.expect(plan.budget.totalWiredGib() <= 243.2);
    try testing.expect(plan.budget.headroomGib() > 30.0);
}

test "SIOQ profile: GLM-5.3-Flash 512 GiB P1 4.00b ring128 + DFlash2 + c=16x256K fits 480 GiB wired" {
    const plan = select(.glm_53_flash, .m5_ultra_512g);
    try testing.expectEqual(fmt.Profile.p1_trellis, plan.profile);
    try testing.expectEqual(fmt.RateQ4.r400, plan.backbone_rate.?);
    try testing.expect(plan.decode_expert_grouping);
    try testing.expectEqual(@as(u32, 16), plan.kv_seats_max);
    try testing.expectEqual(@as(u32, 262144), plan.kv_context_tokens);
    try testing.expectApproxEqAbs(@as(f64, 155.22), plan.budget.weightsResidentGib(), 0.1);
    try testing.expectApproxEqAbs(@as(f64, 0.57), plan.budget.drafter_gib, 1e-6);
    try testing.expect(plan.budget.fitsWiredLimit());
    try testing.expect(plan.budget.totalWiredGib() <= 480.0);
}

test "SIOQ profile: GLM-5.3-Flash 256 GiB P1 3.00b ring128 frees +53.6 GiB vs oQ4e and fits 243.2 GiB wired" {
    const plan = select(.glm_53_flash, .m5_ultra_256g);
    try testing.expectEqual(fmt.Profile.p1_trellis, plan.profile);
    try testing.expectEqual(fmt.RateQ4.r300, plan.backbone_rate.?);
    try testing.expect(plan.decode_expert_grouping);
    try testing.expectEqual(@as(u32, 8), plan.kv_seats_min);
    try testing.expectEqual(@as(u32, 16), plan.kv_seats_max);
    try testing.expectEqual(@as(u32, 131072), plan.kv_context_tokens);
    try testing.expectApproxEqAbs(@as(f64, 119.78), plan.budget.weightsResidentGib(), 0.05);
    const freed_vs_oq4e = oq4e_glm_baseline_gib - plan.budget.weightsResidentGib();
    try testing.expectApproxEqAbs(@as(f64, 53.6), freed_vs_oq4e, 0.1);
    try testing.expectApproxEqAbs(@as(f64, 0.57), plan.budget.drafter_gib, 1e-6);
    try testing.expect(plan.budget.fitsWiredLimit());
    try testing.expect(plan.budget.totalWiredGib() <= 243.2);
}

test "SIOQ profile: P9 adaptive r_verify(c) saturates M=16 NAX tiles across concurrency c=1..16" {
    // GLM-5.3-Flash (DFlash2 max 16): c=1->16, c=2->8, c=4->4, c=8->2, c=16->1
    try testing.expectEqual(@as(u32, 16), rVerify(1, .glm_53_flash));
    try testing.expectEqual(@as(u32, 8), rVerify(2, .glm_53_flash));
    try testing.expectEqual(@as(u32, 4), rVerify(4, .glm_53_flash));
    try testing.expectEqual(@as(u32, 2), rVerify(8, .glm_53_flash));
    try testing.expectEqual(@as(u32, 1), rVerify(16, .glm_53_flash));
    try testing.expectEqual(@as(u32, 15), draftTokens(1, .glm_53_flash));
    try testing.expectEqual(@as(u32, 0), draftTokens(16, .glm_53_flash));

    // DeepSeek-V4.1-Flash (DSpark block=7 -> max r=8): c=1->8, c=2->8, c=4->4, c=8->2, c=16->1
    try testing.expectEqual(@as(u32, 8), rVerify(1, .deepseek_v41_flash));
    try testing.expectEqual(@as(u32, 8), rVerify(2, .deepseek_v41_flash));
    try testing.expectEqual(@as(u32, 4), rVerify(4, .deepseek_v41_flash));
    try testing.expectEqual(@as(u32, 2), rVerify(8, .deepseek_v41_flash));
    try testing.expectEqual(@as(u32, 1), rVerify(16, .deepseek_v41_flash));
    try testing.expectEqual(@as(u32, 7), draftTokens(1, .deepseek_v41_flash));

    const p512 = select(.glm_53_flash, .m5_ultra_512g);
    const p256 = select(.glm_53_flash, .m5_ultra_256g);
    try testing.expectEqual(@as(u32, 8), p512.sysk_k_splits);
    try testing.expectEqual(KvQuant.k8v16, p512.kv_quant);
    try testing.expectEqual(KvQuant.k4v8, p256.kv_quant);
    try testing.expectEqual(@as(u32, 4), p512.verifyDepth(4));
    try testing.expectEqual(@as(u32, 3), p512.draftDepth(4));
}

test "SIOQ v6 profile: DeepSeek-V4.1-Flash L0 v6 (512G) & 3-tier histogram mixed (256G) fit wired budgets" {
    const p512 = selectV6(.deepseek_v41_flash, .m5_ultra_512g);
    try testing.expectEqual(fmt.Profile.l0_lossless, p512.profile);
    try testing.expectApproxEqAbs(@as(f64, 270.75), p512.budget.weightsResidentGib(), 0.2);
    try testing.expectApproxEqAbs(@as(f64, 3.22), p512.budget.mtp_weights_gib, 0.05);
    try testing.expect(p512.budget.fitsWiredLimit());

    const p256 = selectV6(.deepseek_v41_flash, .m5_ultra_256g);
    try testing.expectEqual(fmt.Profile.p1_mixed_v6, p256.profile);
    try testing.expectEqual(fmt.Tier.mixed_expert_bank, p256.backbone_tier);
    try testing.expectApproxEqAbs(@as(f64, 194.16), p256.budget.weightsResidentGib(), 0.2);
    try testing.expect(p256.budget.headroomGib() > 45.0);
    try testing.expect(p256.budget.fitsWiredLimit());
}
