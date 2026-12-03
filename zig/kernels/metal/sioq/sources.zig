//! Embedded Metal 4.1 SIOQ v5 shader sources with compile-time sioq_common.h inlining.
const std = @import("std");

pub const common = @embedFile("sioq_common.h");
pub const lane_raw = @embedFile("sioq_lane.metal");
pub const native_l0_raw = @embedFile("sioq_native_l0.metal");
pub const int8_p3_raw = @embedFile("sioq_int8_p3.metal");
pub const kv_sysk_raw = @embedFile("sioq_kv_sysk.metal");
pub const bridge_raw = @embedFile("sioq_bridge.metal");
pub const m3_simd = @embedFile("sioq_m3_simd.metal");
pub const tfq5_fitq_dsv41 = @embedFile("tfq5_fitq_dsv41.metal");

/// Inline `#include "sioq_common.h"` so `MTLDevice.newLibraryWithSource` compiles without include paths.
pub fn inlineCommon(comptime src: []const u8) []const u8 {
    @setEvalBranchQuota(1_000_000);
    const inc = "#include \"sioq_common.h\"\n";
    if (std.mem.indexOf(u8, src, inc)) |at| {
        return src[0..at] ++ common ++ "\n" ++ src[at + inc.len ..];
    }
    return common ++ "\n" ++ src;
}

pub const lane = inlineCommon(lane_raw);
pub const native_l0 = inlineCommon(native_l0_raw);
pub const int8_p3 = inlineCommon(int8_p3_raw);
pub const kv_sysk = inlineCommon(kv_sysk_raw);
pub const bridge = inlineCommon(bridge_raw);
