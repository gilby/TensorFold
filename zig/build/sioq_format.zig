//! One `sioq_format`, `sioq_profile`, and `fitq_format` module for every build consumer, plus `test-sioq-format` and `test-fitq-format`.
const std = @import("std");

/// `test-sioq-format` and `test-fitq-format` under `parent`, then wire `sioq_format`, `sioq_profile`, and `fitq_format` into every compiled module.
pub fn wire(b: *std.Build, parent: ?*std.Build.Step) void {
    if (parent) |p| {
        const fmt_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/sioq_format.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
        });
        const prof_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/sioq_profile.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{.{ .name = "sioq_format", .module = fmt_mod }},
        });
        const fmt_tests = b.addTest(.{ .root_module = fmt_mod });
        const prof_tests = b.addTest(.{ .root_module = prof_mod });
        const step = b.step("test-sioq-format", "SIOQ v5 binary format, CRC32C, multi-shard mmap, L0/ring128 math and M5 Ultra 512G/256G profiles");
        step.dependOn(&b.addRunArtifact(fmt_tests).step);
        step.dependOn(&b.addRunArtifact(prof_tests).step);
        p.dependOn(step);

        const fitq_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/fitq_format.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
        });
        const fitq_test_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/fitq_format_test.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{.{ .name = "fitq_format", .module = fitq_mod }},
        });
        const fitq_tests = b.addTest(.{ .root_module = fitq_test_mod });
        const fitq_step = b.step("test-fitq-format", "FITQ v1.0 container validator, 19 §6.8 trellis vectors, golden binary files, FWHT and A8/A16 reference math");
        fitq_step.dependOn(&b.addRunArtifact(fitq_tests).step);
        p.dependOn(fitq_step);
    }
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target_fmt: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var per_target_prof: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var per_target_fitq: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{
        .b = b,
        .seen_steps = &seen_steps,
        .seen_mods = &seen_mods,
        .per_target_fmt = &per_target_fmt,
        .per_target_prof = &per_target_prof,
        .per_target_fitq = &per_target_fitq,
    };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

/// Live Metal 4.1 GPU parity tests (`test-sioq-metal`): 2D FWHT-128 GLM-5.3-Flash ring128/open_seg MoE + dense,
/// DeepSeek-V4.1-Flash L0 MXFP4 + UE8M0 & P1 3.00 bpw MoE, and P9 Split-K 'sysk' / K8V16 / K4V8 attention.
pub fn metalTests(
    b: *std.Build,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    sources: *std.Build.Module,
) void {
    const glm_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/sioq_glm_metal_parity_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tensorfold", .module = engine },
        },
    });
    const glm_run = b.addRunArtifact(b.addTest(.{ .root_module = glm_mod }));
    glm_run.has_side_effects = true; // live Metal GPU run: never cached

    const dsv = @import("dsv41_metal.zig").package(b, metal, sources, .ReleaseSafe);
    const dsv_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/sioq_dsv41_metal_parity_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "dsv41_metal", .module = dsv.pkg },
        },
    });
    const dsv_run = b.addRunArtifact(b.addTest(.{ .root_module = dsv_mod }));
    dsv_run.has_side_effects = true; // live Metal GPU run: never cached

    const m3_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/sioq_dsv41_m3_metal_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "dsv41_metal", .module = dsv.pkg },
        },
    });
    const m3_run = b.addRunArtifact(b.addTest(.{ .root_module = m3_mod }));
    m3_run.has_side_effects = true;

    const m3_step = b.step("test-sioq-m3", "SIOQ v0.6.3 pure Metal 3.2 M1/M2/M3/M4 GPU parity & microbenchmark (vec16 decode + sgm32x64 prefill + I8H/FP4H/Top-K)");
    m3_step.dependOn(&m3_run.step);

    const ext_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/tfq5_fitq_dsv41_metal_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "dsv41_metal", .module = dsv.pkg },
        },
    });
    const ext_run = b.addRunArtifact(b.addTest(.{ .root_module = ext_mod }));
    ext_run.has_side_effects = true;
    const ext_step = b.step("test-tfq5-fitq-metal", "Direct TFQ5 v5 (.tffp5) and FITQ v1.0 (.fitq) DeepSeek-V4.1 Metal GPU parity (decode + M5 NAX prefill)");
    ext_step.dependOn(&ext_run.step);

    const step = b.step("test-sioq-metal", "SIOQ v0.6.3 live Metal GPU parity (GLM-5.3-Flash FWHT-128, DeepSeek-V4.1-Flash L0/P1/M3, P9 sysk/K8V16/K4V8)");
    step.dependOn(&glm_run.step);
    step.dependOn(&dsv_run.step);
    step.dependOn(&m3_run.step);
}

const Walk = struct {
    b: *std.Build,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_target_fmt: *std.StringHashMapUnmanaged(*std.Build.Module),
    per_target_prof: *std.StringHashMapUnmanaged(*std.Build.Module),
    per_target_fitq: *std.StringHashMapUnmanaged(*std.Build.Module),

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        if (m.root_source_file) |root| if (root == .src_path) {
            const p = root.src_path.sub_path;
            const is_fmt = std.mem.endsWith(u8, p, "core/sioq_format.zig");
            const is_prof = std.mem.endsWith(u8, p, "core/sioq_profile.zig");
            const is_fitq = std.mem.endsWith(u8, p, "core/fitq_format.zig");
            if (!is_fmt and !is_fitq and !m.import_table.contains("sioq_format")) {
                m.addImport("sioq_format", w.format(target));
            }
            if (!is_fmt and !is_prof and !is_fitq and !m.import_table.contains("sioq_profile")) {
                m.addImport("sioq_profile", w.profile(target));
            }
            if (!is_fmt and !is_prof and !is_fitq and !m.import_table.contains("fitq_format")) {
                m.addImport("fitq_format", w.fitq(target));
            }
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn format(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target_fmt.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/core/sioq_format.zig"),
            .target = target,
            .link_libc = true,
        });
        return slot.value_ptr.*;
    }

    fn profile(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target_prof.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/core/sioq_profile.zig"),
            .target = target,
            .link_libc = true,
            .imports = &.{.{ .name = "sioq_format", .module = w.format(target) }},
        });
        return slot.value_ptr.*;
    }

    fn fitq(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target_fitq.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/core/fitq_format.zig"),
            .target = target,
            .link_libc = true,
        });
        return slot.value_ptr.*;
    }
};
