//! Build script for TensorFold `mlx_tf`:
//! Builds the standalone `mlx_tf` CLI/server binary and `libmlxtf.dylib` C ABI shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    const ane_flags: []const []const u8 = &.{ "-O3", "-fobjc-arc" };
    exe_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("CoreML", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});
    exe_mod.linkFramework("IOSurface", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("CoreML", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});
    lib_mod.linkFramework("IOSurface", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const vision_config = b.createModule(.{ .root_source_file = b.path("src/vision_config.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const vision_root = b.createModule(.{ .root_source_file = b.path("../../zig/engine_vision_config_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "vision_config", .module = vision_config }} });
    const vision_tests = b.addRunArtifact(b.addTest(.{ .root_module = vision_root }));
    const vision_guards = b.addRunArtifact(b.addTest(.{ .root_module = vision_config }));
    const vision_step = b.step("test-vision-config-host", "Published and refused vision config geometry without a GPU");
    vision_step.dependOn(&vision_tests.step);
    vision_step.dependOn(&vision_guards.step);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(vision_step);
    const ergo_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_ref_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&ergo_ref.step);
    b.step("test-ergo-ref-host", "Ergo's bf16 roundings in its reference math, without Metal").dependOn(&ergo_ref.step);

    const host_config = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_config_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const host_config_run = b.addRunArtifact(host_config);
    test_step.dependOn(&host_config_run.step);
    b.step("test-config-host", "Check model configuration without Metal").dependOn(&host_config_run.step);

    const host_tok = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_ergo_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_tok_run = b.addRunArtifact(host_tok);
    test_step.dependOn(&host_tok_run.step);
    b.step("test-tokenizer-host", "Check mlx_tf tokenizer without Metal").dependOn(&host_tok_run.step);

    const host_st = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/safetensors.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_st_run = b.addRunArtifact(host_st);
    test_step.dependOn(&host_st_run.step);
    b.step("test-safetensors-host", "Check safetensors and non_moe.sioq loader without Metal").dependOn(&host_st_run.step);

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("CoreML", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    test_ergo_mod.linkFramework("CoreFoundation", .{});
    test_ergo_mod.linkFramework("IOSurface", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_sioq_mod = b.createModule(.{
        .root_source_file = b.path("src/sioq_store.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_sioq_mod.linkSystemLibrary("objc", .{});
    test_sioq_mod.linkFramework("Metal", .{});
    test_sioq_mod.linkFramework("Foundation", .{});
    const test_sioq = b.addTest(.{ .root_module = test_sioq_mod });
    test_step.dependOn(&b.addRunArtifact(test_sioq).step);

    const test_qk8_mod = b.createModule(.{
        .root_source_file = b.path("src/qk8_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_qk8_mod.linkSystemLibrary("objc", .{});
    test_qk8_mod.linkFramework("Metal", .{});
    test_qk8_mod.linkFramework("Foundation", .{});
    const test_qk8 = b.addTest(.{ .root_module = test_qk8_mod });
    test_step.dependOn(&b.addRunArtifact(test_qk8).step);

    const test_sioq7_mod = b.createModule(.{
        .root_source_file = b.path("src/sioq7_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_sioq7_mod.linkSystemLibrary("objc", .{});
    test_sioq7_mod.linkFramework("Metal", .{});
    test_sioq7_mod.linkFramework("Foundation", .{});
    const test_sioq7 = b.addTest(.{ .root_module = test_sioq7_mod });
    test_step.dependOn(&b.addRunArtifact(test_sioq7).step);

    const test_ane_mod = b.createModule(.{
        .root_source_file = b.path("src/ane.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    test_ane_mod.linkSystemLibrary("objc", .{});
    test_ane_mod.linkFramework("Metal", .{});
    test_ane_mod.linkFramework("Foundation", .{});
    test_ane_mod.linkFramework("CoreFoundation", .{});
    test_ane_mod.linkFramework("IOSurface", .{});
    const test_ane_run = b.addRunArtifact(b.addTest(.{ .root_module = test_ane_mod }));
    test_step.dependOn(&test_ane_run.step);
    b.step("test-ane", "Run Apple Neural Engine IOSurface + Ergo ReLU^2 tests").dependOn(&test_ane_run.step);

    const test_v08_kv_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_kv_disk_cache.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_v08_kv_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    test_v08_kv_mod.linkSystemLibrary("objc", .{});
    test_v08_kv_mod.linkFramework("Metal", .{});
    test_v08_kv_mod.linkFramework("CoreML", .{});
    test_v08_kv_mod.linkFramework("Foundation", .{});
    test_v08_kv_mod.linkFramework("CoreFoundation", .{});
    test_v08_kv_mod.linkFramework("IOSurface", .{});
    const test_v08_kv_run = b.addRunArtifact(b.addTest(.{ .root_module = test_v08_kv_mod }));
    test_step.dependOn(&test_v08_kv_run.step);

    const test_sam_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sam_lookup.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    }) }));
    test_step.dependOn(&test_sam_run.step);
    const v08_step = b.step("test-v08", "Run SiOQ v0.8 GPU & KV/SAM tests");
    v08_step.dependOn(&b.addRunArtifact(test_qk8).step);
    v08_step.dependOn(&b.addRunArtifact(test_sioq7).step);
    v08_step.dependOn(&test_v08_kv_run.step);
    v08_step.dependOn(&test_sam_run.step);
}
