//! DeepSeek V4.1's hyper-connection boundary: the mixes, hc_pre with the lagged pre mix, and hc_post, in fixed orders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const tg = 256;
pub const mult = 4;

const MixArgs = extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 };
const RowArgs = extern struct { dim: u32, rows: u32 };

/// The coefficients one sublayer makes, and the ones it consumes (made by the sublayer before it).
pub const Hc = struct {
    dim: u32, // hc_mult * hidden: the flattened stream the mixes are read from
    iters: u32,
    eps: f32,
    hc_eps: f32,
    alpha: f32,
};

pub const Pipelines = struct {
    mix: mtl.Pipeline,
    mix_tiled: mtl.Pipeline,
    mix_sgm: mtl.Pipeline,
    mix_sgm32: mtl.Pipeline,
    mix_sgm32_lo: mtl.Pipeline,
    pre: mtl.Pipeline,
    post: mtl.Pipeline,
    use_sgm: bool,
    use_sgm32: bool,
    use_sgm32_lo: bool,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.hc);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.mix = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_mix", false);
        p.mix_tiled = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_mix_tiled", false);
        p.mix_sgm = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_mix_sgm", false);
        p.mix_sgm32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_mix_sgm32", false);
        p.mix_sgm32_lo = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_mix_sgm32_lo", false);
        p.pre = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_pre", false);
        p.post = try mtl.Pipeline.init(device, lib, "tf_dsv41_hc_post", false);
        p.use_sgm = if (std.c.getenv("TF_DSV41_HC_SGM")) |v| v[0] != '0' else true;
        p.use_sgm32 = if (std.c.getenv("TF_DSV41_HC_SGM32")) |v| v[0] != '0' else false;
        p.use_sgm32_lo = if (std.c.getenv("TF_DSV41_HC_SGM32_LO")) |v| v[0] != '0' else false;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.mix.deinit();
        p.mix_tiled.deinit();
        p.mix_sgm.deinit();
        p.mix_sgm32.deinit();
        p.mix_sgm32_lo.deinit();
        p.pre.deinit();
        p.post.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// hc_mixes and hc_split_sinkhorn of each row's stream: pre [rows][4], post [rows][4], comb [rows][4][4], fp32.
pub fn mix(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: [3]Ref, out: [3]Ref, rows: u32, h: Hc) void {
    e.setPipeline(p.mix);
    bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
    e.setValue(MixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(tg, 1, 1));
}

/// R50.4/R50.5: Exact-FP32 simdgroup_float8x8 MMA `hc_mix_sgm` (`BM=16, BK=128`) for `rows >= 512`
/// (`3.17x` faster at 1K, `2.90x` at 2K, `2.20x` at 4K; `max_abs_err = 8.35e-7`, bit-exact live SHAs!).
pub fn mixTiled(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: [3]Ref, out: [3]Ref, rows: u32, h: Hc) void {
    if (p.use_sgm and rows >= 768) {
        if (p.use_sgm32_lo and rows >= 1024 and (h.dim & 63) == 0) {
            e.setPipeline(p.mix_sgm32_lo);
            bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
            e.setValue(MixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
            e.dispatchGroups(mtl.Size.of((rows + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (p.use_sgm32 and rows >= 2048 and (h.dim & 63) == 0) {
            e.setPipeline(p.mix_sgm32);
            bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
            e.setValue(MixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
            e.dispatchGroups(mtl.Size.of((rows + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if ((h.dim & 127) == 0) {
            e.setPipeline(p.mix_sgm);
            bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
            e.setValue(MixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
            e.dispatchGroups(mtl.Size.of((rows + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    if (rows < 1024 or (h.dim & 63) != 0) return mix(p, e, x, w, out, rows, h);
    e.setPipeline(p.mix_tiled);
    bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
    e.setValue(MixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
    e.dispatchGroups(mtl.Size.of((rows + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
}

/// hc_pre: x [rows][4][dim] collapsed by the previous sublayer's `pre` [rows][4] into y [rows][dim] bf16 (O4).
pub fn pre(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre_mix: Ref, y: Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.pre);
    bind(e, &.{ x, pre_mix, y });
    e.setValue(RowArgs{ .dim = dim, .rows = rows }, 3);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(64, 1, 1));
}

/// hc_post (model.py:964-969): the branch [rows][dim] and the residual [rows][4][dim] into y [rows][4][dim] (O5).
pub fn post(p: *const Pipelines, e: mtl.ComputeEncoder, branch: Ref, res: Ref, post_mix: Ref, comb: Ref, y: Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.post);
    bind(e, &.{ branch, res, post_mix, comb, y });
    e.setValue(RowArgs{ .dim = dim, .rows = rows }, 5);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(64, 1, 1));
}
