//! Decode launches that fold a dependent glue launch into its neighbour (fold.metal): the same bits, one wave fewer.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

/// The widest row `prenorm` takes (its threadgroup holds the row in fp32).
pub const max_dim = 5120;
/// Threads of the prenorm's group: the collapse a thread a value, the sum of squares on the first 256.
pub const prenorm_threads = 1024;
pub const post_threads = 64;

pub const Pipelines = struct {
    combpost: mtl.Pipeline,
    combpost_notmp: mtl.Pipeline,
    combpost_notmp_v4: mtl.Pipeline,
    combpost_prenorm_noh: mtl.Pipeline,
    combpost_prenorm_noh1024: mtl.Pipeline,
    prenorm: mtl.Pipeline,
    postnorm: mtl.Pipeline,
    prenorm_noaq: mtl.Pipeline,
    postnorm_noaq: mtl.Pipeline,
    prenorm_noh: mtl.Pipeline,
    postnorm_noh: mtl.Pipeline,
    prenorm_noh_a8: mtl.Pipeline,
    postnorm_noh_a8: mtl.Pipeline,
    rmsnorm_a8: mtl.Pipeline,
    prenorm_noaq1024: mtl.Pipeline,
    postnorm_noaq1024: mtl.Pipeline,
    prenorm_noh1024: mtl.Pipeline,
    postnorm_noh1024: mtl.Pipeline,
    prompt_kv: mtl.Pipeline,
    rope_fp4pack: mtl.Pipeline,
    rope_fp4rt: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fold);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.combpost = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost", false);
        errdefer p.combpost.deinit();
        p.combpost_notmp = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_notmp", false);
        errdefer p.combpost_notmp.deinit();
        p.combpost_notmp_v4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_notmp_v4", false);
        errdefer p.combpost_notmp_v4.deinit();
        p.combpost_prenorm_noh = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_prenorm_noh", false);
        errdefer p.combpost_prenorm_noh.deinit();
        p.combpost_prenorm_noh1024 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_prenorm_noh1024", false);
        errdefer p.combpost_prenorm_noh1024.deinit();
        p.prenorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm", false);
        errdefer p.prenorm.deinit();
        p.postnorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm", false);
        errdefer p.postnorm.deinit();
        p.prenorm_noaq = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm_noaq", false);
        errdefer p.prenorm_noaq.deinit();
        p.postnorm_noaq = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_noaq", false);
        errdefer p.postnorm_noaq.deinit();
        p.prenorm_noh = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm_noh", false);
        errdefer p.prenorm_noh.deinit();
        p.postnorm_noh = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_noh", false);
        errdefer p.postnorm_noh.deinit();
        p.prenorm_noh_a8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm_noh_a8", false);
        errdefer p.prenorm_noh_a8.deinit();
        p.postnorm_noh_a8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_noh_a8", false);
        errdefer p.postnorm_noh_a8.deinit();
        p.rmsnorm_a8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_rmsnorm_a8", false);
        errdefer p.rmsnorm_a8.deinit();
        p.prenorm_noaq1024 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm_noaq1024", false);
        errdefer p.prenorm_noaq1024.deinit();
        p.postnorm_noaq1024 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_noaq1024", false);
        errdefer p.postnorm_noaq1024.deinit();
        p.prenorm_noh1024 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm_noh1024", false);
        errdefer p.prenorm_noh1024.deinit();
        p.postnorm_noh1024 = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_noh1024", false);
        errdefer p.postnorm_noh1024.deinit();
        p.prompt_kv = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prompt_kv", false);
        errdefer p.prompt_kv.deinit();
        p.rope_fp4pack = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_rope_fp4pack", false);
        errdefer p.rope_fp4pack.deinit();
        p.rope_fp4rt = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_rope_fp4rt", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.combpost.deinit();
        p.combpost_notmp.deinit();
        p.combpost_notmp_v4.deinit();
        p.combpost_prenorm_noh.deinit();
        p.combpost_prenorm_noh1024.deinit();
        p.prenorm.deinit();
        p.postnorm.deinit();
        p.prenorm_noaq.deinit();
        p.postnorm_noaq.deinit();
        p.prenorm_noh.deinit();
        p.postnorm_noh.deinit();
        p.prenorm_noh_a8.deinit();
        p.postnorm_noh_a8.deinit();
        p.rmsnorm_a8.deinit();
        p.prenorm_noaq1024.deinit();
        p.postnorm_noaq1024.deinit();
        p.prenorm_noh1024.deinit();
        p.postnorm_noh1024.deinit();
        p.prompt_kv.deinit();
        p.rope_fp4pack.deinit();
        p.rope_fp4rt.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// The routed experts' outputs [pair position][dim] (bf16), where, picks and weights; their fp32 sum goes to `sum`.
pub const Routed = struct { out: Ref, where: Ref, weights: Ref, ids: Ref, sum: Ref, topk: u32, per_group: u32 };

/// Kimi's combine of `r` plus the shared expert sh into b (bf16), then hc_post of b and res by post and comb into y.
pub fn combpost(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.combpost);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue([5]u32{ dim, rows, r.topk, r.per_group, 8 }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(post_threads, 1, 1));
}

/// Dead-store-free 256-thread `combpost`: skips dead `yr` (fp32), `b` (`mout` bf16), and `ones` HBM reads/writes!
/// R57.1 / R59.1: Dispatches bfloat4-vectorized `combpost_notmp_v4` for `rows >= 16` (`dim % 4 == 0`, 80+ TGs, 1.72x on prefill, 0-ULP);
/// keeps 1024-thread-grid `combpost_notmp` for decode `rows < 16` (20 TGs vs 5 TGs at R=1 -> -0.114 ms/step!).
pub fn combpostNoTmp(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, rows: u32, dim: u32) void {
    if (rows >= 16 and (dim & 3) == 0) {
        e.setPipeline(p.combpost_notmp_v4);
        bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
        e.setValue([5]u32{ dim, rows, r.topk, r.per_group, 8 }, 10);
        e.setBuffer(r.sum.buf, r.sum.off, 11);
        e.dispatchThreads(mtl.Size.of(dim / 4, rows, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    e.setPipeline(p.combpost_notmp);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue([5]u32{ dim, rows, r.topk, r.per_group, 8 }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(256, 1, 1));
}

/// R28.1: Fused inter-layer `combpostNoTmp` + next layer's `prenormNoH` (0-ULP bit-equal, eliminates 38 stages/barriers).
pub fn combpostPrenormNoH(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, pre_next: Ref, w_next: Ref, hn_next: Ref, rows: u32, dim: u32, eps: f32) void {
    const use_reg = rows >= 64;
    e.setPipeline(if (use_reg) p.combpost_prenorm_noh else p.combpost_prenorm_noh1024);
    bind(e, &.{ r.out, r.where, r.ids, sh, res, post, comb, y, pre_next, w_next, hn_next });
    e.setValue(extern struct { dim: u32, rows: u32, topk: u32, per_group: u32, groups: u32, eps: f32 }{
        .dim = dim,
        .rows = rows,
        .topk = r.topk,
        .per_group = r.per_group,
        .groups = 8,
        .eps = eps,
    }, 11);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(if (use_reg) 256 else prenorm_threads, 1, 1));
}

pub const RopePack = struct {
    blocks: u32,
    blocks_per_head: u32 = 4,
    rope_block_start: u32 = 2,
    in_stride: u32,
    code_row: u32,
    scale_row: u32,
    scale_off: u32 = 0,
    dest: ?Ref = null,
};

/// Fused `g.rope` + `cp.fp4pack` (32-value blocks, 0-ULP bit-equal, eliminates `ixqr`/`ikr` HBM round-trip).
pub fn ropeFp4Pack(p: *const Pipelines, e: mtl.ComputeEncoder, x_in: Ref, pos: Ref, cs_table: Ref, codes: Ref, scales: Ref, rows: u32, positions: u32, cfg: RopePack) void {
    if (rows == 0 or cfg.blocks == 0) return;
    e.setPipeline(p.rope_fp4pack);
    const dest_ref = cfg.dest orelse pos;
    bind(e, &.{ x_in, pos, cs_table, codes, scales, dest_ref });
    e.setValue([10]u32{ cfg.blocks, rows, cfg.blocks_per_head, cfg.rope_block_start, cfg.in_stride, cfg.code_row, cfg.scale_row, cfg.scale_off, @intFromBool(cfg.dest != null), positions }, 6);
    e.dispatchThreads(mtl.Size.of(cfg.blocks, rows, 1), mtl.Size.of(@min(cfg.blocks, 64), 1, 1));
}

/// Fused `g.rope` + `cp.fp4rt` on `dim == 512` compressed KV (`latn -> pool`, 0-ULP bit-equal, eliminates `latr` HBM round-trip).
pub fn ropeFp4Rt(p: *const Pipelines, e: mtl.ComputeEncoder, latn: Ref, pos: Ref, cs_table: Ref, pool_out: Ref, dest: Ref, rows: u32, positions: u32) void {
    if (rows == 0) return;
    e.setPipeline(p.rope_fp4rt);
    bind(e, &.{ latn, pos, cs_table, pool_out, dest });
    e.setValue([2]u32{ rows, positions }, 5);
    e.dispatchThreads(mtl.Size.of(32, rows, 1), mtl.Size.of(32, 1, 1));
}

/// Fused prompt window-KV `rmsnorm + rope + actq + ring-scatter` (`dim == 512`, `0` `kvn`/`kvr` HBM writes).
pub fn promptKv(p: *const Pipelines, e: mtl.ComputeEncoder, kv_in: Ref, w: Ref, lin_out: Ref, win_ring: Ref, pos: Ref, cs_table: Ref, wdest: Ref, rows: u32, scatter_from: u32, positions: u32, eps: f32) void {
    if (rows == 0) return;
    e.setPipeline(p.prompt_kv);
    bind(e, &.{ kv_in, w, lin_out, win_ring, pos, cs_table, wdest });
    e.setValue(extern struct { rows: u32, scatter_from: u32, positions: u32, eps: f32 }{ .rows = rows, .scatter_from = scatter_from, .positions = positions, .eps = eps }, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// hc_pre of x [rows][4][dim] by pre [rows][4] into h, its RMS norm (fp32 weight w) into hn and act_quant into hq.
pub fn prenorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.prenorm);
    bind(e, &.{ x, pre, w, h, hn, hq, x, x, x, x, x });
    norm(e, rows, dim, eps);
}

/// Hybrid `prenormNoAq`: 1024-thread per-row MLP for decode (`rows < 64`), 256-thread register-cached `4 TGs/core` for prompt (`rows >= 64`).
pub fn prenormNoAq(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    const use_reg = rows >= 64;
    e.setPipeline(if (use_reg) p.prenorm_noaq else p.prenorm_noaq1024);
    bind(e, &.{ x, pre, w, h, hn, hq, x, x, x, x, x });
    if (use_reg) normReg(e, rows, dim, eps) else norm(e, rows, dim, eps);
}

/// Hybrid `prenormNoH`: 1024-thread per-row MLP for decode (`rows < 64`), 256-thread register-cached `4 TGs/core` for prompt (`rows >= 64`), skipping dead `h` store.
pub fn prenormNoH(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    const use_reg = rows >= 64;
    e.setPipeline(if (use_reg) p.prenorm_noh else p.prenorm_noh1024);
    bind(e, &.{ x, pre, w, h, hn, hq, x, x, x, x, x });
    if (use_reg) normReg(e, rows, dim, eps) else norm(e, rows, dim, eps);
}

/// R33.1: Always-256-thread `prenormNoH` (0-ULP invariant across all `rows = 1..448` for `prefill_batch`).
pub fn prenormNoHReg(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.prenorm_noh);
    bind(e, &.{ x, pre, w, h, hn, hq, x, x, x, x, x });
    normReg(e, rows, dim, eps);
}

/// hc_post's inputs: the branch [rows][dim] bf16, post [rows][4], comb [rows][4][4]; its streams go to x1.
pub const Post = struct { branch: Ref, post: Ref, comb: Ref, x1: Ref };

/// `prenorm` of hc_post(branch, x) (written to q.x1) instead of x: x is then the residual streams [rows][4][dim].
pub fn prenormPost(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1 });
    norm(e, rows, dim, eps);
}

/// Hybrid `prenormPostNoAq`: 1024-thread for decode (`rows < 64`), 256-thread register-cached for prompt (`rows >= 64`).
pub fn prenormPostNoAq(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    const use_reg = rows >= 64;
    e.setPipeline(if (use_reg) p.postnorm_noaq else p.postnorm_noaq1024);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1 });
    if (use_reg) normReg(e, rows, dim, eps) else norm(e, rows, dim, eps);
}

/// Hybrid `prenormPostNoH`: 1024-thread for decode (`rows < 64`), 256-thread register-cached for prompt (`rows >= 64`), skipping dead `h` store.
pub fn prenormPostNoH(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    const use_reg = rows >= 64;
    e.setPipeline(if (use_reg) p.postnorm_noh else p.postnorm_noh1024);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1 });
    if (use_reg) normReg(e, rows, dim, eps) else norm(e, rows, dim, eps);
}

/// R33.1: Always-256-thread `prenormPostNoH` (0-ULP invariant across all `rows = 1..448` for `prefill_batch`).
pub fn prenormPostNoHReg(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm_noh);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1 });
    normReg(e, rows, dim, eps);
}

/// R61.4: Fused 256-thread `prenormNoH` + per-32 symmetric A8 int8+scale quantization (`0-ULP` vs `prenormNoH + a8_quant`).
pub fn prenormNoHA8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, hn: Ref, a8_q: Ref, a8_s: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.prenorm_noh_a8);
    bind(e, &.{ x, pre, w, a8_s, hn, a8_q, x, x, x, x, x });
    normReg(e, rows, dim, eps);
}

/// R61.4: Fused 256-thread `prenormPostNoH` + per-32 symmetric A8 int8+scale quantization (`0-ULP` vs `prenormPostNoH + a8_quant`).
pub fn prenormPostNoHA8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, hn: Ref, a8_q: Ref, a8_s: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm_noh_a8);
    bind(e, &.{ x, pre, w, a8_s, hn, a8_q, x, q.branch, q.post, q.comb, q.x1 });
    normReg(e, rows, dim, eps);
}

/// R61.4: Fused 256-thread register-cached RMSNorm -> direct A8 int8+scale output (`dim <= 1280`, deletes `qr` bf16 write+read, `0-ULP`).
pub fn rmsnormA8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, a8_q: Ref, a8_s: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > 1280 or dim == 0) return error.BadNormShape;
    e.setPipeline(p.rmsnorm_a8);
    bind(e, &.{ x, w, a8_q, a8_s });
    e.setValue(extern struct { dim: u32, rows: u32, eps: f32 }{ .dim = dim, .rows = rows, .eps = eps }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn norm(e: mtl.ComputeEncoder, rows: u32, dim: u32, eps: f32) void {
    e.setValue(extern struct { dim: u32, rows: u32, eps: f32 }{ .dim = dim, .rows = rows, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(prenorm_threads, 1, 1));
}

fn normReg(e: mtl.ComputeEncoder, rows: u32, dim: u32, eps: f32) void {
    e.setValue(extern struct { dim: u32, rows: u32, eps: f32 }{ .dim = dim, .rows = rows, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}
