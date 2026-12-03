//! AngelSlim/DS-V4.1-Flash-DFly2-B6 native Metal 4.1 speculative decoder (`DFlyDeepseekV41DraftModel`).
//!
//! Architecture (verified 1:1 against AngelSpec `dflash.py`, `dsv41_mla.py`, `dsv41_attentive_correction.py`):
//! - Zero-KV-cache, zero-ingest block-parallel drafter (`block_size = 6`: 1 anchor + 5 drafts).
//! - Paired with target DSA layers `[28, 32, 36]`: each draft stage reads the target layer's 128-token
//!   near window (`region.window`) + target layer 20's global compressed pool (`region.pool`) at the
//!   top-512 positions (`dfly_sel` at `p - 1`) + 6 bidirectional intra-block keys (646 keys total).
//! - `MTPFusion` (`slot0`): `eh_proj([enorm(E(anchor)) :: hnorm(prev_hfn)]) * gate` added to block slot 0.
//! - 3 `mHC + MLA + MoE` stages (`128` MXFP4+UE8M0 routed experts, `topk = 3`; stage 0 has shared expert,
//!   stages 1..2 routed-only) -> `hc_pre` -> `final_norm` -> `h_out[0..5]`.
//! - Single-Command-Buffer 5-step GPU `HiddenStatesCorrection` + `DSV41AttentiveCorrection` (source layer 36
//!   context read + gated causal block read) + `FP8` `lm_head` + exact keyed Gumbel/greedy GPU pick (`0` CPU syncs).
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const layer_attn = @import("attn.zig");
const moe = @import("moe.zig");
const forward = @import("forward.zig");
const target_ = @import("target.zig");
const dspark_head = @import("dspark_head.zig");
const sioq_weights = @import("sioq_weights.zig");
const sioq_ops = @import("sioq_ops.zig");
const round_prof = @import("round_prof.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;
const iface = host.iface;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const attn = pipelines.attn;
const plus = ctx_.plus;
const R = pipelines.max_rows;

pub const block_size: u32 = 6;
pub const draft_tokens: u32 = block_size - 1; // 5 drafts per block
pub const mask_token_default: u32 = 128799;
pub const max_asks: usize = @min(64, R / block_size); // up to 64 asks (384 rows) in one single overlapped launch

/// Detect whether `dir` is a DFly2 drafter checkpoint directory (`config.json` contains `"dfly_config"`).
pub fn isDflyDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch return false;
    defer a.free(bytes);
    return std.mem.indexOf(u8, bytes, "\"dfly_config\"") != null or
        std.mem.indexOf(u8, bytes, "DFlyDeepseekV41DraftModel") != null;
}

pub const Weights = struct {
    a: std.mem.Allocator,
    stages: []weights.Layer,
    arena: mtl.Buffer,
    head: ?dspark_head.Head = null,
    fp4_head: ?dspark_head.Fp4Head = null,
    mask_token: u32 = mask_token_default,
    stage_wqkv: [3]weights.Fp8 = undefined, // concatenated [wq_a (1280); wkv (512)] x 5120

    // MTPFusion ("slot0")
    mtp_enorm: Ref, // f32 [5120]
    mtp_hnorm: Ref, // f32 [5120]
    mtp_gate: Ref, // bf16 [5120]
    mtp_eh_proj: weights.Fp8, // [5120, 10240]

    // Final backbone RMSNorm
    final_norm: Ref, // f32 [5120]

    // HiddenStatesCorrection + DSV41AttentiveCorrection
    hc_hidden_norm: Ref, // f32 [5120]
    hc_embed_norm: Ref, // f32 [5120]
    hc_guq_proj: weights.Fp8, // concatenated [hc_gate_proj (5120); hc_up_proj (5120); hc_q_in (1280)] x 10240
    hc_down_proj: weights.Fp8, // [5120, 5120]
    hc_q_norm: Ref, // f32 [1280]
    hc_wq_b: weights.Fp8, // [32768, 1280]
    hc_wo_a: weights.Fp8, // [8192, 4096] (k = 4096, n = 8192)
    hc_wo_b: weights.Fp8, // [5120, 8192]
    hc_kv_in: Ref, // bf16 [512, 10240] (lossless NAX BF16!)
    hc_kv_norm: Ref, // f32 [512]
    hc_block_gate: Ref, // bf16 [64, 10240] (lossless NAX BF16 -> f32!)
    hc_attn_sink: Ref, // f32 [64]
    hc_block_sink: Ref, // f32 [64]
    hc_block_rel_bias: Ref, // f32 [64, 16]
    hc_block_gate_bias: Ref, // f32 [64, 16]

    pub fn deinit(w: *Weights) void {
        for (w.stages) |*s| s.deinit();
        w.a.free(w.stages);
        w.arena.deinit();
        if (w.head) |*h| h.deinit();
        if (w.fp4_head) |*fh| fh.deinit();
    }

    pub fn load(
        a: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        target_pack: *const Pack,
        c: *const Config,
        dfly_dir: []const u8,
    ) !Weights {
        const t0 = mtl.clock.seconds();
        var dpack = try Pack.open(a, io, dfly_dir);
        defer dpack.deinit();

        const num_stages: usize = 3;
        const num_exp: u32 = c.dspark_experts; // 128
        const H: u32 = c.hidden; // 5120
        const W: u32 = c.expert_width; // 2304
        const D: u32 = c.head_dim; // 512
        const QL: u32 = c.q_lora; // 1280
        const OL: u32 = c.o_lora; // 1024
        const G: u32 = c.o_groups; // 8
        const per_group_k: u32 = c.heads / G * D; // 4096

        var w: Weights = undefined;
        w.a = a;
        w.mask_token = mask_token_default;
        w.stages = try a.alloc(weights.Layer, num_stages);
        errdefer a.free(w.stages);
        var made: usize = 0;
        errdefer for (w.stages[0..made]) |*s| s.deinit();

        var tmp_bf16: std.ArrayList(u16) = .empty;
        defer tmp_bf16.deinit(a);
        var tmp_bytes: std.ArrayList(u8) = .empty;
        defer tmp_bytes.deinit(a);

        // 1. Load 3 draft stages (`model.layers.0..2`)
        for (w.stages, 0..) |*st, si| {
            var pfx_buf: [32]u8 = undefined;
            const pfx = try std.fmt.bufPrint(&pfx_buf, "model.layers.{d}", .{si});
            const has_shared = dpack.get(if (si == 0) "model.layers.0.ffn.shared_experts.w1.weight" else if (si == 1) "model.layers.1.ffn.shared_experts.w1.weight" else "model.layers.2.ffn.shared_experts.w1.weight") != null;

            var cap: usize = 0;
            reserveBytes(&cap, H * 4); // attn_norm f32
            reserveBytes(&cap, H * 4); // ffn_norm f32
            reserveBytes(&cap, QL * 4); // q_norm f32
            reserveBytes(&cap, D * 4); // kv_norm f32
            reserveBytes(&cap, c.heads * 4); // attn_sink f32
            reserveBytes(&cap, 24 * 4 * H * 4); // hc_attn_fn f32
            reserveBytes(&cap, 3 * 4); // hc_attn_scale f32
            reserveBytes(&cap, 24 * 4); // hc_attn_base f32
            reserveBytes(&cap, 24 * 4 * H * 4); // hc_ffn_fn f32
            reserveBytes(&cap, 3 * 4); // hc_ffn_scale f32
            reserveBytes(&cap, 24 * 4); // hc_ffn_base f32
            reserveBytes(&cap, num_exp * H * 2); // gate.weight bf16
            reserveBytes(&cap, num_exp * 4); // gate.bias f32

            reserveFp8(&cap, QL, c.heads * D); // wq_b
            reserveFp8(&cap, per_group_k, G * OL); // wo_a
            reserveFp8(&cap, G * OL, H); // wo_b
            if (has_shared) {
                reserveFp8(&cap, H, W); // shared w1
                reserveFp8(&cap, W, H); // shared w2
                reserveFp8(&cap, H, W); // shared w3
            }
            reserveMxfp4(&cap, H, W, num_exp); // experts w1
            reserveMxfp4(&cap, H, W, num_exp); // experts w3
            reserveMxfp4(&cap, W, H, num_exp); // experts w2

            const arena = try device.buffer(@max(cap, 256), mtl.ResourceOptions.shared);
            errdefer arena.deinit();
            const table = try device.buffer(256, mtl.ResourceOptions.shared);
            errdefer table.deinit();

            const dst = arena.contents()[0..cap];
            var off: usize = 0;
            var nb: [128]u8 = undefined;

            var lyr: weights.Layer = undefined;
            lyr.arena = arena;
            lyr.table = table;
            lyr.layer = c.layers + @as(u32, @intCast(si)); // uses `.compressed` RoPE table (`160,000`)!
            lyr.comp_wkv = null;
            lyr.comp_wgate = null;
            lyr.comp_norm = null;
            lyr.ix_wk = null;
            lyr.ix_k_norm = null;
            lyr.ix_wq_b = null;
            lyr.ix_wp = null;
            lyr.gate_bvl = null;
            lyr.engram = null;
            lyr.back[0] = arena;
            lyr.nback = 1;

            lyr.attn_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "attn_norm.weight"), H);
            lyr.ffn_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "ffn_norm.weight"), H);
            lyr.q_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "attn.q_norm.weight"), QL);
            lyr.kv_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "attn.kv_norm.weight"), D);
            lyr.sink = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "attn.attn_sink"), c.heads);
            lyr.hc_attn = .{
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_attn_fn"), 24 * 4 * H),
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_attn_scale"), 3),
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_attn_base"), 24),
            };
            lyr.hc_ffn = .{
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_ffn_fn"), 24 * 4 * H),
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_ffn_scale"), 3),
                try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "hc_ffn_base"), 24),
            };
            lyr.gate_w = try loadRawBf16(io, &dpack, dst, arena, &off, try fmtName(&nb, pfx, "ffn.gate.weight"), @as(usize, num_exp) * H);
            lyr.gate_b = try loadAsF32(a, io, &dpack, &tmp_bytes, dst, arena, &off, try fmtName(&nb, pfx, "ffn.gate.bias"), num_exp);

            const empty_fp8: weights.Fp8 = .{ .w = .{ .buf = arena, .off = 0 }, .s = .{ .buf = arena, .off = 0 }, .k = 0, .n = 0 };
            lyr.wq_a = empty_fp8;
            lyr.wkv = empty_fp8;
            lyr.wq_b = try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "attn.wq_b.weight"), QL, c.heads * D);
            lyr.wo_a = try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "attn.wo_a.weight"), per_group_k, G * OL);
            lyr.wo_b = try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "attn.wo_b.weight"), G * OL, H);

            if (has_shared) {
                lyr.shared = .{
                    try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "ffn.shared_experts.w1.weight"), H, W),
                    try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "ffn.shared_experts.w2.weight"), W, H),
                    try loadQuantFp8(a, io, &dpack, &tmp_bf16, dst, arena, &off, try fmtName(&nb, pfx, "ffn.shared_experts.w3.weight"), H, W),
                };
            } else {
                lyr.shared = .{ empty_fp8, empty_fp8, empty_fp8 };
            }

            const w1_tv = try loadMxfp4Bank(io, &dpack, dst, arena, &off, pfx, "w1", H, W, num_exp);
            const w3_tv = try loadMxfp4Bank(io, &dpack, dst, arena, &off, pfx, "w3", H, W, num_exp);
            const w2_tv = try loadMxfp4Bank(io, &dpack, dst, arena, &off, pfx, "w2", W, H, num_exp);

            lyr.sioq = .{
                .layer = lyr.layer,
                .is_mtp = true,
                .profile = .l0_lossless,
                .backbone_tier = .native_mxfp4,
                .w1_experts = w1_tv,
                .w3_experts = w3_tv,
                .w2_experts = w2_tv,
            };

            st.* = lyr;
            made = si + 1;
        }

        // 2. Load MTPFusion + FinalNorm + HiddenStatesCorrection + DSV41AttentiveCorrection into `w.arena`
        var top_cap: usize = 0;
        for (0..num_stages) |_| reserveFp8(&top_cap, H, QL + D); // stage_wqkv [1792, 5120]
        reserveBytes(&top_cap, H * 4); // mtp_enorm
        reserveBytes(&top_cap, H * 4); // mtp_hnorm
        reserveBytes(&top_cap, H * 2); // mtp_gate bf16
        reserveFp8(&top_cap, 2 * H, H); // mtp_eh_proj
        reserveBytes(&top_cap, H * 4); // final_norm
        reserveBytes(&top_cap, H * 4); // hc_hidden_norm
        reserveBytes(&top_cap, H * 4); // hc_embed_norm
        reserveFp8(&top_cap, 2 * H, 2 * H + QL); // hc_guq_proj [11520, 10240]
        reserveFp8(&top_cap, H, H); // hc_down_proj
        reserveBytes(&top_cap, QL * 4); // hc_q_norm
        reserveFp8(&top_cap, QL, c.heads * D); // hc_wq_b
        reserveFp8(&top_cap, per_group_k, G * OL); // hc_wo_a
        reserveFp8(&top_cap, G * OL, H); // hc_wo_b
        reserveBytes(&top_cap, @as(usize, D) * 2 * H * 2); // hc_kv_in bf16 [512, 10240]
        reserveBytes(&top_cap, D * 4); // hc_kv_norm f32 [512]
        reserveBytes(&top_cap, @as(usize, c.heads) * 2 * H * 2); // hc_block_gate bf16 [64, 10240]
        reserveBytes(&top_cap, c.heads * 4); // hc_attn_sink f32 [64]
        reserveBytes(&top_cap, c.heads * 4); // hc_block_sink f32 [64]
        reserveBytes(&top_cap, c.heads * 16 * 4); // hc_block_rel_bias f32 [64, 16]
        reserveBytes(&top_cap, c.heads * 16 * 4); // hc_block_gate_bias f32 [64, 16]

        const top_arena = try device.buffer(@max(top_cap, 256), mtl.ResourceOptions.shared);
        errdefer top_arena.deinit();
        const tdst = top_arena.contents()[0..top_cap];
        var toff: usize = 0;

        w.arena = top_arena;
        w.head = null;
        w.fp4_head = null;
        for (0..num_stages) |si| {
            var pfx_b: [32]u8 = undefined;
            var n0: [128]u8 = undefined;
            var n1: [128]u8 = undefined;
            const pfx = try std.fmt.bufPrint(&pfx_b, "model.layers.{d}", .{si});
            w.stage_wqkv[si] = try loadQuantFp8Concat(
                a,
                io,
                &dpack,
                &tmp_bf16,
                tdst,
                top_arena,
                &toff,
                H,
                &.{ try fmtName(&n0, pfx, "attn.wq_a.weight"), try fmtName(&n1, pfx, "attn.wkv.weight") },
                &.{ QL, D },
            );
        }
        w.mtp_enorm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.mtp_fusion.enorm.weight", H);
        w.mtp_hnorm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.mtp_fusion.hnorm.weight", H);
        w.mtp_gate = try loadRawBf16(io, &dpack, tdst, top_arena, &toff, "model.mtp_fusion.gate", H);
        w.mtp_eh_proj = try loadQuantFp8(a, io, &dpack, &tmp_bf16, tdst, top_arena, &toff, "model.mtp_fusion.eh_proj.weight", 2 * H, H);
        w.final_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.final_norm.weight", H);

        w.hc_hidden_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.hidden_norm.weight", H);
        w.hc_embed_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.embed_norm.weight", H);
        w.hc_guq_proj = try loadQuantFp8Concat(
            a,
            io,
            &dpack,
            &tmp_bf16,
            tdst,
            top_arena,
            &toff,
            2 * H,
            &.{
                "model.hidden_correction.gate_proj.weight",
                "model.hidden_correction.up_proj.weight",
                "model.hidden_correction.attention.q_in.weight",
            },
            &.{ H, H, QL },
        );
        w.hc_down_proj = try loadQuantFp8(a, io, &dpack, &tmp_bf16, tdst, top_arena, &toff, "model.hidden_correction.down_proj.weight", H, H);

        w.hc_q_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.q_norm.weight", QL);
        w.hc_wq_b = try loadQuantFp8(a, io, &dpack, &tmp_bf16, tdst, top_arena, &toff, "model.hidden_correction.attention.wq_b.weight", QL, c.heads * D);
        w.hc_wo_a = try loadQuantFp8(a, io, &dpack, &tmp_bf16, tdst, top_arena, &toff, "model.hidden_correction.attention.wo_a.weight", per_group_k, G * OL);
        w.hc_wo_b = try loadQuantFp8(a, io, &dpack, &tmp_bf16, tdst, top_arena, &toff, "model.hidden_correction.attention.wo_b.weight", G * OL, H);
        w.hc_kv_in = try loadRawBf16(io, &dpack, tdst, top_arena, &toff, "model.hidden_correction.attention.kv_in.weight", @as(usize, D) * 2 * H);
        w.hc_kv_norm = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.kv_norm.weight", D);
        w.hc_block_gate = try loadRawBf16(io, &dpack, tdst, top_arena, &toff, "model.hidden_correction.attention.block_gate.weight", @as(usize, c.heads) * 2 * H);
        w.hc_attn_sink = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.attn_sink", c.heads);
        w.hc_block_sink = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.block_sink", c.heads);
        w.hc_block_rel_bias = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.block_rel_bias", c.heads * 16);
        w.hc_block_gate_bias = try loadAsF32(a, io, &dpack, &tmp_bytes, tdst, top_arena, &toff, "model.hidden_correction.attention.block_gate_bias", c.heads * 16);

        const use_fp8_head = blk: {
            if (std.c.getenv("TF_DSV41_DFLY2_TOP512")) |v| if (v[0] == '1') break :blk true;
            if (std.c.getenv("TF_DSV41_DFLY_HEAD")) |v| if (std.mem.eql(u8, std.mem.span(v), "fp8")) break :blk true;
            break :blk false;
        };
        const want_fp4_head = blk: {
            if (std.c.getenv("TF_DSV41_DFLY_HEAD")) |v| {
                const s = std.mem.span(v);
                if (std.mem.eql(u8, s, "fp4")) break :blk true;
                if (std.mem.eql(u8, s, "i8")) break :blk false;
            }
            if (std.c.getenv("TF_DSV41_DSPARK_FP4H")) |v| break :blk v[0] == '1';
            // R43.1/R43.2: DFly2-B6 calls lm_head 5x/pass; 355 MiB SLC FP4H cuts pass 8.94->6.88ms (+5.5-6.3% solo, 0-diff SHAs).
            break :blk true;
        };
        if (use_fp8_head) {
            w.head = (try dspark_head.load(a, io, device, target_pack, c)) orelse return error.NoFp8Head;
        } else if (want_fp4_head) {
            // Dedicated 355 MiB SLC-resident FP4H draft-only head (`TF_DSV41_DSPARK_FP4H=1` or `TF_DSV41_DFLY_HEAD=fp4`).
            w.fp4_head = (try dspark_head.loadFp4(a, io, device, target_pack, c)) orelse return error.NoFp4Head;
        }
        errdefer if (w.head) |*h| h.deinit();
        errdefer if (w.fp4_head) |*fh| fh.deinit();

        const ms = (mtl.clock.seconds() - t0) * 1000.0;
        const head_tag: []const u8 = if (use_fp8_head) "fp8" else if (w.fp4_head != null) "fp4h-slc" else "shared-target-head";
        std.log.info("dsv41 metal: loaded DFly2-B6 drafter '{s}' ({d} stages, block={d}, head={s}, {d:.1} ms)", .{ dfly_dir, num_stages, block_size, head_tag, ms });
        return w;
    }
};

fn fmtName(buf: *[128]u8, pfx: []const u8, suf: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ pfx, suf });
}

fn reserveBytes(cur_off: *usize, nbytes: usize) void {
    const off = std.mem.alignForward(usize, cur_off.*, 256);
    cur_off.* = off + @max(nbytes, 4);
}

fn reserveFp8(cur_off: *usize, k: u32, n: u32) void {
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const s_off = std.mem.alignForward(usize, w_off + @as(usize, n) * k, 256);
    cur_off.* = s_off + (@as(usize, n) / 32) * (k / 32);
}

fn reserveMxfp4(cur_off: *usize, k: u32, n: u32, num_exp: u32) void {
    const total_blocks = (@as(usize, num_exp) * n * k) / 32;
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const s_off = std.mem.alignForward(usize, w_off + total_blocks * 16, 256);
    cur_off.* = s_off + total_blocks;
}

fn loadAsF32(
    a: std.mem.Allocator,
    io: std.Io,
    pack: *const Pack,
    tmp: *std.ArrayList(u8),
    dst: []u8,
    arena: mtl.Buffer,
    cur_off: *usize,
    name: []const u8,
    count: usize,
) !Ref {
    const info = try pack.need(name);
    const elem_sz = info.dtype.size();
    if (@as(usize, @intCast(info.nbytes)) != count * elem_sz) return error.BadDflyTensorShape;
    const off = std.mem.alignForward(usize, cur_off.*, 256);
    cur_off.* = off + count * 4;
    if (info.dtype == .f32) {
        try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, dst[off..][0 .. count * 4]);
        return .{ .buf = arena, .off = off };
    }
    try tmp.resize(a, @intCast(info.nbytes));
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, tmp.items);
    for (0..count) |i| {
        const v: f32 = switch (info.dtype) {
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)))),
            else => return error.BadDflyTensorDtype,
        };
        std.mem.writeInt(u32, dst[off + 4 * i ..][0..4], @bitCast(v), .little);
    }
    return .{ .buf = arena, .off = off };
}

fn loadRawBf16(
    io: std.Io,
    pack: *const Pack,
    dst: []u8,
    arena: mtl.Buffer,
    cur_off: *usize,
    name: []const u8,
    count: usize,
) !Ref {
    const info = try pack.need(name);
    if (info.dtype != .bf16 or @as(usize, @intCast(info.nbytes)) != count * 2) return error.BadDflyTensorShape;
    const off = std.mem.alignForward(usize, cur_off.*, 256);
    cur_off.* = off + count * 2;
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, dst[off..][0 .. count * 2]);
    return .{ .buf = arena, .off = off };
}

fn loadQuantFp8Concat(
    a: std.mem.Allocator,
    io: std.Io,
    pack: *const Pack,
    tmp_bf16: *std.ArrayList(u16),
    dst: []u8,
    arena: mtl.Buffer,
    cur_off: *usize,
    k: u32,
    names: []const []const u8,
    ns: []const u32,
) !weights.Fp8 {
    var n_tot: u32 = 0;
    for (ns) |ni| {
        if (ni % 32 != 0) return error.BadDflyTensorShape;
        n_tot += ni;
    }
    const count = @as(usize, n_tot) * k;
    try tmp_bf16.resize(a, count);
    var row_off: usize = 0;
    for (names, ns) |nm, ni| {
        const info = try pack.need(nm);
        const sub = @as(usize, ni) * k;
        if (info.dtype != .bf16 or @as(usize, @intCast(info.nbytes)) != sub * 2) return error.BadDflyTensorShape;
        try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(tmp_bf16.items[row_off .. row_off + sub]));
        row_off += sub;
    }
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const w_len = count;
    const s_off = std.mem.alignForward(usize, w_off + w_len, 256);
    const s_len = (@as(usize, n_tot) / 32) * (k / 32);
    cur_off.* = s_off + s_len;

    dspark_head.quantize(tmp_bf16.items, n_tot, k, dst[w_off..][0..w_len], dst[s_off..][0..s_len]);
    return .{
        .w = .{ .buf = arena, .off = w_off },
        .s = .{ .buf = arena, .off = s_off },
        .k = k,
        .n = n_tot,
    };
}

fn loadQuantFp8(
    a: std.mem.Allocator,
    io: std.Io,
    pack: *const Pack,
    tmp_bf16: *std.ArrayList(u16),
    dst: []u8,
    arena: mtl.Buffer,
    cur_off: *usize,
    name: []const u8,
    k: u32,
    n: u32,
) !weights.Fp8 {
    const info = try pack.need(name);
    const count = @as(usize, n) * k;
    if (info.dtype != .bf16 or @as(usize, @intCast(info.nbytes)) != count * 2) return error.BadDflyTensorShape;
    try tmp_bf16.resize(a, count);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(tmp_bf16.items));

    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const w_len = count;
    const s_off = std.mem.alignForward(usize, w_off + w_len, 256);
    const s_len = (@as(usize, n) / 32) * (k / 32);
    cur_off.* = s_off + s_len;

    dspark_head.quantize(tmp_bf16.items, n, k, dst[w_off..][0..w_len], dst[s_off..][0..s_len]);
    return .{
        .w = .{ .buf = arena, .off = w_off },
        .s = .{ .buf = arena, .off = s_off },
        .k = k,
        .n = n,
    };
}

fn loadMxfp4Bank(
    io: std.Io,
    pack: *const Pack,
    dst: []u8,
    arena: mtl.Buffer,
    cur_off: *usize,
    pfx: []const u8,
    proj: []const u8,
    k: u32,
    n: u32,
    num_exp: u32,
) !sioq_weights.TensorView {
    const stride_w = (@as(usize, n) * k) / 2;
    const stride_s = (@as(usize, n) * k) / 32;
    const w_len = @as(usize, num_exp) * stride_w;
    const s_len = @as(usize, num_exp) * stride_s;
    const w_off = std.mem.alignForward(usize, cur_off.*, 256);
    const s_off = std.mem.alignForward(usize, w_off + w_len, 256);
    cur_off.* = s_off + s_len;

    var nb: [128]u8 = undefined;
    for (0..num_exp) |ei| {
        const wn = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}.weight", .{ pfx, ei, proj });
        const wi = try pack.need(wn);
        if (@as(usize, @intCast(wi.nbytes)) != stride_w) return error.BadDflyExpertShape;
        try pack.read(io, wi, .{ .offset = 0, .len = wi.nbytes }, dst[w_off + ei * stride_w ..][0..stride_w]);

        const sn = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}.scale", .{ pfx, ei, proj });
        const si = try pack.need(sn);
        if (@as(usize, @intCast(si.nbytes)) != stride_s) return error.BadDflyExpertShape;
        try pack.read(io, si, .{ .offset = 0, .len = si.nbytes }, dst[s_off + ei * stride_s ..][0..stride_s]);
    }

    return .{
        .data = .{ .buf = arena, .off = w_off },
        .scales = .{ .buf = arena, .off = s_off },
        .tier = .native_mxfp4,
        .rate_q4 = 16,
        .rows = n,
        .cols = k,
        .num_experts = num_exp,
        .stride_expert = @intCast(stride_w),
        .flags = sioq_weights.flag_row_major_fp4 | sioq_weights.flag_raw_ue8m0,
        .data_offset = w_off,
        .data_bytes = w_len,
        .scale_offset = s_off,
        .scale_bytes = s_len,
        .scale_mode = .ue8m0_raw,
    };
}

// =========================================================================
// DFly2-B6 `iface.Pass` Runtime (Single-Command-Buffer Propose, Zero Ingest)
// =========================================================================

const BegunState = enum { none, queued, later };

pub const Pass = struct {
    a: std.mem.Allocator,
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const scratch.Scratch,
    tables: *const rope.Tables,
    top: *const weights.Top,
    w: *const Weights,
    t: *const target_.Target,
    device: mtl.Device,
    queue: mtl.Queue,
    prof: ?*round_prof.RoundProf = null,

    b: forward.Bufs,
    noslot: kv.Slot,
    resident: ?mtl.ResidencySet = null,

    // Dedicated DFly2 working buffer (`shared` for AskPlan + drafts/conf, GPU-only for HC intermediates)
    work_buf: mtl.Buffer,
    asks_ref: Ref,
    pos_ref: Ref,
    step_pos_ref: Ref,
    cur_tok_ref: Ref,
    drafts_ref: Ref,
    conf_ref: Ref,
    fused_tmp_ref: Ref,
    block_k_ref: Ref,
    h_out_ref: Ref,
    qkv_tmp_ref: Ref,
    hc_in_ref: Ref,
    hc_guq_ref: Ref,
    hc_act_ref: Ref,
    hc_mlp_ref: Ref,
    hc_block_k_ref: Ref,
    hc_bgate_ref: Ref,
    hc_ctx_read_ref: Ref,
    cand_ids_ref: Ref,
    full_head: bool = false,

    // Async `begin` / `collect` state
    begun: BegunState = .none,
    queued_cb: ?mtl.CommandBuffer = null,
    queued_t0: u64 = 0,
    saved_asks: [64]iface.Ask = undefined,
    n_saved: usize = 0,

    pub fn init(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        c: *const Config,
        p: *const pipelines.Pipelines,
        s: *const scratch.Scratch,
        tables: *const rope.Tables,
        top: *const weights.Top,
        w: *const Weights,
        t: *const target_.Target,
    ) !*Pass {
        if (p.sioq == null or p.route_dspark == null) return error.NoDflyPipelines;
        const x = try a.create(Pass);
        errdefer a.destroy(x);
        x.* = .{
            .a = a,
            .c = c,
            .p = p,
            .s = s,
            .tables = tables,
            .top = top,
            .w = w,
            .t = t,
            .device = device,
            .queue = queue,
            .b = undefined,
            .noslot = .{ .regions = &.{}, .limit = 0, .a = a },
            .work_buf = undefined,
            .asks_ref = undefined,
            .pos_ref = undefined,
            .step_pos_ref = undefined,
            .cur_tok_ref = undefined,
            .drafts_ref = undefined,
            .conf_ref = undefined,
            .fused_tmp_ref = undefined,
            .block_k_ref = undefined,
            .h_out_ref = undefined,
            .qkv_tmp_ref = undefined,
            .hc_in_ref = undefined,
            .hc_guq_ref = undefined,
            .hc_act_ref = undefined,
            .hc_mlp_ref = undefined,
            .hc_block_k_ref = undefined,
            .hc_bgate_ref = undefined,
            .hc_ctx_read_ref = undefined,
            .cand_ids_ref = undefined,
            .full_head = if (std.c.getenv("TF_DSV41_DFLY2_TOP512")) |v| (v[0] != '1') else true,
        };
        x.b = try forward.Bufs.init(device, c);
        errdefer x.b.deinit();

        const sz = x.layoutWork();
        x.work_buf = try device.buffer(sz, mtl.ResourceOptions.shared);
        errdefer x.work_buf.deinit();
        @memset(x.work_buf.contents()[0..sz], 0);
        _ = x.layoutWork();

        x.resident = x.holdResident();
        return x;
    }

    fn layoutWork(x: *Pass) usize {
        var off: usize = 0;
        const take = struct {
            fn f(buf: mtl.Buffer, o: *usize, len: usize) Ref {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 4);
                return .{ .buf = buf, .off = at };
            }
        }.f;
        const H: usize = x.c.hidden;
        const D: usize = x.c.head_dim;
        const QL: usize = x.c.q_lora;
        const QH: usize = @as(usize, x.c.heads) * D;
        const M = max_asks;
        const BR = M * block_size;

        x.asks_ref = take(x.work_buf, &off, M * @sizeOf(sioq_ops.Dfly2AskPlan));
        x.pos_ref = take(x.work_buf, &off, BR * 4);
        x.step_pos_ref = take(x.work_buf, &off, M * 4);
        x.cur_tok_ref = take(x.work_buf, &off, M * 4);
        x.drafts_ref = take(x.work_buf, &off, M * draft_tokens * 4);
        x.conf_ref = take(x.work_buf, &off, M * draft_tokens * 4);
        x.fused_tmp_ref = take(x.work_buf, &off, M * H * 2);
        x.block_k_ref = take(x.work_buf, &off, BR * D * 2);
        x.h_out_ref = take(x.work_buf, &off, BR * H * 2);
        x.qkv_tmp_ref = take(x.work_buf, &off, BR * (QL + D) * 2);
        x.hc_in_ref = take(x.work_buf, &off, M * 2 * H * 2);
        x.hc_guq_ref = take(x.work_buf, &off, M * (2 * H + QL) * 2);
        x.hc_act_ref = take(x.work_buf, &off, M * H * 2);
        x.hc_mlp_ref = take(x.work_buf, &off, M * H * 2);
        x.hc_block_k_ref = take(x.work_buf, &off, block_size * M * D * 2);
        x.hc_bgate_ref = take(x.work_buf, &off, M * @as(usize, x.c.heads) * 4);
        x.hc_ctx_read_ref = take(x.work_buf, &off, M * QH * 2);
        x.cand_ids_ref = take(x.work_buf, &off, M * draft_tokens * 512 * 4);
        return off;
    }

    fn holdResident(x: *const Pass) ?mtl.ResidencySet {
        const set = x.device.residencySet(32) catch return null;
        for ([_]mtl.Buffer{ x.work_buf, x.b.buf, x.w.arena }) |b| set.add(b);
        if (x.w.head) |h| set.add(h.buf);
        if (x.w.fp4_head) |fh| set.add(fh.buf);
        if (x.top.fp4_buf) |fb| set.add(fb);
        if (x.top.fp4_w) |fw| set.add(fw.buf);
        if (x.top.fp4_s) |fs| set.add(fs.buf);
        for (x.w.stages) |*l| {
            set.add(l.arena);
            set.add(l.table);
            for (l.backing()) |b| set.add(b);
        }
        set.commit();
        set.requestResidency();
        x.queue.addResidencySet(set);
        std.log.info("dsv41 dfly2: {d:.1} GiB kept resident in its own set", .{mtl.ResidencySet.gibs(set.allocatedSize())});
        return set;
    }

    pub fn deinit(x: *Pass) void {
        x.waitQueued() catch {};
        if (x.resident) |set| {
            x.queue.removeResidencySet(set);
            set.deinit();
        }
        x.work_buf.deinit();
        x.b.deinit();
        x.a.destroy(x);
    }

    pub fn pass(x: *Pass) iface.Pass {
        return .{
            .ptr = x,
            .vtable = &.{
                .ingest = ingestFn,
                .propose = proposeFn,
                .reset = resetFn,
                .markov = markovFn,
                .begin = beginFn,
                .collect = collectFn,
            },
        };
    }

    fn self(ptr: *anyopaque) *Pass {
        return @ptrCast(@alignCast(ptr));
    }

    fn ingestFn(_: *anyopaque, _: u32, _: u64, _: iface.Taps, _: []const u32) anyerror!void {
        // DFly2 keeps zero KV cache of its own; target windows/pool/sel/hfn are read directly!
    }

    fn resetFn(ptr: *anyopaque, _: u32) void {
        self(ptr).waitQueued() catch {};
    }

    fn markovFn(_: *anyopaque) ?host.dspark.Markov {
        return null;
    }

    fn proposeFn(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const x = self(ptr);
        if (x.begun != .none) return error.PassBegun;
        return x.proposeAll(asks, out);
    }

    fn beginFn(ptr: *anyopaque, asks: []const iface.Ask) anyerror!void {
        const x = self(ptr);
        if (x.begun != .none) return error.PassBegun;
        if (asks.len == 0 or asks.len > x.saved_asks.len) return error.TooManySlots;
        @memcpy(x.saved_asks[0..asks.len], asks);
        x.n_saved = asks.len;
        if (asks.len <= max_asks) {
            try x.submitChunk(x.saved_asks[0..asks.len]);
            x.begun = .queued;
        } else {
            x.begun = .later;
        }
    }

    fn collectFn(ptr: *anyopaque, out: []iface.Proposal) anyerror!void {
        const x = self(ptr);
        const how = x.begun;
        x.begun = .none;
        if (out.len != x.n_saved) return error.BadOutput;
        switch (how) {
            .none => return error.NothingBegun,
            .later => return x.proposeAll(x.saved_asks[0..x.n_saved], out),
            .queued => {
                try x.waitQueued();
                try x.readOut(x.n_saved, out);
            },
        }
    }

    fn proposeAll(x: *Pass, asks: []const iface.Ask, out: []iface.Proposal) !void {
        if (asks.len != out.len) return error.BadOutput;
        var at: usize = 0;
        while (at < asks.len) : (at += max_asks) {
            const m = @min(max_asks, asks.len - at);
            try x.submitChunk(asks[at..][0..m]);
            try x.waitQueued();
            try x.readOut(m, out[at..][0..m]);
        }
    }

    fn waitQueued(x: *Pass) !void {
        const cb = x.queued_cb orelse return;
        x.queued_cb = null;
        defer cb.release();
        cb.wait();
        if (x.prof) |p| {
            p.event(.propose_wall, p.clock() -| x.queued_t0);
            p.event(.propose_gpu, round_prof.secondsNs(cb.gpuSeconds()));
        }
        if (cb.failure()) |msg| {
            std.debug.print("dfly2 command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
    }

    fn readOut(x: *const Pass, m: usize, out: []iface.Proposal) !void {
        const B: usize = x.c.dspark_block;
        const n: usize = @min(B, draft_tokens);
        const drafts: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, (x.work_buf.contents() + x.drafts_ref.off)[0 .. m * draft_tokens * 4]));
        const conf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, (x.work_buf.contents() + x.conf_ref.off)[0 .. m * draft_tokens * 4]));
        for (out, 0..) |*o, j| {
            if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
            @memcpy(o.drafts[0..n], drafts[j * draft_tokens ..][0..n]);
            @memcpy(o.conf[0..n], conf[j * draft_tokens ..][0..n]);
            if (B > n) {
                @memset(o.drafts[n..], o.drafts[n - 1]);
                @memset(o.conf[n..], 0);
            }
            if (o.cand) |t| @memset(t, -1);
            if (o.base) |t| @memset(t, -std.math.inf(f32));
        }
    }

    fn ctx(x: *const Pass, rows: u32) Ctx {
        return .{ .c = x.c, .p = x.p, .s = x.s, .slot = &x.noslot, .tables = x.tables, .p0 = 0, .rows = rows };
    }

    fn submitChunk(x: *Pass, asks: []const iface.Ask) !void {
        try x.waitQueued();
        const M = asks.len;
        if (M == 0 or M > max_asks) return error.TooManySlots;
        const plans: []sioq_ops.Dfly2AskPlan = @alignCast(std.mem.bytesAsSlice(sioq_ops.Dfly2AskPlan, (x.work_buf.contents() + x.asks_ref.off)[0 .. M * @sizeOf(sioq_ops.Dfly2AskPlan)]));
        const nw = kv.windowSlots(x.c);

        for (asks, 0..) |a, j| {
            if (a.slot >= x.t.slots.len) return error.BadSlot;
            if (a.start + block_size > x.tables.positions or a.anchor >= x.c.vocab) return error.PastLimit;
            const kvs = &x.t.slots[a.slot].kv;
            const pool_reg = &kvs.regions[20];
            plans[j] = .{
                .win_addr = .{
                    kvs.regions[28].window.gpuAddress(),
                    kvs.regions[32].window.gpuAddress(),
                    kvs.regions[36].window.gpuAddress(),
                },
                .pool_addr = if (pool_reg.pool) |pb| pb.gpuAddress() + pool_reg.pool_off else 0,
                .sel_addr = if (kvs.dfly_sel) |sb| sb.gpuAddress() else 0,
                .hfn_addr = if (kvs.dfly_hfn) |hb| hb.gpuAddress() else 0,
                .seed = a.params.seed,
                .pos0 = a.params.pos0,
                .p = @intCast(a.start),
                .nw = nw,
                .anchor = a.anchor,
                .sampled = @intFromBool(a.params.sampled),
                .temp = @floatCast(@max(a.params.temperature, 1e-6)),
            };
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        x.queued_t0 = if (x.prof) |p| p.clock() else 0;
        x.queue.roundBegin("dfly2_propose");
        defer x.queue.roundEnd();

        const cb = x.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const res = x.encodeChunk(e, asks);
        e.end();
        try res;
        cb.commit();
        x.queued_cb = cb.retain();
    }

    fn declareSlots(x: *const Pass, e: mtl.ComputeEncoder, asks: []const iface.Ask) void {
        var ids: [max_asks * 6]mtl.objc.Id = undefined;
        var n: usize = 0;
        for (asks) |a| {
            const kvs = &x.t.slots[a.slot].kv;
            for (sioq_ops.dfly_target_layers) |tl| {
                ids[n] = kvs.regions[tl].window.id;
                n += 1;
            }
            if (kvs.regions[20].pool) |pb| {
                ids[n] = pb.id;
                n += 1;
            }
            if (kvs.dfly_sel) |sb| {
                ids[n] = sb.id;
                n += 1;
            }
            if (kvs.dfly_hfn) |hb| {
                ids[n] = hb.id;
                n += 1;
            }
        }
        if (n > 0) e.useResources(ids[0..n], mtl.ResourceUsage.read);
    }

    fn encodeChunk(x: *const Pass, e: mtl.ComputeEncoder, asks: []const iface.Ask) !void {
        const M: u32 = @intCast(asks.len);
        const BR: u32 = M * block_size;
        const c = x.c;
        const nx = &x.p.sioq.?;
        const gp = &x.p.glue;
        const H = c.hidden;
        const D = c.head_dim;
        const QL = c.q_lora;
        const G = c.o_groups;
        const kg = c.heads / G * D;
        const ol = c.o_lora;
        const comp_table: Ref = .{ .buf = x.tables.of(.compressed) };

        x.declareSlots(e, asks);

        // -----------------------------------------------------------------
        // Step A: MTPFusion (`slot0`) + 4-stream mHC block embedding init
        // -----------------------------------------------------------------
        e.setPipeline(nx.dfly2_mtp_prep);
        e.setBuffer(x.top.embed.buf, x.top.embed.off, 0);
        e.setBuffer(x.w.mtp_enorm.buf, x.w.mtp_enorm.off, 1);
        e.setBuffer(x.w.mtp_hnorm.buf, x.w.mtp_hnorm.off, 2);
        e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 3);
        e.setBuffer(x.hc_in_ref.buf, x.hc_in_ref.off, 4);
        e.setBuffer(x.cur_tok_ref.buf, x.cur_tok_ref.off, 5);
        e.setValue(sioq_ops.Dfly2PrepArgs{
            .asks = M,
            .block_size = block_size,
            .hidden = H,
            .vocab = c.vocab,
            .mask_token = x.w.mask_token,
            .eps = c.eps,
        }, 6);
        e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.hc_in_ref, x.w.mtp_eh_proj.w, x.w.mtp_eh_proj.s, x.fused_tmp_ref, 2 * H, H, M, false, .{});
        e.barrier();

        e.setPipeline(nx.dfly2_embed_init);
        e.setBuffer(x.top.embed.buf, x.top.embed.off, 0);
        e.setBuffer(x.fused_tmp_ref.buf, x.fused_tmp_ref.off, 1);
        e.setBuffer(x.w.mtp_gate.buf, x.w.mtp_gate.off, 2);
        e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 3);
        e.setBuffer(x.b.streams[0].buf, x.b.streams[0].off, 4);
        e.setBuffer(x.b.pres[0].buf, x.b.pres[0].off, 5);
        e.setBuffer(x.pos_ref.buf, x.pos_ref.off, 6);
        e.setValue(sioq_ops.Dfly2PrepArgs{
            .asks = M,
            .block_size = block_size,
            .hidden = H,
            .vocab = c.vocab,
            .mask_token = x.w.mask_token,
            .eps = c.eps,
        }, 7);
        e.dispatchGroups(mtl.Size.of(BR, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // -----------------------------------------------------------------
        // Step B: 3 Draft Stages (paired with target layers 28, 32, 36)
        // -----------------------------------------------------------------
        const cx_blk = x.ctx(BR);
        const moe_shape: moe.Shape = .{
            .experts = c.dspark_experts,
            .topk = c.dspark_topk,
            .route = x.p.route_dspark.?,
            .plan = x.p.gate_plan_dspark,
        };
        for (x.w.stages, 0..) |*sw, si| {
            const a_idx = si % 2;
            const io: layer.Io = .{
                .x = x.b.streams[a_idx],
                .pre = x.b.pres[a_idx],
                .x_out = x.b.streams[1 - a_idx],
                .pre_out = x.b.pres[1 - a_idx],
            };
            const ma = try layer.mixNorm(&cx_blk, e, io.x, sw.hc_attn, x.s.mix_a, io.pre, sw.attn_norm, .{ x.s.h, x.s.hn, x.s.hq });
            e.barrier();
            layer.mixFin(&cx_blk, e, ma);

            // Fused concatenated `[wq_a; wkv]` NAX GEMM -> single `qkv_norm_rope` -> `wq_b` -> in-register Q-RoPE `stage_attn`
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.s.hn, x.w.stage_wqkv[si].w, x.w.stage_wqkv[si].s, x.qkv_tmp_ref, H, QL + D, BR, false, .{});
            e.barrier();

            e.setPipeline(nx.dfly2_qkv_norm_rope);
            e.setBuffer(x.qkv_tmp_ref.buf, x.qkv_tmp_ref.off, 0);
            e.setBuffer(sw.q_norm.buf, sw.q_norm.off, 1);
            e.setBuffer(sw.kv_norm.buf, sw.kv_norm.off, 2);
            e.setBuffer(x.pos_ref.buf, x.pos_ref.off, 3);
            e.setBuffer(comp_table.buf, comp_table.off, 4);
            e.setBuffer(x.s.qr.buf, x.s.qr.off, 5);
            e.setBuffer(x.block_k_ref.buf, x.block_k_ref.off, 6);
            e.setValue(sioq_ops.Dfly2QkvNormArgs{ .rows = BR, .q_dim = QL, .kv_dim = D, .eps = c.eps }, 7);
            e.dispatchGroups(mtl.Size.of(BR, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            try cx_blk.proj(e, x.s.qr, sw.wq_b, x.s.q, false);
            e.barrier();

            // 646-key Dual-Source M5 NAX 32-head MQA (`window + pool@sel + 6 block keys`, in-register forward Q RoPE + inv O RoPE!)
            e.setPipeline(nx.dfly2_stage_attn);
            e.setBuffer(x.s.q.buf, x.s.q.off, 0);
            e.setBuffer(x.block_k_ref.buf, x.block_k_ref.off, 1);
            e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 2);
            e.setBuffer(sw.sink.buf, sw.sink.off, 3);
            e.setBuffer(comp_table.buf, comp_table.off, 4);
            e.setBuffer(x.s.o.buf, x.s.o.off, 5);
            e.setValue(sioq_ops.Dfly2AttnArgs{
                .rows = BR,
                .heads = c.heads,
                .block_size = block_size,
                .stage = @intCast(si),
                .with_block = 1,
                .apply_inv_rope = 3, // bit 0 = inv_rope on store, bit 1 = fwd_q_rope on load
                .scale = attn.scale(),
            }, 6);
            e.dispatchGroups(mtl.Size.of(BR, (c.heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            try layer_attn.output(&cx_blk, e, sw);
            e.barrier();

            try layer.ffn(&cx_blk, e, sw, io, moe_shape);
        }

        // -----------------------------------------------------------------
        // Step C: Collapse mHC streams -> `final_norm` -> `h_out[M * 6]`
        // -----------------------------------------------------------------
        const last = x.w.stages.len % 2;
        if (H >= 256 and H <= pipelines.fold.max_dim and H % 32 == 0) {
            const o_fold = pipelines.fold;
            const hout_o = ctx_.cv(o_fold.Ref, x.h_out_ref);
            try o_fold.prenormNoH(&x.p.fold, e, ctx_.cv(o_fold.Ref, x.b.streams[last]), ctx_.cv(o_fold.Ref, x.b.pres[last]), ctx_.cv(o_fold.Ref, x.w.final_norm), hout_o, hout_o, hout_o, BR, H, c.eps);
            e.barrier();
        } else {
            cl.hcpre(x.p, e, x.b.streams[last], x.b.pres[last], x.b.hf, BR, H);
            e.barrier();
            g.rmsnorm(gp, e, x.b.hf, x.w.final_norm, x.h_out_ref, BR, H, c.eps);
            e.barrier();
        }

        // -----------------------------------------------------------------
        // Step D: Step 0 `hc_block_k[0]` + Steps 1..5 Fused Autoregressive HC
        //         + SLC-Resident FP4+FP16 `lm_head` + GPU Pick (`0` CPU syncs)
        // -----------------------------------------------------------------
        if (!x.full_head) {
            const fh = x.w.head.?;
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.h_out_ref, fh.fp8.w, fh.fp8.s, x.b.logits, H, c.vocab, BR, true, .{});
        }

        e.setPipeline(nx.dfly2_hc_prep);
        e.setBuffer(x.h_out_ref.buf, x.h_out_ref.off, 0);
        e.setBuffer(x.top.embed.buf, x.top.embed.off, 1);
        e.setBuffer(x.w.hc_hidden_norm.buf, x.w.hc_hidden_norm.off, 2);
        e.setBuffer(x.w.hc_embed_norm.buf, x.w.hc_embed_norm.off, 3);
        e.setBuffer(x.cur_tok_ref.buf, x.cur_tok_ref.off, 4);
        e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 5);
        e.setBuffer(x.hc_in_ref.buf, x.hc_in_ref.off, 6);
        e.setBuffer(x.step_pos_ref.buf, x.step_pos_ref.off, 7);
        e.setValue(sioq_ops.Dfly2PrepArgs{
            .asks = M,
            .block_size = block_size,
            .hidden = H,
            .vocab = c.vocab,
            .mask_token = x.w.mask_token,
            .step = 0,
            .eps = c.eps,
        }, 8);
        e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        if (!x.full_head) {
            e.setPipeline(nx.dfly2_top512);
            e.setBuffer(x.b.logits.buf, x.b.logits.off, 0);
            e.setBuffer(x.cand_ids_ref.buf, x.cand_ids_ref.off, 1);
            e.setValue(sioq_ops.Dfly2TopArgs{
                .asks = M,
                .block_size = block_size,
                .drafts_per_ask = draft_tokens,
                .vocab = c.vocab,
            }, 2);
            e.dispatchGroups(mtl.Size.of(M * draft_tokens, 1, 1), mtl.Size.of(256, 1, 1));
        }

        sioq_ops.encodeL0Bf16DecStrided(nx, e, x.hc_in_ref, x.w.hc_kv_in, x.s.kv, 2 * H, D, M, false, .{});
        e.barrier();
        e.setPipeline(nx.dfly2_kv_norm_rope_bgate);
        e.setBuffer(x.s.kv.buf, x.s.kv.off, 0);
        e.setBuffer(x.w.hc_kv_norm.buf, x.w.hc_kv_norm.off, 1);
        e.setBuffer(x.step_pos_ref.buf, x.step_pos_ref.off, 2);
        e.setBuffer(comp_table.buf, comp_table.off, 3);
        e.setBuffer(x.hc_block_k_ref.buf, x.hc_block_k_ref.off, 4);
        e.setBuffer(x.hc_bgate_ref.buf, x.hc_bgate_ref.off, 5);
        e.setValue(sioq_ops.Dfly2KvBgateArgs{ .rows = M, .in_stride = D, .kv_dim = D, .bgate_dim = 0, .eps = c.eps }, 6);
        e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // Steps 1 .. 5 (`draft_idx = step - 1 = 0 .. 4`)
        const guq_tgs: u32 = ((H + 255) / 256) + 1;
        for (1..block_size) |step_usize| {
            const step: u32 = @intCast(step_usize);

            // 1. Build `hc_in = [hidden_norm(h_out[step]) :: embed_norm(E(cur_tok))]`
            e.setPipeline(nx.dfly2_hc_prep);
            e.setBuffer(x.h_out_ref.buf, x.h_out_ref.off, 0);
            e.setBuffer(x.top.embed.buf, x.top.embed.off, 1);
            e.setBuffer(x.w.hc_hidden_norm.buf, x.w.hc_hidden_norm.off, 2);
            e.setBuffer(x.w.hc_embed_norm.buf, x.w.hc_embed_norm.off, 3);
            e.setBuffer(x.cur_tok_ref.buf, x.cur_tok_ref.off, 4);
            e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 5);
            e.setBuffer(x.hc_in_ref.buf, x.hc_in_ref.off, 6);
            e.setBuffer(x.step_pos_ref.buf, x.step_pos_ref.off, 7);
            e.setValue(sioq_ops.Dfly2PrepArgs{
                .asks = M,
                .block_size = block_size,
                .hidden = H,
                .vocab = c.vocab,
                .mask_token = x.w.mask_token,
                .step = step,
                .eps = c.eps,
            }, 8);
            e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // 2. Parallel Wave: concatenated `hc_guq_proj` (`[11520, 10240]`), `hc_kv_in` (BF16), `hc_block_gate` (BF16 -> f32)
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.hc_in_ref, x.w.hc_guq_proj.w, x.w.hc_guq_proj.s, x.hc_guq_ref, 2 * H, 2 * H + QL, M, false, .{});
            sioq_ops.encodeL0Bf16DecStrided(nx, e, x.hc_in_ref, x.w.hc_kv_in, x.s.kv, 2 * H, D, M, false, .{});
            sioq_ops.encodeL0Bf16DecStrided(nx, e, x.hc_in_ref, x.w.hc_block_gate, x.hc_bgate_ref, 2 * H, c.heads, M, true, .{});
            e.barrier();

            // 3. Parallel Wave: fused `unclamped SwiGLU + q_norm` AND fused `kv_norm + RoPE -> hc_block_k[step]`
            e.setPipeline(nx.dfly2_hc_guq_swiglu_qnorm);
            e.setBuffer(x.hc_guq_ref.buf, x.hc_guq_ref.off, 0);
            e.setBuffer(x.w.hc_q_norm.buf, x.w.hc_q_norm.off, 1);
            e.setBuffer(x.hc_act_ref.buf, x.hc_act_ref.off, 2);
            e.setBuffer(x.s.qr.buf, x.s.qr.off, 3);
            e.setValue(sioq_ops.Dfly2HcGuqArgs{ .asks = M, .hidden = H, .q_dim = QL, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(guq_tgs, M, 1), mtl.Size.of(256, 1, 1));

            const step_k_ref = plus(x.hc_block_k_ref, step_usize * max_asks * @as(usize, D) * 2);
            e.setPipeline(nx.dfly2_kv_norm_rope_bgate);
            e.setBuffer(x.s.kv.buf, x.s.kv.off, 0);
            e.setBuffer(x.w.hc_kv_norm.buf, x.w.hc_kv_norm.off, 1);
            e.setBuffer(x.step_pos_ref.buf, x.step_pos_ref.off, 2);
            e.setBuffer(comp_table.buf, comp_table.off, 3);
            e.setBuffer(step_k_ref.buf, step_k_ref.off, 4);
            e.setBuffer(x.hc_bgate_ref.buf, x.hc_bgate_ref.off, 5);
            e.setValue(sioq_ops.Dfly2KvBgateArgs{ .rows = M, .in_stride = D, .kv_dim = D, .bgate_dim = 0, .eps = c.eps }, 6);
            e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // 4. Parallel Wave: `down_proj` + `wq_b` (`q` RoPE is fused into steps 5 & 6!)
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.hc_act_ref, x.w.hc_down_proj.w, x.w.hc_down_proj.s, x.hc_mlp_ref, H, H, M, false, .{});
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.s.qr, x.w.hc_wq_b.w, x.w.hc_wq_b.s, x.s.q, QL, c.heads * D, M, false, .{});
            e.barrier();

            // 5. Context Read (`source_layer = -1` -> stage 2 = target layer 36, in-register forward Q RoPE, un-rotated `hc_ctx_read_ref`)
            e.setPipeline(nx.dfly2_stage_attn);
            e.setBuffer(x.s.q.buf, x.s.q.off, 0);
            e.setBuffer(x.block_k_ref.buf, x.block_k_ref.off, 1);
            e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 2);
            e.setBuffer(x.w.hc_attn_sink.buf, x.w.hc_attn_sink.off, 3);
            e.setBuffer(comp_table.buf, comp_table.off, 4);
            e.setBuffer(x.hc_ctx_read_ref.buf, x.hc_ctx_read_ref.off, 5);
            e.setValue(sioq_ops.Dfly2AttnArgs{
                .rows = M,
                .heads = c.heads,
                .block_size = block_size,
                .stage = 2,
                .with_block = 0,
                .apply_inv_rope = 2, // bit 1 = forward Q RoPE on load, bit 0 = 0 (no inv RoPE)
                .step = step,
                .scale = attn.scale(),
            }, 6);
            e.dispatchGroups(mtl.Size.of(M, (c.heads + 31) / 32, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // 6. Gated Causal Block Read (`k = 0..step`, in-register forward Q RoPE) + Context Sum + Inverse RoPE -> `s.o`
            e.setPipeline(nx.dfly2_hc_block_gated);
            e.setBuffer(x.s.q.buf, x.s.q.off, 0);
            e.setBuffer(x.hc_ctx_read_ref.buf, x.hc_ctx_read_ref.off, 1);
            e.setBuffer(x.hc_block_k_ref.buf, x.hc_block_k_ref.off, 2);
            e.setBuffer(x.hc_bgate_ref.buf, x.hc_bgate_ref.off, 3);
            e.setBuffer(x.w.hc_block_sink.buf, x.w.hc_block_sink.off, 4);
            e.setBuffer(x.w.hc_block_rel_bias.buf, x.w.hc_block_rel_bias.off, 5);
            e.setBuffer(x.w.hc_block_gate_bias.buf, x.w.hc_block_gate_bias.off, 6);
            e.setBuffer(comp_table.buf, comp_table.off, 7);
            e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 8);
            e.setBuffer(x.s.o.buf, x.s.o.off, 9);
            e.setValue(sioq_ops.Dfly2BlockGatedArgs{
                .asks = M,
                .heads = c.heads,
                .max_asks = @intCast(max_asks),
                .step = step,
                .scale = attn.scale(),
                .pad0 = 1, // apply forward Q RoPE in registers!
            }, 10);
            e.dispatchGroups(mtl.Size.of(c.heads, M, 1), mtl.Size.of(128, 1, 1));
            e.barrier();

            // 7. Grouped Output (`hc_wo_a` strided -> `hc_wo_b` -> `s.aout`) + Residual Sum -> `b.hfn`
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.s.o, x.w.hc_wo_a.w, x.w.hc_wo_a.s, x.s.ob, kg, ol, M, false, .{
                .n = G,
                .x_row_stride = G * kg,
                .y_row_stride = G * ol,
                .xs = @as(i64, kg) * 2,
                .ws = @as(i64, ol) * kg,
                .ss = @as(i64, ol / 32) * (kg / 32),
                .ys = @as(i64, ol) * 2,
            });
            e.barrier();
            sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.s.ob, x.w.hc_wo_b.w, x.w.hc_wo_b.s, x.s.aout, G * ol, H, M, false, .{});
            e.barrier();

            e.setPipeline(nx.dfly2_add3_bf16);
            e.setBuffer(x.h_out_ref.buf, x.h_out_ref.off, 0);
            e.setBuffer(x.hc_mlp_ref.buf, x.hc_mlp_ref.off, 1);
            e.setBuffer(x.s.aout.buf, x.s.aout.off, 2);
            e.setBuffer(x.b.hfn.buf, x.b.hfn.off, 3);
            e.setValue(sioq_ops.Dfly2Add3Args{ .asks = M, .block_size = block_size, .step = step, .hidden = H }, 4);
            e.dispatchGroups(mtl.Size.of((H + 255) / 256, M, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            // 8. SLC-Resident `FP4+FP16` (`355 MiB` < `512 MiB` M5 Ultra SLC), target `I8Head`, `FP8`, or target `BF16` `lm_head` + GPU Pick
            const use_top512 = !x.full_head and x.w.head != null;
            if (!use_top512) {
                if (x.w.fp4_head) |fh| {
                    sioq_ops.encodeL0Fp4hVec16DecF32(nx, e, x.b.hfn, fh.w, fh.s, x.b.logits, H, c.vocab, M);
                } else if (x.top.fp4_w) |fw| {
                    if (x.top.cert_is_i8) {
                        sioq_ops.encodeL0I8hDecF32(nx, e, x.b.hfn, fw, x.top.fp4_s.?, x.b.logits, H, c.vocab, M);
                    } else {
                        sioq_ops.encodeL0Fp4hVec16DecF32(nx, e, x.b.hfn, fw, x.top.fp4_s.?, x.b.logits, H, c.vocab, M);
                    }
                } else if (x.w.head) |fh8| {
                    sioq_ops.encodeL0Fp8Blk32Dec(nx, e, x.b.hfn, fh8.fp8.w, fh8.fp8.s, x.b.logits, H, c.vocab, M, true, .{});
                } else {
                    sioq_ops.encodeL0Bf16DecF32(nx, e, x.b.hfn, x.top.head, x.b.logits, H, c.vocab, M);
                }
            } else {
                const fh8 = x.w.head.?;
                e.setPipeline(nx.dfly2_score_top512);
                e.setBuffer(x.b.hfn.buf, x.b.hfn.off, 0);
                e.setBuffer(fh8.fp8.w.buf, fh8.fp8.w.off, 1);
                e.setBuffer(fh8.fp8.s.buf, fh8.fp8.s.off, 2);
                e.setBuffer(x.cand_ids_ref.buf, x.cand_ids_ref.off, 3);
                e.setBuffer(x.b.logits.buf, x.b.logits.off, 4);
                e.setValue(sioq_ops.Dfly2ScoreArgs{
                    .asks = M,
                    .block_size = block_size,
                    .drafts_per_ask = draft_tokens,
                    .draft_idx = step - 1,
                    .hidden = H,
                    .vocab = c.vocab,
                }, 5);
                e.dispatchGroups(mtl.Size.of(64, M, 1), mtl.Size.of(256, 1, 1));
            }
            e.barrier();

            e.setPipeline(nx.dfly2_pick);
            e.setBuffer(x.b.logits.buf, x.b.logits.off, 0);
            e.setBuffer(x.asks_ref.buf, x.asks_ref.off, 1);
            e.setBuffer(x.drafts_ref.buf, x.drafts_ref.off, 2);
            e.setBuffer(x.conf_ref.buf, x.conf_ref.off, 3);
            e.setBuffer(x.cur_tok_ref.buf, x.cur_tok_ref.off, 4);
            e.setValue(sioq_ops.Dfly2PickArgs{
                .asks = M,
                .drafts_per_ask = draft_tokens,
                .draft_idx = step - 1,
                .vocab = c.vocab,
                .block_size = if (use_top512) block_size else 0,
                .step = if (use_top512) step else 0,
            }, 5);
            e.setBuffer(x.cand_ids_ref.buf, x.cand_ids_ref.off, 6);
            e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
        }
    }
};
