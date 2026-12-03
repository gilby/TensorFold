//! A layer's MoE for one launch: the route, the routed MXFP4 experts, the shared FP8 expert and their join.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const cv = ctx_.cv;

/// A block's routed experts: count, picks a token and route kernel; `plan`: gate, route and plan as one launch.
pub const Shape = struct { experts: u32, topk: u32, route: mtl.Pipeline, plan: ?mtl.Pipeline = null, plan_256: ?mtl.Pipeline = null };

/// Optional next layer's `hc_pre + rmsnorm` fused into `combpost` (R28.1, 0-ULP).
pub const NextNorm = struct { pre: ctx_.Ref, w: ctx_.Ref, hn: ctx_.Ref };

/// Where the MoE's output goes: hc_post of it with the residual streams `res` by `post` and `comb` into `out`.
pub const Join = struct { res: ctx_.Ref, post: ctx_.Ref, comb: ctx_.Ref, out: ctx_.Ref, next_norm: ?NextNorm = null };

/// hn2 and hq2 [rows][hidden] through the routed and shared experts, joined and hc_post'ed into `j.out`.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, j: Join) !void {
    return encodeWith(x, e, w, .{ .experts = x.c.experts, .topk = x.c.topk, .route = x.p.route, .plan = x.p.gate_plan, .plan_256 = x.p.gate_plan_256 }, j, null);
}

/// The same for a block of another shape (a DSpark stage); `fin`: hc mixes whose sums ran beside the first wave.
pub fn encodeWith(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, sh: Shape, j: Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const rt: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };
    const table: ex.Ref = .{ .buf = w.table };
    const has_sioq_experts = if (w.sioq) |*nl| (nl.hasExperts() and x.p.sioq != null) else false;
    const has_tfq5_experts = w.tfq5 != null and x.p.tfq5 != null;
    const has_fitq_experts = w.fitq != null and x.p.fitq != null;
    const has_ext_experts = has_sioq_experts or has_tfq5_experts or has_fitq_experts;
    const has_sioq_shared = if (w.sioq) |*nl| (nl.hasShared() and x.p.sioq != null) else false;
    const skip_shared = !has_sioq_shared and w.shared[0].n == 0;
    const use_route_nax_cand = if (x.p.sioq) |*nx|
        (nx.useDecNaxProj(R) and nx.use_route_nax and R <= 384 and sh.experts <= 384 and sh.experts % 16 == 0 and c.hidden % 128 == 0 and sh.topk <= 8)
    else
        false;
    if (if (!x.prefill_batch and (R <= 96 or use_route_nax_cand)) sh.plan else null) |pp| {
        // the gate's logits, route and plan in one launch beside the shared expert (safetensors FP8 or SIOQ)
        const sh_in = if (x.p.sioq != null) s.hn2 else s.hq2;
        const sh_act = if (x.p.sioq != null) s.sact else s.sactq;
        const use_route_nax = use_route_nax_cand;
        const use_256 = !use_route_nax and (R <= 2 or R >= 24) and sh.plan_256 != null and sh.experts <= 512 and (if (std.c.getenv("TF_DSV41_ROUTE_256")) |v| v[0] != '0' else true);
        var hybrid_indirect_ready = false;
        if (use_route_nax) {
            const nx = &x.p.sioq.?;
            const nl_opt = if (has_sioq_experts) &w.sioq.? else null;
            const emit_hyb = if (nl_opt) |nl| (pipelines.sioq.canUseL0Fused(nl) and pipelines.sioq.willUseHybridDecodeMoe(nx, nl, R)) else false;
            const w1_rows: u32 = if (emit_hyb) nl_opt.?.w1_experts.?.rows else c.expert_width;
            const w2_rows: u32 = if (emit_hyb) nl_opt.?.w2_experts.?.rows else c.hidden;
            if (R <= 16) {
                pipelines.sioq.encodeL0Dsv41RouteGatePlanNaxEx(nx, e, rt.logits, rt.bias, rt.bias_vl, rt.image, rt.picks, rt.weights, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale, w1_rows, w2_rows, emit_hyb);
            } else {
                pipelines.sioq.encodeL0Dsv41RouteGatePlanNaxR96(nx, e, rt.logits, rt.bias, rt.bias_vl, rt.image, rt.picks, rt.weights, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale, w1_rows, w2_rows, emit_hyb);
            }
            hybrid_indirect_ready = emit_hyb;
        } else if (use_256) {
            g.gatePlan256(sh.plan_256.?, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        } else {
            g.gatePlan(pp, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        }
        if (!has_sioq_shared and !skip_shared) {
            if (x.p.sioq) |*nx| {
                if (nx.has_nax) {
                    pipelines.sioq.encodeL0Fp8SwigluDec(nx, e, s.hn2, w.shared[0].w, w.shared[0].s, w.shared[2].w, w.shared[2].s, s.sact, c.hidden, c.expert_width, R, c.swiglu_limit);
                } else {
                    try sharedUp(x, e, w, sh_in);
                }
            } else {
                try sharedUp(x, e, w, sh_in);
            }
        }
        if (!has_ext_experts) ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
        e.barrier();
        if (fin) |m| {
            if (x.p.sioq != null and (m.h.dim & 3) == 0) {
                f.mixFinish32(&x.p.fused, e, m, R);
            } else {
                f.mixFinish(&x.p.fused, e, m, R);
            }
        }
        if (has_sioq_shared) {
            pipelines.sioq.encodeSharedExpert(&x.p.sioq.?, e, &w.sioq.?, s.hn2, s.sout, R, c.swiglu_limit, true);
            e.barrier();
        } else if (!skip_shared and (x.p.sioq == null or !x.p.sioq.?.has_nax)) {
            f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
        }
        if (has_sioq_experts) {
            const nl = &w.sioq.?;
            const nx = &x.p.sioq.?;
            if (nx.route_hist_buf != null and w.layer < c.layers) {
                pipelines.sioq.encodeRouteHistAccum(nx, e, s.plan[0], s.plan[1], w.layer);
            }
            if (pipelines.sioq.canUseL0Fused(nl)) {
                const allow_hyb = if (nx.has_nax) nx.useDecNaxProj(R) else true;
                pipelines.sioq.encodeL0FusedDecodeUpWithHybrid(nx, e, nl, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.act, R, sh.topk, sh.experts, c.swiglu_limit, false, allow_hyb, hybrid_indirect_ready);
                e.barrier();
                // Phase 4 (H8): Single-launch R=1..6 Wave 3 (shared[1] + deduplicated routed w2 + combpost + hc_post + optional next_pre -> nn.hn) across ALL 40/40 layers!
                if (R >= 1 and R <= 6 and !has_sioq_shared and nx.use_fused_down_comb_r6 and
                    pipelines.sioq.canUseFusedDownSharedCombpostR6(nx, nl, R, c.expert_width))
                {
                    const per_grp = ex.perGroup(call);
                    const groups = sh.experts / per_grp;
                    const sh_w: ?ctx_.Ref = if (skip_shared) null else w.shared[1].w;
                    const sh_s: ?ctx_.Ref = if (skip_shared) null else w.shared[1].s;
                    pipelines.sioq.encodeL0FusedDecodeDownSharedCombpostR6(
                        nx,
                        e,
                        nl,
                        s.act,
                        s.plan[0],
                        s.plan[1],
                        s.plan[2],
                        s.picks,
                        s.wts,
                        sh_act,
                        sh_w,
                        sh_s,
                        j.res,
                        j.post,
                        j.comb,
                        j.out,
                        if (j.next_norm) |nn| nn.pre else null,
                        if (j.next_norm) |nn| nn.hn else null,
                        R,
                        sh.topk,
                        per_grp,
                        groups,
                    );
                    if (j.next_norm) |nn| {
                        e.barrier();
                        g.rmsnorm(gp, e, nn.hn, nn.w, nn.hn, R, c.hidden, c.eps);
                    }
                    return;
                }
                // R36.3a: Single-launch R==1 Wave 3 (shared[1] + topk routed w2 + combpost + hc_post -> j.out, -40 barriers/tok, 0-ULP vs R>1!).
                if (R == 1 and !has_sioq_shared and j.next_norm == null and nx.use_fused_down_comb and
                    pipelines.sioq.canUseFusedDownSharedCombpost(nx, nl, R, c.expert_width))
                {
                    const per_grp = ex.perGroup(call);
                    const groups = sh.experts / per_grp;
                    const sh_w: ?ctx_.Ref = if (skip_shared) null else w.shared[1].w;
                    const sh_s: ?ctx_.Ref = if (skip_shared) null else w.shared[1].s;
                    pipelines.sioq.encodeL0FusedDecodeDownSharedCombpost(
                        nx,
                        e,
                        nl,
                        s.act,
                        s.picks,
                        s.plan[3],
                        s.wts,
                        sh_act,
                        sh_w,
                        sh_s,
                        j.res,
                        j.post,
                        j.comb,
                        j.out,
                        sh.topk,
                        per_grp,
                        groups,
                    );
                    return;
                }
                if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
                pipelines.sioq.encodeL0FusedDecodeDownWithHybrid(nx, e, nl, s.act, s.plan[0], s.plan[1], s.plan[2], s.wts, s.eout, R, sh.topk, sh.experts, false, allow_hyb);
                e.barrier();
                return join(x, e, sh, j, call, skip_shared);
            }
            if (!has_sioq_shared and !skip_shared) {
                e.barrier();
                try x.proj(e, sh_act, w.shared[1], s.sout, false);
            }
            pipelines.sioq.encodeMoeBlock(nx, e, nl, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.eout, R, sh.topk, sh.experts, c.swiglu_limit, true);
            e.barrier();
            return join(x, e, sh, j, call, skip_shared);
        }
        if (has_tfq5_experts) {
            if (!has_sioq_shared and !skip_shared) {
                e.barrier();
                try x.proj(e, sh_act, w.shared[1], s.sout, false);
            }
            pipelines.tfq5.encodeMoe(&x.p.tfq5.?, e, &w.tfq5.?, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.act, s.eout, R, sh.topk, c.swiglu_limit);
            e.barrier();
            return join(x, e, sh, j, call, skip_shared);
        }
        if (has_fitq_experts) {
            if (!has_sioq_shared and !skip_shared) {
                e.barrier();
                try x.proj(e, sh_act, w.shared[1], s.sout, false);
            }
            pipelines.fitq.encodeMoe(&x.p.fitq.?, e, &w.fitq.?, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.act, s.eout, R, sh.topk, c.swiglu_limit);
            e.barrier();
            return join(x, e, sh, j, call, skip_shared);
        }
        ex.use(e, w.backing());
        ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
        e.barrier();
        if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
        ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        e.barrier();
        return join(x, e, sh, j, call, skip_shared);
    }
    // the gate's fp32 logits of the bf16 weight beside the shared expert's FP8 w1 and w3 on act_quant(x) (or direct bf16 on SIOQ)
    const sh_in = if (x.p.sioq != null) s.hn2 else s.hq2;
    const sh_act = if (x.p.sioq != null) s.sact else s.sactq;
    try g.mv(gp, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    if (!has_sioq_shared and !skip_shared) {
        if (x.p.sioq) |*nx| {
            if (nx.has_nax) {
                if (x.prefill_batch) {
                    pipelines.sioq.encodeL0Fp8SwigluPfBatch(nx, e, s.hn2, w.shared[0].w, w.shared[0].s, w.shared[2].w, w.shared[2].s, s.sact, c.hidden, c.expert_width, R, c.swiglu_limit);
                } else {
                    pipelines.sioq.encodeL0Fp8SwigluDec(nx, e, s.hn2, w.shared[0].w, w.shared[0].s, w.shared[2].w, w.shared[2].s, s.sact, c.hidden, c.expert_width, R, c.swiglu_limit);
                }
            } else {
                try sharedUp(x, e, w, sh_in);
            }
        } else {
            try sharedUp(x, e, w, sh_in);
        }
    }
    e.barrier();
    if (fin) |m| {
        if (x.p.sioq != null and (m.h.dim & 3) == 0) {
            f.mixFinish32(&x.p.fused, e, m, R);
        } else {
            f.mixFinish(&x.p.fused, e, m, R);
        }
    }
    // sqrt(softplus) + bias, top-k, weights times the route scale; the shared clamped SwiGLU and its act_quant
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    if (has_sioq_shared) {
        pipelines.sioq.encodeSharedExpert(&x.p.sioq.?, e, &w.sioq.?, s.hn2, s.sout, R, c.swiglu_limit, true);
    } else if (!skip_shared and (x.p.sioq == null or !x.p.sioq.?.has_nax)) {
        f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    }
    e.barrier();
    // the routed plan; then routed experts alongside shared FP8 w2 (`R > 16` collapses 2 waves -> 1!)
    ex.plan(&x.p.experts, e, route, call);
    if (has_sioq_experts) {
        const nl = &w.sioq.?;
        const nx = &x.p.sioq.?;
        e.barrier();
        if (nx.route_hist_buf != null and w.layer < c.layers) {
            pipelines.sioq.encodeRouteHistAccum(nx, e, s.plan[0], s.plan[1], w.layer);
        }
        if (pipelines.sioq.canUseL0Fused(nl)) {
            const allow_hyb = if (nx.has_nax) (x.prefill_batch or nx.useDecNaxProj(R)) else true;
            pipelines.sioq.encodeL0FusedDecodeUpWithHybrid(nx, e, nl, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.act, R, sh.topk, sh.experts, c.swiglu_limit, x.prefill_batch, allow_hyb, false);
            e.barrier();
            if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
            pipelines.sioq.encodeL0FusedDecodeDownWithHybrid(nx, e, nl, s.act, s.plan[0], s.plan[1], s.plan[2], s.wts, s.eout, R, sh.topk, sh.experts, x.prefill_batch, allow_hyb);
            e.barrier();
            return join(x, e, sh, j, call, skip_shared);
        }
        if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
        pipelines.sioq.encodeMoeBlock(nx, e, nl, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.eout, R, sh.topk, sh.experts, c.swiglu_limit, true);
        e.barrier();
        return join(x, e, sh, j, call, skip_shared);
    }
    if (has_tfq5_experts) {
        e.barrier();
        if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
        pipelines.tfq5.encodeMoe(&x.p.tfq5.?, e, &w.tfq5.?, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.act, s.eout, R, sh.topk, c.swiglu_limit);
        e.barrier();
        return join(x, e, sh, j, call, skip_shared);
    }
    if (has_fitq_experts) {
        e.barrier();
        if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
        pipelines.fitq.encodeMoe(&x.p.fitq.?, e, &w.fitq.?, s.hn2, s.plan[0], s.plan[1], s.plan[2], s.wts, s.act, s.eout, R, sh.topk, c.swiglu_limit);
        e.barrier();
        return join(x, e, sh, j, call, skip_shared);
    }
    if (!has_sioq_shared and !skip_shared) try x.proj(e, sh_act, w.shared[1], s.sout, false);
    ex.use(e, w.backing());
    ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
    e.barrier();
    ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
    e.barrier();
    ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
    e.barrier();
    join(x, e, sh, j, call, skip_shared);
}

/// Kimi's combine, the join with the shared expert and hc_post in one launch.
fn join(x: *const Ctx, e: mtl.ComputeEncoder, sh: Shape, j: Join, call: ex.Call, skip_shared: bool) void {
    const s = x.s;
    const o = pipelines.fold;
    const r: o.Routed = .{ .out = cv(o.Ref, s.eout), .where = cv(o.Ref, s.plan[3]), .weights = cv(o.Ref, s.ones), .ids = cv(o.Ref, s.picks), .sum = cv(o.Ref, s.yr), .topk = sh.topk, .per_group = ex.perGroup(call) };
    const sout_ref: o.Ref = if (skip_shared and x.p.sioq != null) .{ .buf = x.p.sioq.?.zero_sout_buf } else cv(o.Ref, s.sout);
    if (x.p.sioq != null) {
        if (j.next_norm) |nn| {
            o.combpostPrenormNoH(&x.p.fold, e, r, sout_ref, cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), cv(o.Ref, nn.pre), cv(o.Ref, nn.w), cv(o.Ref, nn.hn), x.rows, x.c.hidden, x.c.eps);
        } else {
            o.combpostNoTmp(&x.p.fold, e, r, sout_ref, cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), x.rows, x.c.hidden);
        }
    } else {
        o.combpost(&x.p.fold, e, r, sout_ref, cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), x.rows, x.c.hidden);
    }
}

/// The shared expert's w1 and w3 on one input: one dispatch of two launches when both live in the same buffers.
fn sharedUp(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {
    const s = x.s;
    const w1 = w.shared[0];
    const w3 = w.shared[2];
    if (w1.w.buf.id != w3.w.buf.id or w1.s.buf.id != w3.s.buf.id) {
        try x.proj(e, in, w1, s.sg, false);
        return x.proj(e, in, w3, s.su, false);
    }
    const d = struct {
        fn of(a: ctx_.Ref, b: ctx_.Ref) i64 {
            return @as(i64, @intCast(b.off)) - @as(i64, @intCast(a.off));
        }
    };
    try x.projBatch(e, in, w1, s.sg, false, .{ .n = 2, .ws = d.of(w1.w, w3.w), .ss = d.of(w1.s, w3.s), .ys = d.of(s.sg, s.su) });
}
