//! SiOQ v0.9.8 Metal verify cost tables and scheduler model facts helpers.
const lanes = @import("lanes");

pub const nano_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 7.40 },
    .{ .width = 2, .ms = 8.20 },
    .{ .width = 3, .ms = 8.80 },
    .{ .width = 4, .ms = 9.35 },
    .{ .width = 5, .ms = 9.80 },
    .{ .width = 6, .ms = 10.25 },
    .{ .width = 8, .ms = 11.00 },
    .{ .width = 12, .ms = 13.00 },
    .{ .width = 16, .ms = 15.20 },
};

pub const verify_ms_table = [17]f32{
    8.38,  8.38,  9.35,  10.25, 11.05, 11.75, 12.45, 13.15, 13.85,
    14.60, 15.35, 16.10, 16.80, 17.55, 18.30, 19.05, 19.80,
};

pub const ShortlistChoice = struct {
    use: bool,
    vocab: u32,
};

pub fn resolveDflash2Shortlist(use_shortlist: bool, shortlist_vocab: u32, vocab: u32, draft_head_n: u32, is_sioq_head: bool) ShortlistChoice {
    const short_v: u32 = @min(shortlist_vocab, draft_head_n);
    const use_short = if (is_sioq_head)
        (use_shortlist and short_v > 0 and short_v < vocab)
    else
        (use_shortlist and draft_head_n < vocab);
    return .{ .use = use_short, .vocab = if (use_short) short_v else vocab };
}

pub fn modelFactsFull(
    window: u32,
    batch_rows: u32,
    hidden: u32,
    streams: u32,
    use_mtp: bool,
    is_sioq: bool,
    sioq_tree_mtp: bool,
    flash_window_costs: []const lanes.config.Cost,
    flash_lane_costs: []const lanes.config.Cost,
    mtp_window_costs: []const lanes.config.Cost,
    mtp_lane_costs: []const lanes.config.Cost,
    mtp_prior: []const f64,
) lanes.Model {
    const is_large = (hidden >= 4096);
    if (use_mtp) {
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = batch_rows,
            .max_streams = streams,
            .streams_exact = true,
            .copy_drafts = true,
            .root_copies = true,
            .context_copies = true,
            .copy_match = 6,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .plain_guard = false,
            .head_trees = false,
            .shared_trees = false,
            .drafts = if (is_sioq and !sioq_tree_mtp) 6 else 15,
            .mtp_step_ms = if (is_large) 1.05 else if (is_sioq) 0.35 else 0.58,
            .window_costs = if (is_large) flash_window_costs else if (is_sioq) &nano_window_costs else mtp_window_costs,
            .lane_costs = if (is_large) flash_lane_costs else if (is_sioq) &nano_window_costs else mtp_lane_costs,
            .draft_prior = mtp_prior,
        };
    }
    return .{
        .exact_width = window,
        .hidden_rows = true,
        .batch_rows = batch_rows,
        .max_streams = streams,
        .streams_exact = true,
        .shared_trees = false,
        .copy_drafts = true,
        .root_copies = true,
    };
}
