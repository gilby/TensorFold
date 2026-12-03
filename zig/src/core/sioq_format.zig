//! SIOQ v0.6.3 binary container wire specification (backward-compatible reader for v0.5 "SIOQ0000"),
//! zero-copy multi-shard mmap loader, and pure-Zig L0/v0.6 decoders & core math primitives
//! (CRC32C, UE8M0 Top-3 popcount, dual-state row-framed tANS, 2-op SWAR INT8, 2D FWHT-128,
//! half2 & TFQ5 Weyl16 codebooks, STQ *4096 epilogue fold, pair_major, ring128, mixed-expert bank).
const std = @import("std");
const builtin = @import("builtin");

pub const magic: [4]u8 = "SIOQ".*;
pub const magic_v5_bytes: [8]u8 = "SIOQ0000".*;
pub const magic_v6_bytes: [8]u8 = "SIOQ0001".*;
pub const magic_bytes: [8]u8 = magic_v6_bytes;
pub const magic_v5_u64: u64 = 0x30303030514F4953; // "SIOQ0000" LE (v0.5 compat)
pub const magic_v6_u64: u64 = 0x31303030514F4953; // "SIOQ0001" LE (v0.6 native)
pub const magic_u64: u64 = magic_v6_u64;
pub const version_str: []const u8 = "0.6.3";
/// Wire header encodes pre-1.0 semantic version `v0.{version_major}.{version_minor}` (6, 3 -> v0.6.3; 5, x -> v0.5.x).
pub const version_major_v5: u16 = 5;
pub const version_major_v6: u16 = 6;
pub const version: u16 = version_major_v6;
pub const version_major: u16 = version_major_v6;
pub const version_minor: u16 = 3; // v0.6.3: SyAv/split-trellis direct-INT8, packedrow, wide FWHT, weights_sha256
pub const default_state_bits_v61: u16 = 16;
pub const page_align: usize = 16384; // 16 KiB Apple Silicon VM page
pub const stripe_align: usize = 128; // 128-byte coalesced 32-lane stripe
pub const max_name_len: usize = 128;
pub const max_shards: usize = 64;
pub const int8_k_max: u32 = 131008; // Exact int32 overflow safety guard
pub const default_shard_cap: u64 = @as(u64, 16) << 30; // 16 GiB per MTLBuffer shard

// Container header flags (FileHeader.flags — matches include/sioq_format.h)
pub const hdr_flag_zero_ulp: u32 = 1 << 0;
pub const hdr_flag_k64_asc: u32 = 1 << 1;
pub const hdr_flag_per_expert_tier: u32 = 1 << 2;
pub const hdr_flag_pair_major: u32 = 1 << 3;
pub const hdr_flag_subnormal_4096_fold: u32 = 1 << 4;
pub const hdr_flag_i8_head: u32 = 1 << 5;
pub const hdr_flag_draft_fp4: u32 = 1 << 6;
pub const hdr_flag_woa_mxfp8_exact: u32 = 1 << 7;
pub const hdr_flag_ep_in_tp: u32 = 1 << 8;
pub const hdr_flag_layer_major_hessian: u32 = 1 << 9;
pub const hdr_flag_per_rowblk_rate: u32 = 1 << 10;
pub const hdr_flag_fused_sv_fwht: u32 = 1 << 11;
pub const hdr_flag_hot_cold_split: u32 = 1 << 12;
pub const hdr_flag_fp4_head: u32 = 1 << 13;
pub const hdr_flag_a8_prefill: u32 = 1 << 14;
pub const hdr_flag_inline_non_expert: u32 = 1 << 15;
pub const hdr_flag_l0_hot_clustered: u32 = 1 << 16;
pub const hdr_flag_syav_int8: u32 = 1 << 17;
pub const hdr_flag_packed_row_table: u32 = 1 << 18;
pub const hdr_flag_wide_fwht: u32 = 1 << 19;
pub const hdr_flag_weights_sha256: u32 = 1 << 20;

pub const tp = @import("sioq_tp.zig");

// Per-expert tier entry flags (ExpertTierEntry.flags)
pub const expert_flag_pair_major: u16 = 1 << 0;
pub const expert_flag_subnormal_4096_fold: u16 = 1 << 1;
pub const expert_flag_dirichlet_floored: u16 = 1 << 2;
pub const expert_flag_hot_contig: u16 = 1 << 3;

pub const ue8m0_superblock_scales: u32 = 128;
pub const ue8m0_words_per_sb: u32 = 8;

pub const tans_table_log: u32 = 12;
pub const tans_table_size: u32 = 1 << tans_table_log; // 4096
pub const tans_row_bytes: u32 = 256;
pub const tans_sb_rows: u32 = 16;

pub const Profile = enum(u32) {
    l0_lossless = 0,
    p1_trellis = 1,
    p2_fast_prompt = 2,
    p3_int8_exact = 3,
    p1_mixed_v6 = 4,
    c_max_tps = 5,
};

pub const Tier = enum(u32) {
    native_bf16 = 0,
    native_fp16 = 1,
    native_fp32 = 2,
    native_fp8_e4m3 = 3,
    native_mxfp4 = 4,
    native_nvfp4 = 5,
    trellis_ring128 = 6,
    trellis_open_seg = 7,
    uniform4_int8_p3 = 8,
    engram_tans_fp8 = 9,
    trellis_tfq5_weyl = 10,
    trellis_stq_pair = 11,
    i8_head = 12,
    draft_mxfp4 = 13,
    mixed_expert_bank = 14,
    mixed_rowblk_bank = 15,
    fp4_head = 16,
    a8_prefill = 17,
    trellis_syav_int8 = 18,
    trellis_row_table = 19,
};

pub const ActMode = enum(u32) {
    half = 0,
    bf16 = 1,
    int8_rot = 2,
};

pub const Rotation = enum(u32) {
    none = 0,
    fwht128_2d_signs = 1,
    fwht_2d_wide = 2,
};

pub const ScaleMode = enum(u32) {
    none = 0,
    tile128_fp16 = 1,
    ue8m0_raw = 2,
    ue8m0_top3_pack = 3,
    row_fp32 = 4,
    g32_fp16_i8head = 5,
    g32_fp16_fp4head = 6,
    g32_fp16_a8 = 7,
    row_fp16_unit = 8,
};

pub const Codebook = enum(u32) {
    exl3_hash16 = 0,
    exlr8_e4m3_hash16 = 1,
    tfq5_weyl16 = 2,
    stq_subnormal4096 = 3,
    syav_u8 = 4,
    split_q2_u8 = 5,
    split_q3_u8 = 6,
};

pub const U8CodeId = enum(u8) {
    none = 0,
    t2 = 1,
    t2p5 = 2,
    t3 = 3,
    t3p5 = 4,
    t4 = 5,
    t5 = 6,
    t6 = 7,
};

/// Quarter-step trellis rates (bpw * 4), extended in SIOQ v6.3 to 1.50..6.00 bpw.
pub const RateQ4 = enum(u16) {
    r150 = 6, // 1.50 bpw {1,2,1,2} ->   768 B/group (6  x 128B)
    r175 = 7, // 1.75 bpw {1,2,2,2} ->   896 B/group (7  x 128B)
    r200 = 8, // 2.00 bpw {2,2,2,2} -> 1,024 B/group (8  x 128B)
    r225 = 9, // 2.25 bpw {2,2,2,3} -> 1,152 B/group (9  x 128B)
    r250 = 10, // 2.50 bpw {2,3,2,3} -> 1,280 B/group (10 x 128B)
    r275 = 11, // 2.75 bpw {2,3,3,3} -> 1,408 B/group (11 x 128B)
    r300 = 12, // 3.00 bpw {3,3,3,3} -> 1,536 B/group (12 x 128B)
    r325 = 13, // 3.25 bpw {3,3,3,4} -> 1,664 B/group (13 x 128B)
    r350 = 14, // 3.50 bpw {3,4,3,4} -> 1,792 B/group (14 x 128B)
    r400 = 16, // 4.00 bpw {4,4,4,4} -> 2,048 B/group (16 x 128B)
    r500 = 20, // 5.00 bpw {5,5,5,5} -> 2,560 B/group (20 x 128B)
    r600 = 24, // 6.00 bpw (v6.3 split-trellis t6)

    pub fn fromU16(v: u16) ?RateQ4 {
        return switch (v) {
            6 => .r150,
            7 => .r175,
            8 => .r200,
            9 => .r225,
            10 => .r250,
            11 => .r275,
            12 => .r300,
            13 => .r325,
            14 => .r350,
            16 => .r400,
            20 => .r500,
            24 => .r600,
            else => null,
        };
    }

    pub fn bpw(self: RateQ4) f64 {
        return @as(f64, @floatFromInt(@backingInt(self))) * 0.25;
    }
};

/// Fixed-size 32-byte per-expert descriptor in `aux` for `Tier.mixed_expert_bank`
/// (matches C `__attribute__((packed)) sioq_expert_tier_entry_t` bit-for-bit).
pub const ExpertTierEntry = extern struct {
    expert_id: u32 = 0,
    sub_tier: u16 = @backingInt(Tier.native_mxfp4),
    rate_q4: u16 = 0,
    codebook: u16 = @backingInt(Codebook.exl3_hash16),
    flags: u16 = 0,
    data_bytes: u32 = 0,
    data_rel_off: u64 align(1) = 0,
    scale_rel_off: u32 = 0,
    scale_bytes: u32 = 0,
};

// SIOQ v6.1 per-128-row-block flags (RowblkRateEntry.flags)
pub const rowblk_flag_open_seg: u16 = 1 << 0;
pub const rowblk_flag_state16: u16 = 1 << 1;
pub const rowblk_flag_pair_major: u16 = 1 << 2;
pub const rowblk_flag_subnormal_4096_fold: u16 = 1 << 3;

/// Fixed-size 16-byte per-128-row-block descriptor in `aux` for `Tier.mixed_rowblk_bank`
/// (matches C `__attribute__((packed)) sioq_rowblk_rate_entry_t` bit-for-bit).
pub const RowblkRateEntry = extern struct {
    rowblk_id: u32 = 0,
    rate_q4: u16 = 12,
    flags: u16 = rowblk_flag_state16,
    data_rel_off: u64 = 0,
};

/// Silicon-generation tile layout ABI (`FileHeader.layout_abi`, matches C `sioq_layout_abi_t`).
pub const LayoutAbi = enum(u32) {
    default = 0,
    apple_nax = 1,
    apple_msimd = 2,
    nv_sm12x = 3,
    amd_gfx115x = 4,
    nv_sm8x = 5,
    nv_sm70 = 6,
    nv_sm100 = 7,
};

/// Fixed-size 256-byte container header (matches C `sioq_file_header_t` bit-for-bit).
pub const FileHeader = extern struct {
    magic: u64 = magic_u64,
    version_major: u16 = version_major,
    version_minor: u16 = version_minor,
    header_bytes: u32 = 256,
    profile: u32 = @backingInt(Profile.l0_lossless),
    shard_index: u32 = 0,
    shard_count: u32 = 1,
    tensor_count: u32 = 0,
    max_shard_bytes: u64 = default_shard_cap,
    tensor_table_offset: u64 = 0,
    payload_offset: u64 = page_align,
    payload_bytes: u64 = 0,
    flags: u32 = 0,
    header_crc32: u32 = 0,
    source_sha256: [32]u8 = @splat(0),
    weights_sha256: [32]u8 = @splat(0),
    drafter_target_sha256: [32]u8 = @splat(0),
    layout_abi: u32 = @backingInt(LayoutAbi.default),
    payload_align_bytes: u32 = 0,
    tile_m: u16 = 0,
    tile_n: u16 = 0,
    tile_k: u16 = 0,
    abi_flags: u16 = 0,
    reserved: [72]u8 = @splat(0),

    pub fn computeCrc(self: FileHeader) u32 {
        var copy = self;
        copy.header_crc32 = 0;
        return crc32c(std.mem.asBytes(&copy), 0);
    }
};

/// Fixed-size 256-byte tensor descriptor (matches C `__attribute__((packed)) sioq_tensor_desc_t` bit-for-bit).
pub const TensorDesc = extern struct {
    name: [max_name_len]u8 = @splat(0),
    shard_index: u32 = 0,
    tier: u32 = @backingInt(Tier.trellis_ring128),
    act_mode: u32 = @backingInt(ActMode.half),
    rotation: u32 = @backingInt(Rotation.fwht128_2d_signs),
    scale_mode: u32 = @backingInt(ScaleMode.tile128_fp16),
    codebook: u32 = @backingInt(Codebook.exl3_hash16),
    rate_q4: u16 = @backingInt(RateQ4.r300),
    state_bits: u16 = 16,
    rows: u32 = 0,
    cols: u32 = 0,
    num_experts: u32 = 1,
    split_k_groups: u32 = 4,
    data_offset: u64 align(1) = 0,
    data_bytes: u64 align(1) = 0,
    scale_offset: u64 align(1) = 0,
    scale_bytes: u64 align(1) = 0,
    aux_offset: u64 align(1) = 0,
    aux_bytes: u64 align(1) = 0,
    rot_seed_left: u64 align(1) = 0,
    rot_seed_right: u64 align(1) = 0,
    payload_crc32: u32 = 0,
    reserved: [16]u8 = @splat(0),

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn setName(self: *TensorDesc, s: []const u8) error{NameTooLong}!void {
        if (s.len == 0 or s.len >= self.name.len) return error.NameTooLong;
        @memset(&self.name, 0);
        @memcpy(self.name[0..s.len], s);
    }
};

comptime {
    std.debug.assert(@sizeOf(FileHeader) == 256);
    std.debug.assert(@sizeOf(TensorDesc) == 256);
    std.debug.assert(@offsetOf(FileHeader, "header_crc32") == 68);
    std.debug.assert(@offsetOf(FileHeader, "source_sha256") == 72);
    std.debug.assert(@offsetOf(FileHeader, "weights_sha256") == 104);
    std.debug.assert(@offsetOf(FileHeader, "drafter_target_sha256") == 136);
    std.debug.assert(@offsetOf(FileHeader, "layout_abi") == 168);
    std.debug.assert(@offsetOf(FileHeader, "payload_align_bytes") == 172);
    std.debug.assert(@offsetOf(FileHeader, "tile_m") == 176);
    std.debug.assert(@offsetOf(FileHeader, "reserved") == 184);
    std.debug.assert(@offsetOf(TensorDesc, "shard_index") == 128);
    std.debug.assert(@offsetOf(TensorDesc, "rate_q4") == 152);
    std.debug.assert(@offsetOf(TensorDesc, "data_offset") == 172);
    std.debug.assert(@offsetOf(TensorDesc, "rot_seed_right") == 228);
    std.debug.assert(@offsetOf(TensorDesc, "payload_crc32") == 236);
    std.debug.assert(@offsetOf(TensorDesc, "reserved") == 240);
}

pub const Error = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    ShardLimit,
    Overflow,
    NotFound,
    Misaligned,
    OutOfBounds,
    NameTooLong,
    OutOfMemory,
};

// =========================================================================
// CRC32C (Castagnoli, reflected polynomial 0x82F63B78)
// =========================================================================

const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) (0x82F63B78 ^ (c >> 1)) else (c >> 1);
        }
        t[i] = c;
    }
    break :blk t;
};

pub fn crc32c(data: []const u8, init_crc: u32) u32 {
    if (data.len == 0) return init_crc;
    var crc: u32 = ~init_crc;
    for (data) |b| {
        crc = crc32c_table[(crc ^ b) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

pub inline fn alignUp(v: u64, alignment: u64) u64 {
    return (v + alignment - 1) & ~(alignment - 1);
}

pub inline fn isPageAligned(off: u64) bool {
    return (off & (page_align - 1)) == 0;
}

pub fn ring128GroupBytes(rate_q4: RateQ4) usize {
    return @as(usize, @backingInt(rate_q4)) * stripe_align;
}

// =========================================================================
// Zero-Copy POSIX mmap Multi-Shard Container Loader & Writer
// =========================================================================

/// A page-aligned mmap'd `.sioq` shard file suitable for zero-copy Metal `newBufferWithBytesNoCopy`.
pub const MappedShard = struct {
    bytes: []align(std.heap.page_size_min) u8,
    file_size: usize,

    pub fn open(path: [:0]const u8) Error!MappedShard {
        if (builtin.os.tag == .windows) return error.IoError;
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.IoError;
        if (st.size < @sizeOf(FileHeader)) return error.BadMagic;
        const fsize = std.math.cast(usize, st.size) orelse return error.Overflow;
        const map_len = std.mem.alignForward(usize, fsize, std.heap.pageSize());

        const mem = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        ) catch return error.IoError;
        return .{ .bytes = mem, .file_size = fsize };
    }

    pub fn fileSlice(self: MappedShard) []const u8 {
        return self.bytes[0..self.file_size];
    }

    pub fn deinit(self: MappedShard) void {
        if (builtin.os.tag != .windows and self.bytes.len > 0) {
            std.posix.munmap(self.bytes);
        }
    }
};

/// Zero-copy page-aligned view inside a mapped shard (ready for Metal `newBufferWithBytesNoCopy`).
pub const SliceView = struct {
    ptr: [*]align(page_align) u8,
    len: usize,
    mapped_len: usize,
    offset: usize,
    shard_index: u32,

    pub fn bytes(self: SliceView) []const u8 {
        return self.ptr[0..self.len];
    }
};

pub const TensorViews = struct {
    data: ?SliceView = null,
    scales: ?SliceView = null,
    aux: ?SliceView = null,
};

fn formatShardPath(buf: *[1024]u8, dir_path: []const u8, shard_idx: u32) Error![:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch return error.NameTooLong;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn validateShardHeader(bytes: []const u8, expected_idx: u32) Error!FileHeader {
    if (bytes.len < @sizeOf(FileHeader)) return error.BadMagic;
    var hdr: FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(FileHeader)]);

    const is_v5 = hdr.magic == magic_v5_u64 and hdr.version_major == version_major_v5;
    const is_v6 = hdr.magic == magic_v6_u64 and hdr.version_major == version_major_v6;
    if ((!is_v5 and !is_v6) or hdr.header_bytes != @sizeOf(FileHeader)) {
        return error.BadMagic;
    }
    if (hdr.computeCrc() != hdr.header_crc32) return error.BadCrc;
    if (hdr.profile > @backingInt(Profile.c_max_tps) or
        hdr.shard_index != expected_idx or
        hdr.shard_count == 0 or
        hdr.shard_count > max_shards)
    {
        return error.InvalidArg;
    }
    if (!isPageAligned(hdr.payload_offset) or
        hdr.payload_offset > bytes.len or
        hdr.payload_bytes > bytes.len - hdr.payload_offset)
    {
        return error.OutOfBounds;
    }
    return hdr;
}

fn validateRange(offset: u64, bytes: u64, shard_size: usize) Error!void {
    if (bytes == 0) return;
    if (!isPageAligned(offset)) return error.Misaligned;
    if (offset > shard_size or bytes > shard_size - offset) return error.OutOfBounds;
}

/// Fast existence + magic check for `<dir>/model-00000.sioq`.
pub fn hasContainer(dir_path: []const u8) bool {
    if (builtin.os.tag == .windows or dir_path.len == 0) return false;
    var path_buf: [1024]u8 = undefined;
    const path = formatShardPath(&path_buf, dir_path, 0) catch return false;
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    var head: [16]u8 = undefined;
    const n = std.c.read(fd, &head, head.len);
    if (n < 16) return false;
    const m = std.mem.readInt(u64, head[0..8], .little);
    const maj = std.mem.readInt(u16, head[8..10], .little);
    return (m == magic_v6_u64 and maj == version_major_v6) or
        (m == magic_v5_u64 and maj == version_major_v5);
}

pub const Container = struct {
    gpa: std.mem.Allocator,
    profile: Profile,
    header: FileHeader,
    shards: []MappedShard,
    descs: []TensorDesc,

    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8) Error!Container {
        if (dir_path.len == 0) return error.InvalidArg;
        var path_buf: [1024]u8 = undefined;

        const p0 = try formatShardPath(&path_buf, dir_path, 0);
        const s0 = try MappedShard.open(p0);
        errdefer s0.deinit();

        const hdr0 = try validateShardHeader(s0.fileSlice(), 0);
        const shard_count: usize = hdr0.shard_count;
        const tensor_count: usize = hdr0.tensor_count;

        const table_bytes = std.math.mul(u64, tensor_count, @sizeOf(TensorDesc)) catch return error.Overflow;
        if (hdr0.tensor_table_offset > s0.file_size or table_bytes > s0.file_size - hdr0.tensor_table_offset) {
            return error.OutOfBounds;
        }

        const shards = try gpa.alloc(MappedShard, shard_count);
        var mapped_count: usize = 1;
        shards[0] = s0;
        errdefer {
            // s0 is freed by its own errdefer only before shards owns it; manage all 1..mapped_count here
            for (shards[1..mapped_count]) |sh| sh.deinit();
            gpa.free(shards);
        }

        for (1..shard_count) |si| {
            const ps = try formatShardPath(&path_buf, dir_path, @intCast(si));
            const sh = try MappedShard.open(ps);
            shards[si] = sh;
            mapped_count = si + 1;
            const hdrs = try validateShardHeader(sh.fileSlice(), @intCast(si));
            if (hdrs.shard_count != hdr0.shard_count or hdrs.profile != hdr0.profile) {
                return error.InvalidArg;
            }
        }

        const descs = try gpa.alloc(TensorDesc, tensor_count);
        errdefer gpa.free(descs);
        if (tensor_count > 0) {
            const off: usize = @intCast(hdr0.tensor_table_offset);
            @memcpy(std.mem.sliceAsBytes(descs), s0.fileSlice()[off..][0..@intCast(table_bytes)]);
        }

        if ((hdr0.flags & hdr_flag_l0_hot_clustered) != 0) return error.InvalidArg;
        for (descs) |d| {
            if (d.shard_index >= shard_count) return error.OutOfBounds;
            if (d.tier == @backingInt(Tier.uniform4_int8_p3) and d.cols > int8_k_max) return error.Overflow;
            const sh_sz = shards[d.shard_index].file_size;
            try validateRange(d.data_offset, d.data_bytes, sh_sz);
            try validateRange(d.scale_offset, d.scale_bytes, sh_sz);
            try validateRange(d.aux_offset, d.aux_bytes, sh_sz);
            if (d.tier == @backingInt(Tier.mixed_expert_bank)) {
                const need_aux = std.math.mul(u64, d.num_experts, @sizeOf(ExpertTierEntry)) catch return error.Overflow;
                if (d.num_experts == 0 or d.aux_bytes < need_aux) return error.InvalidArg;
                const aux_bytes = shards[d.shard_index].fileSlice()[@intCast(d.aux_offset)..][0..@intCast(need_aux)];
                for (0..d.num_experts) |e| {
                    var ent: ExpertTierEntry = undefined;
                    @memcpy(std.mem.asBytes(&ent), aux_bytes[e * @sizeOf(ExpertTierEntry) ..][0..@sizeOf(ExpertTierEntry)]);
                    if (ent.expert_id != e or
                        ent.sub_tier == @backingInt(Tier.trellis_open_seg) or
                        (ent.data_rel_off & (stripe_align - 1)) != 0 or
                        (ent.scale_rel_off & 3) != 0 or
                        ent.data_rel_off > d.data_bytes or
                        ent.data_bytes > d.data_bytes - ent.data_rel_off or
                        ent.scale_rel_off > d.scale_bytes or
                        ent.scale_bytes > d.scale_bytes - ent.scale_rel_off)
                    {
                        return error.InvalidArg;
                    }
                }
            }
            if (d.tier == @backingInt(Tier.mixed_rowblk_bank)) {
                if (d.rows == 0 or (d.rows & 127) != 0 or d.cols == 0 or (d.cols & 127) != 0) {
                    return error.InvalidArg;
                }
                const n_rb: u32 = d.rows >> 7;
                const g128: u32 = d.cols >> 7;
                const need_aux = std.math.mul(u64, n_rb, @sizeOf(RowblkRateEntry)) catch return error.Overflow;
                if (d.aux_bytes < need_aux) return error.InvalidArg;
                const aux_bytes = shards[d.shard_index].fileSlice()[@intCast(d.aux_offset)..][0..@intCast(need_aux)];
                var prev_end: u64 = 0;
                for (0..n_rb) |b| {
                    var ent: RowblkRateEntry = undefined;
                    @memcpy(std.mem.asBytes(&ent), aux_bytes[b * @sizeOf(RowblkRateEntry) ..][0..@sizeOf(RowblkRateEntry)]);
                    const rq = RateQ4.fromU16(ent.rate_q4) orelse return error.InvalidArg;
                    const blk_bytes: u64 = 4 * @as(u64, g128) * ring128GroupBytes(rq);
                    if (ent.rowblk_id != b or
                        (ent.data_rel_off & (stripe_align - 1)) != 0 or
                        ent.data_rel_off < prev_end or
                        ent.data_rel_off > d.data_bytes or
                        blk_bytes > d.data_bytes - ent.data_rel_off)
                    {
                        return error.InvalidArg;
                    }
                    prev_end = ent.data_rel_off + blk_bytes;
                }
            }
        }

        return .{
            .gpa = gpa,
            .profile = @fromBackingInt(@intCast(hdr0.profile)),
            .header = hdr0,
            .shards = shards,
            .descs = descs,
        };
    }

    pub fn deinit(self: *Container) void {
        for (self.shards) |sh| sh.deinit();
        self.gpa.free(self.shards);
        self.gpa.free(self.descs);
    }

    pub fn totalBytes(self: *const Container) usize {
        var total: usize = 0;
        for (self.shards) |sh| total += sh.file_size;
        return total;
    }

    pub fn drafterMatchesTarget(drafter: *const Container, target: *const Container) bool {
        if (std.mem.allEqual(u8, &drafter.header.drafter_target_sha256, 0)) return false;
        if (!std.mem.allEqual(u8, &target.header.weights_sha256, 0) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.weights_sha256)) return true;
        if (!std.mem.allEqual(u8, &target.header.source_sha256, 0) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.source_sha256)) return true;
        return false;
    }

    pub fn findTensor(self: *const Container, name: []const u8) ?*const TensorDesc {
        for (self.descs) |*d| {
            if (std.mem.eql(u8, d.nameSlice(), name)) return d;
        }
        return null;
    }

    fn makeView(self: *const Container, shard_idx: u32, offset: u64, len: u64) Error!?SliceView {
        if (len == 0) return null;
        if (shard_idx >= self.shards.len) return error.OutOfBounds;
        const sh = self.shards[shard_idx];
        try validateRange(offset, len, sh.file_size);
        const off: usize = @intCast(offset);
        const n: usize = @intCast(len);
        const mapped_len = std.mem.alignForward(usize, @max(n, 16), page_align);
        if (off + mapped_len > sh.bytes.len) return error.OutOfBounds;
        return .{
            .ptr = @alignCast(sh.bytes.ptr + off),
            .len = n,
            .mapped_len = mapped_len,
            .offset = off,
            .shard_index = shard_idx,
        };
    }

    pub fn tensorViews(self: *const Container, desc: *const TensorDesc) Error!TensorViews {
        return .{
            .data = try self.makeView(desc.shard_index, desc.data_offset, desc.data_bytes),
            .scales = try self.makeView(desc.shard_index, desc.scale_offset, desc.scale_bytes),
            .aux = try self.makeView(desc.shard_index, desc.aux_offset, desc.aux_bytes),
        };
    }

    pub fn verifyAll(self: *const Container) Error!void {
        for (self.shards, 0..) |sh, si| {
            _ = try validateShardHeader(sh.fileSlice(), @intCast(si));
        }
        for (self.descs) |*d| {
            const views = try self.tensorViews(d);
            var crc: u32 = 0;
            if (views.data) |v| crc = crc32c(v.bytes(), crc);
            if (views.scales) |v| crc = crc32c(v.bytes(), crc);
            if (views.aux) |v| crc = crc32c(v.bytes(), crc);
            if (crc != d.payload_crc32) return error.BadCrc;
        }
    }
};

/// Multi-shard `.sioq` container writer matching `sioq_writer_*` in `src/core/sioq_format.c`.
pub const Writer = struct {
    const ShardFd = struct {
        fd: std.c.fd_t = -1,
        pos: u64 = 0,
        payload_bytes: u64 = 0,
    };

    gpa: std.mem.Allocator,
    dir_path: []u8,
    profile: Profile,
    max_shard_bytes: u64,
    shard_count: u32 = 0,
    shards: [max_shards]ShardFd = @splat(.{}),
    descs: std.ArrayList(TensorDesc) = .empty,
    finalized: bool = false,

    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, profile: Profile, max_shard_bytes_in: u64) Error!Writer {
        if (builtin.os.tag == .windows or dir_path.len == 0) return error.InvalidArg;
        const cap = if (max_shard_bytes_in == 0) default_shard_cap else max_shard_bytes_in;
        if (cap < 2 * page_align) return error.InvalidArg;

        if (dir_path.len >= 1024) return error.NameTooLong;
        var dir_z: [1024]u8 = undefined;
        @memcpy(dir_z[0..dir_path.len], dir_path);
        dir_z[dir_path.len] = 0;
        _ = std.c.mkdir(@ptrCast(&dir_z), 0o755);

        var w: Writer = .{
            .gpa = gpa,
            .dir_path = try gpa.dupe(u8, dir_path),
            .profile = profile,
            .max_shard_bytes = cap,
        };
        errdefer w.deinit();
        try w.openNextShard();
        return w;
    }

    pub fn deinit(self: *Writer) void {
        for (self.shards[0..self.shard_count]) |*sh| {
            if (sh.fd >= 0) {
                _ = std.c.close(sh.fd);
                sh.fd = -1;
            }
        }
        self.descs.deinit(self.gpa);
        self.gpa.free(self.dir_path);
    }

    fn writeAllAt(fd: std.c.fd_t, offset: u64, data: []const u8) Error!void {
        const max_chunk: usize = 256 << 20; // Darwin pwrite rejects >= 2 GiB with EINVAL
        var done: usize = 0;
        while (done < data.len) {
            const step = @min(data.len - done, max_chunk);
            const n = std.c.pwrite(fd, data.ptr + done, step, @intCast(offset + done));
            if (n <= 0) return error.IoError;
            done += @intCast(n);
        }
    }

    fn writeZerosAt(fd: std.c.fd_t, offset: u64, len: u64) Error!void {
        const zeros: [4096]u8 = @splat(0);
        var done: u64 = 0;
        while (done < len) {
            const chunk: usize = @intCast(@min(len - done, zeros.len));
            try writeAllAt(fd, offset + done, zeros[0..chunk]);
            done += chunk;
        }
    }

    fn openNextShard(self: *Writer) Error!void {
        if (self.shard_count >= max_shards) return error.ShardLimit;
        var path_buf: [1024]u8 = undefined;
        const path = try formatShardPath(&path_buf, self.dir_path, self.shard_count);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.IoError;
        errdefer _ = std.c.close(fd);
        try writeZerosAt(fd, 0, page_align);
        self.shards[self.shard_count] = .{ .fd = fd, .pos = page_align, .payload_bytes = 0 };
        self.shard_count += 1;
    }

    fn computeLayout(start_pos: u64, d_len: usize, s_len: usize, a_len: usize) struct { d: u64, s: u64, a: u64, end: u64 } {
        var pos = start_pos;
        var d_off: u64 = 0;
        var s_off: u64 = 0;
        var a_off: u64 = 0;
        if (d_len > 0) {
            pos = alignUp(pos, page_align);
            d_off = pos;
            pos += d_len;
        }
        if (s_len > 0) {
            pos = alignUp(pos, page_align);
            s_off = pos;
            pos += s_len;
        }
        if (a_len > 0) {
            pos = alignUp(pos, page_align);
            a_off = pos;
            pos += a_len;
        }
        return .{ .d = d_off, .s = s_off, .a = a_off, .end = pos };
    }

    pub fn addTensor(self: *Writer, template: TensorDesc, data: []const u8, scales: []const u8, aux: []const u8) Error!void {
        if (self.finalized or template.name[0] == 0) return error.InvalidArg;
        if (template.tier == @backingInt(Tier.uniform4_int8_p3) and template.cols > int8_k_max) return error.Overflow;

        var cur = self.shard_count - 1;
        var lay = computeLayout(self.shards[cur].pos, data.len, scales.len, aux.len);
        if (self.shards[cur].pos > page_align and lay.end > self.max_shard_bytes) {
            try self.openNextShard();
            cur = self.shard_count - 1;
            lay = computeLayout(self.shards[cur].pos, data.len, scales.len, aux.len);
        }

        const fd = self.shards[cur].fd;
        var write_pos = self.shards[cur].pos;
        var crc: u32 = 0;
        if (data.len > 0) {
            if (lay.d > write_pos) try writeZerosAt(fd, write_pos, lay.d - write_pos);
            try writeAllAt(fd, lay.d, data);
            crc = crc32c(data, crc);
            write_pos = lay.d + data.len;
        }
        if (scales.len > 0) {
            if (lay.s > write_pos) try writeZerosAt(fd, write_pos, lay.s - write_pos);
            try writeAllAt(fd, lay.s, scales);
            crc = crc32c(scales, crc);
            write_pos = lay.s + scales.len;
        }
        if (aux.len > 0) {
            if (lay.a > write_pos) try writeZerosAt(fd, write_pos, lay.a - write_pos);
            try writeAllAt(fd, lay.a, aux);
            crc = crc32c(aux, crc);
            write_pos = lay.a + aux.len;
        }

        var desc = template;
        desc.name[max_name_len - 1] = 0;
        desc.shard_index = cur;
        desc.data_offset = lay.d;
        desc.data_bytes = data.len;
        desc.scale_offset = lay.s;
        desc.scale_bytes = scales.len;
        desc.aux_offset = lay.a;
        desc.aux_bytes = aux.len;
        desc.payload_crc32 = crc;
        @memset(&desc.reserved, 0);

        try self.descs.append(self.gpa, desc);
        self.shards[cur].pos = write_pos;
        self.shards[cur].payload_bytes = write_pos - page_align;
    }

    pub fn finalize(self: *Writer) Error!void {
        if (self.finalized) return error.InvalidArg;
        const table_off = alignUp(self.shards[0].pos, 64);
        if (table_off > self.shards[0].pos) {
            try writeZerosAt(self.shards[0].fd, self.shards[0].pos, table_off - self.shards[0].pos);
        }
        if (self.descs.items.len > 0) {
            try writeAllAt(self.shards[0].fd, table_off, std.mem.sliceAsBytes(self.descs.items));
        }

        const flags: u32 = if (self.profile == .p3_int8_exact) 3 else 0;
        for (0..self.shard_count) |s| {
            var hdr: FileHeader = .{
                .profile = @backingInt(self.profile),
                .shard_index = @intCast(s),
                .shard_count = self.shard_count,
                .tensor_count = if (s == 0) @intCast(self.descs.items.len) else 0,
                .max_shard_bytes = self.max_shard_bytes,
                .tensor_table_offset = if (s == 0) table_off else 0,
                .payload_offset = page_align,
                .payload_bytes = self.shards[s].payload_bytes,
                .flags = flags,
            };
            hdr.header_crc32 = hdr.computeCrc();
            try writeAllAt(self.shards[s].fd, 0, std.mem.asBytes(&hdr));
        }
        self.finalized = true;
    }
};

// =========================================================================
// L0 UE8M0 Top-3 Dictionary + 0b11 Escape + Prefix-Masked Popcount Decoder
// =========================================================================

pub const Ue8m0Packed = struct {
    gpa: std.mem.Allocator,
    dict: [3]u8 = .{ 0, 1, 2 },
    is_raw: bool = false,
    num_scales: u32 = 0,
    words: []u32 = &.{},
    sb_exc_offsets: []u32 = &.{},
    exceptions: []u8 = &.{},

    pub fn deinit(self: *Ue8m0Packed) void {
        if (self.words.len > 0) self.gpa.free(self.words);
        if (self.sb_exc_offsets.len > 0) self.gpa.free(self.sb_exc_offsets);
        if (self.exceptions.len > 0) self.gpa.free(self.exceptions);
        self.* = .{ .gpa = self.gpa };
    }

    pub fn packedBytes(self: *const Ue8m0Packed) usize {
        if (self.num_scales == 0) return 0;
        if (self.is_raw) return 4 + self.num_scales;
        return 4 + self.words.len * @sizeOf(u32) + self.sb_exc_offsets.len * @sizeOf(u32) + self.exceptions.len;
    }
};

pub fn ue8m0Pack(gpa: std.mem.Allocator, scales: []const u8, forced_dict: ?[3]u8) Error!Ue8m0Packed {
    var out: Ue8m0Packed = .{ .gpa = gpa, .num_scales = @intCast(scales.len) };
    if (scales.len == 0) return out;

    var dict: [3]u8 = .{ 0, 1, 2 };
    if (forced_dict) |fd| {
        dict = fd;
    } else {
        var hist: [256]u32 = @splat(0);
        for (scales) |s| hist[s] += 1;
        var used: [256]bool = @splat(false);
        for (0..3) |d| {
            var best_v: u32 = 0;
            var best_c: u32 = 0;
            var found = false;
            for (0..256) |v| {
                if (used[v]) continue;
                if (!found or hist[v] > best_c) {
                    best_v = @intCast(v);
                    best_c = hist[v];
                    found = true;
                }
            }
            dict[d] = @intCast(best_v);
            used[best_v] = true;
        }
    }

    var code_lut: [256]u8 = @splat(3);
    code_lut[dict[2]] = 2;
    code_lut[dict[1]] = 1;
    code_lut[dict[0]] = 0;

    var num_exc: usize = 0;
    for (scales) |s| {
        if (code_lut[s] == 3) num_exc += 1;
    }

    const num_words = (scales.len + 15) / 16;
    const num_sbs = (scales.len + ue8m0_superblock_scales - 1) / ue8m0_superblock_scales;
    const est_bytes = 4 + num_words * 4 + num_sbs * 4 + num_exc;
    out.dict = dict;

    if (est_bytes >= scales.len) {
        out.is_raw = true;
        out.exceptions = try gpa.dupe(u8, scales);
        return out;
    }

    const words = try gpa.alloc(u32, num_words);
    errdefer gpa.free(words);
    @memset(words, 0);
    const sb_offsets = try gpa.alloc(u32, num_sbs);
    errdefer gpa.free(sb_offsets);
    const exceptions: []u8 = if (num_exc > 0) try gpa.alloc(u8, num_exc) else &.{};
    errdefer if (num_exc > 0) gpa.free(exceptions);

    var running_exc: u32 = 0;
    for (0..num_sbs) |sb| {
        sb_offsets[sb] = running_exc;
        const sb_start = sb * ue8m0_superblock_scales;
        const sb_end = @min(sb_start + ue8m0_superblock_scales, scales.len);
        for (sb_start..sb_end) |i| {
            const val = scales[i];
            const code: u32 = code_lut[val];
            const w_idx = i >> 4;
            const b: u5 = @intCast((i & 15) * 2);
            words[w_idx] |= (code << b);
            if (code == 3) {
                exceptions[running_exc] = val;
                running_exc += 1;
            }
        }
    }

    out.is_raw = false;
    out.words = words;
    out.sb_exc_offsets = sb_offsets;
    out.exceptions = exceptions;
    return out;
}

/// Branchless O(1) prefix-masked popcount decode matching `sioq_common.h:sioq_ue8m0_decode_byte` bit-for-bit.
pub fn ue8m0DecodeOne(p: *const Ue8m0Packed, idx: u32) u8 {
    if (idx >= p.num_scales) return 0;
    if (p.is_raw) return p.exceptions[idx];

    const w_idx = idx >> 4;
    const b: u5 = @intCast(idx & 15);
    const w = p.words[w_idx];
    const code = (w >> (b * 2)) & 3;
    if (code < 3) return p.dict[code];

    const sb = idx >> 7;
    const w_in_sb = w_idx & 7;
    const sb_word_base = sb << 3;
    var prior: u32 = 0;
    for (0..w_in_sb) |k| {
        const pw = p.words[sb_word_base + k];
        prior += @popCount((pw & (pw >> 1)) & 0x55555555);
    }
    const esc_bits = (w & (w >> 1)) & 0x55555555;
    const mask: u32 = if (b == 0) 0 else (@as(u32, 1) << (b * 2)) - 1;
    const rank = prior + @popCount(esc_bits & mask);
    return p.exceptions[p.sb_exc_offsets[sb] + rank];
}

pub fn ue8m0DecodeAll(p: *const Ue8m0Packed, out_scales: []u8) Error!void {
    if (out_scales.len < p.num_scales) return error.InvalidArg;
    if (p.num_scales == 0) return;
    if (p.is_raw) {
        @memcpy(out_scales[0..p.num_scales], p.exceptions[0..p.num_scales]);
        return;
    }
    var exc_idx: usize = 0;
    var i: usize = 0;
    while (i < p.num_scales) {
        var w = p.words[i >> 4];
        const cnt = @min(@as(usize, 16), p.num_scales - i);
        for (0..cnt) |_| {
            const code = w & 3;
            w >>= 2;
            out_scales[i] = if (code < 3) p.dict[code] else blk: {
                const v = p.exceptions[exc_idx];
                exc_idx += 1;
                break :blk v;
            };
            i += 1;
        }
    }
}

pub inline fn ue8m0ToF32(code: u8) f32 {
    if (code == 0) return @as(f32, @bitCast(@as(u32, 0x00400000))); // 2^-127
    if (code == 255) return std.math.nan(f32);
    return @bitCast(@as(u32, code) << 23);
}

/// Parsed byte offsets for a serialized UE8M0 Top-3 popcount scale section in a `.sioq` shard.
pub const Ue8m0Layout = struct {
    dict: [3]u8 = .{ 120, 121, 122 },
    is_raw: bool = false,
    words_off: usize = 0,
    sb_off: usize = 0,
    exc_off: usize = 0,
    exc_in_aux: bool = false,
};

/// Serialize a `Ue8m0Packed` table into the contiguous `.sioq` `scales` wire layout:
/// `[4B header: dict[0..3], is_raw] [words: u32 LE] [sb_exc_offsets: u32 LE] [exceptions: u8]`.
pub fn ue8m0Serialize(gpa: std.mem.Allocator, p: *const Ue8m0Packed) Error![]u8 {
    const total = p.packedBytes();
    if (total == 0) return try gpa.alloc(u8, 0);
    const out = try gpa.alloc(u8, total);
    out[0] = p.dict[0];
    out[1] = p.dict[1];
    out[2] = p.dict[2];
    out[3] = if (p.is_raw) 1 else 0;
    if (p.is_raw) {
        @memcpy(out[4..][0..p.num_scales], p.exceptions[0..p.num_scales]);
        return out;
    }
    var off: usize = 4;
    for (p.words) |w| {
        std.mem.writeInt(u32, out[off..][0..4], w, .little);
        off += 4;
    }
    for (p.sb_exc_offsets) |sb| {
        std.mem.writeInt(u32, out[off..][0..4], sb, .little);
        off += 4;
    }
    if (p.exceptions.len > 0) {
        @memcpy(out[off..][0..p.exceptions.len], p.exceptions);
    }
    return out;
}

/// Parse the 4-byte packed UE8M0 header from `scales_bytes` and compute exact buffer offsets
/// for `sioq_l0_mxfp4_device_r16`, `sioq_l0_mxfp4_reg_r64`, and `sioq_l0_mxfp4_moe_m16_indirect`.
pub fn ue8m0ParseHeader(scales_bytes: []const u8, num_scales: usize, aux_bytes: usize, scale_mode: ScaleMode) Ue8m0Layout {
    if (scale_mode == .ue8m0_raw or scales_bytes.len < 4) {
        return .{ .is_raw = true, .exc_off = 0, .exc_in_aux = false };
    }
    const dict = [3]u8{ scales_bytes[0], scales_bytes[1], scales_bytes[2] };
    const is_raw = (scales_bytes[3] & 1) != 0;
    if (is_raw) {
        return .{ .dict = dict, .is_raw = true, .exc_off = 4, .exc_in_aux = false };
    }
    const num_words = (num_scales + 15) / 16;
    const num_sbs = (num_scales + ue8m0_superblock_scales - 1) / ue8m0_superblock_scales;
    const words_bytes = num_words * @sizeOf(u32);
    const sb_bytes = num_sbs * @sizeOf(u32);
    if (4 + words_bytes + sb_bytes <= scales_bytes.len) {
        if (aux_bytes > 0 and 4 + words_bytes + sb_bytes == scales_bytes.len) {
            return .{ .dict = dict, .is_raw = false, .words_off = 4, .sb_off = 4 + words_bytes, .exc_off = 0, .exc_in_aux = true };
        }
        return .{
            .dict = dict,
            .is_raw = false,
            .words_off = 4,
            .sb_off = 4 + words_bytes,
            .exc_off = 4 + words_bytes + sb_bytes,
            .exc_in_aux = false,
        };
    }
    if (aux_bytes > 0) {
        return .{ .dict = dict, .is_raw = false, .words_off = 0, .sb_off = words_bytes, .exc_off = 0, .exc_in_aux = true };
    }
    return .{ .dict = dict, .is_raw = true, .exc_off = 0, .exc_in_aux = false };
}

// =========================================================================
// L0 Dual-State Row-Framed Shared-Table tANS (L = 4096, 12-bit) for Engram
// =========================================================================

pub const TansModel = struct {
    freq: [256]u16 = @splat(0),
    cum_freq: [257]u16 = @splat(0),
    dec_sym: [tans_table_size]u8 = @splat(0),
    dec_new_x: [tans_table_size]u16 = @splat(0),
    dec_nbits: [tans_table_size]u8 = @splat(0),
    enc_slot: [tans_table_size]u16 = @splat(0),
};

pub const TansTable = struct {
    gpa: std.mem.Allocator,
    model: TansModel = .{},
    num_rows: u32 = 0,
    row_len: u32 = tans_row_bytes,
    sb_byte_offsets: []u32 = &.{},
    row_byte_lens: []u16 = &.{},
    stream: []u8 = &.{},
    stream_bytes: usize = 0,

    pub fn deinit(self: *TansTable) void {
        if (self.sb_byte_offsets.len > 0) self.gpa.free(self.sb_byte_offsets);
        if (self.row_byte_lens.len > 0) self.gpa.free(self.row_byte_lens);
        if (self.stream.len > 0) self.gpa.free(self.stream);
        self.sb_byte_offsets = &.{};
        self.row_byte_lens = &.{};
        self.stream = &.{};
        self.stream_bytes = 0;
    }

    pub fn totalBytes(self: *const TansTable) usize {
        if (self.num_rows == 0) return @sizeOf(@TypeOf(self.model.freq));
        const num_sbs = (@as(usize, self.num_rows) + tans_sb_rows - 1) / tans_sb_rows;
        return @sizeOf(@TypeOf(self.model.freq)) + num_sbs * @sizeOf(u32) + @as(usize, self.num_rows) * @sizeOf(u16) + self.stream_bytes;
    }
};

pub fn tansBuildModel(sample: []const u8) Error!TansModel {
    if (sample.len == 0) return error.InvalidArg;
    var model: TansModel = .{};

    var cnt: [256]u64 = @splat(0);
    for (sample) |b| cnt[b] += 1;

    var sum: u32 = 0;
    const scale = @as(f64, tans_table_size) / @as(f64, @floatFromInt(sample.len));
    for (0..256) |s| {
        if (cnt[s] == 0) continue;
        var f: u32 = @intFromFloat(@as(f64, @floatFromInt(cnt[s])) * scale);
        if (f == 0) f = 1;
        if (f > tans_table_size) f = tans_table_size;
        model.freq[s] = @intCast(f);
        sum += f;
    }

    while (sum < tans_table_size) {
        var best_s: usize = 0;
        var best_gain: f64 = -1.0;
        for (0..256) |s| {
            if (cnt[s] == 0) continue;
            const f: f64 = @floatFromInt(model.freq[s]);
            const gain = @as(f64, @floatFromInt(cnt[s])) * @log((f + 1.0) / f);
            if (gain > best_gain) {
                best_gain = gain;
                best_s = s;
            }
        }
        model.freq[best_s] += 1;
        sum += 1;
    }

    while (sum > tans_table_size) {
        var best_s: usize = 0;
        var best_loss: f64 = 1e300;
        var found = false;
        for (0..256) |s| {
            if (model.freq[s] <= 1) continue;
            const f: f64 = @floatFromInt(model.freq[s]);
            const loss = @as(f64, @floatFromInt(cnt[s])) * @log(f / (f - 1.0));
            if (!found or loss < best_loss) {
                best_loss = loss;
                best_s = s;
                found = true;
            }
        }
        model.freq[best_s] -= 1;
        sum -= 1;
    }

    model.cum_freq[0] = 0;
    for (0..256) |s| {
        model.cum_freq[s + 1] = model.cum_freq[s] + model.freq[s];
    }
    return tansModelFromFreq(model.freq);
}

/// Rebuild the 4096-state dual-state tANS decode/encode lookup tables from stored 256-entry `freq` histogram.
pub fn tansModelFromFreq(freq: [256]u16) Error!TansModel {
    var model: TansModel = .{ .freq = freq };
    var sum: u32 = 0;
    model.cum_freq[0] = 0;
    for (0..256) |s| {
        sum += model.freq[s];
        model.cum_freq[s + 1] = @intCast(sum);
    }
    if (sum != tans_table_size) return error.InvalidArg;

    // Spread symbols across the 4096-state table using coprime step 2563 (exact match to sioq_tans.c)
    const step: u32 = (tans_table_size >> 1) + (tans_table_size >> 3) + 3;
    const mask: u32 = tans_table_size - 1;
    var pos: u32 = 0;
    for (0..256) |s| {
        for (0..model.freq[s]) |_| {
            model.dec_sym[pos] = @intCast(s);
            pos = (pos + step) & mask;
        }
    }

    var sym_occ: [256]u16 = @splat(0);
    for (0..tans_table_size) |idx| {
        const s = model.dec_sym[idx];
        const f: u32 = model.freq[s];
        const occ: u32 = sym_occ[s];
        sym_occ[s] += 1;

        model.enc_slot[model.cum_freq[s] + occ] = @intCast(idx);

        const x_pre: u32 = f + occ;
        const msb: u32 = 31 - @clz(x_pre);
        const nb: u5 = @intCast(tans_table_log - msb);
        model.dec_nbits[idx] = @intCast(nb);
        model.dec_new_x[idx] = @intCast((x_pre << nb) - tans_table_size);
    }
    return model;
}

pub fn tansEncodeRows(gpa: std.mem.Allocator, rows_in: []const u8, num_rows: u32, row_len: u32, model: *const TansModel) Error!TansTable {
    if (row_len == 0 or row_len > 65534 or model.cum_freq[256] != tans_table_size) return error.InvalidArg;
    if (rows_in.len < @as(usize, num_rows) * row_len) return error.InvalidArg;

    var out: TansTable = .{ .gpa = gpa, .model = model.*, .num_rows = num_rows, .row_len = row_len };
    if (num_rows == 0) return out;

    const num_sbs = (@as(usize, num_rows) + tans_sb_rows - 1) / tans_sb_rows;
    const max_stream_bytes = @as(u64, num_rows) * row_len;
    if (max_stream_bytes > std.math.maxInt(u32)) return error.Overflow;

    const sb_offsets = try gpa.alloc(u32, num_sbs);
    errdefer gpa.free(sb_offsets);
    const row_lens = try gpa.alloc(u16, num_rows);
    errdefer gpa.free(row_lens);
    const stream = try gpa.alloc(u8, @as(usize, @intCast(max_stream_bytes)) + 8);
    errdefer gpa.free(stream);

    const em_bits = try gpa.alloc(u16, row_len);
    defer gpa.free(em_bits);
    const em_nb = try gpa.alloc(u8, row_len);
    defer gpa.free(em_nb);
    const tmp_row = try gpa.alloc(u8, @as(usize, row_len) * 2 + 16);
    defer gpa.free(tmp_row);

    var sym_k: [256]u8 = @splat(0);
    var sym_thresh: [256]u32 = @splat(0);
    for (0..256) |s| {
        const f: u32 = model.freq[s];
        if (f > 0) {
            const msb: u32 = 31 - @clz(f);
            const k: u5 = @intCast(tans_table_log - msb);
            sym_k[s] = @intCast(k);
            sym_thresh[s] = f << k;
        }
    }

    const raw_flag: u16 = @intCast(row_len + 1);
    var stream_pos: usize = 0;

    for (0..num_rows) |r| {
        if ((r & (tans_sb_rows - 1)) == 0) {
            sb_offsets[r >> 4] = @intCast(stream_pos);
        }
        const row = rows_in[r * row_len ..][0..row_len];
        var encodable = (row_len >= 4);
        if (encodable) {
            for (row) |sym| {
                if (model.freq[sym] == 0) {
                    encodable = false;
                    break;
                }
            }
        }

        var comp_bytes: usize = row_len;
        if (encodable) {
            const last_even: u32 = (row_len - 1) & ~@as(u32, 1);
            const last_odd: u32 = (row_len - 2) | 1;
            var xA: u32 = tans_table_size + model.enc_slot[model.cum_freq[row[last_even]]];
            var xB: u32 = tans_table_size + model.enc_slot[model.cum_freq[row[last_odd]]];

            var i = last_even;
            while (i >= 2) : (i -= 2) {
                const idx = i - 2;
                const s = row[idx];
                const f: u32 = model.freq[s];
                const nb: u5 = @intCast(@as(u32, sym_k[s]) - @intFromBool(xA < sym_thresh[s]));
                em_bits[idx] = @intCast(xA & ((@as(u32, 1) << nb) - 1));
                em_nb[idx] = @intCast(nb);
                xA >>= nb;
                xA = tans_table_size + model.enc_slot[model.cum_freq[s] + (xA - f)];
            }

            i = last_odd;
            while (i >= 3) : (i -= 2) {
                const idx = i - 2;
                const s = row[idx];
                const f: u32 = model.freq[s];
                const nb: u5 = @intCast(@as(u32, sym_k[s]) - @intFromBool(xB < sym_thresh[s]));
                em_bits[idx] = @intCast(xB & ((@as(u32, 1) << nb) - 1));
                em_nb[idx] = @intCast(nb);
                xB >>= nb;
                xB = tans_table_size + model.enc_slot[model.cum_freq[s] + (xB - f)];
            }

            const stA = xA - tans_table_size;
            const stB = xB - tans_table_size;
            const hdr = stA | (stB << tans_table_log);
            tmp_row[0] = @intCast(hdr & 0xFF);
            tmp_row[1] = @intCast((hdr >> 8) & 0xFF);
            tmp_row[2] = @intCast((hdr >> 16) & 0xFF);

            var bitbuf: u64 = 0;
            var bitcnt: u6 = 0;
            var out_pos: usize = 3;
            const n_steps = row_len - 2;
            for (0..n_steps) |step| {
                bitbuf |= @as(u64, em_bits[step]) << bitcnt;
                bitcnt += @intCast(em_nb[step]);
                while (bitcnt >= 8) {
                    tmp_row[out_pos] = @intCast(bitbuf & 0xFF);
                    out_pos += 1;
                    bitbuf >>= 8;
                    bitcnt -= 8;
                }
            }
            if (bitcnt > 0) {
                tmp_row[out_pos] = @intCast(bitbuf & 0xFF);
                out_pos += 1;
            }
            comp_bytes = out_pos;
        }

        if (!encodable or comp_bytes >= row_len) {
            @memcpy(stream[stream_pos..][0..row_len], row);
            stream_pos += row_len;
            row_lens[r] = raw_flag;
        } else {
            @memcpy(stream[stream_pos..][0..comp_bytes], tmp_row[0..comp_bytes]);
            stream_pos += comp_bytes;
            row_lens[r] = @intCast(comp_bytes);
        }
    }

    @memset(stream[stream_pos..][0..8], 0);
    out.sb_byte_offsets = sb_offsets;
    out.row_byte_lens = row_lens;
    out.stream = stream;
    out.stream_bytes = stream_pos;
    return out;
}

inline fn readU64Padded(src: []const u8, off: usize) u64 {
    if (off + 8 <= src.len) return std.mem.readInt(u64, src[off..][0..8], .little);
    var tmp: [8]u8 = @splat(0);
    if (off < src.len) {
        const avail = src.len - off;
        @memcpy(tmp[0..avail], src[off..][0..avail]);
    }
    return std.mem.readInt(u64, &tmp, .little);
}

/// Decode one compressed or raw tANS row from a bounded byte slice `src`.
pub fn tansDecodeStreamRow(model: *const TansModel, src: []const u8, is_raw: bool, row_len: u32, out_row: []u8) Error!void {
    if (out_row.len < row_len or row_len < 2) return error.InvalidArg;
    if (is_raw) {
        if (src.len < row_len) return error.OutOfBounds;
        @memcpy(out_row[0..row_len], src[0..row_len]);
        return;
    }
    if (src.len < 3) return error.OutOfBounds;

    var pos: usize = 0;
    const hdr: u32 = @as(u32, src[0]) | (@as(u32, src[1]) << 8) | (@as(u32, src[2]) << 16);
    var stateA: u32 = hdr & (tans_table_size - 1);
    var stateB: u32 = (hdr >> tans_table_log) & (tans_table_size - 1);
    pos = 3;

    var bitpos: u32 = 0;
    const n_steps = row_len - 2;
    var i: u32 = 0;

    while (i + 4 <= n_steps) : (i += 4) {
        if (pos > src.len) return error.OutOfBounds;
        var bits = readU64Padded(src, pos) >> @intCast(bitpos);

        out_row[i + 0] = model.dec_sym[stateA];
        out_row[i + 1] = model.dec_sym[stateB];
        const nbA0: u6 = @intCast(model.dec_nbits[stateA]);
        const nbB0: u6 = @intCast(model.dec_nbits[stateB]);
        stateA = @as(u32, model.dec_new_x[stateA]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbA0) - 1)));
        bits >>= nbA0;
        stateB = @as(u32, model.dec_new_x[stateB]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbB0) - 1)));
        bits >>= nbB0;

        out_row[i + 2] = model.dec_sym[stateA];
        out_row[i + 3] = model.dec_sym[stateB];
        const nbA1: u6 = @intCast(model.dec_nbits[stateA]);
        const nbB1: u6 = @intCast(model.dec_nbits[stateB]);
        stateA = @as(u32, model.dec_new_x[stateA]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbA1) - 1)));
        bits >>= nbA1;
        stateB = @as(u32, model.dec_new_x[stateB]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbB1) - 1)));

        bitpos += @as(u32, nbA0) + @as(u32, nbB0) + @as(u32, nbA1) + @as(u32, nbB1);
        pos += (bitpos >> 3);
        bitpos &= 7;
    }

    if (i < n_steps) {
        if (pos > src.len) return error.OutOfBounds;
        var bits = readU64Padded(src, pos) >> @intCast(bitpos);
        if (i + 2 <= n_steps) {
            out_row[i + 0] = model.dec_sym[stateA];
            out_row[i + 1] = model.dec_sym[stateB];
            const nbA: u6 = @intCast(model.dec_nbits[stateA]);
            const nbB: u6 = @intCast(model.dec_nbits[stateB]);
            stateA = @as(u32, model.dec_new_x[stateA]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbA) - 1)));
            bits >>= nbA;
            stateB = @as(u32, model.dec_new_x[stateB]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbB) - 1)));
            bits >>= nbB;
            bitpos += @as(u32, nbA) + @as(u32, nbB);
            pos += (bitpos >> 3);
            bitpos &= 7;
            i += 2;
        }
        if (i < n_steps) {
            out_row[i] = model.dec_sym[stateA];
            const nbA: u6 = @intCast(model.dec_nbits[stateA]);
            stateA = @as(u32, model.dec_new_x[stateA]) + @as(u32, @intCast(bits & ((@as(u64, 1) << nbA) - 1)));
            bitpos += @as(u32, nbA);
            pos += (bitpos >> 3);
            bitpos &= 7;
        }
    }
    if (pos + @intFromBool(bitpos != 0) > src.len) return error.OutOfBounds;

    if ((row_len & 1) == 0) {
        out_row[row_len - 2] = model.dec_sym[stateA];
        out_row[row_len - 1] = model.dec_sym[stateB];
    } else {
        out_row[row_len - 2] = model.dec_sym[stateB];
        out_row[row_len - 1] = model.dec_sym[stateA];
    }
}

/// Random-access dual-state tANS decode of row `row_idx` into `out_row[0..t.row_len]`.
pub fn tansDecodeRow(t: *const TansTable, row_idx: u32, out_row: []u8) Error!void {
    if (row_idx >= t.num_rows or out_row.len < t.row_len or t.row_len < 2 or t.row_len > 65534) return error.InvalidArg;
    const row_len = t.row_len;
    const raw_flag: u16 = @intCast(row_len + 1);

    var offset: usize = t.sb_byte_offsets[row_idx >> 4];
    var r = row_idx & ~(tans_sb_rows - 1);
    while (r < row_idx) : (r += 1) {
        const l = t.row_byte_lens[r];
        offset += if (l == raw_flag) row_len else l;
    }

    const l = t.row_byte_lens[row_idx];
    const is_raw = l == raw_flag;
    const byte_len: usize = if (is_raw) row_len else l;
    if (byte_len > row_len or offset + byte_len > t.stream.len) return error.OutOfBounds;
    return tansDecodeStreamRow(&t.model, t.stream[offset..][0..byte_len], is_raw, row_len, out_row);
}

/// Serialize a `TansTable` into the contiguous `.sioq` `engram.tans` wire layout:
/// `[512B freq u16 LE] [num_sbs * 4B sb_byte_offsets u32 LE] [num_rows * 2B row_byte_lens u16 LE] [stream + 8B zero pad]`.
pub fn tansSerialize(gpa: std.mem.Allocator, t: *const TansTable) Error![]u8 {
    const num_sbs = (@as(usize, t.num_rows) + tans_sb_rows - 1) / tans_sb_rows;
    const hdr_bytes = @sizeOf(@TypeOf(t.model.freq)) + num_sbs * @sizeOf(u32) + @as(usize, t.num_rows) * @sizeOf(u16);
    const total = hdr_bytes + t.stream_bytes + 8;
    const out = try gpa.alloc(u8, total);
    var off: usize = 0;
    for (t.model.freq) |f| {
        std.mem.writeInt(u16, out[off..][0..2], f, .little);
        off += 2;
    }
    for (t.sb_byte_offsets) |sb| {
        std.mem.writeInt(u32, out[off..][0..4], sb, .little);
        off += 4;
    }
    for (t.row_byte_lens) |rl| {
        std.mem.writeInt(u16, out[off..][0..2], rl, .little);
        off += 2;
    }
    if (t.stream_bytes > 0) @memcpy(out[off..][0..t.stream_bytes], t.stream[0..t.stream_bytes]);
    @memset(out[off + t.stream_bytes ..][0..8], 0);
    return out;
}

/// Byte offset of the compressed stream inside a serialized `TansTable` blob.
pub fn tansStreamOffset(num_rows: u32) usize {
    const num_sbs = (@as(usize, num_rows) + tans_sb_rows - 1) / tans_sb_rows;
    return 256 * @sizeOf(u16) + num_sbs * @sizeOf(u32) + @as(usize, num_rows) * @sizeOf(u16);
}

/// Zero-copy view of a serialized `TansTable` blob (suitable for RAM-resident decode or NVMe metadata).
pub const TansBlob = struct {
    model: TansModel,
    num_rows: u32,
    row_len: u32,
    sb_off: usize,
    lens_off: usize,
    stream_off: usize,
    blob: []const u8,

    pub fn parse(blob: []const u8, num_rows: u32, row_len: u32) Error!TansBlob {
        if (row_len < 2 or row_len > 65534) return error.InvalidArg;
        const stream_off = tansStreamOffset(num_rows);
        if (blob.len < stream_off) return error.OutOfBounds;
        var freq: [256]u16 = undefined;
        for (0..256) |i| freq[i] = std.mem.readInt(u16, blob[i * 2 ..][0..2], .little);
        const model = try tansModelFromFreq(freq);
        const num_sbs = (@as(usize, num_rows) + tans_sb_rows - 1) / tans_sb_rows;
        return .{
            .model = model,
            .num_rows = num_rows,
            .row_len = row_len,
            .sb_off = 512,
            .lens_off = 512 + num_sbs * 4,
            .stream_off = stream_off,
            .blob = blob,
        };
    }

    pub fn rowSpan(self: *const TansBlob, row_idx: u32) Error!struct { offset: usize, len: u16, is_raw: bool } {
        if (row_idx >= self.num_rows) return error.OutOfBounds;
        const raw_flag: u16 = @intCast(self.row_len + 1);
        const sb_idx: usize = row_idx >> 4;
        var off: usize = std.mem.readInt(u32, self.blob[self.sb_off + sb_idx * 4 ..][0..4], .little);
        var r = row_idx & ~(tans_sb_rows - 1);
        while (r < row_idx) : (r += 1) {
            const l = std.mem.readInt(u16, self.blob[self.lens_off + @as(usize, r) * 2 ..][0..2], .little);
            off += if (l == raw_flag) self.row_len else l;
        }
        const l = std.mem.readInt(u16, self.blob[self.lens_off + @as(usize, row_idx) * 2 ..][0..2], .little);
        const is_raw = l == raw_flag;
        return .{ .offset = self.stream_off + off, .len = if (is_raw) @intCast(self.row_len) else l, .is_raw = is_raw };
    }

    pub fn decodeRow(self: *const TansBlob, row_idx: u32, out_row: []u8) Error!void {
        const sp = try self.rowSpan(row_idx);
        if (sp.len > self.row_len) return error.Overflow;
        if (sp.offset + sp.len > self.blob.len) return error.OutOfBounds;
        return tansDecodeStreamRow(&self.model, self.blob[sp.offset..][0..sp.len], sp.is_raw, self.row_len, out_row);
    }
};

// =========================================================================
// Core Math Primitives (SWAR INT8, 2D FWHT-128, half2 Codebook, ring128)
// =========================================================================

/// Verified 2-op SWAR uniform 4-bit [0..15] -> signed int8 [-8..+7] across 4 packed lanes.
pub inline fn swarU4ToI8x4(nibbles_in_bytes: u32) u32 {
    return (nibbles_in_bytes +% 0x78787878) ^ 0x80808080;
}

/// Pre-M5 lane remap permutation S(l) = (l & ~9) | ((l >> 3) & 1) | ((l & 1) << 3).
pub inline fn laneRemapM1M4(lane: u32) u32 {
    return (lane & ~@as(u32, 9)) | ((lane >> 3) & 1) | ((lane & 1) << 3);
}

inline fn splitmix64Next(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub fn genSigns(seed: u64, out: []f32) void {
    var st = seed;
    var bits: u64 = 0;
    for (out, 0..) |*slot, i| {
        if ((i & 63) == 0) bits = splitmix64Next(&st);
        slot.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

/// Orthonormal 1D Fast Walsh-Hadamard Transform of length 128.
pub fn fwht128_1d(x: *[128]f32) void {
    const inv_sqrt128: f32 = 0.088388347648318443;
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        const step = h << 1;
        var i: usize = 0;
        while (i < 128) : (i += step) {
            for (0..h) |j| {
                const u = x[i + j];
                const v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    for (x) |*v| v.* *= inv_sqrt128;
}

/// Forward 2D FWHT-128: W_rot = H_128 * diag(signs_left) * W * diag(signs_right) * H_128.
pub fn fwht128_2dForward(tile: *[128 * 128]f32, signs_left: *const [128]f32, signs_right: *const [128]f32) void {
    for (0..128) |r| {
        const row: *[128]f32 = tile[r * 128 ..][0..128];
        for (0..128) |c| row[c] *= signs_right[c];
        fwht128_1d(row);
    }
    var col: [128]f32 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = tile[r * 128 + c] * signs_left[r];
        fwht128_1d(&col);
        for (0..128) |r| tile[r * 128 + c] = col[r];
    }
}

/// Inverse 2D FWHT-128: W = diag(signs_left) * H_128 * W_rot * H_128 * diag(signs_right).
pub fn fwht128_2dInverse(tile: *[128 * 128]f32, signs_left: *const [128]f32, signs_right: *const [128]f32) void {
    var col: [128]f32 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = tile[r * 128 + c];
        fwht128_1d(&col);
        for (0..128) |r| tile[r * 128 + c] = col[r] * signs_left[r];
    }
    for (0..128) |r| {
        const row: *[128]f32 = tile[r * 128 ..][0..128];
        fwht128_1d(row);
        for (0..128) |c| row[c] *= signs_right[c];
    }
}

/// Exact 4-op, 1-multiply half2 sum procedural 16-bit codebook matching `sioq_common.h:sioq_hash16_to_half` bit-for-bit.
pub inline fn hash16ToF16(state16: u16) f16 {
    var x: u32 = @as(u32, state16) *% 0xCBAC1FED;
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60;
    const h0: f16 = @bitCast(@as(u16, @truncate(x & 0xFFFF)));
    const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    return h0 + h1;
}

pub fn weyl16ToF16(state16: u16) f16 {
    var x: u32 = (@as(u32, state16 ^ 0x5A5A) *% 0x61C88647) +% 0x9E3779B9;
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60;
    const h0: f16 = @bitCast(@as(u16, @truncate(x & 0xFFFF)));
    const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    return h0 + h1;
}

pub fn codebookEval(state16: u16, cb: Codebook) f32 {
    if (cb == .tfq5_weyl16) return @floatCast(weyl16ToF16(state16));
    const val: f32 = @floatCast(hash16ToF16(state16));
    if (cb == .exl3_hash16) return val;
    if (cb == .stq_subnormal4096) {
        return @floatCast(@as(f16, @floatCast(val * (1.0 / 4096.0))));
    }
    // Round to E4M3FN representable value then f16
    const av = @abs(val);
    if (av == 0.0) return 0.0;
    const sign: f32 = if (val < 0) -1.0 else 1.0;
    if (av > 448.0) return sign * 448.0;
    const frexp_res = std.math.frexp(av);
    const e = frexp_res.exponent - 1;
    const rounded = if (e < -6)
        @round(av * 512.0) * (1.0 / 512.0)
    else blk: {
        const m = frexp_res.significand * 2.0;
        const mq = @round((m - 1.0) * 8.0) * 0.125 + 1.0;
        break :blk std.math.ldexp(mq, e);
    };
    return @floatCast(@as(f16, @floatCast(sign * rounded)));
}

pub fn ratePattern(rate_q4: RateQ4) [4]u8 {
    return switch (rate_q4) {
        .r150 => .{ 1, 2, 1, 2 },
        .r175 => .{ 1, 2, 2, 2 },
        .r200 => .{ 2, 2, 2, 2 },
        .r225 => .{ 2, 2, 2, 3 },
        .r250 => .{ 2, 3, 2, 3 },
        .r275 => .{ 2, 3, 3, 3 },
        .r300 => .{ 3, 3, 3, 3 },
        .r325 => .{ 3, 3, 3, 4 },
        .r350 => .{ 3, 4, 3, 4 },
        .r400 => .{ 4, 4, 4, 4 },
        .r500 => .{ 5, 5, 5, 5 },
        .r600 => .{ 6, 6, 6, 6 },
    };
}

pub fn rateBitOffset(rate_q4: RateQ4, step: u32) u32 {
    const pat = ratePattern(rate_q4);
    const grp = step >> 2;
    const sub = step & 3;
    const pref: u32 = switch (sub) {
        0 => 0,
        1 => pat[0],
        2 => @as(u32, pat[0]) + pat[1],
        else => @as(u32, pat[0]) + pat[1] + pat[2],
    };
    return grp * @as(u32, @backingInt(rate_q4)) + pref;
}

/// Reverse sliding-window bit offset for stateless closed ring128 decode (`sioq_common.h:sioq_rate_rev_bit_offset`).
pub fn rateRevBitOffset(rate_q4: RateQ4, step: u32) u32 {
    const pat = ratePattern(rate_q4);
    const total_bits = @as(u32, @backingInt(rate_q4)) * 32;
    return total_bits - (rateBitOffset(rate_q4, step) + pat[step & 3]);
}

/// Pack 128 trellis symbols for one lane into `nw = rate_q4` uint32 words in reverse sliding-window order.
pub fn ring128PackLane(sym: *const [128]u8, rate_q4: RateQ4, out_words: []u32) void {
    const nw: usize = @backingInt(rate_q4);
    @memset(out_words[0..nw], 0);
    const pat = ratePattern(rate_q4);
    const total_bits: u32 = @as(u32, @intCast(nw)) * 32;
    var end_bit: u32 = 0;
    for (0..128) |t| {
        const k: u5 = @intCast(pat[t & 3]);
        const u: u32 = @as(u32, sym[t]) & ((@as(u32, 1) << k) - 1);
        const bit_pos = total_bits - (end_bit + k);
        const widx = bit_pos >> 5;
        const boff: u5 = @intCast(bit_pos & 31);
        out_words[widx] |= (u << boff);
        if (@as(u32, boff) + k > 32) {
            out_words[widx + 1] |= (u >> @intCast(32 - @as(u32, boff)));
        }
        end_bit += k;
    }
}

/// Stateless O(1) sliding-window decode of a 128-weight closed circular ring128 lane.
pub fn ring128DecodeLane(words: []const u32, rate_q4: RateQ4, state12: bool, cb: Codebook, out_w: *[128]f32) void {
    const nw: usize = @backingInt(rate_q4);
    var wd: [21]u32 = @splat(0);
    @memcpy(wd[0..nw], words[0..nw]);
    wd[nw] = wd[0]; // closed circular ring seam wrap

    for (0..128) |step| {
        const bit_pos = rateRevBitOffset(rate_q4, @intCast(step));
        const q = bit_pos >> 5;
        const sh: u5 = @intCast(bit_pos & 31);
        const raw: u32 = if (sh == 0)
            wd[q]
        else if (sh <= 16)
            wd[q] >> sh
        else
            (wd[q] >> sh) | (wd[q + 1] << @intCast(32 - @as(u32, sh)));
        const st16: u16 = if (state12) @intCast((raw & 0x0FFF) << 4) else @intCast(raw & 0xFFFF);
        out_w[step] = codebookEval(st16, cb);
    }
}

/// Pack 128 trellis symbols for one open-chain (`open_seg`) lane in forward bit order (`rateBitOffset`).
pub fn openSegPackLane(sym: *const [128]u8, rate_q4: RateQ4, out_words: []u32) void {
    const nw: usize = @backingInt(rate_q4);
    @memset(out_words[0..nw], 0);
    const pat = ratePattern(rate_q4);
    for (0..128) |t| {
        const k: u5 = @intCast(pat[t & 3]);
        const u: u32 = @as(u32, sym[t]) & ((@as(u32, 1) << k) - 1);
        const bit_pos = rateBitOffset(rate_q4, @intCast(t));
        const widx = bit_pos >> 5;
        const boff: u5 = @intCast(bit_pos & 31);
        out_words[widx] |= (u << boff);
        if (@as(u32, boff) + k > 32) {
            out_words[widx + 1] |= (u >> @intCast(32 - @as(u32, boff)));
        }
    }
}

/// Sequential 1-pass decode of a 128-weight open-chain (`open_seg`) lane seeded from `open_seed`.
pub fn openSegDecodeLane(words: []const u32, open_seed: u16, rate_q4: RateQ4, state12: bool, cb: Codebook, out_w: *[128]f32) void {
    const nw: usize = @backingInt(rate_q4);
    var wd: [21]u32 = @splat(0);
    @memcpy(wd[0..nw], words[0..nw]);
    const pat = ratePattern(rate_q4);
    const s_mask: u32 = if (state12) 0x0FFF else 0xFFFF;
    var state: u16 = open_seed;
    for (0..128) |step| {
        const k: u5 = @intCast(pat[step & 3]);
        const bit_pos = rateBitOffset(rate_q4, @intCast(step));
        const q = bit_pos >> 5;
        const sh: u5 = @intCast(bit_pos & 31);
        const w: u32 = if (@as(u32, sh) + k <= 32)
            wd[q] >> sh
        else
            (wd[q] >> sh) | (wd[q + 1] << @intCast(32 - @as(u32, sh)));
        const bits = w & ((@as(u32, 1) << k) - 1);
        state = @intCast(((@as(u32, state) << k) | bits) & s_mask);
        const st16: u16 = if (state12) (state << 4) else state;
        out_w[step] = codebookEval(st16, cb);
    }
}

/// Coalesced 32-lane uint4 / uint2 / uint stripe packing for 32x128 super-groups (`sioq_math.c`).
pub fn stripePack32x128(lane_words: []const u32, rate_q4: RateQ4, striped_out: []u32) void {
    const nw: usize = @backingInt(rate_q4);
    var w_off: usize = 0;
    var out_off: usize = 0;
    while (w_off + 4 <= nw) {
        for (0..32) |lane| {
            const src = lane_words[lane * nw + w_off ..][0..4];
            @memcpy(striped_out[out_off + lane * 4 ..][0..4], src);
        }
        w_off += 4;
        out_off += 128;
    }
    if (w_off + 2 <= nw) {
        for (0..32) |lane| {
            const src = lane_words[lane * nw + w_off ..][0..2];
            @memcpy(striped_out[out_off + lane * 2 ..][0..2], src);
        }
        w_off += 2;
        out_off += 64;
    }
    if (w_off + 1 <= nw) {
        for (0..32) |lane| {
            striped_out[out_off + lane] = lane_words[lane * nw + w_off];
        }
    }
}

pub fn stripeUnpack32x128(striped_in: []const u32, rate_q4: RateQ4, lane_words_out: []u32) void {
    const nw: usize = @backingInt(rate_q4);
    var w_off: usize = 0;
    var in_off: usize = 0;
    while (w_off + 4 <= nw) {
        for (0..32) |lane| {
            const dst = lane_words_out[lane * nw + w_off ..][0..4];
            @memcpy(dst, striped_in[in_off + lane * 4 ..][0..4]);
        }
        w_off += 4;
        in_off += 128;
    }
    if (w_off + 2 <= nw) {
        for (0..32) |lane| {
            const dst = lane_words_out[lane * nw + w_off ..][0..2];
            @memcpy(dst, striped_in[in_off + lane * 2 ..][0..2]);
        }
        w_off += 2;
        in_off += 64;
    }
    if (w_off + 1 <= nw) {
        for (0..32) |lane| {
            lane_words_out[lane * nw + w_off] = striped_in[in_off + lane];
        }
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

const testing = std.testing;

test "SIOQ v6 wire structs match exact 256-byte & 32-byte C packed layout (with v5 compat)" {
    try testing.expectEqual(@as(usize, 256), @sizeOf(FileHeader));
    try testing.expectEqual(@as(usize, 256), @sizeOf(TensorDesc));
    try testing.expectEqual(@as(usize, 32), @sizeOf(ExpertTierEntry));
    try testing.expectEqualStrings("SIOQ0001", std.mem.asBytes(&std.mem.nativeToLittle(u64, magic_v6_u64)));
    try testing.expectEqualStrings("SIOQ0000", std.mem.asBytes(&std.mem.nativeToLittle(u64, magic_v5_u64)));
    try testing.expectEqual(@as(u16, 6), version);
    try testing.expectEqual(@as(usize, 16384), page_align);
    try testing.expectEqual(@as(usize, 768), ring128GroupBytes(.r150));
    try testing.expectEqual(@as(usize, 896), ring128GroupBytes(.r175));
    try testing.expectEqual(@as(usize, 1536), ring128GroupBytes(.r300));
    try testing.expectEqual(@as(usize, 2048), ring128GroupBytes(.r400));
    try testing.expectEqual(@as(usize, 2560), ring128GroupBytes(.r500));
    // Verify TFQ5 Weyl16 & STQ subnormal *4096 codebooks match C math
    const w0 = codebookEval(0x1234, .tfq5_weyl16);
    try testing.expect(@abs(w0) < 5.0);
    const orig = codebookEval(0x1234, .exl3_hash16);
    const sub = codebookEval(0x1234, .stq_subnormal4096);
    if (@abs(orig) >= 0.25) {
        try testing.expectEqual(orig, sub * 4096.0);
    }
}

test "SIOQ v5 CRC32C matches standard Castagnoli check vector 123456789" {
    // Standard iSCSI / Castagnoli CRC32C("123456789") == 0xE3069283
    try testing.expectEqual(@as(u32, 0xE3069283), crc32c("123456789", 0));
    // Incremental CRC32C chaining
    const c1 = crc32c("1234", 0);
    const c2 = crc32c("56789", c1);
    try testing.expectEqual(@as(u32, 0xE3069283), c2);
}

test "SIOQ v5 multi-shard container write, zero-copy mmap open, verify, and corruption check" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const gpa = testing.allocator;

    var dir_buf: [128]u8 = undefined;
    const pid = std.c.getpid();
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-test-{d}", .{pid});
    defer {
        for (0..4) |si| {
            var pbuf: [1024]u8 = undefined;
            if (formatShardPath(&pbuf, dir, @intCast(si))) |p| _ = std.c.unlink(p.ptr) else |_| {}
        }
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    const payload0 = try gpa.alloc(u8, 24000);
    defer gpa.free(payload0);
    const scales0 = try gpa.alloc(u8, 256);
    defer gpa.free(scales0);
    const payload1 = try gpa.alloc(u8, 24000);
    defer gpa.free(payload1);
    for (payload0, 0..) |*b, i| b.* = @intCast((i * 31 + 7) & 0xFF);
    for (scales0, 0..) |*b, i| b.* = @intCast((i * 13 + 3) & 0xFF);
    for (payload1, 0..) |*b, i| b.* = @intCast((i * 17 + 11) & 0xFF);

    // Force rollover across 2 shards with a small 48 KiB shard cap
    {
        var w = try Writer.open(gpa, dir, .p1_trellis, 48 * 1024);
        defer w.deinit();

        var d0: TensorDesc = .{ .tier = @backingInt(Tier.trellis_ring128), .rate_q4 = @backingInt(RateQ4.r300), .rows = 128, .cols = 128 };
        try d0.setName("layers.0.mlp.gate_proj");
        try w.addTensor(d0, payload0, scales0, &.{});

        var d1: TensorDesc = .{ .tier = @backingInt(Tier.trellis_ring128), .rate_q4 = @backingInt(RateQ4.r400), .rows = 128, .cols = 128 };
        try d1.setName("layers.0.mlp.down_proj");
        try w.addTensor(d1, payload1, &.{}, &.{});

        try w.finalize();
    }

    try testing.expect(hasContainer(dir));

    var c = try Container.open(gpa, dir);
    defer c.deinit();
    try testing.expectEqual(Profile.p1_trellis, c.profile);
    try testing.expectEqual(@as(usize, 2), c.shards.len);
    try testing.expectEqual(@as(usize, 2), c.descs.len);
    try c.verifyAll();

    const t0 = c.findTensor("layers.0.mlp.gate_proj").?;
    const t1 = c.findTensor("layers.0.mlp.down_proj").?;
    try testing.expectEqual(@as(u32, 0), t0.shard_index);
    try testing.expectEqual(@as(u32, 1), t1.shard_index);

    const v0 = try c.tensorViews(t0);
    const v1 = try c.tensorViews(t1);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(v0.data.?.ptr) % page_align);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(v0.scales.?.ptr) % page_align);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(v1.data.?.ptr) % page_align);
    try testing.expectEqualSlices(u8, payload0, v0.data.?.bytes());
    try testing.expectEqualSlices(u8, scales0, v0.scales.?.bytes());
    try testing.expectEqualSlices(u8, payload1, v1.data.?.bytes());

    // Flip 1 byte in shard 1 on disk -> read-only MAP_SHARED verifyAll must catch BadCrc
    {
        var sh1_path: [256]u8 = undefined;
        const s1 = try std.fmt.bufPrint(sh1_path[0 .. sh1_path.len - 1], "{s}/model-00001.sioq", .{dir});
        sh1_path[s1.len] = 0;
        const fd1 = std.c.open(@ptrCast(sh1_path[0..s1.len :0].ptr), .{ .ACCMODE = .RDWR });
        try testing.expect(fd1 >= 0);
        defer _ = std.c.close(fd1);
        var b: [1]u8 = undefined;
        const off: i64 = @intCast(t1.data_offset + 42);
        try testing.expectEqual(@as(isize, 1), std.c.pread(fd1, &b, 1, off));
        b[0] ^= 0x01;
        try testing.expectEqual(@as(isize, 1), std.c.pwrite(fd1, &b, 1, off));
    }
    try testing.expectError(error.BadCrc, c.verifyAll());
}

test "SIOQ v5 UE8M0 Top-3 prefix-masked popcount pack and O(1) decode exact" {
    const gpa = testing.allocator;
    var scales: [513]u8 = undefined;
    for (&scales, 0..) |*s, i| {
        s.* = switch (i % 20) {
            0...10 => 121,
            11...14 => 120,
            15...17 => 122,
            18 => 119,
            else => @intCast(115 + (i % 7)),
        };
    }

    var packed_s = try ue8m0Pack(gpa, &scales, null);
    defer packed_s.deinit();
    try testing.expect(!packed_s.is_raw);
    try testing.expect(packed_s.packedBytes() < scales.len);

    for (scales, 0..) |want, i| {
        try testing.expectEqual(want, ue8m0DecodeOne(&packed_s, @intCast(i)));
    }

    var bulk: [513]u8 = undefined;
    try ue8m0DecodeAll(&packed_s, &bulk);
    try testing.expectEqualSlices(u8, &scales, &bulk);
    try testing.expectEqual(@as(f32, 1.0), ue8m0ToF32(127));
    try testing.expectEqual(@as(f32, 0.5), ue8m0ToF32(126));
}

test "SIOQ v5 dual-state row-framed tANS Engram encode and random-access decode exact" {
    const gpa = testing.allocator;
    const num_rows: u32 = 40;
    const row_len: u32 = tans_row_bytes;
    const raw = try gpa.alloc(u8, num_rows * row_len);
    defer gpa.free(raw);

    // Skewed FP8-like byte distribution (high compression ratio) + 1 incompressible row to test raw fallback
    var st: u64 = 0x123456789ABCDEF0;
    for (0..num_rows) |r| {
        for (0..row_len) |c| {
            const rnd = splitmix64Next(&st);
            raw[r * row_len + c] = if (r == 17)
                @intCast(rnd & 0xFF)
            else if ((rnd & 7) < 5)
                @intCast(0x38 + (rnd & 3))
            else
                @intCast(0x30 + ((rnd >> 4) & 15));
        }
    }

    const model = try tansBuildModel(raw);
    try testing.expectEqual(@as(u16, tans_table_size), model.cum_freq[256]);

    var table = try tansEncodeRows(gpa, raw, num_rows, row_len, &model);
    defer table.deinit();
    try testing.expect(table.totalBytes() < raw.len);

    var dec: [tans_row_bytes]u8 = undefined;
    for (0..num_rows) |r| {
        try tansDecodeRow(&table, @intCast(r), &dec);
        try testing.expectEqualSlices(u8, raw[r * row_len ..][0..row_len], &dec);
    }
}

test "SIOQ v5 2-op SWAR u4_to_i8x4 exact over all 16 nibble values and lane remap involution" {
    for (0..16) |n0| {
        for (0..16) |n1| {
            const nib_word: u32 = @intCast(n0 | (n1 << 8) | (((n0 + 3) & 15) << 16) | (((n1 + 7) & 15) << 24));
            const i8_word = swarU4ToI8x4(nib_word);
            const v0: i8 = @bitCast(@as(u8, @truncate(i8_word & 0xFF)));
            const v1: i8 = @bitCast(@as(u8, @truncate((i8_word >> 8) & 0xFF)));
            const v2: i8 = @bitCast(@as(u8, @truncate((i8_word >> 16) & 0xFF)));
            const v3: i8 = @bitCast(@as(u8, @truncate((i8_word >> 24) & 0xFF)));
            try testing.expectEqual(@as(i8, @intCast(@as(i32, @intCast(n0)) - 8)), v0);
            try testing.expectEqual(@as(i8, @intCast(@as(i32, @intCast(n1)) - 8)), v1);
            try testing.expectEqual(@as(i8, @intCast(@as(i32, @intCast((n0 + 3) & 15)) - 8)), v2);
            try testing.expectEqual(@as(i8, @intCast(@as(i32, @intCast((n1 + 7) & 15)) - 8)), v3);
        }
    }
    for (0..32) |l| {
        const lane: u32 = @intCast(l);
        try testing.expectEqual(lane, laneRemapM1M4(laneRemapM1M4(lane)));
    }
}

test "SIOQ v5 2D FWHT-128 exact orthonormal round-trip" {
    var s_l: [128]f32 = undefined;
    var s_r: [128]f32 = undefined;
    genSigns(0xA1B2C3D4, &s_l);
    genSigns(0x55667788, &s_r);

    var orig: [128 * 128]f32 = undefined;
    var tile: [128 * 128]f32 = undefined;
    for (&orig, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.05;
    }
    tile = orig;

    fwht128_2dForward(&tile, &s_l, &s_r);
    fwht128_2dInverse(&tile, &s_l, &s_r);

    var max_err: f32 = 0;
    for (orig, tile) |a, b| max_err = @max(max_err, @abs(a - b));
    try testing.expect(max_err < 1e-5);
}

test "SIOQ v5 4-op half2 codebook and stateless ring128 stripe pack/decode exact" {
    // Check codebook determinism and finite RMS ~1.24411 across all 65536 states
    var sum_sq: f64 = 0.0;
    for (0..65536) |s| {
        const v: f64 = codebookEval(@intCast(s), .exl3_hash16);
        try testing.expect(std.math.isFinite(v));
        sum_sq += v * v;
    }
    const rms = @sqrt(sum_sq / 65536.0);
    try testing.expect(rms > 1.20 and rms < 1.30);

    // Verify ring128 & open_seg decode matches sequential shift register across all 8 quarter-step rates
    for ([_]RateQ4{ .r200, .r225, .r250, .r275, .r300, .r325, .r350, .r400 }) |rate| {
        const nw: usize = @backingInt(rate);
        const pat = ratePattern(rate);
        var sym: [128]u8 = undefined;
        for (0..128) |t| {
            const k: u3 = @intCast(pat[t & 3]);
            sym[t] = @intCast((t * 7 + 3) & ((@as(usize, 1) << k) - 1));
        }

        var words: [16]u32 = @splat(0);
        ring128PackLane(&sym, rate, words[0..nw]);

        var decoded: [128]f32 = undefined;
        ring128DecodeLane(words[0..nw], rate, false, .exl3_hash16, &decoded);

        // Compute exact reference via circular shift register over 2 passes
        var state: u16 = 0;
        for (0..2) |_| {
            for (0..128) |t| {
                const k: u4 = @intCast(pat[t & 3]);
                state = @intCast(((@as(u32, state) << k) | sym[t]) & 0xFFFF);
            }
        }
        for (0..128) |t| {
            const k: u4 = @intCast(pat[t & 3]);
            state = @intCast(((@as(u32, state) << k) | sym[t]) & 0xFFFF);
            try testing.expectEqual(codebookEval(state, .exl3_hash16), decoded[t]);
        }

        // Verify open_seg pack/decode matches sequential shift register across all 8 quarter-step rates
        var open_words: [16]u32 = @splat(0);
        const seed: u16 = 0x5A3C;
        openSegPackLane(&sym, rate, open_words[0..nw]);
        var open_dec: [128]f32 = undefined;
        openSegDecodeLane(open_words[0..nw], seed, rate, false, .exl3_hash16, &open_dec);
        var ost: u16 = seed;
        for (0..128) |t| {
            const k: u4 = @intCast(pat[t & 3]);
            ost = @intCast(((@as(u32, ost) << k) | sym[t]) & 0xFFFF);
            try testing.expectEqual(codebookEval(ost, .exl3_hash16), open_dec[t]);
        }

        // Verify 32-lane coalesced stripe pack/unpack round-trip
        const lane_in = try testing.allocator.alloc(u32, 32 * nw);
        defer testing.allocator.free(lane_in);
        const striped = try testing.allocator.alloc(u32, 32 * nw);
        defer testing.allocator.free(striped);
        const lane_out = try testing.allocator.alloc(u32, 32 * nw);
        defer testing.allocator.free(lane_out);
        for (lane_in, 0..) |*w, i| w.* = @intCast(0xA5000000 + i);
        stripePack32x128(lane_in, rate, striped);
        stripeUnpack32x128(striped, rate, lane_out);
        try testing.expectEqualSlices(u32, lane_in, lane_out);
    }
}

test "SIOQ v5 UE8M0 serialize/header-parse and tANS blob round-trip exact" {
    const gpa = testing.allocator;
    var scales: [256]u8 = undefined;
    for (&scales, 0..) |*s, i| s.* = if (i % 13 == 0) 118 else if (i % 3 == 0) 120 else 121;
    var packed_s = try ue8m0Pack(gpa, &scales, null);
    defer packed_s.deinit();
    const wire = try ue8m0Serialize(gpa, &packed_s);
    defer gpa.free(wire);
    const lay = ue8m0ParseHeader(wire, scales.len, 0, .ue8m0_top3_pack);
    try testing.expect(!lay.is_raw);
    try testing.expect(!lay.exc_in_aux);
    try testing.expectEqualSlices(u8, &packed_s.dict, &lay.dict);
    try testing.expectEqual(@as(usize, 4), lay.words_off);
    try testing.expectEqual(@as(usize, 4 + 16 * 4), lay.sb_off);
    try testing.expectEqual(@as(usize, 4 + 16 * 4 + 2 * 4), lay.exc_off);

    const num_rows: u32 = 24;
    const raw = try gpa.alloc(u8, num_rows * tans_row_bytes);
    defer gpa.free(raw);
    for (raw, 0..) |*b, i| b.* = @intCast(0x38 + (i % 5));
    const model = try tansBuildModel(raw);
    var table = try tansEncodeRows(gpa, raw, num_rows, tans_row_bytes, &model);
    defer table.deinit();
    const blob = try tansSerialize(gpa, &table);
    defer gpa.free(blob);
    const view = try TansBlob.parse(blob, num_rows, tans_row_bytes);
    var dec: [tans_row_bytes]u8 = undefined;
    for (0..num_rows) |r| {
        try view.decodeRow(@intCast(r), &dec);
        try testing.expectEqualSlices(u8, raw[r * tans_row_bytes ..][0..tans_row_bytes], &dec);
    }
}

test "SIOQ v6.1 16-bit state default, per-128-rowblk mixed rates, and Col/Row/EP-in-TP sharding" {
    const gpa = testing.allocator;
    try testing.expect(version_minor >= 1);
    try testing.expectEqual(@as(u16, 16), default_state_bits_v61);
    try testing.expectEqual(@as(usize, 16), @sizeOf(RowblkRateEntry));

    const N: u32 = 512;
    const K: u32 = 256;
    const n_rb: u32 = N / 128;
    const g128: u32 = K / 128;
    const rates = [_]RateQ4{ .r400, .r300, .r250, .r500 };
    var rb_ents: [n_rb]RowblkRateEntry = undefined;
    var off: u64 = 0;
    for (0..n_rb) |b| {
        rb_ents[b] = .{
            .rowblk_id = @intCast(b),
            .rate_q4 = @intFromEnum(rates[b]),
            .flags = rowblk_flag_state16 | rowblk_flag_pair_major,
            .data_rel_off = off,
        };
        off += 4 * @as(u64, g128) * ring128GroupBytes(rates[b]);
    }
    const data = try gpa.alloc(u8, @intCast(off));
    defer gpa.free(data);
    @memset(data, 0x5A);
    var scales: [n_rb * g128]u16 = @splat(0x3C00);

    var dir_buf: [128]u8 = undefined;
    const dir = std.fmt.bufPrint(&dir_buf, "/tmp/sioq_zig_v61_{d}", .{std.c.getpid()}) catch unreachable;
    {
        var wr = try Writer.open(gpa, dir, .p1_mixed_v6, default_shard_cap);
        defer wr.deinit();
        var td: TensorDesc = .{
            .tier = @intFromEnum(Tier.mixed_rowblk_bank),
            .rotation = 1,
            .scale_mode = @intFromEnum(ScaleMode.tile128_fp16),
            .state_bits = default_state_bits_v61,
            .rows = N,
            .cols = K,
            .num_experts = 1,
            .rot_seed_left = 0x1111222233334444,
            .rot_seed_right = 0x5555666677778888,
        };
        try td.setName("layers.0.attn.wo_b");
        try wr.addTensor(td, data, std.mem.sliceAsBytes(&scales), std.mem.sliceAsBytes(&rb_ents));
        try wr.finalize();
    }
    defer {
        var fbuf: [192]u8 = undefined;
        if (std.fmt.bufPrint(fbuf[0 .. fbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
            fbuf[s.len] = 0;
            _ = std.c.unlink(fbuf[0..s.len :0].ptr);
        } else |_| {}
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    var ct = try Container.open(gpa, dir);
    defer ct.deinit();
    try testing.expectEqual(@as(u16, 6), ct.header.version_major);
    try testing.expectEqual(version_minor, ct.header.version_minor);
    try ct.verifyAll();

    // Col-TP (TP=2,4) over heterogeneous per-rowblk matrix + sign slice exactness
    const full_dl = try gpa.alloc(f32, N);
    defer gpa.free(full_dl);
    genSigns(0x1111222233334444, full_dl);
    for ([_]u32{ 2, 4 }) |world| {
        var sum_bytes: u64 = 0;
        for (0..world) |rank| {
            const sl = try tp.planCol(N, K, .r300, &rb_ents, @intCast(rank), world);
            try testing.expectEqual(N / world, sl.row_count);
            sum_bytes += sl.data_byte_len;
            var sub_rb: [4]RowblkRateEntry = undefined;
            try tp.sliceRowblkTable(&rb_ents, sl, sub_rb[0 .. sl.row_count >> 7]);
            try testing.expectEqual(@as(u32, 0), sub_rb[0].rowblk_id);
            try testing.expectEqual(@as(u64, 0), sub_rb[0].data_rel_off);
            const sub_dl = try gpa.alloc(f32, sl.row_count);
            defer gpa.free(sub_dl);
            try tp.genSignsSlice(gpa, 0x1111222233334444, N, sl.row_start, sub_dl);
            try testing.expectEqualSlices(f32, full_dl[sl.row_start..][0..sl.row_count], sub_dl);
        }
        try testing.expectEqual(off, sum_bytes);
    }

    // Row-TP (TP=2) + EP-in-TP (TP=4) over MIXED_EXPERT_BANK
    const r0 = try tp.planRow(N, K, .r300, 0, 2);
    const r1 = try tp.planRow(N, K, .r300, 1, 2);
    try testing.expectEqual(@as(u32, 128), r0.col_count);
    try testing.expectEqual(@as(u32, 128), r1.col_start);
    try testing.expectEqual(n_rb * g128, r0.scale_count + r1.scale_count);

    var exps: [8]ExpertTierEntry = undefined;
    var eoff: u64 = 0;
    var esoff: u32 = 0;
    for (0..8) |e| {
        const db: u32 = if (e < 2) 4096 else if (e < 4) 3072 else 2560;
        exps[e] = .{
            .expert_id = @intCast(e),
            .sub_tier = @intCast(@intFromEnum(if (e < 2) Tier.native_mxfp4 else Tier.trellis_ring128)),
            .rate_q4 = if (e < 2) 0 else if (e < 4) 12 else 10,
            .data_bytes = db,
            .data_rel_off = eoff,
            .scale_rel_off = esoff,
            .scale_bytes = 256,
        };
        eoff += db;
        esoff += 256;
    }
    var ep_sum: u64 = 0;
    for (0..4) |rank| {
        const esl = try tp.planExperts(8, &exps, 0, 0, @intCast(rank), 4);
        var sub_e: [2]ExpertTierEntry = undefined;
        try tp.sliceExpertBank(&exps, esl, &sub_e);
        try testing.expectEqual(@as(u32, 0), sub_e[0].expert_id);
        try testing.expectEqual(@as(u64, 0), sub_e[0].data_rel_off);
        try testing.expectEqual(@as(u32, 0), sub_e[0].scale_rel_off);
        ep_sum += esl.data_byte_len;
    }
    try testing.expectEqual(eoff, ep_sum);
}
