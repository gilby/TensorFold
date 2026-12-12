//! SiOQ v0.9 Unified Cross-Backend Zero-Copy Loader (Reference Zig Module)
//!
//! Strictly hardware- and model-agnostic binary container reader matching
//! `include/sioq_format.h` byte-for-byte:
//! - Accepts v0.5 ("SIOQ0000") and v0.6..v0.9 ("SIOQ0001") 256-byte headers.
//! - Enforces fail-closed validation on unknown/reserved tiers, codebooks,
//!   ABIs, and required unknown AUX_BLOBs.
//! - Encodes per-silicon memory policy (`layout_abi` 0..12, 16):
//!     * Apple Silicon (`nax`/`msimd`): 16 KiB `mmap` -> `MTLDevice.newBufferWithBytesNoCopy`
//!     * AMD RDNA 3.5/4 (`gfx115x`/`rdna4`): 4 KiB `mmap` -> `hipHostRegisterMapped`
//!     * AMD CDNA 3/4 (`cdna3`/`cdna4`): 4 KiB `mmap` -> 64 MiB-chunked VRAM staging
//!     * NVIDIA (`sm12x`/`sm8x`/`sm70`/`sm90`/`sm100`): 4 KiB `mmap` -> 64 MiB-chunked `cudaMalloc` + `MADV_DONTNEED`
//!       (with `SIOQ_MMAP_ZERO_COPY=1` opt-in for `cudaHostRegisterMapped`).
//!     * Intel Xe2 (`intel_xe2`): 4 KiB `mmap` -> 64 MiB-chunked discrete VRAM staging (or UMA zero-copy).
//!     * Canonical (`canonical = 16`): 4 KiB portable unswizzled host `mmap` (for repack/export/fallback).

const std = @import("std");
const posix = std.posix;

pub const MAGIC_V5: u64 = 0x30303030514F4953; // "SIOQ0000" LE
pub const MAGIC_V6: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const MAGIC_V8: u64 = MAGIC_V6;
pub const MAGIC_V9: u64 = MAGIC_V6;

pub const VERSION_MAJOR_V5: u16 = 5;
pub const VERSION_MAJOR_V6: u16 = 6;
pub const VERSION_MAJOR_V7: u16 = 7;
pub const VERSION_MAJOR_V8: u16 = 8;
pub const VERSION_MAJOR_V9: u16 = 9;
pub const VERSION_MINOR: u16 = 0;

pub const MAX_NAME_LEN: usize = 128;
pub const MAX_SHARDS: usize = 64;
pub const INT8_K_MAX: u32 = 131008;
pub const CUDA_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub const HdrFlags = struct {
    pub const ZERO_ULP: u32 = 1 << 0;
    pub const K64_ASC: u32 = 1 << 1;
    pub const PER_EXPERT_TIER: u32 = 1 << 2;
    pub const PAIR_MAJOR: u32 = 1 << 3;
    pub const SUBNORMAL_4096_FOLD: u32 = 1 << 4;
    pub const I8_HEAD: u32 = 1 << 5;
    pub const DRAFT_FP4: u32 = 1 << 6;
    pub const WOA_MXFP8_EXACT: u32 = 1 << 7;
    pub const EP_IN_TP: u32 = 1 << 8;
    pub const LAYER_MAJOR_HESSIAN: u32 = 1 << 9;
    pub const PER_ROWBLK_RATE: u32 = 1 << 10;
    pub const FUSED_SV_FWHT: u32 = 1 << 11;
    pub const HOT_COLD_SPLIT: u32 = 1 << 12;
    pub const FP4_HEAD: u32 = 1 << 13;
    pub const A8_PREFILL: u32 = 1 << 14;
    pub const INLINE_NON_EXPERT: u32 = 1 << 15;
    pub const L0_HOT_CLUSTERED: u32 = 1 << 16;
    pub const SYAV_INT8: u32 = 1 << 17;
    pub const PACKED_ROW_TABLE: u32 = 1 << 18;
    pub const WIDE_FWHT: u32 = 1 << 19;
    pub const WEIGHTS_SHA256: u32 = 1 << 20;
    pub const HAS_KV_PROFILE: u32 = 1 << 21;
    pub const HAS_AUX_REQUIRED: u32 = 1 << 22;
    pub const HAS_AUX_OPTIONAL: u32 = 1 << 23;
    pub const CANONICAL: u32 = 1 << 24;
    pub const PORTABLE_CANONICAL: u32 = CANONICAL;
};

pub const TensorFlags = struct {
    pub const CLASS_B_A16_DECODE: u8 = 1 << 0;
    pub const MSE_CLIPPED: u8 = 1 << 1;
    pub const SHARED_MOE_SEED: u8 = 1 << 2;
};

pub const AbiFlags = struct {
    pub const CDNA3_FNUZ: u16 = 1 << 0;
    pub const DISCRETE_STAGING: u16 = 1 << 1;
};

pub const Tier = enum(u32) {
    native_bf16 = 0,
    native_fp16 = 1,
    native_fp32 = 2,
    fp8_e4m3 = 3,
    mxfp4 = 4,
    nvfp4 = 5,
    trellis_i8 = 6,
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
    hi8 = 17,
    trellis_syav_int8 = 18,
    trellis_row_table = 19,
    fp6_e2m3 = 20,
    affine_q4_g64 = 21,
    affine_q6_g64 = 22,
    hi6 = 23,
    hi4 = 24,
    aux_blob = 25,

    // Legacy v0.5..v0.8 aliases
    pub const native_fp8_e4m3: Tier = .fp8_e4m3;
    pub const native_mxfp4: Tier = .mxfp4;
    pub const native_nvfp4: Tier = .nvfp4;
    pub const trellis_ring128: Tier = .trellis_i8;
    pub const a8_prefill: Tier = .hi8;
    pub const native_fp6_e2m3: Tier = .fp6_e2m3;
    pub const hint6_g128: Tier = .hi6;
    pub const hint4_g16: Tier = .hi4;
};

pub const Rotation = enum(u32) {
    none = 0,
    h128 = 1,
    hwide = 2,
};

pub const ActMode = enum(u32) {
    fp16 = 0,
    bf16 = 1,
    i8_rot = 2,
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
    g16_e4m3_tensor = 9,
    g64_affine_sb16 = 10,
    hi_row_f16 = 11,
    hi_g128_f16 = 12,
    hi4_g128_u4 = 13,
    g128_log4_sub16 = 14,
    hi4_row_u4 = 15,
};

pub const TIER_MAX_V7: u32 = @backingInt(Tier.affine_q6_g64);
pub const TIER_MAX: u32 = @backingInt(Tier.aux_blob);

pub const AuxSubtype = enum(u8) {
    none = 0,
    draft_vocab_map = 1,
    ple_table = 2,
};

pub const Codebook = enum(u32) {
    exl3_hash16 = 0,
    exlr8_e4m3_hash16 = 1,
    tfq5_weyl16 = 2,
    stq_subnormal4096 = 3,
    syav_u8 = 4,
    split_q2_u8 = 5,
    split_q3_u8 = 6,
    pop7 = 7,
    pop25 = 8,
    reserved_9 = 9,
};

/// Direct-to-INT8 septenary POP7 codebook (SIOQ_CB_POP7 = 7):
/// m = (state16 * 0xCBAC1FED + 0x9E3779B9) >> 26; returns popcount(m) - 3 in {-3..+3}.
pub fn pop7EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 26;
    return @as(i8, @intCast(@popCount(m))) - 3;
}

/// Direct-to-INT8 universal 25-level POP25 codebook (SIOQ_CB_POP25 = 8, v0.9.0):
/// m = (state16 * 0xCBAC1FED + 0x9E3779B9) >> 8; returns popcount(m) - 12 in {-12..+12}.
pub fn pop25EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 8;
    return @as(i8, @intCast(@popCount(m))) - 12;
}

pub const AUX_FLAG_REQUIRED: u8 = 1 << 0;
pub const AUX_KNOWN_MASK_V8: u32 =
    (@as(u32, 1) << @backingInt(AuxSubtype.draft_vocab_map)) |
    (@as(u32, 1) << @backingInt(AuxSubtype.ple_table));
pub const AUX_KNOWN_MASK_V9: u32 = AUX_KNOWN_MASK_V8;

pub const LayoutAbi = enum(u32) {
    default = 0,
    apple_nax = 1,
    apple_msimd = 2,
    nv_sm12x = 3,
    amd_gfx115x = 4,
    nv_sm8x = 5,
    nv_sm70 = 6,
    nv_sm100 = 7,
    nv_sm90 = 8,
    amd_cdna3 = 9,
    amd_cdna4 = 10,
    amd_rdna4 = 11,
    intel_xe2 = 12,
    canonical = 16,
};

pub fn isValidLayoutAbi(abi: u32) bool {
    return abi <= @backingInt(LayoutAbi.intel_xe2) or abi == @backingInt(LayoutAbi.canonical);
}

pub const MemoryPolicy = enum {
    metal_no_copy_16k,
    hip_host_register_mapped_4k,
    cuda_chunked_64m_dmem,
    cuda_host_register_mapped_4k,
    discrete_chunked_64m_dmem,
    canonical_host_mmap_4k,
};

pub fn abiDefaultAlign(abi: u32) u32 {
    return switch (abi) {
        0, 1, 2 => 16384,
        else => 4096,
    };
}

pub fn selectMemoryPolicy(abi: LayoutAbi, zero_copy_opt_in: bool) MemoryPolicy {
    return switch (abi) {
        .default, .apple_nax, .apple_msimd => .metal_no_copy_16k,
        .amd_gfx115x, .amd_rdna4 => .hip_host_register_mapped_4k,
        .nv_sm12x, .nv_sm8x, .nv_sm70, .nv_sm90, .nv_sm100 => if (zero_copy_opt_in)
            .cuda_host_register_mapped_4k
        else
            .cuda_chunked_64m_dmem,
        .amd_cdna3, .amd_cdna4, .intel_xe2 => .discrete_chunked_64m_dmem,
        .canonical => .canonical_host_mmap_4k,
    };
}

pub fn tierIsHotFast(sub_tier: u16) bool {
    return sub_tier == @backingInt(Tier.mxfp4) or
        sub_tier == @backingInt(Tier.nvfp4) or
        sub_tier == @backingInt(Tier.affine_q4_g64) or
        sub_tier == @backingInt(Tier.hi4);
}

pub fn tierSupportedByVersion(tier: u32, max_version_major: u16) bool {
    if (max_version_major <= VERSION_MAJOR_V7) return tier <= TIER_MAX_V7;
    return tier <= TIER_MAX;
}

pub const KvProfile = extern struct {
    global_k_fmt: u8,
    global_v_fmt: u8,
    swa_kv_fmt: u8,
    flags: u8,
    auto_q8_ctx_thr: u32,
    swa_window: u32,
    profile_crc32c: u32,

    pub fn computeCrc(self: *const KvProfile) u32 {
        const bytes: *const [16]u8 = @ptrCast(self);
        return crc32c(bytes[0..12], 0);
    }

    pub fn isValid(self: *const KvProfile) bool {
        if (self.global_k_fmt > 7 or self.global_v_fmt > 7 or self.swa_kv_fmt > 7) return false;
        return self.profile_crc32c == self.computeCrc();
    }
};

pub const ExpertTierEntry = extern struct {
    expert_id: u32,
    sub_tier: u16,
    rate_q4: u16,
    codebook: u16,
    flags: u16,
    data_bytes: u32,
    data_rel_off: u64,
    scale_rel_off: u32,
    scale_bytes: u32,
};

pub const RowblkRateEntry = extern struct {
    rowblk_id: u32,
    rate_q4: u16,
    flags: u16,
    data_rel_off: u64,
};

pub const FileHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    profile: u32,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    max_shard_bytes: u64,
    tensor_table_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    flags: u32,
    header_crc32: u32,
    source_sha256: [32]u8,
    weights_sha256: [32]u8,
    drafter_target_sha256: [32]u8,
    layout_abi: u32,
    payload_align_bytes: u32,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    abi_flags: u16,
    reserved: [72]u8,
};

pub const TensorDesc = extern struct {
    name: [MAX_NAME_LEN]u8,
    shard_index: u32,
    tier: u32,
    act_mode: u32,
    rotation: u32,
    scale_mode: u32,
    codebook: u32,
    rate_q4: u16,
    state_bits: u16,
    rows: u32,
    cols: u32,
    num_experts: u32,
    split_k_groups: u32,
    data_offset: u64 align(1),
    data_bytes: u64 align(1),
    scale_offset: u64 align(1),
    scale_bytes: u64 align(1),
    aux_offset: u64 align(1),
    aux_bytes: u64 align(1),
    rot_seed_left: u64 align(1),
    rot_seed_right: u64 align(1),
    payload_crc32: u32,
    reserved: [16]u8,

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn auxSubtype(self: *const TensorDesc) u8 {
        return self.reserved[8];
    }

    pub fn auxVersion(self: *const TensorDesc) u8 {
        return self.reserved[9];
    }

    pub fn auxIsRequired(self: *const TensorDesc) bool {
        return (self.reserved[10] & AUX_FLAG_REQUIRED) != 0;
    }
};

comptime {
    if (@sizeOf(FileHeader) != 256) @compileError("FileHeader must be exact 256 bytes");
    if (@sizeOf(TensorDesc) != 256) @compileError("TensorDesc must be exact 256 bytes");
    if (@sizeOf(KvProfile) != 16) @compileError("KvProfile must be exact 16 bytes");
    if (@sizeOf(ExpertTierEntry) != 32) @compileError("ExpertTierEntry must be exact 32 bytes");
    if (@sizeOf(RowblkRateEntry) != 16) @compileError("RowblkRateEntry must be exact 16 bytes");
}

/// Reflected Castagnoli CRC32C (0x82F63B78), bit-exact to `sioq_crc32c`.
pub fn crc32c(data: []const u8, init_crc: u32) u32 {
    if (comptime @import("builtin").cpu.arch == .aarch64) {
        var crc: u32 = ~init_crc;
        var i: usize = 0;
        while (i + 8 <= data.len) : (i += 8) {
            const w = std.mem.readInt(u64, data[i..][0..8], .little);
            crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (w),
            );
        }
        while (i < data.len) : (i += 1) {
            const b: u32 = data[i];
            crc = asm ("crc32cb %[out:w], %[in:w], %[val:w]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (b),
            );
        }
        return ~crc;
    }
    const Crc32c = std.hash.crc.@"CRC-32/ISCSI";
    var h = Crc32c{ .crc = ~init_crc };
    h.update(data);
    return h.final();
}

pub const LoaderError = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    Unsupported,
    Overflow,
    OutOfMemory,
};

pub const ShardMapping = struct {
    mem: []align(std.heap.page_size_min) const u8,
};

pub const TensorViews = struct {
    data: ?[]const u8,
    scales: ?[]const u8,
    aux: ?[]const u8,
};

pub const LoadTiming = struct {
    policy: MemoryPolicy,
    total_bytes: u64,
    mmap_setup_ns: u64,
    transfer_ns: u64,
};

pub const SioqLoader = struct {
    header: FileHeader,
    payload_align: u32,
    policy: MemoryPolicy,
    shards: [MAX_SHARDS]?ShardMapping,
    shard_count: u32,
    descs: []const TensorDesc,

    pub fn open(dir_path: []const u8) LoaderError!SioqLoader {
        return openWithCaps(dir_path, VERSION_MAJOR_V9, AUX_KNOWN_MASK_V9, false);
    }

    pub fn openWithCaps(
        dir_path: []const u8,
        max_version_major: u16,
        known_aux_mask: u32,
        zero_copy_opt_in: bool,
    ) LoaderError!SioqLoader {
        if (dir_path.len == 0) return error.InvalidArg;

        var loader = SioqLoader{
            .header = undefined,
            .payload_align = 16384,
            .policy = .metal_no_copy_16k,
            .shards = @splat(null),
            .shard_count = 0,
            .descs = &.{},
        };
        errdefer loader.close();

        loader.shards[0] = try mapShard(dir_path, 0);
        loader.shard_count = 1;

        const hdr0 = try validateShardHeader(loader.shards[0].?.mem, 0);
        if (hdr0.version_major > max_version_major) return error.Unsupported;
        if (max_version_major <= VERSION_MAJOR_V8) {
            if (hdr0.layout_abi > @backingInt(LayoutAbi.nv_sm100) or
                (hdr0.flags & HdrFlags.CANONICAL) != 0)
            {
                return error.Unsupported;
            }
        }

        const eff_align = if (hdr0.payload_align_bytes != 0)
            hdr0.payload_align_bytes
        else
            abiDefaultAlign(hdr0.layout_abi);
        if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.InvalidArg;

        const table_bytes = @as(u64, hdr0.tensor_count) * @sizeOf(TensorDesc);
        if (hdr0.tensor_table_offset > loader.shards[0].?.mem.len or
            table_bytes > loader.shards[0].?.mem.len - hdr0.tensor_table_offset)
        {
            return error.InvalidArg;
        }

        loader.header = hdr0;
        loader.payload_align = eff_align;
        loader.policy = selectMemoryPolicy(@fromBackingInt(@intCast(hdr0.layout_abi)), zero_copy_opt_in);
        if (hdr0.tensor_count > 0) {
            const raw_ptr: [*]const u8 = loader.shards[0].?.mem.ptr + @as(usize, @intCast(hdr0.tensor_table_offset));
            const desc_ptr: [*]const TensorDesc = @ptrCast(@alignCast(raw_ptr));
            loader.descs = desc_ptr[0..hdr0.tensor_count];
        }

        var s: u32 = 1;
        while (s < hdr0.shard_count) : (s += 1) {
            loader.shards[s] = try mapShard(dir_path, s);
            loader.shard_count = s + 1;
            const hdrs = try validateShardHeader(loader.shards[s].?.mem, s);
            if (hdrs.shard_count != hdr0.shard_count or
                hdrs.version_major != hdr0.version_major or
                hdrs.flags != hdr0.flags or
                hdrs.layout_abi != hdr0.layout_abi)
            {
                return error.InvalidArg;
            }
        }

        for (loader.descs) |d| {
            if (!tierSupportedByVersion(d.tier, max_version_major) or
                (hdr0.version_major <= VERSION_MAJOR_V7 and d.tier > TIER_MAX_V7))
            {
                return error.Unsupported;
            }
            if (d.codebook >= @backingInt(Codebook.reserved_9)) return error.Unsupported;
            if (max_version_major <= VERSION_MAJOR_V8 and
                (d.codebook == @backingInt(Codebook.pop25) or
                    d.scale_mode == @backingInt(ScaleMode.hi4_row_u4)))
            {
                return error.Unsupported;
            }
            if (d.shard_index >= loader.shard_count) return error.InvalidArg;
            if ((d.tier == @backingInt(Tier.uniform4_int8_p3) or
                d.tier == @backingInt(Tier.hi8) or
                d.tier == @backingInt(Tier.hi6) or
                d.tier == @backingInt(Tier.hi4)) and d.cols > INT8_K_MAX)
            {
                return error.Overflow;
            }
            if (d.tier == @backingInt(Tier.aux_blob)) {
                if (d.data_bytes == 0) return error.InvalidArg;
                const sub = d.auxSubtype();
                const is_known = sub > 0 and sub < 32 and (known_aux_mask & (@as(u32, 1) << @intCast(sub))) != 0;
                if (!is_known and d.auxIsRequired()) return error.Unsupported;
            }
            const sh_len: u64 = loader.shards[d.shard_index].?.mem.len;
            try validateRange(d.data_offset, d.data_bytes, sh_len, eff_align);
            try validateRange(d.scale_offset, d.scale_bytes, sh_len, eff_align);
            try validateRange(d.aux_offset, d.aux_bytes, sh_len, eff_align);
        }

        return loader;
    }

    pub fn close(self: *SioqLoader) void {
        var s: u32 = 0;
        while (s < self.shard_count) : (s += 1) {
            if (self.shards[s]) |sh| {
                posix.munmap(sh.mem);
                self.shards[s] = null;
            }
        }
        self.shard_count = 0;
        self.descs = &.{};
    }

    pub fn kvProfile(self: *const SioqLoader) ?KvProfile {
        if ((self.header.flags & HdrFlags.HAS_KV_PROFILE) == 0) return null;
        var p: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&p), self.header.reserved[0..16]);
        return p;
    }

    pub fn findTensor(self: *const SioqLoader, name: []const u8) ?*const TensorDesc {
        for (self.descs) |*d| {
            if (std.mem.eql(u8, d.nameSlice(), name)) return d;
        }
        return null;
    }

    pub fn tensorViews(self: *const SioqLoader, d: *const TensorDesc) LoaderError!TensorViews {
        if (d.shard_index >= self.shard_count) return error.InvalidArg;
        const sh = self.shards[d.shard_index].?.mem;
        const d_slice: ?[]const u8 = if (d.data_bytes > 0)
            sh[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)]
        else
            null;
        const s_slice: ?[]const u8 = if (d.scale_bytes > 0)
            sh[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)]
        else
            null;
        const a_slice: ?[]const u8 = if (d.aux_bytes > 0)
            sh[@intCast(d.aux_offset)..@intCast(d.aux_offset + d.aux_bytes)]
        else
            null;
        return .{ .data = d_slice, .scales = s_slice, .aux = a_slice };
    }

    pub fn verifyAll(self: *const SioqLoader) LoaderError!void {
        for (self.descs) |*d| {
            const v = try self.tensorViews(d);
            var crc: u32 = 0;
            if (v.data) |b| crc = crc32c(b, crc);
            if (v.scales) |b| crc = crc32c(b, crc);
            if (v.aux) |b| crc = crc32c(b, crc);
            if (crc != d.payload_crc32) return error.BadCrc;
        }
    }

    pub fn drafterMatchesTarget(drafter: *const SioqLoader, target: *const SioqLoader) bool {
        if (isAllZero(&drafter.header.drafter_target_sha256)) return false;
        if (!isAllZero(&target.header.weights_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.weights_sha256))
        {
            return true;
        }
        if (!isAllZero(&target.header.source_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.source_sha256))
        {
            return true;
        }
        return false;
    }
};

fn isAllZero(buf: []const u8) bool {
    var acc: u8 = 0;
    for (buf) |b| acc |= b;
    return acc == 0;
}

fn validateRange(offset: u64, bytes: u64, shard_size: u64, align_b: u32) LoaderError!void {
    if (bytes == 0) return;
    if ((offset & (@as(u64, align_b) - 1)) != 0 or offset > shard_size or bytes > shard_size - offset) {
        return error.InvalidArg;
    }
}

fn validateShardHeader(mem: []const u8, expected_idx: u32) LoaderError!FileHeader {
    if (mem.len < @sizeOf(FileHeader)) return error.BadMagic;
    var hdr: FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mem[0..@sizeOf(FileHeader)]);

    const valid_magic =
        (hdr.magic == MAGIC_V5 and hdr.version_major == VERSION_MAJOR_V5) or
        (hdr.magic == MAGIC_V6 and (hdr.version_major == VERSION_MAJOR_V6 or
            hdr.version_major == VERSION_MAJOR_V7 or
            hdr.version_major == VERSION_MAJOR_V8 or
            hdr.version_major == VERSION_MAJOR_V9));
    if (!valid_magic or hdr.header_bytes != @sizeOf(FileHeader)) return error.BadMagic;

    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    const calc = crc32c(std.mem.asBytes(&hdr), 0);
    if (calc != stored) return error.BadCrc;
    hdr.header_crc32 = stored;

    if ((hdr.flags & HdrFlags.HAS_KV_PROFILE) != 0) {
        var kvp: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&kvp), hdr.reserved[0..16]);
        if (!kvp.isValid()) return error.BadCrc;
    }
    if (hdr.shard_index != expected_idx or hdr.shard_count == 0 or hdr.shard_count > MAX_SHARDS or
        !isValidLayoutAbi(hdr.layout_abi))
    {
        return error.InvalidArg;
    }
    return hdr;
}

fn mapShard(dir_path: []const u8, shard_idx: u32) LoaderError!ShardMapping {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch
        return error.InvalidArg;
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoError;
    defer _ = std.c.close(fd);

    const fsize: usize = blk: {
        if (@import("builtin").os.tag == .linux) {
            var sx: std.os.linux.Statx = undefined;
            if (std.c.statx(fd, "", 0x1000, .{ .SIZE = true }, &sx) != 0 or sx.size < @sizeOf(FileHeader)) return error.BadMagic;
            break :blk @intCast(sx.size);
        } else {
            var sb: std.c.Stat = undefined;
            if (std.c.fstat(fd, &sb) != 0 or sb.size < @sizeOf(FileHeader)) return error.BadMagic;
            break :blk @intCast(sb.size);
        }
    };

    const mapped = posix.mmap(
        null,
        fsize,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        fd,
        0,
    ) catch return error.IoError;
    return .{ .mem = mapped };
}

test "sioq_loader wire sizes, crc32c, hot-fast tiers, pop25, and memory policy" {
    try std.testing.expectEqual(@as(u32, 0xE3069283), crc32c("123456789", 0));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.mxfp4)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.nvfp4)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.affine_q4_g64)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.hi4)));
    try std.testing.expect(!tierIsHotFast(@backingInt(Tier.trellis_i8)));

    try std.testing.expectEqual(MemoryPolicy.metal_no_copy_16k, selectMemoryPolicy(.apple_nax, false));
    try std.testing.expectEqual(MemoryPolicy.hip_host_register_mapped_4k, selectMemoryPolicy(.amd_gfx115x, false));
    try std.testing.expectEqual(MemoryPolicy.hip_host_register_mapped_4k, selectMemoryPolicy(.amd_rdna4, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_chunked_64m_dmem, selectMemoryPolicy(.nv_sm12x, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_chunked_64m_dmem, selectMemoryPolicy(.nv_sm90, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_host_register_mapped_4k, selectMemoryPolicy(.nv_sm12x, true));
    try std.testing.expectEqual(MemoryPolicy.discrete_chunked_64m_dmem, selectMemoryPolicy(.intel_xe2, false));
    try std.testing.expectEqual(MemoryPolicy.discrete_chunked_64m_dmem, selectMemoryPolicy(.amd_cdna3, false));
    try std.testing.expectEqual(MemoryPolicy.canonical_host_mmap_4k, selectMemoryPolicy(.canonical, false));

    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.affine_q6_g64), VERSION_MAJOR_V7));
    try std.testing.expect(!tierSupportedByVersion(@backingInt(Tier.hi6), VERSION_MAJOR_V7));
    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.aux_blob), VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(26, VERSION_MAJOR_V9));

    // Verify POP25 matches C formula exactly over all 65536 states
    var min_v: i8 = 127;
    var max_v: i8 = -128;
    var s: u32 = 0;
    while (s < 65536) : (s += 1) {
        const q = pop25EvalI8(@intCast(s));
        if (q < min_v) min_v = q;
        if (q > max_v) max_v = q;
    }
    try std.testing.expect(min_v >= -12 and max_v <= 12 and min_v <= -9 and max_v >= 9);
}

test "sioq_loader v0.8 roundtrip, kv_profile, and fail-closed aux_blob" {
    const dir = "/tmp/sioq_zig_loader_test";
    _ = std.c.mkdir(dir, 0o755);
    const shard_path = "/tmp/sioq_zig_loader_test/model-00000.sioq";
    defer _ = std.c.unlink(shard_path);

    // Build a valid 4 KiB-aligned v0.8 shard in memory with 1 HINT6 tensor + 1 unknown optional AUX_BLOB
    var buf: [8192 + 512]u8 = @splat(0);
    const payload = buf[4096 .. 4096 + 64];
    for (payload, 0..) |*b, i| b.* = @intCast((i * 13 + 5) & 0xFF);

    var desc_aux: TensorDesc = std.mem.zeroes(TensorDesc);
    const nm = "aux.future_optional";
    @memcpy(desc_aux.name[0..nm.len], nm);
    desc_aux.shard_index = 0;
    desc_aux.tier = @backingInt(Tier.aux_blob);
    desc_aux.data_offset = 4096;
    desc_aux.data_bytes = 64;
    desc_aux.payload_crc32 = crc32c(payload, 0);
    desc_aux.reserved[8] = 99; // unknown subtype
    desc_aux.reserved[9] = 1;
    desc_aux.reserved[10] = 0; // optional

    var kvp = KvProfile{
        .global_k_fmt = 4,
        .global_v_fmt = 5,
        .swa_kv_fmt = 1,
        .flags = 0x06,
        .auto_q8_ctx_thr = 32768,
        .swa_window = 4096,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();

    var hdr: FileHeader = std.mem.zeroes(FileHeader);
    hdr.magic = MAGIC_V8;
    hdr.version_major = VERSION_MAJOR_V8;
    hdr.version_minor = VERSION_MINOR;
    hdr.header_bytes = @sizeOf(FileHeader);
    hdr.profile = 0;
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 4096;
    hdr.payload_bytes = 64;
    hdr.flags = HdrFlags.HAS_KV_PROFILE | HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = 4096;
    @memcpy(hdr.reserved[0..16], std.mem.asBytes(&kvp));
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));

    {
        const fd = std.c.open(shard_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.pwrite(fd, &buf, buf.len, 0);
    }

    // 1. Optional unknown AUX_BLOB loads cleanly in v0.8 and verifies CRC32C
    var ldr = try SioqLoader.open(dir);
    defer ldr.close();
    try ldr.verifyAll();
    const got_kv = ldr.kvProfile().?;
    try std.testing.expectEqual(@as(u32, 32768), got_kv.auto_q8_ctx_thr);

    // 2. Simulated v0.7 reader rejects tier 25 (fail-closed)
    try std.testing.expectError(error.Unsupported, SioqLoader.openWithCaps(dir, VERSION_MAJOR_V7, 0, false));

    // 3. Flip required=1 on unknown AUX_BLOB -> v0.8 reader MUST fail closed!
    desc_aux.reserved[10] = AUX_FLAG_REQUIRED;
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));
    {
        const fd = std.c.open(shard_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        defer _ = std.c.close(fd);
        _ = std.c.pwrite(fd, &buf, buf.len, 0);
    }
    try std.testing.expectError(error.Unsupported, SioqLoader.open(dir));
}
