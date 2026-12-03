//! FITQ v1.0 (Fewest-Instruction Trellis Quantization) format reader, validator,
//! zero-copy POSIX mmap container loader, and exact CPU reference decoder & math.
//!
//! Implements the complete FITQ v1.0 specification:
//! - Container prefix, minimal 64-byte header padding, canonical/1.0 header JSON validation (§3, §4)
//! - Self-verifying integrity (`signature`, `weights_sha256`, `tensor_sha256`, `source_files`) (§4.2.1)
//! - All 6 orthogonal storage kinds (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`) (§5)
//! - All 7 V=4 trellis code types: monolithic SyAv (`t2`, `t2p5`, `t3`) and split-trellis (`t3p5`, `t4`, `t5`, `t6`) (§6)
//! - Exact fp64 Sylvester FWHT and 2D matrix unrotation (§7)
//! - Reference A16 (bf16 hi+lo split) and A8 (int8 rotated integer epilogue) matvec (§9)
const std = @import("std");
const builtin = @import("builtin");

const Sha256 = std.crypto.hash.sha2.Sha256;
const root_mod = @This();

pub const magic: [4]u8 = "FITQ".*;
pub const format_name: []const u8 = "FITQ";
pub const file_extension: []const u8 = ".fitq";
pub const container_version: u32 = 1;
pub const part_align: u64 = 64;

pub const Error = error{
    InvalidArg,
    IoError,
    NotFound,
    AmbiguousFitqFolder,
    NameTooLong,
    BadMagic,
    BadVersion,
    BadHeaderPadding,
    BadHeaderJson,
    BadTopLevelKeys,
    BadMeta,
    BadMetaNames,
    BadRecord,
    UnknownKind,
    UnknownCodeType,
    UnknownDtype,
    UnknownField,
    UnknownPart,
    InvalidShape,
    InvalidRotation,
    InvalidUnit,
    InvalidCentre,
    InvalidPartLayout,
    NonZeroGapBytes,
    TrailingBytes,
    OutOfBounds,
    Overflow,
    BadHashFormat,
    BadSignature,
    BadWeightsSha256,
    BadTensorSha256,
    BadSourceFile,
    InvalidRowScale,
    NonZeroUnusedSignBits,
    NonZeroPadBits,
    InvalidBoolValue,
    OutOfMemory,
};

// =========================================================================
// §6 Code Types
// =========================================================================

pub const CodeType = enum(u8) {
    t2,
    t2p5,
    t3,
    t3p5,
    t4,
    t5,
    t6,
};

pub const CodeSpec = struct {
    name: []const u8,
    bits_x2: u8,
    v: u8,
    l: u8,
    ks: u8,
    w_words: u8,
    c256: u32,
    ks_c: u8,
    f_bits: u8,
    is_q2: bool,
    sc: u8,
    delta: u8,
    is_split: bool,

    pub inline fn centre(self: CodeSpec) f64 {
        return @as(f64, @floatFromInt(self.c256)) / 256.0;
    }

    pub inline fn centreF32(self: CodeSpec) f32 {
        return @floatCast(self.centre());
    }
};

pub fn codeSpec(code: CodeType) CodeSpec {
    return switch (code) {
        .t2 => .{
            .name = "t2",
            .bits_x2 = 4,
            .v = 4,
            .l = 32,
            .ks = 8,
            .w_words = 16,
            .c256 = 32347,
            .ks_c = 0,
            .f_bits = 0,
            .is_q2 = false,
            .sc = 0,
            .delta = 0,
            .is_split = false,
        },
        .t2p5 => .{
            .name = "t2p5",
            .bits_x2 = 5,
            .v = 4,
            .l = 32,
            .ks = 10,
            .w_words = 20,
            .c256 = 32347,
            .ks_c = 0,
            .f_bits = 0,
            .is_q2 = false,
            .sc = 0,
            .delta = 0,
            .is_split = false,
        },
        .t3 => .{
            .name = "t3",
            .bits_x2 = 6,
            .v = 4,
            .l = 32,
            .ks = 12,
            .w_words = 24,
            .c256 = 32347,
            .ks_c = 0,
            .f_bits = 0,
            .is_q2 = false,
            .sc = 0,
            .delta = 0,
            .is_split = false,
        },
        .t3p5 => .{
            .name = "t3p5",
            .bits_x2 = 7,
            .v = 4,
            .l = 24,
            .ks = 14,
            .w_words = 28,
            .c256 = 5376,
            .ks_c = 6,
            .f_bits = 2,
            .is_q2 = true,
            .sc = 1,
            .delta = 4,
            .is_split = true,
        },
        .t4 => .{
            .name = "t4",
            .bits_x2 = 8,
            .v = 4,
            .l = 32,
            .ks = 16,
            .w_words = 32,
            .c256 = 7296,
            .ks_c = 8,
            .f_bits = 2,
            .is_q2 = false,
            .sc = 1,
            .delta = 4,
            .is_split = true,
        },
        .t5 => .{
            .name = "t5",
            .bits_x2 = 10,
            .v = 4,
            .l = 32,
            .ks = 20,
            .w_words = 40,
            .c256 = 29312,
            .ks_c = 8,
            .f_bits = 3,
            .is_q2 = false,
            .sc = 4,
            .delta = 7,
            .is_split = true,
        },
        .t6 => .{
            .name = "t6",
            .bits_x2 = 12,
            .v = 4,
            .l = 32,
            .ks = 24,
            .w_words = 48,
            .c256 = 28800,
            .ks_c = 8,
            .f_bits = 4,
            .is_q2 = false,
            .sc = 4,
            .delta = 3,
            .is_split = true,
        },
    };
}

pub fn parseCodeType(name: []const u8) ?CodeType {
    if (std.mem.eql(u8, name, "t2")) return .t2;
    if (std.mem.eql(u8, name, "t2p5")) return .t2p5;
    if (std.mem.eql(u8, name, "t3")) return .t3;
    if (std.mem.eql(u8, name, "t3p5")) return .t3p5;
    if (std.mem.eql(u8, name, "t4")) return .t4;
    if (std.mem.eql(u8, name, "t5")) return .t5;
    if (std.mem.eql(u8, name, "t6")) return .t6;
    return null;
}

/// §5.6: u32 words per `packedrow` row of width `d` (d positive multiple of 32).
pub fn rowWords(d: u64, code: CodeType) u64 {
    const spec = codeSpec(code);
    const nfull = d / 256;
    const rem = d % 256;
    const tail_steps = rem / spec.v;
    const tail_bits = tail_steps * spec.ks;
    const tail_words = (tail_bits + 31) / 32;
    return nfull * spec.w_words + tail_words;
}

// =========================================================================
// §4 / §5 Storage Kinds, Parts, Tensor Records, MetaNames
// =========================================================================

pub const Kind = enum(u8) {
    packed_mat,
    plain8,
    int8row,
    packedrow,
    exact,
    signs,
};

pub fn parseKind(name: []const u8) ?Kind {
    if (std.mem.eql(u8, name, "packed")) return .packed_mat;
    if (std.mem.eql(u8, name, "plain8")) return .plain8;
    if (std.mem.eql(u8, name, "int8row")) return .int8row;
    if (std.mem.eql(u8, name, "packedrow")) return .packedrow;
    if (std.mem.eql(u8, name, "exact")) return .exact;
    if (std.mem.eql(u8, name, "signs")) return .signs;
    return null;
}

pub fn exactDtypeItemBytes(name: []const u8) ?u64 {
    if (std.mem.eql(u8, name, "BOOL") or
        std.mem.eql(u8, name, "U8") or
        std.mem.eql(u8, name, "I8") or
        std.mem.eql(u8, name, "F8_E4M3") or
        std.mem.eql(u8, name, "F8_E5M2")) return 1;
    if (std.mem.eql(u8, name, "U16") or
        std.mem.eql(u8, name, "I16") or
        std.mem.eql(u8, name, "F16") or
        std.mem.eql(u8, name, "BF16")) return 2;
    if (std.mem.eql(u8, name, "U32") or
        std.mem.eql(u8, name, "I32") or
        std.mem.eql(u8, name, "F32")) return 4;
    if (std.mem.eql(u8, name, "U64") or
        std.mem.eql(u8, name, "I64") or
        std.mem.eql(u8, name, "F64")) return 8;
    return null;
}

pub const Part = struct {
    off: u64,
    nbytes: u64,
};

pub const TensorRecord = struct {
    name: []const u8,
    kind: Kind,
    layer: i32,
    role: []const u8,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    rank: u8 = 0,
    code: ?CodeType = null,
    unit: f32 = 0,
    centre: f64 = 0,
    rot_in: u32 = 1,
    rot_out: u32 = 1,
    sign_in: ?[]const u8 = null,
    n_signs: u32 = 0,
    sign_block: u32 = 0,
    dtype: ?[]const u8 = null,
    streams: ?Part = null,
    u8_part: ?Part = null,
    s_row: ?Part = null,
    scale: ?Part = null,
    out_signs: ?Part = null,
    data: ?Part = null,
    bits: ?Part = null,

    pub fn numel(self: *const TensorRecord) u64 {
        var prod: u64 = 1;
        const lim: usize = @min(@as(usize, self.rank), self.shape.len);
        for (0..lim) |i| prod *= self.shape[i];
        return prod;
    }
};

pub const MetaNames = struct {
    embedding: []const u8,
    experts: []const u8,
    head: []const u8,
    layers: []const u8,
};

// =========================================================================
// §2 Folder Discovery & Zero-Copy POSIX mmap Container
// =========================================================================

fn toZPath(buf: *[4096]u8, path: []const u8) Error![:0]const u8 {
    if (path.len == 0 or path.len >= buf.len) return error.NameTooLong;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

fn isRegularFile(path_z: [:0]const u8) bool {
    var st: std.c.Stat = undefined;
    if (std.c.stat(path_z.ptr, &st) != 0) return false;
    return std.c.S.ISREG(st.mode);
}

/// §2: Returns true iff `dir` is an existing directory containing exactly one `*.fitq` regular file.
pub fn hasFitq(dir: []const u8) bool {
    if (builtin.os.tag == .windows or dir.len == 0) return false;
    var dbuf: [4096]u8 = undefined;
    const dir_z = toZPath(&dbuf, dir) catch return false;
    const d = std.c.opendir(dir_z.ptr) orelse return false;
    defer _ = std.c.closedir(d);

    const trimmed = std.mem.trimEnd(u8, dir, "/");
    var count: usize = 0;
    var fbuf: [4096]u8 = undefined;
    while (std.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, file_extension)) continue;
        const full = std.fmt.bufPrintSentinel(&fbuf, "{s}/{s}", .{ trimmed, name }, 0) catch continue;
        if (isRegularFile(full)) {
            count += 1;
            if (count > 1) return false;
        }
    }
    return count == 1;
}

/// §2: Accepts either a `.fitq` file path or a folder containing exactly one `*.fitq` file.
/// Refuses folders with 0 (`error.NotFound`) or >= 2 (`error.AmbiguousFitqFolder`) `.fitq` files.
pub fn findFitqPath(gpa: std.mem.Allocator, path: []const u8) Error![]u8 {
    if (builtin.os.tag == .windows or path.len == 0) return error.InvalidArg;
    var pbuf: [4096]u8 = undefined;
    const path_z = try toZPath(&pbuf, path);
    var st: std.c.Stat = undefined;
    if (std.c.stat(path_z.ptr, &st) != 0) return error.NotFound;

    if (std.c.S.ISREG(st.mode)) {
        return gpa.dupe(u8, path) catch return error.OutOfMemory;
    }
    if (!std.c.S.ISDIR(st.mode)) return error.NotFound;

    const d = std.c.opendir(path_z.ptr) orelse return error.IoError;
    defer _ = std.c.closedir(d);

    const trimmed = std.mem.trimEnd(u8, path, "/");
    var found_name: [4096]u8 = undefined;
    var found_len: usize = 0;
    var count: usize = 0;
    var fbuf: [4096]u8 = undefined;

    while (std.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, file_extension)) continue;
        const full = std.fmt.bufPrintSentinel(&fbuf, "{s}/{s}", .{ trimmed, name }, 0) catch return error.NameTooLong;
        if (isRegularFile(full)) {
            count += 1;
            if (count > 1) return error.AmbiguousFitqFolder;
            if (full.len > found_name.len) return error.NameTooLong;
            @memcpy(found_name[0..full.len], full);
            found_len = full.len;
        }
    }
    if (count == 0) return error.NotFound;
    return gpa.dupe(u8, found_name[0..found_len]) catch return error.OutOfMemory;
}

inline fn alignUp64(v: u64) u64 {
    return (v + (part_align - 1)) & ~(part_align - 1);
}

inline fn isPowerOfTwoU64(x: u64) bool {
    return x >= 1 and (x & (x - 1)) == 0;
}

fn isHex64Lower(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

fn digestToHexLower(digest: [32]u8) [64]u8 {
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[2 * i] = hex[b >> 4];
        out[2 * i + 1] = hex[b & 0x0F];
    }
    return out;
}

fn isValidSourceFileName(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.endsWith(u8, name, file_extension)) return false;
    for (name) |c| {
        const ok = (c >= 'A' and c <= 'Z') or
            (c >= 'a' and c <= 'z') or
            (c >= '0' and c <= '9') or
            c == '_' or c == '.' or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn sha256FileHex(path_z: [:0]const u8) Error![64]u8 {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.BadSourceFile;
    defer _ = std.c.close(fd);
    var h = Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n < 0) return error.IoError;
        if (n == 0) break;
        h.update(buf[0..@intCast(n)]);
    }
    return digestToHexLower(h.finalResult());
}

// =========================================================================
// Stored-Byte JSON Object Member Span Scanner (§4.2.1)
// =========================================================================

const Span = struct {
    start: usize,
    end: usize,
};

fn skipJsonWs(s: []const u8, pos_in: usize) usize {
    var pos = pos_in;
    while (pos < s.len) {
        switch (s[pos]) {
            ' ', '\t', '\n', '\r' => pos += 1,
            else => break,
        }
    }
    return pos;
}

fn skipJsonString(s: []const u8, pos_in: usize) Error!usize {
    if (pos_in >= s.len or s[pos_in] != '"') return error.BadHeaderJson;
    var pos = pos_in + 1;
    while (pos < s.len) {
        const c = s[pos];
        if (c == '"') return pos + 1;
        if (c == '\\') {
            pos += 2;
            if (pos > s.len) return error.BadHeaderJson;
            continue;
        }
        pos += 1;
    }
    return error.BadHeaderJson;
}

fn skipJsonValue(s: []const u8, pos_in: usize) Error!usize {
    const pos = skipJsonWs(s, pos_in);
    if (pos >= s.len) return error.BadHeaderJson;
    switch (s[pos]) {
        '"' => return skipJsonString(s, pos),
        '{' => {
            var i = skipJsonWs(s, pos + 1);
            if (i < s.len and s[i] == '}') return i + 1;
            while (true) {
                i = try skipJsonString(s, i);
                i = skipJsonWs(s, i);
                if (i >= s.len or s[i] != ':') return error.BadHeaderJson;
                i = try skipJsonValue(s, i + 1);
                i = skipJsonWs(s, i);
                if (i >= s.len) return error.BadHeaderJson;
                if (s[i] == '}') return i + 1;
                if (s[i] != ',') return error.BadHeaderJson;
                i = skipJsonWs(s, i + 1);
            }
        },
        '[' => {
            var i = skipJsonWs(s, pos + 1);
            if (i < s.len and s[i] == ']') return i + 1;
            while (true) {
                i = try skipJsonValue(s, i);
                i = skipJsonWs(s, i);
                if (i >= s.len) return error.BadHeaderJson;
                if (s[i] == ']') return i + 1;
                if (s[i] != ',') return error.BadHeaderJson;
                i = skipJsonWs(s, i + 1);
            }
        },
        else => {
            var i = pos;
            while (i < s.len) {
                switch (s[i]) {
                    ',', ']', '}', ' ', '\t', '\n', '\r' => break,
                    else => i += 1,
                }
            }
            if (i == pos) return error.BadHeaderJson;
            return i;
        },
    }
}

/// Finds the stored byte span `[start..end]` of member `target_key` (plain ASCII)
/// inside the JSON object beginning at `obj_start`.
fn findJsonObjectMemberSpan(s: []const u8, obj_start: usize, target_key: []const u8) Error!?Span {
    var i = skipJsonWs(s, obj_start);
    if (i >= s.len or s[i] != '{') return error.BadHeaderJson;
    i = skipJsonWs(s, i + 1);
    if (i < s.len and s[i] == '}') return null;
    while (true) {
        const k_start = i;
        const k_end = try skipJsonString(s, k_start);
        const key_raw = s[k_start + 1 .. k_end - 1];
        i = skipJsonWs(s, k_end);
        if (i >= s.len or s[i] != ':') return error.BadHeaderJson;
        const v_start = skipJsonWs(s, i + 1);
        const v_end = try skipJsonValue(s, v_start);
        if (std.mem.eql(u8, key_raw, target_key)) {
            return .{ .start = v_start, .end = v_end };
        }
        i = skipJsonWs(s, v_end);
        if (i >= s.len) return error.BadHeaderJson;
        if (s[i] == '}') return null;
        if (s[i] != ',') return error.BadHeaderJson;
        i = skipJsonWs(s, i + 1);
    }
}

// =========================================================================
// JSON Field Extraction Helpers
// =========================================================================

fn jsonU64(v: std.json.Value) Error!u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else return error.BadRecord,
        .number_string => |ns| std.fmt.parseInt(u64, ns, 10) catch return error.BadRecord,
        else => return error.BadRecord,
    };
}

fn jsonI32(v: std.json.Value) Error!i32 {
    return switch (v) {
        .integer => |i| std.math.cast(i32, i) orelse return error.BadRecord,
        else => return error.BadRecord,
    };
}

fn jsonRealF64(v: std.json.Value) Error!f64 {
    return switch (v) {
        .float => |f| f,
        else => return error.BadRecord,
    };
}

fn isCommonKey(k: []const u8) bool {
    return std.mem.eql(u8, k, "kind") or
        std.mem.eql(u8, k, "layer") or
        std.mem.eql(u8, k, "role") or
        std.mem.eql(u8, k, "shape") or
        std.mem.eql(u8, k, "parts");
}

fn isAllowedKeyForKind(kind: Kind, k: []const u8) bool {
    if (isCommonKey(k)) return true;
    return switch (kind) {
        .packed_mat => std.mem.eql(u8, k, "code") or
            std.mem.eql(u8, k, "effort") or
            std.mem.eql(u8, k, "unit") or
            std.mem.eql(u8, k, "centre") or
            std.mem.eql(u8, k, "L") or
            std.mem.eql(u8, k, "kS") or
            std.mem.eql(u8, k, "V") or
            std.mem.eql(u8, k, "rot_in") or
            std.mem.eql(u8, k, "rot_out") or
            std.mem.eql(u8, k, "sign_in"),
        .plain8 => std.mem.eql(u8, k, "rot_in") or
            std.mem.eql(u8, k, "rot_out") or
            std.mem.eql(u8, k, "sign_in"),
        .int8row => false,
        .packedrow => std.mem.eql(u8, k, "code") or
            std.mem.eql(u8, k, "effort") or
            std.mem.eql(u8, k, "unit") or
            std.mem.eql(u8, k, "centre") or
            std.mem.eql(u8, k, "L") or
            std.mem.eql(u8, k, "kS") or
            std.mem.eql(u8, k, "V"),
        .exact => std.mem.eql(u8, k, "dtype"),
        .signs => std.mem.eql(u8, k, "n") or
            std.mem.eql(u8, k, "block"),
    };
}

fn sortStringSlicesAsc(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

const NamedPart = struct {
    name: []const u8,
    part: Part,
};

fn sortNamedPartsAsc(_: void, a: NamedPart, b: NamedPart) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

/// Zero-copy mmap'd FITQ v1.0 container.
pub const Container = struct {
    pub const hasFitq = root_mod.hasFitq;
    pub const findFitqPath = root_mod.findFitqPath;

    pub const OpenOptions = struct {
        verify_hashes: bool = false,
    };

    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    mapped: []align(std.heap.page_size_min) u8,
    file_size: usize,
    header_len: u64,
    header_json_len: usize,
    payload_offset: usize,
    snapshot: []const u8,
    names: MetaNames,
    weights_sha256: [64]u8,
    signature: [64]u8,
    records: []TensorRecord,

    /// Opens and validates a FITQ v1.0 file (or folder holding a single `*.fitq` file).
    pub fn open(gpa: std.mem.Allocator, path: []const u8, opts: OpenOptions) Error!Container {
        if (builtin.os.tag == .windows) return error.IoError;

        const file_path = try root_mod.findFitqPath(gpa, path);
        defer gpa.free(file_path);

        var pbuf: [4096]u8 = undefined;
        const file_path_z = try toZPath(&pbuf, file_path);

        const fd = std.c.open(file_path_z.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.IoError;
        if (st.size < 16) return error.BadMagic;
        const file_size = std.math.cast(usize, st.size) orelse return error.Overflow;
        const map_len = std.mem.alignForward(usize, file_size, std.heap.pageSize());

        const mapped = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        ) catch return error.IoError;
        errdefer std.posix.munmap(mapped);

        const file_bytes = mapped[0..file_size];

        // §3.1 Container prefix
        if (!std.mem.eql(u8, file_bytes[0..4], &magic)) return error.BadMagic;
        const cver = std.mem.readInt(u32, file_bytes[4..8], .little);
        if (cver != container_version) return error.BadVersion;
        const hdr_len = std.mem.readInt(u64, file_bytes[8..16], .little);
        const payload_off_u64 = std.math.add(u64, 16, hdr_len) catch return error.Overflow;
        if ((payload_off_u64 & (part_align - 1)) != 0) return error.BadHeaderPadding;
        if (payload_off_u64 > file_size) return error.OutOfBounds;

        const payload_offset: usize = @intCast(payload_off_u64);
        const raw_header = file_bytes[16..payload_offset];
        const json_text = std.mem.trimEnd(u8, raw_header, " ");
        if (json_text.len == 0) return error.BadHeaderJson;
        const min_padded_end = alignUp64(16 + @as(u64, json_text.len));
        if (min_padded_end - 16 != hdr_len) return error.BadHeaderPadding;
        if (!std.unicode.utf8ValidateSlice(json_text)) return error.BadHeaderJson;

        // Parse header JSON with duplicate-key refusal into temporary parse arena.
        var parse_arena = std.heap.ArenaAllocator.init(gpa);
        defer parse_arena.deinit();
        const pa = parse_arena.allocator();

        const root_val = std.json.parseFromSliceLeaky(std.json.Value, pa, json_text, .{
            .duplicate_field_behavior = .@"error",
        }) catch return error.BadHeaderJson;
        if (root_val != .object) return error.BadHeaderJson;
        const root = root_val.object;

        // §4.1 Top-level keys: exact set {format, meta, tensors, version}
        if (root.count() != 4) return error.BadTopLevelKeys;
        const fmt_v = root.get("format") orelse return error.BadTopLevelKeys;
        const ver_v = root.get("version") orelse return error.BadTopLevelKeys;
        const meta_v = root.get("meta") orelse return error.BadTopLevelKeys;
        const tensors_v = root.get("tensors") orelse return error.BadTopLevelKeys;

        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, format_name)) return error.BadMagic;
        if (ver_v != .integer or ver_v.integer != container_version) return error.BadVersion;
        if (meta_v != .object) return error.BadMeta;
        if (tensors_v != .object or tensors_v.object.count() == 0) return error.BadRecord;

        const meta = meta_v.object;
        const tensors = tensors_v.object;

        // §4.2.1 Forbidden keys in 1.0 header
        if (meta.contains("sizes") or meta.contains("stats")) return error.BadMeta;

        // §4.2.1 Integrity keys presence & hex format
        const ts_v = meta.get("tensor_sha256") orelse return error.BadMeta;
        const ws_v = meta.get("weights_sha256") orelse return error.BadMeta;
        const sig_v = meta.get("signature") orelse return error.BadMeta;
        if (ts_v != .object) return error.BadMeta;
        if (ws_v != .string or !isHex64Lower(ws_v.string)) return error.BadHashFormat;
        if (sig_v != .string or !isHex64Lower(sig_v.string)) return error.BadHashFormat;

        const ts_obj = ts_v.object;
        if (ts_obj.count() != tensors.count()) return error.BadMeta;

        var weights_sha256: [64]u8 = undefined;
        @memcpy(&weights_sha256, ws_v.string);
        var signature: [64]u8 = undefined;
        @memcpy(&signature, sig_v.string);

        // §4.2.3 Required meta.names (exact 4 non-empty string keys)
        const names_v = meta.get("names") orelse return error.BadMetaNames;
        if (names_v != .object or names_v.object.count() != 4) return error.BadMetaNames;
        const names_obj = names_v.object;
        const emb_v = names_obj.get("embedding") orelse return error.BadMetaNames;
        const exp_v = names_obj.get("experts") orelse return error.BadMetaNames;
        const head_v = names_obj.get("head") orelse return error.BadMetaNames;
        const layers_v = names_obj.get("layers") orelse return error.BadMetaNames;
        if (emb_v != .string or emb_v.string.len == 0 or
            exp_v != .string or exp_v.string.len == 0 or
            head_v != .string or head_v.string.len == 0 or
            layers_v != .string or layers_v.string.len == 0)
        {
            return error.BadMetaNames;
        }

        const snap_str: []const u8 = blk: {
            if (meta.get("snapshot")) |sv| {
                if (sv == .string) break :blk sv.string;
            }
            break :blk "1.0";
        };

        // Persistent arena owned by Container for strings and records slice.
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const meta_names: MetaNames = .{
            .embedding = aa.dupe(u8, emb_v.string) catch return error.OutOfMemory,
            .experts = aa.dupe(u8, exp_v.string) catch return error.OutOfMemory,
            .head = aa.dupe(u8, head_v.string) catch return error.OutOfMemory,
            .layers = aa.dupe(u8, layers_v.string) catch return error.OutOfMemory,
        };
        const snapshot_owned = aa.dupe(u8, snap_str) catch return error.OutOfMemory;

        // Sort tensor names in Unicode code-point order (= UTF-8 byte order).
        const tensor_count = tensors.count();
        const sorted_names = pa.alloc([]const u8, tensor_count) catch return error.OutOfMemory;
        {
            var it = tensors.iterator();
            var idx: usize = 0;
            while (it.next()) |ent| : (idx += 1) {
                sorted_names[idx] = ent.key_ptr.*;
            }
            std.mem.sort([]const u8, sorted_names, {}, sortStringSlicesAsc);
        }

        // Verify meta.tensor_sha256 has exact same tensor names and valid hex digests.
        for (sorted_names) |tname| {
            const hv = ts_obj.get(tname) orelse return error.BadMeta;
            if (hv != .string or !isHex64Lower(hv.string)) return error.BadHashFormat;
        }

        const records = aa.alloc(TensorRecord, tensor_count) catch return error.OutOfMemory;
        const payload = file_bytes[payload_offset..];
        const payload_len: u64 = payload.len;

        // Validate every record & check §3.3 payload layout in code-point order.
        var layout_end: u64 = 0;
        var layout_first = true;

        for (sorted_names, 0..) |tname, ti| {
            const rec_v = tensors.get(tname).?;
            if (rec_v != .object) return error.BadRecord;
            const rec_obj = rec_v.object;

            // Common keys (§4.3)
            const kind_v = rec_obj.get("kind") orelse return error.BadRecord;
            const layer_v = rec_obj.get("layer") orelse return error.BadRecord;
            const role_v = rec_obj.get("role") orelse return error.BadRecord;
            const shape_v = rec_obj.get("shape") orelse return error.BadRecord;
            const parts_v = rec_obj.get("parts") orelse return error.BadRecord;

            if (kind_v != .string) return error.BadRecord;
            const layer = try jsonI32(layer_v);
            if (role_v != .string) return error.BadRecord;
            if (shape_v != .array) return error.BadRecord;
            if (parts_v != .object) return error.BadRecord;

            const kind = parseKind(kind_v.string) orelse return error.UnknownKind;

            // Reject unexpected keys for this kind
            {
                var kit = rec_obj.iterator();
                while (kit.next()) |kent| {
                    if (!isAllowedKeyForKind(kind, kent.key_ptr.*)) return error.UnknownField;
                }
            }

            // Parse shape array & compute total element count
            const shape_arr = shape_v.array.items;
            var shape_dims: [4]u64 = .{ 0, 0, 0, 0 };
            var elem_prod: u64 = 1;
            for (shape_arr, 0..) |sv, si| {
                const dim = try jsonU64(sv);
                if (si < 4) shape_dims[si] = dim;
                elem_prod = std.math.mul(u64, elem_prod, dim) catch return error.Overflow;
            }
            const rank: u8 = std.math.cast(u8, shape_arr.len) orelse return error.InvalidShape;

            // Parse & sort parts for layout check
            const parts_obj = parts_v.object;
            const named_parts = pa.alloc(NamedPart, parts_obj.count()) catch return error.OutOfMemory;
            {
                var pit = parts_obj.iterator();
                var pi: usize = 0;
                while (pit.next()) |pent| : (pi += 1) {
                    const pv = pent.value_ptr.*;
                    if (pv != .array or pv.array.items.len != 2) return error.BadRecord;
                    const off = try jsonU64(pv.array.items[0]);
                    const nbytes = try jsonU64(pv.array.items[1]);
                    named_parts[pi] = .{ .name = pent.key_ptr.*, .part = .{ .off = off, .nbytes = nbytes } };
                }
                std.mem.sort(NamedPart, named_parts, {}, sortNamedPartsAsc);
            }

            // §3.3 Layout check: order, 64-byte alignment, bounds, zero gap bytes
            for (named_parts) |np| {
                if (np.part.nbytes == 0) return error.InvalidPartLayout;
                const want_off: u64 = if (layout_first) 0 else alignUp64(layout_end);
                layout_first = false;
                if (np.part.off != want_off) return error.InvalidPartLayout;
                const part_end = std.math.add(u64, np.part.off, np.part.nbytes) catch return error.Overflow;
                if (part_end > payload_len) return error.OutOfBounds;
                if (np.part.off > layout_end) {
                    const gap = payload[@intCast(layout_end)..@intCast(np.part.off)];
                    for (gap) |gb| {
                        if (gb != 0) return error.NonZeroGapBytes;
                    }
                }
                layout_end = part_end;
            }

            var tr: TensorRecord = .{
                .name = aa.dupe(u8, tname) catch return error.OutOfMemory,
                .kind = kind,
                .layer = layer,
                .role = aa.dupe(u8, role_v.string) catch return error.OutOfMemory,
                .shape = shape_dims,
                .rank = rank,
            };

            // Kind-specific schema & part-size validation (§5)
            switch (kind) {
                .packed_mat, .plain8 => {
                    if (shape_arr.len != 2) return error.InvalidShape;
                    const n_rows = shape_dims[0];
                    const k_cols = shape_dims[1];
                    if (n_rows < 16 or k_cols < 16 or (n_rows % 16) != 0 or (k_cols % 16) != 0) {
                        return error.InvalidShape;
                    }
                    const rot_in_u64 = try jsonU64(rec_obj.get("rot_in") orelse return error.BadRecord);
                    const rot_out_u64 = try jsonU64(rec_obj.get("rot_out") orelse return error.BadRecord);
                    if (!isPowerOfTwoU64(rot_in_u64) or (k_cols % rot_in_u64) != 0) return error.InvalidRotation;
                    if (!isPowerOfTwoU64(rot_out_u64) or (n_rows % rot_out_u64) != 0) return error.InvalidRotation;
                    tr.rot_in = std.math.cast(u32, rot_in_u64) orelse return error.InvalidRotation;
                    tr.rot_out = std.math.cast(u32, rot_out_u64) orelse return error.InvalidRotation;

                    const sign_in_v = rec_obj.get("sign_in") orelse return error.BadRecord;
                    if (sign_in_v == .null) {
                        if (tr.rot_in != 1) return error.InvalidRotation;
                        tr.sign_in = null;
                    } else if (sign_in_v == .string) {
                        if (tr.rot_in == 1) return error.InvalidRotation;
                        const sname = sign_in_v.string;
                        // Verify referenced signs record exists and matches (n == K, block == rot_in)
                        const srec_v = tensors.get(sname) orelse return error.InvalidRotation;
                        if (srec_v != .object) return error.InvalidRotation;
                        const sk = srec_v.object.get("kind") orelse return error.InvalidRotation;
                        if (sk != .string or !std.mem.eql(u8, sk.string, "signs")) return error.InvalidRotation;
                        const sn = try jsonU64(srec_v.object.get("n") orelse return error.InvalidRotation);
                        const sb = try jsonU64(srec_v.object.get("block") orelse return error.InvalidRotation);
                        if (sn != k_cols or sb != rot_in_u64) return error.InvalidRotation;
                        tr.sign_in = aa.dupe(u8, sname) catch return error.OutOfMemory;
                    } else {
                        return error.BadRecord;
                    }

                    const expect_s_row = std.math.mul(u64, 2, n_rows) catch return error.Overflow;
                    const expect_out_signs: ?u64 = if (tr.rot_out > 1)
                        std.math.mul(u64, 4, (n_rows + 31) / 32) catch return error.Overflow
                    else
                        null;

                    if (kind == .packed_mat) {
                        try parseCodeFields(rec_obj, &tr);
                        const spec = codeSpec(tr.code.?);
                        const tiles = std.math.mul(u64, n_rows / 16, k_cols / 16) catch return error.Overflow;
                        const expect_streams = std.math.mul(u64, tiles, @as(u64, spec.w_words) * 4) catch return error.Overflow;
                        const want_count: usize = if (expect_out_signs != null) 3 else 2;
                        if (named_parts.len != want_count) return error.UnknownPart;
                        for (named_parts) |np| {
                            if (std.mem.eql(u8, np.name, "streams")) {
                                if (np.part.nbytes != expect_streams) return error.InvalidPartLayout;
                                tr.streams = np.part;
                            } else if (std.mem.eql(u8, np.name, "s_row")) {
                                if (np.part.nbytes != expect_s_row) return error.InvalidPartLayout;
                                tr.s_row = np.part;
                            } else if (std.mem.eql(u8, np.name, "out_signs")) {
                                const exp_os = expect_out_signs orelse return error.UnknownPart;
                                if (np.part.nbytes != exp_os) return error.InvalidPartLayout;
                                tr.out_signs = np.part;
                            } else {
                                return error.UnknownPart;
                            }
                        }
                        if (tr.streams == null or tr.s_row == null or (expect_out_signs != null and tr.out_signs == null)) {
                            return error.InvalidPartLayout;
                        }
                    } else {
                        const expect_u8 = std.math.mul(u64, n_rows, k_cols) catch return error.Overflow;
                        const want_count: usize = if (expect_out_signs != null) 3 else 2;
                        if (named_parts.len != want_count) return error.UnknownPart;
                        for (named_parts) |np| {
                            if (std.mem.eql(u8, np.name, "u8")) {
                                if (np.part.nbytes != expect_u8) return error.InvalidPartLayout;
                                tr.u8_part = np.part;
                            } else if (std.mem.eql(u8, np.name, "s_row")) {
                                if (np.part.nbytes != expect_s_row) return error.InvalidPartLayout;
                                tr.s_row = np.part;
                            } else if (std.mem.eql(u8, np.name, "out_signs")) {
                                const exp_os = expect_out_signs orelse return error.UnknownPart;
                                if (np.part.nbytes != exp_os) return error.InvalidPartLayout;
                                tr.out_signs = np.part;
                            } else {
                                return error.UnknownPart;
                            }
                        }
                        if (tr.u8_part == null or tr.s_row == null or (expect_out_signs != null and tr.out_signs == null)) {
                            return error.InvalidPartLayout;
                        }
                    }
                },
                .int8row => {
                    if (shape_arr.len != 2 or shape_dims[0] < 1 or shape_dims[1] < 1) return error.InvalidShape;
                    const r_rows = shape_dims[0];
                    const d_cols = shape_dims[1];
                    const expect_scale = std.math.mul(u64, 2, r_rows) catch return error.Overflow;
                    const expect_u8 = std.math.mul(u64, r_rows, d_cols) catch return error.Overflow;
                    if (named_parts.len != 2) return error.UnknownPart;
                    for (named_parts) |np| {
                        if (std.mem.eql(u8, np.name, "scale")) {
                            if (np.part.nbytes != expect_scale) return error.InvalidPartLayout;
                            tr.scale = np.part;
                        } else if (std.mem.eql(u8, np.name, "u8")) {
                            if (np.part.nbytes != expect_u8) return error.InvalidPartLayout;
                            tr.u8_part = np.part;
                        } else {
                            return error.UnknownPart;
                        }
                    }
                    if (tr.scale == null or tr.u8_part == null) return error.InvalidPartLayout;
                },
                .packedrow => {
                    if (shape_arr.len != 2 or shape_dims[0] < 1 or shape_dims[1] < 1 or (shape_dims[1] % 32) != 0) {
                        return error.InvalidShape;
                    }
                    try parseCodeFields(rec_obj, &tr);
                    const r_rows = shape_dims[0];
                    const d_cols = shape_dims[1];
                    const rw = rowWords(d_cols, tr.code.?);
                    const expect_scale = std.math.mul(u64, 2, r_rows) catch return error.Overflow;
                    const expect_streams = std.math.mul(u64, std.math.mul(u64, 4, r_rows) catch return error.Overflow, rw) catch return error.Overflow;
                    if (named_parts.len != 2) return error.UnknownPart;
                    for (named_parts) |np| {
                        if (std.mem.eql(u8, np.name, "scale")) {
                            if (np.part.nbytes != expect_scale) return error.InvalidPartLayout;
                            tr.scale = np.part;
                        } else if (std.mem.eql(u8, np.name, "streams")) {
                            if (np.part.nbytes != expect_streams) return error.InvalidPartLayout;
                            tr.streams = np.part;
                        } else {
                            return error.UnknownPart;
                        }
                    }
                    if (tr.scale == null or tr.streams == null) return error.InvalidPartLayout;
                },
                .exact => {
                    if (elem_prod < 1) return error.InvalidShape;
                    const dt_v = rec_obj.get("dtype") orelse return error.BadRecord;
                    if (dt_v != .string) return error.UnknownDtype;
                    const item_sz = exactDtypeItemBytes(dt_v.string) orelse return error.UnknownDtype;
                    tr.dtype = aa.dupe(u8, dt_v.string) catch return error.OutOfMemory;
                    const expect_data = std.math.mul(u64, elem_prod, item_sz) catch return error.Overflow;
                    if (named_parts.len != 1 or !std.mem.eql(u8, named_parts[0].name, "data")) return error.UnknownPart;
                    if (named_parts[0].part.nbytes != expect_data) return error.InvalidPartLayout;
                    tr.data = named_parts[0].part;
                },
                .signs => {
                    const n_u64 = try jsonU64(rec_obj.get("n") orelse return error.BadRecord);
                    const blk_u64 = try jsonU64(rec_obj.get("block") orelse return error.BadRecord);
                    if (shape_arr.len != 1 or n_u64 < 1 or n_u64 != shape_dims[0]) return error.InvalidShape;
                    if (!isPowerOfTwoU64(blk_u64) or (n_u64 % blk_u64) != 0) return error.InvalidRotation;
                    tr.n_signs = std.math.cast(u32, n_u64) orelse return error.InvalidShape;
                    tr.sign_block = std.math.cast(u32, blk_u64) orelse return error.InvalidRotation;
                    const expect_bits = std.math.mul(u64, 4, (n_u64 + 31) / 32) catch return error.Overflow;
                    if (named_parts.len != 1 or !std.mem.eql(u8, named_parts[0].name, "bits")) return error.UnknownPart;
                    if (named_parts[0].part.nbytes != expect_bits) return error.InvalidPartLayout;
                    tr.bits = named_parts[0].part;
                },
            }

            records[ti] = tr;
        }

        // §3.3 No trailing bytes after the last part
        if (payload_len != layout_end) return error.TrailingBytes;

        // Validate meta.source_files schema (and file hashes if opts.verify_hashes)
        if (meta.get("source_files")) |sf_v| {
            if (sf_v != .null) {
                if (sf_v != .object) return error.BadSourceFile;
                const folder = std.fs.path.dirname(file_path) orelse ".";
                var sit = sf_v.object.iterator();
                while (sit.next()) |sent| {
                    const fn_name = sent.key_ptr.*;
                    if (!isValidSourceFileName(fn_name)) return error.BadSourceFile;
                    const ent_v = sent.value_ptr.*;
                    if (ent_v != .object or ent_v.object.count() != 2) return error.BadSourceFile;
                    const b_v = ent_v.object.get("bytes") orelse return error.BadSourceFile;
                    const h_v = ent_v.object.get("sha256") orelse return error.BadSourceFile;
                    const exp_bytes = try jsonU64(b_v);
                    if (h_v != .string or !isHex64Lower(h_v.string)) return error.BadSourceFile;

                    if (opts.verify_hashes) {
                        var sbuf: [4096]u8 = undefined;
                        const spath = std.fmt.bufPrintSentinel(&sbuf, "{s}/{s}", .{ folder, fn_name }, 0) catch return error.NameTooLong;
                        var sst: std.c.Stat = undefined;
                        if (std.c.stat(spath.ptr, &sst) != 0 or !std.c.S.ISREG(sst.mode)) return error.BadSourceFile;
                        if (sst.size < 0 or @as(u64, @intCast(sst.size)) != exp_bytes) return error.BadSourceFile;
                        const got_hex = try sha256FileHex(spath);
                        if (!std.mem.eql(u8, &got_hex, h_v.string)) return error.BadSourceFile;
                    }
                }
            }
        }

        var container: Container = .{
            .gpa = gpa,
            .arena = arena,
            .mapped = mapped,
            .file_size = file_size,
            .header_len = hdr_len,
            .header_json_len = json_text.len,
            .payload_offset = payload_offset,
            .snapshot = snapshot_owned,
            .names = meta_names,
            .weights_sha256 = weights_sha256,
            .signature = signature,
            .records = records,
        };

        // §11.1 Value checks (row scales, unused sign bits, packedrow tail pad bits, BOOL bytes)
        try container.verifyValues();

        // §4.2.1 Cryptographic verification when requested
        if (opts.verify_hashes) {
            try container.verifyIntegrity(json_text, ts_obj);
        }

        return container;
    }

    fn parseCodeFields(rec_obj: std.json.ObjectMap, tr: *TensorRecord) Error!void {
        const code_v = rec_obj.get("code") orelse return error.BadRecord;
        if (code_v != .string) return error.UnknownCodeType;
        const code = parseCodeType(code_v.string) orelse return error.UnknownCodeType;
        const spec = codeSpec(code);

        const effort_v = rec_obj.get("effort") orelse return error.BadRecord;
        if (effort_v != .string) return error.BadRecord;

        const l_val = try jsonU64(rec_obj.get("L") orelse return error.BadRecord);
        const ks_val = try jsonU64(rec_obj.get("kS") orelse return error.BadRecord);
        const v_val = try jsonU64(rec_obj.get("V") orelse return error.BadRecord);
        if (l_val != spec.l or ks_val != spec.ks or v_val != spec.v) return error.BadRecord;

        const centre_val = try jsonRealF64(rec_obj.get("centre") orelse return error.BadRecord);
        if (centre_val != spec.centre()) return error.InvalidCentre;

        const unit_val = try jsonRealF64(rec_obj.get("unit") orelse return error.BadRecord);
        if (!std.math.isFinite(unit_val) or !(unit_val > 0.0)) return error.InvalidUnit;
        const unit_f32: f32 = @floatCast(unit_val);
        if (@as(f64, unit_f32) != unit_val) return error.InvalidUnit;

        tr.code = code;
        tr.centre = centre_val;
        tr.unit = unit_f32;
    }

    fn verifyValues(self: *const Container) Error!void {
        for (self.records) |*rec| {
            // s_row / scale: finite and non-zero fp16
            if (rec.s_row) |p| try checkF16Scales(self.partSlice(p));
            if (rec.scale) |p| try checkF16Scales(self.partSlice(p));

            // out_signs / bits: unused high bits of last u32 must be zero
            if (rec.out_signs) |p| try checkUnusedSignBits(self.partSlice(p), rec.shape[0]);
            if (rec.bits) |p| try checkUnusedSignBits(self.partSlice(p), rec.shape[0]);

            // packedrow tail piece pad bits must be zero
            if (rec.kind == .packedrow) {
                const code = rec.code.?;
                const spec = codeSpec(code);
                const r_rows: usize = @intCast(rec.shape[0]);
                const d_cols: u64 = rec.shape[1];
                const nfull: usize = @intCast(d_cols / 256);
                const rem: usize = @intCast(d_cols % 256);
                if (rem > 0) {
                    const stride: usize = @intCast(rowWords(d_cols, code));
                    const tail_off_words = nfull * spec.w_words;
                    const tail_words = stride - tail_off_words;
                    const bytes = self.partSlice(rec.streams.?);
                    const words: []align(1) const u32 = std.mem.bytesAsSlice(u32, bytes);
                    for (0..r_rows) |row| {
                        const tail = words[row * stride + tail_off_words ..][0..tail_words];
                        if (!checkRingPadBits(tail, rem, code)) return error.NonZeroPadBits;
                    }
                }
            }

            // exact BOOL: only 0 or 1
            if (rec.kind == .exact) {
                if (rec.dtype) |dt| {
                    if (std.mem.eql(u8, dt, "BOOL")) {
                        for (self.partSlice(rec.data.?)) |b| {
                            if (b > 1) return error.InvalidBoolValue;
                        }
                    }
                }
            }
        }
    }

    fn verifyIntegrity(self: *const Container, json_text: []const u8, ts_obj: std.json.ObjectMap) Error!void {
        const meta_span = (try findJsonObjectMemberSpan(json_text, 0, "meta")) orelse return error.BadMeta;
        const tensors_span = (try findJsonObjectMemberSpan(json_text, 0, "tensors")) orelse return error.BadRecord;
        const ts_span = (try findJsonObjectMemberSpan(json_text, meta_span.start, "tensor_sha256")) orelse return error.BadMeta;
        const sig_span = (try findJsonObjectMemberSpan(json_text, meta_span.start, "signature")) orelse return error.BadMeta;

        // Verify signature span is `"<64 lowercase hex>"`
        if (sig_span.end - sig_span.start != 66 or
            json_text[sig_span.start] != '"' or
            json_text[sig_span.end - 1] != '"' or
            !isHex64Lower(json_text[sig_span.start + 1 .. sig_span.end - 1]))
        {
            return error.BadHashFormat;
        }

        // §4.2.1 signature: sha256 of json_text with the 64 hex digits replaced by '0' * 64
        {
            const zeros64: [64]u8 = @splat('0');
            var h = Sha256.init(.{});
            h.update(json_text[0 .. sig_span.start + 1]);
            h.update(&zeros64);
            h.update(json_text[sig_span.end - 1 ..]);
            const got = digestToHexLower(h.finalResult());
            if (!std.mem.eql(u8, &got, &self.signature)) return error.BadSignature;
        }

        // §4.2.1 weights_sha256: sha256('{"tensor_sha256":' + T + ',"tensors":' + R + '}')
        {
            var h = Sha256.init(.{});
            h.update("{\"tensor_sha256\":");
            h.update(json_text[ts_span.start..ts_span.end]);
            h.update(",\"tensors\":");
            h.update(json_text[tensors_span.start..tensors_span.end]);
            h.update("}");
            const got = digestToHexLower(h.finalResult());
            if (!std.mem.eql(u8, &got, &self.weights_sha256)) return error.BadWeightsSha256;
        }

        // §4.2.1 per-tensor tensor_sha256 over parts in code-point order of part names
        for (self.records) |*rec| {
            var h = Sha256.init(.{});
            // Part names in alphabetical (code-point) order across all 6 kinds:
            // "bits", "data", "out_signs", "s_row", "scale", "streams", "u8"
            if (rec.bits) |p| h.update(self.partSlice(p));
            if (rec.data) |p| h.update(self.partSlice(p));
            if (rec.out_signs) |p| h.update(self.partSlice(p));
            if (rec.s_row) |p| h.update(self.partSlice(p));
            if (rec.scale) |p| h.update(self.partSlice(p));
            if (rec.streams) |p| h.update(self.partSlice(p));
            if (rec.u8_part) |p| h.update(self.partSlice(p));

            const got = digestToHexLower(h.finalResult());
            const want = ts_obj.get(rec.name).?.string;
            if (!std.mem.eql(u8, &got, want)) return error.BadTensorSha256;
        }
    }

    pub fn deinit(self: *Container) void {
        if (builtin.os.tag != .windows and self.mapped.len > 0) {
            std.posix.munmap(self.mapped);
        }
        self.arena.deinit();
    }

    /// Entire page-aligned mmap region (length = page-aligned `file_size`), suitable for
    /// Metal `device.bufferNoCopy` where tensor parts sit at byte offset `self.payload_offset + part.off`.
    pub fn mappedBytes(self: *const Container) []align(std.heap.page_size_min) const u8 {
        return self.mapped;
    }

    /// Exact file contents `[0..file_size]`.
    pub fn fileBytes(self: *const Container) []const u8 {
        return self.mapped[0..self.file_size];
    }

    /// Payload bytes starting at `payload_offset = 16 + H`.
    pub fn payloadBytes(self: *const Container) []const u8 {
        return self.mapped[self.payload_offset..self.file_size];
    }

    /// Raw header JSON text (without trailing 0x20 padding).
    pub fn headerJson(self: *const Container) []const u8 {
        return self.mapped[16 .. 16 + self.header_json_len];
    }

    /// Zero-copy slice into the payload for a validated `Part`.
    pub fn partSlice(self: *const Container, p: Part) []const u8 {
        const start = self.payload_offset + @as(usize, @intCast(p.off));
        const len: usize = @intCast(p.nbytes);
        return self.mapped[start .. start + len];
    }

    /// O(log N) binary search lookup by exact tensor name.
    pub fn findTensor(self: *const Container, name: []const u8) ?*const TensorRecord {
        var lo: usize = 0;
        var hi: usize = self.records.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, name, self.records[mid].name)) {
                .eq => return &self.records[mid],
                .lt => hi = mid,
                .gt => lo = mid + 1,
            }
        }
        return null;
    }

    /// Decode a `packed` matrix record's quantized u8 codes `[N, K]` in row-major matrix order.
    pub fn decodePackedMatrixQ(self: *const Container, rec: *const TensorRecord, q_out: []u8) Error!void {
        if (rec.kind != .packed_mat) return error.InvalidArg;
        const n_rows: usize = @intCast(rec.shape[0]);
        const k_cols: usize = @intCast(rec.shape[1]);
        if (q_out.len < n_rows * k_cols) return error.InvalidArg;
        const code = rec.code.?;
        const spec = codeSpec(code);
        const words = std.mem.bytesAsSlice(u32, self.partSlice(rec.streams.?));
        const tiles_r = n_rows / 16;
        const tiles_c = k_cols / 16;

        var tile_q: [256]u8 = undefined;
        for (0..tiles_r) |ti| {
            for (0..tiles_c) |tj| {
                const tile_idx = ti * tiles_c + tj;
                const tw = words[tile_idx * spec.w_words ..][0..spec.w_words];
                try decodeTile(tw, code, &tile_q);
                for (0..16) |lr| {
                    const dst_off = (ti * 16 + lr) * k_cols + tj * 16;
                    @memcpy(q_out[dst_off .. dst_off + 16], tile_q[lr * 16 ..][0..16]);
                }
            }
        }
    }

    /// Decode a `packed` matrix record into rotated-basis fp32 weights `[N, K]` row-major.
    pub fn decodePackedMatrixRotatedF32(self: *const Container, rec: *const TensorRecord, wt_out: []f32) Error!void {
        if (rec.kind != .packed_mat) return error.InvalidArg;
        const n_rows: usize = @intCast(rec.shape[0]);
        const k_cols: usize = @intCast(rec.shape[1]);
        if (wt_out.len < n_rows * k_cols) return error.InvalidArg;
        const code = rec.code.?;
        const spec = codeSpec(code);
        const words = std.mem.bytesAsSlice(u32, self.partSlice(rec.streams.?));
        const s_row = std.mem.bytesAsSlice(u16, self.partSlice(rec.s_row.?));
        const tiles_r = n_rows / 16;
        const tiles_c = k_cols / 16;

        var tile_q: [256]u8 = undefined;
        for (0..tiles_r) |ti| {
            for (0..tiles_c) |tj| {
                const tile_idx = ti * tiles_c + tj;
                const tw = words[tile_idx * spec.w_words ..][0..spec.w_words];
                try decodeTile(tw, code, &tile_q);
                for (0..16) |lr| {
                    const row = ti * 16 + lr;
                    const sr_bits = std.mem.littleToNative(u16, s_row[row]);
                    const dst_off = row * k_cols + tj * 16;
                    for (0..16) |lc| {
                        wt_out[dst_off + lc] = qToWeightF32(tile_q[lr * 16 + lc], code, rec.unit, sr_bits);
                    }
                }
            }
        }
    }

    /// Decode a `plain8` matrix record into rotated-basis fp32 weights `[N, K]` row-major.
    pub fn decodePlain8MatrixRotatedF32(self: *const Container, rec: *const TensorRecord, wt_out: []f32) Error!void {
        if (rec.kind != .plain8) return error.InvalidArg;
        const n_rows: usize = @intCast(rec.shape[0]);
        const k_cols: usize = @intCast(rec.shape[1]);
        if (wt_out.len < n_rows * k_cols) return error.InvalidArg;
        const u8_data = self.partSlice(rec.u8_part.?);
        const s_row = std.mem.bytesAsSlice(u16, self.partSlice(rec.s_row.?));
        for (0..n_rows) |r| {
            const sr = f16BitsToF32(std.mem.littleToNative(u16, s_row[r]));
            const base = r * k_cols;
            for (0..k_cols) |c| {
                wt_out[base + c] = sr * (@as(f32, @floatFromInt(u8_data[base + c])) - 128.0);
            }
        }
    }

    /// Decode a `packedrow` row `r` into quantized u8 codes `[d]`.
    pub fn decodePackedRowQ(self: *const Container, rec: *const TensorRecord, row: usize, q_out: []u8) Error!void {
        if (rec.kind != .packedrow) return error.InvalidArg;
        const r_rows: usize = @intCast(rec.shape[0]);
        const d_cols: usize = @intCast(rec.shape[1]);
        if (row >= r_rows or q_out.len < d_cols) return error.InvalidArg;
        const code = rec.code.?;
        const spec = codeSpec(code);
        const stride: usize = @intCast(rowWords(d_cols, code));
        const words = std.mem.bytesAsSlice(u32, self.partSlice(rec.streams.?));
        const row_w = words[row * stride ..][0..stride];

        const nfull = d_cols / 256;
        const rem = d_cols % 256;
        for (0..nfull) |p| {
            try decodeRing(row_w[p * spec.w_words ..][0..spec.w_words], 256, code, q_out[p * 256 ..][0..256]);
        }
        if (rem > 0) {
            try decodeRing(row_w[nfull * spec.w_words ..], rem, code, q_out[nfull * 256 ..][0..rem]);
        }
    }

    /// Decode a `packedrow` row `r` into fp32 values `[d]`.
    pub fn decodePackedRowF32(self: *const Container, rec: *const TensorRecord, row: usize, out: []f32) Error!void {
        if (rec.kind != .packedrow) return error.InvalidArg;
        const r_rows: usize = @intCast(rec.shape[0]);
        const d_cols: usize = @intCast(rec.shape[1]);
        if (row >= r_rows or out.len < d_cols) return error.InvalidArg;
        const code = rec.code.?;
        const spec = codeSpec(code);
        const stride: usize = @intCast(rowWords(d_cols, code));
        const words = std.mem.bytesAsSlice(u32, self.partSlice(rec.streams.?));
        const scales = std.mem.bytesAsSlice(u16, self.partSlice(rec.scale.?));
        const sr_bits = std.mem.littleToNative(u16, scales[row]);
        const row_w = words[row * stride ..][0..stride];

        const nfull = d_cols / 256;
        const rem = d_cols % 256;
        var q_buf: [256]u8 = undefined;
        for (0..nfull) |p| {
            try decodeRing(row_w[p * spec.w_words ..][0..spec.w_words], 256, code, &q_buf);
            for (0..256) |i| {
                out[p * 256 + i] = qToWeightF32(q_buf[i], code, rec.unit, sr_bits);
            }
        }
        if (rem > 0) {
            try decodeRing(row_w[nfull * spec.w_words ..], rem, code, q_buf[0..rem]);
            for (0..rem) |i| {
                out[nfull * 256 + i] = qToWeightF32(q_buf[i], code, rec.unit, sr_bits);
            }
        }
    }

    /// Decode an `int8row` row `r` into fp32 values `[d]`.
    pub fn decodeInt8RowF32(self: *const Container, rec: *const TensorRecord, row: usize, out: []f32) Error!void {
        if (rec.kind != .int8row) return error.InvalidArg;
        const r_rows: usize = @intCast(rec.shape[0]);
        const d_cols: usize = @intCast(rec.shape[1]);
        if (row >= r_rows or out.len < d_cols) return error.InvalidArg;
        const scales = std.mem.bytesAsSlice(u16, self.partSlice(rec.scale.?));
        const sc = f16BitsToF32(std.mem.littleToNative(u16, scales[row]));
        const u8_data = self.partSlice(rec.u8_part.?)[row * d_cols ..][0..d_cols];
        for (0..d_cols) |c| {
            out[c] = sc * (@as(f32, @floatFromInt(u8_data[c])) - 128.0);
        }
    }

    /// Decode a `signs` record into `n` bytes (0 = +1, 1 = -1).
    pub fn decodeSignBits(self: *const Container, rec: *const TensorRecord, out: []u8) Error!void {
        if (rec.kind != .signs) return error.InvalidArg;
        const n: usize = rec.n_signs;
        if (out.len < n) return error.InvalidArg;
        const words = std.mem.bytesAsSlice(u32, self.partSlice(rec.bits.?));
        for (0..n) |i| {
            const w = std.mem.littleToNative(u32, words[i >> 5]);
            out[i] = @intCast((w >> @as(u5, @intCast(i & 31))) & 1);
        }
    }

    /// Decode an `exact` tensor record into fp32 elements (RNE conversion per §5.4).
    pub fn decodeExactF32(self: *const Container, rec: *const TensorRecord, out: []f32) Error!void {
        if (rec.kind != .exact) return error.InvalidArg;
        const dt = rec.dtype orelse return error.UnknownDtype;
        const item_sz = exactDtypeItemBytes(dt) orelse return error.UnknownDtype;
        const raw = self.partSlice(rec.data.?);
        const count = raw.len / @as(usize, @intCast(item_sz));
        if (out.len < count) return error.InvalidArg;

        if (std.mem.eql(u8, dt, "BOOL") or std.mem.eql(u8, dt, "U8")) {
            for (0..count) |i| out[i] = @floatFromInt(raw[i]);
        } else if (std.mem.eql(u8, dt, "I8")) {
            for (0..count) |i| out[i] = @floatFromInt(@as(i8, @bitCast(raw[i])));
        } else if (std.mem.eql(u8, dt, "F8_E4M3")) {
            for (0..count) |i| out[i] = f8E4M3ToF32(raw[i]);
        } else if (std.mem.eql(u8, dt, "F8_E5M2")) {
            for (0..count) |i| out[i] = f8E5M2ToF32(raw[i]);
        } else if (std.mem.eql(u8, dt, "U16")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        } else if (std.mem.eql(u8, dt, "I16")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(i16, raw[2 * i ..][0..2], .little));
        } else if (std.mem.eql(u8, dt, "F16")) {
            for (0..count) |i| out[i] = f16BitsToF32(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        } else if (std.mem.eql(u8, dt, "BF16")) {
            for (0..count) |i| out[i] = bf16ToF32(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        } else if (std.mem.eql(u8, dt, "U32")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(u32, raw[4 * i ..][0..4], .little));
        } else if (std.mem.eql(u8, dt, "I32")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(i32, raw[4 * i ..][0..4], .little));
        } else if (std.mem.eql(u8, dt, "F32")) {
            for (0..count) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little));
        } else if (std.mem.eql(u8, dt, "U64")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(u64, raw[8 * i ..][0..8], .little));
        } else if (std.mem.eql(u8, dt, "I64")) {
            for (0..count) |i| out[i] = @floatFromInt(std.mem.readInt(i64, raw[8 * i ..][0..8], .little));
        } else if (std.mem.eql(u8, dt, "F64")) {
            for (0..count) |i| out[i] = @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, raw[8 * i ..][0..8], .little))));
        } else {
            return error.UnknownDtype;
        }
    }
};

fn checkF16Scales(bytes: []const u8) Error!void {
    const words = std.mem.bytesAsSlice(u16, bytes);
    for (words) |raw| {
        const b = std.mem.littleToNative(u16, raw);
        if ((b & 0x7C00) == 0x7C00) return error.InvalidRowScale;
        if ((b & 0x7FFF) == 0) return error.InvalidRowScale;
    }
}

fn checkUnusedSignBits(bytes: []const u8, n: u64) Error!void {
    const rem: u64 = n & 31;
    if (rem == 0) return;
    if (bytes.len < 4) return error.InvalidPartLayout;
    const last_u32 = std.mem.readInt(u32, bytes[bytes.len - 4 ..][0..4], .little);
    if ((last_u32 >> @as(u5, @intCast(rem))) != 0) return error.NonZeroUnusedSignBits;
}

// =========================================================================
// §6 Exact CPU Trellis Decoder
// =========================================================================

const syav_k: [4]u32 = .{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
const fitq_k0: [4]u32 = .{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const fitq_k1: [4]u32 = .{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

inline fn readWordLE(words: []align(1) const u32, idx: usize) u32 {
    return std.mem.littleToNative(u32, words[idx]);
}

/// §6.6 `stream_bit`: bit `31 - (x mod 32)` of word `x / 32`, circular modulo `b_bits`.
inline fn streamBit(words: []align(1) const u32, b_bits: i64, x_in: i64) u32 {
    const x: usize = @intCast(@mod(x_in, b_bits));
    const w = readWordLE(words, x >> 5);
    const shift: u5 = @intCast(31 - (x & 31));
    return (w >> shift) & 1;
}

/// §6.6 `window`: L-bit MSB-first state window ending before stream bit `e`.
inline fn stateWindow(words: []align(1) const u32, b_bits: i64, e: i64, l_bits: u8) u32 {
    var s: u32 = 0;
    const l_i64: i64 = l_bits;
    var i: i64 = 0;
    while (i < l_i64) : (i += 1) {
        s = (s << 1) | streamBit(words, b_bits, e - l_i64 + i);
    }
    return s;
}

/// §6.2: unified low-bit SyAv family (`t2`, `t2p5`, `t3`).
inline fn wordSyav(x: u32, step: usize) u32 {
    const r1 = x *% syav_k[step & 3];
    return ((r1 & 0x87878787) *% 0x11) +% r1;
}

/// §6.3: split-trellis Q2 coarse kernel (`t3p5`).
inline fn coarseQ2(x: u32, step: usize) u32 {
    const a = x *% fitq_k0[step & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
}

/// §6.3: split-trellis Q3 coarse kernel (`t4`, `t5`, `t6`).
inline fn coarseQ3(x: u32, step: usize) u32 {
    const a = x *% fitq_k0[step & 3];
    const b = x *% fitq_k1[step & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F);
}

/// §6.3: planar fine sub-stream extraction.
inline fn fineWord(wf: []align(1) const u32, step: usize, f_bits: u8) u32 {
    switch (f_bits) {
        2 => {
            const u = readWordLE(wf, step >> 2);
            const sh: u5 = @intCast(2 * (step & 3));
            return (u >> sh) & 0x03030303;
        },
        3 => {
            const g = step >> 3;
            const s = step & 7;
            return switch (s) {
                0 => readWordLE(wf, 3 * g + 0) & 0x07070707,
                1 => (readWordLE(wf, 3 * g + 0) >> 3) & 0x07070707,
                2 => readWordLE(wf, 3 * g + 1) & 0x07070707,
                3 => (readWordLE(wf, 3 * g + 1) >> 3) & 0x07070707,
                4 => readWordLE(wf, 3 * g + 2) & 0x07070707,
                5 => (readWordLE(wf, 3 * g + 2) >> 3) & 0x07070707,
                6 => ((readWordLE(wf, 3 * g + 0) >> 6) & 0x03030303) | ((readWordLE(wf, 3 * g + 1) >> 4) & 0x04040404),
                7 => ((readWordLE(wf, 3 * g + 1) >> 7) & 0x01010101) | ((readWordLE(wf, 3 * g + 2) >> 5) & 0x06060606),
                else => unreachable,
            };
        },
        4 => {
            const u = readWordLE(wf, step >> 1);
            return if ((step & 1) != 0) ((u >> 4) & 0x0F0F0F0F) else (u & 0x0F0F0F0F);
        },
        else => return 0,
    }
}

/// §5.6 / §6.3 / §6.6: Returns true iff `nvals` is a positive multiple of 32,
/// `words.len` matches the ring's word count, and all pad bits are zero.
pub fn checkRingPadBits(words: []align(1) const u32, nvals: usize, code: CodeType) bool {
    if (nvals == 0 or (nvals & 31) != 0) return false;
    const spec = codeSpec(code);
    const n_steps = nvals / spec.v;
    const total_bits = n_steps * spec.ks;
    const nw = (total_bits + 31) / 32;
    if (words.len < nw) return false;

    if (spec.is_split) {
        const b_c = n_steps * spec.ks_c;
        const w_c = (b_c + 31) / 32;
        const cpad = 32 * w_c - b_c;
        if (cpad != 0) {
            const mask: u32 = (@as(u32, 1) << @as(u5, @intCast(cpad))) - 1;
            if ((readWordLE(words, w_c - 1) & mask) != 0) return false;
        }
        return true;
    }

    const pad = 32 * nw - total_bits;
    if (pad != 0) {
        const mask: u32 = (@as(u32, 1) << @as(u5, @intCast(pad))) - 1;
        if ((readWordLE(words, nw - 1) & mask) != 0) return false;
    }
    return true;
}

/// §6.1–§6.6: Decode one circular or split-trellis ring of `nvals` values (`nvals = 32*m`).
/// Rejects invalid lengths and non-zero pad bits (`error.NonZeroPadBits`).
pub fn decodeRing(words: []align(1) const u32, nvals: usize, code: CodeType, q_out: []u8) Error!void {
    if (nvals == 0 or (nvals & 31) != 0 or q_out.len < nvals) return error.InvalidArg;
    const spec = codeSpec(code);
    const n_steps = nvals / spec.v;
    const total_bits = n_steps * spec.ks;
    const nw = (total_bits + 31) / 32;
    if (words.len < nw) return error.InvalidArg;
    if (!checkRingPadBits(words[0..nw], nvals, code)) return error.NonZeroPadBits;

    if (spec.is_split) {
        const b_c: usize = n_steps * spec.ks_c;
        const w_c: usize = (b_c + 31) / 32;
        const wf = words[w_c..nw];
        const b_c_i64: i64 = @intCast(b_c);
        const ks_c_i64: i64 = spec.ks_c;
        const sc_u32: u32 = spec.sc;
        const delta_u32: u32 = spec.delta;
        for (0..n_steps) |t| {
            const x = stateWindow(words[0..w_c], b_c_i64, @as(i64, @intCast(t + 1)) * ks_c_i64, spec.l);
            const cv = if (spec.is_q2) coarseQ2(x, t) else coarseQ3(x, t);
            const fv = fineWord(wf, t, spec.f_bits);
            const r = sc_u32 *% cv +% delta_u32 *% fv;
            q_out[4 * t + 0] = @truncate(r);
            q_out[4 * t + 1] = @truncate(r >> 8);
            q_out[4 * t + 2] = @truncate(r >> 16);
            q_out[4 * t + 3] = @truncate(r >> 24);
        }
        return;
    }

    const b_i64: i64 = @intCast(total_bits);
    const ks_i64: i64 = spec.ks;
    for (0..n_steps) |t| {
        const x = stateWindow(words[0..nw], b_i64, @as(i64, @intCast(t + 1)) * ks_i64, spec.l);
        const r = wordSyav(x, t);
        q_out[4 * t + 0] = @truncate(r);
        q_out[4 * t + 1] = @truncate(r >> 8);
        q_out[4 * t + 2] = @truncate(r >> 16);
        q_out[4 * t + 3] = @truncate(r >> 24);
    }
}

/// §6.6: Decode one 16×16 tile (256 values) in row-major tile order.
pub fn decodeTile(words: []align(1) const u32, code: CodeType, q_out: *[256]u8) Error!void {
    return decodeRing(words, 256, code, q_out);
}

// =========================================================================
// §5.4 / §6.6 / §6.7 Scalar Float Conversions & Value Arithmetic
// =========================================================================

/// §6.6 exact fp16 bits -> fp32 (subnormals, infinities, NaNs preserved).
pub fn f16BitsToF32(h: u16) f32 {
    const s: u32 = @as(u32, h >> 15) << 31;
    var e: u32 = (h >> 10) & 31;
    var m: u32 = h & 1023;
    var f: u32 = undefined;
    if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else if (e != 0) {
        f = s | ((e + 112) << 23) | (m << 13);
    } else if (m == 0) {
        f = s;
    } else {
        e = 113;
        while ((m & 1024) == 0) {
            m <<= 1;
            e -= 1;
        }
        f = s | (e << 23) | ((m & 1023) << 13);
    }
    return @bitCast(f);
}

/// bfloat16 bits -> fp32 (exact).
pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// fp32 -> bfloat16 with round-to-nearest-ties-to-even (RNE).
pub fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F800000) == 0x7F800000) {
        if ((u & 0x007FFFFF) != 0) return @truncate((u >> 16) | 0x0040); // preserve NaN
        return @truncate(u >> 16); // Inf
    }
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

pub inline fn f32RoundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16Rne(x));
}

/// OCP FP8 E4M3 -> fp32 (bias 7, no infinities, S.1111.111 is NaN).
pub fn f8E4M3ToF32(v: u8) f32 {
    const sign: f32 = if ((v & 0x80) != 0) -1.0 else 1.0;
    const e: i32 = (v >> 3) & 0x0F;
    const m: u32 = v & 0x07;
    if (e == 15 and m == 7) return std.math.nan(f32);
    if (e == 0) return sign * @as(f32, @floatFromInt(m)) * @as(f32, 0x1p-9);
    const exp_scale = std.math.ldexp(@as(f32, 1.0), e - 7);
    return sign * (1.0 + @as(f32, @floatFromInt(m)) / 8.0) * exp_scale;
}

/// OCP FP8 E5M2 -> fp32 (bias 15, IEEE-style infinities and NaNs).
pub fn f8E5M2ToF32(v: u8) f32 {
    const sign: f32 = if ((v & 0x80) != 0) -1.0 else 1.0;
    const e: i32 = (v >> 2) & 0x1F;
    const m: u32 = v & 0x03;
    if (e == 31) return if (m == 0) sign * std.math.inf(f32) else std.math.nan(f32);
    if (e == 0) return sign * @as(f32, @floatFromInt(m)) * @as(f32, 0x1p-16);
    const exp_scale = std.math.ldexp(@as(f32, 1.0), e - 15);
    return sign * (1.0 + @as(f32, @floatFromInt(m)) / 4.0) * exp_scale;
}

/// §6.7: Rotated-basis weight `w̃ = fl32(fl32(fl32(q) - c) * unit) * s_row`, left-to-right in fp32.
pub inline fn qToWeightF32(q: u8, code: CodeType, unit: f32, s_row_f16_bits: u16) f32 {
    const c = codeSpec(code).centreF32();
    const v: f32 = (@as(f32, @floatFromInt(q)) - c) * unit;
    return v * f16BitsToF32(s_row_f16_bits);
}

// =========================================================================
// §7 Hadamard Rotation & Original-Basis Unrotation
// =========================================================================

/// §7.1: In-place Sylvester-order orthonormal FWHT (`had_b`) on consecutive `block`-sized
/// blocks of `vec` in fp64. `block` must be a power of two dividing `vec.len`.
pub fn fwhtF64(vec: []f64, block: usize) void {
    if (block <= 1 or vec.len == 0) return;
    std.debug.assert((block & (block - 1)) == 0);
    std.debug.assert((vec.len % block) == 0);
    const denom = @sqrt(@as(f64, @floatFromInt(block)));
    var base: usize = 0;
    while (base < vec.len) : (base += block) {
        const blk = vec[base .. base + block];
        var h: usize = 1;
        while (h < block) : (h <<= 1) {
            var i: usize = 0;
            while (i < block) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = blk[i + j];
                    const c = blk[i + j + h];
                    blk[i + j] = a + c;
                    blk[i + j + h] = a - c;
                }
            }
        }
        for (blk) |*val| val.* /= denom;
    }
}

/// fp32 FWHT with entries `fl32(±1/√b)` for §9.2 activation rotation.
fn fwhtF32(vec: []f32, block: usize) void {
    if (block <= 1 or vec.len == 0) return;
    const inv_sqrt: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(block))));
    var base: usize = 0;
    while (base < vec.len) : (base += block) {
        const blk = vec[base .. base + block];
        var h: usize = 1;
        while (h < block) : (h <<= 1) {
            var i: usize = 0;
            while (i < block) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = blk[i + j];
                    const c = blk[i + j + h];
                    blk[i + j] = a + c;
                    blk[i + j + h] = a - c;
                }
            }
        }
        for (blk) |*val| val.* *= inv_sqrt;
    }
}

inline fn signFactorF64(sig: []const u32, idx: usize) f64 {
    const w = std.mem.littleToNative(u32, sig[idx >> 5]);
    return if (((w >> @as(u5, @intCast(idx & 31))) & 1) != 0) -1.0 else 1.0;
}

inline fn signFactorF32(sig: []const u32, idx: usize) f32 {
    const w = std.mem.littleToNative(u32, sig[idx >> 5]);
    return if (((w >> @as(u5, @intCast(idx & 31))) & 1) != 0) -1.0 else 1.0;
}

/// §7.2 / §7.4: Unrotate matrix `W = diag(σ_out) · had_out · W̃ · had_in · diag(σ_in)`
/// in full fp64 precision, rounded once to fp32.
pub fn unrotateMatrixF32(
    wt: []const f32,
    rows: usize,
    cols: usize,
    sig_in: ?[]const u32,
    rot_in: usize,
    sig_out: ?[]const u32,
    rot_out: usize,
    out_w: []f32,
) Error!void {
    if (rows == 0 or cols == 0) return error.InvalidArg;
    if (wt.len < rows * cols or out_w.len < rows * cols) return error.InvalidArg;
    if (rot_in == 0 or (rot_in & (rot_in - 1)) != 0 or (cols % rot_in) != 0) return error.InvalidRotation;
    if (rot_out == 0 or (rot_out & (rot_out - 1)) != 0 or (rows % rot_out) != 0) return error.InvalidRotation;
    if ((rot_in > 1) != (sig_in != null)) return error.InvalidRotation;
    if ((rot_out > 1) != (sig_out != null)) return error.InvalidRotation;
    if (sig_in) |si| {
        if (si.len < (cols + 31) / 32) return error.InvalidRotation;
    }
    if (sig_out) |so| {
        if (so.len < (rows + 31) / 32) return error.InvalidRotation;
    }

    // Fast path: no rotation on either side.
    if (rot_in == 1 and rot_out == 1) {
        @memcpy(out_w[0 .. rows * cols], wt[0 .. rows * cols]);
        return;
    }

    // Each (rot_out × rot_in) block is completely independent, keeping full fp64 precision.
    const blk_elems = rot_out * rot_in;
    var stack_blk: [8192]f64 = undefined;
    var heap_blk: ?[]f64 = null;
    defer if (heap_blk) |hb| std.heap.page_allocator.free(hb);
    const blk_buf: []f64 = if (blk_elems <= stack_blk.len)
        stack_blk[0..blk_elems]
    else blk: {
        const hb = std.heap.page_allocator.alloc(f64, blk_elems) catch return error.OutOfMemory;
        heap_blk = hb;
        break :blk hb;
    };

    var stack_col: [256]f64 = undefined;
    var heap_col: ?[]f64 = null;
    defer if (heap_col) |hc| std.heap.page_allocator.free(hc);
    const col_buf: []f64 = if (rot_out <= stack_col.len)
        stack_col[0..rot_out]
    else blk: {
        const hc = std.heap.page_allocator.alloc(f64, rot_out) catch return error.OutOfMemory;
        heap_col = hc;
        break :blk hc;
    };

    var r0: usize = 0;
    while (r0 < rows) : (r0 += rot_out) {
        var c0: usize = 0;
        while (c0 < cols) : (c0 += rot_in) {
            // Load tile into fp64 and apply input-side had_in * diag(sig_in) per row.
            for (0..rot_out) |lr| {
                const row_slice = blk_buf[lr * rot_in ..][0..rot_in];
                const src_off = (r0 + lr) * cols + c0;
                for (0..rot_in) |lc| {
                    row_slice[lc] = @floatCast(wt[src_off + lc]);
                }
                if (rot_in > 1) {
                    fwhtF64(row_slice, rot_in);
                    const si = sig_in.?;
                    for (0..rot_in) |lc| {
                        row_slice[lc] *= signFactorF64(si, c0 + lc);
                    }
                }
            }

            // Apply output-side diag(sig_out) * had_out per column, then round once to fp32.
            if (rot_out > 1) {
                const so = sig_out.?;
                for (0..rot_in) |lc| {
                    for (0..rot_out) |lr| {
                        col_buf[lr] = blk_buf[lr * rot_in + lc];
                    }
                    fwhtF64(col_buf, rot_out);
                    for (0..rot_out) |lr| {
                        const val = col_buf[lr] * signFactorF64(so, r0 + lr);
                        out_w[(r0 + lr) * cols + (c0 + lc)] = @floatCast(val);
                    }
                }
            } else {
                const dst_off = r0 * cols + c0;
                for (0..rot_in) |lc| {
                    out_w[dst_off + lc] = @floatCast(blk_buf[lc]);
                }
            }
        }
    }
}

// =========================================================================
// §9 Reference Matvec (A16 & A8)
// =========================================================================

/// §9.1 Reference 16-bit route (A16):
/// `hi = bf16(W)`, `lo = bf16(fl32(W - hi))`, `y = fl32(x · hi^T) + fl32(x · lo^T)`.
/// Inputs `x` are rounded to bf16 per §9.1; output `y_out` is fp32 (caller casts to bf16 after bias).
pub fn matvecA16Ref(
    w_orig: []const f32,
    rows: usize,
    cols: usize,
    x: []const f32,
    y_out: []f32,
) Error!void {
    if (rows == 0 or cols == 0) return error.InvalidArg;
    if (w_orig.len < rows * cols or x.len < cols or y_out.len < rows) return error.InvalidArg;

    for (0..rows) |r| {
        const w_row = w_orig[r * cols ..][0..cols];
        var sum_hi: f32 = 0.0;
        var sum_lo: f32 = 0.0;
        for (0..cols) |j| {
            const xj = f32RoundBf16(x[j]);
            const w = w_row[j];
            const hi = f32RoundBf16(w);
            const lo = f32RoundBf16(w - hi);
            sum_hi += xj * hi;
            sum_lo += xj * lo;
        }
        y_out[r] = sum_hi + sum_lo;
    }
}

fn rneClampI8(v: f32) i8 {
    // Round to nearest, ties to even, then clamp to [-127, 127].
    const clamped = std.math.clamp(v, -127.0, 127.0);
    const fl = @floor(clamped);
    const frac = clamped - fl;
    var r: f32 = undefined;
    if (frac > 0.5) {
        r = fl + 1.0;
    } else if (frac < 0.5) {
        r = fl;
    } else {
        // Exact tie: pick even integer
        const fi: i32 = @intFromFloat(fl);
        r = if ((fi & 1) == 0) fl else fl + 1.0;
    }
    return @intFromFloat(std.math.clamp(r, -127.0, 127.0));
}

/// §9.2 / §9.3 Reference 8-bit integer route (A8) for a `packed` or `plain8` matrix.
/// Pass `code = null` (with `unit = 1.0`) for `plain8`, or the record's `code` and `unit` for `packed`.
/// `q_mat` is `[rows, cols]` row-major u8 codes (`q` for `packed`, `u` for `plain8`).
pub fn matvecA8Ref(
    q_mat: []const u8,
    rows: usize,
    cols: usize,
    code: ?CodeType,
    unit: f32,
    s_row_f16: []align(1) const u16,
    sig_in: ?[]const u32,
    rot_in: usize,
    sig_out: ?[]const u32,
    rot_out: usize,
    x: []const f32,
    y_out: []f32,
) Error!void {
    if (rows == 0 or cols == 0) return error.InvalidArg;
    if (q_mat.len < rows * cols or s_row_f16.len < rows or x.len < cols or y_out.len < rows) return error.InvalidArg;
    if (rot_in == 0 or (rot_in & (rot_in - 1)) != 0 or (cols % rot_in) != 0) return error.InvalidRotation;
    if (rot_out == 0 or (rot_out & (rot_out - 1)) != 0 or (rows % rot_out) != 0) return error.InvalidRotation;
    if ((rot_in > 1) != (sig_in != null)) return error.InvalidRotation;
    if ((rot_out > 1) != (sig_out != null)) return error.InvalidRotation;

    // Scratch buffers for rotated activation & int8 quantized activation
    var stack_x: [4096]f32 = undefined;
    var heap_x: ?[]f32 = null;
    defer if (heap_x) |hx| std.heap.page_allocator.free(hx);
    const x_rot: []f32 = if (cols <= stack_x.len)
        stack_x[0..cols]
    else blk: {
        const hx = std.heap.page_allocator.alloc(f32, cols) catch return error.OutOfMemory;
        heap_x = hx;
        break :blk hx;
    };

    var stack_a: [4096]i8 = undefined;
    var heap_a: ?[]i8 = null;
    defer if (heap_a) |ha| std.heap.page_allocator.free(ha);
    const a_vec: []i8 = if (cols <= stack_a.len)
        stack_a[0..cols]
    else blk: {
        const ha = std.heap.page_allocator.alloc(i8, cols) catch return error.OutOfMemory;
        heap_a = ha;
        break :blk ha;
    };

    // §9.2 step 2: x_f = fp32(bf16(x)); x_tilde = R_in(x_f) = had_{rot_in}(sig_in * x_f)
    if (rot_in > 1) {
        const si = sig_in.?;
        for (0..cols) |j| {
            x_rot[j] = f32RoundBf16(x[j]) * signFactorF32(si, j);
        }
        fwhtF32(x_rot, rot_in);
    } else {
        for (0..cols) |j| x_rot[j] = f32RoundBf16(x[j]);
    }

    var amax: f32 = 1e-8;
    for (x_rot) |v| {
        const av = @abs(v);
        if (av > amax) amax = av;
    }
    const inv_scale: f32 = 127.0 / amax;
    const act_scale: f64 = @as(f64, amax) / 127.0;

    var sum_a: i64 = 0;
    for (0..cols) |j| {
        const q = rneClampI8(x_rot[j] * inv_scale);
        a_vec[j] = q;
        sum_a += q;
    }

    // §9.3 integer inner loop & epilogue in fp64 -> y_tilde
    var stack_y: [4096]f64 = undefined;
    var heap_y: ?[]f64 = null;
    defer if (heap_y) |hy| std.heap.page_allocator.free(hy);
    const y_tilde: []f64 = if (rows <= stack_y.len)
        stack_y[0..rows]
    else blk: {
        const hy = std.heap.page_allocator.alloc(f64, rows) catch return error.OutOfMemory;
        heap_y = hy;
        break :blk hy;
    };

    const c256: i64 = if (code) |ct| @intCast(codeSpec(ct).c256) else 128 * 256;
    const eff_unit: f64 = if (code != null) @floatCast(unit) else 1.0;

    for (0..rows) |r| {
        const q_row = q_mat[r * cols ..][0..cols];
        var acc: i64 = 0;
        for (0..cols) |j| {
            acc += @as(i64, a_vec[j]) * @as(i64, q_row[j]);
        }
        const sr: f64 = @floatCast(f16BitsToF32(std.mem.littleToNative(u16, s_row_f16[r])));
        const centered: f64 = @floatFromInt(256 * acc - c256 * sum_a);
        y_tilde[r] = centered * act_scale * eff_unit * sr / 256.0;
    }

    // Inverse output rotation: y = R_out^{-1}(y_tilde) = sig_out * had_{rot_out}(y_tilde)
    if (rot_out > 1) {
        fwhtF64(y_tilde, rot_out);
        const so = sig_out.?;
        for (0..rows) |r| {
            y_out[r] = @floatCast(y_tilde[r] * signFactorF64(so, r));
        }
    } else {
        for (0..rows) |r| {
            y_out[r] = @floatCast(y_tilde[r]);
        }
    }
}
