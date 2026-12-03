const std = @import("std");
const testing = std.testing;
const fitq = @import("fitq_format");

const Sha256 = std.crypto.hash.sha2.Sha256;

const Vector = struct {
    name: []const u8,
    code: fitq.CodeType,
    nvals: usize,
    words: []const u32,
    q_prefix: []const u8,
    sum: u64,
    check: u32,
    unit_bits: ?u32 = null,
    srow_bits: ?u16 = null,
    w_bits: ?[8]u32 = null,
};

// All 19 normative test vectors from FITQ v1.0 specification §6.8.
const spec_vectors = [_]Vector{
    // 1. t2 (256)
    .{
        .name = "code t2",
        .code = .t2,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
        },
        .q_prefix = &.{
            18,  167, 117, 147, 24,  207, 108, 84,  92,  96,  125, 129, 82,  183, 223, 66,
            54,  76,  73,  41,  142, 204, 104, 135, 168, 135, 16,  89,  222, 27,  166, 134,
            120, 120, 85,  160, 32,  40,  111, 57,  120, 105, 44,  59,  184, 162, 184, 105,
            174, 0,   65,  115, 102, 133, 77,  121, 176, 99,  91,  170, 56,  9,   66,  40,
        },
        .sum = 32953,
        .check = 0x0043D88E,
        .unit_bits = 0x3C99E99B,
        .srow_bits = 0x3555,
        .w_bits = .{ 0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6 },
    },
    // 2. t2p5 (256)
    .{
        .name = "code t2p5",
        .code = .t2p5,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94,
        },
        .q_prefix = &.{
            148, 86,  115, 106, 90,  81,  219, 165, 106, 71,  83,  228, 130, 106, 159, 126,
            120, 112, 72,  65,  108, 16,  148, 83,  84,  174, 128, 106, 32,  195, 98,  79,
            170, 143, 121, 73,  72,  104, 148, 220, 112, 229, 148, 222, 128, 116, 104, 124,
            206, 62,  121, 104, 54,  80,  63,  122, 66,  0,   246, 183, 104, 105, 100, 44,
        },
        .sum = 31815,
        .check = 0x003F11F1,
        .unit_bits = 0x3CA84241,
        .srow_bits = 0x3555,
        .w_bits = .{ 0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60 },
    },
    // 3. t2p5 ring 160
    .{
        .name = "code t2p5 ring 160",
        .code = .t2p5,
        .nvals = 160,
        .words = &.{
            0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC, 0xA095D974,
            0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000,
        },
        .q_prefix = &.{
            48,  91,  215, 128, 182, 173, 77,  129, 26,  220, 116, 159, 98,  81,  159, 51,
            222, 171, 126, 67,  106, 127, 127, 9,   196, 120, 94,  152, 106, 164, 175, 126,
            142, 120, 135, 54,  114, 98,  126, 135, 98,  97,  63,  133, 90,  229, 123, 158,
            62,  78,  133, 89,  130, 81,  65,  165, 202, 106, 81,  142, 162, 66,  185, 140,
        },
        .sum = 20388,
        .check = 0x00199276,
    },
    // 4. t2p5 ring 32
    .{
        .name = "code t2p5 ring 32",
        .code = .t2p5,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B24A3, 0x48200000 },
        .q_prefix = &.{
            148, 166, 115, 121, 90,  81,  155, 79, 106, 71,  83,  228, 130, 106, 159, 126,
            120, 112, 72,  65,  108, 16,  148, 83, 84,  174, 128, 106, 32,  195, 98,  79,
        },
        .sum = 3584,
        .check = 0x0000DE96,
    },
    // 5. t3 (256)
    .{
        .name = "code t3",
        .code = .t3,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
        },
        .q_prefix = &.{
            246, 172, 230, 149, 124, 140, 148, 104, 18,  62,  26,  238, 182, 120, 57,  90,
            204, 109, 185, 117, 72,  174, 144, 199, 214, 54,  122, 117, 184, 162, 184, 105,
            162, 150, 128, 88,  112, 183, 35,  139, 206, 122, 24,  166, 84,  183, 206, 126,
            72,  211, 110, 115, 58,  118, 135, 102, 148, 156, 155, 117, 90,  60,  165, 180,
        },
        .sum = 33981,
        .check = 0x0040FF36,
        .unit_bits = 0x3CAB35F1,
        .srow_bits = 0x3555,
        .w_bits = .{ 0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7 },
    },
    // 6. t3 ring 160
    .{
        .name = "code t3 ring 160",
        .code = .t3,
        .nvals = 160,
        .words = &.{
            0xECDB3505, 0xC501D738, 0x0333B1AB, 0xD5DB8E28, 0x27C558C7, 0x17622B89, 0x10777280, 0x3AC6BFF3,
            0x4A2D848F, 0xAD3F23F1, 0x6165CD71, 0xC1BBA394, 0x0CE65770, 0x070EBAF4, 0xDA5A095C,
        },
        .q_prefix = &.{
            62,  137, 138, 56,  138, 92,  110, 153, 96,  71,  164, 148, 194, 205, 96,  97,
            138, 122, 145, 156, 54,  18,  177, 221, 126, 189, 104, 203, 198, 156, 68,  183,
            174, 154, 120, 161, 116, 99,  114, 50,  132, 107, 96,  72,  114, 36,  51,  71,
            88,  126, 187, 141, 142, 144, 220, 159, 36,  191, 81,  41,  170, 93,  79,  43,
        },
        .sum = 20040,
        .check = 0x0018BCCD,
    },
    // 7. t3 ring 32
    .{
        .name = "code t3 ring 32",
        .code = .t3,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B24A3, 0x4820F4C4 },
        .q_prefix = &.{
            246, 124, 135, 107, 124, 140, 148, 190, 18,  62, 26,  238, 182, 120, 57,  90,
            204, 109, 185, 117, 72,  174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
        },
        .sum = 4353,
        .check = 0x00011CC9,
    },
    // 8. t3p5 (256)
    .{
        .name = "code t3p5",
        .code = .t3p5,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9,
        },
        .q_prefix = &.{
            6,  14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20,
            19, 25, 33, 13, 21, 31, 15, 29, 20, 23, 26, 20, 8,  20, 21, 25,
            29, 17, 21, 28, 26, 39, 20, 27, 21, 17, 13, 9,  33, 21, 13, 19,
            21, 17, 24, 20, 24, 31, 24, 27, 16, 15, 25, 27, 28, 22, 22, 16,
        },
        .sum = 5395,
        .check = 0x000A6906,
        .unit_bits = 0x3E14F4B8,
        .srow_bits = 0x3555,
        .w_bits = .{ 0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304 },
    },
    // 9. t3p5 ring 160
    .{
        .name = "code t3p5 ring 160",
        .code = .t3p5,
        .nvals = 160,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5180000,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D,
        },
        .q_prefix = &.{
            18, 27, 15, 23, 17, 9,  14, 2,  21, 26, 34, 17, 26, 27, 25, 20,
            19, 29, 33, 17, 17, 31, 11, 33, 20, 15, 30, 20, 8,  12, 25, 25,
            21, 13, 25, 32, 30, 39, 28, 23, 33, 29, 25, 17, 33, 9,  9,  15,
            17, 17, 28, 20, 24, 23, 28, 35, 20, 15, 21, 15, 36, 14, 10, 8,
        },
        .sum = 3394,
        .check = 0x00042672,
    },
    // 10. t3p5 ring 32
    .{
        .name = "code t3p5 ring 32",
        .code = .t3p5,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B0000, 0x4820F4C4, 0x81B3AC98 },
        .q_prefix = &.{
            10, 14, 5,  20, 17, 14, 4,  33, 13, 30, 12, 10, 30, 35, 21, 12,
            15, 17, 41, 13, 25, 35, 11, 25, 20, 23, 30, 8,  16, 16, 25, 33,
        },
        .sum = 633,
        .check = 0x00002C29,
    },
    // 11. t4 (256)
    .{
        .name = "code t4",
        .code = .t4,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
        },
        .q_prefix = &.{
            32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
            36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
            25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
            17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13,
        },
        .sum = 7444,
        .check = 0x000E8E63,
        .unit_bits = 0x3DF62ACF,
        .srow_bits = 0x3555,
        .w_bits = .{ 0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092 },
    },
    // 12. t4 ring 160
    .{
        .name = "code t4 ring 160",
        .code = .t4,
        .nvals = 160,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94,
        },
        .q_prefix = &.{
            24, 19, 34, 17, 24, 39, 41, 35, 29, 40, 34, 30, 38, 22, 31, 31,
            32, 21, 35, 33, 33, 21, 34, 40, 25, 39, 27, 15, 30, 31, 18, 17,
            21, 27, 42, 22, 6,  16, 36, 30, 30, 34, 37, 27, 44, 32, 32, 47,
            21, 25, 24, 31, 18, 30, 11, 24, 31, 48, 37, 45, 28, 39, 23, 9,
        },
        .sum = 4656,
        .check = 0x0005B47D,
    },
    // 13. t4 ring 32
    .{
        .name = "code t4 ring 32",
        .code = .t4,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98 },
        .q_prefix = &.{
            24, 12, 13, 37, 20, 31, 35, 26, 17, 40, 30, 21, 38, 34, 23, 31,
            32, 17, 35, 29, 33, 29, 22, 28, 17, 39, 39, 15, 26, 39, 26, 21,
        },
        .sum = 879,
        .check = 0x000039F6,
    },
    // 14. t5 (256)
    .{
        .name = "code t5",
        .code = .t5,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
            0xC0D42547, 0xCBE00859, 0x9782E8AC, 0x9876B107, 0x8498B3AC, 0xCF42219A, 0xE555A062, 0x7A60D10E,
        },
        .q_prefix = &.{
            110, 134, 108, 163, 78,  108, 139, 131, 103, 133, 102, 98,  125, 116, 113, 143,
            135, 89,  106, 149, 107, 68,  88,  140, 66,  131, 122, 109, 121, 159, 121, 101,
            112, 122, 164, 88,  38,  97,  96,  72,  137, 146, 128, 95,  193, 161, 110, 175,
            110, 96,  101, 122, 105, 137, 56,  115, 122, 181, 165, 139, 119, 129, 118, 78,
        },
        .sum = 29464,
        .check = 0x00395CEA,
        .unit_bits = 0x3D073D59,
        .srow_bits = 0x3555,
        .w_bits = .{ 0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB },
    },
    // 15. t5 ring 160
    .{
        .name = "code t5 ring 160",
        .code = .t5,
        .nvals = 160,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6,
        },
        .q_prefix = &.{
            96,  95,  137, 59,  113, 157, 165, 143, 68,  147, 137, 130, 153, 116, 99,  115,
            128, 96,  134, 128, 128, 96,  137, 161, 101, 124, 122, 95,  107, 138, 100, 94,
            119, 122, 171, 123, 38,  83,  124, 114, 130, 146, 142, 88,  144, 119, 96,  147,
            75,  103, 94,  150, 91,  123, 49,  122, 136, 209, 151, 132, 133, 143, 125, 85,
        },
        .sum = 18894,
        .check = 0x00173B1B,
    },
    // 16. t5 ring 32
    .{
        .name = "code t5 ring 32",
        .code = .t5,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788 },
        .q_prefix = &.{
            124, 76,  52,  148, 64,  150, 168, 79,  68, 140, 109, 91, 125, 123, 134, 108,
            128, 117, 106, 100, 107, 68,  137, 154, 73, 145, 108, 67, 107, 131, 79,  73,
        },
        .sum = 3459,
        .check = 0x0000DCD3,
    },
    // 17. t6 (256)
    .{
        .name = "code t6",
        .code = .t6,
        .nvals = 256,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
            0xC0D42547, 0xCBE00859, 0x9782E8AC, 0x9876B107, 0x8498B3AC, 0xCF42219A, 0xE555A062, 0x7A60D10E,
            0x686504EE, 0xD7ECB2D2, 0x776C9329, 0x4431F40D, 0x2CBD43F5, 0x1CB79314, 0x3479EBBE, 0x28CBC819,
        },
        .q_prefix = &.{
            102, 110, 116, 167, 91,  120, 156, 160, 107, 121, 118, 98,  131, 118, 119, 150,
            155, 77,  98,  121, 136, 92,  124, 154, 64,  154, 120, 60,  99,  169, 108, 64,
            129, 150, 148, 127, 57,  81,  111, 78,  130, 140, 109, 90,  153, 133, 138, 182,
            104, 113, 113, 135, 56,  94,  73,  86,  111, 187, 149, 177, 118, 138, 88,  72,
        },
        .sum = 29236,
        .check = 0x0038D490,
        .unit_bits = 0x3D16A4F8,
        .srow_bits = 0x3555,
        .w_bits = .{ 0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF },
    },
    // 18. t6 ring 160
    .{
        .name = "code t6 ring 160",
        .code = .t6,
        .nvals = 160,
        .words = &.{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B,
        },
        .q_prefix = &.{
            120, 99,  133, 79,  109, 117, 149, 126, 92,  127, 133, 130, 149, 94,  92,  120,
            128, 80,  134, 136, 130, 86,  121, 157, 67,  154, 123, 75,  75,  166, 90,  61,
            102, 150, 154, 124, 60,  84,  132, 96,  115, 143, 130, 78,  162, 142, 135, 185,
            74,  86,  116, 147, 83,  100, 52,  116, 147, 169, 146, 174, 139, 138, 103, 78,
        },
        .sum = 18658,
        .check = 0x0016F249,
    },
    // 19. t6 ring 32
    .{
        .name = "code t6 ring 32",
        .code = .t6,
        .nvals = 32,
        .words = &.{ 0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D },
        .q_prefix = &.{
            108, 60, 52,  172, 100, 153, 146, 84,  92, 148, 97,  87, 131, 118, 125, 132,
            152, 89, 122, 100, 124, 68,  97,  133, 91, 130, 132, 87, 84,  166, 102, 58,
        },
        .sum = 3540,
        .check = 0x0000E2CD,
    },
};

fn sha256HexLower(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[2 * i] = hex[b >> 4];
        out[2 * i + 1] = hex[b & 0x0F];
    }
    return out;
}

fn readEntireFile(gpa: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
    const sz: usize = @intCast(st.size);
    const buf = try gpa.alloc(u8, sz);
    errdefer gpa.free(buf);
    var done: usize = 0;
    while (done < sz) {
        const n = std.c.read(fd, buf.ptr + done, sz - done);
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return buf;
}

fn writeEntireFile(path: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    var done: usize = 0;
    while (done < data.len) {
        const n = std.c.write(fd, data.ptr + done, data.len - done);
        if (n <= 0) return error.WriteFailed;
        done += @intCast(n);
    }
}

test "FITQ §6.8 all 19 official trellis test vectors exact bit-for-bit" {
    try testing.expectEqual(@as(usize, 19), spec_vectors.len);

    // Also confirm xorshift32 sequence matches §6.8 full-256 tile words
    var xorshift_words: [48]u32 = undefined;
    var x: u32 = 0x12345678;
    for (&xorshift_words) |*w| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w.* = x;
    }

    for (spec_vectors) |vec| {
        const spec = fitq.codeSpec(vec.code);
        try testing.expectEqual(vec.code, fitq.parseCodeType(spec.name).?);
        if (vec.nvals == 256) {
            try testing.expectEqual(@as(usize, spec.w_words), vec.words.len);
            try testing.expectEqualSlices(u32, xorshift_words[0..spec.w_words], vec.words);
        }

        // Pad-bit check must succeed
        try testing.expect(fitq.checkRingPadBits(vec.words, vec.nvals, vec.code));

        var q_buf: [256]u8 = undefined;
        const q = q_buf[0..vec.nvals];
        if (vec.nvals == 256) {
            try fitq.decodeTile(vec.words, vec.code, &q_buf);
        } else {
            try fitq.decodeRing(vec.words, vec.nvals, vec.code, q);
        }

        // Exact q[0:64] or q[0:32]
        try testing.expectEqualSlices(u8, vec.q_prefix, q[0..vec.q_prefix.len]);

        // Exact sum and check
        var q_sum: u64 = 0;
        var q_check: u32 = 0;
        for (q, 0..) |val, p| {
            q_sum += val;
            q_check +%= @as(u32, @intCast(p + 1)) *% @as(u32, val);
        }
        try testing.expectEqual(vec.sum, q_sum);
        try testing.expectEqual(vec.check, q_check);

        // Exact w[0:8] fp32 bit patterns
        if (vec.w_bits) |want_w| {
            const unit: f32 = @bitCast(vec.unit_bits.?);
            const srow: u16 = vec.srow_bits.?;
            for (0..8) |i| {
                const got_f = fitq.qToWeightF32(q[i], vec.code, unit, srow);
                const got_bits: u32 = @bitCast(got_f);
                try testing.expectEqual(want_w[i], got_bits);
            }
        }
    }
}

test "FITQ §6.2/§6.3 all-zero invariant across all 7 code types and ring sizes" {
    const all_codes = [_]fitq.CodeType{ .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6 };
    const ring_sizes = [_]usize{ 256, 160, 32 };
    const zeros_w: [48]u32 = @splat(0);
    const zeros_q: [256]u8 = @splat(0);

    for (all_codes) |code| {
        const spec = fitq.codeSpec(code);
        for (ring_sizes) |nvals| {
            const n_steps = nvals / spec.v;
            const nw = (n_steps * spec.ks + 31) / 32;
            try testing.expect(fitq.checkRingPadBits(zeros_w[0..nw], nvals, code));
            var q: [256]u8 = @splat(0xAA);
            try fitq.decodeRing(zeros_w[0..nw], nvals, code, q[0..nvals]);
            try testing.expectEqualSlices(u8, zeros_q[0..nvals], q[0..nvals]);
        }
    }
}

test "FITQ §5.6/§6.3 reject non-zero pad bits on t2p5 and t3p5 short rings" {
    // t2p5 ring 160: 13 words, 16 pad bits in low 16 bits of word 12
    {
        var w = [_]u32{
            0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC, 0xA095D974,
            0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000,
        };
        try testing.expect(fitq.checkRingPadBits(&w, 160, .t2p5));
        w[12] |= 0x00000001;
        try testing.expect(!fitq.checkRingPadBits(&w, 160, .t2p5));
        var q: [160]u8 = undefined;
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 160, .t2p5, &q));
        w[12] = 0x596E8000;
        try testing.expect(!fitq.checkRingPadBits(&w, 160, .t2p5));
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 160, .t2p5, &q));
    }

    // t2p5 ring 32: 3 words, 16 pad bits in low 16 bits of word 2
    {
        var w = [_]u32{ 0x87985AA5, 0x155B24A3, 0x48200001 };
        try testing.expect(!fitq.checkRingPadBits(&w, 32, .t2p5));
        var q: [32]u8 = undefined;
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 32, .t2p5, &q));
    }

    // t3p5 ring 160: 8 coarse words + 10 fine words; 16 coarse pad bits in low 16 bits of word 7
    {
        var w = [_]u32{
            0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5180000,
            0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            0xCD8C4692, 0xEE9AA39D,
        };
        try testing.expect(fitq.checkRingPadBits(&w, 160, .t3p5));
        w[7] |= 0x00000001;
        try testing.expect(!fitq.checkRingPadBits(&w, 160, .t3p5));
        var q: [160]u8 = undefined;
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 160, .t3p5, &q));
        w[7] = 0xC5188000;
        try testing.expect(!fitq.checkRingPadBits(&w, 160, .t3p5));
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 160, .t3p5, &q));
    }

    // t3p5 ring 32: 2 coarse words + 2 fine words; 16 coarse pad bits in low 16 bits of word 1
    {
        var w = [_]u32{ 0x87985AA5, 0x155B0000, 0x4820F4C4, 0x81B3AC98 };
        try testing.expect(fitq.checkRingPadBits(&w, 32, .t3p5));
        w[1] |= 0x00000010;
        try testing.expect(!fitq.checkRingPadBits(&w, 32, .t3p5));
        var q: [32]u8 = undefined;
        try testing.expectError(error.NonZeroPadBits, fitq.decodeRing(&w, 32, .t3p5, &q));
    }

    // Invalid ring lengths (not positive multiple of 32)
    {
        const w: [16]u32 = @splat(0);
        try testing.expect(!fitq.checkRingPadBits(&w, 0, .t2));
        try testing.expect(!fitq.checkRingPadBits(&w, 16, .t2));
        try testing.expect(!fitq.checkRingPadBits(&w, 48, .t3p5));
        var q: [64]u8 = undefined;
        try testing.expectError(error.InvalidArg, fitq.decodeRing(&w, 16, .t2, &q));
    }
}

test "FITQ official binary vectors (drafter.fitq, ends.fitq, rows.fitq) vs EXPECTED.json" {
    const gpa = testing.allocator;

    // Parse EXPECTED.json once
    const expected_raw = try readEntireFile(gpa, "/tmp/fitq_spec/vectors/EXPECTED.json");
    defer gpa.free(expected_raw);

    var json_arena = std.heap.ArenaAllocator.init(gpa);
    defer json_arena.deinit();
    const root = try std.json.parseFromSliceLeaky(std.json.Value, json_arena.allocator(), expected_raw, .{});
    const files_obj = root.object.get("files").?.object;

    const Case = struct {
        fname: []const u8,
        path: []const u8,
        expected_records: usize,
        expected_names: fitq.MetaNames,
    };
    const cases = [_]Case{
        .{
            .fname = "drafter.fitq",
            .path = "/tmp/fitq_spec/vectors/drafter.fitq",
            .expected_records = 8,
            .expected_names = .{
                .embedding = "mtp_drafter.embed_tokens.weight",
                .experts = "mlp.experts",
                .head = "mtp_drafter.lm_head.weight",
                .layers = "mtp_drafter.layers.",
            },
        },
        .{
            .fname = "ends.fitq",
            .path = "/tmp/fitq_spec/vectors/ends.fitq",
            .expected_records = 12,
            .expected_names = .{
                .embedding = "model.language_model.embed_tokens.weight",
                .experts = "mlp.experts",
                .head = "lm_head.weight",
                .layers = "model.language_model.layers.",
            },
        },
        .{
            .fname = "rows.fitq",
            .path = "/tmp/fitq_spec/vectors/rows.fitq",
            .expected_records = 10,
            .expected_names = .{
                .embedding = "model.language_model.embed_tokens.weight",
                .experts = "mlp.experts",
                .head = "lm_head.weight",
                .layers = "model.language_model.layers.",
            },
        },
    };

    for (cases) |tc| {
        var c = try fitq.Container.open(gpa, tc.path, .{ .verify_hashes = true });
        defer c.deinit();

        const exp_file = files_obj.get(tc.fname).?.object;
        const exp_bytes: usize = @intCast(exp_file.get("bytes").?.integer);
        const exp_file_sha = exp_file.get("file_sha256").?.string;
        const exp_tensors = exp_file.get("tensors").?.object;

        try testing.expectEqual(exp_bytes, c.file_size);
        try testing.expectEqual(exp_bytes, c.fileBytes().len);
        const got_file_sha = sha256HexLower(c.fileBytes());
        try testing.expectEqualStrings(exp_file_sha, &got_file_sha);

        try testing.expectEqual(tc.expected_records, c.records.len);
        try testing.expectEqual(tc.expected_records, exp_tensors.count());

        // Check meta.names
        try testing.expectEqualStrings(tc.expected_names.embedding, c.names.embedding);
        try testing.expectEqualStrings(tc.expected_names.experts, c.names.experts);
        try testing.expectEqualStrings(tc.expected_names.head, c.names.head);
        try testing.expectEqualStrings(tc.expected_names.layers, c.names.layers);

        // Verify page alignment of mmap base & payload offset alignment
        try testing.expectEqual(@as(usize, 0), @intFromPtr(c.mappedBytes().ptr) % std.heap.pageSize());
        try testing.expectEqual(@as(usize, 0), c.payload_offset % 64);

        // Verify every tensor record against EXPECTED.json
        for (c.records) |*rec| {
            // Confirm findTensor binary search finds every record
            try testing.expectEqual(rec, c.findTensor(rec.name).?);

            const exp_t = exp_tensors.get(rec.name).?.object;
            switch (rec.kind) {
                .signs => {
                    try testing.expectEqualStrings("signs", exp_t.get("kind").?.string);
                    try testing.expectEqual(@as(u32, @intCast(exp_t.get("n").?.integer)), rec.n_signs);
                    try testing.expectEqual(@as(u32, @intCast(exp_t.get("block").?.integer)), rec.sign_block);

                    const neg = try gpa.alloc(u8, rec.n_signs);
                    defer gpa.free(neg);
                    try c.decodeSignBits(rec, neg);

                    const got_sha = sha256HexLower(neg);
                    try testing.expectEqualStrings(exp_t.get("neg_sha256").?.string, &got_sha);

                    const f16_arr = exp_t.get("first16_neg").?.array.items;
                    for (f16_arr, 0..) |v, i| {
                        try testing.expectEqual(@as(u8, @intCast(v.integer)), neg[i]);
                    }
                },
                .exact => {
                    try testing.expectEqualStrings("exact", exp_t.get("kind").?.string);
                    try testing.expectEqualStrings(exp_t.get("dtype").?.string, rec.dtype.?);
                    const raw = c.partSlice(rec.data.?);
                    const got_sha = sha256HexLower(raw);
                    try testing.expectEqualStrings(exp_t.get("raw_sha256").?.string, &got_sha);

                    const f32_vals = try gpa.alloc(f32, @intCast(rec.numel()));
                    defer gpa.free(f32_vals);
                    try c.decodeExactF32(rec, f32_vals);
                    for (f32_vals) |v| try testing.expect(std.math.isFinite(v));
                },
                .int8row, .packedrow => {
                    const r_rows: usize = @intCast(rec.shape[0]);
                    const d_cols: usize = @intCast(rec.shape[1]);
                    if (rec.kind == .packedrow) {
                        try testing.expectEqualStrings(exp_t.get("code").?.string, fitq.codeSpec(rec.code.?).name);
                    }
                    const vals = try gpa.alloc(f32, r_rows * d_cols);
                    defer gpa.free(vals);
                    for (0..r_rows) |r| {
                        if (rec.kind == .int8row) {
                            try c.decodeInt8RowF32(rec, r, vals[r * d_cols ..][0..d_cols]);
                        } else {
                            try c.decodePackedRowF32(rec, r, vals[r * d_cols ..][0..d_cols]);
                        }
                    }
                    const got_sha = sha256HexLower(std.mem.sliceAsBytes(vals));
                    try testing.expectEqualStrings(exp_t.get("values_f32_sha256").?.string, &got_sha);
                },
                .packed_mat, .plain8 => {
                    const n_rows: usize = @intCast(rec.shape[0]);
                    const k_cols: usize = @intCast(rec.shape[1]);
                    const rot = try gpa.alloc(f32, n_rows * k_cols);
                    defer gpa.free(rot);
                    const orig = try gpa.alloc(f32, n_rows * k_cols);
                    defer gpa.free(orig);

                    if (rec.kind == .packed_mat) {
                        try c.decodePackedMatrixRotatedF32(rec, rot);
                    } else {
                        try c.decodePlain8MatrixRotatedF32(rec, rot);
                    }

                    // Exact bit-for-bit rotated f32 SHA-256
                    const got_rot_sha = sha256HexLower(std.mem.sliceAsBytes(rot));
                    try testing.expectEqualStrings(exp_t.get("rotated_f32_sha256").?.string, &got_rot_sha);

                    // Unrotate to original basis
                    const sig_in: ?[]const u32 = if (rec.sign_in) |sname| blk: {
                        const srec = c.findTensor(sname).?;
                        break :blk @ptrCast(@alignCast(c.partSlice(srec.bits.?)));
                    } else null;
                    const sig_out: ?[]const u32 = if (rec.out_signs) |os|
                        @ptrCast(@alignCast(c.partSlice(os)))
                    else
                        null;

                    try fitq.unrotateMatrixF32(rot, n_rows, k_cols, sig_in, rec.rot_in, sig_out, rec.rot_out, orig);

                    // §7.4 normative original-basis conformance against EXPECTED.json orig_f32_b64:
                    // For every row r: max_j |W[r,j] - ref[r,j]| <= 2^-22 * max_j |ref[r,j]|
                    // (and an all-zero reference row must match exactly).
                    const orig_b64 = exp_t.get("orig_f32_b64").?.string;
                    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(orig_b64);
                    try testing.expectEqual(n_rows * k_cols * 4, dec_len);
                    const ref_bytes = try gpa.alloc(u8, dec_len);
                    defer gpa.free(ref_bytes);
                    try std.base64.standard.Decoder.decode(ref_bytes, orig_b64);

                    // Confirm ref_bytes itself matches orig_f32_sha256 in EXPECTED.json
                    const ref_sha = sha256HexLower(ref_bytes);
                    try testing.expectEqualStrings(exp_t.get("orig_f32_sha256").?.string, &ref_sha);

                    const ref_orig: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref_bytes);
                    const tol_factor: f64 = std.math.ldexp(@as(f64, 1.0), -22);
                    for (0..n_rows) |r| {
                        var row_max_ref: f64 = 0.0;
                        var row_max_err: f64 = 0.0;
                        for (0..k_cols) |col| {
                            const idx = r * k_cols + col;
                            const got_v: f64 = @floatCast(orig[idx]);
                            const ref_v: f64 = @floatCast(ref_orig[idx]);
                            row_max_ref = @max(row_max_ref, @abs(ref_v));
                            row_max_err = @max(row_max_err, @abs(got_v - ref_v));
                        }
                        if (row_max_ref == 0.0) {
                            try testing.expectEqual(@as(f64, 0.0), row_max_err);
                        } else {
                            try testing.expect(row_max_err <= tol_factor * row_max_ref);
                        }
                    }

                    // Also check first16_rotated exact match against EXPECTED.json
                    const f16_rot = exp_t.get("first16_rotated").?.array.items;
                    for (f16_rot, 0..) |jv, i| {
                        const want: f32 = @floatCast(switch (jv) {
                            .float => |f| f,
                            .integer => |n| @as(f64, @floatFromInt(n)),
                            else => unreachable,
                        });
                        try testing.expectEqual(want, rot[i]);
                    }
                },
            }
        }
    }
}

test "FITQ folder discovery (hasFitq, findFitqPath) and corruption refusal" {
    const gpa = testing.allocator;
    const pid = std.c.getpid();

    var dir_buf: [256]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/fitq_test_dir_{d}", .{pid}, 0);
    _ = std.c.mkdir(dir.ptr, 0o755);
    defer {
        var f1: [300]u8 = undefined;
        if (std.fmt.bufPrintSentinel(&f1, "{s}/a.fitq", .{dir}, 0)) |p| _ = std.c.unlink(p.ptr) else |_| {}
        if (std.fmt.bufPrintSentinel(&f1, "{s}/b.fitq", .{dir}, 0)) |p| _ = std.c.unlink(p.ptr) else |_| {}
        if (std.fmt.bufPrintSentinel(&f1, "{s}/readme.txt", .{dir}, 0)) |p| _ = std.c.unlink(p.ptr) else |_| {}
        _ = std.c.rmdir(dir.ptr);
    }

    // Empty folder -> false / NotFound
    try testing.expect(!fitq.hasFitq(dir));
    try testing.expectError(error.NotFound, fitq.findFitqPath(gpa, dir));

    // Copy rows.fitq into dir/a.fitq + unrelated readme.txt
    const rows_bytes = try readEntireFile(gpa, "/tmp/fitq_spec/vectors/rows.fitq");
    defer gpa.free(rows_bytes);

    var a_buf: [300]u8 = undefined;
    const a_path = try std.fmt.bufPrintSentinel(&a_buf, "{s}/a.fitq", .{dir}, 0);
    var r_buf: [300]u8 = undefined;
    const r_path = try std.fmt.bufPrintSentinel(&r_buf, "{s}/readme.txt", .{dir}, 0);
    try writeEntireFile(a_path, rows_bytes);
    try writeEntireFile(r_path, "ignored");

    // Exactly one .fitq -> true, resolves and opens cleanly via folder path
    try testing.expect(fitq.hasFitq(dir));
    const resolved = try fitq.findFitqPath(gpa, dir);
    defer gpa.free(resolved);
    try testing.expectEqualStrings(a_path, resolved);

    {
        var c = try fitq.Container.open(gpa, dir, .{ .verify_hashes = true });
        defer c.deinit();
        try testing.expectEqual(@as(usize, 10), c.records.len);
    }

    // Two .fitq files -> false / AmbiguousFitqFolder
    var b_buf: [300]u8 = undefined;
    const b_path = try std.fmt.bufPrintSentinel(&b_buf, "{s}/b.fitq", .{dir}, 0);
    try writeEntireFile(b_path, rows_bytes);
    try testing.expect(!fitq.hasFitq(dir));
    try testing.expectError(error.AmbiguousFitqFolder, fitq.findFitqPath(gpa, dir));
    _ = std.c.unlink(b_path.ptr);

    // Corrupt 1 payload byte -> verify_hashes catches BadTensorSha256
    const corrupt_payload = try gpa.dupe(u8, rows_bytes);
    defer gpa.free(corrupt_payload);
    corrupt_payload[corrupt_payload.len - 1] ^= 0x01;
    try writeEntireFile(a_path, corrupt_payload);
    try testing.expectError(error.BadTensorSha256, fitq.Container.open(gpa, a_path, .{ .verify_hashes = true }));

    // Trailing byte -> TrailingBytes
    const trailing = try gpa.alloc(u8, rows_bytes.len + 1);
    defer gpa.free(trailing);
    @memcpy(trailing[0..rows_bytes.len], rows_bytes);
    trailing[rows_bytes.len] = 0;
    try writeEntireFile(a_path, trailing);
    try testing.expectError(error.TrailingBytes, fitq.Container.open(gpa, a_path, .{ .verify_hashes = false }));
}

test "FITQ §7 FWHT involution and §9 A8 vs A16 reference matvec parity" {
    const gpa = testing.allocator;

    // FWHT involution across block sizes
    for ([_]usize{ 1, 2, 16, 64, 128, 256 }) |blk| {
        var v: [256]f64 = undefined;
        var orig: [256]f64 = undefined;
        for (0..256) |i| {
            orig[i] = @as(f64, @floatFromInt(@as(i32, @intCast(i % 41)) - 20)) * 0.125;
            v[i] = orig[i];
        }
        fitq.fwhtF64(&v, blk);
        fitq.fwhtF64(&v, blk);
        var max_err: f64 = 0.0;
        for (orig, v) |a, b| max_err = @max(max_err, @abs(a - b));
        try testing.expect(max_err < 1e-13);
    }

    // Compare A8 integer route vs A16 bf16 hi+lo route on a real packed t6 matrix in ends.fitq
    var c = try fitq.Container.open(gpa, "/tmp/fitq_spec/vectors/ends.fitq", .{ .verify_hashes = true });
    defer c.deinit();

    const rec = c.findTensor("mtp.layers.0.self_attn.q_proj.weight").?;
    const n_rows: usize = @intCast(rec.shape[0]);
    const k_cols: usize = @intCast(rec.shape[1]);

    const q_mat = try gpa.alloc(u8, n_rows * k_cols);
    defer gpa.free(q_mat);
    try c.decodePackedMatrixQ(rec, q_mat);

    const rot = try gpa.alloc(f32, n_rows * k_cols);
    defer gpa.free(rot);
    try c.decodePackedMatrixRotatedF32(rec, rot);

    const srec = c.findTensor(rec.sign_in.?).?;
    const sig_in: []const u32 = @ptrCast(@alignCast(c.partSlice(srec.bits.?)));
    const sig_out: []const u32 = @ptrCast(@alignCast(c.partSlice(rec.out_signs.?)));

    const w_orig = try gpa.alloc(f32, n_rows * k_cols);
    defer gpa.free(w_orig);
    try fitq.unrotateMatrixF32(rot, n_rows, k_cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig);

    const x = try gpa.alloc(f32, k_cols);
    defer gpa.free(x);
    for (x, 0..) |*v, i| {
        const angle = @as(f64, @floatFromInt(i + 1)) * 0.37;
        v.* = @floatCast(@sin(angle));
    }

    const y_a16 = try gpa.alloc(f32, n_rows);
    defer gpa.free(y_a16);
    const y_a8 = try gpa.alloc(f32, n_rows);
    defer gpa.free(y_a8);

    try fitq.matvecA16Ref(w_orig, n_rows, k_cols, x, y_a16);

    const s_row_f16: []align(1) const u16 = std.mem.bytesAsSlice(u16, c.partSlice(rec.s_row.?));
    try fitq.matvecA8Ref(q_mat, n_rows, k_cols, rec.code, rec.unit, s_row_f16, sig_in, rec.rot_in, sig_out, rec.rot_out, x, y_a8);

    // Cosine similarity between A8 and A16 must be > 0.999
    var dot: f64 = 0.0;
    var n16: f64 = 0.0;
    var n8: f64 = 0.0;
    for (y_a16, y_a8) |a, b| {
        dot += @as(f64, a) * @as(f64, b);
        n16 += @as(f64, a) * @as(f64, a);
        n8 += @as(f64, b) * @as(f64, b);
    }
    const cos = dot / (@sqrt(n16) * @sqrt(n8));
    try testing.expect(cos > 0.999);
}
