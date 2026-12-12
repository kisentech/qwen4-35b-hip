#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/quants.hpp"

#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// ============================================================================
// RDNA3 (gfx1101) & RDNA4 (gfx1200) Wave32 Native Weight Tile Formats
//
// Every tile represents 16 output rows x 32 input columns (512 weights).
// Lane mapping inside Wave32 (lane = 0..31):
//   r  = lane & 15   (output row 0..15)
//   kh = lane >> 4   (0 = cols 0..15, 1 = cols 16..31)
//
// Tiles are laid out in (row_tile, col_tile) order so streaming along K is
// strictly sequential and 100% coalesced across all 32 lanes.
// ============================================================================

constexpr int32_t kWTileRows = 16;
constexpr int32_t kWTileCols = 32;

// Q8_0 -> WTileQ8: 544 bytes per 16x32 tile (0.0% VRAM overhead vs block_q8_0)
struct alignas(16) WTileQ8 {
    int8_t qs[32][16]; // [kh*16 + r][0..15] -> 16B coalesced uint4 per lane!
    __half d[16];      // [r] FP16 scale per row
};
static_assert(sizeof(WTileQ8) == 544, "WTileQ8 must be 544 bytes");

// Q6_K -> WTileQ6: 416 bytes per 16x32 tile + side __half d_super[row_tiles * 16 * (cols/256)]
// Total = 420 bytes / 512 weights (0.0% VRAM overhead vs block_q6_K, 100% aligned!)
// Inside each lane (kh*16 + r), 16 unsigned 6-bit weights u6[0..15] (val = (u6 - 32) * sc * d_super):
//   ql[lane][0]: low4 of u6[0..3] in bits 0..3, low4 of u6[4..7] in bits 4..7
//   ql[lane][1]: low4 of u6[8..11] in bits 0..3, low4 of u6[12..15] in bits 4..7
//   qh[lane]:    high2 of u6[0..3] in bits 0..1, [4..7] in 2..3, [8..11] in 4..5, [12..15] in 6..7
//   sc[lane]:    signed int8 sub-block-16 scale for (r, kh)
struct alignas(16) WTileQ6 {
    uint32_t ql[32][2]; // 256 bytes (uint2 coalesced per lane)
    uint32_t qh[32];    // 128 bytes (uint32 coalesced per lane)
    int8_t   sc[32];    //  32 bytes (int8 per lane)
};
static_assert(sizeof(WTileQ6) == 416, "WTileQ6 must be 416 bytes");

// Q5_K -> WTileQ5: 352 bytes per 16x32 tile + side half2 dm_super[row_tiles * 16 * (cols/256)]
// Total = 360 bytes / 512 weights (+2.2% vs block_q5_K, 100% aligned, zero scale bit-twiddling!)
// Inside each lane (kh*16 + r), 16 unsigned 5-bit weights u5[0..15]:
//   ql[lane][0]: low4 of u5[0..3] in bits 0..3, low4 of u5[4..7] in bits 4..7
//   ql[lane][1]: low4 of u5[8..11] in bits 0..3, low4 of u5[12..15] in bits 4..7
//   qh[lane]:    16 high bits: bit b = high bit of u5[b] (unpacked via 2-op magic multiply!)
//   sc[r]:       uint8 6-bit scale for 32-col sub-block
//   m[r]:        uint8 6-bit min for 32-col sub-block
struct alignas(16) WTileQ5 {
    uint32_t ql[32][2]; // 256 bytes (uint2 coalesced per lane)
    uint16_t qh[32];    //  64 bytes (uint16 coalesced per lane)
    uint8_t  sc[16];    //  16 bytes
    uint8_t  m[16];     //  16 bytes
};
static_assert(sizeof(WTileQ5) == 352, "WTileQ5 must be 352 bytes");

// Q4_K -> WTileQ4K: 288 bytes per 16x32 tile + side half2 dm_super[row_tiles * 16 * (cols/256)]
// Total = 296 bytes / 512 weights (+2.8% vs block_q4_K, 100% aligned, zero scale bit-twiddling!)
// Inside each lane (kh*16 + r), 16 unsigned 4-bit weights u4[0..15]:
//   ql[lane][0]: low4 of u4[0..3] in bits 0..3, low4 of u4[4..7] in bits 4..7
//   ql[lane][1]: low4 of u4[8..11] in bits 0..3, low4 of u4[12..15] in bits 4..7
//   sc[r]:       uint8 6-bit scale for 32-col sub-block
//   m[r]:        uint8 6-bit min for 32-col sub-block
struct alignas(16) WTileQ4K {
    uint32_t ql[32][2]; // 256 bytes (uint2 coalesced per lane)
    uint8_t  sc[16];    //  16 bytes
    uint8_t  m[16];     //  16 bytes
};
static_assert(sizeof(WTileQ4K) == 288, "WTileQ4K must be 288 bytes");

// Q4_0 -> WTileQ4_0: 288 bytes per 16x32 tile (0.0% VRAM overhead vs block_q4_0, zero super_scale!)
// Inside each lane (kh*16 + r), 16 unsigned 4-bit weights u4[0..15] (val = (u4 - 8) * d):
//   qs[lane][0]: low4 of u4[0..3] in bits 0..3, low4 of u4[4..7] in bits 4..7
//   qs[lane][1]: low4 of u4[8..11] in bits 0..3, low4 of u4[12..15] in bits 4..7
//   d[r]:        FP16 scale per row
struct alignas(16) WTileQ4_0 {
    uint32_t qs[32][2]; // 256 bytes (uint2 coalesced per lane)
    __half   d[16];     //  32 bytes (FP16 scale per row)
};
static_assert(sizeof(WTileQ4_0) == 288, "WTileQ4_0 must be 288 bytes");

enum class WTileKind : uint8_t {
    RAW_F32   = 0,
    RAW_F16   = 1,
    RAW_BF16  = 2,
    RAW_Q6_K  = 3, // Used only for token_embd row lookup
    TILE_Q8   = 4,
    TILE_Q6   = 5,
    TILE_Q5   = 6,
    TILE_Q4K  = 7,
    TILE_Q4_0 = 8,
};

struct WTileMatrix {
    void *    tiles       = nullptr; // Device pointer to WTileQ8 / WTileQ6 / WTileQ5 / WTileQ4K / WTileQ4_0 array
    void *    super_scale = nullptr; // Device pointer to __half (Q6) or __half2 (Q5/Q4K), nullptr for Q8/Q4_0
    WTileKind kind        = WTileKind::TILE_Q8;
    int32_t   rows        = 0;       // Logical output rows
    int32_t   rows_pad    = 0;       // Padded to multiple of 16
    int32_t   cols        = 0;       // Logical input cols (multiple of 32)
    int32_t   depth       = 1;       // 1 for 2D, 256 for MoE 3D
    int32_t   super_cols  = 0;       // Number of super-scale entries per row (cols / 256, or 1 if cols < 256)
    size_t    tiles_bytes = 0;       // Total bytes of `tiles`
    size_t    scale_bytes = 0;       // Total bytes of `super_scale`
    size_t    expert_tile_stride  = 0; // Byte stride per expert in `tiles`
    size_t    expert_scale_stride = 0; // Byte stride per expert in `super_scale`
};

// Source descriptor for repacking one slice of a GGUF 2D matrix into WTile format.
struct RepackSource {
    const uint8_t * data     = nullptr;
    GgmlType        type     = GgmlType::Q8_0;
    int32_t         src_cols = 0;
    int32_t         src_rows = 0;
    // Row selection: if row_indices is non-empty, picks those rows; else [row_start, row_start + row_count)
    int32_t              row_start = 0;
    int32_t              row_count = 0;
    std::vector<int32_t> row_indices;
    // Col selection: if col_block_indices is non-empty, picks 128-col head blocks; else [col_start, col_start + col_count)
    int32_t              col_start = 0;
    int32_t              col_count = 0; // must be multiple of 32
    std::vector<int32_t> col_head_indices; // each index h selects cols [h*128 .. h*128 + 127]
};

struct PackedHostBuffer {
    WTileKind            kind       = WTileKind::TILE_Q8;
    int32_t              rows       = 0;
    int32_t              rows_pad   = 0;
    int32_t              cols       = 0;
    int32_t              depth      = 1;
    int32_t              super_cols = 0;
    size_t               expert_tile_stride  = 0;
    size_t               expert_scale_stride = 0;
    std::vector<uint8_t> tiles;
    std::vector<uint8_t> super_scale;
};

// Repack one or more vertically-concatenated 2D sources (e.g., [Q|K|V] or [QKVZ|BA]) into a single WTile buffer.
// All sources must share the same GgmlType and the same output `cols`.
PackedHostBuffer repack_2d_to_wtile(const std::vector<RepackSource> & sources, int num_threads = 6);

// Repack 3D MoE experts [src_cols, src_rows, n_experts] into WTile buffer:
//   - For Gate+Up fused: pass both gate_data and up_data (must have same GgmlType); packs [Gate_slice | Up_slice] per expert.
//   - For Down: pass down_data and up_data=nullptr with col_start/col_count slicing along src_cols.
PackedHostBuffer repack_moe_3d_to_wtile(const uint8_t * primary_data,
                                        const uint8_t * secondary_data, // optional Up tensor for fused Gate+Up
                                        GgmlType        type,
                                        int32_t         src_cols,
                                        int32_t         src_rows,
                                        int32_t         n_experts,
                                        int32_t         row_start,
                                        int32_t         row_count,
                                        int32_t         col_start,
                                        int32_t         col_count,
                                        int             num_threads = 6);

// CPU reference dequantization of a packed WTile buffer into row-major FP32 [rows, cols] (for unit testing).
void dequantize_wtile_cpu(const PackedHostBuffer & buf, float * out_f32, int32_t expert_idx = 0);

// Self-test comparing WTileQ8 / WTileQ6 / WTileQ5 / WTileQ4K / WTileQ4_0 against raw GGUF block dequantization.
bool run_wtile_self_test();

// GPU self-test verifying WTileQ4K & WTileQ4_0 GEMV/Split-K/K4/WMMA/MoE/SharedExp kernels on all visible GPUs.
bool run_wtile_gpu_self_test();

} // namespace qwen4
