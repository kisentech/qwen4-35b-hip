#include "qwen4/wtile.hpp"
#include "qwen4/config.hpp"
#include "qwen4/hip_utils.hpp"
#include "qwen4/kernels.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

namespace qwen4 {

namespace {

inline float half_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline uint16_t half_raw(__half h) {
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

inline __half raw_to_half(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

// Extract 16 consecutive u6 values [0..63] and sub-block-16 scale from a block_q6_K at offset sub16 (0..15).
inline void extract_q6_k_sub16(const block_q6_K & blk, int sub16, uint8_t u6[16], int8_t & sc_out) {
    const int n    = sub16 >> 3;        // 0 or 1
    const int rem  = (sub16 & 7) << 4;  // 0, 16, ..., 112
    const int quad = rem >> 5;          // 0..3
    const int l0   = rem & 31;          // 0 or 16
    const uint8_t * ql = blk.ql + n * 64;
    const uint8_t * qh = blk.qh + n * 32;
    sc_out = blk.scales[sub16];

    for (int i = 0; i < 16; ++i) {
        const int l = l0 + i;
        uint8_t v = 0;
        switch (quad) {
            case 0: v = static_cast<uint8_t>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)); break;
            case 1: v = static_cast<uint8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)); break;
            case 2: v = static_cast<uint8_t>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)); break;
            case 3: v = static_cast<uint8_t>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)); break;
        }
        u6[i] = v;
    }
}

// Pack 16 u6 values into (ql0, ql1, qh) matching our 4-op GPU unpacker.
inline void pack_q6_lane(const uint8_t u6[16], uint32_t & ql0, uint32_t & ql1, uint32_t & qh) {
    ql0 = 0; ql1 = 0; qh = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (u6[i +  0] & 0x0Fu) | ((u6[i +  4] & 0x0Fu) << 4);
        const uint32_t b1 = (u6[i +  8] & 0x0Fu) | ((u6[i + 12] & 0x0Fu) << 4);
        const uint32_t bh = ((u6[i +  0] >> 4) & 3u)
                          | (((u6[i +  4] >> 4) & 3u) << 2)
                          | (((u6[i +  8] >> 4) & 3u) << 4)
                          | (((u6[i + 12] >> 4) & 3u) << 6);
        ql0 |= b0 << (8 * i);
        ql1 |= b1 << (8 * i);
        qh  |= bh << (8 * i);
    }
}

// Extract 16 consecutive u5 values [0..31] from a block_q5_K at (sub32 in 0..7, kh in 0..1).
inline void extract_q5_k_half(const block_q5_K & blk, int sub32, int kh, uint8_t u5[16]) {
    const int j   = sub32 >> 1; // 0..3
    const int sub = sub32 & 1;  // 0 or 1
    const uint8_t * qs = blk.qs + j * 32;
    const int l0  = kh * 16;
    for (int i = 0; i < 16; ++i) {
        const int l = l0 + i;
        const uint8_t lo = (sub == 0) ? (qs[l] & 0x0Fu) : (qs[l] >> 4);
        const uint8_t hi = (blk.qh[l] >> sub32) & 1u;
        u5[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

// Pack 16 u5 values into (ql0, ql1, qh16) matching our 2-op magic-multiply GPU unpacker.
inline void pack_q5_lane(const uint8_t u5[16], uint32_t & ql0, uint32_t & ql1, uint16_t & qh16) {
    ql0 = 0; ql1 = 0; qh16 = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (u5[i +  0] & 0x0Fu) | ((u5[i +  4] & 0x0Fu) << 4);
        const uint32_t b1 = (u5[i +  8] & 0x0Fu) | ((u5[i + 12] & 0x0Fu) << 4);
        ql0 |= b0 << (8 * i);
        ql1 |= b1 << (8 * i);
    }
    for (int i = 0; i < 16; ++i) {
        if ((u5[i] >> 4) & 1u) {
            qh16 |= static_cast<uint16_t>(1u << i);
        }
    }
}

// Extract 16 consecutive u4 values [0..15] from a block_q4_K at (sub32 in 0..7, kh in 0..1).
inline void extract_q4_k_half(const block_q4_K & blk, int sub32, int kh, uint8_t u4[16]) {
    const int j   = sub32 >> 1; // 0..3
    const int sub = sub32 & 1;  // 0 or 1
    const uint8_t * qs = blk.qs + j * 32;
    const int l0  = kh * 16;
    for (int i = 0; i < 16; ++i) {
        const int l = l0 + i;
        u4[i] = (sub == 0) ? static_cast<uint8_t>(qs[l] & 0x0Fu) : static_cast<uint8_t>(qs[l] >> 4);
    }
}

// Pack 16 u4 values into (ql0, ql1): low4 = [0..3]/[8..11], high4 = [4..7]/[12..15].
inline void pack_q4_lane(const uint8_t u4[16], uint32_t & ql0, uint32_t & ql1) {
    ql0 = 0; ql1 = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (u4[i +  0] & 0x0Fu) | ((u4[i +  4] & 0x0Fu) << 4);
        const uint32_t b1 = (u4[i +  8] & 0x0Fu) | ((u4[i + 12] & 0x0Fu) << 4);
        ql0 |= b0 << (8 * i);
        ql1 |= b1 << (8 * i);
    }
}

// Helper to resolve source row for a logical output row across concatenated RepackSources.
struct FlatRowRef {
    const RepackSource * src;
    int32_t              src_row; // -1 for zero-padded row
};

// Pack a single 2D matrix (given explicit row refs and col mapping) into destination buffers.
void pack_2d_slice(const std::vector<FlatRowRef> & row_refs,
                   const std::vector<int32_t> & col_k32_map, // for each output ct (32-col tile), original k32 index in src
                   GgmlType type,
                   int32_t rows_pad,
                   int32_t cols,
                   int32_t super_cols,
                   uint8_t * dst_tiles,
                   uint8_t * dst_scale,
                   int rt_beg,
                   int rt_end) {
    const int32_t n_ct = cols / kWTileCols;

    if (type == GgmlType::Q8_0) {
        auto * tiles = reinterpret_cast<WTileQ8 *>(dst_tiles);
        for (int rt = rt_beg; rt < rt_end; ++rt) {
            for (int ct = 0; ct < n_ct; ++ct) {
                WTileQ8 & tile = tiles[static_cast<size_t>(rt) * n_ct + ct];
                std::memset(&tile, 0, sizeof(tile));
                const int32_t src_ct = col_k32_map[ct];
                for (int r = 0; r < kWTileRows; ++r) {
                    const auto & ref = row_refs[rt * kWTileRows + r];
                    if (ref.src_row < 0) continue;
                    const int32_t src_nblk = ref.src->src_cols / QK8_0;
                    const auto * src_blks = reinterpret_cast<const block_q8_0 *>(ref.src->data)
                                          + static_cast<size_t>(ref.src_row) * src_nblk;
                    const block_q8_0 & blk = src_blks[src_ct];
                    tile.d[r] = blk.d;
                    std::memcpy(tile.qs[0 * 16 + r], blk.qs +  0, 16);
                    std::memcpy(tile.qs[1 * 16 + r], blk.qs + 16, 16);
                }
            }
        }
    } else if (type == GgmlType::Q6_K) {
        auto * tiles = reinterpret_cast<WTileQ6 *>(dst_tiles);
        auto * d_sup = reinterpret_cast<__half *>(dst_scale);
        for (int rt = rt_beg; rt < rt_end; ++rt) {
            for (int ct = 0; ct < n_ct; ++ct) {
                WTileQ6 & tile = tiles[static_cast<size_t>(rt) * n_ct + ct];
                std::memset(&tile, 0, sizeof(tile));
                const int32_t src_ct     = col_k32_map[ct];
                const int32_t src_sb     = src_ct >> 3;      // block_q6_K index
                const int32_t src_sub32  = src_ct & 7;       // 0..7
                const int32_t out_sb     = ct >> 3;

                for (int r = 0; r < kWTileRows; ++r) {
                    const auto & ref = row_refs[rt * kWTileRows + r];
                    if (ref.src_row < 0) continue;
                    const int32_t src_nsb = ref.src->src_cols / QK_K;
                    const auto * src_blks = reinterpret_cast<const block_q6_K *>(ref.src->data)
                                          + static_cast<size_t>(ref.src_row) * src_nsb;
                    const block_q6_K & blk = src_blks[src_sb];

                    if ((ct & 7) == 0) {
                        d_sup[static_cast<size_t>(rt * kWTileRows + r) * super_cols + out_sb] = blk.d;
                    }
                    for (int kh = 0; kh < 2; ++kh) {
                        uint8_t u6[16];
                        int8_t  sc = 0;
                        extract_q6_k_sub16(blk, src_sub32 * 2 + kh, u6, sc);
                        const int lane = kh * 16 + r;
                        pack_q6_lane(u6, tile.ql[lane][0], tile.ql[lane][1], tile.qh[lane]);
                        tile.sc[lane] = sc;
                    }
                }
            }
        }
    } else if (type == GgmlType::Q5_K) {
        auto * tiles  = reinterpret_cast<WTileQ5 *>(dst_tiles);
        auto * dm_sup = reinterpret_cast<__half2 *>(dst_scale);
        for (int rt = rt_beg; rt < rt_end; ++rt) {
            for (int ct = 0; ct < n_ct; ++ct) {
                WTileQ5 & tile = tiles[static_cast<size_t>(rt) * n_ct + ct];
                std::memset(&tile, 0, sizeof(tile));
                const int32_t src_ct    = col_k32_map[ct];
                const int32_t src_sb    = src_ct >> 3;
                const int32_t src_sub32 = src_ct & 7;
                const int32_t out_sb    = ct >> 3;

                for (int r = 0; r < kWTileRows; ++r) {
                    const auto & ref = row_refs[rt * kWTileRows + r];
                    if (ref.src_row < 0) continue;
                    const int32_t src_nsb = ref.src->src_cols / QK_K;
                    const auto * src_blks = reinterpret_cast<const block_q5_K *>(ref.src->data)
                                          + static_cast<size_t>(ref.src_row) * src_nsb;
                    const block_q5_K & blk = src_blks[src_sb];

                    if ((ct & 7) == 0) {
                        uint16_t raw_dm[2] = { half_raw(blk.d), half_raw(blk.dmin) };
                        std::memcpy(&dm_sup[static_cast<size_t>(rt * kWTileRows + r) * super_cols + out_sb], raw_dm, 4);
                    }
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4(src_sub32, blk.scales, sc, m);
                    tile.sc[r] = sc;
                    tile.m[r]  = m;
                    for (int kh = 0; kh < 2; ++kh) {
                        uint8_t u5[16];
                        extract_q5_k_half(blk, src_sub32, kh, u5);
                        const int lane = kh * 16 + r;
                        pack_q5_lane(u5, tile.ql[lane][0], tile.ql[lane][1], tile.qh[lane]);
                    }
                }
            }
        }
    } else if (type == GgmlType::Q4_K) {
        auto * tiles  = reinterpret_cast<WTileQ4K *>(dst_tiles);
        auto * dm_sup = reinterpret_cast<__half2 *>(dst_scale);
        for (int rt = rt_beg; rt < rt_end; ++rt) {
            for (int ct = 0; ct < n_ct; ++ct) {
                WTileQ4K & tile = tiles[static_cast<size_t>(rt) * n_ct + ct];
                std::memset(&tile, 0, sizeof(tile));
                const int32_t src_ct    = col_k32_map[ct];
                const int32_t src_sb    = src_ct >> 3;
                const int32_t src_sub32 = src_ct & 7;
                const int32_t out_sb    = ct >> 3;

                for (int r = 0; r < kWTileRows; ++r) {
                    const auto & ref = row_refs[rt * kWTileRows + r];
                    if (ref.src_row < 0) continue;
                    const int32_t src_nsb = ref.src->src_cols / QK_K;
                    const auto * src_blks = reinterpret_cast<const block_q4_K *>(ref.src->data)
                                          + static_cast<size_t>(ref.src_row) * src_nsb;
                    const block_q4_K & blk = src_blks[src_sb];

                    if ((ct & 7) == 0) {
                        uint16_t raw_dm[2] = { half_raw(blk.d), half_raw(blk.dmin) };
                        std::memcpy(&dm_sup[static_cast<size_t>(rt * kWTileRows + r) * super_cols + out_sb], raw_dm, 4);
                    }
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4(src_sub32, blk.scales, sc, m);
                    tile.sc[r] = sc;
                    tile.m[r]  = m;
                    for (int kh = 0; kh < 2; ++kh) {
                        uint8_t u4[16];
                        extract_q4_k_half(blk, src_sub32, kh, u4);
                        const int lane = kh * 16 + r;
                        pack_q4_lane(u4, tile.ql[lane][0], tile.ql[lane][1]);
                    }
                }
            }
        }
    } else if (type == GgmlType::Q4_0) {
        auto * tiles = reinterpret_cast<WTileQ4_0 *>(dst_tiles);
        for (int rt = rt_beg; rt < rt_end; ++rt) {
            for (int ct = 0; ct < n_ct; ++ct) {
                WTileQ4_0 & tile = tiles[static_cast<size_t>(rt) * n_ct + ct];
                std::memset(&tile, 0, sizeof(tile));
                const int32_t src_ct = col_k32_map[ct];
                for (int r = 0; r < kWTileRows; ++r) {
                    const auto & ref = row_refs[rt * kWTileRows + r];
                    if (ref.src_row < 0) continue;
                    const int32_t src_nblk = ref.src->src_cols / QK4_0;
                    const auto * src_blks = reinterpret_cast<const block_q4_0 *>(ref.src->data)
                                          + static_cast<size_t>(ref.src_row) * src_nblk;
                    const block_q4_0 & blk = src_blks[src_ct];
                    tile.d[r] = blk.d;
                    for (int kh = 0; kh < 2; ++kh) {
                        uint8_t u4[16];
                        for (int i = 0; i < 16; ++i) {
                            u4[i] = (kh == 0) ? static_cast<uint8_t>(blk.qs[i] & 0x0Fu)
                                              : static_cast<uint8_t>(blk.qs[i] >> 4);
                        }
                        const int lane = kh * 16 + r;
                        pack_q4_lane(u4, tile.qs[lane][0], tile.qs[lane][1]);
                    }
                }
            }
        }
    }
    (void) rows_pad;
}

} // namespace

PackedHostBuffer repack_2d_to_wtile(const std::vector<RepackSource> & sources, int num_threads) {
    assert(!sources.empty());
    const GgmlType type = sources[0].type;

    // Build column 32-element tile map from source 0 (all sources share same output cols)
    std::vector<int32_t> col_k32_map;
    if (!sources[0].col_head_indices.empty()) {
        for (int32_t h : sources[0].col_head_indices) {
            const int32_t base_ct = (h * 128) / kWTileCols;
            for (int c = 0; c < 4; ++c) col_k32_map.push_back(base_ct + c);
        }
    } else {
        const int32_t col_start = sources[0].col_start;
        const int32_t col_count = sources[0].col_count > 0 ? sources[0].col_count : sources[0].src_cols;
        assert(col_start % kWTileCols == 0 && col_count % kWTileCols == 0);
        for (int32_t c = 0; c < col_count / kWTileCols; ++c) {
            col_k32_map.push_back(col_start / kWTileCols + c);
        }
    }

    const int32_t cols = static_cast<int32_t>(col_k32_map.size()) * kWTileCols;
    const int32_t n_ct = static_cast<int32_t>(col_k32_map.size());

    // Verify super-block alignment invariant for Q6_K / Q5_K / Q4_K
    if (type == GgmlType::Q6_K || type == GgmlType::Q5_K || type == GgmlType::Q4_K) {
        for (int ct = 0; ct < n_ct; ++ct) {
            assert((col_k32_map[ct] >> 3) == (col_k32_map[(ct & ~7)] >> 3) &&
                   "WTile super-block crossing within 8-tile group not allowed");
        }
    }

    // Build row reference list across all concatenated sources
    std::vector<FlatRowRef> row_refs;
    for (const auto & s : sources) {
        assert(s.type == type);
        if (!s.row_indices.empty()) {
            for (int32_t r : s.row_indices) row_refs.push_back({ &s, r });
        } else {
            const int32_t rc = s.row_count > 0 ? s.row_count : s.src_rows;
            for (int32_t r = 0; r < rc; ++r) row_refs.push_back({ &s, s.row_start + r });
        }
    }

    const int32_t rows     = static_cast<int32_t>(row_refs.size());
    const int32_t rows_pad = (rows + kWTileRows - 1) & ~(kWTileRows - 1);
    while (static_cast<int32_t>(row_refs.size()) < rows_pad) {
        row_refs.push_back({ nullptr, -1 });
    }

    const int32_t n_rt       = rows_pad / kWTileRows;
    const int32_t super_cols = (cols + QK_K - 1) / QK_K;

    PackedHostBuffer out;
    out.rows       = rows;
    out.rows_pad   = rows_pad;
    out.cols       = cols;
    out.depth      = 1;
    out.super_cols = super_cols;

    size_t tile_sz = 0;
    size_t scale_elem_sz = 0;
    if (type == GgmlType::Q8_0) {
        out.kind = WTileKind::TILE_Q8;
        tile_sz  = sizeof(WTileQ8);
    } else if (type == GgmlType::Q6_K) {
        out.kind      = WTileKind::TILE_Q6;
        tile_sz       = sizeof(WTileQ6);
        scale_elem_sz = sizeof(__half);
    } else if (type == GgmlType::Q5_K) {
        out.kind      = WTileKind::TILE_Q5;
        tile_sz       = sizeof(WTileQ5);
        scale_elem_sz = sizeof(__half2);
    } else if (type == GgmlType::Q4_K) {
        out.kind      = WTileKind::TILE_Q4K;
        tile_sz       = sizeof(WTileQ4K);
        scale_elem_sz = sizeof(__half2);
    } else if (type == GgmlType::Q4_0) {
        out.kind = WTileKind::TILE_Q4_0;
        tile_sz  = sizeof(WTileQ4_0);
    } else {
        std::fprintf(stderr, "repack_2d_to_wtile: unsupported type %s\n", ggml_type_name(type));
        std::exit(1);
    }

    out.expert_tile_stride  = static_cast<size_t>(n_rt) * n_ct * tile_sz;
    out.expert_scale_stride = static_cast<size_t>(rows_pad) * super_cols * scale_elem_sz;
    out.tiles.resize(out.expert_tile_stride);
    if (out.expert_scale_stride > 0) {
        out.super_scale.resize(out.expert_scale_stride, 0);
    }

    const int nt = std::max(1, std::min(num_threads, n_rt));
    if (nt == 1 || n_rt < 32) {
        pack_2d_slice(row_refs, col_k32_map, type, rows_pad, cols, super_cols,
                      out.tiles.data(), out.super_scale.data(), 0, n_rt);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            const int b = (n_rt * t) / nt;
            const int e = (n_rt * (t + 1)) / nt;
            pool.emplace_back([&, b, e]() {
                pack_2d_slice(row_refs, col_k32_map, type, rows_pad, cols, super_cols,
                              out.tiles.data(), out.super_scale.data(), b, e);
            });
        }
        for (auto & th : pool) th.join();
    }
    return out;
}

PackedHostBuffer repack_moe_3d_to_wtile(const uint8_t * primary_data,
                                        const uint8_t * secondary_data,
                                        GgmlType        type,
                                        int32_t         src_cols,
                                        int32_t         src_rows,
                                        int32_t         n_experts,
                                        int32_t         row_start,
                                        int32_t         row_count,
                                        int32_t         col_start,
                                        int32_t         col_count,
                                        int             num_threads) {
    assert(col_start % kWTileCols == 0 && col_count % kWTileCols == 0);
    const int32_t n_ct = col_count / kWTileCols;
    std::vector<int32_t> col_k32_map(n_ct);
    for (int c = 0; c < n_ct; ++c) col_k32_map[c] = col_start / kWTileCols + c;

    if (type == GgmlType::Q6_K || type == GgmlType::Q5_K || type == GgmlType::Q4_K) {
        for (int ct = 0; ct < n_ct; ++ct) {
            assert((col_k32_map[ct] >> 3) == (col_k32_map[(ct & ~7)] >> 3) &&
                   "MoE WTile super-block crossing within 8-tile group not allowed");
        }
    }

    const bool    fused    = (secondary_data != nullptr);
    const int32_t out_rows = fused ? (row_count * 2) : row_count;
    const int32_t rows_pad = (out_rows + kWTileRows - 1) & ~(kWTileRows - 1);
    const int32_t n_rt     = rows_pad / kWTileRows;
    const int32_t super_cols = (col_count + QK_K - 1) / QK_K;

    size_t tile_sz = 0, scale_elem_sz = 0;
    PackedHostBuffer out;
    out.rows       = out_rows;
    out.rows_pad   = rows_pad;
    out.cols       = col_count;
    out.depth      = n_experts;
    out.super_cols = super_cols;

    if (type == GgmlType::Q8_0) {
        out.kind = WTileKind::TILE_Q8; tile_sz = sizeof(WTileQ8);
    } else if (type == GgmlType::Q6_K) {
        out.kind = WTileKind::TILE_Q6; tile_sz = sizeof(WTileQ6); scale_elem_sz = sizeof(__half);
    } else if (type == GgmlType::Q5_K) {
        out.kind = WTileKind::TILE_Q5; tile_sz = sizeof(WTileQ5); scale_elem_sz = sizeof(__half2);
    } else if (type == GgmlType::Q4_K) {
        out.kind = WTileKind::TILE_Q4K; tile_sz = sizeof(WTileQ4K); scale_elem_sz = sizeof(__half2);
    } else if (type == GgmlType::Q4_0) {
        out.kind = WTileKind::TILE_Q4_0; tile_sz = sizeof(WTileQ4_0);
    } else {
        std::fprintf(stderr, "repack_moe_3d_to_wtile: unsupported type %s\n", ggml_type_name(type));
        std::exit(1);
    }

    out.expert_tile_stride  = static_cast<size_t>(n_rt) * n_ct * tile_sz;
    out.expert_scale_stride = static_cast<size_t>(rows_pad) * super_cols * scale_elem_sz;
    out.tiles.resize(out.expert_tile_stride * n_experts);
    if (out.expert_scale_stride > 0) {
        out.super_scale.resize(out.expert_scale_stride * n_experts, 0);
    }

    const size_t src_exp_bytes = (static_cast<size_t>(src_cols) / ggml_type_block_size(type))
                               * ggml_type_byte_size(type) * src_rows;

    const int nt = std::max(1, std::min(num_threads, n_experts));
    auto worker = [&](int e_beg, int e_end) {
        RepackSource s0{}, s1{};
        s0.type = type; s0.src_cols = src_cols; s0.src_rows = src_rows;
        s1.type = type; s1.src_cols = src_cols; s1.src_rows = src_rows;

        std::vector<FlatRowRef> row_refs(rows_pad, { nullptr, -1 });
        for (int r = 0; r < row_count; ++r) {
            row_refs[r] = { &s0, row_start + r };
        }
        if (fused) {
            for (int r = 0; r < row_count; ++r) {
                row_refs[row_count + r] = { &s1, row_start + r };
            }
        }

        for (int e = e_beg; e < e_end; ++e) {
            s0.data = primary_data + static_cast<size_t>(e) * src_exp_bytes;
            if (fused) s1.data = secondary_data + static_cast<size_t>(e) * src_exp_bytes;
            uint8_t * dt = out.tiles.data() + static_cast<size_t>(e) * out.expert_tile_stride;
            uint8_t * ds = out.super_scale.empty()
                               ? nullptr
                               : (out.super_scale.data() + static_cast<size_t>(e) * out.expert_scale_stride);
            pack_2d_slice(row_refs, col_k32_map, type, rows_pad, col_count, super_cols,
                          dt, ds, 0, n_rt);
        }
    };

    if (nt == 1) {
        worker(0, n_experts);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            const int b = (n_experts * t) / nt;
            const int e = (n_experts * (t + 1)) / nt;
            pool.emplace_back(worker, b, e);
        }
        for (auto & th : pool) th.join();
    }
    return out;
}

void dequantize_wtile_cpu(const PackedHostBuffer & buf, float * out_f32, int32_t expert_idx) {
    const int32_t n_rt = buf.rows_pad / kWTileRows;
    const int32_t n_ct = buf.cols / kWTileCols;
    const uint8_t * tbase = buf.tiles.data() + static_cast<size_t>(expert_idx) * buf.expert_tile_stride;
    const uint8_t * sbase = buf.super_scale.empty()
                                ? nullptr
                                : (buf.super_scale.data() + static_cast<size_t>(expert_idx) * buf.expert_scale_stride);

    for (int rt = 0; rt < n_rt; ++rt) {
        for (int ct = 0; ct < n_ct; ++ct) {
            for (int r = 0; r < kWTileRows; ++r) {
                const int row = rt * kWTileRows + r;
                if (row >= buf.rows) continue;
                float * dst = out_f32 + static_cast<size_t>(row) * buf.cols + ct * kWTileCols;

                if (buf.kind == WTileKind::TILE_Q8) {
                    const auto & tile = reinterpret_cast<const WTileQ8 *>(tbase)[static_cast<size_t>(rt) * n_ct + ct];
                    const float d = half_to_f32(half_raw(tile.d[r]));
                    for (int kh = 0; kh < 2; ++kh) {
                        for (int i = 0; i < 16; ++i) {
                            dst[kh * 16 + i] = d * static_cast<float>(tile.qs[kh * 16 + r][i]);
                        }
                    }
                } else if (buf.kind == WTileKind::TILE_Q6) {
                    const auto & tile = reinterpret_cast<const WTileQ6 *>(tbase)[static_cast<size_t>(rt) * n_ct + ct];
                    const auto * d_sup = reinterpret_cast<const __half *>(sbase);
                    const float d = half_to_f32(half_raw(d_sup[static_cast<size_t>(row) * buf.super_cols + (ct >> 3)]));
                    for (int kh = 0; kh < 2; ++kh) {
                        const int lane = kh * 16 + r;
                        const float sc = d * static_cast<float>(tile.sc[lane]);
                        const uint32_t ql0 = tile.ql[lane][0];
                        const uint32_t ql1 = tile.ql[lane][1];
                        const uint32_t qh  = tile.qh[lane];
                        for (int i = 0; i < 4; ++i) {
                            const int q0 = static_cast<int>(((ql0 >> (8 * i)) & 0x0Fu) | ((((qh >> (8 * i)) >> 0) & 3u) << 4)) - 32;
                            const int q1 = static_cast<int>((((ql0 >> (8 * i)) >> 4) & 0x0Fu) | ((((qh >> (8 * i)) >> 2) & 3u) << 4)) - 32;
                            const int q2 = static_cast<int>(((ql1 >> (8 * i)) & 0x0Fu) | ((((qh >> (8 * i)) >> 4) & 3u) << 4)) - 32;
                            const int q3 = static_cast<int>((((ql1 >> (8 * i)) >> 4) & 0x0Fu) | ((((qh >> (8 * i)) >> 6) & 3u) << 4)) - 32;
                            dst[kh * 16 + i +  0] = sc * q0;
                            dst[kh * 16 + i +  4] = sc * q1;
                            dst[kh * 16 + i +  8] = sc * q2;
                            dst[kh * 16 + i + 12] = sc * q3;
                        }
                    }
                } else if (buf.kind == WTileKind::TILE_Q5) {
                    const auto & tile = reinterpret_cast<const WTileQ5 *>(tbase)[static_cast<size_t>(rt) * n_ct + ct];
                    const auto * dm_sup = reinterpret_cast<const __half2 *>(sbase);
                    uint16_t raw_dm[2];
                    std::memcpy(raw_dm, &dm_sup[static_cast<size_t>(row) * buf.super_cols + (ct >> 3)], 4);
                    const float d    = half_to_f32(raw_dm[0]);
                    const float dmin = half_to_f32(raw_dm[1]);
                    const float dsc  = d * static_cast<float>(tile.sc[r]);
                    const float dm   = dmin * static_cast<float>(tile.m[r]);
                    for (int kh = 0; kh < 2; ++kh) {
                        const int lane = kh * 16 + r;
                        const uint32_t ql0 = tile.ql[lane][0];
                        const uint32_t ql1 = tile.ql[lane][1];
                        const uint16_t h16 = tile.qh[lane];
                        for (int i = 0; i < 4; ++i) {
                            const int q0 = static_cast<int>(((ql0 >> (8 * i)) & 0x0Fu) | (((h16 >> (i +  0)) & 1u) << 4));
                            const int q1 = static_cast<int>((((ql0 >> (8 * i)) >> 4) & 0x0Fu) | (((h16 >> (i +  4)) & 1u) << 4));
                            const int q2 = static_cast<int>(((ql1 >> (8 * i)) & 0x0Fu) | (((h16 >> (i +  8)) & 1u) << 4));
                            const int q3 = static_cast<int>((((ql1 >> (8 * i)) >> 4) & 0x0Fu) | (((h16 >> (i + 12)) & 1u) << 4));
                            dst[kh * 16 + i +  0] = dsc * q0 - dm;
                            dst[kh * 16 + i +  4] = dsc * q1 - dm;
                            dst[kh * 16 + i +  8] = dsc * q2 - dm;
                            dst[kh * 16 + i + 12] = dsc * q3 - dm;
                        }
                    }
                } else if (buf.kind == WTileKind::TILE_Q4K) {
                    const auto & tile = reinterpret_cast<const WTileQ4K *>(tbase)[static_cast<size_t>(rt) * n_ct + ct];
                    const auto * dm_sup = reinterpret_cast<const __half2 *>(sbase);
                    uint16_t raw_dm[2];
                    std::memcpy(raw_dm, &dm_sup[static_cast<size_t>(row) * buf.super_cols + (ct >> 3)], 4);
                    const float d    = half_to_f32(raw_dm[0]);
                    const float dmin = half_to_f32(raw_dm[1]);
                    const float dsc  = d * static_cast<float>(tile.sc[r]);
                    const float dm   = dmin * static_cast<float>(tile.m[r]);
                    for (int kh = 0; kh < 2; ++kh) {
                        const int lane = kh * 16 + r;
                        const uint32_t ql0 = tile.ql[lane][0];
                        const uint32_t ql1 = tile.ql[lane][1];
                        for (int i = 0; i < 4; ++i) {
                            const int q0 = static_cast<int>((ql0 >> (8 * i)) & 0x0Fu);
                            const int q1 = static_cast<int>(((ql0 >> (8 * i)) >> 4) & 0x0Fu);
                            const int q2 = static_cast<int>((ql1 >> (8 * i)) & 0x0Fu);
                            const int q3 = static_cast<int>(((ql1 >> (8 * i)) >> 4) & 0x0Fu);
                            dst[kh * 16 + i +  0] = dsc * q0 - dm;
                            dst[kh * 16 + i +  4] = dsc * q1 - dm;
                            dst[kh * 16 + i +  8] = dsc * q2 - dm;
                            dst[kh * 16 + i + 12] = dsc * q3 - dm;
                        }
                    }
                } else if (buf.kind == WTileKind::TILE_Q4_0) {
                    const auto & tile = reinterpret_cast<const WTileQ4_0 *>(tbase)[static_cast<size_t>(rt) * n_ct + ct];
                    const float d = half_to_f32(half_raw(tile.d[r]));
                    for (int kh = 0; kh < 2; ++kh) {
                        const int lane = kh * 16 + r;
                        const uint32_t ql0 = tile.qs[lane][0];
                        const uint32_t ql1 = tile.qs[lane][1];
                        for (int i = 0; i < 4; ++i) {
                            const int q0 = static_cast<int>((ql0 >> (8 * i)) & 0x0Fu) - 8;
                            const int q1 = static_cast<int>(((ql0 >> (8 * i)) >> 4) & 0x0Fu) - 8;
                            const int q2 = static_cast<int>((ql1 >> (8 * i)) & 0x0Fu) - 8;
                            const int q3 = static_cast<int>(((ql1 >> (8 * i)) >> 4) & 0x0Fu) - 8;
                            dst[kh * 16 + i +  0] = d * q0;
                            dst[kh * 16 + i +  4] = d * q1;
                            dst[kh * 16 + i +  8] = d * q2;
                            dst[kh * 16 + i + 12] = d * q3;
                        }
                    }
                }
            }
        }
    }
}

bool run_wtile_self_test() {
    std::mt19937 rng(42);
    constexpr int32_t ROWS = 37; // non-multiple of 16 to test padding!
    constexpr int32_t COLS = 512;

    // 1. Q8_0 test
    {
        std::vector<block_q8_0> src(ROWS * (COLS / QK8_0));
        for (auto & b : src) {
            b.d = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 100 + 1) * 0.001f));
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        }
        RepackSource rs{};
        rs.data = reinterpret_cast<const uint8_t *>(src.data());
        rs.type = GgmlType::Q8_0; rs.src_cols = COLS; rs.src_rows = ROWS;
        auto packed = repack_2d_to_wtile({ rs }, 2);
        std::vector<float> got(ROWS * COLS);
        dequantize_wtile_cpu(packed, got.data());
        float max_err = 0.0f;
        for (int r = 0; r < ROWS; ++r) {
            for (int b = 0; b < COLS / QK8_0; ++b) {
                const auto & blk = src[r * (COLS / QK8_0) + b];
                const float d = half_to_f32(half_raw(blk.d));
                for (int i = 0; i < QK8_0; ++i) {
                    const float ref = d * static_cast<float>(blk.qs[i]);
                    max_err = std::max(max_err, std::fabs(ref - got[r * COLS + b * QK8_0 + i]));
                }
            }
        }
        if (max_err > 0.0f) {
            std::fprintf(stderr, "[wtile_test] Q8_0 FAILED max_err=%g\n", max_err);
            return false;
        }
    }

    // 2. Q6_K test (including 288:224 column split!)
    {
        std::vector<block_q6_K> src(ROWS * (COLS / QK_K));
        for (auto & b : src) {
            b.d = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 50 + 1) * 0.001f));
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(rng() & 0xFF);
            for (int i = 0; i < 64;  ++i) b.qh[i] = static_cast<uint8_t>(rng() & 0xFF);
            for (int i = 0; i < 16;  ++i) b.scales[i] = static_cast<int8_t>(static_cast<int>(rng() % 127) - 63);
        }
        // Reference full dequant
        std::vector<float> ref(ROWS * COLS);
        for (int r = 0; r < ROWS; ++r) {
            for (int sb = 0; sb < COLS / QK_K; ++sb) {
                const auto & blk = src[r * (COLS / QK_K) + sb];
                const float d = half_to_f32(half_raw(blk.d));
                for (int n = 0; n < 2; ++n) {
                    const uint8_t * ql = blk.ql + n * 64;
                    const uint8_t * qh = blk.qh + n * 32;
                    const int8_t  * sc = blk.scales + n * 8;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        float * y = ref.data() + r * COLS + sb * QK_K + n * 128;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                }
            }
        }
        // Split 288 + 224
        RepackSource rs0{}, rs1{};
        rs0.data = reinterpret_cast<const uint8_t *>(src.data());
        rs0.type = GgmlType::Q6_K; rs0.src_cols = COLS; rs0.src_rows = ROWS; rs0.col_start = 0; rs0.col_count = 288;
        rs1 = rs0; rs1.col_start = 288; rs1.col_count = 224;
        auto p0 = repack_2d_to_wtile({ rs0 }, 2);
        auto p1 = repack_2d_to_wtile({ rs1 }, 2);
        std::vector<float> g0(ROWS * 288), g1(ROWS * 224);
        dequantize_wtile_cpu(p0, g0.data());
        dequantize_wtile_cpu(p1, g1.data());
        float max_err = 0.0f;
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < 288; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + c] - g0[r * 288 + c]));
            for (int c = 0; c < 224; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + 288 + c] - g1[r * 224 + c]));
        }
        if (max_err > 0.0f) {
            std::fprintf(stderr, "[wtile_test] Q6_K FAILED max_err=%g\n", max_err);
            return false;
        }
    }

    // 3. Q5_K test (including 288:224 column split!)
    {
        std::vector<block_q5_K> src(ROWS * (COLS / QK_K));
        for (auto & b : src) {
            b.d    = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 50 + 1) * 0.001f));
            b.dmin = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 50 + 1) * 0.001f));
            for (int i = 0; i < 12;  ++i) b.scales[i] = static_cast<uint8_t>(rng() & 0xFF);
            for (int i = 0; i < 32;  ++i) b.qh[i]     = static_cast<uint8_t>(rng() & 0xFF);
            for (int i = 0; i < 128; ++i) b.qs[i]     = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<float> ref(ROWS * COLS);
        for (int r = 0; r < ROWS; ++r) {
            for (int sb = 0; sb < COLS / QK_K; ++sb) {
                const auto & blk = src[r * (COLS / QK_K) + sb];
                const float d    = half_to_f32(half_raw(blk.d));
                const float dmin = half_to_f32(half_raw(blk.dmin));
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(2 * j + 0, blk.scales, sc1, m1);
                    get_scale_min_k4(2 * j + 1, blk.scales, sc2, m2);
                    float * y = ref.data() + r * COLS + sb * QK_K + j * 64;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t ql = blk.qs[j * 32 + l];
                        const uint8_t q1 = static_cast<uint8_t>((ql & 0xF) | (((blk.qh[l] >> (2 * j + 0)) & 1u) << 4));
                        const uint8_t q2 = static_cast<uint8_t>((ql >> 4)  | (((blk.qh[l] >> (2 * j + 1)) & 1u) << 4));
                        y[l +  0] = d * sc1 * q1 - dmin * m1;
                        y[l + 32] = d * sc2 * q2 - dmin * m2;
                    }
                }
            }
        }
        RepackSource rs0{}, rs1{};
        rs0.data = reinterpret_cast<const uint8_t *>(src.data());
        rs0.type = GgmlType::Q5_K; rs0.src_cols = COLS; rs0.src_rows = ROWS; rs0.col_start = 0; rs0.col_count = 288;
        rs1 = rs0; rs1.col_start = 288; rs1.col_count = 224;
        auto p0 = repack_2d_to_wtile({ rs0 }, 2);
        auto p1 = repack_2d_to_wtile({ rs1 }, 2);
        std::vector<float> g0(ROWS * 288), g1(ROWS * 224);
        dequantize_wtile_cpu(p0, g0.data());
        dequantize_wtile_cpu(p1, g1.data());
        float max_err = 0.0f;
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < 288; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + c] - g0[r * 288 + c]));
            for (int c = 0; c < 224; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + 288 + c] - g1[r * 224 + c]));
        }
        if (max_err > 0.0f) {
            std::fprintf(stderr, "[wtile_test] Q5_K FAILED max_err=%g\n", max_err);
            return false;
        }
    }

    // 4. Q4_K test (including 288:224 column split!)
    {
        std::vector<block_q4_K> src(ROWS * (COLS / QK_K));
        for (auto & b : src) {
            b.d    = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 50 + 1) * 0.001f));
            b.dmin = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 50 + 1) * 0.001f));
            for (int i = 0; i < 12;  ++i) b.scales[i] = static_cast<uint8_t>(rng() & 0xFF);
            for (int i = 0; i < 128; ++i) b.qs[i]     = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<float> ref(ROWS * COLS);
        for (int r = 0; r < ROWS; ++r) {
            for (int sb = 0; sb < COLS / QK_K; ++sb) {
                const auto & blk = src[r * (COLS / QK_K) + sb];
                const float d    = half_to_f32(half_raw(blk.d));
                const float dmin = half_to_f32(half_raw(blk.dmin));
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(2 * j + 0, blk.scales, sc1, m1);
                    get_scale_min_k4(2 * j + 1, blk.scales, sc2, m2);
                    float * y = ref.data() + r * COLS + sb * QK_K + j * 64;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t ql = blk.qs[j * 32 + l];
                        y[l +  0] = d * sc1 * (ql & 0xF) - dmin * m1;
                        y[l + 32] = d * sc2 * (ql >> 4)  - dmin * m2;
                    }
                }
            }
        }
        RepackSource rs0{}, rs1{};
        rs0.data = reinterpret_cast<const uint8_t *>(src.data());
        rs0.type = GgmlType::Q4_K; rs0.src_cols = COLS; rs0.src_rows = ROWS; rs0.col_start = 0; rs0.col_count = 288;
        rs1 = rs0; rs1.col_start = 288; rs1.col_count = 224;
        auto p0 = repack_2d_to_wtile({ rs0 }, 2);
        auto p1 = repack_2d_to_wtile({ rs1 }, 2);
        std::vector<float> g0(ROWS * 288), g1(ROWS * 224);
        dequantize_wtile_cpu(p0, g0.data());
        dequantize_wtile_cpu(p1, g1.data());
        float max_err = 0.0f;
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < 288; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + c] - g0[r * 288 + c]));
            for (int c = 0; c < 224; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + 288 + c] - g1[r * 224 + c]));
        }
        if (max_err > 0.0f) {
            std::fprintf(stderr, "[wtile_test] Q4_K FAILED max_err=%g\n", max_err);
            return false;
        }
    }

    // 5. Q4_0 test (including 288:224 column split!)
    {
        std::vector<block_q4_0> src(ROWS * (COLS / QK4_0));
        for (auto & b : src) {
            b.d = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 100 + 1) * 0.001f));
            for (int i = 0; i < QK4_0 / 2; ++i) b.qs[i] = static_cast<uint8_t>(rng() & 0xFF);
        }
        std::vector<float> ref(ROWS * COLS);
        for (int r = 0; r < ROWS; ++r) {
            for (int b = 0; b < COLS / QK4_0; ++b) {
                const auto & blk = src[r * (COLS / QK4_0) + b];
                const float d = half_to_f32(half_raw(blk.d));
                for (int i = 0; i < 16; ++i) {
                    ref[r * COLS + b * QK4_0 + i +  0] = d * (static_cast<int>(blk.qs[i] & 0xF) - 8);
                    ref[r * COLS + b * QK4_0 + i + 16] = d * (static_cast<int>(blk.qs[i] >> 4)  - 8);
                }
            }
        }
        RepackSource rs0{}, rs1{};
        rs0.data = reinterpret_cast<const uint8_t *>(src.data());
        rs0.type = GgmlType::Q4_0; rs0.src_cols = COLS; rs0.src_rows = ROWS; rs0.col_start = 0; rs0.col_count = 288;
        rs1 = rs0; rs1.col_start = 288; rs1.col_count = 224;
        auto p0 = repack_2d_to_wtile({ rs0 }, 2);
        auto p1 = repack_2d_to_wtile({ rs1 }, 2);
        std::vector<float> g0(ROWS * 288), g1(ROWS * 224);
        dequantize_wtile_cpu(p0, g0.data());
        dequantize_wtile_cpu(p1, g1.data());
        float max_err = 0.0f;
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < 288; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + c] - g0[r * 288 + c]));
            for (int c = 0; c < 224; ++c) max_err = std::max(max_err, std::fabs(ref[r * COLS + 288 + c] - g1[r * 224 + c]));
        }
        if (max_err > 0.0f) {
            std::fprintf(stderr, "[wtile_test] Q4_0 FAILED max_err=%g\n", max_err);
            return false;
        }
    }

    std::fprintf(stderr, "[wtile_test] PASS: Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 (288:224) bit-exact (max_err = 0.0)!\n");
    return true;
}

bool run_wtile_gpu_self_test() {
    if (!run_wtile_self_test()) return false;

    int ndev = 0;
    HIP_CHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "[wtile_gpu_test] No HIP devices found\n");
        return false;
    }

    std::mt19937 rng(1337);
    auto rand_f = [&](float scale) {
        return (static_cast<float>(rng() % 2001) - 1000.0f) * (scale / 1000.0f);
    };
    auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };

    auto make_raw_blocks = [&](GgmlType type, int32_t rows, int32_t cols, int32_t depth) -> std::vector<uint8_t> {
        const size_t total_rows = static_cast<size_t>(rows) * depth;
        if (type == GgmlType::Q4_K) {
            std::vector<uint8_t> buf(total_rows * (cols / QK_K) * sizeof(block_q4_K));
            auto * blks = reinterpret_cast<block_q4_K *>(buf.data());
            const size_t nb = total_rows * (cols / QK_K);
            for (size_t i = 0; i < nb; ++i) {
                blks[i].d    = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 10 + 1) * 0.00008f));
                blks[i].dmin = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 10 + 1) * 0.0004f));
                for (int k = 0; k < 12;  ++k) blks[i].scales[k] = static_cast<uint8_t>(rng() & 0xFF);
                for (int k = 0; k < 128; ++k) blks[i].qs[k]     = static_cast<uint8_t>(rng() & 0xFF);
            }
            return buf;
        } else {
            std::vector<uint8_t> buf(total_rows * (cols / QK4_0) * sizeof(block_q4_0));
            auto * blks = reinterpret_cast<block_q4_0 *>(buf.data());
            const size_t nb = total_rows * (cols / QK4_0);
            for (size_t i = 0; i < nb; ++i) {
                blks[i].d = raw_to_half(f32_to_half_bits(static_cast<float>(rng() % 10 + 1) * 0.0005f));
                for (int k = 0; k < QK4_0 / 2; ++k) blks[i].qs[k] = static_cast<uint8_t>(rng() & 0xFF);
            }
            return buf;
        }
    };

    auto upload_wtile = [](const PackedHostBuffer & pb) -> WTileMatrix {
        WTileMatrix wm{};
        wm.kind                = pb.kind;
        wm.rows                = pb.rows;
        wm.rows_pad            = pb.rows_pad;
        wm.cols                = pb.cols;
        wm.depth               = pb.depth;
        wm.super_cols          = pb.super_cols;
        wm.tiles_bytes         = pb.tiles.size();
        wm.scale_bytes         = pb.super_scale.size();
        wm.expert_tile_stride  = pb.expert_tile_stride;
        wm.expert_scale_stride = pb.expert_scale_stride;
        HIP_CHECK(hipMalloc(&wm.tiles, wm.tiles_bytes));
        HIP_CHECK(hipMemcpy(wm.tiles, pb.tiles.data(), wm.tiles_bytes, hipMemcpyHostToDevice));
        if (wm.scale_bytes > 0) {
            HIP_CHECK(hipMalloc(&wm.super_scale, wm.scale_bytes));
            HIP_CHECK(hipMemcpy(wm.super_scale, pb.super_scale.data(), wm.scale_bytes, hipMemcpyHostToDevice));
        }
        return wm;
    };
    auto free_wtile = [](WTileMatrix & wm) {
        if (wm.tiles) HIP_CHECK(hipFree(wm.tiles));
        if (wm.super_scale) HIP_CHECK(hipFree(wm.super_scale));
        wm = WTileMatrix{};
    };

    // Quantize FP32 x -> block_q8_1 on CPU matching k_quantize_q8_1 for exact reference
    auto dequant_q8_1_vec = [](const std::vector<float> & x, int32_t cols, int32_t batch) -> std::vector<float> {
        std::vector<float> out(x.size());
        const int32_t nb = cols / QK8_0;
        for (int b = 0; b < batch; ++b) {
            for (int blk = 0; blk < nb; ++blk) {
                const float * src = x.data() + static_cast<size_t>(b) * cols + blk * QK8_0;
                float amax = 0.0f;
                for (int i = 0; i < QK8_0; ++i) amax = std::max(amax, std::fabs(src[i]));
                const float d  = amax / 127.0f;
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int i = 0; i < QK8_0; ++i) {
                    const int q = static_cast<int>(std::nearbyint(src[i] * id));
                    out[static_cast<size_t>(b) * cols + blk * QK8_0 + i] = static_cast<float>(q) * d;
                }
            }
        }
        return out;
    };

    for (int dev = 0; dev < ndev; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, dev));
        hipStream_t stream = nullptr;
        HIP_CHECK(hipStreamCreate(&stream));

        // Ops kernels that have a restructured variant must stay bit-exact with the reference.
        if (!run_v2_ops_self_test(dev)) {
            HIP_CHECK(hipStreamDestroy(stream));
            return false;
        }

        for (GgmlType qtype : { GgmlType::Q4_K, GgmlType::Q4_0 }) {
            // A. Matmul paths: Split-K (rows=260, cols=2048, B=1,3), K4 (rows=512, cols=512, B=2),
            //    Standard GEMV (rows=4208, cols=512, B=1), WMMA (rows=512, cols=512, B=19)
            struct Case { const char * name; int32_t rows; int32_t cols; int32_t batch; };
            Case cases[] = {
                { "splitk_b1", 260,  2048, 1  },
                { "splitk_b3", 260,  2048, 3  },
                { "k4_b2",     512,  512,  2  },
                { "gemv_b1",   4208, 512,  1  },
                { "wmma_b19",  512,  512,  19 },
            };

            for (const auto & tc : cases) {
                auto raw = make_raw_blocks(qtype, tc.rows, tc.cols, 1);
                RepackSource rs{};
                rs.data = raw.data(); rs.type = qtype; rs.src_cols = tc.cols; rs.src_rows = tc.rows;
                auto pb = repack_2d_to_wtile({ rs }, 4);
                std::vector<float> w_f32(static_cast<size_t>(tc.rows) * tc.cols);
                dequantize_wtile_cpu(pb, w_f32.data());
                auto wm = upload_wtile(pb);

                std::vector<float> hx(static_cast<size_t>(tc.batch) * tc.cols);
                for (auto & v : hx) v = rand_f(1.0f);
                auto hx_q = dequant_q8_1_vec(hx, tc.cols, tc.batch);

                float * dx = nullptr, * dy = nullptr;
                void  * dxq = nullptr;
                HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(float)));
                HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(tc.batch) * (tc.cols / QK8_0) * sizeof(block_q8_1)));
                HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(tc.batch) * tc.rows * sizeof(float)));
                HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));

                launch_quantize_q8_1(dx, dxq, tc.cols, tc.batch, stream);
                launch_wtile_matmul(wm, dxq, dy, nullptr, tc.batch, stream);
                HIP_CHECK(hipStreamSynchronize(stream));

                std::vector<float> hy(static_cast<size_t>(tc.batch) * tc.rows);
                HIP_CHECK(hipMemcpy(hy.data(), dy, hy.size() * sizeof(float), hipMemcpyDeviceToHost));

                double max_abs = 0.0, max_ref = 1e-6;
                for (int b = 0; b < tc.batch; ++b) {
                    for (int r = 0; r < tc.rows; ++r) {
                        double ref = 0.0;
                        const float * wr = w_f32.data() + static_cast<size_t>(r) * tc.cols;
                        const float * xr = hx_q.data() + static_cast<size_t>(b) * tc.cols;
                        for (int c = 0; c < tc.cols; ++c) ref += static_cast<double>(wr[c]) * xr[c];
                        max_ref = std::max(max_ref, std::fabs(ref));
                        max_abs = std::max(max_abs, std::fabs(ref - static_cast<double>(hy[static_cast<size_t>(b) * tc.rows + r])));
                    }
                }
                const double rel = max_abs / max_ref;
                HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dy));
                free_wtile(wm);

                if (rel > 2e-3) {
                    std::fprintf(stderr, "[wtile_gpu_test] FAIL dev=%d (%s) type=%s case=%s rel=%.6g max_abs=%.6g\n",
                                 dev, prop.gcnArchName, ggml_type_name(qtype), tc.name, rel, max_abs);
                    HIP_CHECK(hipStreamDestroy(stream));
                    return false;
                }
            }

            // A2. Deterministic Split-K partials + fused HC w_up bit-exact equivalence
            for (int test_b : { 1, 3 }) {
                for (bool has_inj : { true, false }) {
                    const int32_t hc_rows = has_inj ? 260 : 256;
                    const int32_t hc_cols = 2048;
                    const int32_t up_rows = 512;
                    const int32_t split_k = 8;
                    const float   inv_hc  = 0.25f;

                    auto raw_dn = make_raw_blocks(qtype, hc_rows, hc_cols, 1);
                    auto raw_up = make_raw_blocks(qtype, up_rows, 256, 1);
                    RepackSource rs_dn{}, rs_up{};
                    rs_dn.data = raw_dn.data(); rs_dn.type = qtype; rs_dn.src_cols = hc_cols; rs_dn.src_rows = hc_rows;
                    rs_up.data = raw_up.data(); rs_up.type = qtype; rs_up.src_cols = 256;     rs_up.src_rows = up_rows;
                    auto wm_dn = upload_wtile(repack_2d_to_wtile({ rs_dn }, 4));
                    auto wm_up = upload_wtile(repack_2d_to_wtile({ rs_up }, 4));

                    std::vector<float> hx(static_cast<size_t>(test_b) * hc_cols);
                    for (auto & v : hx) v = rand_f(1.0f);

                    float * dx = nullptr, * d_part = nullptr, * d_inj = nullptr, * d_inj_ref = nullptr;
                    float * d_y = nullptr, * d_y_ref = nullptr;
                    void  * dxq = nullptr, * d_lo_q8 = nullptr;
                    HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(float)));
                    HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(test_b) * (hc_cols / QK8_0) * sizeof(block_q8_1)));
                    HIP_CHECK(hipMalloc(&d_part, static_cast<size_t>(test_b) * split_k * hc_rows * sizeof(float)));
                    HIP_CHECK(hipMalloc(&d_inj, static_cast<size_t>(test_b) * hc_rows * sizeof(float)));
                    HIP_CHECK(hipMalloc(&d_inj_ref, static_cast<size_t>(test_b) * hc_rows * sizeof(float)));
                    HIP_CHECK(hipMalloc(&d_lo_q8, static_cast<size_t>(test_b) * (256 / QK8_0) * sizeof(block_q8_1)));
                    HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(test_b) * up_rows * sizeof(float)));
                    HIP_CHECK(hipMalloc(&d_y_ref, static_cast<size_t>(test_b) * up_rows * sizeof(float)));
                    HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemset(d_inj, 0, static_cast<size_t>(test_b) * hc_rows * sizeof(float)));

                    launch_quantize_q8_1(dx, dxq, hc_cols, test_b, stream);
                    launch_wtile_matmul_splitk_partials(wm_dn, dxq, d_part, split_k, test_b, stream);
                    launch_wtile_hc_up_from_partials(wm_up, d_part, d_inj, d_y, hc_rows, has_inj, inv_hc, split_k, test_b, stream);
                    HIP_CHECK(hipStreamSynchronize(stream));

                    // Reference: reduce partials on CPU in fixed sk=0..split_k-1 order, then launch_hc_lo_silu_q8_1 + launch_wtile_matmul
                    std::vector<float> h_part(static_cast<size_t>(test_b) * split_k * hc_rows);
                    std::vector<float> h_lo(static_cast<size_t>(test_b) * hc_rows, 0.0f);
                    HIP_CHECK(hipMemcpy(h_part.data(), d_part, h_part.size() * sizeof(float), hipMemcpyDeviceToHost));
                    for (int t = 0; t < test_b; ++t) {
                        for (int r = 0; r < hc_rows; ++r) {
                            float s = 0.0f;
                            for (int sk = 0; sk < split_k; ++sk) {
                                s += h_part[(static_cast<size_t>(t) * split_k + sk) * hc_rows + r];
                            }
                            h_lo[static_cast<size_t>(t) * hc_rows + r] = s;
                        }
                    }
                    HIP_CHECK(hipMemcpy(d_inj_ref, h_lo.data(), h_lo.size() * sizeof(float), hipMemcpyHostToDevice));
                    launch_hc_lo_silu_q8_1(d_inj_ref, d_lo_q8, hc_rows, 256, inv_hc, test_b, stream);
                    launch_wtile_matmul(wm_up, d_lo_q8, d_y_ref, nullptr, test_b, stream);
                    HIP_CHECK(hipStreamSynchronize(stream));

                    std::vector<float> hy(static_cast<size_t>(test_b) * up_rows);
                    std::vector<float> hy_ref(static_cast<size_t>(test_b) * up_rows);
                    std::vector<float> hinj(static_cast<size_t>(test_b) * hc_rows);
                    HIP_CHECK(hipMemcpy(hy.data(), d_y, hy.size() * sizeof(float), hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(hinj.data(), d_inj, hinj.size() * sizeof(float), hipMemcpyDeviceToHost));

                    bool ok = (std::memcmp(hy.data(), hy_ref.data(), hy.size() * sizeof(float)) == 0);
                    if (ok && has_inj) {
                        for (int t = 0; t < test_b; ++t) {
                            for (int c = 0; c < 4; ++c) {
                                const size_t idx = static_cast<size_t>(t) * hc_rows + 256 + c;
                                if (std::memcmp(&hinj[idx], &h_lo[idx], sizeof(float)) != 0) ok = false;
                            }
                        }
                    }

                    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(d_part));
                    HIP_CHECK(hipFree(d_inj)); HIP_CHECK(hipFree(d_inj_ref)); HIP_CHECK(hipFree(d_lo_q8));
                    HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_y_ref));
                    free_wtile(wm_dn); free_wtile(wm_up);

                    if (!ok) {
                        std::fprintf(stderr, "[wtile_gpu_test] FAIL dev=%d type=%s hc_up_partials B=%d inj=%d not bit-exact\n",
                                     dev, ggml_type_name(qtype), test_b, has_inj ? 1 : 0);
                        HIP_CHECK(hipStreamDestroy(stream));
                        return false;
                    }
                }
            }

            // B. MoE Decode + MoE Grouped Prefill WMMA + Shared Expert
            {
                constexpr int32_t H = 512, FFN = 256, NEXP = 16, B_DEC = 2, B_PRE = 20;
                auto raw_g = make_raw_blocks(qtype, FFN, H, NEXP);
                auto raw_u = make_raw_blocks(qtype, FFN, H, NEXP);
                auto raw_d = make_raw_blocks(qtype, H, FFN, NEXP);
                auto pb_gu = repack_moe_3d_to_wtile(raw_g.data(), raw_u.data(), qtype, H, FFN, NEXP, 0, FFN, 0, H, 4);
                auto pb_dn = repack_moe_3d_to_wtile(raw_d.data(), nullptr,      qtype, FFN, H, NEXP, 0, H, 0, FFN, 4);
                auto wm_gu = upload_wtile(pb_gu);
                auto wm_dn = upload_wtile(pb_dn);

                // Shared expert uses expert 0 weights
                RepackSource sg{}, su{}, sd{};
                sg.data = raw_g.data(); sg.type = qtype; sg.src_cols = H;   sg.src_rows = FFN;
                su.data = raw_u.data(); su.type = qtype; su.src_cols = H;   su.src_rows = FFN;
                sd.data = raw_d.data(); sd.type = qtype; sd.src_cols = FFN; sd.src_rows = H;
                auto pb_sgu = repack_2d_to_wtile({ sg, su }, 4);
                auto pb_sdn = repack_2d_to_wtile({ sd }, 4);
                auto wm_sgu = upload_wtile(pb_sgu);
                auto wm_sdn = upload_wtile(pb_sdn);

                std::vector<std::vector<float>> wg_cpu(NEXP), wd_cpu(NEXP);
                for (int e = 0; e < NEXP; ++e) {
                    wg_cpu[e].resize(static_cast<size_t>(2 * FFN) * H);
                    wd_cpu[e].resize(static_cast<size_t>(H) * FFN);
                    dequantize_wtile_cpu(pb_gu, wg_cpu[e].data(), e);
                    dequantize_wtile_cpu(pb_dn, wd_cpu[e].data(), e);
                }

                std::vector<float> hx(static_cast<size_t>(B_PRE) * H);
                for (auto & v : hx) v = rand_f(1.0f);
                auto hx_q = dequant_q8_1_vec(hx, H, B_PRE);
                std::vector<int32_t> h_ids(static_cast<size_t>(B_PRE) * ModelConfig::kNumExpertsUsed);
                std::vector<float>   h_wts(static_cast<size_t>(B_PRE) * ModelConfig::kNumExpertsUsed);
                for (int b = 0; b < B_PRE; ++b) {
                    for (int k = 0; k < ModelConfig::kNumExpertsUsed; ++k) {
                        h_ids[b * 8 + k] = (b * 3 + k * 2) % NEXP;
                        h_wts[b * 8 + k] = 0.05f + 0.02f * k;
                    }
                }
                std::vector<float> h_sgw(H);
                for (auto & v : h_sgw) v = rand_f(0.1f);

                // Compute CPU reference for MoE (B_PRE tokens)
                std::vector<float> ref_moe(static_cast<size_t>(B_PRE) * H, 0.0f);
                for (int b = 0; b < B_PRE; ++b) {
                    const float * xr = hx_q.data() + static_cast<size_t>(b) * H;
                    for (int k = 0; k < ModelConfig::kNumExpertsUsed; ++k) {
                        const int e = h_ids[b * 8 + k];
                        const float wt = h_wts[b * 8 + k];
                        std::vector<float> act(FFN);
                        for (int r = 0; r < FFN; ++r) {
                            double g = 0.0, u = 0.0;
                            const float * gr = wg_cpu[e].data() + static_cast<size_t>(r) * H;
                            const float * ur = wg_cpu[e].data() + static_cast<size_t>(FFN + r) * H;
                            for (int c = 0; c < H; ++c) { g += gr[c] * xr[c]; u += ur[c] * xr[c]; }
                            act[r] = silu(static_cast<float>(g)) * static_cast<float>(u);
                        }
                        auto act_q = dequant_q8_1_vec(act, FFN, 1);
                        for (int r = 0; r < H; ++r) {
                            double d = 0.0;
                            const float * dr = wd_cpu[e].data() + static_cast<size_t>(r) * FFN;
                            for (int c = 0; c < FFN; ++c) d += dr[c] * act_q[c];
                            ref_moe[static_cast<size_t>(b) * H + r] += wt * static_cast<float>(d);
                        }
                    }
                }

                // Device allocations
                float   * dx = nullptr, * d_wts = nullptr, * d_sgw = nullptr, * d_moe_f32 = nullptr;
                int32_t * d_ids = nullptr, * d_cnt = nullptr, * d_off = nullptr, * d_sp = nullptr, * d_wt = nullptr, * d_nt = nullptr;
                void    * dxq = nullptr, * d_hid = nullptr, * d_shid = nullptr;
                __half  * d_slots = nullptr, * d_out16 = nullptr;
                HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(float)));
                HIP_CHECK(hipMalloc(&dxq, static_cast<size_t>(B_PRE) * (H / QK8_0) * sizeof(block_q8_1)));
                HIP_CHECK(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_wts, h_wts.size() * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_sgw, h_sgw.size() * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_hid, static_cast<size_t>(B_PRE) * 8 * (FFN / QK8_0) * sizeof(block_q8_1)));
                HIP_CHECK(hipMalloc(&d_shid, static_cast<size_t>(B_DEC) * (FFN / QK8_0) * sizeof(block_q8_1)));
                HIP_CHECK(hipMalloc(&d_moe_f32, static_cast<size_t>(B_DEC) * H * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_cnt, ModelConfig::kNumExperts * sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_off, (ModelConfig::kNumExperts + 1) * sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_sp, static_cast<size_t>(B_PRE) * 8 * sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_wt, static_cast<size_t>(kMoeMaxWorkTiles) * 3 * sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_nt, sizeof(int32_t)));
                HIP_CHECK(hipMalloc(&d_slots, static_cast<size_t>(B_PRE) * 8 * H * sizeof(__half)));
                HIP_CHECK(hipMalloc(&d_out16, static_cast<size_t>(B_PRE) * H * sizeof(__half)));

                HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(float), hipMemcpyHostToDevice));
                launch_quantize_q8_1(dx, dxq, H, B_PRE, stream);

                // 1) MoE decode (B_DEC)
                launch_wtile_moe_gate_up_swiglu(wm_gu, dxq, d_ids, d_hid, B_DEC, stream);
                launch_wtile_moe_down_accum(wm_dn, d_hid, d_ids, d_wts, d_moe_f32, nullptr, B_DEC, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> got_dec(static_cast<size_t>(B_DEC) * H);
                HIP_CHECK(hipMemcpy(got_dec.data(), d_moe_f32, got_dec.size() * sizeof(float), hipMemcpyDeviceToHost));
                double max_abs = 0.0, max_ref = 1e-6;
                for (size_t i = 0; i < got_dec.size(); ++i) {
                    max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref_moe[i])));
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref_moe[i] - got_dec[i])));
                }
                if (max_abs / max_ref > 5e-3) {
                    std::fprintf(stderr, "[wtile_gpu_test] FAIL dev=%d type=%s moe_decode rel=%.6g\n",
                                 dev, ggml_type_name(qtype), max_abs / max_ref);
                    return false;
                }

                // 2) MoE prefill grouped WMMA (B_PRE)
                launch_wtile_moe_prefill_grouped(wm_gu, wm_dn, dxq, d_ids, d_wts,
                                                 d_cnt, d_off, d_sp, d_wt, d_nt,
                                                 d_hid, d_slots, d_out16, B_PRE, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<__half> got_pre16(static_cast<size_t>(B_PRE) * H);
                HIP_CHECK(hipMemcpy(got_pre16.data(), d_out16, got_pre16.size() * sizeof(__half), hipMemcpyDeviceToHost));
                max_abs = 0.0; max_ref = 1e-6;
                for (size_t i = 0; i < got_pre16.size(); ++i) {
                    const float gv = half_to_f32(half_raw(got_pre16[i]));
                    max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref_moe[i])));
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref_moe[i] - gv)));
                }
                if (max_abs / max_ref > 8e-3) {
                    std::fprintf(stderr, "[wtile_gpu_test] FAIL dev=%d type=%s moe_prefill_wmma rel=%.6g\n",
                                 dev, ggml_type_name(qtype), max_abs / max_ref);
                    return false;
                }

                // 3) Shared Expert Gate+Up+SwiGLU + Down+GatedAdd (B_DEC)
                HIP_CHECK(hipMemsetAsync(d_out16, 0, static_cast<size_t>(B_DEC) * H * sizeof(__half), stream));
                launch_wtile_shexp_gate_up_swiglu(wm_sgu, dxq, d_shid, B_DEC, stream);
                launch_wtile_shexp_down_gated_add_f16(wm_sdn, d_shid, dx, d_sgw, d_out16, B_DEC, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<__half> got_sh16(static_cast<size_t>(B_DEC) * H);
                HIP_CHECK(hipMemcpy(got_sh16.data(), d_out16, got_sh16.size() * sizeof(__half), hipMemcpyDeviceToHost));
                max_abs = 0.0; max_ref = 1e-6;
                for (int b = 0; b < B_DEC; ++b) {
                    const float * xr = hx_q.data() + static_cast<size_t>(b) * H;
                    double gd = 0.0;
                    for (int c = 0; c < H; ++c) gd += hx[static_cast<size_t>(b) * H + c] * h_sgw[c];
                    const float gate = 1.0f / (1.0f + std::exp(-static_cast<float>(gd)));
                    std::vector<float> act(FFN);
                    for (int r = 0; r < FFN; ++r) {
                        double g = 0.0, u = 0.0;
                        const float * gr = wg_cpu[0].data() + static_cast<size_t>(r) * H;
                        const float * ur = wg_cpu[0].data() + static_cast<size_t>(FFN + r) * H;
                        for (int c = 0; c < H; ++c) { g += gr[c] * xr[c]; u += ur[c] * xr[c]; }
                        act[r] = silu(static_cast<float>(g)) * static_cast<float>(u);
                    }
                    auto act_q = dequant_q8_1_vec(act, FFN, 1);
                    for (int r = 0; r < H; ++r) {
                        double d = 0.0;
                        const float * dr = wd_cpu[0].data() + static_cast<size_t>(r) * FFN;
                        for (int c = 0; c < FFN; ++c) d += dr[c] * act_q[c];
                        const float ref_v = static_cast<float>(d) * gate;
                        const float gv = half_to_f32(half_raw(got_sh16[static_cast<size_t>(b) * H + r]));
                        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref_v)));
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref_v - gv)));
                    }
                }
                if (max_abs / max_ref > 8e-3) {
                    std::fprintf(stderr, "[wtile_gpu_test] FAIL dev=%d type=%s shexp rel=%.6g\n",
                                 dev, ggml_type_name(qtype), max_abs / max_ref);
                    return false;
                }

                HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(d_ids));
                HIP_CHECK(hipFree(d_wts)); HIP_CHECK(hipFree(d_sgw)); HIP_CHECK(hipFree(d_hid));
                HIP_CHECK(hipFree(d_shid)); HIP_CHECK(hipFree(d_moe_f32)); HIP_CHECK(hipFree(d_cnt));
                HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_sp)); HIP_CHECK(hipFree(d_wt));
                HIP_CHECK(hipFree(d_nt)); HIP_CHECK(hipFree(d_slots)); HIP_CHECK(hipFree(d_out16));
                free_wtile(wm_gu); free_wtile(wm_dn); free_wtile(wm_sgu); free_wtile(wm_sdn);
            }
        }
        HIP_CHECK(hipStreamDestroy(stream));
        std::printf("[PASS] wtile_gpu_test dev=%d (%s): Q4_K & Q4_0 Split-K/K4/GEMV/WMMA/MoE/MoE-WMMA/Shexp verified.\n",
                    dev, prop.gcnArchName);
    }
    return true;
}

} // namespace qwen4
