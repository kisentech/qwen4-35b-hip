#include "qwen4/wtile.hpp"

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

    // Verify super-block alignment invariant for Q6_K / Q5_K
    if (type == GgmlType::Q6_K || type == GgmlType::Q5_K) {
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

    if (type == GgmlType::Q6_K || type == GgmlType::Q5_K) {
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

    std::fprintf(stderr, "[wtile_test] PASS: Q8_0, Q6_K (288:224), Q5_K (288:224) bit-exact (max_err = 0.0)!\n");
    return true;
}

} // namespace qwen4
