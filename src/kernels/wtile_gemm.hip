#include "qwen4/kernels.hpp"
#include "qwen4/quants.hpp"
#include "qwen4/wtile.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

namespace {

constexpr int kWaveSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, kWaveSize);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, kWaveSize));
    }
    return v;
}

__device__ __forceinline__ int32_t dp4a(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

// Convert 4 packed unsigned 6-bit ints (0..63) to 4 packed signed int8 (-32..31) in 4 ALU ops.
__device__ __forceinline__ int32_t q6_to_s8x4(uint32_t q) {
    const uint32_t neg = (~q) & 0x20202020u;
    return static_cast<int32_t>((q & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}

// Convert 4 packed unsigned 4-bit ints (0..15) to 4 packed signed int8 (-8..+7) in 3 ALU ops (zero cross-byte borrow).
__device__ __forceinline__ int32_t q4_to_s8x4(uint32_t q) {
    const uint32_t neg = (~q) & 0x08080808u;
    return static_cast<int32_t>((q & 0x07070707u) | (neg * 0x1Fu));
}

// Unpack 4 bits (b0..b3 in bits 0..3 of h4) into bit 4 of each of the 4 bytes (0x10101010 mask) in 2 ALU ops!
__device__ __forceinline__ uint32_t expand_4bits_to_hi5(uint32_t h4) {
    return ((h4 & 0xFu) * 0x02040810u) & 0x10101010u;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// ============================================================================
// Quantize FP32 -> block_q8_1 (4 warps per block = 4 blocks of 32 elements)
// ============================================================================
__global__ void k_quantize_q8_1(const float * __restrict__ x,
                                block_q8_1 * __restrict__ y,
                                int32_t total_blocks) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int b    = blockIdx.x * 4 + wid;
    if (b >= total_blocks) return;

    const float v    = x[b * QK8_0 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   q    = __float2int_rn(v * id);
    const float qsum = warp_reduce_sum(static_cast<float>(q));

    y[b].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        y[b].d = d;
        y[b].s = d * qsum;
    }
}

// ============================================================================
// 16-Row / Wave32 Coalesced WTileQ8 GEMV (B = 1..4)
// Grid: ((rows_pad / 16 + 3) / 4), Block: 128 (4 waves = 64 output rows/block)
// Every lane loads 16B coalesced uint4 from WTileQ8, shares x across 16 rows,
// and finishes all 16 rows with ONE single __shfl_xor(acc, 16, 32)!
// ============================================================================
template <typename OutT, int B>
__global__ void k_wtile_q8_gemv(const WTileQ8 * __restrict__ tiles,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct,
                                int32_t rows,
                                int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const WTileQ8 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        const WTileQ8 & tile = row_tiles[ct];
        const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
            acc[t] += (wd * xb.d) * static_cast<float>(dot);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) {
                y[static_cast<size_t>(t) * rows + row] = __float2half(v);
            } else {
                y[static_cast<size_t>(t) * rows + row] = v;
            }
        }
    }
}

// ============================================================================
// 16-Row / Wave32 Coalesced WTileQ6 GEMV (B = 1..4)
// ============================================================================
template <typename OutT, int B>
__global__ void k_wtile_q6_gemv(const WTileQ6 * __restrict__ tiles,
                                const __half * __restrict__ d_super,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct,
                                int32_t super_cols,
                                int32_t rows,
                                int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const WTileQ6 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    const __half  * d_row_ptr = d_super + static_cast<size_t>(row) * super_cols;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    float d_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) d_sup = __half2float(d_row_ptr[ct >> 3]);
        const WTileQ6 & tile = row_tiles[ct];
        const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t qh = tile.qh[lane];
        const float    sc = d_sup * static_cast<float>(tile.sc[lane]);

        const int32_t q0 = q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4));
        const int32_t q1 = q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
        const int32_t q2 = q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4));
        const int32_t q3 = q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            acc[t] += (sc * xb.d) * static_cast<float>(dot);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) {
                y[static_cast<size_t>(t) * rows + row] = __float2half(v);
            } else {
                y[static_cast<size_t>(t) * rows + row] = v;
            }
        }
    }
}

// ============================================================================
// 16-Row / Wave32 Coalesced WTileQ5 GEMV (B = 1..4)
// ============================================================================
template <typename OutT, int B>
__global__ void k_wtile_q5_gemv(const WTileQ5 * __restrict__ tiles,
                                const __half2 * __restrict__ dm_super,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct,
                                int32_t super_cols,
                                int32_t rows,
                                int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const WTileQ5 * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2 * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    float d_sup = 0.0f, dm_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            d_sup  = f2.x;
            dm_sup = f2.y;
        }
        const WTileQ5 & tile = row_tiles[ct];
        const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t h16 = tile.qh[lane];
        const float    dsc = d_sup * static_cast<float>(tile.sc[r]);
        const float    dm  = dm_sup * static_cast<float>(tile.m[r]);

        const int32_t q0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0));
        const int32_t q1 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4));
        const int32_t q2 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8));
        const int32_t q3 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12));

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            float v = (dsc * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= dm * xb.s;
            acc[t] += v;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) {
                y[static_cast<size_t>(t) * rows + row] = __float2half(v);
            } else {
                y[static_cast<size_t>(t) * rows + row] = v;
            }
        }
    }
}

// ============================================================================
// 16-Row / Wave32 Coalesced WTileQ4K GEMV (B = 1..4)
// ============================================================================
template <typename OutT, int B>
__global__ void k_wtile_q4k_gemv(const WTileQ4K * __restrict__ tiles,
                                 const __half2 * __restrict__ dm_super,
                                 const block_q8_1 * __restrict__ x,
                                 OutT * __restrict__ y,
                                 int32_t n_ct,
                                 int32_t super_cols,
                                 int32_t rows,
                                 int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const WTileQ4K * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2  * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    float d_sup = 0.0f, dm_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            d_sup  = f2.x;
            dm_sup = f2.y;
        }
        const WTileQ4K & tile = row_tiles[ct];
        const uint2 ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const float dsc = d_sup * static_cast<float>(tile.sc[r]);
        const float dm  = dm_sup * static_cast<float>(tile.m[r]);

        const int32_t q0 = static_cast<int32_t>(ql.x & 0x0F0F0F0Fu);
        const int32_t q1 = static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q2 = static_cast<int32_t>(ql.y & 0x0F0F0F0Fu);
        const int32_t q3 = static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu);

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            float v = (dsc * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= dm * xb.s;
            acc[t] += v;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(v);
            else                             y[static_cast<size_t>(t) * rows + row] = v;
        }
    }
}

// ============================================================================
// 16-Row / Wave32 Coalesced WTileQ4_0 GEMV (B = 1..4, symmetric 4-bit, zero super_scale)
// ============================================================================
template <typename OutT, int B>
__global__ void k_wtile_q4_0_gemv(const WTileQ4_0 * __restrict__ tiles,
                                  const block_q8_1 * __restrict__ x,
                                  OutT * __restrict__ y,
                                  int32_t n_ct,
                                  int32_t rows,
                                  int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const WTileQ4_0 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        const WTileQ4_0 & tile = row_tiles[ct];
        const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);

        const int32_t q0 = q4_to_s8x4(ql.x & 0x0F0F0F0Fu);
        const int32_t q1 = q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q2 = q4_to_s8x4(ql.y & 0x0F0F0F0Fu);
        const int32_t q3 = q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu);

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            acc[t] += (wd * xb.d) * static_cast<float>(dot);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(v);
            else                             y[static_cast<size_t>(t) * rows + row] = v;
        }
    }
}

__global__ void k_zero_f32(float * __restrict__ y, int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.0f;
}

// Split-K WTileQ8 GEMV for skinny matrices (n_rt <= 32, e.g. hc_down_inject [260 x 8192]):
// Grid: (n_rt, split_k), Block: 128 (4 waves cooperatively split K within each split_k chunk)
template <int B>
__global__ void k_wtile_q8_gemv_splitk(const WTileQ8 * __restrict__ tiles,
                                       const block_q8_1 * __restrict__ x,
                                       float * __restrict__ y,
                                       int32_t n_ct,
                                       int32_t rows,
                                       int32_t split_k) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int rt   = blockIdx.x;
    const int sk   = blockIdx.y;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const int ct_per_sk = (n_ct + split_k - 1) / split_k;
    const int ct_beg    = sk * ct_per_sk;
    const int ct_end    = min(n_ct, ct_beg + ct_per_sk);

    const WTileQ8 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = ct_beg + wid; ct < ct_end; ct += 4) {
        const WTileQ8 & tile = row_tiles[ct];
        const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
            acc[t] += (wd * xb.d) * static_cast<float>(dot);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();

    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            atomicAdd(&y[static_cast<size_t>(t) * rows + row], sum);
        }
    }
}

// Generic Split-K WTile GEMV for skinny high-K matrices (e.g. hc_down_inject [260 x 8192]) across Q6/Q5/Q4K/Q4_0
template <WTileKind Kind, int B>
__global__ void k_wtile_gemv_splitk(const uint8_t * __restrict__ tiles_base,
                                    const uint8_t * __restrict__ scale_base,
                                    const block_q8_1 * __restrict__ x,
                                    float * __restrict__ y,
                                    int32_t n_ct,
                                    int32_t super_cols,
                                    int32_t rows,
                                    int32_t split_k) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int sk   = blockIdx.y;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const int ct_per_sk = (n_ct + split_k - 1) / split_k;
    const int ct_beg    = sk * ct_per_sk;
    const int ct_end    = min(n_ct, ct_beg + ct_per_sk);

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    if constexpr (Kind == WTileKind::TILE_Q6) {
        const auto * row_tiles = reinterpret_cast<const WTileQ6 *>(tiles_base) + static_cast<size_t>(rt) * n_ct;
        const auto * d_row_ptr = reinterpret_cast<const __half *>(scale_base)  + static_cast<size_t>(row) * super_cols;
        for (int ct = ct_beg + wid; ct < ct_end; ct += 4) {
            const float d_sup = __half2float(d_row_ptr[ct >> 3]);
            const WTileQ6 & tile = row_tiles[ct];
            const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const uint32_t qh = tile.qh[lane];
            const float    sc = d_sup * static_cast<float>(tile.sc[lane]);
            const int32_t q0 = q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4));
            const int32_t q1 = q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
            const int32_t q2 = q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4));
            const int32_t q3 = q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
                acc[t] += (sc * xb.d) * static_cast<float>(dot);
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q5) {
        const auto * row_tiles  = reinterpret_cast<const WTileQ5 *>(tiles_base)  + static_cast<size_t>(rt) * n_ct;
        const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(scale_base) + static_cast<size_t>(row) * super_cols;
        for (int ct = ct_beg + wid; ct < ct_end; ct += 4) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            const WTileQ5 & tile = row_tiles[ct];
            const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const uint32_t h16 = tile.qh[lane];
            const float    dsc = f2.x * static_cast<float>(tile.sc[r]);
            const float    dm  = f2.y * static_cast<float>(tile.m[r]);
            const int32_t q0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0));
            const int32_t q1 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4));
            const int32_t q2 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8));
            const int32_t q3 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12));
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
                float v = (dsc * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= dm * xb.s;
                acc[t] += v;
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * row_tiles  = reinterpret_cast<const WTileQ4K *>(tiles_base) + static_cast<size_t>(rt) * n_ct;
        const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(scale_base)  + static_cast<size_t>(row) * super_cols;
        for (int ct = ct_beg + wid; ct < ct_end; ct += 4) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            const WTileQ4K & tile = row_tiles[ct];
            const uint2 ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const float dsc = f2.x * static_cast<float>(tile.sc[r]);
            const float dm  = f2.y * static_cast<float>(tile.m[r]);
            const int32_t q0 = static_cast<int32_t>(ql.x & 0x0F0F0F0Fu);
            const int32_t q1 = static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu);
            const int32_t q2 = static_cast<int32_t>(ql.y & 0x0F0F0F0Fu);
            const int32_t q3 = static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
                float v = (dsc * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= dm * xb.s;
                acc[t] += v;
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * row_tiles = reinterpret_cast<const WTileQ4_0 *>(tiles_base) + static_cast<size_t>(rt) * n_ct;
        for (int ct = ct_beg + wid; ct < ct_end; ct += 4) {
            const WTileQ4_0 & tile = row_tiles[ct];
            const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
            const float wd = __half2float(tile.d[r]);
            const int32_t q0 = q4_to_s8x4(ql.x & 0x0F0F0F0Fu);
            const int32_t q1 = q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu);
            const int32_t q2 = q4_to_s8x4(ql.y & 0x0F0F0F0Fu);
            const int32_t q3 = q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
                acc[t] += (wd * xb.d) * static_cast<float>(dot);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();

    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            atomicAdd(&y[static_cast<size_t>(t) * rows + row], sum);
        }
    }
}

// 1-row-tile-per-block, 4-wave K-split (zero atomicAdd) for medium matrices (32 < n_rt <= 256)
template <typename OutT, int B>
__global__ void k_wtile_q8_gemv_k4(const WTileQ8 * __restrict__ tiles,
                                   const block_q8_1 * __restrict__ x,
                                   OutT * __restrict__ y,
                                   int32_t n_ct, int32_t rows) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ8 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = wid; ct < n_ct; ct += 4) {
        const WTileQ8 & tile = row_tiles[ct];
        const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
            acc[t] += (wd * xb.d) * static_cast<float>(dot);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();
    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(sum);
            else                             y[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

template <typename OutT, int B>
__global__ void k_wtile_q6_gemv_k4(const WTileQ6 * __restrict__ tiles,
                                   const __half * __restrict__ d_super,
                                   const block_q8_1 * __restrict__ x,
                                   OutT * __restrict__ y,
                                   int32_t n_ct, int32_t super_cols, int32_t rows) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ6 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    const __half  * d_row_ptr = d_super + static_cast<size_t>(row) * super_cols;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = wid; ct < n_ct; ct += 4) {
        const float d_sup = __half2float(d_row_ptr[ct >> 3]);
        const WTileQ6 & tile = row_tiles[ct];
        const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t qh = tile.qh[lane];
        const float    sc = d_sup * static_cast<float>(tile.sc[lane]);

        const int32_t q0 = q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4));
        const int32_t q1 = q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
        const int32_t q2 = q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4));
        const int32_t q3 = q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            acc[t] += (sc * xb.d) * static_cast<float>(dot);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();
    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(sum);
            else                             y[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

template <typename OutT, int B>
__global__ void k_wtile_q5_gemv_k4(const WTileQ5 * __restrict__ tiles,
                                   const __half2 * __restrict__ dm_super,
                                   const block_q8_1 * __restrict__ x,
                                   OutT * __restrict__ y,
                                   int32_t n_ct, int32_t super_cols, int32_t rows) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ5 * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2 * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = wid; ct < n_ct; ct += 4) {
        const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
        const WTileQ5 & tile = row_tiles[ct];
        const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t h16 = tile.qh[lane];
        const float    dsc = f2.x * static_cast<float>(tile.sc[r]);
        const float    dm  = f2.y * static_cast<float>(tile.m[r]);

        const int32_t q0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0));
        const int32_t q1 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4));
        const int32_t q2 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8));
        const int32_t q3 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12));
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            float v = (dsc * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= dm * xb.s;
            acc[t] += v;
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();
    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(sum);
            else                             y[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

template <typename OutT, int B>
__global__ void k_wtile_q4k_gemv_k4(const WTileQ4K * __restrict__ tiles,
                                    const __half2 * __restrict__ dm_super,
                                    const block_q8_1 * __restrict__ x,
                                    OutT * __restrict__ y,
                                    int32_t n_ct, int32_t super_cols, int32_t rows) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ4K * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2  * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = wid; ct < n_ct; ct += 4) {
        const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
        const WTileQ4K & tile = row_tiles[ct];
        const uint2 ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const float dsc = f2.x * static_cast<float>(tile.sc[r]);
        const float dm  = f2.y * static_cast<float>(tile.m[r]);

        const int32_t q0 = static_cast<int32_t>(ql.x & 0x0F0F0F0Fu);
        const int32_t q1 = static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q2 = static_cast<int32_t>(ql.y & 0x0F0F0F0Fu);
        const int32_t q3 = static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            float v = (dsc * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= dm * xb.s;
            acc[t] += v;
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();
    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(sum);
            else                             y[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

template <typename OutT, int B>
__global__ void k_wtile_q4_0_gemv_k4(const WTileQ4_0 * __restrict__ tiles,
                                     const block_q8_1 * __restrict__ x,
                                     OutT * __restrict__ y,
                                     int32_t n_ct, int32_t rows) {
    __shared__ float s_acc[4][B][16];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ4_0 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int ct = wid; ct < n_ct; ct += 4) {
        const WTileQ4_0 & tile = row_tiles[ct];
        const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);

        const int32_t q0 = q4_to_s8x4(ql.x & 0x0F0F0F0Fu);
        const int32_t q1 = q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q2 = q4_to_s8x4(ql.y & 0x0F0F0F0Fu);
        const int32_t q3 = q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const block_q8_1 & xb = x[static_cast<size_t>(t) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            acc[t] += (wd * xb.d) * static_cast<float>(dot);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = acc[t] + __shfl_xor(acc[t], 16, kWaveSize);
        if (kh == 0) s_acc[wid][t][r] = v;
    }
    __syncthreads();
    if (wid == 0 && kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sum = s_acc[0][t][r] + s_acc[1][t][r] + s_acc[2][t][r] + s_acc[3][t][r];
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(sum);
            else                             y[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

// ============================================================================
// Native RDNA3 (gfx1101) & RDNA4 (gfx1200) INT8 WMMA (16x16x16) WTile GEMM
// Replaces tile8 for batch > 4!
// Each block: 4 waves (128 threads) = 4 row-tiles (64 rows) x 32 tokens (2 token-tiles).
// A = W (16 rows x 16 k), B = X (16 tokens x 16 k) -> D[r = lane&15, t = wmma_j(lane, l)].
// ============================================================================
using i32x8_t = int32_t __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
__device__ __forceinline__ int wmma_j(int lane, int l) { return (lane >> 4) * 8 + l; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint2 a, uint2 b, i32x8_t c) {
    i32x2_t av = { static_cast<int32_t>(a.x), static_cast<int32_t>(a.y) };
    i32x2_t bv = { static_cast<int32_t>(b.x), static_cast<int32_t>(b.y) };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using i32x4_t = int32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int wmma_j(int lane, int l) { return (lane >> 4) + 2 * l; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint4 a, uint4 b, i32x8_t c) {
    i32x4_t av = { static_cast<int32_t>(a.x), static_cast<int32_t>(a.y), static_cast<int32_t>(a.z), static_cast<int32_t>(a.w) };
    i32x4_t bv = { static_cast<int32_t>(b.x), static_cast<int32_t>(b.y), static_cast<int32_t>(b.z), static_cast<int32_t>(b.w) };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, true, bv, c, false);
}
#else
__device__ __forceinline__ int wmma_j(int, int) { return 0; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint4, uint4, i32x8_t c) { return c; }
#endif

// Unpack 16 bytes of WTileQ6 (half-tile kh = 0 or 1, row r = 0..15) into signed int8x16 (uint4)
__device__ __forceinline__ uint4 unpack_q6_16(const WTileQ6 & tile, int lane_half) {
    const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane_half]);
    const uint32_t qh = tile.qh[lane_half];
    return make_uint4(
        static_cast<uint32_t>(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4))),
        static_cast<uint32_t>(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4))),
        static_cast<uint32_t>(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4))),
        static_cast<uint32_t>(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)))
    );
}

// Unpack 16 bytes of WTileQ5 (half-tile kh = 0 or 1, row r = 0..15) into unsigned 0..31 int8x16 (uint4)
__device__ __forceinline__ uint4 unpack_q5_16(const WTileQ5 & tile, int lane_half) {
    const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane_half]);
    const uint32_t h16 = tile.qh[lane_half];
    return make_uint4(
        (ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0),
        ((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4),
        (ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8),
        ((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)
    );
}

// Unpack 16 bytes of WTileQ4K (half-tile kh = 0 or 1, row r = 0..15) into unsigned 0..15 int8x16 (uint4)
__device__ __forceinline__ uint4 unpack_q4k_16(const WTileQ4K & tile, int lane_half) {
    const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane_half]);
    return make_uint4(
        ql.x & 0x0F0F0F0Fu,
        (ql.x >> 4) & 0x0F0F0F0Fu,
        ql.y & 0x0F0F0F0Fu,
        (ql.y >> 4) & 0x0F0F0F0Fu
    );
}

// Unpack 16 bytes of WTileQ4_0 (half-tile kh = 0 or 1, row r = 0..15) into signed -8..+7 int8x16 (uint4)
__device__ __forceinline__ uint4 unpack_q4_0_16(const WTileQ4_0 & tile, int lane_half) {
    const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane_half]);
    return make_uint4(
        static_cast<uint32_t>(q4_to_s8x4(ql.x & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(q4_to_s8x4(ql.y & 0x0F0F0F0Fu)),
        static_cast<uint32_t>(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu))
    );
}

template <typename OutT>
__global__ void k_wtile_q8_wmma(const WTileQ8 * __restrict__ tiles,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * 32;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ8 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[2][8];
#pragma unroll
    for (int tb = 0; tb < 2; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        const WTileQ8 & tile = row_tiles[ct];
        const float wd = __half2float(tile.d[r]);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const uint2 a0 = reinterpret_cast<const uint2 *>(tile.qs[r])[kh];
        const uint2 a1 = reinterpret_cast<const uint2 *>(tile.qs[16 + r])[kh];
#else
        const uint4 a0 = *reinterpret_cast<const uint4 *>(tile.qs[r]);
        const uint4 a1 = *reinterpret_cast<const uint4 *>(tile.qs[16 + r]);
#endif
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
            float xd_lane = 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
            dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float xd = __shfl(xd_lane, wmma_j(lane, l), kWaveSize);
                acc[tb][l] = fmaf(wd * xd, static_cast<float>(dot[l]), acc[tb][l]);
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q6_wmma(const WTileQ6 * __restrict__ tiles,
                                const __half * __restrict__ d_super,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct, int32_t super_cols, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * 32;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ6 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    const __half  * d_row_ptr = d_super + static_cast<size_t>(row) * super_cols;

    float acc[2][8];
#pragma unroll
    for (int tb = 0; tb < 2; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    float d_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) d_sup = __half2float(d_row_ptr[ct >> 3]);
        const WTileQ6 & tile = row_tiles[ct];
        const float sc0 = d_sup * static_cast<float>(tile.sc[r]);
        const float sc1 = d_sup * static_cast<float>(tile.sc[16 + r]);
        const uint4 u0  = unpack_q6_16(tile, r);
        const uint4 u1  = unpack_q6_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
        const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
        const uint4 a0 = u0, a1 = u1;
#endif
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
            float xd_lane = 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            i32x8_t dot0 = wmma_i8_16x16x16(b0, a0, zero);
            i32x8_t dot1 = wmma_i8_16x16x16(b1, a1, zero);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float xd = __shfl(xd_lane, wmma_j(lane, l), kWaveSize);
                acc[tb][l] = fmaf(xd, sc0 * static_cast<float>(dot0[l]) + sc1 * static_cast<float>(dot1[l]), acc[tb][l]);
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q5_wmma(const WTileQ5 * __restrict__ tiles,
                                const __half2 * __restrict__ dm_super,
                                const block_q8_1 * __restrict__ x,
                                OutT * __restrict__ y,
                                int32_t n_ct, int32_t super_cols, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * 32;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ5 * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2 * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;

    float acc[2][8];
#pragma unroll
    for (int tb = 0; tb < 2; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    float d_sup = 0.0f, dm_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            d_sup = f2.x; dm_sup = f2.y;
        }
        const WTileQ5 & tile = row_tiles[ct];
        const float dsc = d_sup * static_cast<float>(tile.sc[r]);
        const float dm  = dm_sup * static_cast<float>(tile.m[r]);
        const uint4 u0  = unpack_q5_16(tile, r);
        const uint4 u1  = unpack_q5_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
        const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
        const uint4 a0 = u0, a1 = u1;
#endif
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
            float xd_lane = 0.0f, xs_lane = 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d; xs_lane = xb.s;
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d; xs_lane = xb.s;
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
            dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j = wmma_j(lane, l);
                const float xd = __shfl(xd_lane, j, kWaveSize);
                const float xs = __shfl(xs_lane, j, kWaveSize);
                acc[tb][l] += (dsc * xd) * static_cast<float>(dot[l]) - dm * xs;
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q4k_wmma(const WTileQ4K * __restrict__ tiles,
                                 const __half2 * __restrict__ dm_super,
                                 const block_q8_1 * __restrict__ x,
                                 OutT * __restrict__ y,
                                 int32_t n_ct, int32_t super_cols, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * 32;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ4K * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2  * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;

    float acc[2][8];
#pragma unroll
    for (int tb = 0; tb < 2; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    float d_sup = 0.0f, dm_sup = 0.0f;
    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            d_sup = f2.x; dm_sup = f2.y;
        }
        const WTileQ4K & tile = row_tiles[ct];
        const float dsc = d_sup * static_cast<float>(tile.sc[r]);
        const float dm  = dm_sup * static_cast<float>(tile.m[r]);
        const uint4 u0  = unpack_q4k_16(tile, r);
        const uint4 u1  = unpack_q4k_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
        const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
        const uint4 a0 = u0, a1 = u1;
#endif
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
            float xd_lane = 0.0f, xs_lane = 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d; xs_lane = xb.s;
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d; xs_lane = xb.s;
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
            dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j = wmma_j(lane, l);
                const float xd = __shfl(xd_lane, j, kWaveSize);
                const float xs = __shfl(xs_lane, j, kWaveSize);
                acc[tb][l] += (dsc * xd) * static_cast<float>(dot[l]) - dm * xs;
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q4_0_wmma(const WTileQ4_0 * __restrict__ tiles,
                                  const block_q8_1 * __restrict__ x,
                                  OutT * __restrict__ y,
                                  int32_t n_ct, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * 32;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const WTileQ4_0 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;

    float acc[2][8];
#pragma unroll
    for (int tb = 0; tb < 2; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        const WTileQ4_0 & tile = row_tiles[ct];
        const float wd = __half2float(tile.d[r]);
        const uint4 u0 = unpack_q4_0_16(tile, r);
        const uint4 u1 = unpack_q4_0_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
        const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
        const uint4 a0 = u0, a1 = u1;
#endif
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
            float xd_lane = 0.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (t_idx < batch) {
                const block_q8_1 & xb = x[static_cast<size_t>(t_idx) * n_ct + ct];
                xd_lane = xb.d;
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
            dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j = wmma_j(lane, l);
                const float xd = __shfl(xd_lane, j, kWaveSize);
                acc[tb][l] = fmaf(wd * xd, static_cast<float>(dot[l]), acc[tb][l]);
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

// ============================================================================
// Batched WTile GEMM for batch > 4 (8-token tile per block, fallback)
// Grid: ((rows_pad / 16 + 3) / 4, (batch + 7) / 8), Block: 128
// ============================================================================
template <typename OutT>
__global__ void k_wtile_q8_tile8(const WTileQ8 * __restrict__ tiles,
                                 const block_q8_1 * __restrict__ x,
                                 OutT * __restrict__ y,
                                 int32_t n_ct, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    const int t0   = blockIdx.y * 8;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;
    const int tb  = min(8, batch - t0);

    const WTileQ8 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (int ct = 0; ct < n_ct; ++ct) {
        const WTileQ8 & tile = row_tiles[ct];
        const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
        const float wd = __half2float(tile.d[r]);
        for (int k = 0; k < tb; ++k) {
            const block_q8_1 & xb = x[static_cast<size_t>(t0 + k) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
            acc[k] += (wd * xb.d) * static_cast<float>(dot);
        }
    }
    for (int k = 0; k < tb; ++k) {
        const float v = acc[k] + __shfl_xor(acc[k], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t0 + k) * rows + row] = __float2half(v);
            else                             y[static_cast<size_t>(t0 + k) * rows + row] = v;
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q6_tile8(const WTileQ6 * __restrict__ tiles,
                                 const __half * __restrict__ d_super,
                                 const block_q8_1 * __restrict__ x,
                                 OutT * __restrict__ y,
                                 int32_t n_ct, int32_t super_cols, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    const int t0   = blockIdx.y * 8;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;
    const int tb  = min(8, batch - t0);

    const WTileQ6 * row_tiles = tiles + static_cast<size_t>(rt) * n_ct;
    const __half  * d_row_ptr = d_super + static_cast<size_t>(row) * super_cols;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float d_sup = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) d_sup = __half2float(d_row_ptr[ct >> 3]);
        const WTileQ6 & tile = row_tiles[ct];
        const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t qh = tile.qh[lane];
        const float    sc = d_sup * static_cast<float>(tile.sc[lane]);
        const int32_t q0 = q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4));
        const int32_t q1 = q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
        const int32_t q2 = q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4));
        const int32_t q3 = q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
        for (int k = 0; k < tb; ++k) {
            const block_q8_1 & xb = x[static_cast<size_t>(t0 + k) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            acc[k] += (sc * xb.d) * static_cast<float>(dot);
        }
    }
    for (int k = 0; k < tb; ++k) {
        const float v = acc[k] + __shfl_xor(acc[k], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t0 + k) * rows + row] = __float2half(v);
            else                             y[static_cast<size_t>(t0 + k) * rows + row] = v;
        }
    }
}

template <typename OutT>
__global__ void k_wtile_q5_tile8(const WTileQ5 * __restrict__ tiles,
                                 const __half2 * __restrict__ dm_super,
                                 const block_q8_1 * __restrict__ x,
                                 OutT * __restrict__ y,
                                 int32_t n_ct, int32_t super_cols, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    const int t0   = blockIdx.y * 8;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;
    const int tb  = min(8, batch - t0);

    const WTileQ5 * row_tiles  = tiles + static_cast<size_t>(rt) * n_ct;
    const __half2 * dm_row_ptr = dm_super + static_cast<size_t>(row) * super_cols;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float d_sup = 0.0f, dm_sup = 0.0f;

    for (int ct = 0; ct < n_ct; ++ct) {
        if ((ct & 7) == 0) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            d_sup  = f2.x;
            dm_sup = f2.y;
        }
        const WTileQ5 & tile = row_tiles[ct];
        const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
        const uint32_t h16 = tile.qh[lane];
        const float    dsc = d_sup * static_cast<float>(tile.sc[r]);
        const float    dm  = dm_sup * static_cast<float>(tile.m[r]);
        const int32_t q0 = static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0));
        const int32_t q1 = static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4));
        const int32_t q2 = static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8));
        const int32_t q3 = static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12));
        for (int k = 0; k < tb; ++k) {
            const block_q8_1 & xb = x[static_cast<size_t>(t0 + k) * n_ct + ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q0, static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q1, static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q2, static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q3, static_cast<int32_t>(xv.w), dot);
            float v = (dsc * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= dm * xb.s;
            acc[k] += v;
        }
    }
    for (int k = 0; k < tb; ++k) {
        const float v = acc[k] + __shfl_xor(acc[k], 16, kWaveSize);
        if (kh == 0 && row < rows) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t0 + k) * rows + row] = __float2half(v);
            else                             y[static_cast<size_t>(t0 + k) * rows + row] = v;
        }
    }
}

// ============================================================================
// Fused MoE Gate+Up (WTileQ5 or WTileQ6) + SwiGLU + block_q8_1 Quantize!
// Grid: (exp_ffn_local / 32, 8 experts, batch), Block: 128 (4 waves: 2 row-tiles x 2 K-halves)
// ============================================================================
template <WTileKind Kind>
__global__ void k_wtile_moe_gate_up_swiglu(const uint8_t * __restrict__ tiles_base,
                                           const uint8_t * __restrict__ scale_base,
                                           size_t exp_tile_stride,
                                           size_t exp_scale_stride,
                                           const block_q8_1 * __restrict__ x_q8_1,
                                           const int32_t * __restrict__ top_ids,
                                           block_q8_1 * __restrict__ hidden_q8_1,
                                           int32_t n_ct,
                                           int32_t super_cols,
                                           int32_t exp_ffn_local) {
    __shared__ float s_g[2][2][16];
    __shared__ float s_u[2][2][16];
    __shared__ float s_act[32];

    const int qb     = blockIdx.x; // 0 .. exp_ffn_local/32 - 1
    const int k_slot = blockIdx.y; // 0..7
    const int t      = blockIdx.z; // 0..batch-1
    const int wid    = threadIdx.x / kWaveSize; // 0..3
    const int lane   = threadIdx.x % kWaveSize; // 0..31
    const int r      = lane & 15;
    const int kh     = lane >> 4;
    const int w_rt   = wid >> 1; // 0 or 1 (which 16-row tile)
    const int w_k    = wid & 1;  // 0 or 1 (which K half)

    const int32_t exp_id = top_ids[static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + k_slot];
    const uint8_t * et   = tiles_base + static_cast<size_t>(exp_id) * exp_tile_stride;
    const uint8_t * es   = scale_base + static_cast<size_t>(exp_id) * exp_scale_stride;

    const int rt_g  = qb * 2 + w_rt;
    const int rt_u  = (exp_ffn_local / 16) + rt_g;
    const int row_g = rt_g * 16 + r;
    const int row_u = rt_u * 16 + r;

    const block_q8_1 * xt = x_q8_1 + static_cast<size_t>(t) * n_ct;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if constexpr (Kind == WTileKind::TILE_Q8) {
        const auto * tg = reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt_u) * n_ct;

        for (int ct = w_k; ct < n_ct; ct += 2) {
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

            {
                const WTileQ8 & tile = tg[ct];
                const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                acc_g += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ8 & tile = tu[ct];
                const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                acc_u += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q5) {
        const auto * tg = reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row_u) * super_cols;

        for (int ct = w_k; ct < n_ct; ct += 2) {
            const float2 f2g = __half22float2(dg[ct >> 3]);
            const float2 f2u = __half22float2(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

            {
                const WTileQ5 & tile = tg[ct];
                const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t h16 = tile.qh[lane];
                int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
                float v = (f2g.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2g.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_g += v;
            }
            {
                const WTileQ5 & tile = tu[ct];
                const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t h16 = tile.qh[lane];
                int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
                float v = (f2u.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2u.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_u += v;
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * tg = reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(es)  + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(es)  + static_cast<size_t>(row_u) * super_cols;

        for (int ct = w_k; ct < n_ct; ct += 2) {
            const float2 f2g = __half22float2(dg[ct >> 3]);
            const float2 f2u = __half22float2(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

            {
                const WTileQ4K & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                float v = (f2g.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2g.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_g += v;
            }
            {
                const WTileQ4K & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                float v = (f2u.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2u.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_u += v;
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * tg = reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt_u) * n_ct;

        for (int ct = w_k; ct < n_ct; ct += 2) {
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

            {
                const WTileQ4_0 & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
                int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                acc_g += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ4_0 & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
                int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                acc_u += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        }
    } else {
        const auto * tg = reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half *>(es)  + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half *>(es)  + static_cast<size_t>(row_u) * super_cols;

        for (int ct = w_k; ct < n_ct; ct += 2) {
            const float dg_d = __half2float(dg[ct >> 3]);
            const float du_d = __half2float(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

            {
                const WTileQ6 & tile = tg[ct];
                const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t qh = tile.qh[lane];
                int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
                acc_g += (dg_d * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ6 & tile = tu[ct];
                const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t qh = tile.qh[lane];
                int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
                acc_u += (du_d * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
            }
        }
    }

    const float g = acc_g + __shfl_xor(acc_g, 16, kWaveSize);
    const float u = acc_u + __shfl_xor(acc_u, 16, kWaveSize);
    if (kh == 0) {
        s_g[w_rt][w_k][r] = g;
        s_u[w_rt][w_k][r] = u;
    }
    __syncthreads();

    if (w_k == 0 && kh == 0) {
        const float gt = s_g[w_rt][0][r] + s_g[w_rt][1][r];
        const float ut = s_u[w_rt][0][r] + s_u[w_rt][1][r];
        s_act[w_rt * 16 + r] = silu_f(gt) * ut;
    }
    __syncthreads();

    if (wid == 0) {
        const float v    = s_act[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d    = amax / 127.0f;
        const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   q    = __float2int_rn(v * invd);
        const float qsum = warp_reduce_sum(static_cast<float>(q));

        const size_t out_idx = (static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + k_slot) * (exp_ffn_local / QK8_0) + qb;
        hidden_q8_1[out_idx].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            hidden_q8_1[out_idx].d = d;
            hidden_q8_1[out_idx].s = d * qsum;
        }
    }
}

// ============================================================================
// Fused MoE Down (WTileQ8 / WTileQ6 / WTileQ5) across 8 Active Experts (4 waves x 2 experts/wave, zero atomicAdd!)
// Grid: (n_rt, batch), Block: 128 (4 waves cooperatively reduce 8 experts for 16 output rows)
// ============================================================================
template <WTileKind Kind, typename OutT>
__global__ void k_wtile_moe_down_accum(const uint8_t * __restrict__ tiles_base,
                                       const uint8_t * __restrict__ scale_base,
                                       size_t exp_tile_stride,
                                       size_t exp_scale_stride,
                                       const block_q8_1 * __restrict__ hidden_q8_1,
                                       const int32_t * __restrict__ top_ids,
                                       const float * __restrict__ top_weights,
                                       OutT * __restrict__ out,
                                       int32_t n_ct,
                                       int32_t super_cols,
                                       int32_t rows,
                                       int32_t n_rt) {
    __shared__ float s_acc[4][16];
    const int wid  = threadIdx.x / kWaveSize; // 0..3 -> experts [wid*2, wid*2+1]
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int t    = blockIdx.y;
    if (rt >= n_rt) return;

    const int r   = lane & 15;
    const int kh  = lane >> 4;
    const int row = rt * 16 + r;

    const int32_t * ids    = top_ids     + static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed;
    const float   * wts    = top_weights + static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed;
    const block_q8_1 * hb  = hidden_q8_1 + static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed * n_ct;

    float acc = 0.0f;
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int k          = wid * 2 + ki;
        const int32_t exp_id = ids[k];
        const float   w_k    = wts[k];
        const uint8_t * et   = tiles_base + static_cast<size_t>(exp_id) * exp_tile_stride;
        const uint8_t * es   = scale_base + static_cast<size_t>(exp_id) * exp_scale_stride;
        const block_q8_1 * xk = hb + static_cast<size_t>(k) * n_ct;

        float e_acc = 0.0f;
        if constexpr (Kind == WTileKind::TILE_Q8) {
            const auto * row_tiles = reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt) * n_ct;
            for (int ct = 0; ct < n_ct; ++ct) {
                const WTileQ8 & tile = row_tiles[ct];
                const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
                const block_q8_1 & xb = xk[ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                e_acc += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        } else if constexpr (Kind == WTileKind::TILE_Q5) {
            const auto * row_tiles  = reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt) * n_ct;
            const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row) * super_cols;
            float2 f2 = make_float2(0.0f, 0.0f);
            for (int ct = 0; ct < n_ct; ++ct) {
                if ((ct & 7) == 0) f2 = __half22float2(dm_row_ptr[ct >> 3]);
                const WTileQ5 & tile = row_tiles[ct];
                const uint2    ql  = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t h16 = tile.qh[lane];
                const block_q8_1 & xb = xk[ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
                float v = (f2.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2.y * static_cast<float>(tile.m[r])) * xb.s;
                e_acc += v;
            }
        } else if constexpr (Kind == WTileKind::TILE_Q4K) {
            const auto * row_tiles  = reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt) * n_ct;
            const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(es)  + static_cast<size_t>(row) * super_cols;
            float2 f2 = make_float2(0.0f, 0.0f);
            for (int ct = 0; ct < n_ct; ++ct) {
                if ((ct & 7) == 0) f2 = __half22float2(dm_row_ptr[ct >> 3]);
                const WTileQ4K & tile = row_tiles[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const block_q8_1 & xb = xk[ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                float v = (f2.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2.y * static_cast<float>(tile.m[r])) * xb.s;
                e_acc += v;
            }
        } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
            const auto * row_tiles = reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt) * n_ct;
            for (int ct = 0; ct < n_ct; ++ct) {
                const WTileQ4_0 & tile = row_tiles[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
                const block_q8_1 & xb = xk[ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
                int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                e_acc += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        } else { // TILE_Q6
            const auto * row_tiles = reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt) * n_ct;
            const auto * d_row_ptr = reinterpret_cast<const __half *>(es)  + static_cast<size_t>(row) * super_cols;
            float d_sup = 0.0f;
            for (int ct = 0; ct < n_ct; ++ct) {
                if ((ct & 7) == 0) d_sup = __half2float(d_row_ptr[ct >> 3]);
                const WTileQ6 & tile = row_tiles[ct];
                const uint2    ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t qh = tile.qh[lane];
                const block_q8_1 & xb = xk[ct];
                const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);

                int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
                e_acc += (d_sup * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
            }
        }
        acc += w_k * e_acc;
    }

    const float v = acc + __shfl_xor(acc, 16, kWaveSize);
    if (kh == 0) s_acc[wid][r] = v;
    __syncthreads();

    if (wid == 0 && kh == 0 && row < rows) {
        const float sum = s_acc[0][r] + s_acc[1][r] + s_acc[2][r] + s_acc[3][r];
        if constexpr (sizeof(OutT) == 2) out[static_cast<size_t>(t) * rows + row] = __float2half(sum);
        else                             out[static_cast<size_t>(t) * rows + row] = sum;
    }
}

// ============================================================================
// Expert-Grouped INT8 WMMA MoE for Prefill (batch >= 16, zero atomicAdd!)
// ============================================================================
__global__ void k_moe_group_work_tiles(const int32_t * __restrict__ top_ids,
                                       int32_t * __restrict__ exp_counts,
                                       int32_t * __restrict__ exp_offsets,
                                       int32_t * __restrict__ sorted_pairs,
                                       int32_t * __restrict__ work_tiles,
                                       int32_t * __restrict__ num_work_tiles,
                                       int32_t batch) {
    __shared__ int32_t s_cnt[ModelConfig::kNumExperts];
    __shared__ int32_t s_off[ModelConfig::kNumExperts];
    __shared__ int32_t s_cur[ModelConfig::kNumExperts];
    __shared__ int32_t s_ntiles;

    const int tid = threadIdx.x; // 0..255 (== kNumExperts)
    const int total_pairs = batch * ModelConfig::kNumExpertsUsed;

    s_cnt[tid] = 0;
    if (tid == 0) s_ntiles = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        const int32_t e = top_ids[p];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // Exclusive prefix sum across 256 experts (thread 0, 256 adds = <0.5 us)
    if (tid == 0) {
        int32_t acc = 0;
        for (int e = 0; e < ModelConfig::kNumExperts; ++e) {
            s_off[e] = acc;
            s_cur[e] = acc;
            acc += s_cnt[e];
        }
        exp_offsets[ModelConfig::kNumExperts] = acc;
    }
    __syncthreads();

    exp_counts[tid]  = s_cnt[tid];
    exp_offsets[tid] = s_off[tid];

    // Scatter pair indices into sorted_pairs
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        const int32_t e   = top_ids[p];
        const int32_t dst = atomicAdd(&s_cur[e], 1);
        sorted_pairs[dst] = p;
    }

    // Build <=16-token WMMA work tiles
    const int32_t c = s_cnt[tid];
    if (c > 0) {
        const int32_t nt = (c + 15) >> 4;
        const int32_t base_tile = atomicAdd(&s_ntiles, nt);
        const int32_t off = s_off[tid];
        for (int k = 0; k < nt; ++k) {
            const int32_t t_idx = base_tile + k;
            if (t_idx < kMoeMaxWorkTiles) {
                work_tiles[t_idx * 3 + 0] = tid; // exp_id
                work_tiles[t_idx * 3 + 1] = off + k * 16;
                work_tiles[t_idx * 3 + 2] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        num_work_tiles[0] = min(s_ntiles, kMoeMaxWorkTiles);
    }
}

template <WTileKind Kind>
__global__ void k_wtile_moe_gate_up_swiglu_wmma(const uint8_t * __restrict__ tiles_base,
                                                const uint8_t * __restrict__ scale_base,
                                                size_t exp_tile_stride,
                                                size_t exp_scale_stride,
                                                const block_q8_1 * __restrict__ x_q8_1,
                                                const int32_t * __restrict__ sorted_pairs,
                                                const int32_t * __restrict__ work_tiles,
                                                const int32_t * __restrict__ num_work_tiles,
                                                block_q8_1 * __restrict__ hidden_q8_1,
                                                int32_t n_ct,
                                                int32_t super_cols,
                                                int32_t exp_ffn_local) {
    const int tile_id = blockIdx.y;
    if (tile_id >= num_work_tiles[0]) return;

    __shared__ int32_t s_pair[16];
    __shared__ int32_t s_tok[16];
    __shared__ float   s_xd[16];
    __shared__ float   s_xs[16];
    __shared__ float   s_act[16][32];

    const int qb   = blockIdx.x; // 0 .. exp_ffn_local/32 - 1
    const int wid  = threadIdx.x / kWaveSize; // 0 or 1
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int r    = lane & 15;
    const int kh   = lane >> 4;

    const int32_t exp_id = work_tiles[tile_id * 3 + 0];
    const int32_t t_off  = work_tiles[tile_id * 3 + 1];
    const int32_t count  = work_tiles[tile_id * 3 + 2];

    if (wid == 0 && kh == 0) {
        if (r < count) {
            const int32_t p = sorted_pairs[t_off + r];
            s_pair[r] = p;
            s_tok[r]  = p / ModelConfig::kNumExpertsUsed;
        } else {
            s_pair[r] = -1;
            s_tok[r]  = 0;
        }
    }
    __syncthreads();

    const uint8_t * et = tiles_base + static_cast<size_t>(exp_id) * exp_tile_stride;
    const uint8_t * es = scale_base + static_cast<size_t>(exp_id) * exp_scale_stride;
    const int rt_g  = qb * 2 + wid;
    const int rt_u  = (exp_ffn_local / 16) + rt_g;
    const int row_g = rt_g * 16 + r;
    const int row_u = rt_u * 16 + r;

    float acc_g[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float acc_u[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if constexpr (Kind == WTileKind::TILE_Q8) {
        const auto * tg = reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt_u) * n_ct;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            // Gate
            {
                const WTileQ8 & tile = tg[ct];
                const float wd = __half2float(tile.d[r]);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = reinterpret_cast<const uint2 *>(tile.qs[r])[kh];
                const uint2 a1 = reinterpret_cast<const uint2 *>(tile.qs[16 + r])[kh];
#else
                const uint4 a0 = *reinterpret_cast<const uint4 *>(tile.qs[r]);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(tile.qs[16 + r]);
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_g[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc_g[l]);
                }
            }
            // Up
            {
                const WTileQ8 & tile = tu[ct];
                const float wd = __half2float(tile.d[r]);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = reinterpret_cast<const uint2 *>(tile.qs[r])[kh];
                const uint2 a1 = reinterpret_cast<const uint2 *>(tile.qs[16 + r])[kh];
#else
                const uint4 a0 = *reinterpret_cast<const uint4 *>(tile.qs[r]);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(tile.qs[16 + r]);
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_u[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc_u[l]);
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q5) {
        const auto * tg = reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row_u) * super_cols;
        float dg_d = 0.0f, dg_m = 0.0f, du_d = 0.0f, du_m = 0.0f;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                if (r < count) {
                    const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                    s_xd[r] = xb.d;
                    s_xs[r] = xb.s;
                } else {
                    s_xd[r] = 0.0f;
                    s_xs[r] = 0.0f;
                }
            }
            __syncthreads();

            if ((ct & 7) == 0) {
                float2 f2g = __half22float2(dg[ct >> 3]); dg_d = f2g.x; dg_m = f2g.y;
                float2 f2u = __half22float2(du[ct >> 3]); du_d = f2u.x; du_m = f2u.y;
            }

            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            // Gate
            {
                const WTileQ5 & tile = tg[ct];
                const float dsc = dg_d * static_cast<float>(tile.sc[r]);
                const float dm  = dg_m * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q5_16(tile, r);
                const uint4 u1  = unpack_q5_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_g[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            // Up
            {
                const WTileQ5 & tile = tu[ct];
                const float dsc = du_d * static_cast<float>(tile.sc[r]);
                const float dm  = du_m * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q5_16(tile, r);
                const uint4 u1  = unpack_q5_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_u[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * tg = reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(es)  + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(es)  + static_cast<size_t>(row_u) * super_cols;
        float dg_d = 0.0f, dg_m = 0.0f, du_d = 0.0f, du_m = 0.0f;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                if (r < count) {
                    const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                    s_xd[r] = xb.d;
                    s_xs[r] = xb.s;
                } else {
                    s_xd[r] = 0.0f;
                    s_xs[r] = 0.0f;
                }
            }
            __syncthreads();

            if ((ct & 7) == 0) {
                float2 f2g = __half22float2(dg[ct >> 3]); dg_d = f2g.x; dg_m = f2g.y;
                float2 f2u = __half22float2(du[ct >> 3]); du_d = f2u.x; du_m = f2u.y;
            }

            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            // Gate
            {
                const WTileQ4K & tile = tg[ct];
                const float dsc = dg_d * static_cast<float>(tile.sc[r]);
                const float dm  = dg_m * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q4k_16(tile, r);
                const uint4 u1  = unpack_q4k_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_g[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            // Up
            {
                const WTileQ4K & tile = tu[ct];
                const float dsc = du_d * static_cast<float>(tile.sc[r]);
                const float dm  = du_m * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q4k_16(tile, r);
                const uint4 u1  = unpack_q4k_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_u[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * tg = reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt_u) * n_ct;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            // Gate
            {
                const WTileQ4_0 & tile = tg[ct];
                const float wd = __half2float(tile.d[r]);
                const uint4 u0 = unpack_q4_0_16(tile, r);
                const uint4 u1 = unpack_q4_0_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_g[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc_g[l]);
                }
            }
            // Up
            {
                const WTileQ4_0 & tile = tu[ct];
                const float wd = __half2float(tile.d[r]);
                const uint4 u0 = unpack_q4_0_16(tile, r);
                const uint4 u1 = unpack_q4_0_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_u[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc_u[l]);
                }
            }
            __syncthreads();
        }
    } else { // TILE_Q6
        const auto * tg = reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half *>(es)  + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half *>(es)  + static_cast<size_t>(row_u) * super_cols;
        float dg_d = 0.0f, du_d = 0.0f;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            if ((ct & 7) == 0) {
                dg_d = __half2float(dg[ct >> 3]);
                du_d = __half2float(du[ct >> 3]);
            }

            i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
            uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
            }
#else
            uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
            if (r < count) {
                const block_q8_1 & xb = x_q8_1[static_cast<size_t>(s_tok[r]) * n_ct + ct];
                b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
            }
#endif
            {
                const WTileQ6 & tile = tg[ct];
                const float sc0 = dg_d * static_cast<float>(tile.sc[r]);
                const float sc1 = dg_d * static_cast<float>(tile.sc[16 + r]);
                const uint4 u0  = unpack_q6_16(tile, r);
                const uint4 u1  = unpack_q6_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot0 = wmma_i8_16x16x16(b0, a0, zero);
                i32x8_t dot1 = wmma_i8_16x16x16(b1, a1, zero);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_g[l] += s_xd[j] * (sc0 * static_cast<float>(dot0[l]) + sc1 * static_cast<float>(dot1[l]));
                }
            }
            {
                const WTileQ6 & tile = tu[ct];
                const float sc0 = du_d * static_cast<float>(tile.sc[r]);
                const float sc1 = du_d * static_cast<float>(tile.sc[16 + r]);
                const uint4 u0  = unpack_q6_16(tile, r);
                const uint4 u1  = unpack_q6_16(tile, 16 + r);
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
#else
                const uint4 a0 = u0, a1 = u1;
#endif
                i32x8_t dot0 = wmma_i8_16x16x16(b0, a0, zero);
                i32x8_t dot1 = wmma_i8_16x16x16(b1, a1, zero);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc_u[l] += s_xd[j] * (sc0 * static_cast<float>(dot0[l]) + sc1 * static_cast<float>(dot1[l]));
                }
            }
            __syncthreads();
        }
    }

    // Write SwiGLU results into s_act[j][wid*16 + r]
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int j = wmma_j(lane, l);
        if (j < count) {
            s_act[j][wid * 16 + r] = silu_f(acc_g[l]) * acc_u[l];
        }
    }
    __syncthreads();

    // Both waves quantize the count active tokens' 32-element blocks in parallel!
    const int n_qblk = exp_ffn_local / QK8_0;
    for (int m = wid; m < count; m += 2) {
        const float v    = s_act[m][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d    = amax / 127.0f;
        const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   q    = __float2int_rn(v * invd);
        const float qsum = warp_reduce_sum(static_cast<float>(q));
        const size_t out_idx = static_cast<size_t>(s_pair[m]) * n_qblk + qb;
        hidden_q8_1[out_idx].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            hidden_q8_1[out_idx].d = d;
            hidden_q8_1[out_idx].s = d * qsum;
        }
    }
}

template <WTileKind Kind>
__global__ void k_wtile_moe_down_wmma(const uint8_t * __restrict__ tiles_base,
                                      const uint8_t * __restrict__ scale_base,
                                      size_t exp_tile_stride,
                                      size_t exp_scale_stride,
                                      const block_q8_1 * __restrict__ hidden_q8_1,
                                      const float * __restrict__ top_weights,
                                      const int32_t * __restrict__ sorted_pairs,
                                      const int32_t * __restrict__ work_tiles,
                                      const int32_t * __restrict__ num_work_tiles,
                                      __half * __restrict__ down_slots_f16,
                                      int32_t n_ct,
                                      int32_t super_cols,
                                      int32_t rows,
                                      int32_t n_rt) {
    const int tile_id = blockIdx.y;
    if (tile_id >= num_work_tiles[0]) return;

    __shared__ int32_t s_pair[16];
    __shared__ float   s_wt[16];
    __shared__ float   s_xd[16];
    __shared__ float   s_xs[16];

    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int rt   = blockIdx.x * 4 + wid;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    const int32_t exp_id = work_tiles[tile_id * 3 + 0];
    const int32_t t_off  = work_tiles[tile_id * 3 + 1];
    const int32_t count  = work_tiles[tile_id * 3 + 2];

    if (wid == 0 && kh == 0) {
        if (r < count) {
            const int32_t p = sorted_pairs[t_off + r];
            s_pair[r] = p;
            s_wt[r]   = top_weights[p];
        } else {
            s_pair[r] = 0;
            s_wt[r]   = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t * et = tiles_base + static_cast<size_t>(exp_id) * exp_tile_stride;
    const uint8_t * es = scale_base + static_cast<size_t>(exp_id) * exp_scale_stride;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if constexpr (Kind == WTileKind::TILE_Q8) {
        const auto * row_tiles = (rt < n_rt)
            ? (reinterpret_cast<const WTileQ8 *>(et) + static_cast<size_t>(rt) * n_ct)
            : nullptr;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            if (rt < n_rt) {
                const WTileQ8 & tile = row_tiles[ct];
                const float wd = __half2float(tile.d[r]);
                i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = reinterpret_cast<const uint2 *>(tile.qs[r])[kh];
                const uint2 a1 = reinterpret_cast<const uint2 *>(tile.qs[16 + r])[kh];
                uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                    b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
                }
#else
                const uint4 a0 = *reinterpret_cast<const uint4 *>(tile.qs[r]);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(tile.qs[16 + r]);
                uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                    b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
                }
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc[l]);
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q5) {
        const auto * row_tiles = (rt < n_rt)
            ? (reinterpret_cast<const WTileQ5 *>(et) + static_cast<size_t>(rt) * n_ct)
            : nullptr;
        const auto * dm_row_ptr = (rt < n_rt)
            ? (reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row) * super_cols)
            : nullptr;
        float2 f2 = make_float2(0.0f, 0.0f);

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    s_xd[r] = xb.d;
                    s_xs[r] = xb.s;
                } else {
                    s_xd[r] = 0.0f;
                    s_xs[r] = 0.0f;
                }
            }
            __syncthreads();

            if (rt < n_rt) {
                if ((ct & 7) == 0) f2 = __half22float2(dm_row_ptr[ct >> 3]);
                const WTileQ5 & tile = row_tiles[ct];
                const float dsc = f2.x * static_cast<float>(tile.sc[r]);
                const float dm  = f2.y * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q5_16(tile, r);
                const uint4 u1  = unpack_q5_16(tile, 16 + r);
                i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
                uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                    b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
                }
#else
                const uint4 a0 = u0, a1 = u1;
                uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                    b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
                }
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * row_tiles = (rt < n_rt)
            ? (reinterpret_cast<const WTileQ4K *>(et) + static_cast<size_t>(rt) * n_ct)
            : nullptr;
        const auto * dm_row_ptr = (rt < n_rt)
            ? (reinterpret_cast<const __half2 *>(es) + static_cast<size_t>(row) * super_cols)
            : nullptr;
        float2 f2 = make_float2(0.0f, 0.0f);

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    s_xd[r] = xb.d;
                    s_xs[r] = xb.s;
                } else {
                    s_xd[r] = 0.0f;
                    s_xs[r] = 0.0f;
                }
            }
            __syncthreads();

            if (rt < n_rt) {
                if ((ct & 7) == 0) f2 = __half22float2(dm_row_ptr[ct >> 3]);
                const WTileQ4K & tile = row_tiles[ct];
                const float dsc = f2.x * static_cast<float>(tile.sc[r]);
                const float dm  = f2.y * static_cast<float>(tile.m[r]);
                const uint4 u0  = unpack_q4k_16(tile, r);
                const uint4 u1  = unpack_q4k_16(tile, 16 + r);
                i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
                uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                    b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
                }
#else
                const uint4 a0 = u0, a1 = u1;
                uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                    b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
                }
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc[l] += (dsc * s_xd[j]) * static_cast<float>(dot[l]) - dm * s_xs[j];
                }
            }
            __syncthreads();
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * row_tiles = (rt < n_rt)
            ? (reinterpret_cast<const WTileQ4_0 *>(et) + static_cast<size_t>(rt) * n_ct)
            : nullptr;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            if (rt < n_rt) {
                const WTileQ4_0 & tile = row_tiles[ct];
                const float wd = __half2float(tile.d[r]);
                const uint4 u0 = unpack_q4_0_16(tile, r);
                const uint4 u1 = unpack_q4_0_16(tile, 16 + r);
                i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
                uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                    b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
                }
#else
                const uint4 a0 = u0, a1 = u1;
                uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                    b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
                }
#endif
                i32x8_t dot = wmma_i8_16x16x16(b0, a0, zero);
                dot         = wmma_i8_16x16x16(b1, a1, dot);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc[l] = fmaf(wd * s_xd[j], static_cast<float>(dot[l]), acc[l]);
                }
            }
            __syncthreads();
        }
    } else { // TILE_Q6
        const auto * row_tiles = (rt < n_rt)
            ? (reinterpret_cast<const WTileQ6 *>(et) + static_cast<size_t>(rt) * n_ct)
            : nullptr;
        const auto * d_row_ptr = (rt < n_rt)
            ? (reinterpret_cast<const __half *>(es) + static_cast<size_t>(row) * super_cols)
            : nullptr;
        float d_sup = 0.0f;

        for (int ct = 0; ct < n_ct; ++ct) {
            if (wid == 0 && kh == 0) {
                s_xd[r] = (r < count) ? hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct].d : 0.0f;
            }
            __syncthreads();

            if (rt < n_rt) {
                if ((ct & 7) == 0) d_sup = __half2float(d_row_ptr[ct >> 3]);
                const WTileQ6 & tile = row_tiles[ct];
                const float sc0 = d_sup * static_cast<float>(tile.sc[r]);
                const float sc1 = d_sup * static_cast<float>(tile.sc[16 + r]);
                const uint4 u0  = unpack_q6_16(tile, r);
                const uint4 u1  = unpack_q6_16(tile, 16 + r);
                i32x8_t zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__gfx1200__) || defined(__gfx1201__)
                const uint2 a0 = (kh == 0) ? make_uint2(u0.x, u0.y) : make_uint2(u0.z, u0.w);
                const uint2 a1 = (kh == 0) ? make_uint2(u1.x, u1.y) : make_uint2(u1.z, u1.w);
                uint2 b0 = { 0, 0 }, b1 = { 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = reinterpret_cast<const uint2 *>(xb.qs)[kh];
                    b1 = reinterpret_cast<const uint2 *>(xb.qs + 16)[kh];
                }
#else
                const uint4 a0 = u0, a1 = u1;
                uint4 b0 = { 0, 0, 0, 0 }, b1 = { 0, 0, 0, 0 };
                if (r < count) {
                    const block_q8_1 & xb = hidden_q8_1[static_cast<size_t>(s_pair[r]) * n_ct + ct];
                    b0 = *reinterpret_cast<const uint4 *>(xb.qs);
                    b1 = *reinterpret_cast<const uint4 *>(xb.qs + 16);
                }
#endif
                i32x8_t dot0 = wmma_i8_16x16x16(b0, a0, zero);
                i32x8_t dot1 = wmma_i8_16x16x16(b1, a1, zero);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int j = wmma_j(lane, l);
                    acc[l] += s_xd[j] * (sc0 * static_cast<float>(dot0[l]) + sc1 * static_cast<float>(dot1[l]));
                }
            }
            __syncthreads();
        }
    }

    if (rt < n_rt && row < rows) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j = wmma_j(lane, l);
            if (j < count) {
                down_slots_f16[static_cast<size_t>(s_pair[j]) * rows + row] = __float2half(acc[l] * s_wt[j]);
            }
        }
    }
}

__global__ void k_moe_reduce_8_to_f16(const __half * __restrict__ down_slots_f16,
                                      __half * __restrict__ out_f16,
                                      int32_t rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= rows) return;
    const __half * base = down_slots_f16 + static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed * rows + i;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < ModelConfig::kNumExpertsUsed; ++k) {
        sum += __half2float(base[static_cast<size_t>(k) * rows]);
    }
    out_f16[static_cast<size_t>(t) * rows + i] = __float2half(sum);
}

// ============================================================================
// Fused Shared Expert (GPU 0 only):
//   1. Gate+Up+SwiGLU+q8_1 (1 kernel, supports Q8/Q6/Q5)
//   2. Down+GatedAdd into FP16 partial (1 kernel, supports Q8/Q6/Q5)
// ============================================================================
template <WTileKind Kind>
__global__ void k_wtile_shexp_gate_up_swiglu(const uint8_t * __restrict__ tiles,
                                             const uint8_t * __restrict__ scales,
                                             const block_q8_1 * __restrict__ x_q8_1,
                                             block_q8_1 * __restrict__ hidden_q8_1,
                                             int32_t n_ct,
                                             int32_t super_cols,
                                             int32_t ffn_dim) {
    __shared__ float s_g[2][4][16];
    __shared__ float s_u[2][4][16];
    __shared__ float s_act[32];

    const int qb   = blockIdx.x; // 0 .. ffn_dim/32 - 1 (16 blocks for ffn_dim=512)
    const int t    = blockIdx.y;
    const int wid  = threadIdx.x / kWaveSize; // 0..7
    const int lane = threadIdx.x % kWaveSize;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int w_rt = wid >> 2; // 0 or 1
    const int w_k  = wid & 3;  // 0..3 (4-way K split -> 128 waves total)

    const int rt_g  = qb * 2 + w_rt;
    const int rt_u  = (ffn_dim / 16) + rt_g;
    const int row_g = rt_g * 16 + r;
    const int row_u = rt_u * 16 + r;

    const block_q8_1 * xt = x_q8_1 + static_cast<size_t>(t) * n_ct;
    float acc_g = 0.0f, acc_u = 0.0f;

    if constexpr (Kind == WTileKind::TILE_Q8) {
        const auto * tg = reinterpret_cast<const WTileQ8 *>(tiles) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ8 *>(tiles) + static_cast<size_t>(rt_u) * n_ct;
        for (int ct = w_k; ct < n_ct; ct += 4) {
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            {
                const WTileQ8 & tile = tg[ct];
                const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                acc_g += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ8 & tile = tu[ct];
                const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                acc_u += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q6) {
        const auto * tg = reinterpret_cast<const WTileQ6 *>(tiles) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ6 *>(tiles) + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half *>(scales) + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half *>(scales) + static_cast<size_t>(row_u) * super_cols;
        for (int ct = w_k; ct < n_ct; ct += 4) {
            const float dg_d = __half2float(dg[ct >> 3]);
            const float du_d = __half2float(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            {
                const WTileQ6 & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t qh = tile.qh[lane];
                int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
                acc_g += (dg_d * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ6 & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t qh = tile.qh[lane];
                int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
                acc_u += (du_d * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * tg = reinterpret_cast<const WTileQ4K *>(tiles)  + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4K *>(tiles)  + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(scales)  + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(scales)  + static_cast<size_t>(row_u) * super_cols;
        for (int ct = w_k; ct < n_ct; ct += 4) {
            const float2 f2g = __half22float2(dg[ct >> 3]);
            const float2 f2u = __half22float2(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            {
                const WTileQ4K & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                float v = (f2g.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2g.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_g += v;
            }
            {
                const WTileQ4K & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                float v = (f2u.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2u.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_u += v;
            }
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * tg = reinterpret_cast<const WTileQ4_0 *>(tiles) + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ4_0 *>(tiles) + static_cast<size_t>(rt_u) * n_ct;
        for (int ct = w_k; ct < n_ct; ct += 4) {
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            {
                const WTileQ4_0 & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
                int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                acc_g += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
            {
                const WTileQ4_0 & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
                int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
                acc_u += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
            }
        }
    } else {
        const auto * tg = reinterpret_cast<const WTileQ5 *>(tiles)  + static_cast<size_t>(rt_g) * n_ct;
        const auto * tu = reinterpret_cast<const WTileQ5 *>(tiles)  + static_cast<size_t>(rt_u) * n_ct;
        const auto * dg = reinterpret_cast<const __half2 *>(scales) + static_cast<size_t>(row_g) * super_cols;
        const auto * du = reinterpret_cast<const __half2 *>(scales) + static_cast<size_t>(row_u) * super_cols;
        for (int ct = w_k; ct < n_ct; ct += 4) {
            const float2 f2g = __half22float2(dg[ct >> 3]);
            const float2 f2u = __half22float2(du[ct >> 3]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            {
                const WTileQ5 & tile = tg[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t h16 = tile.qh[lane];
                int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
                float v = (f2g.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2g.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_g += v;
            }
            {
                const WTileQ5 & tile = tu[ct];
                const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
                const uint32_t h16 = tile.qh[lane];
                int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
                dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
                dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
                dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
                float v = (f2u.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
                if (kh == 0) v -= (f2u.y * static_cast<float>(tile.m[r])) * xb.s;
                acc_u += v;
            }
        }
    }

    const float g = acc_g + __shfl_xor(acc_g, 16, kWaveSize);
    const float u = acc_u + __shfl_xor(acc_u, 16, kWaveSize);
    if (kh == 0) {
        s_g[w_rt][w_k][r] = g;
        s_u[w_rt][w_k][r] = u;
    }
    __syncthreads();

    if (w_k == 0 && kh == 0) {
        const float gt = s_g[w_rt][0][r] + s_g[w_rt][1][r] + s_g[w_rt][2][r] + s_g[w_rt][3][r];
        const float ut = s_u[w_rt][0][r] + s_u[w_rt][1][r] + s_u[w_rt][2][r] + s_u[w_rt][3][r];
        s_act[w_rt * 16 + r] = silu_f(gt) * ut;
    }
    __syncthreads();

    if (wid == 0) {
        const float v    = s_act[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d    = amax / 127.0f;
        const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   q    = __float2int_rn(v * invd);
        const float qsum = warp_reduce_sum(static_cast<float>(q));
        const size_t out_idx = static_cast<size_t>(t) * (ffn_dim / QK8_0) + qb;
        hidden_q8_1[out_idx].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) { hidden_q8_1[out_idx].d = d; hidden_q8_1[out_idx].s = d * qsum; }
    }
}

template <WTileKind Kind>
__global__ void k_wtile_shexp_down_gated_add_f16(const uint8_t * __restrict__ tiles,
                                                 const uint8_t * __restrict__ scales,
                                                 const block_q8_1 * __restrict__ hidden_q8_1,
                                                 const float * __restrict__ cur,
                                                 const float * __restrict__ shexp_gate_w,
                                                 __half * __restrict__ moe_partial_f16,
                                                 int32_t n_ct,
                                                 int32_t super_cols,
                                                 int32_t rows) {
    __shared__ float s_acc[4][16];
    __shared__ float s_gate;

    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x;
    const int t    = blockIdx.y;
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = rt * 16 + r;

    // Wave 0 computes scalar gate = sigmoid(dot(cur[t], shexp_gate_w)) from L2 cache
    if (wid == 0) {
        const float * ct = cur + static_cast<size_t>(t) * rows;
        float gd = 0.0f;
        for (int i = lane; i < rows; i += kWaveSize) gd += ct[i] * shexp_gate_w[i];
        gd = warp_reduce_sum(gd);
        if (lane == 0) s_gate = 1.0f / (1.0f + expf(-gd));
    }

    const block_q8_1 * xt = hidden_q8_1 + static_cast<size_t>(t) * n_ct;
    float acc = 0.0f;

    if constexpr (Kind == WTileKind::TILE_Q8) {
        const auto * row_tiles = reinterpret_cast<const WTileQ8 *>(tiles) + static_cast<size_t>(rt) * n_ct;
        for (int ct = wid; ct < n_ct; ct += 4) {
            const WTileQ8 & tile = row_tiles[ct];
            const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qs[lane]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
            acc += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
        }
    } else if constexpr (Kind == WTileKind::TILE_Q6) {
        const auto * row_tiles = reinterpret_cast<const WTileQ6 *>(tiles) + static_cast<size_t>(rt) * n_ct;
        const auto * d_row_ptr = reinterpret_cast<const __half *>(scales) + static_cast<size_t>(row) * super_cols;
        for (int ct = wid; ct < n_ct; ct += 4) {
            const float d_sup = __half2float(d_row_ptr[ct >> 3]);
            const WTileQ6 & tile = row_tiles[ct];
            const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const uint32_t qh = tile.qh[lane];
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q6_to_s8x4((ql.x & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4)),        static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q6_to_s8x4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4)), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q6_to_s8x4((ql.y & 0x0F0F0F0Fu)        | (((qh >> 4) & 0x03030303u) << 4)), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q6_to_s8x4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4)), static_cast<int32_t>(xv.w), dot);
            acc += (d_sup * static_cast<float>(tile.sc[lane]) * xb.d) * static_cast<float>(dot);
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4K) {
        const auto * row_tiles  = reinterpret_cast<const WTileQ4K *>(tiles) + static_cast<size_t>(rt) * n_ct;
        const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(scales) + static_cast<size_t>(row) * super_cols;
        for (int ct = wid; ct < n_ct; ct += 4) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            const WTileQ4K & tile = row_tiles[ct];
            const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
            float v = (f2.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= (f2.y * static_cast<float>(tile.m[r])) * xb.s;
            acc += v;
        }
    } else if constexpr (Kind == WTileKind::TILE_Q4_0) {
        const auto * row_tiles = reinterpret_cast<const WTileQ4_0 *>(tiles) + static_cast<size_t>(rt) * n_ct;
        for (int ct = wid; ct < n_ct; ct += 4) {
            const WTileQ4_0 & tile = row_tiles[ct];
            const uint2 ql = *reinterpret_cast<const uint2 *>(tile.qs[lane]);
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(q4_to_s8x4(ql.x & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(q4_to_s8x4((ql.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(q4_to_s8x4(ql.y & 0x0F0F0F0Fu),        static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(q4_to_s8x4((ql.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv.w), dot);
            acc += (__half2float(tile.d[r]) * xb.d) * static_cast<float>(dot);
        }
    } else {
        const auto * row_tiles  = reinterpret_cast<const WTileQ5 *>(tiles)  + static_cast<size_t>(rt) * n_ct;
        const auto * dm_row_ptr = reinterpret_cast<const __half2 *>(scales) + static_cast<size_t>(row) * super_cols;
        for (int ct = wid; ct < n_ct; ct += 4) {
            const float2 f2 = __half22float2(dm_row_ptr[ct >> 3]);
            const WTileQ5 & tile = row_tiles[ct];
            const uint2 ql = *reinterpret_cast<const uint2 *>(tile.ql[lane]);
            const uint32_t h16 = tile.qh[lane];
            const block_q8_1 & xb = xt[ct];
            const uint4 xv = *reinterpret_cast<const uint4 *>(xb.qs + kh * 16);
            int32_t dot = dp4a(static_cast<int32_t>((ql.x & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  0)), static_cast<int32_t>(xv.x), 0);
            dot         = dp4a(static_cast<int32_t>(((ql.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >>  4)), static_cast<int32_t>(xv.y), dot);
            dot         = dp4a(static_cast<int32_t>((ql.y & 0x0F0F0F0Fu)        | expand_4bits_to_hi5(h16 >>  8)), static_cast<int32_t>(xv.z), dot);
            dot         = dp4a(static_cast<int32_t>(((ql.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_hi5(h16 >> 12)), static_cast<int32_t>(xv.w), dot);
            float v = (f2.x * static_cast<float>(tile.sc[r]) * xb.d) * static_cast<float>(dot);
            if (kh == 0) v -= (f2.y * static_cast<float>(tile.m[r])) * xb.s;
            acc += v;
        }
    }

    const float v = acc + __shfl_xor(acc, 16, kWaveSize);
    if (kh == 0) s_acc[wid][r] = v;
    __syncthreads();

    if (wid == 0 && kh == 0 && row < rows) {
        const float sum = s_acc[0][r] + s_acc[1][r] + s_acc[2][r] + s_acc[3][r];
        const size_t oidx = static_cast<size_t>(t) * rows + row;
        moe_partial_f16[oidx] = __float2half(__half2float(moe_partial_f16[oidx]) + sum * s_gate);
    }
}

using f32x8_t = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using bf16x8_t = short __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f32x8_t wmma_bf16_16x16x16(bf16x8_t a, bf16x8_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using bf16x16_t = short __attribute__((ext_vector_type(16)));
__device__ __forceinline__ f32x8_t wmma_bf16_16x16x16(bf16x16_t a, bf16x16_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
#else
using bf16x16_t = short __attribute__((ext_vector_type(16)));
__device__ __forceinline__ f32x8_t wmma_bf16_16x16x16(bf16x16_t, bf16x16_t, f32x8_t c) { return c; }
#endif

__device__ __forceinline__ short f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<short>(u >> 16);
}

// Native RDNA3 & RDNA4 BF16 WMMA GEMM for batch > 4 (replaces scalar k_gemv_bf16 for PLE & QSA Indexer!)
// Grid: ((rows + 63) / 64, (batch + 31) / 32), Block: 128 (4 waves = 64 rows x 32 tokens)
template <bool XIsBF16>
__global__ void k_gemm_bf16_wmma(const uint16_t * __restrict__ W,
                                 const void * __restrict__ x,
                                 float * __restrict__ y,
                                 int32_t cols,
                                 int32_t rows,
                                 int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int r    = lane & 15;
    const int kh   = lane >> 4;
    const int row  = (blockIdx.x * 4 + wid) * 16 + r;
    const int t0   = blockIdx.y * 32;

    f32x8_t acc[2];
    acc[0] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    acc[1] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const uint16_t * wr = (row < rows) ? (W + static_cast<size_t>(row) * cols) : nullptr;

    for (int k = 0; k < cols; k += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        bf16x8_t a_frag = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (wr) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + k + kh * 8);
            const short * sp = reinterpret_cast<const short *>(&wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) a_frag[i] = sp[i];
        }
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            bf16x8_t b_frag = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (t_idx < batch) {
                if constexpr (XIsBF16) {
                    const uint16_t * xt = static_cast<const uint16_t *>(x) + static_cast<size_t>(t_idx) * cols + k + kh * 8;
                    const uint4 xv = *reinterpret_cast<const uint4 *>(xt);
                    const short * sp = reinterpret_cast<const short *>(&xv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) b_frag[i] = sp[i];
                } else {
                    const float * xt = static_cast<const float *>(x) + static_cast<size_t>(t_idx) * cols + k + kh * 8;
                    const float4 x0 = *reinterpret_cast<const float4 *>(xt);
                    const float4 x1 = *reinterpret_cast<const float4 *>(xt + 4);
                    b_frag[0] = f32_to_bf16_s(x0.x); b_frag[1] = f32_to_bf16_s(x0.y);
                    b_frag[2] = f32_to_bf16_s(x0.z); b_frag[3] = f32_to_bf16_s(x0.w);
                    b_frag[4] = f32_to_bf16_s(x1.x); b_frag[5] = f32_to_bf16_s(x1.y);
                    b_frag[6] = f32_to_bf16_s(x1.z); b_frag[7] = f32_to_bf16_s(x1.w);
                }
            }
            acc[tb] = wmma_bf16_16x16x16(b_frag, a_frag, acc[tb]);
        }
#else
        bf16x16_t a_frag = { 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0 };
        if (wr) {
            const uint4 w0 = *reinterpret_cast<const uint4 *>(wr + k);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wr + k + 8);
            const short * s0 = reinterpret_cast<const short *>(&w0);
            const short * s1 = reinterpret_cast<const short *>(&w1);
#pragma unroll
            for (int i = 0; i < 8; ++i) { a_frag[i] = s0[i]; a_frag[8 + i] = s1[i]; }
        }
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            bf16x16_t b_frag = { 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0 };
            if (t_idx < batch) {
                if constexpr (XIsBF16) {
                    const uint16_t * xt = static_cast<const uint16_t *>(x) + static_cast<size_t>(t_idx) * cols + k;
                    const uint4 x0 = *reinterpret_cast<const uint4 *>(xt);
                    const uint4 x1 = *reinterpret_cast<const uint4 *>(xt + 8);
                    const short * s0 = reinterpret_cast<const short *>(&x0);
                    const short * s1 = reinterpret_cast<const short *>(&x1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { b_frag[i] = s0[i]; b_frag[8 + i] = s1[i]; }
                } else {
                    const float * xt = static_cast<const float *>(x) + static_cast<size_t>(t_idx) * cols + k;
                    for (int i = 0; i < 16; ++i) b_frag[i] = f32_to_bf16_s(xt[i]);
                }
            }
            acc[tb] = wmma_bf16_16x16x16(b_frag, a_frag, acc[tb]);
        }
#endif
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

// ============================================================================
// BF16 GEMV/GEMM (supports FP32 or BF16 input x)
// ============================================================================
template <bool XIsBF16>
__global__ void k_gemv_bf16(const uint16_t * __restrict__ W,
                            const void * __restrict__ x,
                            float * __restrict__ y,
                            int32_t cols,
                            int32_t rows) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int row  = blockIdx.x * 4 + wid;
    const int t    = blockIdx.y;
    if (row >= rows) return;

    const uint16_t * wr = W + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    if constexpr (XIsBF16) {
        const uint16_t * xt = static_cast<const uint16_t *>(x) + static_cast<size_t>(t) * cols;
        for (int i = lane * 2; i < cols; i += kWaveSize * 2) {
            acc += bf16_to_f32(wr[i])     * bf16_to_f32(xt[i]);
            acc += bf16_to_f32(wr[i + 1]) * bf16_to_f32(xt[i + 1]);
        }
    } else {
        const float * xt = static_cast<const float *>(x) + static_cast<size_t>(t) * cols;
        for (int i = lane * 2; i < cols; i += kWaveSize * 2) {
            acc += bf16_to_f32(wr[i])     * xt[i];
            acc += bf16_to_f32(wr[i + 1]) * xt[i + 1];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(t) * rows + row] = acc;
}

template <typename OutT>
void dispatch_wtile_matmul(const WTileMatrix & w, const void * x_q8_1, OutT * y, int32_t batch, hipStream_t stream) {
    const int32_t n_rt = w.rows_pad / kWTileRows;
    const int32_t n_ct = w.cols / kWTileCols;
    const int32_t gx   = (n_rt + 3) / 4;
    const auto *  xq   = static_cast<const block_q8_1 *>(x_q8_1);

    if (batch <= 4) {
        auto launch_b = [&]<int B>() {
            // Skinny high-K matrices (e.g. hc_down_inject [260 x 8192]): Split-K for 100% CU utilization!
            if constexpr (sizeof(OutT) == 4) {
                if (n_rt <= 32 && n_ct >= 64) {
                    const int32_t split_k = (n_ct >= 128) ? 8 : 4;
                    const int32_t n_out   = w.rows * B;
                    hipLaunchKernelGGL(k_zero_f32, dim3((n_out + 255) / 256), dim3(256), 0, stream, y, n_out);
                    switch (w.kind) {
                        case WTileKind::TILE_Q8:
                            hipLaunchKernelGGL((k_wtile_q8_gemv_splitk<B>), dim3(n_rt, split_k), dim3(128), 0, stream,
                                               static_cast<const WTileQ8 *>(w.tiles), xq, y, n_ct, w.rows, split_k);
                            return;
                        case WTileKind::TILE_Q6:
                            hipLaunchKernelGGL((k_wtile_gemv_splitk<WTileKind::TILE_Q6, B>), dim3(n_rt, split_k), dim3(128), 0, stream,
                                               static_cast<const uint8_t *>(w.tiles), static_cast<const uint8_t *>(w.super_scale),
                                               xq, y, n_ct, w.super_cols, w.rows, split_k);
                            return;
                        case WTileKind::TILE_Q5:
                            hipLaunchKernelGGL((k_wtile_gemv_splitk<WTileKind::TILE_Q5, B>), dim3(n_rt, split_k), dim3(128), 0, stream,
                                               static_cast<const uint8_t *>(w.tiles), static_cast<const uint8_t *>(w.super_scale),
                                               xq, y, n_ct, w.super_cols, w.rows, split_k);
                            return;
                        case WTileKind::TILE_Q4K:
                            hipLaunchKernelGGL((k_wtile_gemv_splitk<WTileKind::TILE_Q4K, B>), dim3(n_rt, split_k), dim3(128), 0, stream,
                                               static_cast<const uint8_t *>(w.tiles), static_cast<const uint8_t *>(w.super_scale),
                                               xq, y, n_ct, w.super_cols, w.rows, split_k);
                            return;
                        case WTileKind::TILE_Q4_0:
                            hipLaunchKernelGGL((k_wtile_gemv_splitk<WTileKind::TILE_Q4_0, B>), dim3(n_rt, split_k), dim3(128), 0, stream,
                                               static_cast<const uint8_t *>(w.tiles), static_cast<const uint8_t *>(w.super_scale),
                                               xq, y, n_ct, w.super_cols, w.rows, split_k);
                            return;
                        default: break;
                    }
                }
            }
            // Medium matrices (n_rt <= 256, n_ct >= 16): 1 row-tile/block, 4-wave K-split (zero atomicAdd!)
            if (n_rt <= 256 && n_ct >= 16) {
                switch (w.kind) {
                    case WTileKind::TILE_Q8:
                        hipLaunchKernelGGL((k_wtile_q8_gemv_k4<OutT, B>), dim3(n_rt), dim3(128), 0, stream,
                                           static_cast<const WTileQ8 *>(w.tiles), xq, y, n_ct, w.rows);
                        return;
                    case WTileKind::TILE_Q6:
                        hipLaunchKernelGGL((k_wtile_q6_gemv_k4<OutT, B>), dim3(n_rt), dim3(128), 0, stream,
                                           static_cast<const WTileQ6 *>(w.tiles),
                                           static_cast<const __half *>(w.super_scale),
                                           xq, y, n_ct, w.super_cols, w.rows);
                        return;
                    case WTileKind::TILE_Q5:
                        hipLaunchKernelGGL((k_wtile_q5_gemv_k4<OutT, B>), dim3(n_rt), dim3(128), 0, stream,
                                           static_cast<const WTileQ5 *>(w.tiles),
                                           static_cast<const __half2 *>(w.super_scale),
                                           xq, y, n_ct, w.super_cols, w.rows);
                        return;
                    case WTileKind::TILE_Q4K:
                        hipLaunchKernelGGL((k_wtile_q4k_gemv_k4<OutT, B>), dim3(n_rt), dim3(128), 0, stream,
                                           static_cast<const WTileQ4K *>(w.tiles),
                                           static_cast<const __half2 *>(w.super_scale),
                                           xq, y, n_ct, w.super_cols, w.rows);
                        return;
                    case WTileKind::TILE_Q4_0:
                        hipLaunchKernelGGL((k_wtile_q4_0_gemv_k4<OutT, B>), dim3(n_rt), dim3(128), 0, stream,
                                           static_cast<const WTileQ4_0 *>(w.tiles), xq, y, n_ct, w.rows);
                        return;
                    default: break;
                }
            }
            switch (w.kind) {
                case WTileKind::TILE_Q8:
                    hipLaunchKernelGGL((k_wtile_q8_gemv<OutT, B>), dim3(gx), dim3(128), 0, stream,
                                       static_cast<const WTileQ8 *>(w.tiles), xq, y, n_ct, w.rows, n_rt);
                    return;
                case WTileKind::TILE_Q6:
                    hipLaunchKernelGGL((k_wtile_q6_gemv<OutT, B>), dim3(gx), dim3(128), 0, stream,
                                       static_cast<const WTileQ6 *>(w.tiles),
                                       static_cast<const __half *>(w.super_scale),
                                       xq, y, n_ct, w.super_cols, w.rows, n_rt);
                    return;
                case WTileKind::TILE_Q5:
                    hipLaunchKernelGGL((k_wtile_q5_gemv<OutT, B>), dim3(gx), dim3(128), 0, stream,
                                       static_cast<const WTileQ5 *>(w.tiles),
                                       static_cast<const __half2 *>(w.super_scale),
                                       xq, y, n_ct, w.super_cols, w.rows, n_rt);
                    return;
                case WTileKind::TILE_Q4K:
                    hipLaunchKernelGGL((k_wtile_q4k_gemv<OutT, B>), dim3(gx), dim3(128), 0, stream,
                                       static_cast<const WTileQ4K *>(w.tiles),
                                       static_cast<const __half2 *>(w.super_scale),
                                       xq, y, n_ct, w.super_cols, w.rows, n_rt);
                    return;
                case WTileKind::TILE_Q4_0:
                    hipLaunchKernelGGL((k_wtile_q4_0_gemv<OutT, B>), dim3(gx), dim3(128), 0, stream,
                                       static_cast<const WTileQ4_0 *>(w.tiles), xq, y, n_ct, w.rows, n_rt);
                    return;
                default:
                    std::fprintf(stderr, "dispatch_wtile_matmul: unsupported kind %d\n", static_cast<int>(w.kind));
                    std::exit(1);
            }
        };
        if (batch == 1) { launch_b.template operator()<1>(); return; }
        if (batch == 2) { launch_b.template operator()<2>(); return; }
        if (batch == 3) { launch_b.template operator()<3>(); return; }
        launch_b.template operator()<4>();
        return;
    }

    const int32_t gy = (batch + 31) / 32;
    switch (w.kind) {
        case WTileKind::TILE_Q8:
            hipLaunchKernelGGL(k_wtile_q8_wmma<OutT>, dim3(gx, gy), dim3(128), 0, stream,
                               static_cast<const WTileQ8 *>(w.tiles), xq, y, n_ct, w.rows, n_rt, batch);
            return;
        case WTileKind::TILE_Q6:
            hipLaunchKernelGGL(k_wtile_q6_wmma<OutT>, dim3(gx, gy), dim3(128), 0, stream,
                               static_cast<const WTileQ6 *>(w.tiles),
                               static_cast<const __half *>(w.super_scale),
                               xq, y, n_ct, w.super_cols, w.rows, n_rt, batch);
            return;
        case WTileKind::TILE_Q5:
            hipLaunchKernelGGL(k_wtile_q5_wmma<OutT>, dim3(gx, gy), dim3(128), 0, stream,
                               static_cast<const WTileQ5 *>(w.tiles),
                               static_cast<const __half2 *>(w.super_scale),
                               xq, y, n_ct, w.super_cols, w.rows, n_rt, batch);
            return;
        case WTileKind::TILE_Q4K:
            hipLaunchKernelGGL(k_wtile_q4k_wmma<OutT>, dim3(gx, gy), dim3(128), 0, stream,
                               static_cast<const WTileQ4K *>(w.tiles),
                               static_cast<const __half2 *>(w.super_scale),
                               xq, y, n_ct, w.super_cols, w.rows, n_rt, batch);
            return;
        case WTileKind::TILE_Q4_0:
            hipLaunchKernelGGL(k_wtile_q4_0_wmma<OutT>, dim3(gx, gy), dim3(128), 0, stream,
                               static_cast<const WTileQ4_0 *>(w.tiles), xq, y, n_ct, w.rows, n_rt, batch);
            return;
        default:
            std::fprintf(stderr, "dispatch_wtile_matmul: unsupported kind %d\n", static_cast<int>(w.kind));
            std::exit(1);
    }
}

} // namespace

void launch_quantize_q8_1(const float * x, void * y_q8_1, int32_t n, int32_t batch, hipStream_t stream) {
    const int total_blocks = (n / QK8_0) * batch;
    hipLaunchKernelGGL(k_quantize_q8_1, dim3((total_blocks + 3) / 4), dim3(128), 0, stream,
                       x, static_cast<block_q8_1 *>(y_q8_1), total_blocks);
}

void launch_wtile_matmul(const WTileMatrix & w, const void * x_q8_1,
                         float * y_f32, __half * y_f16,
                         int32_t batch, hipStream_t stream) {
    if (y_f16) dispatch_wtile_matmul<__half>(w, x_q8_1, y_f16, batch, stream);
    else       dispatch_wtile_matmul<float>(w, x_q8_1, y_f32, batch, stream);
}

void launch_wtile_moe_gate_up_swiglu(const WTileMatrix & w_gate_up_exps,
                                     const void * x_q8_1,
                                     const int32_t * top_ids,
                                     void * hidden_q8_1,
                                     int32_t batch, hipStream_t stream) {
    const int32_t exp_ffn_local = w_gate_up_exps.rows / 2;
    const int32_t n_ct          = w_gate_up_exps.cols / kWTileCols;
    const dim3 grid(exp_ffn_local / QK8_0, ModelConfig::kNumExpertsUsed, batch);
    const dim3 block(128);
    auto launch = [&]<WTileKind K>() {
        hipLaunchKernelGGL(k_wtile_moe_gate_up_swiglu<K>, grid, block, 0, stream,
                           static_cast<const uint8_t *>(w_gate_up_exps.tiles),
                           static_cast<const uint8_t *>(w_gate_up_exps.super_scale),
                           w_gate_up_exps.expert_tile_stride, w_gate_up_exps.expert_scale_stride,
                           static_cast<const block_q8_1 *>(x_q8_1), top_ids,
                           static_cast<block_q8_1 *>(hidden_q8_1),
                           n_ct, w_gate_up_exps.super_cols, exp_ffn_local);
    };
    switch (w_gate_up_exps.kind) {
        case WTileKind::TILE_Q8:   launch.template operator()<WTileKind::TILE_Q8>();   break;
        case WTileKind::TILE_Q6:   launch.template operator()<WTileKind::TILE_Q6>();   break;
        case WTileKind::TILE_Q5:   launch.template operator()<WTileKind::TILE_Q5>();   break;
        case WTileKind::TILE_Q4K:  launch.template operator()<WTileKind::TILE_Q4K>();  break;
        case WTileKind::TILE_Q4_0: launch.template operator()<WTileKind::TILE_Q4_0>(); break;
        default:
            std::fprintf(stderr, "launch_wtile_moe_gate_up_swiglu: unsupported kind %d\n", static_cast<int>(w_gate_up_exps.kind));
            std::exit(1);
    }
}

void launch_wtile_moe_down_accum(const WTileMatrix & w_down_exps,
                                 const void * hidden_q8_1,
                                 const int32_t * top_ids,
                                 const float * top_weights,
                                 float * out_f32, __half * out_f16,
                                 int32_t batch, hipStream_t stream) {
    const int32_t n_rt = w_down_exps.rows_pad / kWTileRows;
    const int32_t n_ct = w_down_exps.cols / kWTileCols;
    const dim3 grid(n_rt, batch);
    auto dispatch_out = [&]<typename OutT>(OutT * out) {
        auto launch = [&]<WTileKind K>() {
            hipLaunchKernelGGL((k_wtile_moe_down_accum<K, OutT>), grid, dim3(128), 0, stream,
                               static_cast<const uint8_t *>(w_down_exps.tiles),
                               static_cast<const uint8_t *>(w_down_exps.super_scale),
                               w_down_exps.expert_tile_stride, w_down_exps.expert_scale_stride,
                               static_cast<const block_q8_1 *>(hidden_q8_1), top_ids, top_weights,
                               out, n_ct, w_down_exps.super_cols, w_down_exps.rows, n_rt);
        };
        switch (w_down_exps.kind) {
            case WTileKind::TILE_Q8:   launch.template operator()<WTileKind::TILE_Q8>();   break;
            case WTileKind::TILE_Q6:   launch.template operator()<WTileKind::TILE_Q6>();   break;
            case WTileKind::TILE_Q5:   launch.template operator()<WTileKind::TILE_Q5>();   break;
            case WTileKind::TILE_Q4K:  launch.template operator()<WTileKind::TILE_Q4K>();  break;
            case WTileKind::TILE_Q4_0: launch.template operator()<WTileKind::TILE_Q4_0>(); break;
            default:
                std::fprintf(stderr, "launch_wtile_moe_down_accum: unsupported kind %d\n", static_cast<int>(w_down_exps.kind));
                std::exit(1);
        }
    };
    if (out_f16) dispatch_out(out_f16);
    else         dispatch_out(out_f32);
}

void launch_wtile_moe_prefill_grouped(const WTileMatrix & w_gate_up_exps,
                                      const WTileMatrix & w_down_exps,
                                      const void * x_q8_1,
                                      const int32_t * top_ids,
                                      const float * top_weights,
                                      int32_t * exp_counts,
                                      int32_t * exp_offsets,
                                      int32_t * sorted_pairs,
                                      int32_t * work_tiles,
                                      int32_t * num_work_tiles,
                                      void * hidden_q8_1,
                                      __half * down_slots_f16,
                                      __half * out_f16,
                                      int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_moe_group_work_tiles, dim3(1), dim3(ModelConfig::kNumExperts), 0, stream,
                       top_ids, exp_counts, exp_offsets, sorted_pairs, work_tiles, num_work_tiles, batch);

    const int32_t max_tiles = min(kMoeMaxWorkTiles, ModelConfig::kNumExperts + (batch * ModelConfig::kNumExpertsUsed) / 16);

    const int32_t exp_ffn_local = w_gate_up_exps.rows / 2;
    const int32_t n_ct_gu       = w_gate_up_exps.cols / kWTileCols;
    const dim3 grid_gu(exp_ffn_local / QK8_0, max_tiles);
    auto launch_gu = [&]<WTileKind K>() {
        hipLaunchKernelGGL(k_wtile_moe_gate_up_swiglu_wmma<K>, grid_gu, dim3(64), 0, stream,
                           static_cast<const uint8_t *>(w_gate_up_exps.tiles),
                           static_cast<const uint8_t *>(w_gate_up_exps.super_scale),
                           w_gate_up_exps.expert_tile_stride, w_gate_up_exps.expert_scale_stride,
                           static_cast<const block_q8_1 *>(x_q8_1), sorted_pairs, work_tiles, num_work_tiles,
                           static_cast<block_q8_1 *>(hidden_q8_1),
                           n_ct_gu, w_gate_up_exps.super_cols, exp_ffn_local);
    };
    switch (w_gate_up_exps.kind) {
        case WTileKind::TILE_Q8:   launch_gu.template operator()<WTileKind::TILE_Q8>();   break;
        case WTileKind::TILE_Q6:   launch_gu.template operator()<WTileKind::TILE_Q6>();   break;
        case WTileKind::TILE_Q5:   launch_gu.template operator()<WTileKind::TILE_Q5>();   break;
        case WTileKind::TILE_Q4K:  launch_gu.template operator()<WTileKind::TILE_Q4K>();  break;
        case WTileKind::TILE_Q4_0: launch_gu.template operator()<WTileKind::TILE_Q4_0>(); break;
        default:
            std::fprintf(stderr, "launch_wtile_moe_prefill_grouped(gu): unsupported kind %d\n", static_cast<int>(w_gate_up_exps.kind));
            std::exit(1);
    }

    const int32_t n_rt_dn = w_down_exps.rows_pad / kWTileRows;
    const int32_t n_ct_dn = w_down_exps.cols / kWTileCols;
    const dim3 grid_dn((n_rt_dn + 3) / 4, max_tiles);
    auto launch_dn = [&]<WTileKind K>() {
        hipLaunchKernelGGL(k_wtile_moe_down_wmma<K>, grid_dn, dim3(128), 0, stream,
                           static_cast<const uint8_t *>(w_down_exps.tiles),
                           static_cast<const uint8_t *>(w_down_exps.super_scale),
                           w_down_exps.expert_tile_stride, w_down_exps.expert_scale_stride,
                           static_cast<const block_q8_1 *>(hidden_q8_1), top_weights,
                           sorted_pairs, work_tiles, num_work_tiles, down_slots_f16,
                           n_ct_dn, w_down_exps.super_cols, w_down_exps.rows, n_rt_dn);
    };
    switch (w_down_exps.kind) {
        case WTileKind::TILE_Q8:   launch_dn.template operator()<WTileKind::TILE_Q8>();   break;
        case WTileKind::TILE_Q6:   launch_dn.template operator()<WTileKind::TILE_Q6>();   break;
        case WTileKind::TILE_Q5:   launch_dn.template operator()<WTileKind::TILE_Q5>();   break;
        case WTileKind::TILE_Q4K:  launch_dn.template operator()<WTileKind::TILE_Q4K>();  break;
        case WTileKind::TILE_Q4_0: launch_dn.template operator()<WTileKind::TILE_Q4_0>(); break;
        default:
            std::fprintf(stderr, "launch_wtile_moe_prefill_grouped(dn): unsupported kind %d\n", static_cast<int>(w_down_exps.kind));
            std::exit(1);
    }

    hipLaunchKernelGGL(k_moe_reduce_8_to_f16, dim3((w_down_exps.rows + 255) / 256, batch), dim3(256), 0, stream,
                       down_slots_f16, out_f16, w_down_exps.rows);
}

void launch_wtile_shexp_gate_up_swiglu(const WTileMatrix & w_gate_up_shexp,
                                       const void * x_q8_1,
                                       void * hidden_q8_1,
                                       int32_t batch, hipStream_t stream) {
    const int32_t ffn_dim = w_gate_up_shexp.rows / 2;
    const int32_t n_ct    = w_gate_up_shexp.cols / kWTileCols;
    const dim3 grid(ffn_dim / QK8_0, batch);
    const dim3 block(256);
    auto launch = [&]<WTileKind K>() {
        hipLaunchKernelGGL(k_wtile_shexp_gate_up_swiglu<K>, grid, block, 0, stream,
                           static_cast<const uint8_t *>(w_gate_up_shexp.tiles),
                           static_cast<const uint8_t *>(w_gate_up_shexp.super_scale),
                           static_cast<const block_q8_1 *>(x_q8_1), static_cast<block_q8_1 *>(hidden_q8_1),
                           n_ct, w_gate_up_shexp.super_cols, ffn_dim);
    };
    switch (w_gate_up_shexp.kind) {
        case WTileKind::TILE_Q8:   launch.template operator()<WTileKind::TILE_Q8>();   break;
        case WTileKind::TILE_Q6:   launch.template operator()<WTileKind::TILE_Q6>();   break;
        case WTileKind::TILE_Q5:   launch.template operator()<WTileKind::TILE_Q5>();   break;
        case WTileKind::TILE_Q4K:  launch.template operator()<WTileKind::TILE_Q4K>();  break;
        case WTileKind::TILE_Q4_0: launch.template operator()<WTileKind::TILE_Q4_0>(); break;
        default:
            std::fprintf(stderr, "launch_wtile_shexp_gate_up_swiglu: unsupported kind %d\n", static_cast<int>(w_gate_up_shexp.kind));
            std::exit(1);
    }
}

void launch_wtile_shexp_down_gated_add_f16(const WTileMatrix & w_down_shexp,
                                           const void * hidden_q8_1,
                                           const float * cur,
                                           const float * shexp_gate_w,
                                           __half * moe_partial_f16,
                                           int32_t batch, hipStream_t stream) {
    const int32_t n_rt = w_down_shexp.rows_pad / kWTileRows;
    const int32_t n_ct = w_down_shexp.cols / kWTileCols;
    const dim3 grid(n_rt, batch);
    const dim3 block(128);
    auto launch = [&]<WTileKind K>() {
        hipLaunchKernelGGL(k_wtile_shexp_down_gated_add_f16<K>, grid, block, 0, stream,
                           static_cast<const uint8_t *>(w_down_shexp.tiles),
                           static_cast<const uint8_t *>(w_down_shexp.super_scale),
                           static_cast<const block_q8_1 *>(hidden_q8_1), cur, shexp_gate_w, moe_partial_f16,
                           n_ct, w_down_shexp.super_cols, w_down_shexp.rows);
    };
    switch (w_down_shexp.kind) {
        case WTileKind::TILE_Q8:   launch.template operator()<WTileKind::TILE_Q8>();   break;
        case WTileKind::TILE_Q6:   launch.template operator()<WTileKind::TILE_Q6>();   break;
        case WTileKind::TILE_Q5:   launch.template operator()<WTileKind::TILE_Q5>();   break;
        case WTileKind::TILE_Q4K:  launch.template operator()<WTileKind::TILE_Q4K>();  break;
        case WTileKind::TILE_Q4_0: launch.template operator()<WTileKind::TILE_Q4_0>(); break;
        default:
            std::fprintf(stderr, "launch_wtile_shexp_down_gated_add_f16: unsupported kind %d\n", static_cast<int>(w_down_shexp.kind));
            std::exit(1);
    }
}

void launch_gemv_bf16(const DeviceTensor & w, const void * x, bool x_is_bf16,
                      float * y, int32_t batch, hipStream_t stream) {
    if (batch > 4) {
        const dim3 grid((w.rows + 63) / 64, (batch + 31) / 32);
        if (x_is_bf16) {
            hipLaunchKernelGGL(k_gemm_bf16_wmma<true>, grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(w.ptr), x, y, w.cols, w.rows, batch);
        } else {
            hipLaunchKernelGGL(k_gemm_bf16_wmma<false>, grid, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(w.ptr), x, y, w.cols, w.rows, batch);
        }
        return;
    }
    const dim3 grid((w.rows + 3) / 4, batch);
    if (x_is_bf16) {
        hipLaunchKernelGGL(k_gemv_bf16<true>, grid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(w.ptr), x, y, w.cols, w.rows);
    } else {
        hipLaunchKernelGGL(k_gemv_bf16<false>, grid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(w.ptr), x, y, w.cols, w.rows);
    }
}

} // namespace qwen4
