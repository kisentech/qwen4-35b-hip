#pragma once

#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

constexpr int QK4_0 = 32;
constexpr int QK5_1 = 32;
constexpr int QK8_0 = 32;
constexpr int QK_K  = 256;

struct block_q4_0 {
    __half  d;
    uint8_t qs[QK4_0 / 2]; // nibbles: low = [0..15], high = [16..31], val = (q - 8) * d
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct block_q5_1 {
    uint16_t d;             // fp16 delta
    uint16_t m;             // fp16 min
    uint8_t  qh[4];         // 5th bit of 32 quants
    uint8_t  qs[QK5_1 / 2]; // nibbles (low 4 bits)
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 bytes");

struct block_q8_0 {
    __half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// Activation quantization block (4-byte aligned, 40 bytes per 32 elements)
struct block_q8_1 {
    float  d;
    float  s;            // d * sum(qs[0..31])
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_1) == 40, "block_q8_1 must be 40 bytes");

struct block_q4_K {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];   // 128 bytes
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct block_q5_K {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];   // 32 bytes
    uint8_t qs[QK_K / 2];   // 128 bytes
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct block_q6_K {
    uint8_t ql[QK_K / 2];      // 128 bytes
    uint8_t qh[QK_K / 4];      // 64 bytes
    int8_t  scales[QK_K / 16]; // 16 bytes
    __half  d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

__device__ __host__ inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

} // namespace qwen4
