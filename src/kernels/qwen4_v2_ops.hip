#include "qwen4/kernels.hpp"
#include "qwen4/quants.hpp"
#include "qwen4/hip_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace qwen4 {

namespace {

constexpr int kWaveSize = 32;

// Grid.x cap for k_qsa_score_blocks. The static decode graph cannot size its grid from the
// position, so it always launches this many blocks and the kernel's grid-stride loop covers the
// rest (one extra pass per block per 8192 visible pools).
constexpr int32_t kQsaScoreMaxBlocks = 2048;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, kWaveSize);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, kWaveSize));
    return v;
}

// Native RDNA3 & RDNA4 FP16 WMMA (16x16x16) helpers for QSA Prefill FlashAttention-2
using f32x8_t = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int wmma_row(int lane, int l) { return (lane >> 4) * 8 + l; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x8_t a, f16x8_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ int wmma_row(int lane, int l) { return (lane >> 4) + 2 * l; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x16_t a, f16x16_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#else
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ int wmma_row(int, int) { return 0; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x16_t, f16x16_t, f32x8_t c) { return c; }
#endif

__device__ __forceinline__ float silu_f(float x)     { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x)  { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

using gdn_f32x8_t = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using gdn_f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gdn_f32x8_t gdn_wmma_f16(gdn_f16x8_t a, gdn_f16x8_t b, gdn_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int gdn_wmma_j(int lane, int l) { return (lane >> 4) * 8 + l; }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using gdn_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ gdn_f32x8_t gdn_wmma_f16(gdn_f16x16_t a, gdn_f16x16_t b, gdn_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ int gdn_wmma_j(int lane, int l) { return l * 2 + (lane >> 4); }
#else
using gdn_f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ gdn_f32x8_t gdn_wmma_f16(gdn_f16x16_t, gdn_f16x16_t, gdn_f32x8_t c) { return c; }
__device__ __forceinline__ int gdn_wmma_j(int lane, int l) { return l * 2 + (lane >> 4); }
#endif

// ============================================================================
// 1. Q6_K Embedding Lookup (GPU 1) + Coherent Broadcast (GPU 1 -> GPU 0)
// ============================================================================
__global__ void k_embed_lookup_q6_K(const block_q6_K * __restrict__ embd,
                                    const int32_t * __restrict__ d_tokens,
                                    const StepParams * __restrict__ d_params,
                                    int32_t hidden_size,
                                    float * __restrict__ out_embd,
                                    float * __restrict__ out_res_hc) {
    const int b    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int n_blocks = hidden_size / QK_K;
    if (b >= n_blocks) return;

    const int32_t token_id = d_tokens ? d_tokens[t] : d_params->tokens[t];
    const block_q6_K & blk = embd[static_cast<size_t>(token_id) * n_blocks + b];
    const float d = __half2float(blk.d);

    auto write_val = [&](int idx, float val) {
        if (out_embd) out_embd[static_cast<size_t>(t) * hidden_size + idx] = val;
        if (out_res_hc) {
            const size_t base = static_cast<size_t>(t) * (hidden_size * ModelConfig::kHcCount);
#pragma unroll
            for (int c = 0; c < ModelConfig::kHcCount; ++c) {
                out_res_hc[base + static_cast<size_t>(c) * hidden_size + idx] = val;
            }
        }
    };

    for (int n = 0; n < 2; ++n) {
        const uint8_t * ql = blk.ql + n * 64;
        const uint8_t * qh = blk.qh + n * 32;
        const int8_t  * sc = blk.scales + n * 8;
        const int is = lane / 16;

        const int8_t q1 = static_cast<int8_t>((ql[lane +  0] & 0xF) | (((qh[lane] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = static_cast<int8_t>((ql[lane + 32] & 0xF) | (((qh[lane] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = static_cast<int8_t>((ql[lane +  0] >> 4)  | (((qh[lane] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = static_cast<int8_t>((ql[lane + 32] >> 4)  | (((qh[lane] >> 6) & 3) << 4)) - 32;

        const int base = b * QK_K + n * 128;
        write_val(base + lane +  0, d * sc[is + 0] * q1);
        write_val(base + lane + 32, d * sc[is + 2] * q2);
        write_val(base + lane + 64, d * sc[is + 4] * q3);
        write_val(base + lane + 96, d * sc[is + 6] * q4);
    }
}

__global__ void k_embed_lookup_q8_0(const block_q8_0 * __restrict__ embd,
                                    const int32_t * __restrict__ d_tokens,
                                    const StepParams * __restrict__ d_params,
                                    int32_t hidden_size,
                                    float * __restrict__ out_embd,
                                    float * __restrict__ out_res_hc) {
    const int b        = blockIdx.x;
    const int t        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int n_blocks = hidden_size / QK8_0;
    if (b >= n_blocks) return;

    const int32_t token_id = d_tokens ? d_tokens[t] : d_params->tokens[t];
    const block_q8_0 & blk = embd[static_cast<size_t>(token_id) * n_blocks + b];
    const float val        = __half2float(blk.d) * static_cast<float>(blk.qs[lane]);
    const int idx          = b * QK8_0 + lane;

    if (out_embd) out_embd[static_cast<size_t>(t) * hidden_size + idx] = val;
    if (out_res_hc) {
        const size_t base = static_cast<size_t>(t) * (hidden_size * ModelConfig::kHcCount);
#pragma unroll
        for (int c = 0; c < ModelConfig::kHcCount; ++c) {
            out_res_hc[base + static_cast<size_t>(c) * hidden_size + idx] = val;
        }
    }
}

__global__ void k_embed_lookup_q4_K(const block_q4_K * __restrict__ embd,
                                    const int32_t * __restrict__ d_tokens,
                                    const StepParams * __restrict__ d_params,
                                    int32_t hidden_size,
                                    float * __restrict__ out_embd,
                                    float * __restrict__ out_res_hc) {
    const int b        = blockIdx.x;
    const int t        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int n_blocks = hidden_size / QK_K;
    if (b >= n_blocks) return;

    const int32_t token_id = d_tokens ? d_tokens[t] : d_params->tokens[t];
    const block_q4_K & blk = embd[static_cast<size_t>(token_id) * n_blocks + b];
    const float d    = __half2float(blk.d);
    const float dmin = __half2float(blk.dmin);

    auto write_val = [&](int idx, float val) {
        if (out_embd) out_embd[static_cast<size_t>(t) * hidden_size + idx] = val;
        if (out_res_hc) {
            const size_t base = static_cast<size_t>(t) * (hidden_size * ModelConfig::kHcCount);
#pragma unroll
            for (int c = 0; c < ModelConfig::kHcCount; ++c) {
                out_res_hc[base + static_cast<size_t>(c) * hidden_size + idx] = val;
            }
        }
    };

    for (int j = 0; j < 4; ++j) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * j + 0, blk.scales, sc1, m1);
        get_scale_min_k4(2 * j + 1, blk.scales, sc2, m2);
        const uint8_t ql = blk.qs[j * 32 + lane];
        const int base = b * QK_K + j * 64;
        write_val(base + lane +  0, d * sc1 * static_cast<float>(ql & 0xF) - dmin * m1);
        write_val(base + lane + 32, d * sc2 * static_cast<float>(ql >> 4)  - dmin * m2);
    }
}

__global__ void k_embed_lookup_q4_0(const block_q4_0 * __restrict__ embd,
                                    const int32_t * __restrict__ d_tokens,
                                    const StepParams * __restrict__ d_params,
                                    int32_t hidden_size,
                                    float * __restrict__ out_embd,
                                    float * __restrict__ out_res_hc) {
    const int b        = blockIdx.x;
    const int t        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int n_blocks = hidden_size / QK4_0;
    if (b >= n_blocks) return;

    const int32_t token_id = d_tokens ? d_tokens[t] : d_params->tokens[t];
    const block_q4_0 & blk = embd[static_cast<size_t>(token_id) * n_blocks + b];
    const float d = __half2float(blk.d);
    const int q = (lane < 16) ? (static_cast<int>(blk.qs[lane] & 0xF) - 8)
                              : (static_cast<int>(blk.qs[lane - 16] >> 4) - 8);
    const float val = d * static_cast<float>(q);
    const int idx   = b * QK4_0 + lane;

    if (out_embd) out_embd[static_cast<size_t>(t) * hidden_size + idx] = val;
    if (out_res_hc) {
        const size_t base = static_cast<size_t>(t) * (hidden_size * ModelConfig::kHcCount);
#pragma unroll
        for (int c = 0; c < ModelConfig::kHcCount; ++c) {
            out_res_hc[base + static_cast<size_t>(c) * hidden_size + idx] = val;
        }
    }
}

__global__ void k_embed_lookup_bf16(const uint16_t * __restrict__ embd,
                                    const int32_t * __restrict__ d_tokens,
                                    const StepParams * __restrict__ d_params,
                                    int32_t hidden_size,
                                    float * __restrict__ out_embd,
                                    float * __restrict__ out_res_hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (idx >= hidden_size) return;

    const int32_t token_id = d_tokens ? d_tokens[t] : d_params->tokens[t];
    const float val        = __uint_as_float(static_cast<uint32_t>(embd[static_cast<size_t>(token_id) * hidden_size + idx]) << 16);

    if (out_embd) out_embd[static_cast<size_t>(t) * hidden_size + idx] = val;
    if (out_res_hc) {
        const size_t base = static_cast<size_t>(t) * (hidden_size * ModelConfig::kHcCount);
#pragma unroll
        for (int c = 0; c < ModelConfig::kHcCount; ++c) {
            out_res_hc[base + static_cast<size_t>(c) * hidden_size + idx] = val;
        }
    }
}

constexpr size_t kArSlotElems = 1024 * ModelConfig::kHiddenSize; // up to batch=1024 x 2048 FP16 (4 MiB/slot)

__global__ void k_bcast_send_f16(const float * __restrict__ src_f32,
                                 __half * __restrict__ mapped_f16,
                                 uint32_t * __restrict__ flag,
                                 const StepParams * __restrict__ d_params,
                                 uint32_t seq_off,
                                 int32_t n_elems) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __half * dst = mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems;
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) {
        dst[i] = __float2half(src_f32[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void k_bcast_recv_to_hc_f16(float * __restrict__ dst_res_hc,
                                       float * __restrict__ dst_embd,
                                       const __half * __restrict__ mapped_f16,
                                       const uint32_t * __restrict__ flag,
                                       const StepParams * __restrict__ d_params,
                                       uint32_t seq_off,
                                       int32_t n_embd,
                                       int32_t batch) {
    const uint32_t target = d_params->ar_seq_base + seq_off;
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
            // spin on coherent host flag
        }
    }
    __syncthreads();
    const __half * src = mapped_f16 + static_cast<size_t>(target & 3u) * kArSlotElems;
    const int32_t total = batch * n_embd;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const float v = __half2float(src[idx]);
        if (dst_embd) dst_embd[idx] = v;
        if (dst_res_hc) {
            const int t = idx / n_embd;
            const int i = idx % n_embd;
            const size_t base = static_cast<size_t>(t) * (n_embd * ModelConfig::kHcCount);
#pragma unroll
            for (int c = 0; c < ModelConfig::kHcCount; ++c) {
                dst_res_hc[base + static_cast<size_t>(c) * n_embd + i] = v;
            }
        }
    }
}

__global__ void k_bcast_send_f16_grid(const float * __restrict__ src_f32,
                                      __half * __restrict__ mapped_f16,
                                      const StepParams * __restrict__ d_params,
                                      uint32_t seq_off,
                                      int32_t n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __half * dst = mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems;
    const float4 v = reinterpret_cast<const float4 *>(src_f32)[i];
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&h0);
    u.y = *reinterpret_cast<const uint32_t *>(&h1);
    reinterpret_cast<uint2 *>(dst)[i] = u;
}

__global__ void k_bcast_signal(uint32_t * __restrict__ flag,
                               const StepParams * __restrict__ d_params,
                               uint32_t seq_off) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __threadfence_system();
    __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_bcast_wait(const uint32_t * __restrict__ flag,
                             const StepParams * __restrict__ d_params,
                             uint32_t seq_off) {
    const uint32_t target = d_params->ar_seq_base + seq_off;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {}
}

__global__ void k_bcast_recv_to_hc_f16_grid(float * __restrict__ dst_res_hc,
                                            float * __restrict__ dst_embd,
                                            const __half * __restrict__ mapped_f16,
                                            const StepParams * __restrict__ d_params,
                                            uint32_t seq_off,
                                            int32_t n_embd) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    const int i  = i4 << 2;
    if (i >= n_embd) return;
    const uint32_t target = d_params->ar_seq_base + seq_off;
    const __half * src = mapped_f16 + static_cast<size_t>(target & 3u) * kArSlotElems;
    const uint2 u = reinterpret_cast<const uint2 *>(src)[(static_cast<size_t>(t) * n_embd + i) >> 2];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    const float4 vf = make_float4(f0.x, f0.y, f1.x, f1.y);
    if (dst_embd) {
        *reinterpret_cast<float4 *>(dst_embd + static_cast<size_t>(t) * n_embd + i) = vf;
    }
    if (dst_res_hc) {
        float * rh = dst_res_hc + static_cast<size_t>(t) * (n_embd * ModelConfig::kHcCount);
#pragma unroll
        for (int c = 0; c < ModelConfig::kHcCount; ++c) {
            *reinterpret_cast<float4 *>(rh + static_cast<size_t>(c) * n_embd + i) = vf;
        }
    }
}

// ============================================================================
// 2. FUSED Coherent Dual-GPU AllReduce (FP16) + Hyper-Connection Combine!
//    Single-block for batch<=4 (ultra-low latency), multi-block split for batch>4.
// ============================================================================
// 4-block (1 block per HC stream c=0..3, 256 threads = 8 warps/block) Fused AR + HC Combine + optional RMSNorm+q8_1.
// Block 0 handles PCIe Tx + flag_self release + flag_peer acquire, then signals local_flag in VRAM so blocks 1..3
// wake with zero extra PCIe traffic. Each block keeps its 8 updated res_hc elements/thread in registers straight
// into the next HC grouped RMSNorm + q8_1 quantize across 4 CUs in parallel!
__global__ void k_ar_hc_combine_f16_4blk(float * __restrict__ res_hc,
                                         const __half * __restrict__ local_f16,
                                         __half * __restrict__ self_mapped_f16,
                                         const __half * __restrict__ peer_mapped_f16,
                                         uint32_t * __restrict__ flag_self,
                                         const uint32_t * __restrict__ flag_peer,
                                         uint32_t * __restrict__ local_flag,
                                         const float * __restrict__ lo_inject,
                                         const StepParams * __restrict__ d_params,
                                         uint32_t seq_off,
                                         int32_t n_embd,
                                         int32_t hc,
                                         int32_t inj_stride,
                                         int32_t inj_offset,
                                         float inv_hc,
                                         int32_t batch,
                                         const float * __restrict__ next_hc_norm_w,
                                         float * __restrict__ next_hc_xn,
                                         block_q8_1 * __restrict__ next_hc_xn_q8,
                                         float rms_eps) {
    __shared__ float s_red[8];
    const uint32_t seq    = d_params->ar_seq_base + seq_off;
    const size_t   slot   = static_cast<size_t>(seq & 3u) * kArSlotElems;
    __half *       self_b = self_mapped_f16 + slot;
    const __half * peer_b = peer_mapped_f16 + slot;

    const int c   = blockIdx.x; // 0..3
    const int tid = threadIdx.x; // 0..255
    const int wid = tid / kWaveSize; // 0..7
    const int lid = tid % kWaveSize; // 0..31

    if (c == 0) {
        const int32_t n4 = (batch * n_embd) >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            reinterpret_cast<uint2 *>(self_b)[i] = reinterpret_cast<const uint2 *>(local_f16)[i];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            }
            __hip_atomic_store(local_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            while (__hip_atomic_load(local_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < seq) {
            }
        }
        __syncthreads();
    }

    // All 4 blocks (4 CUs) update their own HC stream c in parallel, keeping the 8 floats/thread in registers!
    const int n_qblk = n_embd / QK8_0; // 64 (8 iterations per warp)
    const float * wn = next_hc_norm_w ? (next_hc_norm_w + static_cast<size_t>(c) * n_embd) : nullptr;

    for (int t = 0; t < batch; ++t) {
        const float * inj = lo_inject + static_cast<size_t>(t) * inj_stride + inj_offset;
        const float   w   = 2.0f * sigmoid_f(inj[c] * inv_hc);
        const size_t  tok_off    = static_cast<size_t>(t) * n_embd;
        const size_t  stream_off = (static_cast<size_t>(t) * hc + c) * n_embd;
        const __half * lt = local_f16 + tok_off;
        const __half * pt = peer_b    + tok_off;
        float *        rh = res_hc    + stream_off;

        float v_reg[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int qb  = wid + k * 8;
            const int idx = qb * QK8_0 + lid;
            const float bo = __half2float(lt[idx]) + __half2float(pt[idx]);
            const float v  = rh[idx] + bo * w;
            rh[idx] = v;
            v_reg[k] = v;
            ss += v * v;
        }

        if (wn) {
            ss = warp_reduce_sum(ss);
            if (lid == 0) s_red[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float s = (lid < 8) ? s_red[lid] : 0.0f;
                s = warp_reduce_sum(s);
                if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + rms_eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            float *      dst_f32 = next_hc_xn + stream_off;
            block_q8_1 * dst_q   = next_hc_xn_q8 + stream_off / QK8_0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int   qb   = wid + k * 8;
                const int   idx  = qb * QK8_0 + lid;
                const float val  = v_reg[k] * inv_rms * wn[idx];
                dst_f32[idx]     = val;
                const float amax = warp_reduce_max(fabsf(val));
                const float d    = amax / 127.0f;
                const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   q    = __float2int_rn(val * invd);
                const float sum  = warp_reduce_sum(static_cast<float>(q));
                dst_q[qb].qs[lid] = static_cast<int8_t>(q);
                if (lid == 0) { dst_q[qb].d = d; dst_q[qb].s = d * sum; }
            }
        }
    }
}

__global__ void k_ar_hc_combine_f16_single(float * __restrict__ res_hc,
                                           const __half * __restrict__ local_f16,
                                           __half * __restrict__ self_mapped_f16,
                                           const __half * __restrict__ peer_mapped_f16,
                                           uint32_t * __restrict__ flag_self,
                                           const uint32_t * __restrict__ flag_peer,
                                           const float * __restrict__ lo_inject,
                                           const StepParams * __restrict__ d_params,
                                           uint32_t seq_off,
                                           int32_t n_embd,
                                           int32_t hc,
                                           int32_t inj_stride,
                                           int32_t inj_offset,
                                           float inv_hc,
                                           int32_t batch,
                                           const float * __restrict__ next_hc_norm_w = nullptr,
                                           float * __restrict__ next_hc_xn = nullptr,
                                           block_q8_1 * __restrict__ next_hc_xn_q8 = nullptr,
                                           float rms_eps = 1e-6f) {
    const uint32_t seq   = d_params->ar_seq_base + seq_off;
    const size_t   slot  = static_cast<size_t>(seq & 3u) * kArSlotElems;
    __half *       self_b = self_mapped_f16 + slot;
    const __half * peer_b = peer_mapped_f16 + slot;

    const int32_t n_elems = batch * n_embd;
    const int32_t n4      = n_elems >> 2;
    const int     tid     = threadIdx.x;

    // 1. Copy local FP16 partial to coherent host buffer (64-bit uint2 = 4 halfs)
    for (int i = tid; i < n4; i += blockDim.x) {
        reinterpret_cast<uint2 *>(self_b)[i] = reinterpret_cast<const uint2 *>(local_f16)[i];
    }
    __syncthreads();

    // 2. System-scope fence + release self flag + acquire peer flag
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            // spin until peer's partial is visible
        }
    }
    __syncthreads();

    // 3. Fused sum (local + remote via 64-bit uint2 PCIe loads) + Hyper-Connection scatter-add across all 4 streams!
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const uint2 lv = reinterpret_cast<const uint2 *>(local_f16)[i4];
        const uint2 pv = reinterpret_cast<const uint2 *>(peer_b)[i4];
        const float2 l0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
        const float2 l1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.y));
        const float bo[4] = { l0.x + p0.x, l0.y + p0.y, l1.x + p1.x, l1.y + p1.y };

        const int base_idx = i4 << 2;
        const int t = base_idx / n_embd;
        const int i = base_idx - t * n_embd;
        const float * inj = lo_inject + static_cast<size_t>(t) * inj_stride + inj_offset;
        float * rh = res_hc + static_cast<size_t>(t) * (n_embd * hc);
#pragma unroll
        for (int c = 0; c < ModelConfig::kHcCount; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c] * inv_hc);
            float4 cur = *reinterpret_cast<float4 *>(rh + static_cast<size_t>(c) * n_embd + i);
            cur.x += bo[0] * w; cur.y += bo[1] * w; cur.z += bo[2] * w; cur.w += bo[3] * w;
            *reinterpret_cast<float4 *>(rh + static_cast<size_t>(c) * n_embd + i) = cur;
        }
    }

    // 4. Optional fused next HC grouped RMSNorm + q8_1 quantize (saves 79-81 small-grid launches/step!)
    //    All 4 HC streams run in parallel: 16 warps = 4 streams x 4 warps/stream (2 barriers/token instead of 12).
    if (next_hc_norm_w) {
        __shared__ float s_hc_red[ModelConfig::kHcCount][4];
        __shared__ float s_hc_inv[ModelConfig::kHcCount];
        __syncthreads();
        const int wid    = tid / kWaveSize; // 0..15
        const int lid    = tid % kWaveSize; // 0..31
        const int c      = wid >> 2;        // 0..3 (which HC stream)
        const int cw     = wid & 3;         // 0..3 (4 warps per stream = 128 threads/stream)
        const int ctid   = cw * kWaveSize + lid; // 0..127
        const int n_qblk = n_embd / QK8_0;  // 64
        for (int t = 0; t < batch; ++t) {
            const size_t stream_off = (static_cast<size_t>(t) * hc + c) * n_embd;
            const float * src = res_hc + stream_off;
            const float * wn  = next_hc_norm_w + static_cast<size_t>(c) * n_embd;
            float * dst_f32   = next_hc_xn + stream_off;
            block_q8_1 * dst_q = next_hc_xn_q8 + stream_off / QK8_0;

            float ss = 0.0f;
            for (int i = ctid * 4; i < n_embd; i += 128 * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(src + i);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            ss = warp_reduce_sum(ss);
            if (lid == 0) s_hc_red[c][cw] = ss;
            __syncthreads();
            if (cw == 0 && lid < 4) {
                float s = s_hc_red[c][lid];
                s += __shfl_xor(s, 1, kWaveSize);
                s += __shfl_xor(s, 2, kWaveSize);
                if (lid == 0) s_hc_inv[c] = rsqrtf(s / static_cast<float>(n_embd) + rms_eps);
            }
            __syncthreads();
            const float inv_rms = s_hc_inv[c];

            for (int qb = cw; qb < n_qblk; qb += 4) {
                const int idx = qb * QK8_0 + lid;
                const float val = src[idx] * inv_rms * wn[idx];
                dst_f32[idx] = val;
                const float amax = warp_reduce_max(fabsf(val));
                const float d    = amax / 127.0f;
                const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   q    = __float2int_rn(val * invd);
                const float sum  = warp_reduce_sum(static_cast<float>(q));
                dst_q[qb].qs[lid] = static_cast<int8_t>(q);
                if (lid == 0) { dst_q[qb].d = d; dst_q[qb].s = d * sum; }
            }
            if (t + 1 < batch) __syncthreads();
        }
    }
}

// Multi-block AllReduce + hc_combine for prefill (batch > 4):
//   Kernel A: copy local -> self_mapped_f16 (grid)
//   Kernel B: 1-thread fence + release + acquire wait
//   Kernel C: fused add + hc_combine (grid)
// Q8-compressed AllReduce for prefill (batch > 4) with 100% 128-bit uint4 PCIe bursts!
// Flat layout in ring slot:
//   [0 .. batch*n_embd - 1]: int8_t qs (written/read as 16-byte uint4!)
//   [batch*n_embd ..]:       __half ds[batch * n_embd / 32] (1.88x smaller than FP16!)
__global__ void k_ar_pack_q8_out(const __half * __restrict__ local_f16,
                                 __half * __restrict__ self_mapped_f16,
                                 const StepParams * __restrict__ d_params,
                                 uint32_t seq_off,
                                 int32_t n_blocks) {
    __shared__ int8_t  s_q[4][32];
    __shared__ __half  s_d[4];
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int b    = blockIdx.x * 4 + wid;
    if (b >= n_blocks) return;

    const float v    = __half2float(local_f16[static_cast<size_t>(b) * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_q[wid][lane]   = static_cast<int8_t>(__float2int_rn(v * invd));
    if (lane == 0) s_d[wid] = __float2half(d);
    __syncthreads();

    const uint32_t seq = d_params->ar_seq_base + seq_off;
    uint8_t * base     = reinterpret_cast<uint8_t *>(self_mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems);
    uint4   * dst_q4   = reinterpret_cast<uint4 *>(base);
    __half  * dst_d    = reinterpret_cast<__half *>(base + static_cast<size_t>(n_blocks) * 32);

    // 100% 128-bit uint4 coalesced PCIe stores (8 uint4s = 128 bytes for 4 blocks!)
    if (threadIdx.x < 8) {
        const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 1);
        if (blk_idx < n_blocks) {
            dst_q4[static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x] =
                reinterpret_cast<const uint4 *>(s_q)[threadIdx.x];
        }
    }
    if (threadIdx.x == 0) {
        // 64-bit uint2 store for 4 half scales (8 bytes!)
        const int b0 = blockIdx.x * 4;
        if (b0 + 3 < n_blocks) {
            reinterpret_cast<uint2 *>(dst_d)[blockIdx.x] = *reinterpret_cast<const uint2 *>(s_d);
        } else {
            for (int k = 0; k < 4 && b0 + k < n_blocks; ++k) dst_d[b0 + k] = s_d[k];
        }
    }
}

__global__ void k_ar_barrier(uint32_t * __restrict__ flag_self,
                             const uint32_t * __restrict__ flag_peer,
                             const StepParams * __restrict__ d_params,
                             uint32_t seq_off) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __threadfence_system();
    __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
}

// Pack Q8 blocks contiguously into local VRAM staging buffer (for full-duplex SDMA Tx).
__global__ void k_ar_pack_q8_local(const __half * __restrict__ local_f16,
                                   uint8_t * __restrict__ dst_base,
                                   int32_t n_blocks) {
    __shared__ int8_t s_q[4][32];
    __shared__ __half s_d[4];
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int b    = blockIdx.x * 4 + wid;
    if (b >= n_blocks) return;

    const float v    = __half2float(local_f16[static_cast<size_t>(b) * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_q[wid][lane]   = static_cast<int8_t>(__float2int_rn(v * invd));
    if (lane == 0) s_d[wid] = __float2half(d);
    __syncthreads();

    uint4  * dst_q4 = reinterpret_cast<uint4 *>(dst_base);
    __half * dst_d  = reinterpret_cast<__half *>(dst_base + static_cast<size_t>(n_blocks) * 32);

    if (threadIdx.x < 8) {
        const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 1);
        if (blk_idx < n_blocks) {
            dst_q4[static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x] =
                reinterpret_cast<const uint4 *>(s_q)[threadIdx.x];
        }
    }
    if (threadIdx.x == 0) {
        const int b0 = blockIdx.x * 4;
        if (b0 + 3 < n_blocks) {
            reinterpret_cast<uint2 *>(dst_d)[blockIdx.x] = *reinterpret_cast<const uint2 *>(s_d);
        } else {
            for (int k = 0; k < 4 && b0 + k < n_blocks; ++k) dst_d[b0 + k] = s_d[k];
        }
    }
}

// Pack Q4_0 blocks (symmetric -7..+7, 18 bytes / 32 elems = 47% smaller than Q8!) contiguously into local VRAM.
// Flat layout: [0 .. n_blocks*16 - 1]: uint8_t packed nibbles (lo = elem 0..15, hi = elem 16..31)
//              [n_blocks*16 .. +n_blocks*2]: __half ds[n_blocks]
__global__ void k_ar_pack_q4_local(const __half * __restrict__ local_f16,
                                   uint8_t * __restrict__ dst_base,
                                   int32_t n_blocks) {
    __shared__ uint8_t s_q[4][16];
    __shared__ __half  s_d[4];
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int b    = blockIdx.x * 4 + wid;
    if (b >= n_blocks) return;

    const float v    = __half2float(local_f16[static_cast<size_t>(b) * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 7.0f;
    const float invd = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int q            = __float2int_rn(v * invd) + 8;
    q                = max(1, min(15, q));
    const int q_hi   = __shfl_xor(q, 16, kWaveSize);
    if (lane < 16) {
        s_q[wid][lane] = static_cast<uint8_t>((q & 0xF) | ((q_hi & 0xF) << 4));
    }
    if (lane == 0) s_d[wid] = __float2half(d);
    __syncthreads();

    uint4  * dst_q4 = reinterpret_cast<uint4 *>(dst_base);
    __half * dst_d  = reinterpret_cast<__half *>(dst_base + static_cast<size_t>(n_blocks) * 16);

    if (threadIdx.x < 4) {
        const int blk_idx = blockIdx.x * 4 + threadIdx.x;
        if (blk_idx < n_blocks) {
            dst_q4[blk_idx] = reinterpret_cast<const uint4 *>(s_q)[threadIdx.x];
        }
    }
    if (threadIdx.x == 0) {
        const int b0 = blockIdx.x * 4;
        if (b0 + 3 < n_blocks) {
            reinterpret_cast<uint2 *>(dst_d)[blockIdx.x] = *reinterpret_cast<const uint2 *>(s_d);
        } else {
            for (int k = 0; k < 4 && b0 + k < n_blocks; ++k) dst_d[b0 + k] = s_d[k];
        }
    }
}

__global__ void k_ar_unpack_q4_hc_combine(float * __restrict__ res_hc,
                                          const __half * __restrict__ local_f16,
                                          const __half * __restrict__ peer_mapped_f16,
                                          const float * __restrict__ lo_inject,
                                          const StepParams * __restrict__ d_params,
                                          uint32_t seq_off,
                                          int32_t n_embd, int32_t hc,
                                          int32_t inj_stride, int32_t inj_offset,
                                          float inv_hc, int32_t total_blocks) {
    __shared__ uint8_t s_q[4][16];
    __shared__ __half  s_d[4];

    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int t    = blockIdx.y;
    const int b0   = blockIdx.x * 4;
    const int b_in = b0 + wid;
    const int i    = b_in * 32 + lane;

    const uint32_t  seq    = d_params->ar_seq_base + seq_off;
    const uint8_t * base   = reinterpret_cast<const uint8_t *>(peer_mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems);
    const uint4   * src_q4 = reinterpret_cast<const uint4 *>(base);
    const __half  * src_d  = reinterpret_cast<const __half *>(base + static_cast<size_t>(total_blocks) * 16);

    const size_t gb0 = static_cast<size_t>(t) * (n_embd / 32) + b0;

    // 100% 128-bit uint4 coalesced PCIe loads (4 uint4s = 64 bytes + 1 uint2 = 8 bytes!)
    if (threadIdx.x < 4) {
        reinterpret_cast<uint4 *>(s_q)[threadIdx.x] = src_q4[gb0 + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        *reinterpret_cast<uint2 *>(s_d) = *reinterpret_cast<const uint2 *>(src_d + gb0);
    }
    __syncthreads();

    if (i >= n_embd) return;
    const uint8_t packed = s_q[wid][lane & 15];
    const int     q_u4   = (lane < 16) ? (packed & 0xF) : (packed >> 4);
    const float   pv     = __half2float(s_d[wid]) * static_cast<float>(q_u4 - 8);
    const float   lv     = __half2float(local_f16[static_cast<size_t>(t) * n_embd + i]);
    const float   bo     = lv + pv;

    const float * inj = lo_inject + static_cast<size_t>(t) * inj_stride + inj_offset;
    float * rh = res_hc + static_cast<size_t>(t) * (n_embd * hc);
#pragma unroll
    for (int c = 0; c < ModelConfig::kHcCount; ++c) {
        const float w = 2.0f * sigmoid_f(inj[c] * inv_hc);
        rh[static_cast<size_t>(c) * n_embd + i] += bo * w;
    }
}

__global__ void k_ar_signal_self(uint32_t * __restrict__ flag_self,
                                 const StepParams * __restrict__ d_params,
                                 uint32_t seq_off) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __threadfence_system();
    __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_ar_wait_peer(const uint32_t * __restrict__ flag_peer,
                               const StepParams * __restrict__ d_params,
                               uint32_t seq_off) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
}

__global__ void k_ar_unpack_q8_hc_combine(float * __restrict__ res_hc,
                                          const __half * __restrict__ local_f16,
                                          const __half * __restrict__ peer_mapped_f16,
                                          const float * __restrict__ lo_inject,
                                          const StepParams * __restrict__ d_params,
                                          uint32_t seq_off,
                                          int32_t n_embd, int32_t hc,
                                          int32_t inj_stride, int32_t inj_offset,
                                          float inv_hc, int32_t total_blocks) {
    __shared__ int8_t s_q[4][32];
    __shared__ __half s_d[4];

    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lane = threadIdx.x % kWaveSize; // 0..31
    const int t    = blockIdx.y;
    const int b0   = blockIdx.x * 4;
    const int b_in = b0 + wid;
    const int i    = b_in * 32 + lane;

    const uint32_t seq  = d_params->ar_seq_base + seq_off;
    const uint8_t * base = reinterpret_cast<const uint8_t *>(peer_mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems);
    const uint4  * src_q4 = reinterpret_cast<const uint4 *>(base);
    const __half * src_d  = reinterpret_cast<const __half *>(base + static_cast<size_t>(total_blocks) * 32);

    const size_t gb0 = static_cast<size_t>(t) * (n_embd / 32) + b0;

    // 100% 128-bit uint4 coalesced PCIe loads (8 uint4s = 128 bytes + 1 uint2 = 8 bytes!)
    if (threadIdx.x < 8) {
        reinterpret_cast<uint4 *>(s_q)[threadIdx.x] = src_q4[gb0 * 2 + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        *reinterpret_cast<uint2 *>(s_d) = *reinterpret_cast<const uint2 *>(src_d + gb0);
    }
    __syncthreads();

    if (i >= n_embd) return;
    const float pv = __half2float(s_d[wid]) * static_cast<float>(s_q[wid][lane]);
    const float lv = __half2float(local_f16[static_cast<size_t>(t) * n_embd + i]);
    const float bo = lv + pv;

    const float * inj = lo_inject + static_cast<size_t>(t) * inj_stride + inj_offset;
    float * rh = res_hc + static_cast<size_t>(t) * (n_embd * hc);
#pragma unroll
    for (int c = 0; c < ModelConfig::kHcCount; ++c) {
        const float w = 2.0f * sigmoid_f(inj[c] * inv_hc);
        rh[static_cast<size_t>(c) * n_embd + i] += bo * w;
    }
}

// ============================================================================
// 3. Hyper-Connection Pre-Mix Kernels
// ============================================================================
__global__ void k_hc_grouped_rmsnorm_q8_1(const float * __restrict__ res_hc,
                                          const float * __restrict__ w_norm,
                                          float * __restrict__ xn_f32,
                                          block_q8_1 * __restrict__ xn_q8_1,
                                          int32_t n_embd, int32_t hc, float eps) {
    __shared__ float s_red[8];
    const int c   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * n_embd;
    const float * src = res_hc + stream_off;
    const float * wn  = w_norm + static_cast<size_t>(c) * n_embd;
    float * dst_f32   = xn_f32 ? (xn_f32 + stream_off) : nullptr;
    block_q8_1 * dst_q = xn_q8_1 ? (xn_q8_1 + stream_off / QK8_0) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = src[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lid == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lid < 8) ? s_red[lid] : 0.0f;
        s = warp_reduce_sum(s);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const int n_qblk = n_embd / QK8_0;
    for (int qb = wid; qb < n_qblk; qb += 8) {
        const int idx = qb * QK8_0 + lid;
        const float val = src[idx] * inv_rms * wn[idx];
        if (dst_f32) dst_f32[idx] = val;
        if (dst_q) {
            const float amax = warp_reduce_max(fabsf(val));
            const float d    = amax / 127.0f;
            const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int   q    = __float2int_rn(val * invd);
            const float sum  = warp_reduce_sum(static_cast<float>(q));
            dst_q[qb].qs[lid] = static_cast<int8_t>(q);
            if (lid == 0) { dst_q[qb].d = d; dst_q[qb].s = d * sum; }
        }
    }
}

__global__ void k_hc_lo_silu_q8_1(const float * __restrict__ lo_inject,
                                  block_q8_1 * __restrict__ lo_q8_1,
                                  int32_t src_stride, int32_t hc_lr, float inv_hc) {
    const int qb   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int idx  = qb * QK8_0 + lane;
    if (idx >= hc_lr) return;

    const float v    = silu_f(lo_inject[static_cast<size_t>(t) * src_stride + idx] * inv_hc);
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   q    = __float2int_rn(v * invd);
    const float sum  = warp_reduce_sum(static_cast<float>(q));

    block_q8_1 & dst = lo_q8_1[static_cast<size_t>(t) * (hc_lr / QK8_0) + qb];
    dst.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) { dst.d = d; dst.s = d * sum; }
}

__global__ void k_hc_gate_mean_q8_1(const float * __restrict__ xn_f32,
                                    const float * __restrict__ gate_f32,
                                    float * __restrict__ mixed_f32,
                                    block_q8_1 * __restrict__ mixed_q8_1,
                                    int32_t n_embd, int32_t hc) {
    const int qb   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int idx  = qb * QK8_0 + lane;
    if (idx >= n_embd) return;

    const size_t base = static_cast<size_t>(t) * (n_embd * hc);
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < ModelConfig::kHcCount; ++c) {
        const size_t off = base + static_cast<size_t>(c) * n_embd + idx;
        acc += xn_f32[off] * sigmoid_f(gate_f32[off]);
    }
    const float val = acc * (1.0f / static_cast<float>(hc));
    if (mixed_f32) mixed_f32[static_cast<size_t>(t) * n_embd + idx] = val;
    if (mixed_q8_1) {
        const float amax = warp_reduce_max(fabsf(val));
        const float d    = amax / 127.0f;
        const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   q    = __float2int_rn(val * invd);
        const float sum  = warp_reduce_sum(static_cast<float>(q));
        block_q8_1 & dst = mixed_q8_1[static_cast<size_t>(t) * (n_embd / QK8_0) + qb];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) { dst.d = d; dst.s = d * sum; }
    }
}

// ============================================================================
// 4. Layer-1 PLE (fused [ple_key(8192) | ple_value(2048)] output)
// ============================================================================
__global__ void k_ple_gate_norm_fused(const float * __restrict__ ple_kv_out,
                                      const float * __restrict__ res_hc,
                                      const float * __restrict__ norm_key,
                                      const float * __restrict__ norm_query,
                                      const float * __restrict__ norm_conv,
                                      float * __restrict__ gated_out,
                                      float * __restrict__ normed_out,
                                      int32_t n_embd, int32_t hc, float eps) {
    __shared__ float s_red[8];
    const int c   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const int32_t kv_stride = (hc + 1) * n_embd; // 10240
    const float * kv_t  = ple_kv_out + static_cast<size_t>(t) * kv_stride;
    const float * k_src = kv_t + static_cast<size_t>(c) * n_embd;
    const float * v_src = kv_t + static_cast<size_t>(hc) * n_embd;
    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * n_embd;
    const float * q_src = res_hc + stream_off;
    const float * wk    = norm_key + static_cast<size_t>(c) * n_embd;
    const float * wq    = norm_query + static_cast<size_t>(c) * n_embd;
    const float * wc    = norm_conv + static_cast<size_t>(c) * n_embd;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float kv = k_src[i], qv = q_src[i];
        sk += kv * kv;
        sq += qv * qv;
    }
    sk = warp_reduce_sum(sk);
    if (lid == 0) s_red[wid] = sk;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_k = s_red[0];

    sq = warp_reduce_sum(sq);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_q = s_red[0];

    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        dot += (k_src[i] * inv_k * wk[i]) * (q_src[i] * inv_q * wq[i]);
    }
    dot = warp_reduce_sum(dot);
    if (lid == 0) s_red[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) {
            float sc  = s * rsqrtf(static_cast<float>(n_embd));
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            s_red[0]  = sigmoid_f(sgn * mag);
        }
    }
    __syncthreads();
    const float gate = s_red[0];

    float sg = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float g = v_src[i] * gate;
        gated_out[stream_off + i] = g;
        sg += g * g;
    }
    sg = warp_reduce_sum(sg);
    if (lid == 0) s_red[wid] = sg;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_g = s_red[0];

    for (int i = tid; i < n_embd; i += blockDim.x) {
        normed_out[stream_off + i] = gated_out[stream_off + i] * inv_g * wc[i];
    }
}

__global__ void k_ple_conv1d_silu_add_slots(const float * __restrict__ normed,
                                            const __half * __restrict__ conv_w_f16,
                                            float * __restrict__ ple_state_slots,
                                            size_t slot_stride_floats,
                                            const float * __restrict__ gated,
                                            float * __restrict__ res_hc,
                                            int32_t hc_dim,
                                            const StepParams * __restrict__ d_params,
                                            int32_t batch) {
    constexpr int K = ModelConfig::kPleConvKernel; // 4
    constexpr int H = ModelConfig::kPleConvHist;   // 9
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    const float w0 = __half2float(conv_w_f16[ch * K + 0]);
    const float w1 = __half2float(conv_w_f16[ch * K + 1]);
    const float w2 = __half2float(conv_w_f16[ch * K + 2]);
    const float w3 = __half2float(conv_w_f16[ch * K + 3]);

    const int32_t in_slot = d_params->in_slot;
    const float * st_in   = ple_state_slots + static_cast<size_t>(in_slot) * slot_stride_floats + static_cast<size_t>(ch) * H;
    float h[H];
#pragma unroll
    for (int i = 0; i < H; ++i) h[i] = st_in[i];

    for (int t = 0; t < batch; ++t) {
        const size_t idx = static_cast<size_t>(t) * hc_dim + ch;
        const float x_cur = normed[idx];
        const float acc   = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur;
        res_hc[idx] += gated[idx] + silu_f(acc);

#pragma unroll
        for (int i = 0; i < H - 1; ++i) h[i] = h[i + 1];
        h[H - 1] = x_cur;

        if (batch <= 4 || t + 1 == batch) {
            const int32_t dst_slot = (batch <= 4) ? d_params->out_slots[t] : in_slot;
            float * st_out = ple_state_slots + static_cast<size_t>(dst_slot) * slot_stride_floats + static_cast<size_t>(ch) * H;
#pragma unroll
            for (int i = 0; i < H; ++i) st_out[i] = h[i];
        }
    }
}

// ============================================================================
// 5. MoE Router (Exact F32) & Shared Expert Helpers
// ============================================================================
__global__ void k_moe_router_gemv(const float * __restrict__ router_w,
                                  const float * __restrict__ cur,
                                  float * __restrict__ router_logits,
                                  int32_t n_embd, int32_t n_experts,
                                  const float * __restrict__ shexp_gate_w = nullptr,
                                  float * __restrict__ shexp_gate_out = nullptr) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int e    = blockIdx.x * 4 + wid;
    const int t    = blockIdx.y;
    if (e >= n_experts) return;

    const float * w = router_w + static_cast<size_t>(e) * n_embd;
    const float * x = cur + static_cast<size_t>(t) * n_embd;
    float acc = 0.0f;
    for (int i = lane * 4; i < n_embd; i += kWaveSize * 4) {
        float4 wv = *reinterpret_cast<const float4 *>(w + i);
        float4 xv = *reinterpret_cast<const float4 *>(x + i);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) router_logits[static_cast<size_t>(t) * n_experts + e] = acc;

    if (shexp_gate_w && blockIdx.x == 0 && wid == 0) {
        float gd = 0.0f;
        for (int i = lane * 4; i < n_embd; i += kWaveSize * 4) {
            float4 wv = *reinterpret_cast<const float4 *>(shexp_gate_w + i);
            float4 xv = *reinterpret_cast<const float4 *>(x + i);
            gd += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        gd = warp_reduce_sum(gd);
        if (lane == 0) shexp_gate_out[t] = sigmoid_f(gd);
    }
}

// Prefill (batch > 4) variant of k_moe_router_gemv. The original launches one block per
// (4 experts, token) and re-reads the same 32 KB of router weights for every token: 1 GB of L2
// traffic per 512-token chunk. Here each block keeps its 4 expert rows in registers and walks a
// tile of tokens. The per-lane address sequence and the accumulate expression are unchanged, so
// the logits are bit-identical.
template <int ITERS>
__global__ void k_moe_router_gemv_tiled(const float * __restrict__ router_w,
                                        const float * __restrict__ cur,
                                        float * __restrict__ router_logits,
                                        int32_t n_embd, int32_t n_experts,
                                        int32_t batch, int32_t tokens_per_block,
                                        const float * __restrict__ shexp_gate_w = nullptr,
                                        float * __restrict__ shexp_gate_out = nullptr) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int e    = blockIdx.x * 4 + wid;
    if (e >= n_experts) return;

    const float * w = router_w + static_cast<size_t>(e) * n_embd;
    float4 wv[ITERS];
#pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        wv[k] = *reinterpret_cast<const float4 *>(w + (k * kWaveSize + lane) * 4);
    }

    const int t_begin = blockIdx.y * tokens_per_block;
    const int t_end   = min(batch, t_begin + tokens_per_block);
    for (int t = t_begin; t < t_end; ++t) {
        const float * x = cur + static_cast<size_t>(t) * n_embd;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + (k * kWaveSize + lane) * 4);
            acc += wv[k].x * xv.x + wv[k].y * xv.y + wv[k].z * xv.z + wv[k].w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) router_logits[static_cast<size_t>(t) * n_experts + e] = acc;
    }

    if (shexp_gate_w && blockIdx.x == 0 && wid == 0) {
        float4 sw[ITERS];
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            sw[k] = *reinterpret_cast<const float4 *>(shexp_gate_w + (k * kWaveSize + lane) * 4);
        }
        for (int t = t_begin; t < t_end; ++t) {
            const float * x = cur + static_cast<size_t>(t) * n_embd;
            float gd = 0.0f;
#pragma unroll
            for (int k = 0; k < ITERS; ++k) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + (k * kWaveSize + lane) * 4);
                gd += sw[k].x * xv.x + sw[k].y * xv.y + sw[k].z * xv.z + sw[k].w * xv.w;
            }
            gd = warp_reduce_sum(gd);
            if (lane == 0) shexp_gate_out[t] = sigmoid_f(gd);
        }
    }
}

__global__ void k_moe_router_softmax_top8(const float * __restrict__ router_logits,
                                          int32_t * __restrict__ top_ids,
                                          float * __restrict__ top_weights,
                                          int32_t n_experts) {
    __shared__ float   s_red_v[8];
    __shared__ int32_t s_red_i[8];
    __shared__ int32_t s_top_id[ModelConfig::kNumExpertsUsed];
    __shared__ float   s_top_wt[ModelConfig::kNumExpertsUsed];

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    float val = (tid < n_experts) ? router_logits[static_cast<size_t>(t) * n_experts + tid] : -1e30f;
    float mx  = warp_reduce_max(val);
    if (lid == 0) s_red_v[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lid < 8) ? s_red_v[lid] : -1e30f);
        if (lid == 0) s_red_v[0] = m;
    }
    __syncthreads();
    const float gmax = s_red_v[0];

    float ex = (tid < n_experts) ? expf(val - gmax) : 0.0f;
    float sm = warp_reduce_sum(ex);
    if (lid == 0) s_red_v[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red_v[lid] : 0.0f);
        if (lid == 0) s_red_v[0] = 1.0f / s;
    }
    __syncthreads();
    float prob = (tid < n_experts) ? (ex * s_red_v[0]) : -1e30f;

    float w_sum = 0.0f;
    for (int k = 0; k < ModelConfig::kNumExpertsUsed; ++k) {
        float   bv = prob;
        int32_t bi = tid;
#pragma unroll
        for (int off = kWaveSize / 2; off > 0; off >>= 1) {
            float   ov = __shfl_xor(bv, off, kWaveSize);
            int32_t oi = __shfl_xor(bi, off, kWaveSize);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lid == 0) { s_red_v[wid] = bv; s_red_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float   wv = (lid < 8) ? s_red_v[lid] : -1e30f;
            int32_t wi = (lid < 8) ? s_red_i[lid] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor(wv, off, kWaveSize);
                int32_t oi = __shfl_xor(wi, off, kWaveSize);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lid == 0) { s_red_v[0] = wv; s_red_i[0] = wi; s_top_id[k] = wi; s_top_wt[k] = wv; }
        }
        __syncthreads();
        if (tid == s_red_i[0]) prob = -1e30f;
        w_sum += s_red_v[0];
    }

    if (tid < ModelConfig::kNumExpertsUsed) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        top_ids[static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + tid]     = s_top_id[tid];
        top_weights[static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + tid] = s_top_wt[tid] * inv_w;
    }
}

// Merged Router GEMV + Softmax + Top-8 (batch <= 4, n_experts == 256):
// Grid: (64, batch), Block: 128 (4 waves = 4 experts/block).
// The last-arriving block for each token runs the 256-way softmax + top-8 (2 experts/thread) before exiting,
// eliminating both the launch gap and the ~8.7 us standalone small-kernel floor of k_moe_router_softmax_top8.
__global__ void k_moe_router_gemv_top8_fused(const float * __restrict__ router_w,
                                             const float * __restrict__ cur,
                                             float * __restrict__ router_logits,
                                             int32_t * __restrict__ top_ids,
                                             float * __restrict__ top_weights,
                                             int32_t n_embd,
                                             const float * __restrict__ shexp_gate_w,
                                             float * __restrict__ shexp_gate_out,
                                             int32_t * __restrict__ arrival) {
    __shared__ int     s_last;
    __shared__ float   s_red_v[4];
    __shared__ int32_t s_red_i[4];
    __shared__ int32_t s_top_id[ModelConfig::kNumExpertsUsed];
    __shared__ float   s_top_wt[ModelConfig::kNumExpertsUsed];

    const int tid  = threadIdx.x;
    const int wid  = tid / kWaveSize; // 0..3
    const int lane = tid % kWaveSize; // 0..31
    const int e    = blockIdx.x * 4 + wid;
    const int t    = blockIdx.y;

    const float * w = router_w + static_cast<size_t>(e) * n_embd;
    const float * x = cur + static_cast<size_t>(t) * n_embd;
    float acc = 0.0f;
    for (int i = lane * 4; i < n_embd; i += kWaveSize * 4) {
        const float4 wv = *reinterpret_cast<const float4 *>(w + i);
        const float4 xv = *reinterpret_cast<const float4 *>(x + i);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) router_logits[static_cast<size_t>(t) * 256 + e] = acc;

    if (shexp_gate_w && blockIdx.x == 0 && wid == 0) {
        float gd = 0.0f;
        for (int i = lane * 4; i < n_embd; i += kWaveSize * 4) {
            const float4 wv = *reinterpret_cast<const float4 *>(shexp_gate_w + i);
            const float4 xv = *reinterpret_cast<const float4 *>(x + i);
            gd += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        gd = warp_reduce_sum(gd);
        if (lane == 0) shexp_gate_out[t] = sigmoid_f(gd);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(&arrival[t], 1);
        s_last = (prev == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
        if (s_last) arrival[t] = 0;
    }
    __syncthreads();
    if (!s_last) return;

    // Last-arriving block for token t: 128 threads x 2 experts/thread = 256 experts.
    const float * row_logits = router_logits + static_cast<size_t>(t) * 256;
    const float v0 = row_logits[tid];
    const float v1 = row_logits[tid + 128];

    float mx = warp_reduce_max(fmaxf(v0, v1));
    if (lane == 0) s_red_v[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lane < 4) ? s_red_v[lane] : -1e30f);
        if (lane == 0) s_red_v[0] = m;
    }
    __syncthreads();
    const float gmax = s_red_v[0];

    const float e0 = expf(v0 - gmax);
    const float e1 = expf(v1 - gmax);
    float sm = warp_reduce_sum(e0 + e1);
    if (lane == 0) s_red_v[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? s_red_v[lane] : 0.0f);
        if (lane == 0) s_red_v[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv_s = s_red_v[0];
    float p0 = e0 * inv_s;
    float p1 = e1 * inv_s;

    float w_sum = 0.0f;
    for (int k = 0; k < ModelConfig::kNumExpertsUsed; ++k) {
        float   bv = p0;
        int32_t bi = tid;
        if (p1 > bv) { bv = p1; bi = tid + 128; }
#pragma unroll
        for (int off = kWaveSize / 2; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, kWaveSize);
            const int32_t oi = __shfl_xor(bi, off, kWaveSize);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red_v[wid] = bv; s_red_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float   wv = (lane < 4) ? s_red_v[lane] : -1e30f;
            int32_t wi = (lane < 4) ? s_red_i[lane] : 0;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(wv, off, kWaveSize);
                const int32_t oi = __shfl_xor(wi, off, kWaveSize);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { s_red_v[0] = wv; s_red_i[0] = wi; s_top_id[k] = wi; s_top_wt[k] = wv; }
        }
        __syncthreads();
        const int32_t win = s_red_i[0];
        if (tid == win)       p0 = -1e30f;
        if (tid + 128 == win) p1 = -1e30f;
        w_sum += s_red_v[0];
    }

    if (tid < ModelConfig::kNumExpertsUsed) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        top_ids[static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + tid]     = s_top_id[tid];
        top_weights[static_cast<size_t>(t) * ModelConfig::kNumExpertsUsed + tid] = s_top_wt[tid] * inv_w;
    }
}

__global__ void k_shexp_swiglu_q8_1(const float * __restrict__ gate_up,
                                    block_q8_1 * __restrict__ out_q8_1,
                                    int32_t ffn_dim) {
    const int qb   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int idx  = qb * QK8_0 + lane;
    const float * base = gate_up + static_cast<size_t>(t) * (2 * ffn_dim);
    const float v    = silu_f(base[idx]) * base[ffn_dim + idx];
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   q    = __float2int_rn(v * invd);
    const float sum  = warp_reduce_sum(static_cast<float>(q));
    block_q8_1 & dst = out_q8_1[static_cast<size_t>(t) * (ffn_dim / QK8_0) + qb];
    dst.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) { dst.d = d; dst.s = d * sum; }
}

__global__ void k_shexp_gated_add_f16(__half * __restrict__ moe_partial_f16,
                                      const float * __restrict__ shexp_out,
                                      const float * __restrict__ cur,
                                      const float * __restrict__ shexp_gate_w,
                                      int32_t n_embd) {
    __shared__ float s_red[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const float * xt = cur + static_cast<size_t>(t) * n_embd;
    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) dot += xt[i] * shexp_gate_w[i];
    dot = warp_reduce_sum(dot);
    if (lid == 0) s_red[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = sigmoid_f(s);
    }
    __syncthreads();
    const float gate = s_red[0];

    __half * dst     = moe_partial_f16 + static_cast<size_t>(t) * n_embd;
    const float * sh = shexp_out + static_cast<size_t>(t) * n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        dst[i] = __float2half(__half2float(dst[i]) + gate * sh[i]);
    }
}

// ============================================================================
// 6. Linear Attention / Gated DeltaNet (Fused Pre-GDN + 4-Slot Rollback Decode)
// ============================================================================
__global__ void k_ssm_pre_gdn_slots(const float * __restrict__ qkvz_ba,
                                    int32_t total_stride,
                                    int32_t conv_dim_local,
                                    int32_t ba_offset,
                                    int32_t v_local,
                                    const float * __restrict__ conv_w,
                                    const float * __restrict__ dt_bias,
                                    const float * __restrict__ ssm_a,
                                    float * __restrict__ conv_state_slots,
                                    size_t conv_slot_stride,
                                    float * __restrict__ conv_out,
                                    float * __restrict__ gate_out,
                                    float * __restrict__ beta_out,
                                    const StepParams * __restrict__ d_params,
                                    int32_t batch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < conv_dim_local) {
        const int32_t in_slot = d_params->in_slot;
        const float * w = conv_w + c * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        const float * st_in = conv_state_slots + static_cast<size_t>(in_slot) * conv_slot_stride + c * 3;
        float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];

        for (int t = 0; t < batch; ++t) {
            const float x = qkvz_ba[static_cast<size_t>(t) * total_stride + c];
            conv_out[static_cast<size_t>(t) * conv_dim_local + c] = silu_f(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
            s0 = s1; s1 = s2; s2 = x;
            if (batch <= 4 || t + 1 == batch) {
                const int32_t dst_slot = (batch <= 4) ? d_params->out_slots[t] : in_slot;
                float * st_out = conv_state_slots + static_cast<size_t>(dst_slot) * conv_slot_stride + c * 3;
                st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
            }
        }
    }
    // Also compute gate & beta for the v_local heads in the first v_local threads of block 0!
    if (blockIdx.x == 0 && threadIdx.x < v_local) {
        const int h = threadIdx.x;
        const float dtb = dt_bias[h];
        const float sa  = ssm_a[h];
        for (int t = 0; t < batch; ++t) {
            const float * ba_t = qkvz_ba + static_cast<size_t>(t) * total_stride + ba_offset;
            const size_t oidx  = static_cast<size_t>(t) * v_local + h;
            beta_out[oidx] = sigmoid_f(ba_t[h]);
            gate_out[oidx] = softplus_f(ba_t[v_local + h] + dtb) * sa;
        }
    }
}

// Prefill (batch > 4) variant of k_ssm_pre_gdn_slots: one thread per (channel, token) instead of
// one thread per channel looping over every token. The depth-4 window of token t is x[t-3..t];
// for t < 3 the leading samples are the in-slot state (the last three inputs before pos_start),
// so nothing has to be carried sequentially and the arithmetic per token is unchanged. The block
// that arrives last overwrites the in-slot state with the final three samples, once every block
// has finished reading the old one. `arrival` must be 0 before the launch; the kernel resets it.
__global__ void k_ssm_pre_gdn_parallel(const float * __restrict__ qkvz_ba,
                                       int32_t total_stride,
                                       int32_t conv_dim_local,
                                       int32_t ba_offset,
                                       int32_t v_local,
                                       const float * __restrict__ conv_w,
                                       const float * __restrict__ dt_bias,
                                       const float * __restrict__ ssm_a,
                                       float * __restrict__ conv_state_slots,
                                       size_t conv_slot_stride,
                                       float * __restrict__ conv_out,
                                       float * __restrict__ gate_out,
                                       float * __restrict__ beta_out,
                                       int32_t * __restrict__ arrival,
                                       const StepParams * __restrict__ d_params,
                                       int32_t batch) {
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = 0;

    const int32_t in_slot = d_params->in_slot;
    const size_t  n_conv  = static_cast<size_t>(conv_dim_local) * batch;
    const size_t  n_gate  = static_cast<size_t>(v_local) * batch;
    const size_t  idx     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < n_conv) {
        const int t = static_cast<int>(idx / static_cast<size_t>(conv_dim_local));
        const int c = static_cast<int>(idx % static_cast<size_t>(conv_dim_local));
        const float * st = conv_state_slots + static_cast<size_t>(in_slot) * conv_slot_stride + c * 3;
        const float * x  = qkvz_ba + static_cast<size_t>(t) * total_stride + c;
        const float x0 = x[0];
        const float x1 = (t >= 1) ? x[-total_stride]     : st[2];
        const float x2 = (t >= 2) ? x[-2 * total_stride] : st[t + 1];
        const float x3 = (t >= 3) ? x[-3 * total_stride] : st[t];
        const float * w = conv_w + c * 4;
        conv_out[static_cast<size_t>(t) * conv_dim_local + c] =
            silu_f(w[0] * x3 + w[1] * x2 + w[2] * x1 + w[3] * x0);
    } else if (idx < n_conv + n_gate) {
        const size_t g   = idx - n_conv;
        const int    t   = static_cast<int>(g / static_cast<size_t>(v_local));
        const int    h   = static_cast<int>(g % static_cast<size_t>(v_local));
        const float *ba_t = qkvz_ba + static_cast<size_t>(t) * total_stride + ba_offset;
        const size_t oidx = static_cast<size_t>(t) * v_local + h;
        beta_out[oidx] = sigmoid_f(ba_t[h]);
        gate_out[oidx] = softplus_f(ba_t[v_local + h] + dt_bias[h]) * ssm_a[h];
    }

    // Every thread reaches both barriers (there is no early return above).
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int arrived = __hip_atomic_fetch_add(arrival, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == static_cast<int>(gridDim.x) - 1) s_last = 1;
    }
    __syncthreads();

    if (s_last) {
        float *       st = conv_state_slots + static_cast<size_t>(in_slot) * conv_slot_stride;
        const float * x  = qkvz_ba + static_cast<size_t>(batch - 3) * total_stride;
        for (int c = static_cast<int>(threadIdx.x); c < conv_dim_local; c += static_cast<int>(blockDim.x)) {
            st[c * 3 + 0] = x[c];
            st[c * 3 + 1] = x[c + total_stride];
            st[c * 3 + 2] = x[c + 2 * total_stride];
        }
        if (threadIdx.x == 0) {
            __hip_atomic_store(arrival, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ============================================================================
// High-Throughput Prefill Gated DeltaNet (batch > 4):
//   1. k_gdn_l2norm_qk: pre-normalize Q (with 1/sqrt(128)) and K for all (t, kh) in parallel
//   2. k_gdn_prefill_4part: 4 blocks/V-head (80 blocks GPU0, 48 blocks GPU1),
//      lane&3 = 4 row-parts (32 rows each -> 32 VGPRs!), lane>>2 = 8 cols/wave.
//      Pure warp-shuffle reduction!
//   3. k_gdn_rmsnorm_gate: fused RMSNorm + sigmoid(z) gate over [batch, v_local, 128]
// ============================================================================
__global__ void k_gdn_l2norm_qk(float * __restrict__ conv_out,
                                int32_t k_local, int32_t v_local, float eps) {
    constexpr int   S     = 128;
    constexpr float SCALE = 0.08838834764831845f;
    const int kh   = blockIdx.x; // 0 .. k_local - 1
    const int is_k = blockIdx.y; // 0 = Q, 1 = K
    const int t    = blockIdx.z;
    const int wid  = threadIdx.x / kWaveSize; // 0..3
    const int lid  = threadIdx.x % kWaveSize;
    __shared__ float s_red[4];

    const size_t conv_stride = static_cast<size_t>(2 * k_local + v_local) * S;
    float * ptr = conv_out + static_cast<size_t>(t) * conv_stride + (is_k * k_local + kh) * S;
    const float v = ptr[threadIdx.x];
    float sq = warp_reduce_sum(v * v);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 4) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s + eps) * (is_k ? 1.0f : SCALE);
    }
    __syncthreads();
    ptr[threadIdx.x] = v * s_red[0];
}

__global__ void k_gdn_prefill_4part(const float * __restrict__ conv_out,
                                    const float * __restrict__ gate,
                                    const float * __restrict__ beta,
                                    float * __restrict__ ssm_state_slots,
                                    size_t ssm_slot_stride,
                                    float * __restrict__ out,
                                    int32_t k_local, int32_t v_local,
                                    const StepParams * __restrict__ d_params,
                                    int32_t batch) {
    constexpr int S    = 128;
    constexpr int ROWS = 32; // 4 row-parts x 32 rows = 128

    const int vh     = blockIdx.x; // 0 .. v_local - 1
    const int cblk   = blockIdx.y; // 0..3 (32 cols per block)
    const int wid    = threadIdx.x / kWaveSize; // 0..3 (8 cols per wave)
    const int lane   = threadIdx.x % kWaveSize; // 0..31
    const int col    = cblk * 32 + wid * 8 + (lane >> 2);
    const int rpart  = lane & 3;
    const int r_base = rpart * ROWS;
    const int kh     = vh % k_local;

    const int32_t in_slot     = d_params->in_slot;
    const size_t  conv_stride = static_cast<size_t>(2 * k_local + v_local) * S;
    const size_t  v_stride    = static_cast<size_t>(v_local) * S;
    const size_t  head_off    = static_cast<size_t>(vh) * S * S;

    float * st = ssm_state_slots + static_cast<size_t>(in_slot) * ssm_slot_stride + head_off;
    float s_reg[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s_reg[r] = st[(r_base + r) * S + col];
    }

    __shared__ float s_q[4][S];
    __shared__ float s_k[4][S];

    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int tc = min(4, batch - t0);
        // Cooperative load of up to 4 tokens of Q[128] and K[128] into LDS (4x fewer barriers!)
        for (int k = 0; k < tc; ++k) {
            const float * conv_t = conv_out + static_cast<size_t>(t0 + k) * conv_stride;
            s_q[k][threadIdx.x] = conv_t[(0 * k_local + kh) * S + threadIdx.x];
            s_k[k][threadIdx.x] = conv_t[(1 * k_local + kh) * S + threadIdx.x];
        }
        __syncthreads();

        for (int k = 0; k < tc; ++k) {
            const int t = t0 + k;
            const float * conv_t = conv_out + static_cast<size_t>(t) * conv_stride;
            const float decay = __expf(gate[static_cast<size_t>(t) * v_local + vh]);
            const float b_val = beta[static_cast<size_t>(t) * v_local + vh];
            const float v_val = conv_t[(2 * k_local + vh) * S + col];

            float kv_p = 0.0f;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                s_reg[r] *= decay;
                kv_p = fmaf(s_reg[r], s_k[k][r_base + r], kv_p);
            }
            kv_p += __shfl_xor(kv_p, 1, kWaveSize);
            kv_p += __shfl_xor(kv_p, 2, kWaveSize);
            const float delta = (v_val - kv_p) * b_val;

            float o_p = 0.0f;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float sn = fmaf(s_k[k][r_base + r], delta, s_reg[r]);
                s_reg[r] = sn;
                o_p = fmaf(sn, s_q[k][r_base + r], o_p);
            }
            o_p += __shfl_xor(o_p, 1, kWaveSize);
            o_p += __shfl_xor(o_p, 2, kWaveSize);

            if (rpart == 0) {
                out[static_cast<size_t>(t) * v_stride + vh * S + col] = o_p;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        st[(r_base + r) * S + col] = s_reg[r];
    }
}

// ============================================================================
// Chunked WY-form GDN prefill (C=16, 2-kernel split for max occupancy & zero duplicate work):
//   Kernel 1: k_gdn_chunk16_prep      — dim3(v_local, n_chunks) = 640 blocks parallel!
//             Computes A, M, W, U, scaled Q, decayed K in FP16 once per chunk.
//   Kernel 2: k_gdn_chunk16_scan_wmma — dim3(v_local, 8) = 160 / 96 blocks, only 9 KiB LDS!
//             Streams prepped FP16 tiles with uint4 loads straight into FP16 WMMA.
// ============================================================================
__global__ void k_gdn_chunk16_prep(const float * __restrict__ conv_out,
                                   const float * __restrict__ gate,
                                   const float * __restrict__ beta,
                                   __half * __restrict__ w_f16,
                                   __half * __restrict__ u_f16,
                                   __half * __restrict__ k_f16,
                                   __half * __restrict__ q_f16,
                                   __half * __restrict__ m_f16,
                                   float * __restrict__ gc_last_out,
                                   int32_t k_local, int32_t v_local,
                                   int32_t batch, int32_t n_chunks) {
    constexpr int S = 128;
    constexpr int C = 16;

    __shared__ float s_q[C][S];
    __shared__ float s_k[C][S];
    __shared__ float s_v[C][S];
    __shared__ float s_A[C][C];
    __shared__ float s_tmp[4][C][C];
    __shared__ float s_tmp2[4][C][C];
    __shared__ float s_gc[C];
    __shared__ float s_b[C];

    const int vh      = blockIdx.x;
    const int ch      = blockIdx.y;
    const int t0      = ch * C;
    const int tc      = min(C, batch - t0);
    const int tid     = threadIdx.x;     // 0..127
    const int wid     = tid / kWaveSize; // 0..3
    const int lane    = tid % kWaveSize; // 0..31
    const int r       = lane & 15;
    const int kh_lane = lane >> 4;
    const int kh      = vh % k_local;

    const size_t conv_stride = static_cast<size_t>(2 * k_local + v_local) * S;

    for (int i = 0; i < C; ++i) {
        if (i < tc) {
            const float * conv_t = conv_out + static_cast<size_t>(t0 + i) * conv_stride;
            s_q[i][tid] = conv_t[(0 * k_local + kh) * S + tid];
            s_k[i][tid] = conv_t[(1 * k_local + kh) * S + tid];
            s_v[i][tid] = conv_t[(2 * k_local + vh) * S + tid];
        } else {
            s_q[i][tid] = 0.0f;
            s_k[i][tid] = 0.0f;
            s_v[i][tid] = 0.0f;
        }
    }
    if (tid == 0) {
        float gc = 0.0f;
        for (int i = 0; i < C; ++i) {
            if (i < tc) {
                gc += gate[static_cast<size_t>(t0 + i) * v_local + vh];
                s_gc[i] = gc;
                s_b[i]  = beta[static_cast<size_t>(t0 + i) * v_local + vh];
            } else {
                s_gc[i] = gc;
                s_b[i]  = 0.0f;
            }
        }
        gc_last_out[static_cast<size_t>(vh) * n_chunks + ch] = __expf(s_gc[tc - 1]);
    }
    __syncthreads();

    // KK^T and QK^T via FP16 WMMA (4 waves split 128 K-dims)
    gdn_f32x8_t acc_kk = { 0, 0, 0, 0, 0, 0, 0, 0 };
    gdn_f32x8_t acc_qk = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d0 = (wid * 2 + p) * C;
#if defined(__gfx1200__) || defined(__gfx1201__)
        gdn_f16x8_t fk, fq;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            fk[m] = static_cast<_Float16>(s_k[r][d0 + kh_lane * 8 + m]);
            fq[m] = static_cast<_Float16>(s_q[r][d0 + kh_lane * 8 + m]);
        }
#else
        gdn_f16x16_t fk, fq;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            fk[m] = static_cast<_Float16>(s_k[r][d0 + m]);
            fq[m] = static_cast<_Float16>(s_q[r][d0 + m]);
        }
#endif
        acc_kk = gdn_wmma_f16(fk, fk, acc_kk);
        acc_qk = gdn_wmma_f16(fq, fk, acc_qk);
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int row_i = gdn_wmma_j(lane, l);
        s_tmp[wid][row_i][r]  = acc_kk[l];
        s_tmp2[wid][row_i][r] = acc_qk[l];
    }
    __syncthreads();

    __half * m_dst = m_f16 + (static_cast<size_t>(vh) * n_chunks + ch) * (C * C);
    for (int idx = tid; idx < C * C; idx += 128) {
        const int i = idx >> 4;
        const int j = idx & 15;
        if (i < tc && j <= i) {
            const float dec = __expf(s_gc[i] - s_gc[j]);
            const float qk  = s_tmp2[0][i][j] + s_tmp2[1][i][j] + s_tmp2[2][i][j] + s_tmp2[3][i][j];
            m_dst[idx] = __float2half(dec * qk);
            if (j < i) {
                const float kk = s_tmp[0][i][j] + s_tmp[1][i][j] + s_tmp[2][i][j] + s_tmp[3][i][j];
                s_A[i][j] = s_b[i] * dec * kk;
            } else {
                s_A[i][j] = 0.0f;
            }
        } else {
            m_dst[idx] = __float2half(0.0f);
            s_A[i][j]  = 0.0f;
        }
    }
    __syncthreads();

    // Forward-substitute all 128 columns of W and U in parallel (128 threads = 1 col/thread)!
    const size_t base_off = (static_cast<size_t>(vh) * n_chunks + ch) * (C * S);
    __half * w_dst = w_f16 + base_off;
    __half * u_dst = u_f16 + base_off;
    __half * q_dst = q_f16 + base_off;
    __half * k_dst = k_f16 + base_off; // stored transposed as [d=0..127, j=0..15] for coalesced uint4 loads in scan!

    float w_reg[C], u_reg[C];
    const float gc_last = s_gc[tc - 1];
    for (int i = 0; i < tc; ++i) {
        const float eg = __expf(s_gc[i]);
        float wv = s_b[i] * eg * s_k[i][tid];
        float uv = s_b[i] * s_v[i][tid];
        for (int j = 0; j < i; ++j) {
            const float aij = s_A[i][j];
            wv = fmaf(-aij, w_reg[j], wv);
            uv = fmaf(-aij, u_reg[j], uv);
        }
        w_reg[i] = wv;
        u_reg[i] = uv;
        w_dst[i * S + tid] = __float2half(wv);
        u_dst[i * S + tid] = __float2half(uv);
        q_dst[i * S + tid] = __float2half(eg * s_q[i][tid]);
        k_dst[tid * C + i] = __float2half(__expf(gc_last - s_gc[i]) * s_k[i][tid]);
    }
    for (int i = tc; i < C; ++i) {
        w_dst[i * S + tid] = __float2half(0.0f);
        u_dst[i * S + tid] = __float2half(0.0f);
        q_dst[i * S + tid] = __float2half(0.0f);
        k_dst[tid * C + i] = __float2half(0.0f);
    }
}

__global__ void k_gdn_chunk16_scan_wmma(const __half * __restrict__ w_f16,
                                        const __half * __restrict__ u_f16,
                                        const __half * __restrict__ k_f16,
                                        const __half * __restrict__ q_f16,
                                        const __half * __restrict__ m_f16,
                                        const float * __restrict__ gc_last_in,
                                        float * __restrict__ ssm_state_slots,
                                        size_t ssm_slot_stride,
                                        float * __restrict__ out,
                                        int32_t v_local,
                                        const StepParams * __restrict__ d_params,
                                        int32_t batch, int32_t n_chunks) {
    constexpr int S = 128;
    constexpr int C = 16;

    // Only 8.5 KiB LDS total -> 4-6 blocks resident per CU!
    __shared__ float  s_tmp[4][C][C];
    __shared__ float  s_tmp2[4][C][C];
    __shared__ __half s_vn[C][C];

    const int vh       = blockIdx.x;      // 0 .. v_local - 1
    const int cblk     = blockIdx.y;      // 0 .. 7 (16 cols/block)
    const int col_base = cblk * C;
    const int tid      = threadIdx.x;     // 0 .. 127
    const int wid      = tid / kWaveSize; // 0 .. 3
    const int lane     = tid % kWaveSize; // 0 .. 31
    const int r        = lane & 15;
    const int kh_lane  = lane >> 4;

    const int32_t in_slot  = d_params->in_slot;
    const size_t  v_stride = static_cast<size_t>(v_local) * S;
    const size_t  head_off = static_cast<size_t>(vh) * S * S;

    float * st = ssm_state_slots + static_cast<size_t>(in_slot) * ssm_slot_stride + head_off;

    gdn_f32x8_t s_tile[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_off = (wid * 2 + p) * C;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            s_tile[p][l] = st[(r_off + gdn_wmma_j(lane, l)) * S + col_base + r];
        }
    }

    const size_t head_ch_base = static_cast<size_t>(vh) * n_chunks;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * C;
        const int tc = min(C, batch - t0);
        const size_t ch_off = (head_ch_base + ch) * (C * S);
        const __half * w_ch = w_f16 + ch_off;
        const __half * u_ch = u_f16 + ch_off;
        const __half * q_ch = q_f16 + ch_off;
        const __half * k_ch = k_f16 + ch_off; // [d=0..127, j=0..15]
        const __half * m_ch = m_f16 + (head_ch_base + ch) * (C * C);
        const float    s_dec = gc_last_in[head_ch_base + ch];

        // 1. W @ S and Q @ S via FP16 WMMA with 128-bit uint4 loads!
        gdn_f32x8_t acc_ws = { 0, 0, 0, 0, 0, 0, 0, 0 };
        gdn_f32x8_t acc_qs = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_tmp[wid][gdn_wmma_j(lane, l)][r] = s_tile[p][l];
            }
            __syncwarp();
            const int d0 = (wid * 2 + p) * C;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const uint4 wv = *reinterpret_cast<const uint4 *>(w_ch + r * S + d0 + kh_lane * 8);
            const uint4 qv = *reinterpret_cast<const uint4 *>(q_ch + r * S + d0 + kh_lane * 8);
            gdn_f16x8_t fw, fq, fs;
            const _Float16 * wp = reinterpret_cast<const _Float16 *>(&wv);
            const _Float16 * qp = reinterpret_cast<const _Float16 *>(&qv);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                fw[m] = wp[m];
                fq[m] = qp[m];
                fs[m] = static_cast<_Float16>(s_tmp[wid][kh_lane * 8 + m][r]);
            }
#else
            const uint4 wv0 = *reinterpret_cast<const uint4 *>(w_ch + r * S + d0);
            const uint4 wv1 = *reinterpret_cast<const uint4 *>(w_ch + r * S + d0 + 8);
            const uint4 qv0 = *reinterpret_cast<const uint4 *>(q_ch + r * S + d0);
            const uint4 qv1 = *reinterpret_cast<const uint4 *>(q_ch + r * S + d0 + 8);
            gdn_f16x16_t fw, fq, fs;
            const _Float16 * wp0 = reinterpret_cast<const _Float16 *>(&wv0);
            const _Float16 * wp1 = reinterpret_cast<const _Float16 *>(&wv1);
            const _Float16 * qp0 = reinterpret_cast<const _Float16 *>(&qv0);
            const _Float16 * qp1 = reinterpret_cast<const _Float16 *>(&qv1);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                fw[m] = wp0[m]; fw[8 + m] = wp1[m];
                fq[m] = qp0[m]; fq[8 + m] = qp1[m];
                fs[m] = static_cast<_Float16>(s_tmp[wid][m][r]);
                fs[8 + m] = static_cast<_Float16>(s_tmp[wid][8 + m][r]);
            }
#endif
            acc_ws = gdn_wmma_f16(fw, fs, acc_ws);
            acc_qs = gdn_wmma_f16(fq, fs, acc_qs);
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row_i = gdn_wmma_j(lane, l);
            s_tmp[wid][row_i][r]  = acc_ws[l];
            s_tmp2[wid][row_i][r] = acc_qs[l];
        }
        __syncthreads();

        // 2. Reduce 4 waves: s_vn[i][c] = U[i][c] - W@S, s_tmp2[0][i][c] = Q@S
        for (int idx = tid; idx < C * C; idx += 128) {
            const int i = idx >> 4;
            const int c = idx & 15;
            if (i < tc) {
                const float ws = s_tmp[0][i][c]  + s_tmp[1][i][c]  + s_tmp[2][i][c]  + s_tmp[3][i][c];
                const float qs = s_tmp2[0][i][c] + s_tmp2[1][i][c] + s_tmp2[2][i][c] + s_tmp2[3][i][c];
                s_vn[i][c]      = __float2half(__half2float(u_ch[i * S + col_base + c]) - ws);
                s_tmp2[0][i][c] = qs;
            } else {
                s_vn[i][c]      = __float2half(0.0f);
                s_tmp2[0][i][c] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Wave 0: O = Q@S + M @ v_new -> out
        if (wid == 0) {
            gdn_f32x8_t acc_o;
#pragma unroll
            for (int l = 0; l < 8; ++l) acc_o[l] = s_tmp2[0][gdn_wmma_j(lane, l)][r];
#if defined(__gfx1200__) || defined(__gfx1201__)
            const uint4 mv = *reinterpret_cast<const uint4 *>(m_ch + r * C + kh_lane * 8);
            const _Float16 * mp = reinterpret_cast<const _Float16 *>(&mv);
            gdn_f16x8_t fm, fvn;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                fm[m]  = mp[m];
                fvn[m] = static_cast<_Float16>(s_vn[kh_lane * 8 + m][r]);
            }
#else
            const uint4 mv0 = *reinterpret_cast<const uint4 *>(m_ch + r * C);
            const uint4 mv1 = *reinterpret_cast<const uint4 *>(m_ch + r * C + 8);
            const _Float16 * mp0 = reinterpret_cast<const _Float16 *>(&mv0);
            const _Float16 * mp1 = reinterpret_cast<const _Float16 *>(&mv1);
            gdn_f16x16_t fm, fvn;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                fm[m]  = mp0[m]; fm[8 + m] = mp1[m];
                fvn[m] = static_cast<_Float16>(s_vn[m][r]);
                fvn[8 + m] = static_cast<_Float16>(s_vn[8 + m][r]);
            }
#endif
            acc_o = gdn_wmma_f16(fm, fvn, acc_o);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int i = gdn_wmma_j(lane, l);
                if (i < tc) out[static_cast<size_t>(t0 + i) * v_stride + vh * S + col_base + r] = acc_o[l];
            }
        }

        // 4. All 4 waves: S = s_dec * S + K_decayed @ v_new (coalesced uint4 loads of k_ch!)
#if defined(__gfx1200__) || defined(__gfx1201__)
        gdn_f16x8_t fvn_s;
#pragma unroll
        for (int m = 0; m < 8; ++m) fvn_s[m] = static_cast<_Float16>(s_vn[kh_lane * 8 + m][r]);
#else
        gdn_f16x16_t fvn_s;
#pragma unroll
        for (int m = 0; m < 16; ++m) fvn_s[m] = static_cast<_Float16>(s_vn[m][r]);
#endif
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_off = (wid * 2 + p) * C;
#pragma unroll
            for (int l = 0; l < 8; ++l) s_tile[p][l] *= s_dec;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const uint4 kv = *reinterpret_cast<const uint4 *>(k_ch + (r_off + r) * C + kh_lane * 8);
            const _Float16 * kp = reinterpret_cast<const _Float16 *>(&kv);
            gdn_f16x8_t fk_dec;
#pragma unroll
            for (int m = 0; m < 8; ++m) fk_dec[m] = kp[m];
#else
            const uint4 kv0 = *reinterpret_cast<const uint4 *>(k_ch + (r_off + r) * C);
            const uint4 kv1 = *reinterpret_cast<const uint4 *>(k_ch + (r_off + r) * C + 8);
            const _Float16 * kp0 = reinterpret_cast<const _Float16 *>(&kv0);
            const _Float16 * kp1 = reinterpret_cast<const _Float16 *>(&kv1);
            gdn_f16x16_t fk_dec;
#pragma unroll
            for (int m = 0; m < 8; ++m) { fk_dec[m] = kp0[m]; fk_dec[8 + m] = kp1[m]; }
#endif
            s_tile[p] = gdn_wmma_f16(fk_dec, fvn_s, s_tile[p]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_off = (wid * 2 + p) * C;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            st[(r_off + gdn_wmma_j(lane, l)) * S + col_base + r] = s_tile[p][l];
        }
    }
}

__global__ void k_gdn_rmsnorm_gate(float * __restrict__ out,
                                   const float * __restrict__ qkvz_ba,
                                   const float * __restrict__ ssm_norm_w,
                                   int32_t total_stride, int32_t z_offset,
                                   int32_t v_local, float eps) {
    constexpr int S = 128;
    const int vh  = blockIdx.x;
    const int t   = blockIdx.y;
    const int wid = threadIdx.x / kWaveSize;
    const int lid = threadIdx.x % kWaveSize;
    __shared__ float s_red[4];

    const size_t v_stride = static_cast<size_t>(v_local) * S;
    float * op = out + static_cast<size_t>(t) * v_stride + vh * S;
    const float * zp = qkvz_ba + static_cast<size_t>(t) * total_stride + z_offset + vh * S;

    const float v = op[threadIdx.x];
    float sq = warp_reduce_sum(v * v);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 4) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(S) + eps);
    }
    __syncthreads();
    const float z = zp[threadIdx.x];
    op[threadIdx.x] = v * s_red[0] * ssm_norm_w[threadIdx.x] * sigmoid_f(z);
}

// Register-resident Gated DeltaNet (256 threads = 8 waves, 4-slot rollback, Qwen4 SIGMOID gate!)
__global__ void k_gdn_decode_qwen4_slots(const float * __restrict__ conv_out,
                                         const float * __restrict__ qkvz_ba,
                                         int32_t total_stride,
                                         int32_t z_offset,
                                         const float * __restrict__ gate,
                                         const float * __restrict__ beta,
                                         const float * __restrict__ ssm_norm_w,
                                         float * __restrict__ ssm_state_slots,
                                         size_t ssm_slot_stride,
                                         float * __restrict__ out,
                                         int32_t k_local,
                                         int32_t v_local,
                                         const StepParams * __restrict__ d_params,
                                         int32_t batch,
                                         float eps) {
    constexpr int   S     = 128;
    constexpr int   ROWS  = 64; // 128 / 2 parts (256 threads = 2 parts x 128 cols -> full coalescing, 2x occupancy!)
    constexpr float SCALE = 0.08838834764831845f;

    __shared__ float s_q[S];
    __shared__ float s_k[S];
    __shared__ float s_part[2][S];
    __shared__ float s_red[4];

    const int vh   = blockIdx.x; // 0 .. v_local - 1
    const int tid  = threadIdx.x; // 0..255
    const int part = tid >> 7;    // 0 or 1
    const int col  = tid & 127;   // 0..127
    const int wid  = col / kWaveSize;
    const int lid  = col % kWaveSize;
    const int kh   = vh % k_local;

    const int32_t in_slot     = d_params->in_slot;
    const size_t  conv_stride = static_cast<size_t>(2 * k_local + v_local) * S;
    const size_t  v_stride    = static_cast<size_t>(v_local) * S;
    const size_t  head_off    = static_cast<size_t>(vh) * S * S;

    const float * st_in = ssm_state_slots + static_cast<size_t>(in_slot) * ssm_slot_stride + head_off;
    float s_reg[ROWS];
    const int i_base = part * ROWS;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s_reg[r] = st_in[(i_base + r) * S + col];
    }

    for (int t = 0; t < batch; ++t) {
        const float * conv_t = conv_out + static_cast<size_t>(t) * conv_stride;
        const float * q_in   = conv_t + (0 * k_local + kh) * S;
        const float * k_in   = conv_t + (1 * k_local + kh) * S;
        const float * v_in   = conv_t + (2 * k_local + vh) * S;

        // Part 0 normalizes Q, Part 1 normalizes K IN PARALLEL! (Cuts L2-norm barriers in HALF!)
        const float raw_val = (part == 0) ? q_in[col] : k_in[col];
        float sq = warp_reduce_sum(raw_val * raw_val);
        // Use separate shared slots: part 0 uses s_part[0][0..3], part 1 uses s_part[1][0..3]
        if (lid == 0) s_part[part][wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lid < 4) ? s_part[part][lid] : 0.0f);
            if (lid == 0) s_red[part] = rsqrtf(s + eps);
        }
        __syncthreads();
        if (part == 0) s_q[col] = raw_val * s_red[0];
        else           s_k[col] = raw_val * s_red[1];
        __syncthreads();

        // Partial kv_col
        float kv_p = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) kv_p += s_reg[r] * s_k[i_base + r];
        s_part[part][col] = kv_p;
        __syncthreads();

        const float kv_col    = s_part[0][col] + s_part[1][col];
        const size_t gb_idx   = static_cast<size_t>(t) * v_local + vh;
        const float g_val     = expf(gate[gb_idx]);
        const float beta_val  = beta[gb_idx];
        const float delta_col = (v_in[col] - g_val * kv_col) * beta_val;

        const bool write_state = (batch <= 4) || (t + 1 == batch);
        const int32_t dst_slot = (batch <= 4) ? d_params->out_slots[t] : in_slot;
        float * st_out = ssm_state_slots + static_cast<size_t>(dst_slot) * ssm_slot_stride + head_off;

        float attn_p = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float s_new = g_val * s_reg[r] + s_k[i_base + r] * delta_col;
            s_reg[r] = s_new;
            if (write_state) st_out[(i_base + r) * S + col] = s_new;
            attn_p += s_new * s_q[i_base + r];
        }
        s_part[part][col] = attn_p;
        __syncthreads();

        if (part == 0) {
            const float attn_col = (s_part[0][col] + s_part[1][col]) * SCALE;
            float o2 = warp_reduce_sum(attn_col * attn_col);
            if (lid == 0) s_red[wid] = o2;
            __syncthreads();
            if (wid == 0) {
                float s = warp_reduce_sum((lid < 4) ? s_red[lid] : 0.0f);
                if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(S) + eps);
            }
            __syncthreads();
            const float normed = attn_col * s_red[0] * ssm_norm_w[col];
            const float z_val  = qkvz_ba[static_cast<size_t>(t) * total_stride + z_offset + vh * S + col];
            out[static_cast<size_t>(t) * v_stride + vh * S + col] = normed * sigmoid_f(z_val);
        } else {
            __syncthreads();
            __syncthreads();
        }
        __syncthreads();
    }
}

// 4-part warp-shuffle GDN decode (batch <= 4, 4 blocks/V-head = 80 blocks GPU 0 / 48 blocks GPU 1):
// Hoists Q/K L2-norm before the t loop, uses warp-shuffle reductions (zero __syncthreads() inside the t loop!),
// and runs the output RMSNorm + sigmoid(z) gate in the 4th arriving block per V-head (zero extra launch!).
__global__ void k_gdn_decode_4part_slots(const float * __restrict__ conv_out,
                                         const float * __restrict__ qkvz_ba,
                                         int32_t total_stride,
                                         int32_t z_offset,
                                         const float * __restrict__ gate,
                                         const float * __restrict__ beta,
                                         const float * __restrict__ ssm_norm_w,
                                         float * __restrict__ ssm_state_slots,
                                         size_t ssm_slot_stride,
                                         float * __restrict__ out,
                                         int32_t k_local,
                                         int32_t v_local,
                                         const StepParams * __restrict__ d_params,
                                         int32_t batch,
                                         float eps,
                                         int32_t * __restrict__ arrival) {
    constexpr int   S     = 128;
    constexpr int   ROWS  = 32; // 4 row-parts x 32 rows = 128
    constexpr float SCALE = 0.08838834764831845f;

    __shared__ float s_q[4][S];
    __shared__ float s_k[4][S];
    __shared__ float s_red[4];
    __shared__ int   s_last;

    const int vh     = blockIdx.x; // 0 .. v_local - 1
    const int cblk   = blockIdx.y; // 0..3 (32 cols/block)
    const int tid    = threadIdx.x; // 0..127
    const int wid    = tid / kWaveSize; // 0..3
    const int lane   = tid % kWaveSize; // 0..31
    const int col    = cblk * 32 + wid * 8 + (lane >> 2);
    const int rpart  = lane & 3;
    const int r_base = rpart * ROWS;
    const int kh     = vh % k_local;

    const int32_t in_slot     = d_params->in_slot;
    const size_t  conv_stride = static_cast<size_t>(2 * k_local + v_local) * S;
    const size_t  v_stride    = static_cast<size_t>(v_local) * S;
    const size_t  head_off    = static_cast<size_t>(vh) * S * S;

    // 1. Hoisted Q and K L2-normalization for all t = 0..batch-1 into LDS (128 threads = 1 elem/thread)
    for (int t = 0; t < batch; ++t) {
        const float * conv_t = conv_out + static_cast<size_t>(t) * conv_stride;
        const float qv = conv_t[(0 * k_local + kh) * S + tid];
        const float kv = conv_t[(1 * k_local + kh) * S + tid];

        float qsq = warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[wid] = qsq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 4) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(s + eps);
        }
        __syncthreads();
        s_q[t][tid] = qv * s_red[0];

        float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[wid] = ksq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 4) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(s + eps);
        }
        __syncthreads();
        s_k[t][tid] = kv * s_red[0];
        __syncthreads();
    }

    // 2. Load 32 state floats/thread into registers
    const float * st_in = ssm_state_slots + static_cast<size_t>(in_slot) * ssm_slot_stride + head_off;
    float s_reg[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s_reg[r] = st_in[(r_base + r) * S + col];
    }

    // 3. Recurrence over t = 0..batch-1 with ZERO __syncthreads()!
    for (int t = 0; t < batch; ++t) {
        const float * conv_t   = conv_out + static_cast<size_t>(t) * conv_stride;
        const size_t  gb_idx   = static_cast<size_t>(t) * v_local + vh;
        const float   g_val    = expf(gate[gb_idx]);
        const float   beta_val = beta[gb_idx];
        const float   v_val    = conv_t[(2 * k_local + vh) * S + col];

        float kv_p = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            kv_p = fmaf(s_reg[r], s_k[t][r_base + r], kv_p);
        }
        kv_p += __shfl_xor(kv_p, 1, kWaveSize);
        kv_p += __shfl_xor(kv_p, 2, kWaveSize);
        const float delta = (v_val - g_val * kv_p) * beta_val;

        const int32_t dst_slot = d_params->out_slots[t];
        float * st_out = ssm_state_slots + static_cast<size_t>(dst_slot) * ssm_slot_stride + head_off;

        float o_p = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float s_new = fmaf(s_k[t][r_base + r], delta, g_val * s_reg[r]);
            s_reg[r] = s_new;
            st_out[(r_base + r) * S + col] = s_new;
            o_p = fmaf(s_new, s_q[t][r_base + r], o_p);
        }
        o_p += __shfl_xor(o_p, 1, kWaveSize);
        o_p += __shfl_xor(o_p, 2, kWaveSize);

        if (rpart == 0) {
            out[static_cast<size_t>(t) * v_stride + vh * S + col] = o_p * SCALE;
        }
    }

    // 4. Last-arriving block of the 4 cblks runs output RMSNorm + sigmoid(z) gate in-place!
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(&arrival[vh], 1);
        s_last = (prev == 3) ? 1 : 0;
        if (s_last) arrival[vh] = 0;
    }
    __syncthreads();
    if (!s_last) return;

    const float nw = ssm_norm_w[tid];
    for (int t = 0; t < batch; ++t) {
        float *       op = out + static_cast<size_t>(t) * v_stride + vh * S;
        const float * zp = qkvz_ba + static_cast<size_t>(t) * total_stride + z_offset + vh * S;
        const float   v  = op[tid];
        float sq = warp_reduce_sum(v * v);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 4) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(S) + eps);
        }
        __syncthreads();
        op[tid] = v * s_red[0] * nw * sigmoid_f(zp[tid]);
        if (t + 1 < batch) __syncthreads();
    }
}

// ============================================================================
// 7. Full Attention + QSA Indexer (Ring-16 Raw K Cache = saves 352 MiB VRAM!)
// ============================================================================
__global__ void k_qsa_store_k_and_q_prep_fused(const float * __restrict__ idx_qk_out,
                                               const float * __restrict__ q_norm_w,
                                               float * __restrict__ q_out,
                                               __half * __restrict__ k_raw_ring,
                                               const StepParams * __restrict__ d_params,
                                               float eps) {
    constexpr int   D        = ModelConfig::kIndexerHeadDim; // 128
    constexpr int   ROPE_DIM = ModelConfig::kRopeDim;        // 64
    constexpr float THETA    = ModelConfig::kRopeTheta;      // 1e7
    constexpr int   STRIDE   = (ModelConfig::kIndexerHeads + 1) * D; // 640

    const int h   = blockIdx.x; // 0..3 = Q heads, 4 = K raw store
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int pos = d_params->pos_start + t;

    const float * row = idx_qk_out + static_cast<size_t>(t) * STRIDE;
    if (h == 4) {
        const int ring_pos = pos & (kIdxRawRingSize - 1);
        k_raw_ring[static_cast<size_t>(ring_pos) * D + tid] = __float2half(row[4 * D + tid]);
        return;
    }

    __shared__ float s_buf[D];
    __shared__ float s_red[4];
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;
    const float v = row[h * D + tid];

    float ss = warp_reduce_sum(v * v);
    if (lid == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 4) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    s_buf[tid] = v * s_red[0] * q_norm_w[tid];
    __syncthreads();

    float out_val = s_buf[tid];
    if (tid < ROPE_DIM / 2) {
        const float angle = static_cast<float>(pos) * powf(THETA, -2.0f * static_cast<float>(tid) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[tid] * c - s_buf[tid + ROPE_DIM / 2] * s;
    } else if (tid < ROPE_DIM) {
        const int i = tid - ROPE_DIM / 2;
        const float angle = static_cast<float>(pos) * powf(THETA, -2.0f * static_cast<float>(i) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[i] * s + s_buf[tid] * c;
    }
    q_out[(static_cast<size_t>(t) * ModelConfig::kIndexerHeads + h) * D + tid] = out_val;
}

__global__ void k_qsa_pool_blocks_fused(const float * __restrict__ idx_qk_out,
                                        const __half * __restrict__ k_raw_ring,
                                        const float * __restrict__ k_norm_w,
                                        __half * __restrict__ k_pool_cache,
                                        const StepParams * __restrict__ d_params,
                                        float eps) {
    constexpr int   D        = ModelConfig::kIndexerHeadDim; // 128
    constexpr int   ROPE_DIM = ModelConfig::kRopeDim;        // 64
    constexpr float THETA    = ModelConfig::kRopeTheta;      // 1e7
    constexpr int   STRIDE   = (ModelConfig::kIndexerHeads + 1) * D; // 640

    const int t         = blockIdx.x;
    const int tid       = threadIdx.x;
    const int pos_start = d_params->pos_start;
    const int pos       = pos_start + t;
    if ((pos & 3) != 3) return;

    __shared__ float s_buf[D];
    __shared__ float s_red[4];

    const int blk = pos >> 2;
    const int p0  = blk << 2;

    // For any member p >= pos_start, read directly from idx_qk_out (safe for any batch size, even batch=1024!).
    // For any member p < pos_start (only 1..3 tail tokens from previous step), read from k_raw_ring[p & 15]!
    auto load_k_raw = [&](int p) -> float {
        if (p >= pos_start) {
            return idx_qk_out[static_cast<size_t>(p - pos_start) * STRIDE + 4 * D + tid];
        }
        return __half2float(k_raw_ring[static_cast<size_t>(p & (kIdxRawRingSize - 1)) * D + tid]);
    };

    const float m = 0.25f * (load_k_raw(p0 + 0) + load_k_raw(p0 + 1) + load_k_raw(p0 + 2) + load_k_raw(p0 + 3));
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;
    float ss = warp_reduce_sum(m * m);
    if (lid == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 4) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    s_buf[tid] = m * s_red[0] * k_norm_w[tid];
    __syncthreads();

    float out_val = s_buf[tid];
    if (tid < ROPE_DIM / 2) {
        const float angle = static_cast<float>(p0) * powf(THETA, -2.0f * static_cast<float>(tid) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[tid] * c - s_buf[tid + ROPE_DIM / 2] * s;
    } else if (tid < ROPE_DIM) {
        const int i = tid - ROPE_DIM / 2;
        const float angle = static_cast<float>(p0) * powf(THETA, -2.0f * static_cast<float>(i) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[i] * s + s_buf[tid] * c;
    }
    k_pool_cache[static_cast<size_t>(blk) * D + tid] = __float2half(out_val);
}

__global__ void k_qsa_score_blocks(const float * __restrict__ idx_q,
                                   const __half * __restrict__ k_pool_cache,
                                   float * __restrict__ idx_scores,
                                   const StepParams * __restrict__ d_params,
                                   int32_t max_pools) {
    constexpr int   D     = ModelConfig::kIndexerHeadDim;
    constexpr int   TOP_P = ModelConfig::kIndexerTopPools; // 512
    constexpr float SCALE = 0.08838834764831845f;

    const int t          = blockIdx.y;
    const int pos        = d_params->pos_start + t;
    const int n_vis_pool = (pos + 1) >> 2;
    if (n_vis_pool <= TOP_P) return;

    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int d0   = lane * 4;

    const float * qt = idx_q + static_cast<size_t>(t) * (ModelConfig::kIndexerHeads * D);
    float4 qv[ModelConfig::kIndexerHeads];
#pragma unroll
    for (int h = 0; h < ModelConfig::kIndexerHeads; ++h) {
        qv[h] = *reinterpret_cast<const float4 *>(qt + h * D + d0);
    }

    // Grid-stride over pools, so any grid.x is correct: the static decode graph launches a
    // small fixed grid, prefill sizes the grid from the position.
    for (int blk = blockIdx.x * 4 + wid; blk < n_vis_pool; blk += gridDim.x * 4) {
        const __half * kp = k_pool_cache + static_cast<size_t>(blk) * D + d0;
        const float k0 = __half2float(kp[0]), k1 = __half2float(kp[1]);
        const float k2 = __half2float(kp[2]), k3 = __half2float(kp[3]);
        float total_score = 0.0f;
#pragma unroll
        for (int h = 0; h < ModelConfig::kIndexerHeads; ++h) {
            float dot = warp_reduce_sum(qv[h].x * k0 + qv[h].y * k1 + qv[h].z * k2 + qv[h].w * k3);
            total_score += fmaxf(0.0f, dot);
        }
        if (lane == 0) idx_scores[static_cast<size_t>(t) * max_pools + blk] = total_score * SCALE;
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// Fast 2-pass 11-bit Radix Histogram Top-512 selector (1024 threads = 32 warps, 8 KiB LDS histogram).
// Replaces the 24-pass bisection (48 barriers) with 2-3 passes (5-6 barriers) and 4x more threads.
__global__ void k_qsa_select_top512(const float * __restrict__ idx_scores,
                                    int32_t * __restrict__ sel_blocks,
                                    const StepParams * __restrict__ d_params,
                                    int32_t max_pools) {
    constexpr int TOP_P  = ModelConfig::kIndexerTopPools; // 512
    constexpr int N_BINS = 2048;                          // 11-bit radix
    const int t          = blockIdx.x;
    const int pos        = d_params->pos_start + t;
    const int n_vis_pool = (pos + 1) >> 2;
    if (n_vis_pool <= TOP_P) return;

    __shared__ uint32_t s_hist[N_BINS];
    __shared__ uint32_t s_chunk_sum[32];
    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_write_cnt;

    const int tid = threadIdx.x; // 0..1023
    const int wid = tid / kWaveSize; // 0..31
    const int lid = tid % kWaveSize; // 0..31
    const float * sc = idx_scores + static_cast<size_t>(t) * max_pools;
    int32_t * out    = sel_blocks + static_cast<size_t>(t) * TOP_P;

    auto find_threshold = [&](uint32_t target) {
        // Each warp sums 64 bins: chunk `wid` covers bins [wid*64 .. wid*64 + 63].
        uint32_t csum = s_hist[wid * 64 + lid] + s_hist[wid * 64 + 32 + lid];
        csum = static_cast<uint32_t>(warp_reduce_sum(static_cast<float>(csum)));
        if (lid == 0) s_chunk_sum[wid] = csum;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0;
            int found_chunk = 0;
            for (int c = 31; c >= 0; --c) {
                if (acc + s_chunk_sum[c] >= target) {
                    found_chunk = c;
                    break;
                }
                acc += s_chunk_sum[c];
            }
            uint32_t b_sel = 0;
            for (int b = found_chunk * 64 + 63; b >= found_chunk * 64; --b) {
                if (acc + s_hist[b] >= target) {
                    b_sel = static_cast<uint32_t>(b);
                    break;
                }
                acc += s_hist[b];
            }
            s_thresh_bin = b_sel;
            s_gt_count   = acc;
        }
        __syncthreads();
    };

    // Pass 1: top 11 bits (k >> 21)
    s_hist[tid]        = 0u;
    s_hist[tid + 1024] = 0u;
    if (tid == 0) s_write_cnt = 0u;
    __syncthreads();

    for (int i = tid; i < n_vis_pool; i += 1024) {
        atomicAdd(&s_hist[float_to_sortable_u32(sc[i]) >> 21], 1u);
    }
    __syncthreads();
    find_threshold(static_cast<uint32_t>(TOP_P));
    const uint32_t b1  = s_thresh_bin;
    const uint32_t gt1 = s_gt_count;
    const uint32_t eq1 = s_hist[b1];

    // Fast path: if bin >= b1 has exact count == 512, emit all and exit in 2 passes!
    if (gt1 + eq1 == static_cast<uint32_t>(TOP_P)) {
        for (int i = tid; i < n_vis_pool; i += 1024) {
            if ((float_to_sortable_u32(sc[i]) >> 21) >= b1) {
                const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
                if (idx < static_cast<uint32_t>(TOP_P)) out[idx] = i;
            }
        }
        return;
    }

    // Pass 2: emit bin > b1 directly, and build 2nd 11-bit histogram ((k >> 10) & 2047) for bin == b1.
    __syncthreads();
    s_hist[tid]        = 0u;
    s_hist[tid + 1024] = 0u;
    __syncthreads();

    for (int i = tid; i < n_vis_pool; i += 1024) {
        const uint32_t k = float_to_sortable_u32(sc[i]);
        const uint32_t b = k >> 21;
        if (b > b1) {
            const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
            if (idx < static_cast<uint32_t>(TOP_P)) out[idx] = i;
        } else if (b == b1) {
            atomicAdd(&s_hist[(k >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    const uint32_t rem = static_cast<uint32_t>(TOP_P) - gt1;
    find_threshold(rem);
    const uint32_t b2 = s_thresh_bin;

    // Pass 3: emit (b == b1 && sub > b2), then fill any remaining ties from (b == b1 && sub == b2).
    for (int i = tid; i < n_vis_pool; i += 1024) {
        const uint32_t k = float_to_sortable_u32(sc[i]);
        if ((k >> 21) == b1 && ((k >> 10) & 2047u) > b2) {
            const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
            if (idx < static_cast<uint32_t>(TOP_P)) out[idx] = i;
        }
    }
    __syncthreads();

    if (s_write_cnt < static_cast<uint32_t>(TOP_P)) {
        for (int i = tid; i < n_vis_pool; i += 1024) {
            const uint32_t k = float_to_sortable_u32(sc[i]);
            if ((k >> 21) == b1 && ((k >> 10) & 2047u) == b2) {
                const uint32_t idx = atomicAdd(&s_write_cnt, 1u);
                if (idx < static_cast<uint32_t>(TOP_P)) out[idx] = i;
            }
        }
    }
}

__global__ void k_full_attn_prep_fused(const float * __restrict__ qkv_out,
                                       const float * __restrict__ q_norm_w,
                                       const float * __restrict__ k_norm_w,
                                       float * __restrict__ q_out,
                                       float * __restrict__ gate_out,
                                       __half * __restrict__ k_cache_layer,
                                       __half * __restrict__ v_cache_layer,
                                       int32_t n_head_local,
                                       int32_t n_kv_local,
                                       const StepParams * __restrict__ d_params,
                                       float eps) {
    constexpr int   HD       = 256;
    constexpr int   ROPE_DIM = 64;
    constexpr float THETA    = 10000000.0f;

    __shared__ float s_buf[HD];
    __shared__ float s_sum[8];

    const int blk       = blockIdx.x;
    const int t         = blockIdx.y;
    const int pos_start = d_params->pos_start;
    const int pos       = pos_start + t;
    const int tid       = threadIdx.x;
    const int wid       = tid / kWaveSize;
    const int lid       = tid % kWaveSize;

    const bool is_q = (blk < n_head_local);
    const int  h    = is_q ? blk : (blk - n_head_local);

    const size_t q_stride   = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride  = static_cast<size_t>(n_kv_local) * HD;
    const size_t qkv_stride = q_stride * 2 + kv_stride * 2;
    const float * qkv_t     = qkv_out + static_cast<size_t>(t) * qkv_stride;

    __half * k_cache_pos = k_cache_layer + static_cast<size_t>(pos_start) * kv_stride;
    __half * v_cache_pos = v_cache_layer + static_cast<size_t>(pos_start) * kv_stride;

    float val = 0.0f;
    if (is_q) {
        const float * qh = qkv_t + h * (HD * 2);
        val = qh[tid];
        gate_out[static_cast<size_t>(t) * q_stride + h * HD + tid] = qh[HD + tid];
    } else {
        const float * k_raw = qkv_t + q_stride * 2;
        const float * v_raw = k_raw + kv_stride;
        val = k_raw[h * HD + tid];
        v_cache_pos[static_cast<size_t>(t) * kv_stride + h * HD + tid] = __float2half(v_raw[h * HD + tid]);
    }

    float sq = warp_reduce_sum(val * val);
    if (lid == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_sum[lid] : 0.0f);
        if (lid == 0) s_sum[0] = rsqrtf(s / static_cast<float>(HD) + eps);
    }
    __syncthreads();
    s_buf[tid] = val * s_sum[0] * (is_q ? q_norm_w[tid] : k_norm_w[tid]);
    __syncthreads();

    float out_val = s_buf[tid];
    if (tid < ROPE_DIM / 2) {
        const float angle = static_cast<float>(pos) * powf(THETA, -2.0f * static_cast<float>(tid) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[tid] * c - s_buf[tid + ROPE_DIM / 2] * s;
    } else if (tid < ROPE_DIM) {
        const int i = tid - ROPE_DIM / 2;
        const float angle = static_cast<float>(pos) * powf(THETA, -2.0f * static_cast<float>(i) / static_cast<float>(ROPE_DIM));
        const float c = cosf(angle), s = sinf(angle);
        out_val = s_buf[i] * s + s_buf[tid] * c;
    }

    if (is_q) q_out[static_cast<size_t>(t) * q_stride + h * HD + tid] = out_val;
    else      k_cache_pos[static_cast<size_t>(t) * kv_stride + h * HD + tid] = __float2half(out_val);
}

template <int B>
__global__ void k_flash_decode_gqa_qsa_splitk(const float * __restrict__ q,
                                              const __half * __restrict__ k_cache,
                                              const __half * __restrict__ v_cache,
                                              const int32_t * __restrict__ sel_blocks,
                                              float * __restrict__ split_o,
                                              float * __restrict__ split_ml,
                                              int32_t n_head_local,
                                              int32_t n_kv_local,
                                              int32_t n_splits,
                                              const StepParams * __restrict__ d_params) {
    constexpr int   HD    = 256;
    constexpr float SCALE = 0.0625f;
    constexpr int   TOP_P = ModelConfig::kIndexerTopPools; // 512

    const int kv_h   = blockIdx.x;
    const int sp     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wid    = tid / kWaveSize; // 0..7 (8 Q heads per KV head)
    const int lane   = tid % kWaveSize;
    const int d0     = lane * 8;
    const int h      = kv_h * 8 + wid;

    const int pos_start = d_params->pos_start;
    const int max_seq   = pos_start + B;
    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv_local) * HD;

    const int max_vis_pool = max_seq >> 2;
    if (max_vis_pool <= TOP_P) {
        const int chunk   = (max_seq + n_splits - 1) / n_splits;
        const int t_start = sp * chunk;
        const int t_end   = min(max_seq, t_start + chunk);
        if (t_start >= t_end) {
            if (lane == 0) {
#pragma unroll
                for (int bt = 0; bt < B; ++bt) {
                    const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
                    split_ml[sp_idx * 2 + 0] = -1e30f;
                    split_ml[sp_idx * 2 + 1] = 0.0f;
                }
            }
            return;
        }

        float qr[B][8], acc[B][8], m_max[B], l_sum[B];
#pragma unroll
        for (int bt = 0; bt < B; ++bt) {
            const float * qp = q + static_cast<size_t>(bt) * q_stride + h * HD + d0;
            const float4 q0 = *reinterpret_cast<const float4 *>(qp);
            const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
            qr[bt][0] = q0.x * SCALE; qr[bt][1] = q0.y * SCALE; qr[bt][2] = q0.z * SCALE; qr[bt][3] = q0.w * SCALE;
            qr[bt][4] = q1.x * SCALE; qr[bt][5] = q1.y * SCALE; qr[bt][6] = q1.z * SCALE; qr[bt][7] = q1.w * SCALE;
            m_max[bt] = -1e30f; l_sum[bt] = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[bt][i] = 0.0f;
        }

        for (int t = t_start; t < t_end; ++t) {
            const uint4 kv = *reinterpret_cast<const uint4 *>(k_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.w));
            const uint4 vv = *reinterpret_cast<const uint4 *>(v_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.w));
#pragma unroll
            for (int bt = 0; bt < B; ++bt) {
                if (t <= pos_start + bt) {
                    float dot = qr[bt][0]*k0.x + qr[bt][1]*k0.y + qr[bt][2]*k1.x + qr[bt][3]*k1.y
                              + qr[bt][4]*k2.x + qr[bt][5]*k2.y + qr[bt][6]*k3.x + qr[bt][7]*k3.y;
                    const float score   = warp_reduce_sum(dot);
                    const float m_new   = fmaxf(m_max[bt], score);
                    const float exp_old = expf(m_max[bt] - m_new);
                    const float exp_cur = expf(score - m_new);
                    acc[bt][0] = acc[bt][0]*exp_old + exp_cur*v0.x; acc[bt][1] = acc[bt][1]*exp_old + exp_cur*v0.y;
                    acc[bt][2] = acc[bt][2]*exp_old + exp_cur*v1.x; acc[bt][3] = acc[bt][3]*exp_old + exp_cur*v1.y;
                    acc[bt][4] = acc[bt][4]*exp_old + exp_cur*v2.x; acc[bt][5] = acc[bt][5]*exp_old + exp_cur*v2.y;
                    acc[bt][6] = acc[bt][6]*exp_old + exp_cur*v3.x; acc[bt][7] = acc[bt][7]*exp_old + exp_cur*v3.y;
                    l_sum[bt] = l_sum[bt]*exp_old + exp_cur;
                    m_max[bt] = m_new;
                }
            }
        }
#pragma unroll
        for (int bt = 0; bt < B; ++bt) {
            const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
            if (lane == 0) { split_ml[sp_idx * 2 + 0] = m_max[bt]; split_ml[sp_idx * 2 + 1] = l_sum[bt]; }
            float * dst_o = split_o + sp_idx * HD + d0;
            *reinterpret_cast<float4 *>(dst_o)     = make_float4(acc[bt][0], acc[bt][1], acc[bt][2], acc[bt][3]);
            *reinterpret_cast<float4 *>(dst_o + 4) = make_float4(acc[bt][4], acc[bt][5], acc[bt][6], acc[bt][7]);
        }
        return;
    }

    const int blk_per_split = TOP_P / n_splits;
    const int b_start = sp * blk_per_split;
    const int b_end   = b_start + blk_per_split;
    auto attend_token = [&](int t, const float qr_t[8], float acc_t[8], float & m_t, float & l_t) {
        const uint4 kv = *reinterpret_cast<const uint4 *>(k_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.w));
        const uint4 vv = *reinterpret_cast<const uint4 *>(v_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.w));
        float dot = qr_t[0]*k0.x + qr_t[1]*k0.y + qr_t[2]*k1.x + qr_t[3]*k1.y
                  + qr_t[4]*k2.x + qr_t[5]*k2.y + qr_t[6]*k3.x + qr_t[7]*k3.y;
        const float score = warp_reduce_sum(dot);
        const float m_new = fmaxf(m_t, score);
        const float eo = expf(m_t - m_new), ec = expf(score - m_new);
        acc_t[0]=acc_t[0]*eo+ec*v0.x; acc_t[1]=acc_t[1]*eo+ec*v0.y; acc_t[2]=acc_t[2]*eo+ec*v1.x; acc_t[3]=acc_t[3]*eo+ec*v1.y;
        acc_t[4]=acc_t[4]*eo+ec*v2.x; acc_t[5]=acc_t[5]*eo+ec*v2.y; acc_t[6]=acc_t[6]*eo+ec*v3.x; acc_t[7]=acc_t[7]*eo+ec*v3.y;
        l_t = l_t * eo + ec; m_t = m_new;
    };

#pragma unroll
    for (int bt = 0; bt < B; ++bt) {
        const float * qp = q + static_cast<size_t>(bt) * q_stride + h * HD + d0;
        const float4 q0 = *reinterpret_cast<const float4 *>(qp);
        const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
        float qr_t[8] = { q0.x*SCALE, q0.y*SCALE, q0.z*SCALE, q0.w*SCALE, q1.x*SCALE, q1.y*SCALE, q1.z*SCALE, q1.w*SCALE };
        float acc_t[8] = { 0,0,0,0,0,0,0,0 }, m_t = -1e30f, l_t = 0.0f;
        const int p = pos_start + bt;
        const int n_vis_pool = (p + 1) >> 2;
        if (n_vis_pool <= TOP_P) {
            const int chunk = (p + 1 + n_splits - 1) / n_splits;
            const int ts = sp * chunk, te = min(p + 1, ts + chunk);
            for (int t = ts; t < te; ++t) attend_token(t, qr_t, acc_t, m_t, l_t);
        } else {
            const int32_t * sel_bt = sel_blocks + static_cast<size_t>(bt) * TOP_P;
            for (int bi = b_start; bi < b_end; ++bi) {
                const int t0 = sel_bt[bi] << 2;
                attend_token(t0+0, qr_t, acc_t, m_t, l_t); attend_token(t0+1, qr_t, acc_t, m_t, l_t);
                attend_token(t0+2, qr_t, acc_t, m_t, l_t); attend_token(t0+3, qr_t, acc_t, m_t, l_t);
            }
            if (sp == 0) {
                for (int t = (n_vis_pool << 2); t <= p; ++t) attend_token(t, qr_t, acc_t, m_t, l_t);
            }
        }
        const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
        if (lane == 0) { split_ml[sp_idx * 2 + 0] = m_t; split_ml[sp_idx * 2 + 1] = l_t; }
        float * dst_o = split_o + sp_idx * HD + d0;
        *reinterpret_cast<float4 *>(dst_o)     = make_float4(acc_t[0], acc_t[1], acc_t[2], acc_t[3]);
        *reinterpret_cast<float4 *>(dst_o + 4) = make_float4(acc_t[4], acc_t[5], acc_t[6], acc_t[7]);
    }
}

__global__ void k_flash_decode_reduce_gated(const float * __restrict__ split_o,
                                            const float * __restrict__ split_ml,
                                            const float * __restrict__ gate,
                                            float * __restrict__ out,
                                            int32_t n_head_local,
                                            int32_t n_splits) {
    constexpr int HD = 256;
    const int h  = blockIdx.x;
    const int bt = blockIdx.y;
    const int d  = threadIdx.x;
    const size_t base_sp = (static_cast<size_t>(bt) * n_head_local + h) * n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s)
        if (split_ml[(base_sp + s) * 2 + 1] > 0.0f) m_max = fmaxf(m_max, split_ml[(base_sp + s) * 2 + 0]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = split_ml[(base_sp + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(split_ml[(base_sp + s) * 2 + 0] - m_max);
            l_sum += ls * w;
            acc   += split_o[(base_sp + s) * HD + d] * w;
        }
    }
    const size_t oidx = (static_cast<size_t>(bt) * n_head_local + h) * HD + d;
    out[oidx] = (acc / l_sum) * sigmoid_f(gate[oidx]);
}

// Native RDNA3 & RDNA4 FP16 WMMA QSA Prefill FlashAttention-2!
// Processes 4 QSA pools = 16 KV tokens at a time against all 8 Q heads using v_wmma_f32_16x16x16_f16!
// Works identically for BOTH dense (pos < 2048) AND sparse QSA (pos >= 2048 up to 128K)!
// Grid: (n_kv_local, batch), Block: 128 (4 waves; each wave owns 64 of the 256 head_dim!)
__global__ void k_flash_prefill_gqa_qsa_wmma(const float * __restrict__ q,
                                             const float * __restrict__ gate,
                                             const __half * __restrict__ k_cache,
                                             const __half * __restrict__ v_cache,
                                             const int32_t * __restrict__ sel_blocks,
                                             float * __restrict__ out,
                                             int32_t n_head_local,
                                             int32_t n_kv_local,
                                             const StepParams * __restrict__ d_params) {
    constexpr int   HD    = 256;
    constexpr float SCALE = 0.0625f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int   TOP_P = ModelConfig::kIndexerTopPools;

    // +8 halfs (16 B) padding eliminates 16-way LDS bank conflicts on stride-256 accesses!
    __shared__ _Float16 s_q[16][HD + 8];  // 8.25 KiB
    __shared__ _Float16 s_k[16][HD + 8];  // 8.25 KiB
    __shared__ _Float16 s_v[16][HD + 8];  // 8.25 KiB
    __shared__ float    s_sc[4][8][16];   // 2 KiB
    __shared__ _Float16 s_p[16][16];      // 512 B
    __shared__ float    s_m[8];
    __shared__ float    s_l[8];
    __shared__ float    s_eo[8];

    const int kv_h = blockIdx.x;
    const int bt   = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid / kWaveSize; // 0..3 (owns d = wid*64 .. wid*64 + 63)
    const int lane = tid % kWaveSize; // 0..31
    const int r    = lane & 15;
    const int kh   = lane >> 4;

    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv_local) * HD;

    // 1. Load 8 Q heads (scaled by 0.0625) into s_q[0..7][0..255] and zero s_q[8..15]
    const float * q_base = q + static_cast<size_t>(bt) * q_stride + kv_h * 8 * HD;
    for (int idx = tid; idx < 8 * HD; idx += 128) {
        s_q[idx >> 8][idx & 255] = static_cast<_Float16>(q_base[idx] * SCALE);
    }
    for (int idx = tid; idx < 8 * HD; idx += 128) {
        s_q[8 + (idx >> 8)][idx & 255] = static_cast<_Float16>(0.0f);
    }
    if (tid < 8) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // 4 WMMA accumulators per wave (64 output dims = 4 x 16 dims, cols 0..7 = 8 Q heads)
    f32x8_t o_acc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[c] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int d_wave = wid * 64;

    // Process 16 KV tokens (4 QSA pools) in one shot using FP16 WMMA!
    auto process_tile16 = [&](int t_ids[4], int n_valid) {
        // Cooperative load of 16 KV tokens (4096 halfs = 128 threads x 32 halfs = 4 x uint4 per thread!)
        for (int m = 0; m < 4; ++m) {
            const int kv = (tid >> 5) + m * 4; // 0..15
            const int d8 = (tid & 31) * 8;     // 0..248
            if (kv < n_valid) {
                const int tok = t_ids[kv >> 2] + (kv & 3);
                const size_t off = static_cast<size_t>(tok) * kv_stride + kv_h * HD + d8;
                *reinterpret_cast<uint4 *>(&s_k[kv][d8]) = *reinterpret_cast<const uint4 *>(k_cache + off);
                *reinterpret_cast<uint4 *>(&s_v[kv][d8]) = *reinterpret_cast<const uint4 *>(v_cache + off);
            } else {
                *reinterpret_cast<uint4 *>(&s_k[kv][d8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&s_v[kv][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // A = K_tile[16 kv x 16 d], B = Q_h[16 heads x 16 d] -> D[row = kv, col = head]
        f32x8_t sc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int d0 = d_wave + di * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const f16x8_t ka = *reinterpret_cast<const f16x8_t *>(&s_k[r][d0 + kh * 8]);
            const f16x8_t qb = *reinterpret_cast<const f16x8_t *>(&s_q[r][d0 + kh * 8]);
#else
            const f16x16_t ka = *reinterpret_cast<const f16x16_t *>(&s_k[r][d0]);
            const f16x16_t qb = *reinterpret_cast<const f16x16_t *>(&s_q[r][d0]);
#endif
            sc = wmma_f16_16x16x16(ka, qb, sc);
        }
        if (r < 8) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_sc[wid][r][wmma_row(lane, l)] = sc[l];
            }
        }
        __syncthreads();

        // Online softmax across 8 Q heads x 16 KV tokens (128 threads = 1 thread per (h, kv)!)
        {
            const int h  = tid >> 4; // 0..7
            const int kv = tid & 15; // 0..15
            const float val = (kv < n_valid)
                ? (s_sc[0][h][kv] + s_sc[1][h][kv] + s_sc[2][h][kv] + s_sc[3][h][kv])
                : -1e30f;

            // 16-lane sub-warp max reduction for head h
            float mx = val;
            mx = fmaxf(mx, __shfl_xor(mx, 8, kWaveSize));
            mx = fmaxf(mx, __shfl_xor(mx, 4, kWaveSize));
            mx = fmaxf(mx, __shfl_xor(mx, 2, kWaveSize));
            mx = fmaxf(mx, __shfl_xor(mx, 1, kWaveSize));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            const float eo    = exp2f((m_old - m_new) * LOG2E);
            const float p_w   = (kv < n_valid) ? exp2f((val - m_new) * LOG2E) : 0.0f;

            float ls = p_w;
            ls += __shfl_xor(ls, 8, kWaveSize);
            ls += __shfl_xor(ls, 4, kWaveSize);
            ls += __shfl_xor(ls, 2, kWaveSize);
            ls += __shfl_xor(ls, 1, kWaveSize);

            s_p[h][kv]     = static_cast<_Float16>(p_w);
            s_p[8 + h][kv] = static_cast<_Float16>(0.0f);
            if (kv == 0) {
                s_eo[h] = eo;
                s_l[h]  = s_l[h] * eo + ls;
                s_m[h]  = m_new;
            }
        }
        __syncthreads();

        // Rescale o_acc by eo[head] and accumulate O += V_tile^T @ P^T via FP16 WMMA!
        const float eo_h = (r < 8) ? s_eo[r] : 1.0f;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const f16x8_t pb = *reinterpret_cast<const f16x8_t *>(&s_p[r][kh * 8]);
#else
        const f16x16_t pb = *reinterpret_cast<const f16x16_t *>(&s_p[r][0]);
#endif
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int d_col = d_wave + di * 16 + r;
#pragma unroll
            for (int l = 0; l < 8; ++l) o_acc[di][l] *= eo_h;
#if defined(__gfx1200__) || defined(__gfx1201__)
            f16x8_t va;
#pragma unroll
            for (int k = 0; k < 8; ++k) va[k] = s_v[kh * 8 + k][d_col];
#else
            f16x16_t va;
#pragma unroll
            for (int k = 0; k < 16; ++k) va[k] = s_v[k][d_col];
#endif
            o_acc[di] = wmma_f16_16x16x16(va, pb, o_acc[di]);
        }
        __syncthreads();
    };

    const int p = d_params->pos_start + bt;
    const int n_vis_pool = (p + 1) >> 2;
    if (n_vis_pool <= TOP_P) {
        for (int bi = 0; bi < n_vis_pool; bi += 4) {
            int t_ids[4] = { (bi + 0) << 2, (bi + 1) << 2, (bi + 2) << 2, (bi + 3) << 2 };
            const int np = min(4, n_vis_pool - bi);
            process_tile16(t_ids, np * 4);
        }
    } else {
        const int32_t * sel_bt = sel_blocks + static_cast<size_t>(bt) * TOP_P;
        for (int bi = 0; bi < TOP_P; bi += 4) {
            int t_ids[4] = { sel_bt[bi + 0] << 2, sel_bt[bi + 1] << 2, sel_bt[bi + 2] << 2, sel_bt[bi + 3] << 2 };
            process_tile16(t_ids, 16);
        }
    }
    // Tail 0..3 incomplete pool tokens (at most 3 tokens)
    const int tail_start = n_vis_pool << 2;
    if (tail_start <= p) {
        int t_ids[4] = { tail_start, tail_start, tail_start, tail_start };
        process_tile16(t_ids, p - tail_start + 1);
    }

    // Write final normalized + sigmoid-gated output [8 Q heads x 256 HD]
    if (r < 8) {
        const int h = kv_h * 8 + r;
        const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        const float * gp = gate + static_cast<size_t>(bt) * q_stride + h * HD;
        float       * op = out  + static_cast<size_t>(bt) * q_stride + h * HD;
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int d0 = d_wave + di * 16;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int d = d0 + wmma_row(lane, l);
                op[d] = (o_acc[di][l] * inv_l) * sigmoid_f(gp[d]);
            }
        }
    }
}

__global__ void k_flash_prefill_gqa_qsa_gated(const float * __restrict__ q,
                                              const float * __restrict__ gate,
                                              const __half * __restrict__ k_cache,
                                              const __half * __restrict__ v_cache,
                                              const int32_t * __restrict__ sel_blocks,
                                              float * __restrict__ out,
                                              int32_t n_head_local,
                                              int32_t n_kv_local,
                                              const StepParams * __restrict__ d_params) {
    constexpr int   HD      = 256;
    constexpr float SCALE   = 0.0625f;
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr int   TOP_P   = ModelConfig::kIndexerTopPools;

    __shared__ __half s_k[4][HD];
    __shared__ __half s_v[4][HD];

    const int kv_h = blockIdx.x;
    const int bt   = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid / kWaveSize; // 0..7 (8 Q heads sharing 1 KV head)
    const int lane = tid % kWaveSize; // 0..31
    const int d0   = lane * 8;
    const int h    = kv_h * 8 + wid;

    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv_local) * HD;
    const float * qp = q + static_cast<size_t>(bt) * q_stride + h * HD + d0;
    const float4 q0 = *reinterpret_cast<const float4 *>(qp);
    const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
    const float qr[8] = { q0.x*SCALE, q0.y*SCALE, q0.z*SCALE, q0.w*SCALE, q1.x*SCALE, q1.y*SCALE, q1.z*SCALE, q1.w*SCALE };
    float acc[8] = { 0,0,0,0,0,0,0,0 }, m_t = -1e30f, l_t = 0.0f;

    const int ld_tok = tid >> 6;        // 0..3
    const int ld_d4  = (tid & 63) << 2; // 0, 4, ..., 252

    auto attend_pool4 = [&](int t0) {
        const size_t src_off = static_cast<size_t>(t0 + ld_tok) * kv_stride + kv_h * HD + ld_d4;
        *reinterpret_cast<uint2 *>(&s_k[ld_tok][ld_d4]) = *reinterpret_cast<const uint2 *>(k_cache + src_off);
        *reinterpret_cast<uint2 *>(&s_v[ld_tok][ld_d4]) = *reinterpret_cast<const uint2 *>(v_cache + src_off);
        __syncthreads();

        float sc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 kv = *reinterpret_cast<const uint4 *>(&s_k[k][d0]);
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.w));
            float dot = qr[0]*k0.x + qr[1]*k0.y + qr[2]*k1.x + qr[3]*k1.y
                      + qr[4]*k2.x + qr[5]*k2.y + qr[6]*k3.x + qr[7]*k3.y;
            sc[k] = warp_reduce_sum(dot);
        }
        const float m_blk = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        const float m_new = fmaxf(m_t, m_blk);
        const float eo    = exp2f((m_t - m_new) * LOG2E);
        const float w0    = exp2f((sc[0] - m_new) * LOG2E);
        const float w1    = exp2f((sc[1] - m_new) * LOG2E);
        const float w2    = exp2f((sc[2] - m_new) * LOG2E);
        const float w3    = exp2f((sc[3] - m_new) * LOG2E);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= eo;
        const float ws[4] = { w0, w1, w2, w3 };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 vv = *reinterpret_cast<const uint4 *>(&s_v[k][d0]);
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.w));
            const float wk = ws[k];
            acc[0] = fmaf(wk, v0.x, acc[0]); acc[1] = fmaf(wk, v0.y, acc[1]);
            acc[2] = fmaf(wk, v1.x, acc[2]); acc[3] = fmaf(wk, v1.y, acc[3]);
            acc[4] = fmaf(wk, v2.x, acc[4]); acc[5] = fmaf(wk, v2.y, acc[5]);
            acc[6] = fmaf(wk, v3.x, acc[6]); acc[7] = fmaf(wk, v3.y, acc[7]);
        }
        l_t = l_t * eo + (w0 + w1 + w2 + w3);
        m_t = m_new;
        __syncthreads();
    };

    auto attend_single = [&](int t) {
        const uint4 kv = *reinterpret_cast<const uint4 *>(k_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.w));
        const uint4 vv = *reinterpret_cast<const uint4 *>(v_cache + static_cast<size_t>(t) * kv_stride + kv_h * HD + d0);
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.w));
        float dot = qr[0]*k0.x + qr[1]*k0.y + qr[2]*k1.x + qr[3]*k1.y
                  + qr[4]*k2.x + qr[5]*k2.y + qr[6]*k3.x + qr[7]*k3.y;
        const float score = warp_reduce_sum(dot);
        const float m_new = fmaxf(m_t, score);
        const float eo = exp2f((m_t - m_new) * LOG2E), ec = exp2f((score - m_new) * LOG2E);
        acc[0]=acc[0]*eo+ec*v0.x; acc[1]=acc[1]*eo+ec*v0.y; acc[2]=acc[2]*eo+ec*v1.x; acc[3]=acc[3]*eo+ec*v1.y;
        acc[4]=acc[4]*eo+ec*v2.x; acc[5]=acc[5]*eo+ec*v2.y; acc[6]=acc[6]*eo+ec*v3.x; acc[7]=acc[7]*eo+ec*v3.y;
        l_t = l_t * eo + ec; m_t = m_new;
    };

    const int p = d_params->pos_start + bt;
    const int n_vis_pool = (p + 1) >> 2;
    if (n_vis_pool <= TOP_P) {
        for (int bi = 0; bi < n_vis_pool; ++bi) attend_pool4(bi << 2);
        for (int t = (n_vis_pool << 2); t <= p; ++t) attend_single(t);
    } else {
        const int32_t * sel_bt = sel_blocks + static_cast<size_t>(bt) * TOP_P;
        for (int bi = 0; bi < TOP_P; ++bi) attend_pool4(sel_bt[bi] << 2);
        for (int t = (n_vis_pool << 2); t <= p; ++t) attend_single(t);
    }

    const float inv_l = (l_t > 0.0f) ? (1.0f / l_t) : 0.0f;
    const float * gp = gate + static_cast<size_t>(bt) * q_stride + h * HD + d0;
    const float4 g0 = *reinterpret_cast<const float4 *>(gp);
    const float4 g1 = *reinterpret_cast<const float4 *>(gp + 4);
    float * op = out + static_cast<size_t>(bt) * q_stride + h * HD + d0;
    *reinterpret_cast<float4 *>(op)     = make_float4(acc[0]*inv_l*sigmoid_f(g0.x), acc[1]*inv_l*sigmoid_f(g0.y), acc[2]*inv_l*sigmoid_f(g0.z), acc[3]*inv_l*sigmoid_f(g0.w));
    *reinterpret_cast<float4 *>(op + 4) = make_float4(acc[4]*inv_l*sigmoid_f(g1.x), acc[5]*inv_l*sigmoid_f(g1.y), acc[6]*inv_l*sigmoid_f(g1.z), acc[7]*inv_l*sigmoid_f(g1.w));
}

// ============================================================================
// 8. FIXED MTP blk.40 Input Prep: ONE 8192-dim RMSNorm on h_res_hc!
//    Grid: (batch), Block: 256
// ============================================================================
__global__ void k_mtp_eh_prep_q8_1(const float * __restrict__ tok_embd,
                                   const float * __restrict__ h_res_hc,
                                   const float * __restrict__ enorm_w,
                                   const float * __restrict__ hnorm_w,
                                   block_q8_1 * __restrict__ eh_q8_1,
                                   int32_t n_embd, int32_t hc, float eps) {
    __shared__ float s_red[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const int32_t hc_dim = n_embd * hc; // 8192
    const float * e_src  = tok_embd + static_cast<size_t>(t) * n_embd;
    const float * h_src  = h_res_hc + static_cast<size_t>(t) * hc_dim;

    // 1. RMS of e [2048]
    float se = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) { float v = e_src[i]; se += v * v; }
    se = warp_reduce_sum(se);
    if (lid == 0) s_red[wid] = se;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_e = s_red[0];

    // 2. ONE RMS over the ENTIRE 8192-dim trunk residual h (matching qwen4exp.cpp:642!)
    float sh = 0.0f;
    for (int i = tid; i < hc_dim; i += blockDim.x) { float v = h_src[i]; sh += v * v; }
    sh = warp_reduce_sum(sh);
    if (lid == 0) s_red[wid] = sh;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lid < 8) ? s_red[lid] : 0.0f);
        if (lid == 0) s_red[0] = rsqrtf(s / static_cast<float>(hc_dim) + eps);
    }
    __syncthreads();
    const float inv_h = s_red[0];

    const int n_qblk = n_embd / QK8_0; // 64
    for (int c = 0; c < hc; ++c) {
        block_q8_1 * dst = eh_q8_1 + (static_cast<size_t>(t) * hc + c) * (2 * n_qblk);
        const float * hc_src = h_src + static_cast<size_t>(c) * n_embd;
        const float * hw     = hnorm_w + static_cast<size_t>(c) * n_embd;
        for (int qb = wid; qb < n_qblk; qb += 8) {
            const int idx = qb * QK8_0 + lid;
            // First half: e_norm
            {
                const float v    = e_src[idx] * inv_e * enorm_w[idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float d    = amax / 127.0f;
                const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   q    = __float2int_rn(v * invd);
                const float sum  = warp_reduce_sum(static_cast<float>(q));
                dst[qb].qs[lid]  = static_cast<int8_t>(q);
                if (lid == 0) { dst[qb].d = d; dst[qb].s = d * sum; }
            }
            // Second half: h_norm[c] using GLOBAL inv_h!
            {
                const float v    = hc_src[idx] * inv_h * hw[idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float d    = amax / 127.0f;
                const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   q    = __float2int_rn(v * invd);
                const float sum  = warp_reduce_sum(static_cast<float>(q));
                dst[n_qblk + qb].qs[lid] = static_cast<int8_t>(q);
                if (lid == 0) { dst[n_qblk + qb].d = d; dst[n_qblk + qb].s = d * sum; }
            }
        }
    }
}

// ============================================================================
// 9. GPU Vocab-Shard Argmax + Top-K Filter
//    The *_ref kernels are the original single-block scalar scans, kept only as the reference for
//    --test-wtile. The tiled k_argmax_f32 / k_topk_filter_f32 below them replace them.
// ============================================================================
__global__ void k_argmax_f32_ref(const float * __restrict__ logits,
                                 ArgmaxResult * __restrict__ out,
                                 int32_t vocab_local,
                                 int32_t vocab_offset) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const float * lt = logits + static_cast<size_t>(t) * vocab_local;
    float   bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        float v = lt[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) {
        float   ov = __shfl_xor(bv, off, kWaveSize);
        int32_t oi = __shfl_xor(bi, off, kWaveSize);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lid == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lid < 8) ? s_val[lid] : -1e30f;
        int32_t wi = (lid < 8) ? s_idx[lid] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor(wv, off, kWaveSize);
            int32_t oi = __shfl_xor(wi, off, kWaveSize);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lid == 0) out[t] = { wv, wi + vocab_offset };
    }
}

__global__ void k_topk_filter_f32_ref(const float * __restrict__ logits,
                                      TopKResult * __restrict__ out,
                                      int32_t vocab_local,
                                      int32_t vocab_offset) {
    __shared__ float    s_max[8];
    __shared__ uint32_t s_cnt;
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const float * lt = logits + static_cast<size_t>(t) * vocab_local;
    float mx = -1e30f;
    for (int i = tid; i < vocab_local; i += blockDim.x) mx = fmaxf(mx, lt[i]);
    mx = warp_reduce_max(mx);
    if (lid == 0) s_max[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = warp_reduce_max((lid < 8) ? s_max[lid] : -1e30f);
        if (lid == 0) { s_max[0] = m; s_cnt = 0; }
    }
    __syncthreads();

    const float gmax = s_max[0];
    float thresh     = gmax - 10.0f;
    TopKResult & res = out[t];
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        float v = lt[i];
        if (v >= thresh) {
            uint32_t slot = atomicAdd(&s_cnt, 1u);
            if (slot < static_cast<uint32_t>(kMaxTopKCands)) {
                res.items[slot] = { v, i + vocab_offset };
            }
        }
    }
    __syncthreads();

    // If > 256 items passed (e.g. secondary vocab shard with flatter tail), binary-search
    // a tighter threshold so we ALWAYS return exact top 32..256 with ZERO D2H fallback!
    if (s_cnt > static_cast<uint32_t>(kMaxTopKCands)) {
        float lo = thresh;
        float hi = gmax;
        for (int iter = 0; iter < 10; ++iter) {
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            const float mid = 0.5f * (lo + hi);
            uint32_t lcnt = 0;
            for (int i = tid; i < vocab_local; i += blockDim.x) {
                if (lt[i] >= mid) ++lcnt;
            }
            lcnt = static_cast<uint32_t>(warp_reduce_sum(static_cast<float>(lcnt)));
            if (lid == 0 && lcnt > 0) atomicAdd(&s_cnt, lcnt);
            __syncthreads();
            const uint32_t c = s_cnt;
            if (c <= static_cast<uint32_t>(kMaxTopKCands) && c >= 32u) {
                lo = mid;
                hi = mid;
                break;
            }
            if (c > static_cast<uint32_t>(kMaxTopKCands)) lo = mid;
            else                                          hi = mid;
        }
        thresh = hi;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int i = tid; i < vocab_local; i += blockDim.x) {
            float v = lt[i];
            if (v >= thresh) {
                uint32_t slot = atomicAdd(&s_cnt, 1u);
                if (slot < static_cast<uint32_t>(kMaxTopKCands)) {
                    res.items[slot] = { v, i + vocab_offset };
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        res.count = (s_cnt <= static_cast<uint32_t>(kMaxTopKCands)) ? static_cast<int32_t>(s_cnt) : -1;
    }
}

// One block per tile of the row and per pass. The original kernels scanned a whole row from a
// single 256-thread block with one scalar load in flight per thread, which is latency-bound
// (~150 us per kernel for the 159k-row shard); those are the *_ref kernels above, kept as the
// reference for --test-wtile.
constexpr int kLmTileFloat4 = 512;   // logits per block and pass: 4 * kLmTileFloat4

// Pass 1: argmax of the row, ties go to the lowest index. Every block reduces its tile; the last
// block to arrive merges the per-tile winners, publishes the row maximum for pass 2 and resets
// the arrival counter.
__global__ void __launch_bounds__(256)
k_argmax_f32(const float * __restrict__ logits,
             ArgmaxResult * __restrict__ out,
             LmReduceScratch * __restrict__ scratch,
             int32_t vocab_local,
             int32_t vocab_offset) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const int     i0 = blockIdx.x * (4 * kLmTileFloat4);
    const int     i1 = min(vocab_local, i0 + 4 * kLmTileFloat4);
    const float * lt = logits + static_cast<size_t>(t) * vocab_local;

    float   bv = -1e30f;
    int32_t bi = vocab_local;
    if ((reinterpret_cast<uintptr_t>(lt) & 15u) == 0) {
        // i0 is a multiple of 4, so the float4 groups of this tile start at i0 / 4.
        const int j1 = i1 >> 2;
#pragma unroll
        for (int u = 0; u < kLmTileFloat4 / 256; ++u) {
            const int j = (i0 >> 2) + u * 256 + tid;
            if (j < j1) {
                const float4 v = *reinterpret_cast<const float4 *>(lt + j * 4);
                const int i = j * 4;
                float   m  = v.x;
                int32_t mi = i;
                if (v.y > m) { m = v.y; mi = i + 1; }
                if (v.z > m) { m = v.z; mi = i + 2; }
                if (v.w > m) { m = v.w; mi = i + 3; }
                if (m > bv || (m == bv && mi < bi)) { bv = m; bi = mi; }
            }
        }
        for (int i = (j1 << 2) + tid; i < i1; i += 256) {   // row length not a multiple of 4
            const float v = lt[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    } else {
        for (int i = i0 + tid; i < i1; i += 256) {          // row is not 16-byte aligned
            const float v = lt[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) {
        float   ov = __shfl_xor(bv, off, kWaveSize);
        int32_t oi = __shfl_xor(bi, off, kWaveSize);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lid == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lid < 8) ? s_val[lid] : -1e30f;
        int32_t wi = (lid < 8) ? s_idx[lid] : vocab_local;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor(wv, off, kWaveSize);
            int32_t oi = __shfl_xor(wi, off, kWaveSize);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lid == 0) { s_val[0] = wv; s_idx[0] = wi; }
    }
    __syncthreads();

    if (tid == 0) {
        LmReduceScratch & sc = scratch[t];
        sc.parts[blockIdx.x] = { s_val[0], s_idx[0] };
        __threadfence();
        const int arrived = __hip_atomic_fetch_add(&sc.am_arrived, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == static_cast<int>(gridDim.x) - 1) {
            float   wv = -1e30f;
            int32_t wi = vocab_local;
            for (int k = 0; k < static_cast<int>(gridDim.x); ++k) {
                const ArgmaxResult & c = sc.parts[k];
                if (c.val > wv || (c.val == wv && c.idx < wi)) { wv = c.val; wi = c.idx; }
            }
            if (wi >= vocab_local) wi = 0;
            out[t]  = { wv, wi + vocab_offset };
            sc.gmax = wv;
            __hip_atomic_store(&sc.am_arrived, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Pass 2: every logit within 10 of the row maximum is a sampling candidate (the rule of the
// reference kernel, so the candidate set is identical; the order of the items is unspecified in
// both). Blocks append through a global counter and stop using it once the list is full. The last
// block to arrive finalises the count; when more than kMaxTopKCands candidates passed it bisects a
// tighter threshold over the whole row, exactly as the reference does.
constexpr int kLmUnroll = 8;   // float4 loads kept in flight per thread by the whole-row fallback

__global__ void __launch_bounds__(256)
k_topk_filter_f32(const float * __restrict__ logits,
                  TopKResult * __restrict__ out,
                  LmReduceScratch * __restrict__ scratch,
                  int32_t vocab_local,
                  int32_t vocab_offset) {
    __shared__ int volatile s_over;   // the candidate list is full
    __shared__ uint32_t     s_cnt;
    __shared__ int          s_last;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid / kWaveSize;
    const int lid = tid % kWaveSize;

    const int     i0 = blockIdx.x * (4 * kLmTileFloat4);
    const int     i1 = min(vocab_local, i0 + 4 * kLmTileFloat4);
    const float * lt = logits + static_cast<size_t>(t) * vocab_local;
    LmReduceScratch & sc = scratch[t];
    TopKResult &     res = out[t];

    const float gmax   = sc.gmax;
    float       thresh = gmax - 10.0f;
    if (tid == 0) { s_over = 0; s_last = 0; }
    __syncthreads();

    const bool row_aligned = (reinterpret_cast<uintptr_t>(lt) & 15u) == 0;

    // Visit every logit in [a0, a1): float4 loads with kLmUnroll in flight per thread when the row
    // is 16-byte aligned (a0 is a multiple of 4), scalar loads otherwise. A plain strided scalar
    // loop keeps one load in flight per thread and is latency-bound.
    auto for_range = [&](int a0, int a1, auto && fn) {
        if (row_aligned) {
            const int j1 = a1 >> 2;
            for (int jb = (a0 >> 2) + tid; jb < j1; jb += 256 * kLmUnroll) {
                float4 v[kLmUnroll];
#pragma unroll
                for (int u = 0; u < kLmUnroll; ++u) {
                    const int j = jb + u * 256;
                    v[u] = (j < j1) ? *reinterpret_cast<const float4 *>(lt + j * 4)
                                    : make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
                }
#pragma unroll
                for (int u = 0; u < kLmUnroll; ++u) {
                    const int j = jb + u * 256;
                    if (j < j1) {
                        const int i = j * 4;
                        fn(v[u].x, i);
                        fn(v[u].y, i + 1);
                        fn(v[u].z, i + 2);
                        fn(v[u].w, i + 3);
                    }
                }
            }
            for (int i = (j1 << 2) + tid; i < a1; i += 256) fn(lt[i], i);
        } else {
            for (int i = a0 + tid; i < a1; i += 256) fn(lt[i], i);
        }
    };

    for_range(i0, i1, [&](float v, int i) {
        if (v >= thresh) {
            if (s_over == 0) {
                const uint32_t slot = atomicAdd(&sc.tk_count, 1u);
                if (slot < static_cast<uint32_t>(kMaxTopKCands)) {
                    res.items[slot] = { v, i + vocab_offset };
                } else {
                    s_over = 1;   // a full list only has to be detected, not counted
                }
            }
        }
    });

    // Every thread reaches all the barriers below (there is no early return above).
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int arrived = __hip_atomic_fetch_add(&sc.tk_arrived, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == static_cast<int>(gridDim.x) - 1) s_last = 1;
    }
    __syncthreads();

    if (s_last) {
        uint32_t total = sc.tk_count;
        if (total > static_cast<uint32_t>(kMaxTopKCands)) {
            // More than kMaxTopKCands candidates (a flat tail): bisect a tighter threshold so the
            // result is 32..256 exact candidates, with no D2H fallback.
            float lo = thresh;
            float hi = gmax;
            for (int iter = 0; iter < 10; ++iter) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (lo + hi);
                uint32_t lcnt = 0;
                for_range(0, vocab_local, [&](float v, int) { lcnt += (v >= mid) ? 1u : 0u; });
                lcnt = static_cast<uint32_t>(warp_reduce_sum(static_cast<float>(lcnt)));
                if (lid == 0 && lcnt > 0) atomicAdd(&s_cnt, lcnt);
                __syncthreads();
                const uint32_t c = s_cnt;
                if (c <= static_cast<uint32_t>(kMaxTopKCands) && c >= 32u) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if (c > static_cast<uint32_t>(kMaxTopKCands)) lo = mid; else hi = mid;
            }
            thresh = hi;
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            for_range(0, vocab_local, [&](float v, int i) {
                if (v >= thresh) {
                    const uint32_t slot = atomicAdd(&s_cnt, 1u);
                    if (slot < static_cast<uint32_t>(kMaxTopKCands)) res.items[slot] = { v, i + vocab_offset };
                }
            });
            __syncthreads();
            total = s_cnt;
        }
        if (tid == 0) {
            res.count = (total <= static_cast<uint32_t>(kMaxTopKCands)) ? static_cast<int32_t>(total) : -1;
            __hip_atomic_store(&sc.tk_arrived, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sc.tk_count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Device memory for the self-test: everything allocated through it is freed on destruction.
struct DevMem {
    std::vector<void *> bufs;
    ~DevMem() {
        for (void * p : bufs) (void)hipFree(p);
    }
};

template <typename T>
T * dev_alloc(DevMem & m, size_t count) {
    void * p = nullptr;
    HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
    m.bufs.push_back(p);
    return static_cast<T *>(p);
}

} // namespace

// ============================================================================
// Launch Wrappers
// ============================================================================
void launch_embed_lookup(const void * embd_weight, GgmlType embd_type, const int32_t * d_tokens, const StepParams * d_params,
                         int32_t hidden_size, float * out_embd, float * out_res_hc,
                         int32_t batch, hipStream_t stream) {
    if (embd_type == GgmlType::Q8_0) {
        hipLaunchKernelGGL(k_embed_lookup_q8_0, dim3(hidden_size / QK8_0, batch), dim3(32), 0, stream,
                           static_cast<const block_q8_0 *>(embd_weight), d_tokens, d_params,
                           hidden_size, out_embd, out_res_hc);
    } else if (embd_type == GgmlType::Q4_0) {
        hipLaunchKernelGGL(k_embed_lookup_q4_0, dim3(hidden_size / QK4_0, batch), dim3(32), 0, stream,
                           static_cast<const block_q4_0 *>(embd_weight), d_tokens, d_params,
                           hidden_size, out_embd, out_res_hc);
    } else if (embd_type == GgmlType::Q4_K) {
        hipLaunchKernelGGL(k_embed_lookup_q4_K, dim3(hidden_size / QK_K, batch), dim3(32), 0, stream,
                           static_cast<const block_q4_K *>(embd_weight), d_tokens, d_params,
                           hidden_size, out_embd, out_res_hc);
    } else if (embd_type == GgmlType::BF16) {
        hipLaunchKernelGGL(k_embed_lookup_bf16, dim3((hidden_size + 255) / 256, batch), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(embd_weight), d_tokens, d_params,
                           hidden_size, out_embd, out_res_hc);
    } else {
        hipLaunchKernelGGL(k_embed_lookup_q6_K, dim3(hidden_size / QK_K, batch), dim3(32), 0, stream,
                           static_cast<const block_q6_K *>(embd_weight), d_tokens, d_params,
                           hidden_size, out_embd, out_res_hc);
    }
}

void launch_bcast_send_f16(const float * src_f32, __half * mapped_f16, uint32_t * flag,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems, hipStream_t stream) {
    if (n_elems <= 4 * ModelConfig::kHiddenSize) {
        hipLaunchKernelGGL(k_bcast_send_f16, dim3(1), dim3(512), 0, stream,
                           src_f32, mapped_f16, flag, d_params, seq_off, n_elems);
    } else {
        const int32_t n4 = n_elems >> 2;
        hipLaunchKernelGGL(k_bcast_send_f16_grid, dim3((n4 + 255) / 256), dim3(256), 0, stream,
                           src_f32, mapped_f16, d_params, seq_off, n4);
        hipLaunchKernelGGL(k_bcast_signal, dim3(1), dim3(1), 0, stream, flag, d_params, seq_off);
    }
}

void launch_bcast_recv_to_hc_f16(float * dst_res_hc, float * dst_embd, const __half * mapped_f16,
                                 const uint32_t * flag, const StepParams * d_params, uint32_t seq_off,
                                 int32_t n_embd, int32_t batch, hipStream_t stream) {
    if (batch <= 4) {
        hipLaunchKernelGGL(k_bcast_recv_to_hc_f16, dim3(1), dim3(512), 0, stream,
                           dst_res_hc, dst_embd, mapped_f16, flag, d_params, seq_off, n_embd, batch);
    } else {
        hipLaunchKernelGGL(k_bcast_wait, dim3(1), dim3(1), 0, stream, flag, d_params, seq_off);
        hipLaunchKernelGGL(k_bcast_recv_to_hc_f16_grid, dim3((n_embd / 4 + 255) / 256, batch), dim3(256), 0, stream,
                           dst_res_hc, dst_embd, mapped_f16, d_params, seq_off, n_embd);
    }
}

void launch_ar_hc_combine_f16(float * res_hc,
                              const __half * local_f16,
                              __half * self_mapped_f16,
                              const __half * peer_mapped_f16,
                              uint32_t * flag_self,
                              const uint32_t * flag_peer,
                              const float * lo_inject,
                              const StepParams * d_params,
                              uint32_t seq_off,
                              int32_t n_embd, int32_t hc, int32_t inj_stride, int32_t inj_offset,
                              float inv_hc, int32_t batch, hipStream_t stream,
                              uint32_t * local_flag,
                              const float * next_hc_norm_w,
                              float * next_hc_xn,
                              void * next_hc_xn_q8,
                              float rms_eps) {
    if (batch <= 4) {
        if (local_flag && next_hc_norm_w && n_embd == ModelConfig::kHiddenSize) {
            hipLaunchKernelGGL(k_ar_hc_combine_f16_4blk, dim3(hc), dim3(256), 0, stream,
                               res_hc, local_f16, self_mapped_f16, peer_mapped_f16, flag_self, flag_peer,
                               local_flag, lo_inject, d_params, seq_off, n_embd, hc, inj_stride, inj_offset,
                               inv_hc, batch, next_hc_norm_w, next_hc_xn, static_cast<block_q8_1 *>(next_hc_xn_q8), rms_eps);
        } else {
            hipLaunchKernelGGL(k_ar_hc_combine_f16_single, dim3(1), dim3(512), 0, stream,
                               res_hc, local_f16, self_mapped_f16, peer_mapped_f16, flag_self, flag_peer,
                               lo_inject, d_params, seq_off, n_embd, hc, inj_stride, inj_offset, inv_hc, batch,
                               next_hc_norm_w, next_hc_xn, static_cast<block_q8_1 *>(next_hc_xn_q8), rms_eps);
        }
    } else {
        const int32_t n_blocks = (batch * n_embd) / 32;
        hipLaunchKernelGGL(k_ar_pack_q8_out, dim3((n_blocks + 3) / 4), dim3(128), 0, stream,
                           local_f16, self_mapped_f16, d_params, seq_off, n_blocks);
        hipLaunchKernelGGL(k_ar_barrier, dim3(1), dim3(1), 0, stream,
                           flag_self, flag_peer, d_params, seq_off);
        hipLaunchKernelGGL(k_ar_unpack_q8_hc_combine, dim3((n_embd / 32 + 3) / 4, batch), dim3(128), 0, stream,
                           res_hc, local_f16, peer_mapped_f16, lo_inject, d_params, seq_off,
                           n_embd, hc, inj_stride, inj_offset, inv_hc, n_blocks);
    }
}

void launch_ar_hc_combine_f16_sdma(float * res_hc,
                                   const __half * local_f16,
                                   uint8_t * local_pack_ring,
                                   __half * self_mapped_f16,
                                   const __half * peer_mapped_f16,
                                   uint32_t * flag_self,
                                   const uint32_t * flag_peer,
                                   const float * lo_inject,
                                   const StepParams * d_params,
                                   uint32_t cur_ar_seq_base,
                                   uint32_t seq_off,
                                   int32_t n_embd, int32_t hc, int32_t inj_stride, int32_t inj_offset,
                                   float inv_hc, int32_t batch,
                                   hipStream_t stream, hipStream_t copy_stream,
                                   hipEvent_t pack_ev, hipEvent_t tx_ev[4],
                                   bool use_q4) {
    constexpr size_t kPackSlotBytes = 2ull * 1024ull * 1024ull; // 2 MiB/slot (> 512*2048*34/32)
    const uint32_t seq      = cur_ar_seq_base + seq_off;
    const uint32_t slot     = seq & 3u;
    const int32_t  n_blocks = (batch * n_embd) / 32;
    const size_t   payload_bytes = static_cast<size_t>(n_blocks) * (use_q4 ? 18 : 34);

    uint8_t * local_slot = local_pack_ring + static_cast<size_t>(slot) * kPackSlotBytes;
    uint8_t * self_slot  = reinterpret_cast<uint8_t *>(self_mapped_f16 + static_cast<size_t>(slot) * kArSlotElems);

    // 1. Ensure prior SDMA Tx from this ring slot has finished before overwriting local_slot.
    HIP_CHECK(hipStreamWaitEvent(stream, tx_ev[slot], 0));

    // 2. Pack Q8 (default) or Q4_0 (--ar-q4) blocks contiguously into local VRAM on compute stream.
    if (use_q4) {
        hipLaunchKernelGGL(k_ar_pack_q4_local, dim3((n_blocks + 3) / 4), dim3(128), 0, stream,
                           local_f16, local_slot, n_blocks);
    } else {
        hipLaunchKernelGGL(k_ar_pack_q8_local, dim3((n_blocks + 3) / 4), dim3(128), 0, stream,
                           local_f16, local_slot, n_blocks);
    }
    HIP_CHECK(hipEventRecord(pack_ev, stream));

    // 3. Push Tx over PCIe via SDMA on copy_stream + signal flag_self, overlapping with Rx!
    HIP_CHECK(hipStreamWaitEvent(copy_stream, pack_ev, 0));
    HIP_CHECK(hipMemcpyAsync(self_slot, local_slot, payload_bytes, hipMemcpyDeviceToHost, copy_stream));
    hipLaunchKernelGGL(k_ar_signal_self, dim3(1), dim3(1), 0, copy_stream,
                       flag_self, d_params, seq_off);
    HIP_CHECK(hipEventRecord(tx_ev[slot], copy_stream));

    // 4. Compute stream immediately waits for peer's flag and runs Rx + hc_combine in full-duplex!
    hipLaunchKernelGGL(k_ar_wait_peer, dim3(1), dim3(1), 0, stream,
                       flag_peer, d_params, seq_off);
    if (use_q4) {
        hipLaunchKernelGGL(k_ar_unpack_q4_hc_combine, dim3((n_embd / 32 + 3) / 4, batch), dim3(128), 0, stream,
                           res_hc, local_f16, peer_mapped_f16, lo_inject, d_params, seq_off,
                           n_embd, hc, inj_stride, inj_offset, inv_hc, n_blocks);
    } else {
        hipLaunchKernelGGL(k_ar_unpack_q8_hc_combine, dim3((n_embd / 32 + 3) / 4, batch), dim3(128), 0, stream,
                           res_hc, local_f16, peer_mapped_f16, lo_inject, d_params, seq_off,
                           n_embd, hc, inj_stride, inj_offset, inv_hc, n_blocks);
    }
}

void launch_hc_grouped_rmsnorm_q8_1(const float * res_hc, const float * w_norm,
                                    float * xn_f32, void * xn_q8_1,
                                    int32_t n_embd, int32_t hc, float eps,
                                    int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_hc_grouped_rmsnorm_q8_1, dim3(hc, batch), dim3(256), 0, stream,
                       res_hc, w_norm, xn_f32, static_cast<block_q8_1 *>(xn_q8_1), n_embd, hc, eps);
}

void launch_hc_lo_silu_q8_1(const float * lo_inject, void * lo_q8_1,
                            int32_t src_stride, int32_t hc_lr, float inv_hc,
                            int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_hc_lo_silu_q8_1, dim3(hc_lr / QK8_0, batch), dim3(32), 0, stream,
                       lo_inject, static_cast<block_q8_1 *>(lo_q8_1), src_stride, hc_lr, inv_hc);
}

void launch_hc_gate_mean_q8_1(const float * xn_f32, const float * gate_f32,
                              float * mixed_f32, void * mixed_q8_1,
                              int32_t n_embd, int32_t hc,
                              int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_hc_gate_mean_q8_1, dim3(n_embd / QK8_0, batch), dim3(32), 0, stream,
                       xn_f32, gate_f32, mixed_f32, static_cast<block_q8_1 *>(mixed_q8_1), n_embd, hc);
}

void launch_ple_gate_norm_fused(const float * ple_kv_out, const float * res_hc,
                                const float * norm_key, const float * norm_query, const float * norm_conv,
                                float * gated_out, float * normed_out,
                                int32_t n_embd, int32_t hc, float eps,
                                int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_ple_gate_norm_fused, dim3(hc, batch), dim3(256), 0, stream,
                       ple_kv_out, res_hc, norm_key, norm_query, norm_conv, gated_out, normed_out, n_embd, hc, eps);
}

void launch_ple_conv1d_silu_add_slots(const float * normed, const __half * conv_w_f16,
                                      float * ple_state_slots, size_t slot_stride_floats,
                                      const float * gated, float * res_hc,
                                      int32_t hc_dim, const StepParams * d_params,
                                      int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_ple_conv1d_silu_add_slots, dim3((hc_dim + 255) / 256), dim3(256), 0, stream,
                       normed, conv_w_f16, ple_state_slots, slot_stride_floats, gated, res_hc, hc_dim, d_params, batch);
}

void launch_moe_router_top8(const float * router_w, const float * cur,
                            float * router_logits,
                            int32_t * top_ids, float * top_weights,
                            int32_t n_embd, int32_t n_experts,
                            int32_t batch, hipStream_t stream,
                            const float * shexp_gate_w,
                            float * shexp_gate_out,
                            int32_t * arrival) {
    if (batch <= 4 && n_experts == 256 && arrival != nullptr) {
        hipLaunchKernelGGL(k_moe_router_gemv_top8_fused, dim3(64, batch), dim3(128), 0, stream,
                           router_w, cur, router_logits, top_ids, top_weights,
                           n_embd, shexp_gate_w, shexp_gate_out, arrival);
        return;
    }
    // Prefill: one block per (4 experts, token tile) with the expert rows held in registers.
    constexpr int kRouterIters = ModelConfig::kHiddenSize / (kWaveSize * 4);
    if (batch > 4 && n_embd == ModelConfig::kHiddenSize) {
        const int32_t tok_per_block = (batch >= 128) ? 32 : 8;
        hipLaunchKernelGGL((k_moe_router_gemv_tiled<kRouterIters>),
                           dim3((n_experts + 3) / 4, (batch + tok_per_block - 1) / tok_per_block),
                           dim3(128), 0, stream,
                           router_w, cur, router_logits, n_embd, n_experts, batch, tok_per_block,
                           shexp_gate_w, shexp_gate_out);
    } else {
        hipLaunchKernelGGL(k_moe_router_gemv, dim3((n_experts + 3) / 4, batch), dim3(128), 0, stream,
                           router_w, cur, router_logits, n_embd, n_experts,
                           shexp_gate_w, shexp_gate_out);
    }
    hipLaunchKernelGGL(k_moe_router_softmax_top8, dim3(batch), dim3(256), 0, stream,
                       router_logits, top_ids, top_weights, n_experts);
}

void launch_shexp_swiglu_q8_1(const float * gate_up, void * out_q8_1,
                              int32_t ffn_dim, int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_shexp_swiglu_q8_1, dim3(ffn_dim / QK8_0, batch), dim3(32), 0, stream,
                       gate_up, static_cast<block_q8_1 *>(out_q8_1), ffn_dim);
}

void launch_shexp_gated_add_f16(__half * moe_partial_f16, const float * shexp_out,
                                const float * cur, const float * shexp_gate_w,
                                int32_t n_embd, int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_shexp_gated_add_f16, dim3(batch), dim3(256), 0, stream,
                       moe_partial_f16, shexp_out, cur, shexp_gate_w, n_embd);
}

void launch_ssm_pre_gdn_slots(const float * qkvz_ba, int32_t total_stride,
                              int32_t conv_dim_local, int32_t ba_offset, int32_t v_local,
                              const float * conv_w, const float * dt_bias, const float * ssm_a,
                              float * conv_state_slots, size_t conv_slot_stride,
                              int32_t * arrival,
                              float * conv_out, float * gate_out, float * beta_out,
                              const StepParams * d_params, int32_t batch, hipStream_t stream) {
    if (batch > 4) {
        const size_t total = (static_cast<size_t>(conv_dim_local) + v_local) * batch;
        hipLaunchKernelGGL(k_ssm_pre_gdn_parallel, dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
                           qkvz_ba, total_stride, conv_dim_local, ba_offset, v_local,
                           conv_w, dt_bias, ssm_a, conv_state_slots, conv_slot_stride,
                           conv_out, gate_out, beta_out, arrival, d_params, batch);
        return;
    }
    hipLaunchKernelGGL(k_ssm_pre_gdn_slots, dim3((conv_dim_local + 255) / 256), dim3(256), 0, stream,
                       qkvz_ba, total_stride, conv_dim_local, ba_offset, v_local,
                       conv_w, dt_bias, ssm_a, conv_state_slots, conv_slot_stride,
                       conv_out, gate_out, beta_out, d_params, batch);
}

void launch_gdn_decode_qwen4_slots(const float * conv_out,
                                   const float * qkvz_ba, int32_t total_stride, int32_t z_offset,
                                   const float * gate, const float * beta,
                                   const float * ssm_norm_w,
                                   float * ssm_state_slots, size_t ssm_slot_stride,
                                   float * out,
                                   int32_t k_local, int32_t v_local,
                                   const StepParams * d_params,
                                   int32_t batch, float eps, hipStream_t stream,
                                   int32_t * gdn_arrival,
                                   const GdnChunkScratch * chunk_scratch) {
    if (batch > 4) {
        hipLaunchKernelGGL(k_gdn_l2norm_qk, dim3(k_local, 2, batch), dim3(128), 0, stream,
                           const_cast<float *>(conv_out), k_local, v_local, eps);
        if (batch >= 16 && chunk_scratch && chunk_scratch->w_f16) {
            const int32_t n_chunks = (batch + 15) / 16;
            hipLaunchKernelGGL(k_gdn_chunk16_prep, dim3(v_local, n_chunks), dim3(128), 0, stream,
                               conv_out, gate, beta,
                               chunk_scratch->w_f16, chunk_scratch->u_f16, chunk_scratch->k_f16,
                               chunk_scratch->q_f16, chunk_scratch->m_f16, chunk_scratch->gc_last,
                               k_local, v_local, batch, n_chunks);
            hipLaunchKernelGGL(k_gdn_chunk16_scan_wmma, dim3(v_local, 8), dim3(128), 0, stream,
                               chunk_scratch->w_f16, chunk_scratch->u_f16, chunk_scratch->k_f16,
                               chunk_scratch->q_f16, chunk_scratch->m_f16, chunk_scratch->gc_last,
                               ssm_state_slots, ssm_slot_stride, out, v_local, d_params, batch, n_chunks);
        } else {
            hipLaunchKernelGGL(k_gdn_prefill_4part, dim3(v_local, 4), dim3(128), 0, stream,
                               conv_out, gate, beta, ssm_state_slots, ssm_slot_stride, out,
                               k_local, v_local, d_params, batch);
        }
        hipLaunchKernelGGL(k_gdn_rmsnorm_gate, dim3(v_local, batch), dim3(128), 0, stream,
                           out, qkvz_ba, ssm_norm_w, total_stride, z_offset, v_local, eps);
        return;
    }
    if (gdn_arrival != nullptr) {
        hipLaunchKernelGGL(k_gdn_decode_4part_slots, dim3(v_local, 4), dim3(128), 0, stream,
                           conv_out, qkvz_ba, total_stride, z_offset, gate, beta, ssm_norm_w,
                           ssm_state_slots, ssm_slot_stride, out, k_local, v_local, d_params,
                           batch, eps, gdn_arrival);
        return;
    }
    hipLaunchKernelGGL(k_gdn_decode_qwen4_slots, dim3(v_local), dim3(256), 0, stream,
                       conv_out, qkvz_ba, total_stride, z_offset, gate, beta, ssm_norm_w,
                       ssm_state_slots, ssm_slot_stride, out, k_local, v_local, d_params, batch, eps);
}

void launch_qsa_idx_prep_fused(const float * idx_qk_out,
                               const float * q_norm_w, const float * k_norm_w,
                               float * q_out,
                               __half * k_raw_ring, __half * k_pool_cache,
                               const StepParams * d_params, float eps,
                               int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_qsa_store_k_and_q_prep_fused, dim3(5, batch), dim3(128), 0, stream,
                       idx_qk_out, q_norm_w, q_out, k_raw_ring, d_params, eps);
    hipLaunchKernelGGL(k_qsa_pool_blocks_fused, dim3(batch), dim3(128), 0, stream,
                       idx_qk_out, k_raw_ring, k_norm_w, k_pool_cache, d_params, eps);
}

void launch_qsa_score_top512(const float * idx_q, const __half * k_pool_cache,
                             float * idx_scores, int32_t * sel_blocks,
                             const StepParams * d_params, int32_t max_pools, int32_t vis_pools,
                             int32_t batch, hipStream_t stream) {
    // Only the pools that exist at this position have to be scored. The original always launched
    // (max_pools / 4) x batch blocks: 4.19M blocks per 512-token prefill chunk at ctx 131072,
    // nearly all of which exited immediately (21 ms per chunk on the 7800 XT).
    const int32_t pools = std::min(max_pools, std::max(vis_pools, 1));
    const int32_t gx    = std::min((pools + 3) / 4, kQsaScoreMaxBlocks);
    hipLaunchKernelGGL(k_qsa_score_blocks, dim3(static_cast<unsigned>(gx), static_cast<unsigned>(batch)), dim3(128), 0, stream,
                       idx_q, k_pool_cache, idx_scores, d_params, max_pools);
    hipLaunchKernelGGL(k_qsa_select_top512, dim3(batch), dim3(1024), 0, stream,
                       idx_scores, sel_blocks, d_params, max_pools);
}

void launch_full_attn_prep_fused(const float * qkv_out,
                                 const float * q_norm_w, const float * k_norm_w,
                                 float * q_out, float * gate_out,
                                 __half * k_cache_layer, __half * v_cache_layer,
                                 int32_t n_head_local, int32_t n_kv_local,
                                 const StepParams * d_params, float eps,
                                 int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_full_attn_prep_fused, dim3(n_head_local + n_kv_local, batch), dim3(256), 0, stream,
                       qkv_out, q_norm_w, k_norm_w, q_out, gate_out, k_cache_layer, v_cache_layer,
                       n_head_local, n_kv_local, d_params, eps);
}

void launch_gqa_attn_qsa_decode_gated(const float * q, const float * gate,
                                      const __half * k_cache_layer, const __half * v_cache_layer,
                                      const int32_t * sel_blocks,
                                      float * split_o, float * split_ml,
                                      float * out,
                                      int32_t n_head_local, int32_t n_kv_local,
                                      const StepParams * d_params,
                                      int32_t batch, hipStream_t stream) {
    const int32_t n_splits = kFlashDecodeSplits;
    switch (batch) {
        case 1:
            hipLaunchKernelGGL((k_flash_decode_gqa_qsa_splitk<1>), dim3(n_kv_local, n_splits), dim3(256), 0, stream,
                               q, k_cache_layer, v_cache_layer, sel_blocks, split_o, split_ml, n_head_local, n_kv_local, n_splits, d_params);
            break;
        case 2:
            hipLaunchKernelGGL((k_flash_decode_gqa_qsa_splitk<2>), dim3(n_kv_local, n_splits), dim3(256), 0, stream,
                               q, k_cache_layer, v_cache_layer, sel_blocks, split_o, split_ml, n_head_local, n_kv_local, n_splits, d_params);
            break;
        case 3:
            hipLaunchKernelGGL((k_flash_decode_gqa_qsa_splitk<3>), dim3(n_kv_local, n_splits), dim3(256), 0, stream,
                               q, k_cache_layer, v_cache_layer, sel_blocks, split_o, split_ml, n_head_local, n_kv_local, n_splits, d_params);
            break;
        default:
            hipLaunchKernelGGL((k_flash_decode_gqa_qsa_splitk<4>), dim3(n_kv_local, n_splits), dim3(256), 0, stream,
                               q, k_cache_layer, v_cache_layer, sel_blocks, split_o, split_ml, n_head_local, n_kv_local, n_splits, d_params);
            break;
    }
    hipLaunchKernelGGL(k_flash_decode_reduce_gated, dim3(n_head_local, batch), dim3(256), 0, stream,
                       split_o, split_ml, gate, out, n_head_local, n_splits);
}

void launch_gqa_attn_qsa_prefill_gated(const float * q, const float * gate,
                                       const __half * k_cache_layer, const __half * v_cache_layer,
                                       const int32_t * sel_blocks,
                                       float * out,
                                       int32_t n_head_local, int32_t n_kv_local,
                                       const StepParams * d_params,
                                       int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_flash_prefill_gqa_qsa_wmma, dim3(n_kv_local, batch), dim3(128), 0, stream,
                       q, gate, k_cache_layer, v_cache_layer, sel_blocks, out, n_head_local, n_kv_local, d_params);
}

void launch_mtp_eh_prep_q8_1(const float * tok_embd, const float * h_res_hc,
                             const float * enorm_w, const float * hnorm_w,
                             void * eh_q8_1,
                             int32_t n_embd, int32_t hc, float eps,
                             int32_t batch, hipStream_t stream) {
    hipLaunchKernelGGL(k_mtp_eh_prep_q8_1, dim3(batch), dim3(256), 0, stream,
                       tok_embd, h_res_hc, enorm_w, hnorm_w, static_cast<block_q8_1 *>(eh_q8_1), n_embd, hc, eps);
}

namespace {

// Grid.x of the two vocab-shard passes: one block per tile of the row.
int32_t lm_tiles(int32_t vocab_local) {
    const int32_t tile  = 4 * kLmTileFloat4;
    const int32_t tiles = std::max<int32_t>(1, (vocab_local + tile - 1) / tile);
    if (tiles > kLmMaxTiles) {
        std::fprintf(stderr, "lm_tiles: vocab_local=%d requires %d tiles (max %d)\n",
                     vocab_local, tiles, kLmMaxTiles);
        std::exit(1);
    }
    return tiles;
}

} // namespace

// `scratch` holds kMaxBatch rows and must be zero-initialised once; the kernels reset their
// counters themselves. launch_argmax_f32 publishes the row maximum that launch_topk_filter_f32
// reads, so the two have to stay in this order on the stream.
void launch_argmax_f32(const float * logits, ArgmaxResult * out, LmReduceScratch * scratch,
                       int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(lm_tiles(vocab_local)), static_cast<unsigned>(batch));
    hipLaunchKernelGGL(k_argmax_f32, grid, dim3(256), 0, stream,
                       logits, out, scratch, vocab_local, vocab_offset);
}

void launch_topk_filter_f32(const float * logits, TopKResult * out, LmReduceScratch * scratch,
                            int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(lm_tiles(vocab_local)), static_cast<unsigned>(batch));
    hipLaunchKernelGGL(k_topk_filter_f32, grid, dim3(256), 0, stream,
                       logits, out, scratch, vocab_local, vocab_offset);
}

// ============================================================================
// GPU equivalence self-test (run by --test-wtile on every device)
// ============================================================================
bool run_v2_ops_self_test(int dev) {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    DevMem mem;

    bool ok = true;
    auto fail = [&](const char * what) {
        std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: %s\n", dev, what);
        ok = false;
    };
    auto upload   = [&](void * dst, const void * src, size_t bytes) { HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream)); };
    auto download = [&](void * dst, const void * src, size_t bytes) { HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)); };
    auto sync     = [&]() { HIP_CHECK(hipStreamSynchronize(stream)); };
    auto same     = [&](const void * a, const void * b, size_t bytes, const char * what) {
        if (std::memcmp(a, b, bytes) != 0) fail(what);
    };

    std::mt19937 rng(20261217);
    auto rand_f = [&](float scale) { return (static_cast<float>(rng() % 4001) - 2000.0f) * (scale / 2000.0f); };
    // Truncated float -> binary16 bits (test data only; magnitudes below the subnormal range become 0).
    auto f16_bits = [](float f) {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
        const int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 112;
        if (e <= 0) return sign;
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | ((x & 0x7FFFFFu) >> 13));
    };

    // 1. Router GEMM: k_moe_router_gemv_tiled (batch > 4) against k_moe_router_gemv.
    {
        constexpr int NE = 2048, NEX = 256;
        for (int batch : { 5, 33, 512 }) {
            std::vector<float> h_w(static_cast<size_t>(NEX) * NE), h_x(static_cast<size_t>(batch) * NE);
            for (auto & v : h_w) v = rand_f(0.05f);
            for (auto & v : h_x) v = rand_f(1.0f);
            const float * d_w   = dev_alloc<float>(mem, h_w.size());
            const float * d_x   = dev_alloc<float>(mem, h_x.size());
            float * d_ref       = dev_alloc<float>(mem, static_cast<size_t>(batch) * NEX);
            float * d_new       = dev_alloc<float>(mem, static_cast<size_t>(batch) * NEX);
            upload(const_cast<float *>(d_w), h_w.data(), h_w.size() * sizeof(float));
            upload(const_cast<float *>(d_x), h_x.data(), h_x.size() * sizeof(float));
            hipLaunchKernelGGL(k_moe_router_gemv, dim3(NEX / 4, batch), dim3(128), 0, stream,
                               d_w, d_x, d_ref, NE, NEX);
            const int tpb = (batch >= 128) ? 32 : 8;
            hipLaunchKernelGGL((k_moe_router_gemv_tiled<NE / (kWaveSize * 4)>),
                               dim3(NEX / 4, (batch + tpb - 1) / tpb), dim3(128), 0, stream,
                               d_w, d_x, d_new, NE, NEX, batch, tpb);
            sync();
            std::vector<float> ref(static_cast<size_t>(batch) * NEX), got(ref.size());
            download(ref.data(), d_ref, ref.size() * sizeof(float));
            download(got.data(), d_new, got.size() * sizeof(float));
            same(ref.data(), got.data(), ref.size() * sizeof(float), "k_moe_router_gemv_tiled is not bit-exact");
        }
        // 1b. Merged router GEMV + softmax + top-8 (batch <= 4) against 2-kernel reference.
        for (int batch : { 1, 3, 4 }) {
            std::vector<float> h_w(static_cast<size_t>(NEX) * NE), h_x(static_cast<size_t>(batch) * NE);
            for (auto & v : h_w) v = rand_f(0.05f);
            for (auto & v : h_x) v = rand_f(1.0f);
            const float * d_w   = dev_alloc<float>(mem, h_w.size());
            const float * d_x   = dev_alloc<float>(mem, h_x.size());
            float * d_l_ref     = dev_alloc<float>(mem, static_cast<size_t>(batch) * NEX);
            float * d_l_new     = dev_alloc<float>(mem, static_cast<size_t>(batch) * NEX);
            int32_t * d_id_ref  = dev_alloc<int32_t>(mem, static_cast<size_t>(batch) * 8);
            int32_t * d_id_new  = dev_alloc<int32_t>(mem, static_cast<size_t>(batch) * 8);
            float * d_wt_ref    = dev_alloc<float>(mem, static_cast<size_t>(batch) * 8);
            float * d_wt_new    = dev_alloc<float>(mem, static_cast<size_t>(batch) * 8);
            int32_t * d_arr     = dev_alloc<int32_t>(mem, 4);
            upload(const_cast<float *>(d_w), h_w.data(), h_w.size() * sizeof(float));
            upload(const_cast<float *>(d_x), h_x.data(), h_x.size() * sizeof(float));
            HIP_CHECK(hipMemsetAsync(d_arr, 0, 4 * sizeof(int32_t), stream));
            hipLaunchKernelGGL(k_moe_router_gemv, dim3(NEX / 4, batch), dim3(128), 0, stream,
                               d_w, d_x, d_l_ref, NE, NEX);
            hipLaunchKernelGGL(k_moe_router_softmax_top8, dim3(batch), dim3(256), 0, stream,
                               d_l_ref, d_id_ref, d_wt_ref, NEX);
            hipLaunchKernelGGL(k_moe_router_gemv_top8_fused, dim3(64, batch), dim3(128), 0, stream,
                               d_w, d_x, d_l_new, d_id_new, d_wt_new, NE, nullptr, nullptr, d_arr);
            sync();
            std::vector<int32_t> id_ref(static_cast<size_t>(batch) * 8), id_new(id_ref.size());
            std::vector<float>   wt_ref(static_cast<size_t>(batch) * 8), wt_new(wt_ref.size());
            std::vector<int32_t> h_arr(4, -1);
            download(id_ref.data(), d_id_ref, id_ref.size() * sizeof(int32_t));
            download(id_new.data(), d_id_new, id_new.size() * sizeof(int32_t));
            download(wt_ref.data(), d_wt_ref, wt_ref.size() * sizeof(float));
            download(wt_new.data(), d_wt_new, wt_new.size() * sizeof(float));
            download(h_arr.data(), d_arr, 4 * sizeof(int32_t));
            same(id_ref.data(), id_new.data(), id_ref.size() * sizeof(int32_t), "k_moe_router_gemv_top8_fused top_ids mismatch");
            for (size_t i = 0; i < wt_ref.size(); ++i) {
                if (std::fabs(wt_ref[i] - wt_new[i]) > 1e-6f) {
                    std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_moe_router_gemv_top8_fused top_weights mismatch (%.7g vs %.7g)\n",
                                 dev, wt_ref[i], wt_new[i]);
                    ok = false;
                    break;
                }
            }
            for (int t = 0; t < batch; ++t) {
                if (h_arr[t] != 0) {
                    std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_moe_router_gemv_top8_fused arrival[%d]=%d\n", dev, t, h_arr[t]);
                    ok = false;
                }
            }
        }
    }

    // 2. SSM conv: the parallel kernel (batch > 4) against the sequential one, slot state included.
    {
        constexpr int CONV = 5120, VL = 20;
        const int    total_stride = CONV + VL * ModelConfig::kSsmStateSize + 2 * VL;
        const size_t slot_stride  = static_cast<size_t>(CONV) * (ModelConfig::kSsmConvKernel - 1);
        for (int batch : { 5, 130, 512 }) {
            std::vector<float> h_q(static_cast<size_t>(batch) * total_stride), h_cw(static_cast<size_t>(CONV) * 4);
            std::vector<float> h_dt(VL), h_a(VL), h_slots(4 * slot_stride);
            for (auto & v : h_q) v = rand_f(1.0f);
            for (auto & v : h_cw) v = rand_f(0.5f);
            for (auto & v : h_dt) v = rand_f(0.2f);
            for (auto & v : h_a) v = 0.25f * static_cast<float>(rng() % 8 + 1);
            for (auto & v : h_slots) v = rand_f(1.0f);

            StepParams sp{};
            sp.pos_start = 4096;
            sp.in_slot   = 2;
            for (int i = 0; i < 4; ++i) sp.out_slots[i] = (2 + i) & 3;

            const size_t n_co = static_cast<size_t>(batch) * CONV, n_gb = static_cast<size_t>(batch) * VL;
            const float * d_q  = dev_alloc<float>(mem, h_q.size());
            const float * d_cw = dev_alloc<float>(mem, h_cw.size());
            const float * d_dt = dev_alloc<float>(mem, h_dt.size());
            const float * d_a  = dev_alloc<float>(mem, h_a.size());
            float * d_slots_ref = dev_alloc<float>(mem, h_slots.size());
            float * d_slots_new = dev_alloc<float>(mem, h_slots.size());
            float * d_co_ref = dev_alloc<float>(mem, n_co), * d_co_new = dev_alloc<float>(mem, n_co);
            float * d_g_ref  = dev_alloc<float>(mem, n_gb), * d_g_new  = dev_alloc<float>(mem, n_gb);
            float * d_b_ref  = dev_alloc<float>(mem, n_gb), * d_b_new  = dev_alloc<float>(mem, n_gb);
            StepParams * d_sp = dev_alloc<StepParams>(mem, 1);
            int32_t * d_arrival = dev_alloc<int32_t>(mem, 1);
            upload(const_cast<float *>(d_q), h_q.data(), h_q.size() * sizeof(float));
            upload(const_cast<float *>(d_cw), h_cw.data(), h_cw.size() * sizeof(float));
            upload(const_cast<float *>(d_dt), h_dt.data(), h_dt.size() * sizeof(float));
            upload(const_cast<float *>(d_a), h_a.data(), h_a.size() * sizeof(float));
            upload(d_slots_ref, h_slots.data(), h_slots.size() * sizeof(float));
            upload(d_slots_new, h_slots.data(), h_slots.size() * sizeof(float));
            upload(d_sp, &sp, sizeof(sp));
            HIP_CHECK(hipMemsetAsync(d_arrival, 0, sizeof(int32_t), stream));

            hipLaunchKernelGGL(k_ssm_pre_gdn_slots, dim3((CONV + 255) / 256), dim3(256), 0, stream,
                               d_q, total_stride, CONV, CONV, VL, d_cw, d_dt, d_a, d_slots_ref, slot_stride,
                               d_co_ref, d_g_ref, d_b_ref, d_sp, batch);
            launch_ssm_pre_gdn_slots(d_q, total_stride, CONV, CONV, VL, d_cw, d_dt, d_a, d_slots_new, slot_stride,
                                     d_arrival, d_co_new, d_g_new, d_b_new, d_sp, batch, stream);
            sync();
            std::vector<float> co_ref(n_co), co_new(n_co), g_ref(n_gb), g_new(n_gb), b_ref(n_gb), b_new(n_gb);
            std::vector<float> slots_ref(h_slots.size()), slots_new(h_slots.size());
            download(co_ref.data(), d_co_ref, n_co * sizeof(float));
            download(co_new.data(), d_co_new, n_co * sizeof(float));
            download(g_ref.data(), d_g_ref, n_gb * sizeof(float));
            download(g_new.data(), d_g_new, n_gb * sizeof(float));
            download(b_ref.data(), d_b_ref, n_gb * sizeof(float));
            download(b_new.data(), d_b_new, n_gb * sizeof(float));
            download(slots_ref.data(), d_slots_ref, h_slots.size() * sizeof(float));
            download(slots_new.data(), d_slots_new, h_slots.size() * sizeof(float));
            int32_t arrival = -1;
            download(&arrival, d_arrival, sizeof(arrival));
            same(co_ref.data(), co_new.data(), n_co * sizeof(float), "k_ssm_pre_gdn_parallel conv output is not bit-exact");
            same(g_ref.data(), g_new.data(), n_gb * sizeof(float), "k_ssm_pre_gdn_parallel gate is not bit-exact");
            same(b_ref.data(), b_new.data(), n_gb * sizeof(float), "k_ssm_pre_gdn_parallel beta is not bit-exact");
            same(slots_ref.data(), slots_new.data(), h_slots.size() * sizeof(float), "k_ssm_pre_gdn_parallel leaves a different conv state");
            if (arrival != 0) fail("k_ssm_pre_gdn_parallel did not reset its arrival counter");
        }
    }

    // 3. argmax + top-k: the tiled passes against the two reference scans.
    {
        constexpr int batch = 4;
        auto canon = [](const TopKResult & r) {
            std::vector<std::pair<int32_t, uint32_t>> v;
            const int n = std::clamp(r.count, 0, static_cast<int>(kMaxTopKCands));
            for (int i = 0; i < n; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &r.items[i].val, sizeof(bits));
                v.emplace_back(r.items[i].idx, bits);
            }
            std::sort(v.begin(), v.end());
            return v;
        };
        for (int vocab : { 158976, 89344, 4098 }) {   // 4098: scalar tail and unaligned odd rows
            std::vector<float> h(static_cast<size_t>(batch) * vocab);
            for (int t = 0; t < batch; ++t) {
                float * row = h.data() + static_cast<size_t>(t) * vocab;
                if (t == 0) {        // narrow background + 40 spikes: fewer than 256 candidates
                    for (int i = 0; i < vocab; ++i) row[i] = rand_f(0.3f);
                    for (int k = 0; k < 40; ++k) row[k * 3] = 20.0f - 0.3f * k;
                } else {
                    for (int i = 0; i < vocab; ++i) row[i] = rand_f(8.0f);
                    const float mx = *std::max_element(row, row + vocab);
                    if (t == 1) {    // flat tail: more than 256 candidates, exercises the bisection
                        for (int k = 0; k < 400; ++k) row[rng() % vocab] = mx - static_cast<float>(rng() % 50) * 0.1f;
                    } else if (t == 2) {   // exact ties on the maximum: the lowest index must win
                        for (int k = 0; k < 5; ++k) row[rng() % vocab] = mx;
                    } else {               // constant row: the candidate count overflows even after bisection
                        std::fill(row, row + vocab, 1.5f);
                    }
                }
            }
            const float * d_log   = dev_alloc<float>(mem, h.size());
            ArgmaxResult * d_am_ref = dev_alloc<ArgmaxResult>(mem, batch);
            ArgmaxResult * d_am_new = dev_alloc<ArgmaxResult>(mem, batch);
            TopKResult * d_tk_ref   = dev_alloc<TopKResult>(mem, batch);
            TopKResult * d_tk_new   = dev_alloc<TopKResult>(mem, batch);
            upload(const_cast<float *>(d_log), h.data(), h.size() * sizeof(float));
            hipLaunchKernelGGL(k_argmax_f32_ref, dim3(batch), dim3(256), 0, stream, d_log, d_am_ref, vocab, 0);
            hipLaunchKernelGGL(k_topk_filter_f32_ref, dim3(batch), dim3(256), 0, stream, d_log, d_tk_ref, vocab, 0);
            LmReduceScratch * d_sc = dev_alloc<LmReduceScratch>(mem, batch);
            HIP_CHECK(hipMemsetAsync(d_sc, 0, batch * sizeof(LmReduceScratch), stream));
            launch_argmax_f32(d_log, d_am_new, d_sc, vocab, 0, batch, stream);
            launch_topk_filter_f32(d_log, d_tk_new, d_sc, vocab, 0, batch, stream);
            // A second round without re-zeroing: the kernels must have reset their counters.
            HIP_CHECK(hipMemsetAsync(d_am_new, 0, batch * sizeof(ArgmaxResult), stream));
            HIP_CHECK(hipMemsetAsync(d_tk_new, 0, batch * sizeof(TopKResult), stream));
            launch_argmax_f32(d_log, d_am_new, d_sc, vocab, 0, batch, stream);
            launch_topk_filter_f32(d_log, d_tk_new, d_sc, vocab, 0, batch, stream);
            sync();
            std::vector<ArgmaxResult> am_ref(batch), am_new(batch);
            std::vector<TopKResult> tk_ref(batch), tk_new(batch);
            download(am_ref.data(), d_am_ref, batch * sizeof(ArgmaxResult));
            download(am_new.data(), d_am_new, batch * sizeof(ArgmaxResult));
            download(tk_ref.data(), d_tk_ref, batch * sizeof(TopKResult));
            download(tk_new.data(), d_tk_new, batch * sizeof(TopKResult));
            for (int t = 0; t < batch; ++t) {
                same(&am_ref[t], &am_new[t], sizeof(ArgmaxResult), "the tiled argmax/top-k returns a different argmax");
                if (tk_ref[t].count != tk_new[t].count) {
                    fail("the tiled argmax/top-k returns a different candidate count");
                    continue;
                }
                if (tk_ref[t].count >= 0 && canon(tk_ref[t]) != canon(tk_new[t])) {
                    fail("the tiled argmax/top-k returns a different candidate set");
                }
            }
        }
    }

    // 4. Indexer scoring with a strided (small) grid against the full grid.
    {
        constexpr int MAXP = 4096, B = 2, D = ModelConfig::kIndexerHeadDim;
        for (int pos : { 1000, 9000 }) {   // 1000: every pool block exits early; 9000: 2251 visible pools
            std::vector<float> h_q(static_cast<size_t>(B) * ModelConfig::kIndexerHeads * D);
            std::vector<uint16_t> h_k(static_cast<size_t>(MAXP) * D);
            for (auto & v : h_q) v = rand_f(1.0f);
            for (auto & v : h_k) v = f16_bits(rand_f(1.0f));
            const std::vector<float> sentinel(static_cast<size_t>(B) * MAXP, 7.0f);
            StepParams sp{};
            sp.pos_start = pos;
            const float * d_q     = dev_alloc<float>(mem, h_q.size());
            const __half * d_k    = dev_alloc<__half>(mem, h_k.size());
            float * d_ref         = dev_alloc<float>(mem, sentinel.size());
            float * d_new         = dev_alloc<float>(mem, sentinel.size());
            StepParams * d_sp     = dev_alloc<StepParams>(mem, 1);
            upload(const_cast<float *>(d_q), h_q.data(), h_q.size() * sizeof(float));
            upload(const_cast<__half *>(d_k), h_k.data(), h_k.size() * sizeof(uint16_t));
            upload(d_sp, &sp, sizeof(sp));
            upload(d_ref, sentinel.data(), sentinel.size() * sizeof(float));
            hipLaunchKernelGGL(k_qsa_score_blocks, dim3(MAXP / 4, B), dim3(128), 0, stream,
                               d_q, d_k, d_ref, d_sp, MAXP);
            std::vector<float> ref(sentinel.size());
            sync();
            download(ref.data(), d_ref, ref.size() * sizeof(float));
            for (int gx : { 1, 7, 2048 }) {
                upload(d_new, sentinel.data(), sentinel.size() * sizeof(float));
                hipLaunchKernelGGL(k_qsa_score_blocks, dim3(gx, B), dim3(128), 0, stream,
                                   d_q, d_k, d_new, d_sp, MAXP);
                std::vector<float> got(ref.size());
                sync();
                download(got.data(), d_new, got.size() * sizeof(float));
                same(ref.data(), got.data(), ref.size() * sizeof(float),
                     "k_qsa_score_blocks result depends on the grid size");
            }
        }
    }

    // 6. GDN decode 4part (batch <= 4) against k_gdn_decode_qwen4_slots (output + rollback slot states).
    {
        constexpr int KL = 6, VL = 12, S = 128;
        const int    conv_dim     = (2 * KL + VL) * S;
        const int    z_offset     = conv_dim;
        const int    total_stride = conv_dim + VL * S + 2 * VL;
        const size_t slot_stride  = static_cast<size_t>(VL) * S * S;
        for (int batch : { 1, 3, 4 }) {
            std::vector<float> h_conv(static_cast<size_t>(batch) * conv_dim);
            std::vector<float> h_qkvz(static_cast<size_t>(batch) * total_stride);
            std::vector<float> h_gate(static_cast<size_t>(batch) * VL);
            std::vector<float> h_beta(static_cast<size_t>(batch) * VL);
            std::vector<float> h_nw(S);
            std::vector<float> h_slots(4 * slot_stride);
            for (auto & v : h_conv)  v = rand_f(0.5f);
            for (auto & v : h_qkvz)  v = rand_f(1.0f);
            for (auto & v : h_gate)  v = -std::fabs(rand_f(0.5f));
            for (auto & v : h_beta)  v = 0.25f + 0.5f * std::fabs(rand_f(1.0f));
            for (auto & v : h_nw)    v = 0.5f + std::fabs(rand_f(1.0f));
            for (auto & v : h_slots) v = rand_f(0.1f);
            StepParams sp{};
            sp.in_slot = 1;
            for (int t = 0; t < 4; ++t) sp.out_slots[t] = (t + 2) & 3;
            const float * d_conv  = dev_alloc<float>(mem, h_conv.size());
            const float * d_qkvz  = dev_alloc<float>(mem, h_qkvz.size());
            const float * d_gate  = dev_alloc<float>(mem, h_gate.size());
            const float * d_beta  = dev_alloc<float>(mem, h_beta.size());
            const float * d_nw    = dev_alloc<float>(mem, h_nw.size());
            float * d_st_ref      = dev_alloc<float>(mem, h_slots.size());
            float * d_st_new      = dev_alloc<float>(mem, h_slots.size());
            float * d_o_ref       = dev_alloc<float>(mem, static_cast<size_t>(batch) * VL * S);
            float * d_o_new       = dev_alloc<float>(mem, static_cast<size_t>(batch) * VL * S);
            int32_t * d_arr       = dev_alloc<int32_t>(mem, VL);
            StepParams * d_sp     = dev_alloc<StepParams>(mem, 1);
            upload(const_cast<float *>(d_conv), h_conv.data(), h_conv.size() * sizeof(float));
            upload(const_cast<float *>(d_qkvz), h_qkvz.data(), h_qkvz.size() * sizeof(float));
            upload(const_cast<float *>(d_gate), h_gate.data(), h_gate.size() * sizeof(float));
            upload(const_cast<float *>(d_beta), h_beta.data(), h_beta.size() * sizeof(float));
            upload(const_cast<float *>(d_nw),   h_nw.data(),   h_nw.size() * sizeof(float));
            upload(d_st_ref, h_slots.data(), h_slots.size() * sizeof(float));
            upload(d_st_new, h_slots.data(), h_slots.size() * sizeof(float));
            upload(d_sp, &sp, sizeof(sp));
            HIP_CHECK(hipMemsetAsync(d_arr, 0, VL * sizeof(int32_t), stream));
            hipLaunchKernelGGL(k_gdn_decode_qwen4_slots, dim3(VL), dim3(256), 0, stream,
                               d_conv, d_qkvz, total_stride, z_offset, d_gate, d_beta, d_nw,
                               d_st_ref, slot_stride, d_o_ref, KL, VL, d_sp, batch, ModelConfig::kRmsEps);
            hipLaunchKernelGGL(k_gdn_decode_4part_slots, dim3(VL, 4), dim3(128), 0, stream,
                               d_conv, d_qkvz, total_stride, z_offset, d_gate, d_beta, d_nw,
                               d_st_new, slot_stride, d_o_new, KL, VL, d_sp, batch, ModelConfig::kRmsEps, d_arr);
            sync();
            std::vector<float> o_ref(static_cast<size_t>(batch) * VL * S), o_new(o_ref.size());
            std::vector<float> st_ref(h_slots.size()), st_new(h_slots.size());
            std::vector<int32_t> h_arr(VL, -1);
            download(o_ref.data(),  d_o_ref,  o_ref.size() * sizeof(float));
            download(o_new.data(),  d_o_new,  o_new.size() * sizeof(float));
            download(st_ref.data(), d_st_ref, st_ref.size() * sizeof(float));
            download(st_new.data(), d_st_new, st_new.size() * sizeof(float));
            download(h_arr.data(),  d_arr,    VL * sizeof(int32_t));
            float max_o = 0.0f, max_s = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i)  max_o = std::max(max_o, std::fabs(o_ref[i] - o_new[i]));
            for (size_t i = 0; i < st_ref.size(); ++i) max_s = std::max(max_s, std::fabs(st_ref[i] - st_new[i]));
            if (max_o > 1e-5f || max_s > 1e-5f) {
                std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_gdn_decode_4part_slots B=%d max_o=%.6g max_s=%.6g\n",
                             dev, batch, max_o, max_s);
                ok = false;
            }
            for (int v = 0; v < VL; ++v) {
                if (h_arr[v] != 0) {
                    std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_gdn_decode_4part_slots arrival[%d]=%d\n", dev, v, h_arr[v]);
                    ok = false;
                }
            }
        }
    }

    // 7. Chunked GDN prefill WMMA (C=16) against k_gdn_prefill_4part (output + final state).
    {
        constexpr int KL = 4, VL = 8, S = 128;
        const int    conv_dim    = (2 * KL + VL) * S;
        const size_t slot_stride = static_cast<size_t>(VL) * S * S;
        for (int batch : { 19, 64, 512 }) {
            std::vector<float> h_conv(static_cast<size_t>(batch) * conv_dim);
            std::vector<float> h_gate(static_cast<size_t>(batch) * VL);
            std::vector<float> h_beta(static_cast<size_t>(batch) * VL);
            std::vector<float> h_st(slot_stride);
            for (auto & v : h_conv) v = rand_f(0.1f);
            for (auto & v : h_gate) v = -0.05f - 0.15f * std::fabs(rand_f(1.0f));
            for (auto & v : h_beta) v = 0.1f + 0.4f * std::fabs(rand_f(1.0f));
            for (auto & v : h_st)   v = rand_f(0.05f);
            StepParams sp{};
            sp.in_slot = 0;
            float * d_conv   = dev_alloc<float>(mem, h_conv.size());
            const float * d_gate = dev_alloc<float>(mem, h_gate.size());
            const float * d_beta = dev_alloc<float>(mem, h_beta.size());
            float * d_st_ref = dev_alloc<float>(mem, h_st.size());
            float * d_st_new = dev_alloc<float>(mem, h_st.size());
            float * d_o_ref  = dev_alloc<float>(mem, static_cast<size_t>(batch) * VL * S);
            float * d_o_new  = dev_alloc<float>(mem, static_cast<size_t>(batch) * VL * S);
            StepParams * d_sp = dev_alloc<StepParams>(mem, 1);
            upload(d_conv, h_conv.data(), h_conv.size() * sizeof(float));
            upload(const_cast<float *>(d_gate), h_gate.data(), h_gate.size() * sizeof(float));
            upload(const_cast<float *>(d_beta), h_beta.data(), h_beta.size() * sizeof(float));
            upload(d_st_ref, h_st.data(), h_st.size() * sizeof(float));
            upload(d_st_new, h_st.data(), h_st.size() * sizeof(float));
            upload(d_sp, &sp, sizeof(sp));
            const int32_t n_chunks = (batch + 15) / 16;
            __half * d_w  = dev_alloc<__half>(mem, static_cast<size_t>(VL) * n_chunks * 16 * S);
            __half * d_u  = dev_alloc<__half>(mem, static_cast<size_t>(VL) * n_chunks * 16 * S);
            __half * d_k  = dev_alloc<__half>(mem, static_cast<size_t>(VL) * n_chunks * 16 * S);
            __half * d_q  = dev_alloc<__half>(mem, static_cast<size_t>(VL) * n_chunks * 16 * S);
            __half * d_m  = dev_alloc<__half>(mem, static_cast<size_t>(VL) * n_chunks * 16 * 16);
            float  * d_gc = dev_alloc<float>(mem,  static_cast<size_t>(VL) * n_chunks);
            hipLaunchKernelGGL(k_gdn_l2norm_qk, dim3(KL, 2, batch), dim3(128), 0, stream,
                               d_conv, KL, VL, ModelConfig::kRmsEps);
            hipLaunchKernelGGL(k_gdn_prefill_4part, dim3(VL, 4), dim3(128), 0, stream,
                               d_conv, d_gate, d_beta, d_st_ref, slot_stride, d_o_ref, KL, VL, d_sp, batch);
            hipLaunchKernelGGL(k_gdn_chunk16_prep, dim3(VL, n_chunks), dim3(128), 0, stream,
                               d_conv, d_gate, d_beta, d_w, d_u, d_k, d_q, d_m, d_gc, KL, VL, batch, n_chunks);
            hipLaunchKernelGGL(k_gdn_chunk16_scan_wmma, dim3(VL, 8), dim3(128), 0, stream,
                               d_w, d_u, d_k, d_q, d_m, d_gc, d_st_new, slot_stride, d_o_new, VL, d_sp, batch, n_chunks);
            sync();
            std::vector<float> o_ref(static_cast<size_t>(batch) * VL * S), o_new(o_ref.size());
            std::vector<float> st_ref(h_st.size()), st_new(h_st.size());
            download(o_ref.data(),  d_o_ref,  o_ref.size() * sizeof(float));
            download(o_new.data(),  d_o_new,  o_new.size() * sizeof(float));
            download(st_ref.data(), d_st_ref, st_ref.size() * sizeof(float));
            download(st_new.data(), d_st_new, st_new.size() * sizeof(float));
            float max_o = 0.0f, ref_o = 1e-6f, max_s = 0.0f, ref_s = 1e-6f;
            for (size_t i = 0; i < o_ref.size(); ++i)  { max_o = std::max(max_o, std::fabs(o_ref[i] - o_new[i])); ref_o = std::max(ref_o, std::fabs(o_ref[i])); }
            for (size_t i = 0; i < st_ref.size(); ++i) { max_s = std::max(max_s, std::fabs(st_ref[i] - st_new[i])); ref_s = std::max(ref_s, std::fabs(st_ref[i])); }
            if (max_o / ref_o > 5e-3f || max_s / ref_s > 5e-3f) {
                std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_gdn_prefill_chunk16_wmma B=%d rel_o=%.6g rel_s=%.6g (max_o=%.6g max_s=%.6g)\n",
                             dev, batch, max_o / ref_o, max_s / ref_s, max_o, max_s);
                ok = false;
            }
        }
    }

    // 8. Radix Top-512 QSA selector correctness (including ties and negative scores).
    {
        constexpr int MAXP = 10000, TOP_P = ModelConfig::kIndexerTopPools;
        std::vector<float> h_sc(MAXP);
        for (int i = 0; i < MAXP; ++i) h_sc[i] = rand_f(50.0f);
        h_sc[123] = 100.0f; h_sc[456] = 100.0f; h_sc[789] = -100.0f;
        StepParams sp{};
        sp.pos_start = MAXP * 4 - 1;
        const float * d_sc = dev_alloc<float>(mem, MAXP);
        int32_t * d_sel    = dev_alloc<int32_t>(mem, TOP_P);
        StepParams * d_sp  = dev_alloc<StepParams>(mem, 1);
        upload(const_cast<float *>(d_sc), h_sc.data(), MAXP * sizeof(float));
        upload(d_sp, &sp, sizeof(sp));
        hipLaunchKernelGGL(k_qsa_select_top512, dim3(1), dim3(1024), 0, stream, d_sc, d_sel, d_sp, MAXP);
        sync();
        std::vector<int32_t> sel(TOP_P);
        download(sel.data(), d_sel, TOP_P * sizeof(int32_t));
        std::vector<uint8_t> picked(MAXP, 0);
        float min_picked = 1e30f;
        for (int idx : sel) {
            if (idx < 0 || idx >= MAXP || picked[idx]) {
                std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_qsa_select_top512 invalid/dup idx=%d\n", dev, idx);
                ok = false;
                break;
            }
            picked[idx] = 1;
            min_picked = std::min(min_picked, h_sc[idx]);
        }
        float max_unpicked = -1e30f;
        for (int i = 0; i < MAXP; ++i) if (!picked[i]) max_unpicked = std::max(max_unpicked, h_sc[i]);
        if (min_picked < max_unpicked) {
            std::fprintf(stderr, "[v2_ops_test] FAIL dev=%d: k_qsa_select_top512 min_picked=%.6g < max_unpicked=%.6g\n",
                         dev, min_picked, max_unpicked);
            ok = false;
        }
    }

    HIP_CHECK(hipStreamDestroy(stream));
    if (ok) {
        std::fprintf(stderr, "[v2_ops_test] PASS dev=%d: router GEMV, fused router+top8, SSM conv, GDN 4part, GDN chunk16 WMMA, radix top512, argmax, top-k "
                             "and the QSA score grid verified against reference kernels\n", dev);
    }
    return ok;
}

} // namespace qwen4
