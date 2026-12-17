#pragma once

#include "qwen4/model.hpp"
#include "qwen4/wtile.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace qwen4 {

struct ArgmaxResult {
    float   val;
    int32_t idx;
};

constexpr int32_t kMaxTopKCands = 256;
struct TopKResult {
    int32_t      count; // -1 means overflow -> fallback to full logits
    int32_t      _pad;
    ArgmaxResult items[kMaxTopKCands];
};

// Device-side per-step parameters so HIP graphs stay 100% static across positions, slots & AR seqs.
struct StepParams {
    int32_t  pos_start;
    int32_t  in_slot;
    int32_t  out_slots[4];
    uint32_t ar_seq_base;
    int32_t  tokens[4];    // token IDs for batch <= 4 (used inside static HIP graphs)
};

// ============================================================================
// Model-Independent RDNA3/RDNA4 WTile16x32 Matrix Engine (wtile_gemm.hip)
// ============================================================================

// Quantize FP32 [batch, n] -> block_q8_1 [batch, n/32].
void launch_quantize_q8_1(const float * x, void * y_q8_1, int32_t n, int32_t batch, hipStream_t stream);

// 16-row/Wave32 coalesced GEMV (batch=1..4) or tiled GEMM (batch>4) on WTileMatrix (Q8/Q6/Q5).
// Exactly one of y_f32 or y_f16 must be non-null.
void launch_wtile_matmul(const WTileMatrix & w, const void * x_q8_1,
                         float * y_f32, __half * y_f16,
                         int32_t batch, hipStream_t stream);

// Deterministic Split-K GEMV for skinny high-K matrices (batch <= 4):
// Writes [batch, split_k, rows] partials (zero atomicAdd, no zero-init kernel).
void launch_wtile_matmul_splitk_partials(const WTileMatrix & w, const void * x_q8_1,
                                         float * partials, int32_t split_k,
                                         int32_t batch, hipStream_t stream);

// Fused HC low-rank reduction (split_k partials) + SiLU + q8_1 quantize (in LDS) + w_up GEMV (batch <= 4).
// When has_inject is true, block 0 also writes the 4 reduced injection floats [256..259] to hc_lo_inj.
void launch_wtile_hc_up_from_partials(const WTileMatrix & w_up,
                                      const float * partials,
                                      float * hc_lo_inj,
                                      float * y_gate,
                                      int32_t src_stride,
                                      bool has_inject,
                                      float inv_hc,
                                      int32_t split_k,
                                      int32_t batch,
                                      hipStream_t stream);

// Fused MoE Gate+Up (WTileQ5 or WTileQ6) + SwiGLU + block_q8_1 quantize -> hidden_q8_1 [batch, 8, exp_ffn/32].
// Optionally folds the shared expert as k_slot=8 -> shexp_hidden_q8 [batch, shexp_ffn/32] in the same launch.
void launch_wtile_moe_gate_up_swiglu(const WTileMatrix & w_gate_up_exps,
                                     const void * x_q8_1,
                                     const int32_t * top_ids,
                                     void * hidden_q8_1,
                                     int32_t batch, hipStream_t stream,
                                     const WTileMatrix * w_shexp_gate_up = nullptr,
                                     void * shexp_hidden_q8 = nullptr);

// Fused MoE Down (WTileQ6) across 8 active experts in registers (zero atomicAdd) -> f32 or f16 partial.
// Optionally folds the shared expert down-projection (weighted by shexp_gate[t]) into the same launch.
void launch_wtile_moe_down_accum(const WTileMatrix & w_down_exps,
                                 const void * hidden_q8_1,
                                 const int32_t * top_ids,
                                 const float * top_weights,
                                 float * out_f32, __half * out_f16,
                                 int32_t batch, hipStream_t stream,
                                 const WTileMatrix * w_shexp_down = nullptr,
                                 const void * shexp_hidden_q8 = nullptr,
                                 const float * shexp_gate = nullptr);

// Expert-Grouped INT8 WMMA MoE for prefill (batch >= 16, zero atomicAdd):
// Groups (token, k_slot) by expert_id -> <=16-token WMMA tiles -> Gate+Up+SwiGLU+q8_1 -> Down -> 8-slot sum.
constexpr int32_t kMoeMaxWorkTiles = 512; // >= 256 + (512 * 8) / 16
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
                                      int32_t batch, hipStream_t stream);

// BF16 weight GEMV/GEMM: y [batch, rows] = W_bf16 [rows, cols] @ x_f32 [batch, cols] (or x_bf16 if x_is_bf16).
void launch_gemv_bf16(const DeviceTensor & w, const void * x, bool x_is_bf16,
                      float * y, int32_t batch, hipStream_t stream);

// ============================================================================
// Qwen4-35B-A3B BIA-TP Ops & Collectives (qwen4_v2_ops.hip)
// ============================================================================

// GPU 1 embedding lookup (Q6_K / Q8_0 / BF16) -> tok_embd [B, 2048] + optional replicate into res_hc [B, 8192].
void launch_embed_lookup(const void * embd_weight, GgmlType embd_type, const int32_t * d_tokens, const StepParams * d_params,
                         int32_t hidden_size, float * out_embd, float * out_res_hc,
                         int32_t batch, hipStream_t stream);

// One-way coherent host broadcast (e.g. GPU 1 -> GPU 0 tok_embd into res_hc).
void launch_bcast_send_f16(const float * src_f32, __half * mapped_f16, uint32_t * flag,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems, hipStream_t stream);
void launch_bcast_recv_to_hc_f16(float * dst_res_hc, float * dst_embd, const __half * mapped_f16,
                                 const uint32_t * flag, const StepParams * d_params, uint32_t seq_off,
                                 int32_t n_embd, int32_t batch, hipStream_t stream);

// Fused Coherent Dual-GPU AllReduce (FP16) + Hyper-Connection Combine (+ optional next HC RMSNorm+q8_1 for batch<=4):
//   bo = local_f16 + remote_f16
//   res_hc[c, i] += bo[i] * (2 * sigmoid(inv_hc * lo_inject[hc_lr + c]))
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
                              uint32_t * local_flag = nullptr,
                              const float * next_hc_norm_w = nullptr,
                              float * next_hc_xn = nullptr,
                              void * next_hc_xn_q8 = nullptr,
                              float rms_eps = 1e-6f);

// Full-duplex SDMA prefill AllReduce (batch > 4):
// Packs Q8 blocks into contiguous local VRAM, pushes Tx via SDMA on copy_stream, and overlaps
// Rx + hc_combine on the compute stream as soon as peer sets flag_peer.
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
                                   bool use_q4 = false);

// Hyper-Connection pre-mix kernels
void launch_hc_grouped_rmsnorm_q8_1(const float * res_hc, const float * w_norm,
                                    float * xn_f32, void * xn_q8_1,
                                    int32_t n_embd, int32_t hc, float eps,
                                    int32_t batch, hipStream_t stream);

void launch_hc_lo_silu_q8_1(const float * lo_inject, void * lo_q8_1,
                            int32_t src_stride, int32_t hc_lr, float inv_hc,
                            int32_t batch, hipStream_t stream);

void launch_hc_gate_mean_q8_1(const float * xn_f32, const float * gate_f32,
                              float * mixed_f32, void * mixed_q8_1,
                              int32_t n_embd, int32_t hc,
                              int32_t batch, hipStream_t stream);

// PLE (Layer 1 N-gram): fused key/value split + gate/norm + dilated conv1d
void launch_ple_gate_norm_fused(const float * ple_kv_out, const float * res_hc,
                                const float * norm_key, const float * norm_query, const float * norm_conv,
                                float * gated_out, float * normed_out,
                                int32_t n_embd, int32_t hc, float eps,
                                int32_t batch, hipStream_t stream);

void launch_ple_conv1d_silu_add_slots(const float * normed, const __half * conv_w_f16,
                                      float * ple_state_slots, size_t slot_stride_floats,
                                      const float * gated, float * res_hc,
                                      int32_t hc_dim, const StepParams * d_params,
                                      int32_t batch, hipStream_t stream);

// MoE Router (F32 GEMV + Softmax + Top-8) & Shared Expert gate scalar.
// When arrival != nullptr and batch <= 4, runs as a single merged launch.
void launch_moe_router_top8(const float * router_w, const float * cur,
                            float * router_logits,
                            int32_t * top_ids, float * top_weights,
                            int32_t n_embd, int32_t n_experts,
                            int32_t batch, hipStream_t stream,
                            const float * shexp_gate_w = nullptr,
                            float * shexp_gate_out = nullptr,
                            int32_t * arrival = nullptr);

void launch_shexp_swiglu_q8_1(const float * gate_up, void * out_q8_1,
                              int32_t ffn_dim, int32_t batch, hipStream_t stream);

void launch_shexp_gated_add_f16(__half * moe_partial_f16, const float * shexp_out,
                                const float * cur, const float * shexp_gate_w,
                                int32_t n_embd, int32_t batch, hipStream_t stream);

// Fused Shared Expert (GPU 0 only): Gate+Up+SwiGLU+q8_1 and Down+GatedAdd->FP16
void launch_wtile_shexp_gate_up_swiglu(const WTileMatrix & w_gate_up_shexp,
                                       const void * x_q8_1,
                                       void * hidden_q8_1,
                                       int32_t batch, hipStream_t stream);
void launch_wtile_shexp_down_gated_add_f16(const WTileMatrix & w_down_shexp,
                                           const void * hidden_q8_1,
                                           const float * cur,
                                           const float * shexp_gate_w,
                                           __half * moe_partial_f16,
                                           int32_t batch, hipStream_t stream);

// Linear Attention / Gated DeltaNet (fused QKVZ+BA input!)
// `arrival` is a device int32 that must hold 0: scratch for the batch > 4 kernel, which resets it.
void launch_ssm_pre_gdn_slots(const float * qkvz_ba, int32_t total_stride,
                              int32_t conv_dim_local, int32_t ba_offset, int32_t v_local,
                              const float * conv_w, const float * dt_bias, const float * ssm_a,
                              float * conv_state_slots, size_t conv_slot_stride,
                              int32_t * arrival,
                              float * conv_out, float * gate_out, float * beta_out,
                              const StepParams * d_params, int32_t batch, hipStream_t stream);

struct GdnChunkScratch {
    __half * w_f16   = nullptr;
    __half * u_f16   = nullptr;
    __half * k_f16   = nullptr;
    __half * q_f16   = nullptr;
    __half * m_f16   = nullptr;
    float *  gc_last = nullptr;
};

void launch_gdn_decode_qwen4_slots(const float * conv_out,
                                   const float * qkvz_ba, int32_t total_stride, int32_t z_offset,
                                   const float * gate, const float * beta,
                                   const float * ssm_norm_w,
                                   float * ssm_state_slots, size_t ssm_slot_stride,
                                   float * out,
                                   int32_t k_local, int32_t v_local,
                                   const StepParams * d_params,
                                   int32_t batch, float eps, hipStream_t stream,
                                   int32_t * gdn_arrival = nullptr,
                                   const GdnChunkScratch * chunk_scratch = nullptr);

// Full Attention + QSA Indexer (with Ring-16 raw indexer cache saving 352 MiB VRAM!)
constexpr int32_t kFlashDecodeSplits = 32;
constexpr int32_t kIdxRawRingSize    = 1024; // Must be power of 2 >= kMaxBatch + 4 (only 2.75 MiB VRAM for 11 layers!)

void launch_qsa_idx_prep_fused(const float * idx_qk_out,
                               const float * q_norm_w, const float * k_norm_w,
                               float * q_out,
                               __half * k_raw_ring, __half * k_pool_cache,
                               const StepParams * d_params, float eps,
                               int32_t batch, hipStream_t stream);

// Indexer scoring + top-512 pool selection. `vis_pools` is a host-side upper bound on the pools
// visible at this position (max_pools when the position is unknown, e.g. during graph capture);
// it only sizes the grid, the kernel is correct for any position.
void launch_qsa_score_top512(const float * idx_q, const __half * k_pool_cache,
                             float * idx_scores, int32_t * sel_blocks,
                             const StepParams * d_params, int32_t max_pools, int32_t vis_pools,
                             int32_t batch, hipStream_t stream);

void launch_full_attn_prep_fused(const float * qkv_out,
                                 const float * q_norm_w, const float * k_norm_w,
                                 float * q_out, float * gate_out,
                                 __half * k_cache_layer, __half * v_cache_layer,
                                 int32_t n_head_local, int32_t n_kv_local,
                                 const StepParams * d_params, float eps,
                                 int32_t batch, hipStream_t stream);

void launch_gqa_attn_qsa_decode_gated(const float * q, const float * gate,
                                      const __half * k_cache_layer, const __half * v_cache_layer,
                                      const int32_t * sel_blocks,
                                      float * split_o, float * split_ml,
                                      float * out,
                                      int32_t n_head_local, int32_t n_kv_local,
                                      const StepParams * d_params,
                                      int32_t batch, hipStream_t stream);

void launch_gqa_attn_qsa_prefill_gated(const float * q, const float * gate,
                                       const __half * k_cache_layer, const __half * v_cache_layer,
                                       const int32_t * sel_blocks,
                                       float * out,
                                       int32_t n_head_local, int32_t n_kv_local,
                                       const StepParams * d_params,
                                       int32_t batch, hipStream_t stream);

// MTP blk.40 input prep (FIXED: full 8192-dim RMSNorm on h_res_hc, matching qwen4exp reference!)
void launch_mtp_eh_prep_q8_1(const float * tok_embd, const float * h_res_hc,
                             const float * enorm_w, const float * hnorm_w,
                             void * eh_q8_1,
                             int32_t n_embd, int32_t hc, float eps,
                             int32_t batch, hipStream_t stream);

// One 2048-logit tile per block maximum in the vocab-shard argmax / top-k passes.
constexpr int kLmMaxTiles = 128;

// Scratch of the vocab-shard argmax + top-k passes, one entry per logits row, zero-initialised
// once (the kernels reset their own counters).
struct LmReduceScratch {
    ArgmaxResult parts[kLmMaxTiles]; // per-tile winners of the argmax pass
    float        gmax;               // row maximum
    int32_t      am_arrived;         // arrival counters, 0 between launches
    int32_t      tk_arrived;
    uint32_t     tk_count;           // candidates appended in the top-k pass
};

// launch_argmax_f32 publishes the row maximum that launch_topk_filter_f32 reads, so the two have
// to stay in this order on the stream.
void launch_argmax_f32(const float * logits, ArgmaxResult * out, LmReduceScratch * scratch,
                       int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream);
void launch_topk_filter_f32(const float * logits, TopKResult * out, LmReduceScratch * scratch,
                            int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream);

// GPU equivalence self-test for the ops in qwen4_v2_ops.hip: every kernel that has a
// batch > 4 or restructured variant is checked bit-exact against the variant it replaces.
// The caller selects the device.
bool run_v2_ops_self_test(int dev);

} // namespace qwen4
