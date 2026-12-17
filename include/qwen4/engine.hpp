#pragma once

#include "qwen4/config.hpp"
#include "qwen4/kernels.hpp"
#include "qwen4/model.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace qwen4 {

struct SamplingParams {
    float    temperature        = 0.0f;
    float    top_p              = 0.95f;
    int32_t  top_k              = 20;
    float    min_p              = 0.0f;
    float    repetition_penalty = 1.0f;
    float    presence_penalty   = 0.0f;
    int32_t  max_tokens         = 256;
    int32_t  mtp_depth          = 0;    // 0 = off, 1..3 = GPU MTP speculative decoding (maximum draft depth)
    bool     mtp_adaptive       = true; // pick the draft depth per cycle from recent acceptance, up to mtp_depth
    bool     cache_prompt       = true; // restore/save prefix cache checkpoints across requests
    uint64_t seed               = 0;    // 0 = random_device
};

struct GenStats {
    int32_t prompt_tokens  = 0;
    int32_t cached_tokens  = 0;
    int32_t gen_tokens     = 0;
    int32_t mtp_steps      = 0;
    int32_t mtp_drafted    = 0;
    int32_t mtp_accepted   = 0;
    int32_t mtp_depth_hist[4] = {};   // MTP cycles run at each draft depth (index 1..3)
    double  prefill_ms     = 0.0;
    double  decode_ms      = 0.0;
};

struct StateCheckpoint {
    std::vector<int32_t>              tokens;
    std::array<std::vector<float>, 2> conv_state;
    std::array<std::vector<float>, 2> ssm_state;
    std::array<std::vector<float>, 2> ple_state;
    std::array<std::vector<float>, 2> mtp_h_last; // trunk res_hc at tokens.size() - 1
};

struct GpuRuntime {
    int         device_id   = 0;
    hipStream_t stream      = nullptr;
    hipStream_t copy_stream = nullptr;
    hipEvent_t  ar_pack_ev  = nullptr;
    hipEvent_t  ar_tx_ev[4] = {};
    uint8_t *   ar_local_pack = nullptr; // [4, kArPackSlotBytes] contiguous local VRAM Q8/Q4 pack staging for SDMA Tx

    StepParams * d_params = nullptr;
    int32_t *    d_tokens = nullptr; // [kMaxBatch]
    int32_t *    d_arrival        = nullptr; // [1], holds 0: arrival counter of the prefill SSM conv kernel
    int32_t *    d_router_arrival = nullptr; // [4], holds 0: arrival counters of the fused router GEMV+top8 kernel
    int32_t *    d_gdn_arrival    = nullptr; // [32], holds 0: arrival counters of the 4part GDN decode kernel
    uint32_t *   d_ar_local_flag  = nullptr; // [1], monotonic local-VRAM flag for 4-block AR+HC+RMSNorm
    LmReduceScratch * d_lm_scratch = nullptr; // [4], zeroed once: scratch of the argmax / top-k passes

    // BIA-TP local shard sizes
    int32_t ssm_k_local   = 0;
    int32_t ssm_v_local   = 0;
    int32_t ssm_conv_dim  = 0;
    int32_t attn_q_local  = 0;
    int32_t attn_kv_local = 0;
    int32_t exp_ffn_local   = 0;
    int32_t shexp_ffn_local = 0;
    int32_t vocab_local     = 0;
    int32_t vocab_offset  = 0;

    // KV & QSA caches for all 10 trunk full-attn layers (each GPU holds its local KV head)
    int32_t  n_full_trunk     = 0;
    __half * k_cache          = nullptr; // [n_full_trunk, max_ctx, attn_kv_local, 256]
    __half * v_cache          = nullptr;
    __half * idx_k_raw_ring   = nullptr; // [n_full_trunk, kIdxRawRingSize, 128]
    __half * idx_k_pool_cache = nullptr; // [n_full_trunk, max_ctx / 4, 128]

    // 4-slot rollback recurrent states for all 30 linear-attn layers (sharded 10:6 K-heads)
    int32_t n_linear_trunk   = 0;
    size_t  conv_slot_stride = 0; // n_linear_trunk * ssm_conv_dim * 3 floats
    size_t  ssm_slot_stride  = 0; // n_linear_trunk * ssm_v_local * 128 * 128 floats
    float * conv_state_slots = nullptr; // [4, conv_slot_stride]
    float * ssm_state_slots  = nullptr; // [4, ssm_slot_stride]

    // 4-slot PLE conv1d state (replicated on both GPUs)
    size_t  ple_slot_stride = 0; // 8192 * 9 floats
    float * ple_state_slots = nullptr; // [4, ple_slot_stride]

    // MTP blk.40 KV & QSA Indexer cache (BIA-TP sharded across both GPUs)
    __half * mtp_k_cache          = nullptr; // [max_ctx, attn_kv_local, 256]
    __half * mtp_v_cache          = nullptr;
    __half * mtp_idx_k_raw_ring   = nullptr; // [kIdxRawRingSize, 128]
    __half * mtp_idx_k_pool_cache = nullptr; // [max_ctx / 4, 128]

    // Layer index -> local full (0..9) or linear (0..29) index
    std::array<int32_t, ModelConfig::kTotalBlocks> layer_to_local{};

    // Scratch workspace (sized for kMaxBatch)
    float *    res_hc         = nullptr; // [B, 8192]
    float *    tok_embd       = nullptr; // [B, 2048]
    uint16_t * ple_emb_bf16   = nullptr; // [B, 2048]
    float *    ple_kv_out     = nullptr; // [B, 10240]
    float *    ple_gated      = nullptr; // [B, 8192]
    float *    ple_normed     = nullptr; // [B, 8192]

    float * hc_xn          = nullptr; // [B, 8192]
    void *  hc_xn_q8       = nullptr; // [B, 8192/32] block_q8_1
    float * hc_lo_inj      = nullptr; // [B, 260]
    float * hc_lo_partials = nullptr; // [4, 8, 260] deterministic split-K partials for batch <= 4
    void *  hc_lo_q8       = nullptr; // [B, 256/32] block_q8_1
    float * hc_gate    = nullptr; // [B, 8192]
    float * cur        = nullptr; // [B, 2048]
    void *  cur_q8     = nullptr; // [B, 2048/32] block_q8_1

    float * attn_qkvz_ba = nullptr; // [B, ssm_qkvz_ba_rows]
    float * ssm_conv_out = nullptr; // [B, ssm_conv_dim]
    float * ssm_gate     = nullptr; // [B, ssm_v_local]
    float * ssm_beta     = nullptr; // [B, ssm_v_local]
    float * ssm_out      = nullptr; // [B, ssm_v_local * 128]
    void *  ssm_out_q8   = nullptr; // [B, ssm_v_local * 128 / 32]
    // Chunked GDN prefill scratch (batch >= 16, C=16): ~10.4 MiB on GPU 0, ~6.2 MiB on GPU 1
    __half * gdn_w_f16   = nullptr; // [ssm_v_local, B, 128]
    __half * gdn_u_f16   = nullptr; // [ssm_v_local, B, 128]
    __half * gdn_k_f16   = nullptr; // [ssm_v_local, B, 128] (decayed K for state update)
    __half * gdn_q_f16   = nullptr; // [ssm_v_local, B, 128] (exp(g_cum)-scaled Q)
    __half * gdn_m_f16   = nullptr; // [ssm_v_local, B/16, 16, 16]
    float *  gdn_gc_last = nullptr; // [ssm_v_local, B/16] exp(g_cum[tc-1]) per chunk

    float * attn_qkv    = nullptr; // [B, 4608]
    float * attn_q      = nullptr; // [B, attn_q_local * 256]
    float * attn_gate   = nullptr; // [B, attn_q_local * 256]
    float * attn_out    = nullptr; // [B, attn_q_local * 256]
    void *  attn_out_q8 = nullptr; // [B, attn_q_local * 256 / 32]
    float * split_o     = nullptr; // [4, attn_q_local, 32, 256]
    float * split_ml    = nullptr; // [4, attn_q_local, 32, 2]

    float *   idx_qk_out     = nullptr; // [B, 640]
    float *   idx_q          = nullptr; // [B, 512]
    float *   idx_scores     = nullptr; // [B, max_ctx / 4]
    int32_t * idx_sel_blocks = nullptr; // [B, 512]

    float *   moe_router_logits = nullptr; // [B, 256]
    int32_t * moe_top_ids       = nullptr; // [B, 8]
    float *   moe_top_wts       = nullptr; // [B, 8]
    int32_t * moe_exp_counts    = nullptr; // [256]
    int32_t * moe_exp_offsets   = nullptr; // [257]
    int32_t * moe_sorted_pairs  = nullptr; // [B * 8]
    int32_t * moe_work_tiles    = nullptr; // [kMoeMaxWorkTiles * 3]
    int32_t * moe_num_tiles     = nullptr; // [1]
    void *    moe_hidden_q8     = nullptr; // [B, 8, exp_ffn_local / 32]
    __half *  moe_down_slots    = nullptr; // [B, 8, 2048] (16 MiB, zero atomicAdd)

    float * shexp_gate_up = nullptr; // [B, 2 * shexp_ffn_local]
    void *  shexp_h_q8    = nullptr; // [B, shexp_ffn_local / 32]
    float * shexp_out     = nullptr; // [B, 2048]
    float * shexp_gate    = nullptr; // [B] sigmoid(dot(cur, shexp_gate_w))

    __half * partial_f16 = nullptr; // [B, 2048] local partial output before AR+HC combine

    // Vocab-sharded output & MTP scratch
    float *        logits     = nullptr; // [4, vocab_local]
    ArgmaxResult * d_argmax   = nullptr; // [4]
    TopKResult *   d_topk     = nullptr; // [4]
    float *        mtp_h_buf  = nullptr; // [4, 8192]
    void *         mtp_eh_q8  = nullptr; // [4 * 4, 4096 / 32]
    float *        mtp_res_hc = nullptr; // [4, 8192]
};

class Engine {
public:
    static constexpr int32_t kMaxBatch = 512;

    Engine() = default;
    ~Engine();

    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    bool init(const ModelWeights & weights, int32_t max_ctx = 131072, bool use_graphs = true, bool use_ar_q4 = false);
    void destroy();

    void reset();
    void clear_prefix_cache();
    void prepare_bench_context(int32_t target_pos);
    int32_t pos() const { return pos_; }
    int32_t max_ctx() const { return max_ctx_; }
    bool    has_mtp() const { return weights_ && weights_->has_mtp(); }

    int32_t prefill(const std::vector<int32_t> & tokens, std::vector<float> * last_logits = nullptr);
    int32_t prefill_from(const std::vector<int32_t> & tokens, int32_t start_offset,
                         std::vector<float> * last_logits = nullptr);

    // Single-token decode step (batch=1, static HIP graph if enabled).
    int32_t decode_step(int32_t token_id, std::vector<float> * logits_out = nullptr);
    void    profile_decode_step();
    void    profile_prefill_chunk(int32_t batch);

    std::vector<int32_t> generate(const std::vector<int32_t> & prompt_tokens,
                                  const SamplingParams & sp,
                                  const std::function<bool(int32_t)> & is_stop,
                                  const std::function<bool(int32_t)> & on_token,
                                  GenStats * stats = nullptr);

private:
    void run_hc_mix(int dev, const DeviceTensor & w_norm, const WTileMatrix & w_down_inj,
                    const WTileMatrix & w_up, int32_t batch, bool has_inject, float * res_hc_in,
                    bool skip_rmsnorm = false);
    void run_layer(int dev, const LayerWeights & lw, int32_t batch, uint32_t seq_off_base, bool is_mtp_block = false,
                   bool skip_attn_rmsnorm = false, const float * next_attn_hc_norm_w = nullptr);
    void run_trunk_dev(int dev, int32_t batch, bool use_params_tokens, bool compute_logits_all);
    void run_mtp_step_dev(int dev, int32_t batch, bool use_params_tokens, bool compute_logits);

    void capture_graphs();
    void destroy_graphs();

    void forward_batch(const int32_t * tokens, int32_t batch, bool sync_all_logits);
    void run_mtp_catchup_async(const int32_t * tokens, int32_t batch, int32_t start_mtp_pos);
    int32_t read_argmax_row(int32_t row) const;
    void build_dist_from_gpu(int32_t row, const SamplingParams & sp,
                             const std::vector<int32_t> & recent_tokens,
                             std::vector<int32_t> & ids_out,
                             std::vector<float> & probs_out);
    int32_t sample_from_gpu(int32_t row, const SamplingParams & sp, uint64_t & rng_state,
                            const std::vector<int32_t> & recent_tokens);

    const ModelWeights * weights_    = nullptr;
    int32_t              max_ctx_    = 131072;
    bool                 use_graphs_ = true;
    bool                 use_ar_q4_  = false;

    // Start position of the step being enqueued, or -1 when it is not known (graph capture).
    // Only sizes the indexer scoring grid; never affects results.
    int32_t              pos_hint_   = -1;

    std::array<GpuRuntime, 2> rt_;

    // Coherent mapped host memory for zero-host-sync BIA-TP AllReduce & Broadcast
    // Each buffer holds 4 ring slots of (1024 * 2048) FP16 = 16 MiB
    static constexpr size_t kArRingElems = 4ull * 1024ull * ModelConfig::kHiddenSize;
    std::array<__half *, 2>   ar_buf_f16_{};
    std::array<uint32_t *, 2> ar_flag_{};
    __half *                  bcast_buf_f16_   = nullptr;
    uint32_t *                bcast_flag_      = nullptr;
    uint32_t                  ar_seq_base_     = 1;
    uint32_t                  cur_ar_seq_base_ = 0;

    // Pinned host staging buffers
    uint16_t *                      h_ple_emb_bf16_ = nullptr; // [kMaxBatch * 2048]
    std::array<ArgmaxResult *, 2>   h_argmax_{};               // [4] per GPU
    std::array<TopKResult *, 2>     h_topk_{};                 // [4] per GPU
    float *                         h_cp_stage_     = nullptr; // [kCpStageFloats]
    static constexpr size_t kCpStageFloats = 1048576; // 4 MiB pinned staging for fast prefix checkpoint save/restore

    void staged_d2h(float * dst_host, const float * src_dev, size_t n_floats, hipStream_t stream);
    void staged_h2d(float * dst_dev, const float * src_host, size_t n_floats, hipStream_t stream);

    // Static dual-GPU HIP graphs for decode batch = 1..4, MTP draft B=1, and MTP catch-up B=1..3
    std::array<std::array<hipGraphExec_t, 2>, 5> decode_exec_{};
    std::array<hipGraphExec_t, 2>                mtp_draft_exec_{};
    std::array<std::array<hipGraphExec_t, 2>, 4> mtp_catchup_exec_{};
    bool                                         graphs_ready_ = false;

    void    save_checkpoint(int32_t mtp_h_offset = 0);
    int32_t try_restore_prefix(const std::vector<int32_t> & prompt);

    // Sequence state
    int32_t              pos_      = 0;
    int32_t              cur_slot_ = 0; // Active rollback slot (0..3)
    int32_t              mtp_pos_  = 0; // Next KV position for MTP blk.40
    std::vector<int32_t> token_history_;

    // Prefix cache state
    std::vector<int32_t>         kv_tokens_;
    std::vector<StateCheckpoint> checkpoints_;
    static constexpr size_t      kMaxCheckpoints = 24;
};

} // namespace qwen4
