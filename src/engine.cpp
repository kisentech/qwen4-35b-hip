#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "qwen4/engine.hpp"
#include "qwen4/hip_utils.hpp"
#include "qwen4/quants.hpp"

namespace qwen4 {

namespace {

inline uint64_t splitmix64(uint64_t & x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand_uniform(uint64_t & state) {
    return static_cast<float>(splitmix64(state) >> 40) * (1.0f / 16777216.0f);
}

template <typename T>
T * hip_alloc(size_t count) {
    T * p = nullptr;
    if (count == 0) return nullptr;
    HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
    return p;
}

void * hip_alloc_bytes(size_t bytes) {
    void * p = nullptr;
    if (bytes == 0) return nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    return p;
}

template <typename T>
void hip_free_ptr(T *& p) {
    if (p) {
        (void)hipFree(p);
        p = nullptr;
    }
}

void hip_free_void(void *& p) {
    if (p) {
        (void)hipFree(p);
        p = nullptr;
    }
}

// Adaptive MTP draft depth. The best depth depends on the text (three drafts are cheapest for
// code, where drafts are almost always accepted, and on prose the extra draft and the larger
// verify batch cost more than they return) and on the kernel speeds, so nothing is modelled:
// every cycle feeds its tokens and its wall time into an exponentially smoothed sum for the depth
// it ran at, and the depth with the best tokens per millisecond is used. Untried depths would
// never be learned, so every kProbeEvery-th cycle probes another depth, round-robin.
struct MtpDepthPolicy {
    static constexpr int    kMaxDepth   = 3;
    static constexpr double kAlpha      = 0.1;   // smoothing of tokens and milliseconds per depth
    static constexpr int    kProbeEvery = 8;     // every k-th cycle runs another depth
    static constexpr double kSwitchGain = 1.03;  // change depth only above this rate ratio

    double tok_ema[kMaxDepth + 1] = {};  // smoothed tokens per cycle, per depth (index 0 unused)
    double ms_ema [kMaxDepth + 1] = {};  // smoothed cycle wall time
    int    cycles   = 0;
    int    next_try = 1;                 // round-robin pointer of the probe cycles

    // Depth of the next cycle. The first cycle runs the maximum so that there is a measurement.
    int begin_cycle(int max_depth, int current) {
        if (cycles < 1) return max_depth;
        current = std::clamp(current, 1, max_depth);
        ++cycles;
        if (max_depth > 1 && cycles % kProbeEvery == 0) {
            do {
                next_try = next_try % max_depth + 1;
            } while (next_try == current);
            return next_try;
        }
        return choose(max_depth, current);
    }

    // Result of a cycle that ran at `depth` and produced `tokens` (accepted drafts + bonus).
    void end_cycle(int depth, int tokens, double cycle_ms) {
        if (cycles < 1) {
            // First measurement: seed every depth with it, so untried depths look as good as the
            // tried one until a probe says otherwise.
            for (int d = 1; d <= kMaxDepth; ++d) {
                tok_ema[d] = tokens;
                ms_ema[d]  = cycle_ms;
            }
            cycles = 1;
            return;
        }
        tok_ema[depth] = (1.0 - kAlpha) * tok_ema[depth] + kAlpha * tokens;
        ms_ema[depth]  = (1.0 - kAlpha) * ms_ema[depth]  + kAlpha * cycle_ms;
    }

    int choose(int max_depth, int current) const {
        current = std::clamp(current, 1, max_depth);
        int    best      = current;
        double cur_rate  = tok_ema[current] / std::max(ms_ema[current], 1e-9);
        double best_rate = cur_rate;
        for (int d = 1; d <= max_depth; ++d) {
            if (ms_ema[d] <= 0.0) continue;
            const double r = tok_ema[d] / ms_ema[d];
            if (r > best_rate) {
                best      = d;
                best_rate = r;
            }
        }
        return (best != current && best_rate > cur_rate * kSwitchGain) ? best : current;
    }
};

} // namespace

Engine::~Engine() {
    destroy();
}

void Engine::destroy_graphs() {
    for (int b = 1; b <= 4; ++b) {
        for (int dev = 0; dev < 2; ++dev) {
            if (decode_exec_[b][dev]) {
                (void)hipGraphExecDestroy(decode_exec_[b][dev]);
                decode_exec_[b][dev] = nullptr;
            }
        }
    }
    for (int dev = 0; dev < 2; ++dev) {
        if (mtp_draft_exec_[dev]) {
            (void)hipGraphExecDestroy(mtp_draft_exec_[dev]);
            mtp_draft_exec_[dev] = nullptr;
        }
        for (int k = 1; k <= 3; ++k) {
            if (mtp_catchup_exec_[k][dev]) {
                (void)hipGraphExecDestroy(mtp_catchup_exec_[k][dev]);
                mtp_catchup_exec_[k][dev] = nullptr;
            }
        }
    }
    graphs_ready_ = false;
}

void Engine::destroy() {
    destroy_graphs();

    for (int dev = 0; dev < 2; ++dev) {
        auto & rt = rt_[dev];
        if (rt.stream) {
            (void)hipSetDevice(dev);
            (void)hipStreamSynchronize(rt.stream);
        }
        (void)hipSetDevice(dev);
        hip_free_ptr(rt.d_params);
        hip_free_ptr(rt.d_tokens);
        hip_free_ptr(rt.d_arrival);
        hip_free_ptr(rt.d_router_arrival);
        hip_free_ptr(rt.d_gdn_arrival);
        hip_free_ptr(rt.d_ar_local_flag);
        hip_free_ptr(rt.d_lm_scratch);
        hip_free_ptr(rt.k_cache);
        hip_free_ptr(rt.v_cache);
        hip_free_ptr(rt.idx_k_raw_ring);
        hip_free_ptr(rt.idx_k_pool_cache);
        hip_free_ptr(rt.conv_state_slots);
        hip_free_ptr(rt.ssm_state_slots);
        hip_free_ptr(rt.ple_state_slots);
        hip_free_ptr(rt.mtp_k_cache);
        hip_free_ptr(rt.mtp_v_cache);
        hip_free_ptr(rt.mtp_idx_k_raw_ring);
        hip_free_ptr(rt.mtp_idx_k_pool_cache);

        hip_free_ptr(rt.res_hc);
        hip_free_ptr(rt.tok_embd);
        hip_free_ptr(rt.ple_emb_bf16);
        hip_free_ptr(rt.ple_kv_out);
        hip_free_ptr(rt.ple_gated);
        hip_free_ptr(rt.ple_normed);

        hip_free_ptr(rt.hc_xn);
        hip_free_void(rt.hc_xn_q8);
        hip_free_ptr(rt.hc_lo_inj);
        hip_free_ptr(rt.hc_lo_partials);
        hip_free_void(rt.hc_lo_q8);
        hip_free_ptr(rt.hc_gate);
        hip_free_ptr(rt.cur);
        hip_free_void(rt.cur_q8);

        hip_free_ptr(rt.attn_qkvz_ba);
        hip_free_ptr(rt.ssm_conv_out);
        hip_free_ptr(rt.ssm_gate);
        hip_free_ptr(rt.ssm_beta);
        hip_free_ptr(rt.ssm_out);
        hip_free_void(rt.ssm_out_q8);
        hip_free_ptr(rt.gdn_w_f16);
        hip_free_ptr(rt.gdn_u_f16);
        hip_free_ptr(rt.gdn_k_f16);
        hip_free_ptr(rt.gdn_q_f16);
        hip_free_ptr(rt.gdn_m_f16);
        hip_free_ptr(rt.gdn_gc_last);

        hip_free_ptr(rt.attn_qkv);
        hip_free_ptr(rt.attn_q);
        hip_free_ptr(rt.attn_gate);
        hip_free_ptr(rt.attn_out);
        hip_free_void(rt.attn_out_q8);
        hip_free_ptr(rt.split_o);
        hip_free_ptr(rt.split_ml);

        hip_free_ptr(rt.idx_qk_out);
        hip_free_ptr(rt.idx_q);
        hip_free_ptr(rt.idx_scores);
        hip_free_ptr(rt.idx_sel_blocks);

        hip_free_ptr(rt.moe_router_logits);
        hip_free_ptr(rt.moe_top_ids);
        hip_free_ptr(rt.moe_top_wts);
        hip_free_ptr(rt.moe_exp_counts);
        hip_free_ptr(rt.moe_exp_offsets);
        hip_free_ptr(rt.moe_sorted_pairs);
        hip_free_ptr(rt.moe_work_tiles);
        hip_free_ptr(rt.moe_num_tiles);
        hip_free_void(rt.moe_hidden_q8);
        hip_free_ptr(rt.moe_down_slots);

        hip_free_ptr(rt.shexp_gate_up);
        hip_free_void(rt.shexp_h_q8);
        hip_free_ptr(rt.shexp_out);
        hip_free_ptr(rt.shexp_gate);

        hip_free_ptr(rt.partial_f16);
        hip_free_ptr(rt.logits);
        hip_free_ptr(rt.d_argmax);
        hip_free_ptr(rt.d_topk);
        hip_free_ptr(rt.mtp_h_buf);
        hip_free_void(rt.mtp_eh_q8);
        hip_free_ptr(rt.mtp_res_hc);

        if (rt.ar_pack_ev) { (void)hipEventDestroy(rt.ar_pack_ev); rt.ar_pack_ev = nullptr; }
        for (int i = 0; i < 4; ++i) {
            if (rt.ar_tx_ev[i]) { (void)hipEventDestroy(rt.ar_tx_ev[i]); rt.ar_tx_ev[i] = nullptr; }
        }
        hip_free_ptr(rt.ar_local_pack);
        if (rt.copy_stream) {
            (void)hipStreamDestroy(rt.copy_stream);
            rt.copy_stream = nullptr;
        }
        if (rt.stream) {
            (void)hipStreamDestroy(rt.stream);
            rt.stream = nullptr;
        }
    }

    for (int dev = 0; dev < 2; ++dev) {
        if (ar_buf_f16_[dev]) { (void)hipHostFree(ar_buf_f16_[dev]); ar_buf_f16_[dev] = nullptr; }
        if (ar_flag_[dev])    { (void)hipHostFree(ar_flag_[dev]);    ar_flag_[dev]    = nullptr; }
        if (h_argmax_[dev])   { (void)hipHostFree(h_argmax_[dev]);   h_argmax_[dev]   = nullptr; }
        if (h_topk_[dev])     { (void)hipHostFree(h_topk_[dev]);     h_topk_[dev]     = nullptr; }
    }
    if (bcast_buf_f16_)  { (void)hipHostFree(bcast_buf_f16_);  bcast_buf_f16_  = nullptr; }
    if (bcast_flag_)     { (void)hipHostFree(bcast_flag_);     bcast_flag_     = nullptr; }
    if (h_ple_emb_bf16_) { (void)hipHostFree(h_ple_emb_bf16_); h_ple_emb_bf16_ = nullptr; }
    if (h_cp_stage_)     { (void)hipHostFree(h_cp_stage_);     h_cp_stage_     = nullptr; }

    weights_ = nullptr;
}

bool Engine::init(const ModelWeights & weights, int32_t max_ctx, bool use_graphs, bool use_ar_q4) {
    destroy();
    weights_    = &weights;
    max_ctx_    = ((max_ctx + 3) / 4) * 4;
    use_graphs_ = use_graphs;
    use_ar_q4_  = use_ar_q4;

    const auto & plan = weights.plan();
    const size_t B    = static_cast<size_t>(kMaxBatch);
    const size_t max_pools = static_cast<size_t>(max_ctx_ / ModelConfig::kIndexerKPool);

    // Coherent mapped host memory for dual-GPU AllReduce & Broadcast
    HIP_CHECK(hipSetDevice(0));
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipHostMalloc(&ar_buf_f16_[dev], kArRingElems * sizeof(__half),
                                hipHostMallocMapped | hipHostMallocCoherent));
        HIP_CHECK(hipHostMalloc(&ar_flag_[dev], sizeof(uint32_t),
                                hipHostMallocMapped | hipHostMallocCoherent));
        *ar_flag_[dev] = 0;
        HIP_CHECK(hipHostMalloc(&h_argmax_[dev], 4 * sizeof(ArgmaxResult), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_topk_[dev],   4 * sizeof(TopKResult),   hipHostMallocDefault));
    }
    HIP_CHECK(hipHostMalloc(&bcast_buf_f16_, kArRingElems * sizeof(__half),
                            hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(&bcast_flag_, sizeof(uint32_t),
                            hipHostMallocMapped | hipHostMallocCoherent));
    *bcast_flag_ = 0;
    ar_seq_base_ = 1;

    HIP_CHECK(hipHostMalloc(&h_ple_emb_bf16_, B * ModelConfig::kHiddenSize * sizeof(uint16_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_cp_stage_, kCpStageFloats * sizeof(float), hipHostMallocDefault));

    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        rt.device_id = dev;
        HIP_CHECK(hipStreamCreateWithFlags(&rt.stream, hipStreamNonBlocking));
        HIP_CHECK(hipStreamCreateWithFlags(&rt.copy_stream, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&rt.ar_pack_ev, hipEventDisableTiming));
        for (int i = 0; i < 4; ++i) {
            HIP_CHECK(hipEventCreateWithFlags(&rt.ar_tx_ev[i], hipEventDisableTiming));
        }
        rt.ar_local_pack = hip_alloc<uint8_t>(4ull * 2ull * 1024ull * 1024ull);

        rt.ssm_k_local   = plan.ssm_k_heads[dev];
        rt.ssm_v_local   = plan.ssm_v_heads(dev);
        rt.ssm_conv_dim  = 2 * rt.ssm_k_local * ModelConfig::kSsmStateSize + rt.ssm_v_local * ModelConfig::kSsmStateSize;
        rt.attn_q_local  = plan.attn_q_heads(dev);
        rt.attn_kv_local = plan.attn_kv_heads[dev];
        rt.exp_ffn_local   = plan.exp_ffn[dev];
        rt.shexp_ffn_local = plan.shexp_ffn[dev];
        rt.vocab_local     = plan.vocab_rows[dev];
        rt.vocab_offset  = plan.vocab_offset(dev);

        rt.n_full_trunk   = 0;
        rt.n_linear_trunk = 0;
        rt.layer_to_local.fill(-1);
        for (int32_t l = 0; l < ModelConfig::kNumLayers; ++l) {
            if (ModelConfig::is_full_attn(l)) {
                rt.layer_to_local[l] = rt.n_full_trunk++;
            } else {
                rt.layer_to_local[l] = rt.n_linear_trunk++;
            }
        }

        rt.d_params = hip_alloc<StepParams>(1);
        rt.d_tokens = hip_alloc<int32_t>(B);
        rt.d_arrival = hip_alloc<int32_t>(1);
        HIP_CHECK(hipMemsetAsync(rt.d_arrival, 0, sizeof(int32_t), rt.stream));
        rt.d_router_arrival = hip_alloc<int32_t>(4);
        HIP_CHECK(hipMemsetAsync(rt.d_router_arrival, 0, 4 * sizeof(int32_t), rt.stream));
        rt.d_gdn_arrival = hip_alloc<int32_t>(ModelConfig::kSsmNumVHeads);
        HIP_CHECK(hipMemsetAsync(rt.d_gdn_arrival, 0, ModelConfig::kSsmNumVHeads * sizeof(int32_t), rt.stream));
        rt.d_ar_local_flag = hip_alloc<uint32_t>(1);
        HIP_CHECK(hipMemsetAsync(rt.d_ar_local_flag, 0, sizeof(uint32_t), rt.stream));
        rt.d_lm_scratch = hip_alloc<LmReduceScratch>(4);
        HIP_CHECK(hipMemsetAsync(rt.d_lm_scratch, 0, 4 * sizeof(LmReduceScratch), rt.stream));

        // KV & QSA caches (10 trunk full-attn layers, 1 KV head per GPU)
        const size_t kv_layer_elems = static_cast<size_t>(max_ctx_) * rt.attn_kv_local * ModelConfig::kHeadDim;
        rt.k_cache          = hip_alloc<__half>(static_cast<size_t>(rt.n_full_trunk) * kv_layer_elems);
        rt.v_cache          = hip_alloc<__half>(static_cast<size_t>(rt.n_full_trunk) * kv_layer_elems);
        rt.idx_k_raw_ring   = hip_alloc<__half>(static_cast<size_t>(rt.n_full_trunk) * kIdxRawRingSize * ModelConfig::kIndexerHeadDim);
        rt.idx_k_pool_cache = hip_alloc<__half>(static_cast<size_t>(rt.n_full_trunk) * max_pools * ModelConfig::kIndexerHeadDim);

        // 4-slot recurrent states (30 linear layers + PLE)
        rt.conv_slot_stride = static_cast<size_t>(rt.n_linear_trunk) * rt.ssm_conv_dim * (ModelConfig::kSsmConvKernel - 1);
        rt.ssm_slot_stride  = static_cast<size_t>(rt.n_linear_trunk) * rt.ssm_v_local * ModelConfig::kSsmStateSize * ModelConfig::kSsmStateSize;
        rt.conv_state_slots = hip_alloc<float>(4 * rt.conv_slot_stride);
        rt.ssm_state_slots  = hip_alloc<float>(4 * rt.ssm_slot_stride);

        rt.ple_slot_stride  = static_cast<size_t>(ModelConfig::kHcDim) * ModelConfig::kPleConvHist;
        rt.ple_state_slots  = hip_alloc<float>(4 * rt.ple_slot_stride);

        // MTP blk.40 caches
        if (weights.has_mtp()) {
            rt.mtp_k_cache          = hip_alloc<__half>(kv_layer_elems);
            rt.mtp_v_cache          = hip_alloc<__half>(kv_layer_elems);
            rt.mtp_idx_k_raw_ring   = hip_alloc<__half>(static_cast<size_t>(kIdxRawRingSize) * ModelConfig::kIndexerHeadDim);
            rt.mtp_idx_k_pool_cache = hip_alloc<__half>(max_pools * ModelConfig::kIndexerHeadDim);
        }

        // Scratch workspace
        rt.res_hc        = hip_alloc<float>(B * ModelConfig::kHcDim);
        rt.tok_embd      = hip_alloc<float>(B * ModelConfig::kHiddenSize);
        rt.ple_emb_bf16  = hip_alloc<uint16_t>(B * ModelConfig::kHiddenSize);
        rt.ple_kv_out    = hip_alloc<float>(B * (ModelConfig::kHcDim + ModelConfig::kHiddenSize));
        rt.ple_gated     = hip_alloc<float>(B * ModelConfig::kHcDim);
        rt.ple_normed    = hip_alloc<float>(B * ModelConfig::kHcDim);

        rt.hc_xn          = hip_alloc<float>(B * ModelConfig::kHcDim);
        rt.hc_xn_q8       = hip_alloc_bytes(B * (ModelConfig::kHcDim / QK8_0) * sizeof(block_q8_1));
        rt.hc_lo_inj      = hip_alloc<float>(B * (ModelConfig::kHcLowRank + ModelConfig::kHcCount));
        rt.hc_lo_partials = hip_alloc<float>(4ull * 8ull * (ModelConfig::kHcLowRank + ModelConfig::kHcCount));
        rt.hc_lo_q8       = hip_alloc_bytes(B * (ModelConfig::kHcLowRank / QK8_0) * sizeof(block_q8_1));
        rt.hc_gate       = hip_alloc<float>(B * ModelConfig::kHcDim);
        rt.cur           = hip_alloc<float>(B * ModelConfig::kHiddenSize);
        rt.cur_q8        = hip_alloc_bytes(B * (ModelConfig::kHiddenSize / QK8_0) * sizeof(block_q8_1));

        const int32_t ssm_qkvz_ba_rows = rt.ssm_conv_dim + rt.ssm_v_local * ModelConfig::kSsmStateSize + 2 * rt.ssm_v_local;
        rt.attn_qkvz_ba  = hip_alloc<float>(B * ssm_qkvz_ba_rows);
        rt.ssm_conv_out  = hip_alloc<float>(B * rt.ssm_conv_dim);
        rt.ssm_gate      = hip_alloc<float>(B * rt.ssm_v_local);
        rt.ssm_beta      = hip_alloc<float>(B * rt.ssm_v_local);
        rt.ssm_out       = hip_alloc<float>(B * rt.ssm_v_local * ModelConfig::kSsmStateSize);
        rt.ssm_out_q8    = hip_alloc_bytes(B * (rt.ssm_v_local * ModelConfig::kSsmStateSize / QK8_0) * sizeof(block_q8_1));
        const size_t gdn_max_chunks = (B + 15) / 16;
        rt.gdn_w_f16     = hip_alloc<__half>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks * 16 * ModelConfig::kSsmStateSize);
        rt.gdn_u_f16     = hip_alloc<__half>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks * 16 * ModelConfig::kSsmStateSize);
        rt.gdn_k_f16     = hip_alloc<__half>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks * 16 * ModelConfig::kSsmStateSize);
        rt.gdn_q_f16     = hip_alloc<__half>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks * 16 * ModelConfig::kSsmStateSize);
        rt.gdn_m_f16     = hip_alloc<__half>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks * 16 * 16);
        rt.gdn_gc_last   = hip_alloc<float>(static_cast<size_t>(rt.ssm_v_local) * gdn_max_chunks);

        const int32_t attn_qkv_rows = rt.attn_q_local * ModelConfig::kHeadDim * 2 + 2 * rt.attn_kv_local * ModelConfig::kHeadDim;
        rt.attn_qkv      = hip_alloc<float>(B * attn_qkv_rows);
        rt.attn_q        = hip_alloc<float>(B * rt.attn_q_local * ModelConfig::kHeadDim);
        rt.attn_gate     = hip_alloc<float>(B * rt.attn_q_local * ModelConfig::kHeadDim);
        rt.attn_out      = hip_alloc<float>(B * rt.attn_q_local * ModelConfig::kHeadDim);
        rt.attn_out_q8   = hip_alloc_bytes(B * (rt.attn_q_local * ModelConfig::kHeadDim / QK8_0) * sizeof(block_q8_1));
        rt.split_o       = hip_alloc<float>(4ull * rt.attn_q_local * kFlashDecodeSplits * ModelConfig::kHeadDim);
        rt.split_ml      = hip_alloc<float>(4ull * rt.attn_q_local * kFlashDecodeSplits * 2);

        rt.idx_qk_out     = hip_alloc<float>(B * (ModelConfig::kIndexerHeads + 1) * ModelConfig::kIndexerHeadDim);
        rt.idx_q          = hip_alloc<float>(B * ModelConfig::kIndexerHeads * ModelConfig::kIndexerHeadDim);
        rt.idx_scores     = hip_alloc<float>(B * max_pools);
        rt.idx_sel_blocks = hip_alloc<int32_t>(B * ModelConfig::kIndexerTopPools);

        rt.moe_router_logits = hip_alloc<float>(B * ModelConfig::kNumExperts);
        rt.moe_top_ids       = hip_alloc<int32_t>(B * ModelConfig::kNumExpertsUsed);
        rt.moe_top_wts       = hip_alloc<float>(B * ModelConfig::kNumExpertsUsed);
        rt.moe_exp_counts    = hip_alloc<int32_t>(ModelConfig::kNumExperts);
        rt.moe_exp_offsets   = hip_alloc<int32_t>(ModelConfig::kNumExperts + 1);
        rt.moe_sorted_pairs  = hip_alloc<int32_t>(B * ModelConfig::kNumExpertsUsed);
        rt.moe_work_tiles    = hip_alloc<int32_t>(kMoeMaxWorkTiles * 3);
        rt.moe_num_tiles     = hip_alloc<int32_t>(1);
        const int32_t moe_hidden_ffn = (dev == 1 && weights.has_host_moe()) ? ModelConfig::kExpertFFN : rt.exp_ffn_local;
        rt.moe_hidden_q8     = hip_alloc_bytes(B * ModelConfig::kNumExpertsUsed * (moe_hidden_ffn / QK8_0) * sizeof(block_q8_1));
        rt.moe_down_slots    = hip_alloc<__half>(B * ModelConfig::kNumExpertsUsed * ModelConfig::kHiddenSize);

        if (rt.shexp_ffn_local > 0) {
            rt.shexp_gate_up = hip_alloc<float>(B * 2 * rt.shexp_ffn_local);
            rt.shexp_h_q8    = hip_alloc_bytes(B * (rt.shexp_ffn_local / QK8_0) * sizeof(block_q8_1));
            rt.shexp_out     = hip_alloc<float>(B * ModelConfig::kHiddenSize);
            rt.shexp_gate    = hip_alloc<float>(B);
        }

        rt.partial_f16 = hip_alloc<__half>(B * ModelConfig::kHiddenSize);
        rt.logits      = hip_alloc<float>(4ull * rt.vocab_local);
        rt.d_argmax    = hip_alloc<ArgmaxResult>(4);
        rt.d_topk      = hip_alloc<TopKResult>(4);

        if (weights.has_mtp()) {
            rt.mtp_h_buf  = hip_alloc<float>(4ull * ModelConfig::kHcDim);
            rt.mtp_eh_q8  = hip_alloc_bytes(4ull * ModelConfig::kHcCount * (2 * ModelConfig::kHiddenSize / QK8_0) * sizeof(block_q8_1));
            rt.mtp_res_hc = hip_alloc<float>(4ull * ModelConfig::kHcDim);
        }

        size_t free_b = 0, total_b = 0;
        HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
        std::fprintf(stderr, "[engine] GPU %d ready (max_ctx=%d, free=%.2f GiB / %.2f GiB = %.0f MiB spare)\n",
                     dev, max_ctx_,
                     static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(free_b) / (1024.0 * 1024.0));
    }

    reset();
    if (use_graphs_) {
        capture_graphs();
    }
    return true;
}

void Engine::reset() {
    pos_      = 0;
    cur_slot_ = 0;
    mtp_pos_  = 0;
    token_history_.clear();

    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        HIP_CHECK(hipMemsetAsync(rt.conv_state_slots, 0, 4 * rt.conv_slot_stride * sizeof(float), rt.stream));
        HIP_CHECK(hipMemsetAsync(rt.ssm_state_slots,  0, 4 * rt.ssm_slot_stride  * sizeof(float), rt.stream));
        HIP_CHECK(hipMemsetAsync(rt.ple_state_slots,  0, 4 * rt.ple_slot_stride  * sizeof(float), rt.stream));
        HIP_CHECK(hipMemsetAsync(rt.idx_k_raw_ring,   0,
                                 static_cast<size_t>(rt.n_full_trunk) * kIdxRawRingSize * ModelConfig::kIndexerHeadDim * sizeof(__half),
                                 rt.stream));
        if (rt.mtp_idx_k_raw_ring) {
            HIP_CHECK(hipMemsetAsync(rt.mtp_idx_k_raw_ring, 0,
                                     static_cast<size_t>(kIdxRawRingSize) * ModelConfig::kIndexerHeadDim * sizeof(__half),
                                     rt.stream));
        }
        HIP_CHECK(hipStreamSynchronize(rt.stream));
    }
}

void Engine::clear_prefix_cache() {
    kv_tokens_.clear();
    checkpoints_.clear();
}

void Engine::prepare_bench_context(int32_t target_pos) {
    reset();
    clear_prefix_cache();
    if (target_pos <= 0 || target_pos >= max_ctx_ - 4) return;
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        const size_t kv_bytes = static_cast<size_t>(rt.n_full_trunk) * max_ctx_ * rt.attn_kv_local * ModelConfig::kHeadDim * sizeof(__half);
        const size_t pool_bytes = static_cast<size_t>(rt.n_full_trunk) * (max_ctx_ / 4) * ModelConfig::kIndexerHeadDim * sizeof(__half);
        HIP_CHECK(hipMemsetAsync(rt.k_cache, 0x38, kv_bytes, rt.stream));
        HIP_CHECK(hipMemsetAsync(rt.v_cache, 0x38, kv_bytes, rt.stream));
        HIP_CHECK(hipMemsetAsync(rt.idx_k_pool_cache, 0x38, pool_bytes, rt.stream));
        HIP_CHECK(hipStreamSynchronize(rt.stream));
    }
    pos_ = target_pos;
    token_history_.assign(static_cast<size_t>(target_pos), 100);
}

void Engine::staged_d2h(float * dst_host, const float * src_dev, size_t n_floats, hipStream_t stream) {
    size_t off = 0;
    while (off < n_floats) {
        const size_t chunk = std::min(kCpStageFloats, n_floats - off);
        HIP_CHECK(hipMemcpyAsync(h_cp_stage_, src_dev + off, chunk * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        std::memcpy(dst_host + off, h_cp_stage_, chunk * sizeof(float));
        off += chunk;
    }
}

void Engine::staged_h2d(float * dst_dev, const float * src_host, size_t n_floats, hipStream_t stream) {
    size_t off = 0;
    while (off < n_floats) {
        const size_t chunk = std::min(kCpStageFloats, n_floats - off);
        std::memcpy(h_cp_stage_, src_host + off, chunk * sizeof(float));
        HIP_CHECK(hipMemcpyAsync(dst_dev + off, h_cp_stage_, chunk * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        off += chunk;
    }
}

void Engine::save_checkpoint(int32_t mtp_h_offset) {
    StateCheckpoint cp;
    cp.tokens = token_history_;
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        cp.conv_state[dev].resize(rt.conv_slot_stride);
        cp.ssm_state[dev].resize(rt.ssm_slot_stride);
        cp.ple_state[dev].resize(rt.ple_slot_stride);
        staged_d2h(cp.conv_state[dev].data(), rt.conv_state_slots + static_cast<size_t>(cur_slot_) * rt.conv_slot_stride, rt.conv_slot_stride, rt.stream);
        staged_d2h(cp.ssm_state[dev].data(),  rt.ssm_state_slots  + static_cast<size_t>(cur_slot_) * rt.ssm_slot_stride,  rt.ssm_slot_stride,  rt.stream);
        staged_d2h(cp.ple_state[dev].data(),  rt.ple_state_slots  + static_cast<size_t>(cur_slot_) * rt.ple_slot_stride,  rt.ple_slot_stride,  rt.stream);
        if (rt.mtp_h_buf) {
            cp.mtp_h_last[dev].resize(ModelConfig::kHcDim);
            staged_d2h(cp.mtp_h_last[dev].data(), rt.mtp_h_buf + static_cast<size_t>(mtp_h_offset) * ModelConfig::kHcDim, ModelConfig::kHcDim, rt.stream);
        }
    }
    if (checkpoints_.size() >= kMaxCheckpoints) {
        checkpoints_.erase(checkpoints_.begin());
    }
    checkpoints_.push_back(std::move(cp));
}

int32_t Engine::try_restore_prefix(const std::vector<int32_t> & prompt) {
    if (prompt.size() < 2 || checkpoints_.empty() || kv_tokens_.empty()) return 0;
    size_t kv_lcp = 0;
    const size_t max_cmp = std::min(prompt.size() - 1, kv_tokens_.size());
    while (kv_lcp < max_cmp && prompt[kv_lcp] == kv_tokens_[kv_lcp]) ++kv_lcp;
    if (kv_lcp == 0) return 0;

    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < checkpoints_.size(); ++i) {
        const auto & cp = checkpoints_[i];
        if (cp.tokens.size() <= kv_lcp && cp.tokens.size() > best_len) {
            bool match = true;
            for (size_t j = 0; j < cp.tokens.size(); ++j) {
                if (cp.tokens[j] != prompt[j]) { match = false; break; }
            }
            if (match) {
                best_len = cp.tokens.size();
                best_idx = static_cast<int>(i);
            }
        }
    }
    if (best_idx < 0 || best_len == 0) return 0;

    const auto & cp = checkpoints_[best_idx];
    pos_      = static_cast<int32_t>(best_len);
    cur_slot_ = 0;
    mtp_pos_  = 0;
    token_history_.assign(prompt.begin(), prompt.begin() + best_len);

    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        staged_h2d(rt.conv_state_slots, cp.conv_state[dev].data(), rt.conv_slot_stride, rt.stream);
        staged_h2d(rt.ssm_state_slots,  cp.ssm_state[dev].data(),  rt.ssm_slot_stride,  rt.stream);
        staged_h2d(rt.ple_state_slots,  cp.ple_state[dev].data(),  rt.ple_slot_stride,  rt.stream);
        if (rt.mtp_h_buf && !cp.mtp_h_last[dev].empty()) {
            staged_h2d(rt.mtp_h_buf, cp.mtp_h_last[dev].data(), ModelConfig::kHcDim, rt.stream);
        }
    }
    return static_cast<int32_t>(best_len);
}

// ============================================================================
// BIA-TP Core Forward Building Blocks
// ============================================================================

void Engine::run_hc_mix(int dev, const DeviceTensor & w_norm, const WTileMatrix & w_down_inj,
                        const WTileMatrix & w_up, int32_t batch, bool has_inject, float * res_hc_in,
                        bool skip_rmsnorm) {
    auto & rt = rt_[dev];
    const float inv_hc = 1.0f / static_cast<float>(ModelConfig::kHcCount);
    const int32_t inj_stride = has_inject ? (ModelConfig::kHcLowRank + ModelConfig::kHcCount) : ModelConfig::kHcLowRank;

    if (!skip_rmsnorm) {
        launch_hc_grouped_rmsnorm_q8_1(res_hc_in, static_cast<const float *>(w_norm.ptr),
                                       rt.hc_xn, rt.hc_xn_q8,
                                       ModelConfig::kHiddenSize, ModelConfig::kHcCount, ModelConfig::kRmsEps,
                                       batch, rt.stream);
    }

    if (batch <= 4) {
        constexpr int32_t kSplitK = 8;
        launch_wtile_matmul_splitk_partials(w_down_inj, rt.hc_xn_q8, rt.hc_lo_partials, kSplitK, batch, rt.stream);
        launch_wtile_hc_up_from_partials(w_up, rt.hc_lo_partials, rt.hc_lo_inj, rt.hc_gate,
                                         inj_stride, has_inject, inv_hc, kSplitK, batch, rt.stream);
    } else {
        launch_wtile_matmul(w_down_inj, rt.hc_xn_q8, rt.hc_lo_inj, nullptr, batch, rt.stream);
        launch_hc_lo_silu_q8_1(rt.hc_lo_inj, rt.hc_lo_q8, inj_stride, ModelConfig::kHcLowRank, inv_hc, batch, rt.stream);
        launch_wtile_matmul(w_up, rt.hc_lo_q8, rt.hc_gate, nullptr, batch, rt.stream);
    }

    launch_hc_gate_mean_q8_1(rt.hc_xn, rt.hc_gate, rt.cur, rt.cur_q8,
                             ModelConfig::kHiddenSize, ModelConfig::kHcCount, batch, rt.stream);
}

void Engine::run_layer(int dev, const LayerWeights & lw, int32_t batch, uint32_t seq_off_base, bool is_mtp_block,
                       bool skip_attn_rmsnorm, const float * next_attn_hc_norm_w) {
    auto & rt = rt_[dev];
    const int peer = 1 - dev;
    const float inv_hc = 1.0f / static_cast<float>(ModelConfig::kHcCount);
    const int32_t inj_stride = ModelConfig::kHcLowRank + ModelConfig::kHcCount;
    float * res_hc_ptr = is_mtp_block ? rt.mtp_res_hc : rt.res_hc;

    // 1. Optional Layer-1 PLE (replicated on both GPUs -> zero AR!)
    if (lw.is_ple && !is_mtp_block) {
        launch_gemv_bf16(lw.ple_kv, rt.ple_emb_bf16, /*x_is_bf16=*/true, rt.ple_kv_out, batch, rt.stream);
        launch_ple_gate_norm_fused(rt.ple_kv_out, res_hc_ptr,
                                   static_cast<const float *>(lw.ple_norm_key.ptr),
                                   static_cast<const float *>(lw.ple_norm_query.ptr),
                                   static_cast<const float *>(lw.ple_norm_conv.ptr),
                                   rt.ple_gated, rt.ple_normed,
                                   ModelConfig::kHiddenSize, ModelConfig::kHcCount, ModelConfig::kRmsEps,
                                   batch, rt.stream);
        launch_ple_conv1d_silu_add_slots(rt.ple_normed, static_cast<const __half *>(lw.ple_conv1d.ptr),
                                         rt.ple_state_slots, rt.ple_slot_stride,
                                         rt.ple_gated, res_hc_ptr,
                                         ModelConfig::kHcDim, rt.d_params, batch, rt.stream);
    }

    // 2. Attention Hyper-Connection pre-mix (replicated)
    run_hc_mix(dev, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, batch, /*has_inject=*/true, res_hc_ptr, skip_attn_rmsnorm);

    // 3. Attention (Full QSA or Linear Gated DeltaNet) -> rt.partial_f16 [batch, 2048]
    if (lw.is_full_attn) {
        const int32_t local_idx = is_mtp_block ? 0 : rt.layer_to_local[lw.layer_idx];
        const size_t kv_stride_layer   = static_cast<size_t>(max_ctx_) * rt.attn_kv_local * ModelConfig::kHeadDim;
        const size_t raw_stride_layer  = static_cast<size_t>(kIdxRawRingSize) * ModelConfig::kIndexerHeadDim;
        const size_t pool_stride_layer = static_cast<size_t>(max_ctx_ / ModelConfig::kIndexerKPool) * ModelConfig::kIndexerHeadDim;

        __half * k_cache_l   = is_mtp_block ? rt.mtp_k_cache          : (rt.k_cache + local_idx * kv_stride_layer);
        __half * v_cache_l   = is_mtp_block ? rt.mtp_v_cache          : (rt.v_cache + local_idx * kv_stride_layer);
        __half * idx_raw_l   = is_mtp_block ? rt.mtp_idx_k_raw_ring   : (rt.idx_k_raw_ring + local_idx * raw_stride_layer);
        __half * idx_pool_l  = is_mtp_block ? rt.mtp_idx_k_pool_cache : (rt.idx_k_pool_cache + local_idx * pool_stride_layer);

        // 3a. QSA Indexer (replicated, BF16). Only the pools that exist at this position are scored.
        const int32_t max_pools = max_ctx_ / ModelConfig::kIndexerKPool;
        const int32_t vis_pools = (pos_hint_ >= 0)
            ? std::min(max_pools, (pos_hint_ + batch) >> 2)
            : max_pools;
        launch_gemv_bf16(lw.index_qk_proj, rt.cur, /*x_is_bf16=*/false, rt.idx_qk_out, batch, rt.stream);
        launch_qsa_idx_prep_fused(rt.idx_qk_out,
                                  static_cast<const float *>(lw.index_q_norm.ptr),
                                  static_cast<const float *>(lw.index_k_norm.ptr),
                                  rt.idx_q, idx_raw_l, idx_pool_l,
                                  rt.d_params, ModelConfig::kRmsEps, batch, rt.stream);
        launch_qsa_score_top512(rt.idx_q, idx_pool_l, rt.idx_scores, rt.idx_sel_blocks,
                                rt.d_params, max_pools, vis_pools, batch, rt.stream);

        // 3b. Fused QKV projection + norm/RoPE/cache-write
        launch_wtile_matmul(lw.attn_qkv, rt.cur_q8, rt.attn_qkv, nullptr, batch, rt.stream);
        launch_full_attn_prep_fused(rt.attn_qkv,
                                    static_cast<const float *>(lw.attn_q_norm.ptr),
                                    static_cast<const float *>(lw.attn_k_norm.ptr),
                                    rt.attn_q, rt.attn_gate, k_cache_l, v_cache_l,
                                    rt.attn_q_local, rt.attn_kv_local,
                                    rt.d_params, ModelConfig::kRmsEps, batch, rt.stream);

        // 3c. GQA Sparse Attention (decode split-K for batch <= 4, prefill for batch > 4)
        if (batch <= 4) {
            launch_gqa_attn_qsa_decode_gated(rt.attn_q, rt.attn_gate, k_cache_l, v_cache_l, rt.idx_sel_blocks,
                                             rt.split_o, rt.split_ml, rt.attn_out,
                                             rt.attn_q_local, rt.attn_kv_local, rt.d_params, batch, rt.stream);
        } else {
            launch_gqa_attn_qsa_prefill_gated(rt.attn_q, rt.attn_gate, k_cache_l, v_cache_l, rt.idx_sel_blocks,
                                               rt.attn_out,
                                               rt.attn_q_local, rt.attn_kv_local, rt.d_params, batch, rt.stream);
        }

        // 3d. Col-sharded O projection -> FP16 partial
        launch_quantize_q8_1(rt.attn_out, rt.attn_out_q8, rt.attn_q_local * ModelConfig::kHeadDim, batch, rt.stream);
        launch_wtile_matmul(lw.attn_output, rt.attn_out_q8, nullptr, rt.partial_f16, batch, rt.stream);
    } else {
        // Linear Attention / Gated DeltaNet (sharded 10:6 K-heads = 20:12 V-heads)
        const int32_t local_idx = rt.layer_to_local[lw.layer_idx];
        const size_t conv_layer_off = static_cast<size_t>(local_idx) * rt.ssm_conv_dim * (ModelConfig::kSsmConvKernel - 1);
        const size_t ssm_layer_off  = static_cast<size_t>(local_idx) * rt.ssm_v_local * ModelConfig::kSsmStateSize * ModelConfig::kSsmStateSize;
        const int32_t z_offset     = rt.ssm_conv_dim;
        const int32_t ba_offset    = rt.ssm_conv_dim + rt.ssm_v_local * ModelConfig::kSsmStateSize;
        const int32_t total_stride = ba_offset + 2 * rt.ssm_v_local;

        launch_wtile_matmul(lw.attn_qkvz_ba, rt.cur_q8, rt.attn_qkvz_ba, nullptr, batch, rt.stream);

        launch_ssm_pre_gdn_slots(rt.attn_qkvz_ba, total_stride,
                                 rt.ssm_conv_dim, ba_offset, rt.ssm_v_local,
                                 static_cast<const float *>(lw.ssm_conv1d.ptr),
                                 static_cast<const float *>(lw.ssm_dt_bias.ptr),
                                 static_cast<const float *>(lw.ssm_a.ptr),
                                 rt.conv_state_slots + conv_layer_off, rt.conv_slot_stride,
                                 rt.d_arrival,
                                 rt.ssm_conv_out, rt.ssm_gate, rt.ssm_beta,
                                 rt.d_params, batch, rt.stream);

        const GdnChunkScratch gdn_sc{ rt.gdn_w_f16, rt.gdn_u_f16, rt.gdn_k_f16, rt.gdn_q_f16, rt.gdn_m_f16, rt.gdn_gc_last };
        launch_gdn_decode_qwen4_slots(rt.ssm_conv_out,
                                      rt.attn_qkvz_ba, total_stride, z_offset,
                                      rt.ssm_gate, rt.ssm_beta,
                                      static_cast<const float *>(lw.ssm_norm.ptr),
                                      rt.ssm_state_slots + ssm_layer_off, rt.ssm_slot_stride,
                                      rt.ssm_out,
                                      rt.ssm_k_local, rt.ssm_v_local,
                                      rt.d_params, batch, ModelConfig::kRmsEps, rt.stream,
                                      rt.d_gdn_arrival, &gdn_sc);

        launch_quantize_q8_1(rt.ssm_out, rt.ssm_out_q8, rt.ssm_v_local * ModelConfig::kSsmStateSize, batch, rt.stream);
        launch_wtile_matmul(lw.ssm_out, rt.ssm_out_q8, nullptr, rt.partial_f16, batch, rt.stream);
    }

    // 4. Fused Coherent FP16 AllReduce + Attention Hyper-Connection Combine (+ FFN HC RMSNorm for batch <= 4)!
    const bool fuse_ffn_rms = (batch <= 4);
    if (batch > 4) {
        launch_ar_hc_combine_f16_sdma(res_hc_ptr, rt.partial_f16, rt.ar_local_pack,
                                      ar_buf_f16_[dev], ar_buf_f16_[peer],
                                      ar_flag_[dev], ar_flag_[peer],
                                      rt.hc_lo_inj, rt.d_params, cur_ar_seq_base_, seq_off_base + 0u,
                                      ModelConfig::kHiddenSize, ModelConfig::kHcCount,
                                      inj_stride, ModelConfig::kHcLowRank, inv_hc, batch,
                                      rt.stream, rt.copy_stream, rt.ar_pack_ev, rt.ar_tx_ev, use_ar_q4_);
    } else {
        launch_ar_hc_combine_f16(res_hc_ptr, rt.partial_f16,
                                 ar_buf_f16_[dev], ar_buf_f16_[peer],
                                 ar_flag_[dev], ar_flag_[peer],
                                 rt.hc_lo_inj, rt.d_params, seq_off_base + 0u,
                                 ModelConfig::kHiddenSize, ModelConfig::kHcCount,
                                 inj_stride, ModelConfig::kHcLowRank, inv_hc, batch, rt.stream,
                                 rt.d_ar_local_flag,
                                 fuse_ffn_rms ? static_cast<const float *>(lw.hc_ffn_norm.ptr) : nullptr,
                                 fuse_ffn_rms ? rt.hc_xn : nullptr,
                                 fuse_ffn_rms ? rt.hc_xn_q8 : nullptr,
                                 ModelConfig::kRmsEps);
    }

    // 5. FFN Hyper-Connection pre-mix (replicated)
    run_hc_mix(dev, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, batch, /*has_inject=*/true, res_hc_ptr, fuse_ffn_rms);

    // 6. MoE Router (replicated F32) + Sharded Routed Experts + Folded/Sharded Shared Expert
    if (lw.has_routed_moe) {
        const bool fold_shexp = lw.has_shexp && (batch < 16);
        launch_moe_router_top8(static_cast<const float *>(lw.ffn_gate_inp.ptr), rt.cur,
                               rt.moe_router_logits, rt.moe_top_ids, rt.moe_top_wts,
                               ModelConfig::kHiddenSize, ModelConfig::kNumExperts, batch, rt.stream,
                               fold_shexp ? static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr) : nullptr,
                               fold_shexp ? rt.shexp_gate : nullptr,
                               rt.d_router_arrival);

        if (batch >= 16) {
            launch_wtile_moe_prefill_grouped(lw.ffn_gate_up_exps, lw.ffn_down_exps,
                                             rt.cur_q8, rt.moe_top_ids, rt.moe_top_wts,
                                             rt.moe_exp_counts, rt.moe_exp_offsets,
                                             rt.moe_sorted_pairs, rt.moe_work_tiles, rt.moe_num_tiles,
                                             rt.moe_hidden_q8, rt.moe_down_slots, rt.partial_f16,
                                             batch, rt.stream);
        } else {
            launch_wtile_moe_gate_up_swiglu(lw.ffn_gate_up_exps, rt.cur_q8, rt.moe_top_ids, rt.moe_hidden_q8,
                                            batch, rt.stream,
                                            fold_shexp ? &lw.ffn_gate_up_shexp : nullptr,
                                            fold_shexp ? rt.shexp_h_q8 : nullptr);
            launch_wtile_moe_down_accum(lw.ffn_down_exps, rt.moe_hidden_q8, rt.moe_top_ids, rt.moe_top_wts,
                                        nullptr, rt.partial_f16, batch, rt.stream,
                                        fold_shexp ? &lw.ffn_down_shexp : nullptr,
                                        fold_shexp ? rt.shexp_h_q8 : nullptr,
                                        fold_shexp ? rt.shexp_gate : nullptr);
        }
    } else {
        HIP_CHECK(hipMemsetAsync(rt.partial_f16, 0, static_cast<size_t>(batch) * ModelConfig::kHiddenSize * sizeof(__half), rt.stream));
    }

    if (lw.has_shexp && (!lw.has_routed_moe || batch >= 16)) {
        if (batch <= 4) {
            launch_wtile_shexp_gate_up_swiglu(lw.ffn_gate_up_shexp, rt.cur_q8, rt.shexp_h_q8, batch, rt.stream);
            launch_wtile_shexp_down_gated_add_f16(lw.ffn_down_shexp, rt.shexp_h_q8, rt.cur,
                                                  static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr),
                                                  rt.partial_f16, batch, rt.stream);
        } else {
            launch_wtile_matmul(lw.ffn_gate_up_shexp, rt.cur_q8, rt.shexp_gate_up, nullptr, batch, rt.stream);
            launch_shexp_swiglu_q8_1(rt.shexp_gate_up, rt.shexp_h_q8, lw.shexp_ffn_local, batch, rt.stream);
            launch_wtile_matmul(lw.ffn_down_shexp, rt.shexp_h_q8, rt.shexp_out, nullptr, batch, rt.stream);
            launch_shexp_gated_add_f16(rt.partial_f16, rt.shexp_out, rt.cur,
                                       static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr),
                                       ModelConfig::kHiddenSize, batch, rt.stream);
        }
    }

    // 7. Fused Coherent FP16 AllReduce + FFN Hyper-Connection Combine (+ next HC RMSNorm for batch <= 4)!
    const bool fuse_next_rms = (batch <= 4) && (next_attn_hc_norm_w != nullptr);
    if (batch > 4) {
        launch_ar_hc_combine_f16_sdma(res_hc_ptr, rt.partial_f16, rt.ar_local_pack,
                                      ar_buf_f16_[dev], ar_buf_f16_[peer],
                                      ar_flag_[dev], ar_flag_[peer],
                                      rt.hc_lo_inj, rt.d_params, cur_ar_seq_base_, seq_off_base + 1u,
                                      ModelConfig::kHiddenSize, ModelConfig::kHcCount,
                                      inj_stride, ModelConfig::kHcLowRank, inv_hc, batch,
                                      rt.stream, rt.copy_stream, rt.ar_pack_ev, rt.ar_tx_ev, use_ar_q4_);
    } else {
        launch_ar_hc_combine_f16(res_hc_ptr, rt.partial_f16,
                                 ar_buf_f16_[dev], ar_buf_f16_[peer],
                                 ar_flag_[dev], ar_flag_[peer],
                                 rt.hc_lo_inj, rt.d_params, seq_off_base + 1u,
                                 ModelConfig::kHiddenSize, ModelConfig::kHcCount,
                                 inj_stride, ModelConfig::kHcLowRank, inv_hc, batch, rt.stream,
                                 rt.d_ar_local_flag,
                                 fuse_next_rms ? next_attn_hc_norm_w : nullptr,
                                 fuse_next_rms ? rt.hc_xn : nullptr,
                                 fuse_next_rms ? rt.hc_xn_q8 : nullptr,
                                 ModelConfig::kRmsEps);
    }
}

void Engine::run_trunk_dev(int dev, int32_t batch, bool use_params_tokens, bool compute_logits_all) {
    auto & rt = rt_[dev];
    const auto & gw = weights_->gpu(dev);

    // 1. Embedding lookup on GPU 1 -> coherent FP16 broadcast to GPU 0 (seq_off = 0)
    if (dev == 1) {
        launch_embed_lookup(gw.token_embd.ptr, gw.token_embd.type,
                            use_params_tokens ? nullptr : rt.d_tokens,
                            rt.d_params, ModelConfig::kHiddenSize,
                            rt.tok_embd, rt.res_hc, batch, rt.stream);
        launch_bcast_send_f16(rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u,
                              batch * ModelConfig::kHiddenSize, rt.stream);
    } else {
        launch_bcast_recv_to_hc_f16(rt.res_hc, rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u,
                                    ModelConfig::kHiddenSize, batch, rt.stream);
    }

    // 2. All 40 trunk layers (seq_off = 1 .. 80)
    const bool fuse_out_rms = (batch <= 4) && (compute_logits_all || batch == 1);
    for (int32_t l = 0; l < ModelConfig::kNumLayers; ++l) {
        const bool skip_rms = (batch <= 4) && (l >= 2);
        const float * next_rms_w = nullptr;
        if (batch <= 4) {
            if (l >= 1 && l + 1 < ModelConfig::kNumLayers) {
                next_rms_w = static_cast<const float *>(gw.layers[l + 1].hc_attn_norm.ptr);
            } else if (l == ModelConfig::kNumLayers - 1 && fuse_out_rms) {
                next_rms_w = static_cast<const float *>(gw.output_hc_norm.ptr);
            }
        }
        run_layer(dev, gw.layers[l], batch, 1u + 2u * static_cast<uint32_t>(l), /*is_mtp_block=*/false, skip_rms, next_rms_w);
    }

    // 3. Save trunk residual for MTP & compute vocab-sharded logits
    if (compute_logits_all && batch <= 4) {
        if (rt.mtp_h_buf) {
            HIP_CHECK(hipMemcpyAsync(rt.mtp_h_buf, rt.res_hc,
                                     static_cast<size_t>(batch) * ModelConfig::kHcDim * sizeof(float),
                                     hipMemcpyDeviceToDevice, rt.stream));
        }
        run_hc_mix(dev, gw.output_hc_norm, gw.output_hc_down, gw.output_hc_up, batch, /*has_inject=*/false, rt.res_hc, fuse_out_rms);
        launch_wtile_matmul(gw.output, rt.cur_q8, rt.logits, nullptr, batch, rt.stream);
        launch_argmax_f32(rt.logits, rt.d_argmax, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, batch, rt.stream);
        launch_topk_filter_f32(rt.logits, rt.d_topk, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, batch, rt.stream);
    } else {
        float * last_hc = rt.res_hc + static_cast<size_t>(batch - 1) * ModelConfig::kHcDim;
        if (rt.mtp_h_buf) {
            HIP_CHECK(hipMemcpyAsync(rt.mtp_h_buf, last_hc,
                                     ModelConfig::kHcDim * sizeof(float),
                                     hipMemcpyDeviceToDevice, rt.stream));
        }
        run_hc_mix(dev, gw.output_hc_norm, gw.output_hc_down, gw.output_hc_up, 1, /*has_inject=*/false, last_hc, fuse_out_rms);
        launch_wtile_matmul(gw.output, rt.cur_q8, rt.logits, nullptr, 1, rt.stream);
        launch_argmax_f32(rt.logits, rt.d_argmax, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, 1, rt.stream);
        launch_topk_filter_f32(rt.logits, rt.d_topk, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, 1, rt.stream);
    }
}

void Engine::run_mtp_step_dev(int dev, int32_t batch, bool use_params_tokens, bool compute_logits) {
    auto & rt = rt_[dev];
    const auto & gw  = weights_->gpu(dev);
    const auto & mtp = gw.mtp;

    // 1. Lookup token_embd on GPU 1 and broadcast to GPU 0 (seq_off = 0)
    if (dev == 1) {
        launch_embed_lookup(gw.token_embd.ptr, gw.token_embd.type,
                            use_params_tokens ? nullptr : rt.d_tokens,
                            rt.d_params, ModelConfig::kHiddenSize,
                            rt.tok_embd, nullptr, batch, rt.stream);
        launch_bcast_send_f16(rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u,
                              batch * ModelConfig::kHiddenSize, rt.stream);
    } else {
        launch_bcast_recv_to_hc_f16(nullptr, rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u,
                                    ModelConfig::kHiddenSize, batch, rt.stream);
    }

    // 2. Fixed full-8192-dim hnorm + enorm -> eh_proj -> mtp_res_hc [batch, 8192]
    launch_mtp_eh_prep_q8_1(rt.tok_embd, rt.mtp_h_buf,
                            static_cast<const float *>(mtp.enorm.ptr),
                            static_cast<const float *>(mtp.hnorm.ptr),
                            rt.mtp_eh_q8,
                            ModelConfig::kHiddenSize, ModelConfig::kHcCount, ModelConfig::kRmsEps,
                            batch, rt.stream);
    launch_wtile_matmul(mtp.eh_proj, rt.mtp_eh_q8, rt.mtp_res_hc, nullptr, batch * ModelConfig::kHcCount, rt.stream);

    // 3. BIA-TP blk.40 (Full Attn + MoE, seq_off = 1, 2)
    const bool fuse_head_rms = compute_logits && (batch <= 4);
    run_layer(dev, mtp.block, batch, 1u, /*is_mtp_block=*/true, /*skip_attn_rmsnorm=*/false,
              fuse_head_rms ? static_cast<const float *>(mtp.hc_head_norm.ptr) : nullptr);

    // 4. Optional MTP head logits
    if (compute_logits) {
        run_hc_mix(dev, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, batch, /*has_inject=*/false, rt.mtp_res_hc, fuse_head_rms);
        launch_wtile_matmul(gw.output, rt.cur_q8, rt.logits, nullptr, batch, rt.stream);
        launch_argmax_f32(rt.logits, rt.d_argmax, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, batch, rt.stream);
        launch_topk_filter_f32(rt.logits, rt.d_topk, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, batch, rt.stream);
    }
}

void Engine::capture_graphs() {
    destroy_graphs();
    pos_hint_ = -1;

    for (int b = 1; b <= 4; ++b) {
        for (int dev = 0; dev < 2; ++dev) {
            HIP_CHECK(hipSetDevice(dev));
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(rt_[dev].stream, hipStreamCaptureModeRelaxed));
            run_trunk_dev(dev, b, /*use_params_tokens=*/true, /*compute_logits_all=*/true);
            HIP_CHECK(hipStreamEndCapture(rt_[dev].stream, &g));
            HIP_CHECK(hipGraphInstantiate(&decode_exec_[b][dev], g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
    }

    if (has_mtp()) {
        for (int dev = 0; dev < 2; ++dev) {
            HIP_CHECK(hipSetDevice(dev));
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(rt_[dev].stream, hipStreamCaptureModeRelaxed));
            run_mtp_step_dev(dev, 1, /*use_params_tokens=*/true, /*compute_logits=*/true);
            HIP_CHECK(hipStreamEndCapture(rt_[dev].stream, &g));
            HIP_CHECK(hipGraphInstantiate(&mtp_draft_exec_[dev], g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));

            for (int k = 1; k <= 3; ++k) {
                HIP_CHECK(hipStreamBeginCapture(rt_[dev].stream, hipStreamCaptureModeRelaxed));
                run_mtp_step_dev(dev, k, /*use_params_tokens=*/true, /*compute_logits=*/false);
                HIP_CHECK(hipStreamEndCapture(rt_[dev].stream, &g));
                HIP_CHECK(hipGraphInstantiate(&mtp_catchup_exec_[k][dev], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
            }
        }
    }

    graphs_ready_ = true;
    std::fprintf(stderr, "[engine] Static dual-GPU HIP graphs captured (decode B=1..4%s)\n",
                 has_mtp() ? ", mtp_draft B=1, mtp_catchup B=1..3" : "");
}

// ============================================================================
// Forward Execution & Sampling
// ============================================================================

void Engine::forward_batch(const int32_t * tokens, int32_t batch, bool sync_all_logits) {
    const int32_t start_pos = pos_;
    pos_hint_ = start_pos;
    for (int32_t i = 0; i < batch; ++i) {
        token_history_.push_back(tokens[i]);
    }

    // 1. Gather Layer-1 PLE embeddings in BF16 (6 threads)
    if (weights_->ple_table().present) {
        weights_->ple_table().gather_bf16(token_history_.data(), start_pos, batch, h_ple_emb_bf16_);
    } else {
        std::memset(h_ple_emb_bf16_, 0, static_cast<size_t>(batch) * ModelConfig::kHiddenSize * sizeof(uint16_t));
    }

    // 2. Prepare StepParams (identical ar_seq_base on both GPUs!)
    StepParams sp{};
    sp.pos_start     = start_pos;
    sp.in_slot       = cur_slot_;
    sp.ar_seq_base   = ar_seq_base_;
    cur_ar_seq_base_ = sp.ar_seq_base;
    ar_seq_base_    += 128u;
    for (int i = 0; i < 4; ++i) {
        sp.out_slots[i] = (batch <= 4) ? ((cur_slot_ + i) & 3) : cur_slot_;
        sp.tokens[i]    = (i < batch) ? tokens[i] : 0;
    }

    const bool use_graph = (graphs_ready_ && batch <= 4 && sync_all_logits);

    // 3. Upload params, tokens (if non-graph), and PLE BF16 to both GPUs, then launch BOTH concurrently!
    //    GPU 1 goes first: GPU 0's first kernel spins until GPU 1's embedding broadcast arrives, so
    //    the time the host spends enqueueing GPU 1 after GPU 0 would be GPU 0 idle time.
    for (int k = 0; k < 2; ++k) {
        const int dev = 1 - k;
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        HIP_CHECK(hipMemcpyAsync(rt.d_params, &sp, sizeof(StepParams), hipMemcpyHostToDevice, rt.stream));
        if (!use_graph && dev == 1) {
            HIP_CHECK(hipMemcpyAsync(rt.d_tokens, tokens, static_cast<size_t>(batch) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, rt.stream));
        }
        HIP_CHECK(hipMemcpyAsync(rt.ple_emb_bf16, h_ple_emb_bf16_,
                                 static_cast<size_t>(batch) * ModelConfig::kHiddenSize * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, rt.stream));
        if (use_graph) {
            HIP_CHECK(hipGraphLaunch(decode_exec_[batch][dev], rt.stream));
        } else {
            run_trunk_dev(dev, batch, /*use_params_tokens=*/false, sync_all_logits);
        }
    }

    // 4. Read argmax + top-k results from both GPUs
    const int32_t out_rows = (sync_all_logits && batch <= 4) ? batch : 1;
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        HIP_CHECK(hipMemcpyAsync(h_argmax_[dev], rt.d_argmax, static_cast<size_t>(out_rows) * sizeof(ArgmaxResult),
                                 hipMemcpyDeviceToHost, rt.stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_[dev], rt.d_topk, static_cast<size_t>(out_rows) * sizeof(TopKResult),
                                 hipMemcpyDeviceToHost, rt.stream));
    }
    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        HIP_CHECK(hipStreamSynchronize(rt_[dev].stream));
    }

    pos_ += batch;
    if (batch <= 4) {
        cur_slot_ = sp.out_slots[batch - 1];
    }
}

void Engine::run_mtp_catchup_async(const int32_t * tokens, int32_t batch, int32_t start_mtp_pos) {
    if (!has_mtp() || batch <= 0 || batch > 3) return;
    pos_hint_ = start_mtp_pos;
    StepParams sp{};
    sp.pos_start   = start_mtp_pos;
    sp.ar_seq_base = ar_seq_base_;
    ar_seq_base_  += 8u;
    for (int i = 0; i < batch; ++i) sp.tokens[i] = tokens[i];

    // GPU 1 first, see forward_batch.
    for (int k = 0; k < 2; ++k) {
        const int dev = 1 - k;
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        HIP_CHECK(hipMemcpyAsync(rt.d_params, &sp, sizeof(StepParams), hipMemcpyHostToDevice, rt.stream));
        if (graphs_ready_ && mtp_catchup_exec_[batch][dev]) {
            HIP_CHECK(hipGraphLaunch(mtp_catchup_exec_[batch][dev], rt.stream));
        } else {
            run_mtp_step_dev(dev, batch, /*use_params_tokens=*/true, /*compute_logits=*/false);
        }
    }
    // Zero host sync! Subsequent D2D copy and Draft 1 are queued on the same stream.
}

int32_t Engine::read_argmax_row(int32_t row) const {
    const auto & a0 = h_argmax_[0][row];
    const auto & a1 = h_argmax_[1][row];
    return (a0.val >= a1.val) ? a0.idx : a1.idx;
}

void Engine::build_dist_from_gpu(int32_t row, const SamplingParams & sp,
                                 const std::vector<int32_t> & recent_tokens,
                                 std::vector<int32_t> & ids_out,
                                 std::vector<float> & probs_out) {
    ids_out.clear();
    probs_out.clear();
    const bool has_penalty = (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f);
    if (sp.temperature <= 0.0f && !has_penalty) {
        ids_out.push_back(read_argmax_row(row));
        probs_out.push_back(1.0f);
        return;
    }

    const auto & tk0 = h_topk_[0][row];
    const auto & tk1 = h_topk_[1][row];

    std::vector<ArgmaxResult> cands;
    if (tk0.count >= 0 && tk1.count >= 0 && !has_penalty) {
        cands.reserve(static_cast<size_t>(tk0.count + tk1.count));
        for (int i = 0; i < tk0.count; ++i) cands.push_back(tk0.items[i]);
        for (int i = 0; i < tk1.count; ++i) cands.push_back(tk1.items[i]);
    } else {
        std::vector<float> full(ModelConfig::kVocabSize);
        for (int dev = 0; dev < 2; ++dev) {
            HIP_CHECK(hipSetDevice(dev));
            auto & rt = rt_[dev];
            HIP_CHECK(hipMemcpy(full.data() + rt.vocab_offset,
                                rt.logits + static_cast<size_t>(row) * rt.vocab_local,
                                static_cast<size_t>(rt.vocab_local) * sizeof(float),
                                hipMemcpyDeviceToHost));
        }
        if (has_penalty && !recent_tokens.empty()) {
            std::vector<int32_t> uniq = recent_tokens;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            for (int32_t id : uniq) {
                if (id < 0 || id >= ModelConfig::kVocabSize) continue;
                float & v = full[id];
                if (sp.repetition_penalty != 1.0f) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                v -= sp.presence_penalty;
            }
        }
        if (sp.temperature <= 0.0f) {
            ids_out.push_back(static_cast<int32_t>(std::max_element(full.begin(), full.end()) - full.begin()));
            probs_out.push_back(1.0f);
            return;
        }
        const float max_v = *std::max_element(full.begin(), full.end());
        const float thresh = max_v - 18.0f * std::max(1.0f, sp.temperature);
        cands.reserve(256);
        for (int32_t i = 0; i < ModelConfig::kVocabSize; ++i) {
            if (full[i] >= thresh) cands.push_back({ full[i], i });
        }
    }

    if (cands.empty()) {
        ids_out.push_back(read_argmax_row(row));
        probs_out.push_back(1.0f);
        return;
    }

    std::sort(cands.begin(), cands.end(), [](const ArgmaxResult & a, const ArgmaxResult & b) {
        return a.val > b.val;
    });
    if (sp.temperature <= 0.0f) {
        ids_out.push_back(cands[0].idx);
        probs_out.push_back(1.0f);
        return;
    }
    if (sp.top_k > 0 && static_cast<int32_t>(cands.size()) > sp.top_k) {
        cands.resize(static_cast<size_t>(sp.top_k));
    }

    const float max_v = cands[0].val;
    const float inv_t = 1.0f / sp.temperature;
    probs_out.resize(cands.size());
    float sum_p = 0.0f;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs_out[i] = std::exp((cands[i].val - max_v) * inv_t);
        sum_p += probs_out[i];
    }
    const float inv_sum = 1.0f / sum_p;
    for (float & p : probs_out) p *= inv_sum;

    if (sp.min_p > 0.0f) {
        const float p_cut = probs_out[0] * sp.min_p;
        size_t keep = 1;
        while (keep < probs_out.size() && probs_out[keep] >= p_cut) ++keep;
        probs_out.resize(keep);
        cands.resize(keep);
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < probs_out.size(); ++i) {
            cum += probs_out[i];
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        probs_out.resize(keep);
        cands.resize(keep);
    }

    float renorm = 0.0f;
    for (float p : probs_out) renorm += p;
    const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
    ids_out.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        ids_out[i]   = cands[i].idx;
        probs_out[i] *= inv_r;
    }
}

int32_t Engine::sample_from_gpu(int32_t row, const SamplingParams & sp, uint64_t & rng_state,
                                const std::vector<int32_t> & recent_tokens) {
    if (sp.temperature <= 0.0f && sp.repetition_penalty == 1.0f && sp.presence_penalty == 0.0f) {
        return read_argmax_row(row);
    }
    std::vector<int32_t> ids;
    std::vector<float>   probs;
    build_dist_from_gpu(row, sp, recent_tokens, ids, probs);
    if (ids.size() == 1) return ids[0];
    float r = rand_uniform(rng_state);
    for (size_t i = 0; i < probs.size(); ++i) {
        r -= probs[i];
        if (r <= 0.0f) return ids[i];
    }
    return ids.back();
}

int32_t Engine::prefill(const std::vector<int32_t> & tokens, std::vector<float> * last_logits) {
    reset();
    return prefill_from(tokens, 0, last_logits);
}

int32_t Engine::prefill_from(const std::vector<int32_t> & tokens, int32_t start_offset,
                             std::vector<float> * last_logits) {
    const int32_t total = std::min(static_cast<int32_t>(tokens.size()), max_ctx_ - 4);
    int32_t off = start_offset;
    while (off < total) {
        const int32_t chunk = std::min(kMaxBatch, total - off);
        forward_batch(tokens.data() + off, chunk, /*sync_all_logits=*/false);
        off += chunk;
        // Save periodic prefix checkpoints during long prefills (every 8192 tokens + right before the final tail chunk)
        // so subsequent prompts sharing the document prefix restore ~99% of KV/SSM state in ~35 ms!
        if (off < total && total >= 2048) {
            const bool is_periodic = (off % 8192 == 0);
            const bool is_pre_tail = (total - off <= kMaxBatch);
            if (is_periodic || is_pre_tail) {
                save_checkpoint(0);
            }
        }
    }
    if (last_logits) {
        last_logits->resize(ModelConfig::kVocabSize);
        for (int dev = 0; dev < 2; ++dev) {
            HIP_CHECK(hipSetDevice(dev));
            auto & rt = rt_[dev];
            HIP_CHECK(hipMemcpy(last_logits->data() + rt.vocab_offset, rt.logits,
                                static_cast<size_t>(rt.vocab_local) * sizeof(float),
                                hipMemcpyDeviceToHost));
        }
    }
    return read_argmax_row(0);
}

int32_t Engine::decode_step(int32_t token_id, std::vector<float> * logits_out) {
    forward_batch(&token_id, 1, /*sync_all_logits=*/true);
    if (logits_out) {
        logits_out->resize(ModelConfig::kVocabSize);
        for (int dev = 0; dev < 2; ++dev) {
            HIP_CHECK(hipSetDevice(dev));
            auto & rt = rt_[dev];
            HIP_CHECK(hipMemcpy(logits_out->data() + rt.vocab_offset, rt.logits,
                                static_cast<size_t>(rt.vocab_local) * sizeof(float),
                                hipMemcpyDeviceToHost));
        }
    }
    return read_argmax_row(0);
}

void Engine::profile_decode_step() {
    // Run 1 non-graph decode step with HIP events around every sub-stage on both GPUs!
    const int32_t tok = 100;
    const int32_t start_pos = pos_;
    token_history_.push_back(tok);
    if (weights_->ple_table().present) {
        weights_->ple_table().gather_bf16(token_history_.data(), start_pos, 1, h_ple_emb_bf16_);
    }

    StepParams sp{};
    sp.pos_start     = start_pos;
    sp.in_slot       = cur_slot_;
    sp.ar_seq_base   = ar_seq_base_;
    cur_ar_seq_base_ = sp.ar_seq_base;
    ar_seq_base_    += 128u;
    sp.out_slots[0] = (cur_slot_ + 1) & 3;
    sp.tokens[0]    = tok;

    // Categories: 0=bcast, 1=ple, 2=hc_attn, 3=lin_attn, 4=full_attn, 5=ar_attn, 6=hc_ffn, 7=moe, 8=ar_ffn, 9=lm_head
    constexpr int kCats = 10;
    const char * names[kCats] = { "bcast", "ple", "hc_attn", "lin_attn", "full_attn", "ar_attn", "hc_ffn", "moe", "ar_ffn", "lm_head" };
    struct EvPair { int cat; hipEvent_t a; hipEvent_t b; };
    std::array<std::vector<EvPair>, 2> evs;

    auto mk = [&](int dev, int cat) -> EvPair & {
        EvPair p{ cat, nullptr, nullptr };
        HIP_CHECK(hipEventCreate(&p.a));
        HIP_CHECK(hipEventCreate(&p.b));
        evs[dev].push_back(p);
        return evs[dev].back();
    };

    // GPU 1 first, as in forward_batch: GPU 0's first kernel waits for GPU 1's embedding
    // broadcast, so enqueueing GPU 0 first would show up here as a bogus "bcast" cost.
    for (int k = 0; k < 2; ++k) {
        const int dev = 1 - k;
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        const auto & gw = weights_->gpu(dev);
        const int peer = 1 - dev;
        const float inv_hc = 1.0f / static_cast<float>(ModelConfig::kHcCount);
        const int32_t inj_stride = ModelConfig::kHcLowRank + ModelConfig::kHcCount;

        HIP_CHECK(hipMemcpyAsync(rt.d_params, &sp, sizeof(StepParams), hipMemcpyHostToDevice, rt.stream));
        HIP_CHECK(hipMemcpyAsync(rt.ple_emb_bf16, h_ple_emb_bf16_, ModelConfig::kHiddenSize * sizeof(uint16_t), hipMemcpyHostToDevice, rt.stream));

        {
            auto & e = mk(dev, 0);
            HIP_CHECK(hipEventRecord(e.a, rt.stream));
            if (dev == 1) {
                launch_embed_lookup(gw.token_embd.ptr, gw.token_embd.type, nullptr, rt.d_params, ModelConfig::kHiddenSize, rt.tok_embd, rt.res_hc, 1, rt.stream);
                launch_bcast_send_f16(rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u, ModelConfig::kHiddenSize, rt.stream);
            } else {
                launch_bcast_recv_to_hc_f16(rt.res_hc, rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u, ModelConfig::kHiddenSize, 1, rt.stream);
            }
            HIP_CHECK(hipEventRecord(e.b, rt.stream));
        }

        for (int32_t l = 0; l < ModelConfig::kNumLayers; ++l) {
            const auto & lw = gw.layers[l];
            const uint32_t seq_base = 1u + 2u * static_cast<uint32_t>(l);
            if (lw.is_ple) {
                auto & e = mk(dev, 1);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_gemv_bf16(lw.ple_kv, rt.ple_emb_bf16, true, rt.ple_kv_out, 1, rt.stream);
                launch_ple_gate_norm_fused(rt.ple_kv_out, rt.res_hc, static_cast<const float *>(lw.ple_norm_key.ptr),
                                           static_cast<const float *>(lw.ple_norm_query.ptr), static_cast<const float *>(lw.ple_norm_conv.ptr),
                                           rt.ple_gated, rt.ple_normed, ModelConfig::kHiddenSize, ModelConfig::kHcCount, ModelConfig::kRmsEps, 1, rt.stream);
                launch_ple_conv1d_silu_add_slots(rt.ple_normed, static_cast<const __half *>(lw.ple_conv1d.ptr),
                                                 rt.ple_state_slots, rt.ple_slot_stride, rt.ple_gated, rt.res_hc, ModelConfig::kHcDim, rt.d_params, 1, rt.stream);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 2);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                run_hc_mix(dev, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, 1, true, rt.res_hc);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, lw.is_full_attn ? 4 : 3);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                if (lw.is_full_attn) {
                    const int32_t local_idx = rt.layer_to_local[lw.layer_idx];
                    const size_t kv_s = static_cast<size_t>(max_ctx_) * rt.attn_kv_local * ModelConfig::kHeadDim;
                    const size_t rw_s = static_cast<size_t>(kIdxRawRingSize) * ModelConfig::kIndexerHeadDim;
                    const size_t pl_s = static_cast<size_t>(max_ctx_ / ModelConfig::kIndexerKPool) * ModelConfig::kIndexerHeadDim;
                    __half * kc = rt.k_cache + local_idx * kv_s, * vc = rt.v_cache + local_idx * kv_s;
                    __half * ir = rt.idx_k_raw_ring + local_idx * rw_s, * ip = rt.idx_k_pool_cache + local_idx * pl_s;
                    launch_gemv_bf16(lw.index_qk_proj, rt.cur, false, rt.idx_qk_out, 1, rt.stream);
                    launch_qsa_idx_prep_fused(rt.idx_qk_out, static_cast<const float *>(lw.index_q_norm.ptr), static_cast<const float *>(lw.index_k_norm.ptr),
                                              rt.idx_q, ir, ip, rt.d_params, ModelConfig::kRmsEps, 1, rt.stream);
                    launch_qsa_score_top512(rt.idx_q, ip, rt.idx_scores, rt.idx_sel_blocks, rt.d_params, max_ctx_ / ModelConfig::kIndexerKPool,
                                            std::min<int32_t>(max_ctx_ / ModelConfig::kIndexerKPool, (start_pos + 1) >> 2), 1, rt.stream);
                    launch_wtile_matmul(lw.attn_qkv, rt.cur_q8, rt.attn_qkv, nullptr, 1, rt.stream);
                    launch_full_attn_prep_fused(rt.attn_qkv, static_cast<const float *>(lw.attn_q_norm.ptr), static_cast<const float *>(lw.attn_k_norm.ptr),
                                                rt.attn_q, rt.attn_gate, kc, vc, rt.attn_q_local, rt.attn_kv_local, rt.d_params, ModelConfig::kRmsEps, 1, rt.stream);
                    launch_gqa_attn_qsa_decode_gated(rt.attn_q, rt.attn_gate, kc, vc, rt.idx_sel_blocks, rt.split_o, rt.split_ml, rt.attn_out,
                                                     rt.attn_q_local, rt.attn_kv_local, rt.d_params, 1, rt.stream);
                    launch_quantize_q8_1(rt.attn_out, rt.attn_out_q8, rt.attn_q_local * ModelConfig::kHeadDim, 1, rt.stream);
                    launch_wtile_matmul(lw.attn_output, rt.attn_out_q8, nullptr, rt.partial_f16, 1, rt.stream);
                } else {
                    const int32_t local_idx = rt.layer_to_local[lw.layer_idx];
                    const size_t co = static_cast<size_t>(local_idx) * rt.ssm_conv_dim * (ModelConfig::kSsmConvKernel - 1);
                    const size_t so = static_cast<size_t>(local_idx) * rt.ssm_v_local * ModelConfig::kSsmStateSize * ModelConfig::kSsmStateSize;
                    const int32_t zo = rt.ssm_conv_dim, bao = zo + rt.ssm_v_local * ModelConfig::kSsmStateSize, ts = bao + 2 * rt.ssm_v_local;
                    launch_wtile_matmul(lw.attn_qkvz_ba, rt.cur_q8, rt.attn_qkvz_ba, nullptr, 1, rt.stream);
                    launch_ssm_pre_gdn_slots(rt.attn_qkvz_ba, ts, rt.ssm_conv_dim, bao, rt.ssm_v_local,
                                             static_cast<const float *>(lw.ssm_conv1d.ptr), static_cast<const float *>(lw.ssm_dt_bias.ptr), static_cast<const float *>(lw.ssm_a.ptr),
                                             rt.conv_state_slots + co, rt.conv_slot_stride, rt.d_arrival, rt.ssm_conv_out, rt.ssm_gate, rt.ssm_beta, rt.d_params, 1, rt.stream);
                    launch_gdn_decode_qwen4_slots(rt.ssm_conv_out, rt.attn_qkvz_ba, ts, zo, rt.ssm_gate, rt.ssm_beta, static_cast<const float *>(lw.ssm_norm.ptr),
                                                  rt.ssm_state_slots + so, rt.ssm_slot_stride, rt.ssm_out, rt.ssm_k_local, rt.ssm_v_local, rt.d_params, 1, ModelConfig::kRmsEps, rt.stream, rt.d_gdn_arrival);
                    launch_quantize_q8_1(rt.ssm_out, rt.ssm_out_q8, rt.ssm_v_local * ModelConfig::kSsmStateSize, 1, rt.stream);
                    launch_wtile_matmul(lw.ssm_out, rt.ssm_out_q8, nullptr, rt.partial_f16, 1, rt.stream);
                }
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 5);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_ar_hc_combine_f16(rt.res_hc, rt.partial_f16, ar_buf_f16_[dev], ar_buf_f16_[peer], ar_flag_[dev], ar_flag_[peer],
                                         rt.hc_lo_inj, rt.d_params, seq_base + 0u, ModelConfig::kHiddenSize, ModelConfig::kHcCount, inj_stride, ModelConfig::kHcLowRank, inv_hc, 1, rt.stream);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 6);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                run_hc_mix(dev, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, 1, true, rt.res_hc);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 7);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                if (lw.has_routed_moe) {
                    launch_moe_router_top8(static_cast<const float *>(lw.ffn_gate_inp.ptr), rt.cur, rt.moe_router_logits, rt.moe_top_ids, rt.moe_top_wts, ModelConfig::kHiddenSize, ModelConfig::kNumExperts, 1, rt.stream,
                                           lw.has_shexp ? static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr) : nullptr,
                                           lw.has_shexp ? rt.shexp_gate : nullptr,
                                           rt.d_router_arrival);
                    launch_wtile_moe_gate_up_swiglu(lw.ffn_gate_up_exps, rt.cur_q8, rt.moe_top_ids, rt.moe_hidden_q8, 1, rt.stream,
                                                    lw.has_shexp ? &lw.ffn_gate_up_shexp : nullptr,
                                                    lw.has_shexp ? rt.shexp_h_q8 : nullptr);
                    launch_wtile_moe_down_accum(lw.ffn_down_exps, rt.moe_hidden_q8, rt.moe_top_ids, rt.moe_top_wts, nullptr, rt.partial_f16, 1, rt.stream,
                                                lw.has_shexp ? &lw.ffn_down_shexp : nullptr,
                                                lw.has_shexp ? rt.shexp_h_q8 : nullptr,
                                                lw.has_shexp ? rt.shexp_gate : nullptr);
                } else {
                    HIP_CHECK(hipMemsetAsync(rt.partial_f16, 0, static_cast<size_t>(ModelConfig::kHiddenSize) * sizeof(__half), rt.stream));
                    if (lw.has_shexp) {
                        launch_wtile_shexp_gate_up_swiglu(lw.ffn_gate_up_shexp, rt.cur_q8, rt.shexp_h_q8, 1, rt.stream);
                        launch_wtile_shexp_down_gated_add_f16(lw.ffn_down_shexp, rt.shexp_h_q8, rt.cur,
                                                              static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr),
                                                              rt.partial_f16, 1, rt.stream);
                    }
                }
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 8);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_ar_hc_combine_f16(rt.res_hc, rt.partial_f16, ar_buf_f16_[dev], ar_buf_f16_[peer], ar_flag_[dev], ar_flag_[peer],
                                         rt.hc_lo_inj, rt.d_params, seq_base + 1u, ModelConfig::kHiddenSize, ModelConfig::kHcCount, inj_stride, ModelConfig::kHcLowRank, inv_hc, 1, rt.stream);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
        }
        {
            auto & e = mk(dev, 9);
            HIP_CHECK(hipEventRecord(e.a, rt.stream));
            run_hc_mix(dev, gw.output_hc_norm, gw.output_hc_down, gw.output_hc_up, 1, false, rt.res_hc);
            launch_wtile_matmul(gw.output, rt.cur_q8, rt.logits, nullptr, 1, rt.stream);
            launch_argmax_f32(rt.logits, rt.d_argmax, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, 1, rt.stream);
            launch_topk_filter_f32(rt.logits, rt.d_topk, rt.d_lm_scratch, rt.vocab_local, rt.vocab_offset, 1, rt.stream);
            HIP_CHECK(hipEventRecord(e.b, rt.stream));
        }
    }

    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        HIP_CHECK(hipStreamSynchronize(rt_[dev].stream));
        double totals[kCats]{};
        int    counts[kCats]{};
        for (auto & e : evs[dev]) {
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, e.a, e.b));
            totals[e.cat] += ms;
            counts[e.cat]++;
            HIP_CHECK(hipEventDestroy(e.a));
            HIP_CHECK(hipEventDestroy(e.b));
        }
        double sum = 0.0;
        std::fprintf(stderr, "[profile GPU %d]:", dev);
        for (int c = 0; c < kCats; ++c) {
            sum += totals[c];
            std::fprintf(stderr, " %s=%.2fms", names[c], totals[c]);
        }
        std::fprintf(stderr, " | sum=%.2fms\n", sum);
    }
    pos_++;
    cur_slot_ = sp.out_slots[0];
}

void Engine::profile_prefill_chunk(int32_t batch) {
    batch = std::min(batch, kMaxBatch);
    std::vector<int32_t> toks(batch, 100);
    // Warmup 1 chunk
    reset();
    forward_batch(toks.data(), batch, false);

    // Timed full chunk
    const auto t0 = std::chrono::steady_clock::now();
    forward_batch(toks.data(), batch, false);
    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr, "[bench-pp=%d] wall=%.2f ms (%.2f tok/s)\n", batch, wall_ms, batch * 1000.0 / wall_ms);

    // Per-stage GPU event breakdown on 1 chunk
    const int32_t start_pos = pos_;
    for (int32_t i = 0; i < batch; ++i) token_history_.push_back(toks[i]);
    const auto tp0 = std::chrono::steady_clock::now();
    if (weights_->ple_table().present) {
        weights_->ple_table().gather_bf16(token_history_.data(), start_pos, batch, h_ple_emb_bf16_);
    }
    const auto tp1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[profile-pp] CPU PLE gather_bf16(%d): %.2f ms\n",
                 batch, std::chrono::duration<double, std::milli>(tp1 - tp0).count());

    StepParams sp{};
    sp.pos_start     = start_pos;
    sp.in_slot       = cur_slot_;
    sp.ar_seq_base   = ar_seq_base_;
    cur_ar_seq_base_ = sp.ar_seq_base;
    ar_seq_base_    += 128u;
    for (int i = 0; i < 4; ++i) sp.out_slots[i] = cur_slot_;

    constexpr int kCats = 10;
    const char * names[kCats] = { "bcast", "ple", "hc_attn", "lin_attn", "full_attn", "ar_attn", "hc_ffn", "moe", "ar_ffn", "lm_head" };
    struct EvPair { int cat; hipEvent_t a; hipEvent_t b; };
    std::array<std::vector<EvPair>, 2> evs;
    auto mk = [&](int dev, int cat) -> EvPair & {
        EvPair p{ cat, nullptr, nullptr };
        HIP_CHECK(hipEventCreate(&p.a));
        HIP_CHECK(hipEventCreate(&p.b));
        evs[dev].push_back(p);
        return evs[dev].back();
    };

    // GPU 1 first, as in forward_batch: GPU 0's first kernel waits for GPU 1's embedding
    // broadcast, so enqueueing GPU 0 first would show up here as a bogus "bcast" cost.
    for (int k = 0; k < 2; ++k) {
        const int dev = 1 - k;
        HIP_CHECK(hipSetDevice(dev));
        auto & rt = rt_[dev];
        const auto & gw = weights_->gpu(dev);
        const int peer = 1 - dev;
        const float inv_hc = 1.0f / static_cast<float>(ModelConfig::kHcCount);
        const int32_t inj_stride = ModelConfig::kHcLowRank + ModelConfig::kHcCount;

        HIP_CHECK(hipMemcpyAsync(rt.d_params, &sp, sizeof(StepParams), hipMemcpyHostToDevice, rt.stream));
        if (dev == 1) HIP_CHECK(hipMemcpyAsync(rt.d_tokens, toks.data(), static_cast<size_t>(batch) * sizeof(int32_t), hipMemcpyHostToDevice, rt.stream));
        HIP_CHECK(hipMemcpyAsync(rt.ple_emb_bf16, h_ple_emb_bf16_, static_cast<size_t>(batch) * ModelConfig::kHiddenSize * sizeof(uint16_t), hipMemcpyHostToDevice, rt.stream));

        {
            auto & e = mk(dev, 0);
            HIP_CHECK(hipEventRecord(e.a, rt.stream));
            if (dev == 1) {
                launch_embed_lookup(gw.token_embd.ptr, gw.token_embd.type, rt.d_tokens, rt.d_params, ModelConfig::kHiddenSize, rt.tok_embd, rt.res_hc, batch, rt.stream);
                launch_bcast_send_f16(rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u, batch * ModelConfig::kHiddenSize, rt.stream);
            } else {
                launch_bcast_recv_to_hc_f16(rt.res_hc, rt.tok_embd, bcast_buf_f16_, bcast_flag_, rt.d_params, 0u, ModelConfig::kHiddenSize, batch, rt.stream);
            }
            HIP_CHECK(hipEventRecord(e.b, rt.stream));
        }

        for (int32_t l = 0; l < ModelConfig::kNumLayers; ++l) {
            const auto & lw = gw.layers[l];
            const uint32_t seq_base = 1u + 2u * static_cast<uint32_t>(l);
            if (lw.is_ple) {
                auto & e = mk(dev, 1);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_gemv_bf16(lw.ple_kv, rt.ple_emb_bf16, true, rt.ple_kv_out, batch, rt.stream);
                launch_ple_gate_norm_fused(rt.ple_kv_out, rt.res_hc, static_cast<const float *>(lw.ple_norm_key.ptr),
                                           static_cast<const float *>(lw.ple_norm_query.ptr), static_cast<const float *>(lw.ple_norm_conv.ptr),
                                           rt.ple_gated, rt.ple_normed, ModelConfig::kHiddenSize, ModelConfig::kHcCount, ModelConfig::kRmsEps, batch, rt.stream);
                launch_ple_conv1d_silu_add_slots(rt.ple_normed, static_cast<const __half *>(lw.ple_conv1d.ptr),
                                                 rt.ple_state_slots, rt.ple_slot_stride, rt.ple_gated, rt.res_hc, ModelConfig::kHcDim, rt.d_params, batch, rt.stream);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 2);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                run_hc_mix(dev, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, batch, true, rt.res_hc);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, lw.is_full_attn ? 4 : 3);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                if (lw.is_full_attn) {
                    const int32_t local_idx = rt.layer_to_local[lw.layer_idx];
                    const size_t kv_s = static_cast<size_t>(max_ctx_) * rt.attn_kv_local * ModelConfig::kHeadDim;
                    const size_t rw_s = static_cast<size_t>(kIdxRawRingSize) * ModelConfig::kIndexerHeadDim;
                    const size_t pl_s = static_cast<size_t>(max_ctx_ / ModelConfig::kIndexerKPool) * ModelConfig::kIndexerHeadDim;
                    __half * kc = rt.k_cache + local_idx * kv_s, * vc = rt.v_cache + local_idx * kv_s;
                    __half * ir = rt.idx_k_raw_ring + local_idx * rw_s, * ip = rt.idx_k_pool_cache + local_idx * pl_s;
                    launch_gemv_bf16(lw.index_qk_proj, rt.cur, false, rt.idx_qk_out, batch, rt.stream);
                    launch_qsa_idx_prep_fused(rt.idx_qk_out, static_cast<const float *>(lw.index_q_norm.ptr), static_cast<const float *>(lw.index_k_norm.ptr),
                                              rt.idx_q, ir, ip, rt.d_params, ModelConfig::kRmsEps, batch, rt.stream);
                    launch_qsa_score_top512(rt.idx_q, ip, rt.idx_scores, rt.idx_sel_blocks, rt.d_params, max_ctx_ / ModelConfig::kIndexerKPool,
                                            std::min<int32_t>(max_ctx_ / ModelConfig::kIndexerKPool, (start_pos + batch) >> 2), batch, rt.stream);
                    launch_wtile_matmul(lw.attn_qkv, rt.cur_q8, rt.attn_qkv, nullptr, batch, rt.stream);
                    launch_full_attn_prep_fused(rt.attn_qkv, static_cast<const float *>(lw.attn_q_norm.ptr), static_cast<const float *>(lw.attn_k_norm.ptr),
                                                rt.attn_q, rt.attn_gate, kc, vc, rt.attn_q_local, rt.attn_kv_local, rt.d_params, ModelConfig::kRmsEps, batch, rt.stream);
                    launch_gqa_attn_qsa_prefill_gated(rt.attn_q, rt.attn_gate, kc, vc, rt.idx_sel_blocks, rt.attn_out,
                                                      rt.attn_q_local, rt.attn_kv_local, rt.d_params, batch, rt.stream);
                    launch_quantize_q8_1(rt.attn_out, rt.attn_out_q8, rt.attn_q_local * ModelConfig::kHeadDim, batch, rt.stream);
                    launch_wtile_matmul(lw.attn_output, rt.attn_out_q8, nullptr, rt.partial_f16, batch, rt.stream);
                } else {
                    const int32_t local_idx = rt.layer_to_local[lw.layer_idx];
                    const size_t co = static_cast<size_t>(local_idx) * rt.ssm_conv_dim * (ModelConfig::kSsmConvKernel - 1);
                    const size_t so = static_cast<size_t>(local_idx) * rt.ssm_v_local * ModelConfig::kSsmStateSize * ModelConfig::kSsmStateSize;
                    const int32_t zo = rt.ssm_conv_dim, bao = zo + rt.ssm_v_local * ModelConfig::kSsmStateSize, ts = bao + 2 * rt.ssm_v_local;
                    launch_wtile_matmul(lw.attn_qkvz_ba, rt.cur_q8, rt.attn_qkvz_ba, nullptr, batch, rt.stream);
                    launch_ssm_pre_gdn_slots(rt.attn_qkvz_ba, ts, rt.ssm_conv_dim, bao, rt.ssm_v_local,
                                             static_cast<const float *>(lw.ssm_conv1d.ptr), static_cast<const float *>(lw.ssm_dt_bias.ptr), static_cast<const float *>(lw.ssm_a.ptr),
                                             rt.conv_state_slots + co, rt.conv_slot_stride, rt.d_arrival, rt.ssm_conv_out, rt.ssm_gate, rt.ssm_beta, rt.d_params, batch, rt.stream);
                    const GdnChunkScratch gdn_sc{ rt.gdn_w_f16, rt.gdn_u_f16, rt.gdn_k_f16, rt.gdn_q_f16, rt.gdn_m_f16, rt.gdn_gc_last };
                    launch_gdn_decode_qwen4_slots(rt.ssm_conv_out, rt.attn_qkvz_ba, ts, zo, rt.ssm_gate, rt.ssm_beta, static_cast<const float *>(lw.ssm_norm.ptr),
                                                  rt.ssm_state_slots + so, rt.ssm_slot_stride, rt.ssm_out, rt.ssm_k_local, rt.ssm_v_local, rt.d_params, batch, ModelConfig::kRmsEps, rt.stream, nullptr, &gdn_sc);
                    launch_quantize_q8_1(rt.ssm_out, rt.ssm_out_q8, rt.ssm_v_local * ModelConfig::kSsmStateSize, batch, rt.stream);
                    launch_wtile_matmul(lw.ssm_out, rt.ssm_out_q8, nullptr, rt.partial_f16, batch, rt.stream);
                }
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 5);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_ar_hc_combine_f16_sdma(rt.res_hc, rt.partial_f16, rt.ar_local_pack, ar_buf_f16_[dev], ar_buf_f16_[peer], ar_flag_[dev], ar_flag_[peer],
                                              rt.hc_lo_inj, rt.d_params, cur_ar_seq_base_, seq_base + 0u, ModelConfig::kHiddenSize, ModelConfig::kHcCount, inj_stride, ModelConfig::kHcLowRank, inv_hc, batch,
                                              rt.stream, rt.copy_stream, rt.ar_pack_ev, rt.ar_tx_ev, use_ar_q4_);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 6);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                run_hc_mix(dev, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, batch, true, rt.res_hc);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 7);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                if (lw.has_routed_moe) {
                    launch_moe_router_top8(static_cast<const float *>(lw.ffn_gate_inp.ptr), rt.cur, rt.moe_router_logits, rt.moe_top_ids, rt.moe_top_wts, ModelConfig::kHiddenSize, ModelConfig::kNumExperts, batch, rt.stream);
                    launch_wtile_moe_prefill_grouped(lw.ffn_gate_up_exps, lw.ffn_down_exps, rt.cur_q8, rt.moe_top_ids, rt.moe_top_wts,
                                                     rt.moe_exp_counts, rt.moe_exp_offsets, rt.moe_sorted_pairs, rt.moe_work_tiles, rt.moe_num_tiles,
                                                     rt.moe_hidden_q8, rt.moe_down_slots, rt.partial_f16, batch, rt.stream);
                } else {
                    HIP_CHECK(hipMemsetAsync(rt.partial_f16, 0, static_cast<size_t>(batch) * ModelConfig::kHiddenSize * sizeof(__half), rt.stream));
                }
                if (lw.has_shexp) {
                    launch_wtile_matmul(lw.ffn_gate_up_shexp, rt.cur_q8, rt.shexp_gate_up, nullptr, batch, rt.stream);
                    launch_shexp_swiglu_q8_1(rt.shexp_gate_up, rt.shexp_h_q8, lw.shexp_ffn_local, batch, rt.stream);
                    launch_wtile_matmul(lw.ffn_down_shexp, rt.shexp_h_q8, rt.shexp_out, nullptr, batch, rt.stream);
                    launch_shexp_gated_add_f16(rt.partial_f16, rt.shexp_out, rt.cur, static_cast<const float *>(lw.ffn_gate_inp_shexp.ptr), ModelConfig::kHiddenSize, batch, rt.stream);
                }
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
            {
                auto & e = mk(dev, 8);
                HIP_CHECK(hipEventRecord(e.a, rt.stream));
                launch_ar_hc_combine_f16_sdma(rt.res_hc, rt.partial_f16, rt.ar_local_pack, ar_buf_f16_[dev], ar_buf_f16_[peer], ar_flag_[dev], ar_flag_[peer],
                                              rt.hc_lo_inj, rt.d_params, cur_ar_seq_base_, seq_base + 1u, ModelConfig::kHiddenSize, ModelConfig::kHcCount, inj_stride, ModelConfig::kHcLowRank, inv_hc, batch,
                                              rt.stream, rt.copy_stream, rt.ar_pack_ev, rt.ar_tx_ev, use_ar_q4_);
                HIP_CHECK(hipEventRecord(e.b, rt.stream));
            }
        }
    }

    for (int dev = 0; dev < 2; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        HIP_CHECK(hipStreamSynchronize(rt_[dev].stream));
        double totals[kCats]{};
        for (auto & e : evs[dev]) {
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, e.a, e.b));
            totals[e.cat] += ms;
            HIP_CHECK(hipEventDestroy(e.a));
            HIP_CHECK(hipEventDestroy(e.b));
        }
        double sum = 0.0;
        std::fprintf(stderr, "[profile-pp GPU %d]:", dev);
        for (int c = 0; c < kCats; ++c) {
            sum += totals[c];
            std::fprintf(stderr, " %s=%.2fms", names[c], totals[c]);
        }
        std::fprintf(stderr, " | sum=%.2fms\n", sum);
    }
    pos_ += batch;
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t> & prompt_tokens,
                                      const SamplingParams & sp,
                                      const std::function<bool(int32_t)> & is_stop,
                                      const std::function<bool(int32_t)> & on_token,
                                      GenStats * stats) {
    using Clock = std::chrono::steady_clock;
    GenStats st{};
    st.prompt_tokens = static_cast<int32_t>(prompt_tokens.size());

    uint64_t rng = sp.seed ? sp.seed : std::random_device{}();
    if (rng == 0) rng = 0x123456789abcdef0ULL;

    const auto t_pre0 = Clock::now();
    int32_t reused = sp.cache_prompt ? try_restore_prefix(prompt_tokens) : 0;
    st.cached_tokens = reused;
    if (reused == 0) {
        reset();
    }
    prefill_from(prompt_tokens, reused, nullptr);
    const auto t_pre1 = Clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (sp.cache_prompt) {
        kv_tokens_ = token_history_;
        if (token_history_.size() >= 256) {
            save_checkpoint(0);
        }
    } else {
        kv_tokens_.clear();
    }

    std::vector<int32_t> generated;
    std::vector<int32_t> recent = prompt_tokens;

    int32_t next_tok = sample_from_gpu(0, sp, rng, recent);
    generated.push_back(next_tok);
    recent.push_back(next_tok);
    st.gen_tokens = 1;
    if (is_stop(next_tok) || !on_token(next_tok) || sp.max_tokens <= 1) {
        if (stats) *stats = st;
        return generated;
    }

    const int32_t mtp_max = (has_mtp() && sp.mtp_depth > 0) ? std::min(sp.mtp_depth, 3) : 0;
    mtp_pos_ = 0;

    // Draft depth of the current cycle: always mtp_max when fixed, otherwise chosen by the
    // policy from the throughput of the cycles run so far.
    MtpDepthPolicy depth_policy;
    int32_t mtp_d = mtp_max;
    Clock::time_point cycle_t0  = Clock::now();
    int32_t           cycle_depth  = 0;   // depth of the cycle in progress (0 before the first)
    int32_t           cycle_tokens = 0;   // tokens it produced

    const auto t_dec0 = Clock::now();

    while (static_cast<int32_t>(generated.size()) < sp.max_tokens && pos_ + 1 < max_ctx_) {
        mtp_d = mtp_max;
        while (mtp_d > 0 && pos_ + mtp_d + 1 >= max_ctx_) --mtp_d;   // room for the verify batch
        if (mtp_d == 0) {
            forward_batch(&next_tok, 1, /*sync_all_logits=*/true);
            next_tok = sample_from_gpu(0, sp, rng, recent);
            generated.push_back(next_tok);
            recent.push_back(next_tok);
            st.gen_tokens++;
            if (is_stop(next_tok) || !on_token(next_tok)) break;
        } else {
            // Phase 3: BIA-TP MTP with Exact Leviathan Probabilistic Rejection Sampling + Async Catch-up!
            const auto cycle_now = Clock::now();
            if (sp.mtp_adaptive) {
                // A cycle ends when the next one starts: the verify step is synchronous, and the
                // catch-up runs while the host samples and launches the next drafts.
                if (cycle_depth > 0) {
                    depth_policy.end_cycle(cycle_depth, cycle_tokens,
                                           std::chrono::duration<double, std::milli>(cycle_now - cycle_t0).count());
                }
                mtp_d = depth_policy.begin_cycle(mtp_d, cycle_depth > 0 ? cycle_depth : mtp_d);
            }
            cycle_t0 = cycle_now;
            const bool probabilistic = (sp.temperature > 0.0f);
            std::array<int32_t, 4> verify_toks{};
            verify_toks[0] = next_tok;

            std::array<std::vector<int32_t>, 3> q_ids;
            std::array<std::vector<float>,   3> q_probs;

            // Draft 1..mtp_d using BIA-TP static MTP graph
            int32_t cur_mtp_tok = next_tok;
            for (int d = 0; d < mtp_d; ++d) {
                StepParams msp{};
                msp.pos_start   = mtp_pos_ + d;
                pos_hint_       = msp.pos_start;
                msp.ar_seq_base = ar_seq_base_;
                ar_seq_base_   += 8u;
                msp.tokens[0]   = cur_mtp_tok;

                // GPU 1 first, see forward_batch.
                for (int k = 0; k < 2; ++k) {
                    const int dev = 1 - k;
                    HIP_CHECK(hipSetDevice(dev));
                    auto & rt = rt_[dev];
                    if (d > 0) {
                        HIP_CHECK(hipMemcpyAsync(rt.mtp_h_buf, rt.mtp_res_hc,
                                                 ModelConfig::kHcDim * sizeof(float),
                                                 hipMemcpyDeviceToDevice, rt.stream));
                    }
                    HIP_CHECK(hipMemcpyAsync(rt.d_params, &msp, sizeof(StepParams), hipMemcpyHostToDevice, rt.stream));
                    if (graphs_ready_) {
                        HIP_CHECK(hipGraphLaunch(mtp_draft_exec_[dev], rt.stream));
                    } else {
                        run_mtp_step_dev(dev, 1, /*use_params_tokens=*/true, /*compute_logits=*/true);
                    }
                    HIP_CHECK(hipMemcpyAsync(h_argmax_[dev], rt.d_argmax, sizeof(ArgmaxResult),
                                             hipMemcpyDeviceToHost, rt.stream));
                    if (probabilistic) {
                        HIP_CHECK(hipMemcpyAsync(h_topk_[dev], rt.d_topk, sizeof(TopKResult),
                                                 hipMemcpyDeviceToHost, rt.stream));
                    }
                }
                for (int dev = 0; dev < 2; ++dev) {
                    HIP_CHECK(hipSetDevice(dev));
                    HIP_CHECK(hipStreamSynchronize(rt_[dev].stream));
                }

                if (!probabilistic) {
                    cur_mtp_tok = read_argmax_row(0);
                } else {
                    build_dist_from_gpu(0, sp, recent, q_ids[d], q_probs[d]);
                    float r = rand_uniform(rng);
                    cur_mtp_tok = q_ids[d].back();
                    for (size_t i = 0; i < q_probs[d].size(); ++i) {
                        r -= q_probs[d][i];
                        if (r <= 0.0f) { cur_mtp_tok = q_ids[d][i]; break; }
                    }
                }
                verify_toks[d + 1] = cur_mtp_tok;
            }

            // Target verify batch = mtp_d + 1 (saves rollback states in slots [cur_slot + 0..mtp_d])
            const int32_t pre_pos  = pos_;
            const int32_t pre_slot = cur_slot_;
            const int32_t vbatch   = mtp_d + 1;
            forward_batch(verify_toks.data(), vbatch, /*sync_all_logits=*/true);

            int32_t n_acc = 0;
            int32_t bonus_tok = -1;
            bool stopped = false;

            if (!probabilistic) {
                for (int d = 0; d < mtp_d; ++d) {
                    int32_t target_tok = sample_from_gpu(d, sp, rng, recent);
                    if (target_tok == verify_toks[d + 1]) {
                        n_acc++;
                        generated.push_back(target_tok);
                        recent.push_back(target_tok);
                        st.gen_tokens++;
                        if (is_stop(target_tok) || !on_token(target_tok) ||
                            static_cast<int32_t>(generated.size()) >= sp.max_tokens) {
                            stopped = true;
                            break;
                        }
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
            } else {
                // Exact Leviathan et al. (2023) rejection sampling: accept with min(1, p(x)/q(x)),
                // else sample from normalized residual max(0, p - q).
                std::vector<int32_t> p_ids;
                std::vector<float>   p_probs;
                for (int d = 0; d < mtp_d; ++d) {
                    const int32_t draft_tok = verify_toks[d + 1];
                    build_dist_from_gpu(d, sp, recent, p_ids, p_probs);

                    float p_x = 0.0f;
                    for (size_t i = 0; i < p_ids.size(); ++i) {
                        if (p_ids[i] == draft_tok) { p_x = p_probs[i]; break; }
                    }
                    float q_x = 0.0f;
                    for (size_t i = 0; i < q_ids[d].size(); ++i) {
                        if (q_ids[d][i] == draft_tok) { q_x = q_probs[d][i]; break; }
                    }

                    const bool accept = (q_x > 0.0f && (p_x >= q_x || rand_uniform(rng) * q_x < p_x));
                    if (accept) {
                        n_acc++;
                        generated.push_back(draft_tok);
                        recent.push_back(draft_tok);
                        st.gen_tokens++;
                        if (is_stop(draft_tok) || !on_token(draft_tok) ||
                            static_cast<int32_t>(generated.size()) >= sp.max_tokens) {
                            stopped = true;
                            break;
                        }
                    } else {
                        // Sample from residual max(0, p(v) - q(v))
                        std::vector<float> res(p_ids.size(), 0.0f);
                        float sum_res = 0.0f;
                        for (size_t i = 0; i < p_ids.size(); ++i) {
                            float qv = 0.0f;
                            for (size_t j = 0; j < q_ids[d].size(); ++j) {
                                if (q_ids[d][j] == p_ids[i]) { qv = q_probs[d][j]; break; }
                            }
                            const float diff = std::max(0.0f, p_probs[i] - qv);
                            res[i] = diff;
                            sum_res += diff;
                        }
                        if (sum_res > 0.0f) {
                            float r = rand_uniform(rng) * sum_res;
                            bonus_tok = p_ids.back();
                            for (size_t i = 0; i < res.size(); ++i) {
                                r -= res[i];
                                if (r <= 0.0f) { bonus_tok = p_ids[i]; break; }
                            }
                        } else {
                            // Numerical fallback: sample directly from p
                            float r = rand_uniform(rng);
                            bonus_tok = p_ids.back();
                            for (size_t i = 0; i < p_probs.size(); ++i) {
                                r -= p_probs[i];
                                if (r <= 0.0f) { bonus_tok = p_ids[i]; break; }
                            }
                        }
                        break;
                    }
                }
            }

            if (!stopped && bonus_tok < 0) {
                bonus_tok = sample_from_gpu(mtp_d, sp, rng, recent);
            }

            st.mtp_steps++;
            st.mtp_drafted  += mtp_d;
            st.mtp_accepted += n_acc;
            st.mtp_depth_hist[mtp_d]++;
            cycle_depth  = mtp_d;
            cycle_tokens = n_acc + 1;

            // Rollback trunk pos, cur_slot, and token_history to exact accepted count
            pos_      = pre_pos + 1 + n_acc;
            cur_slot_ = (pre_slot + n_acc) & 3;
            token_history_.resize(static_cast<size_t>(pos_));

            if (stopped) break;

            // Async static-graph MTP KV catch-up (zero host sync!) + copy ground-truth trunk h[n_acc] -> mtp_h_buf[0]
            if (n_acc > 0) {
                run_mtp_catchup_async(verify_toks.data() + 1, n_acc, mtp_pos_ + 1);
                for (int dev = 0; dev < 2; ++dev) {
                    HIP_CHECK(hipSetDevice(dev));
                    auto & rt = rt_[dev];
                    HIP_CHECK(hipMemcpyAsync(rt.mtp_h_buf,
                                             rt.mtp_h_buf + static_cast<size_t>(n_acc) * ModelConfig::kHcDim,
                                             ModelConfig::kHcDim * sizeof(float),
                                             hipMemcpyDeviceToDevice, rt.stream));
                }
            }
            mtp_pos_ += 1 + n_acc;

            next_tok = bonus_tok;
            generated.push_back(next_tok);
            recent.push_back(next_tok);
            st.gen_tokens++;
            if (is_stop(next_tok) || !on_token(next_tok)) break;
        }
    }

    const auto t_dec1 = Clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

    if (sp.cache_prompt) {
        kv_tokens_ = token_history_;
        if (token_history_.size() >= 256) {
            save_checkpoint(0);
        }
    } else {
        kv_tokens_.clear();
    }

    if (stats) *stats = st;
    return generated;
}

} // namespace qwen4
