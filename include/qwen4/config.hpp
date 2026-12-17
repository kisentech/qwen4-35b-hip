#pragma once

#include <array>
#include <cstdint>

namespace qwen4 {

// Compile-time constants for Qwen4-35B-A3B (qwen4exp architecture).
struct ModelConfig {
    static constexpr int32_t kNumLayers        = 40;     // trunk layers: blk.0 .. blk.39
    static constexpr int32_t kMtpLayerIndex    = 40;     // bundled MTP block: blk.40
    static constexpr int32_t kTotalBlocks      = 41;
    static constexpr int32_t kFullAttnInterval = 4;      // full attn at 3, 7, 11, ..., 39 (+40 MTP)

    static constexpr int32_t kVocabSize        = 248320;
    static constexpr int32_t kHiddenSize       = 2048;
    static constexpr float   kRmsEps           = 1e-6f;

    // Hyper-Connections (4 parallel residual streams)
    static constexpr int32_t kHcCount          = 4;
    static constexpr int32_t kHcDim            = kHiddenSize * kHcCount; // 8192
    static constexpr int32_t kHcLowRank        = 256;

    // Full Attention + Qwen Sparse Attention (QSA) Indexer
    static constexpr int32_t kNumAttnHeads     = 16;
    static constexpr int32_t kNumKvHeads       = 2;
    static constexpr int32_t kHeadDim          = 256;
    static constexpr int32_t kRopeDim          = 64;
    static constexpr float   kRopeTheta        = 10000000.0f;

    static constexpr int32_t kIndexerHeads     = 4;
    static constexpr int32_t kIndexerHeadDim   = 128;
    static constexpr int32_t kIndexerTopK      = 2048;
    static constexpr int32_t kIndexerKPool     = 4;      // compress_ratio = 4 -> 512 blocks
    static constexpr int32_t kIndexerTopPools  = kIndexerTopK / kIndexerKPool; // 512

    // Linear Attention / Gated DeltaNet (30 trunk layers)
    static constexpr int32_t kSsmConvKernel    = 4;
    static constexpr int32_t kSsmStateSize     = 128;    // head_k_dim == head_v_dim == 128
    static constexpr int32_t kSsmNumKHeads     = 16;     // ssm_n_group
    static constexpr int32_t kSsmNumVHeads     = 32;     // ssm_dt_rank (2 V-heads per K-head: kh = vh % 16)
    static constexpr int32_t kSsmInnerSize     = 4096;   // 32 * 128
    static constexpr int32_t kSsmConvDim       = 8192;   // 2 * (16 * 128) + 4096

    // Mixture of Experts + Shared Expert (all 40 trunk layers + MTP blk.40)
    static constexpr int32_t kNumExperts       = 256;
    static constexpr int32_t kNumExpertsUsed   = 8;
    static constexpr int32_t kExpertFFN        = 512;
    static constexpr int32_t kSharedFFN        = 512;

    // PLE N-gram Embeddings (layer 1 only)
    static constexpr int32_t kPleLayer         = 1;
    static constexpr int32_t kPleNgramSize     = 3;
    static constexpr int32_t kPleHeadsPerNgram = 8;
    static constexpr int32_t kPleNumHeads      = 16;     // (3 - 1) * 8
    static constexpr int32_t kPleHeadDim       = 128;    // 16 * 128 = 2048
    static constexpr int32_t kPleConvKernel    = 4;
    static constexpr int32_t kPleConvHist      = (kPleConvKernel - 1) * kPleNgramSize; // 9

    static constexpr bool is_full_attn(int32_t layer) {
        return layer == kMtpLayerIndex || ((layer + 1) % kFullAttnInterval == 0);
    }

    static constexpr bool is_linear_attn(int32_t layer) {
        return layer < kNumLayers && !is_full_attn(layer);
    }

    static constexpr bool is_ple(int32_t layer) {
        return layer == kPleLayer;
    }
};

// Runtime PLE metadata loaded from GGUF
struct PleConfig {
    bool     present        = false;
    int32_t  eos_token_id   = 248044;
    int32_t  image_token_id = 248056;
    std::array<uint64_t, ModelConfig::kPleNgramSize> multipliers{};
    std::array<uint32_t, ModelConfig::kPleNumHeads>  head_offsets{};
    std::array<uint32_t, ModelConfig::kPleNumHeads>  head_vocab_sizes{};
};

// Bandwidth-Intensity-Aware Asymmetric Tensor Parallelism (BIA-TP) plan.
// Device 0 = RX 7800 XT (gfx1101, 495.1 GB/s, 16 GiB, Chipset Gen3 x4)
// Device 1 = RX 9060 XT (gfx1200, 282.2 GB/s, 16 GiB, CPU Gen4 x16)
struct SplitPlan {
    std::array<int32_t, 2> ssm_k_heads   = { 10, 6 };       // 62.5% : 37.5% (20 : 12 V-heads)
    std::array<int32_t, 2> attn_kv_heads = { 1, 1 };        // 50.0% : 50.0% (8 : 8 Q-heads, 0 KV dup)
    std::array<int32_t, 2> exp_ffn       = { 256, 256 };    // Intra-expert FFN split (multiples of 32; 256:256 or 288:224)
    std::array<int32_t, 2> vocab_rows    = { 158976, 89344 }; // 64.0% : 36.0% (multiples of 16)
    std::array<int32_t, 2> shexp_ffn     = { 256, 256 };      // Shared-expert FFN split (multiples of 32, sum=512; 512:0 = GPU 0 only)
    bool                   load_mtp        = true;
    int32_t                host_moe_layers = 0;               // Number of trunk MoE layers offloaded to mapped host RAM (GPU 1 Gen4 x16)

    int32_t ssm_v_heads(int dev) const { return ssm_k_heads[dev] * 2; }
    int32_t attn_q_heads(int dev) const { return attn_kv_heads[dev] * 8; }
    int32_t vocab_offset(int dev) const { return dev == 0 ? 0 : vocab_rows[0]; }
    int32_t exp_ffn_offset(int dev) const { return dev == 0 ? 0 : exp_ffn[0]; }
    int32_t shexp_ffn_offset(int dev) const { return dev == 0 ? 0 : shexp_ffn[0]; }
};

} // namespace qwen4
