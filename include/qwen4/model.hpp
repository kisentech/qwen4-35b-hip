#pragma once

#include "qwen4/config.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/wtile.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct DeviceTensor {
    void *   ptr   = nullptr;
    GgmlType type  = GgmlType::F32;
    int32_t  cols  = 0;
    int32_t  rows  = 0;
    int32_t  depth = 1;
    size_t   bytes = 0;
};

struct LayerWeights {
    int32_t layer_idx    = -1;
    int32_t device_id    = -1;
    bool    is_full_attn    = false;
    bool    is_ple          = false;
    bool    has_shexp       = false;
    int32_t shexp_ffn_local = 0;
    bool    has_routed_moe  = true;  // false on GPU 0 when routed MoE is offloaded to GPU 1 mapped host RAM
    bool    moe_on_host    = false; // true when routed MoE experts live in pinned mapped host RAM

    // Replicated Hyper-Connections (zero cross-GPU AR)
    DeviceTensor hc_attn_norm;         // [8192] F32
    WTileMatrix  hc_attn_down_inject;  // [8192 -> 260]
    WTileMatrix  hc_attn_up;           // [256 -> 8192]

    DeviceTensor hc_ffn_norm;          // [8192] F32
    WTileMatrix  hc_ffn_down_inject;   // [8192 -> 260]
    WTileMatrix  hc_ffn_up;            // [256 -> 8192]

    // Layer-1 PLE (replicated on both GPUs; only 4 KiB/tok BF16 ple_emb crosses PCIe once)
    DeviceTensor ple_kv;               // [2048 -> 10240] BF16 fused ([ple_key(8192) | ple_value(2048)])
    DeviceTensor ple_norm_key;         // [8192] F32
    DeviceTensor ple_norm_query;       // [8192] F32
    DeviceTensor ple_norm_conv;        // [8192] F32
    DeviceTensor ple_conv1d;           // [4, 8192] F16

    // Full Attention (sharded 8:8 Q-heads, 1:1 KV-head) + Replicated QSA Indexer
    WTileMatrix  attn_qkv;             // [2048 -> 4608] fused ([Q_local(4096) | K_local(256) | V_local(256)])
    WTileMatrix  attn_output;          // [2048 -> 2048] col-sharded
    DeviceTensor attn_q_norm;          // [256] F32
    DeviceTensor attn_k_norm;          // [256] F32

    DeviceTensor index_qk_proj;        // [2048 -> 640] BF16 fused ([index_q(512) | index_k(128)])
    DeviceTensor index_q_norm;         // [128] F32
    DeviceTensor index_k_norm;         // [128] F32

    // Linear Attention / Gated DeltaNet (sharded 10:6 K-groups = 20:12 V-heads)
    WTileMatrix  attn_qkvz_ba;         // [2048 -> 7720 / 4632] fused ([Q|K|V|Z|beta|alpha])
    DeviceTensor ssm_conv1d;           // [4, conv_dim_local] F32
    DeviceTensor ssm_dt_bias;          // [v_local] F32
    DeviceTensor ssm_a;                // [v_local] F32
    DeviceTensor ssm_norm;             // [128] F32
    WTileMatrix  ssm_out;              // [v_local*128 -> 2048] col-sharded

    // MoE (replicated F32 router + intra-expert sharded experts + GPU0-only shared expert)
    DeviceTensor ffn_gate_inp;         // [2048 -> 256] F32 (exact router)
    WTileMatrix  ffn_gate_up_exps;     // [2048 -> 2*exp_ffn_local, 256] fused [Gate|Up]
    WTileMatrix  ffn_down_exps;        // [exp_ffn_local -> 2048, 256] col-sharded

    DeviceTensor ffn_gate_inp_shexp;   // [2048] F32 (GPU 0 only)
    WTileMatrix  ffn_gate_up_shexp;    // [2048 -> 1024] fused [gate|up] (GPU 0 only)
    WTileMatrix  ffn_down_shexp;       // [512 -> 2048] (GPU 0 only)
};

struct MtpGpuWeights {
    bool         present = false;
    DeviceTensor enorm;                // [2048] F32
    DeviceTensor hnorm;                // [8192] F32 (full 8192-dim RMSNorm!)
    WTileMatrix  eh_proj;              // [4096 -> 2048]
    DeviceTensor hc_head_norm;         // [8192] F32
    WTileMatrix  hc_head_down;         // [8192 -> 256]
    WTileMatrix  hc_head_up;           // [256 -> 8192]
    LayerWeights block;                // Full Attn + MoE (blk.40), BIA-TP sharded!
};

struct GpuWeights {
    int    device_id        = 0;
    void * arena_ptr        = nullptr;
    size_t arena_bytes      = 0;
    void * host_arena_ptr   = nullptr; // GPU 1 mapped host RAM arena for offloaded MoE layers
    size_t host_arena_bytes = 0;

    DeviceTensor                                      token_embd; // GPU 1 only (saves 398 MiB on GPU 0)
    std::array<LayerWeights, ModelConfig::kNumLayers> layers;

    DeviceTensor  output_hc_norm;      // [8192] F32 (replicated)
    WTileMatrix   output_hc_down;      // [8192 -> 256] (replicated)
    WTileMatrix   output_hc_up;        // [256 -> 8192] (replicated)
    WTileMatrix   output;              // [2048 -> vocab_local] (64:36 vocab-sharded!)

    MtpGpuWeights mtp;
};

// Host-side lazy N-gram PLE table reader (6-thread parallel gather -> BF16)
struct PleHostTable {
    bool            present     = false;
    int             fd          = -1;
    bool            owns_fd     = false;
    const uint8_t * mapped_base = nullptr;
    size_t          mapped_size = 0;
    uint64_t        file_offset = 0;
    GgmlType        type        = GgmlType::Q5_1;
    int64_t         head_dim    = 128;
    int64_t         num_rows    = 0;
    size_t          row_bytes   = 0;
    PleConfig       cfg;

    void close_owned();
    bool override_bf16_file(const std::string & path);

    // Parallel 6-thread lookup + dequant directly to BF16 [n_tokens, 2048] (half the H2D bytes of FP32!)
    void gather_bf16(const int32_t * history, int32_t start_pos, int32_t n_tokens, uint16_t * out_bf16) const;
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();

    ModelWeights(const ModelWeights &) = delete;
    ModelWeights & operator=(const ModelWeights &) = delete;

    bool load(const GgufFile & gguf, const SplitPlan & plan);
    bool override_ple_bf16(const std::string & path) { return ple_table_.override_bf16_file(path); }
    void free_all();

    const SplitPlan &    plan() const { return plan_; }
    const GpuWeights &   gpu(int dev) const { return gpus_[dev]; }
    const PleHostTable & ple_table() const { return ple_table_; }
    bool                 has_mtp() const { return gpus_[0].mtp.present && gpus_[1].mtp.present; }
    bool                 has_host_moe() const { return gpus_[1].host_arena_bytes > 0; }
    size_t               arena_bytes(int dev) const { return gpus_[dev].arena_bytes; }
    size_t               host_arena_bytes() const { return gpus_[1].host_arena_bytes; }

private:
    SplitPlan                   plan_;
    std::array<GpuWeights, 2>   gpus_;
    PleHostTable                ple_table_;
};

} // namespace qwen4
