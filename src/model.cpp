#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "qwen4/model.hpp"
#include "qwen4/hip_utils.hpp"
#include "qwen4/quants.hpp"

#include <hip/hip_runtime.h>

namespace qwen4 {

namespace {

inline float fp16_to_fp32(uint16_t h) {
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

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u); // round-to-nearest-even
    return static_cast<uint16_t>(u >> 16);
}

void dequantize_row_q5_1_to_bf16(const block_q5_1 * blocks, uint16_t * dst, int64_t k) {
    const int64_t nb = k / QK5_1;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float m = fp16_to_fp32(blocks[i].m);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[i].qh, sizeof(qh));
        for (int j = 0; j < QK5_1 / 2; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) & 1u) << 4);
            const uint8_t xh_1 = static_cast<uint8_t>(((qh >> (j + 16)) & 1u) << 4);
            const int32_t x0   = static_cast<int32_t>((blocks[i].qs[j] & 0x0Fu) | xh_0);
            const int32_t x1   = static_cast<int32_t>((blocks[i].qs[j] >> 4) | xh_1);
            dst[i * QK5_1 + j]             = f32_to_bf16(static_cast<float>(x0) * d + m);
            dst[i * QK5_1 + j + QK5_1 / 2] = f32_to_bf16(static_cast<float>(x1) * d + m);
        }
    }
}

void dequantize_row_q8_0_to_bf16(const block_q8_0 * blocks, uint16_t * dst, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; ++i) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, &blocks[i].d, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        for (int j = 0; j < QK8_0; ++j) {
            dst[i * QK8_0 + j] = f32_to_bf16(static_cast<float>(blocks[i].qs[j]) * d);
        }
    }
}

void dequantize_row_q4_0_to_bf16(const block_q4_0 * blocks, uint16_t * dst, int64_t k) {
    const int64_t nb = k / QK4_0;
    for (int64_t i = 0; i < nb; ++i) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, &blocks[i].d, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const int32_t x0 = static_cast<int32_t>(blocks[i].qs[j] & 0x0Fu) - 8;
            const int32_t x1 = static_cast<int32_t>(blocks[i].qs[j] >> 4) - 8;
            dst[i * QK4_0 + j]             = f32_to_bf16(static_cast<float>(x0) * d);
            dst[i * QK4_0 + j + QK4_0 / 2] = f32_to_bf16(static_cast<float>(x1) * d);
        }
    }
}

inline size_t align_up(size_t v, size_t a = 256) {
    return (v + a - 1) & ~(a - 1);
}

// Staged host-to-device arena builder: packs and uploads one tensor at a time into a pre-sized GPU or
// mapped-host arena, avoiding holding 26 GiB of repacked weights in host RAM simultaneously.
struct ArenaBuilder {
    int       dev        = 0;
    size_t    cur_offset = 0;
    uint8_t * base       = nullptr; // host pointer if is_host, device pointer otherwise
    uint8_t * dev_base   = nullptr; // device pointer returned to kernels (equals base for VRAM)
    bool      is_host    = false;

    size_t alloc_off(size_t bytes, size_t align = 256) {
        const size_t off = align_up(cur_offset, align);
        cur_offset = off + bytes;
        return off;
    }

    void * alloc(size_t bytes, size_t align = 256) {
        const size_t off = alloc_off(bytes, align);
        return base ? (base + off) : nullptr;
    }

    void upload_raw(const void * src, DeviceTensor & dst, GgmlType type, int32_t cols, int32_t rows, int32_t depth = 1) {
        const size_t elems = static_cast<size_t>(cols) * rows * depth;
        const size_t bytes = (elems / ggml_type_block_size(type)) * ggml_type_byte_size(type);
        dst.type  = type;
        dst.cols  = cols;
        dst.rows  = rows;
        dst.depth = depth;
        dst.bytes = bytes;
        const size_t off = alloc_off(bytes, 256);
        if (base) {
            dst.ptr = (is_host ? dev_base : base) + off;
            if (is_host) {
                std::memcpy(base + off, src, bytes);
            } else {
                HIP_CHECK(hipMemcpy(base + off, src, bytes, hipMemcpyHostToDevice));
            }
        }
    }

    void upload_wtile_meta(const PackedHostBuffer & buf, WTileMatrix & dst) {
        dst.kind                = buf.kind;
        dst.rows                = buf.rows;
        dst.rows_pad            = buf.rows_pad;
        dst.cols                = buf.cols;
        dst.depth               = buf.depth;
        dst.super_cols          = buf.super_cols;
        dst.tiles_bytes         = buf.tiles.size();
        dst.scale_bytes         = buf.super_scale.size();
        dst.expert_tile_stride  = buf.expert_tile_stride;
        dst.expert_scale_stride = buf.expert_scale_stride;
        const size_t toff = alloc_off(dst.tiles_bytes, 256);
        const size_t soff = (dst.scale_bytes > 0) ? alloc_off(dst.scale_bytes, 256) : 0;
        if (base) {
            uint8_t * dbase = is_host ? dev_base : base;
            dst.tiles       = dbase + toff;
            dst.super_scale = (dst.scale_bytes > 0) ? (dbase + soff) : nullptr;
            if (is_host) {
                std::memcpy(base + toff, buf.tiles.data(), dst.tiles_bytes);
                if (dst.scale_bytes > 0) {
                    std::memcpy(base + soff, buf.super_scale.data(), dst.scale_bytes);
                }
            } else {
                HIP_CHECK(hipMemcpy(base + toff, buf.tiles.data(), dst.tiles_bytes, hipMemcpyHostToDevice));
                if (dst.scale_bytes > 0) {
                    HIP_CHECK(hipMemcpy(base + soff, buf.super_scale.data(), dst.scale_bytes, hipMemcpyHostToDevice));
                }
            }
        }
    }

    void reserve_wtile(GgmlType type, int32_t rows, int32_t cols, int32_t depth) {
        const int32_t rows_pad   = (rows + kWTileRows - 1) & ~(kWTileRows - 1);
        const int32_t n_rt       = rows_pad / kWTileRows;
        const int32_t n_ct       = cols / kWTileCols;
        const int32_t super_cols = (cols + QK_K - 1) / QK_K;
        size_t tile_sz = 0, scale_sz = 0;
        if (type == GgmlType::Q8_0)      { tile_sz = sizeof(WTileQ8);   scale_sz = 0; }
        else if (type == GgmlType::Q6_K) { tile_sz = sizeof(WTileQ6);   scale_sz = sizeof(__half); }
        else if (type == GgmlType::Q5_K) { tile_sz = sizeof(WTileQ5);   scale_sz = sizeof(__half2); }
        else if (type == GgmlType::Q4_K) { tile_sz = sizeof(WTileQ4K);  scale_sz = sizeof(__half2); }
        else if (type == GgmlType::Q4_0) { tile_sz = sizeof(WTileQ4_0); scale_sz = 0; }
        const size_t tbytes = static_cast<size_t>(n_rt) * n_ct * tile_sz * depth;
        const size_t sbytes = static_cast<size_t>(rows_pad) * super_cols * scale_sz * depth;
        alloc(tbytes, 256);
        if (sbytes > 0) alloc(sbytes, 256);
    }
};

// Build DeltaNet local V-head original indices for dev (kh = vh % 16):
// GPU 0 (10 K-heads: 0..9): V-heads {0..9, 16..25} -> lkh = lvh % 10!
// GPU 1 (6 K-heads: 10..15): V-heads {10..15, 26..31} -> lkh = lvh % 6!
std::vector<int32_t> ssm_local_k_heads(int dev, const SplitPlan & plan) {
    const int32_t k0 = (dev == 0) ? 0 : plan.ssm_k_heads[0];
    const int32_t kn = plan.ssm_k_heads[dev];
    std::vector<int32_t> out(kn);
    for (int32_t i = 0; i < kn; ++i) out[i] = k0 + i;
    return out;
}

std::vector<int32_t> ssm_local_v_heads(int dev, const SplitPlan & plan) {
    const int32_t k0 = (dev == 0) ? 0 : plan.ssm_k_heads[0];
    const int32_t kn = plan.ssm_k_heads[dev];
    std::vector<int32_t> out;
    out.reserve(kn * 2);
    for (int32_t g = 0; g < 2; ++g) {
        for (int32_t i = 0; i < kn; ++i) {
            out.push_back(g * ModelConfig::kSsmNumKHeads + k0 + i);
        }
    }
    return out;
}

} // namespace

void PleHostTable::close_owned() {
    if (owns_fd) {
        if (mapped_base && mapped_base != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(mapped_base), mapped_size);
        }
        if (fd >= 0) ::close(fd);
        owns_fd     = false;
        fd          = -1;
        mapped_base = nullptr;
        mapped_size = 0;
    }
}

bool PleHostTable::override_bf16_file(const std::string & path) {
    if (!present) {
        std::fprintf(stderr, "PleHostTable: cannot override PLE (model has no PLE config)\n");
        return false;
    }
    int nfd = ::open(path.c_str(), O_RDONLY);
    if (nfd < 0) {
        std::fprintf(stderr, "PleHostTable: failed to open BF16 PLE file: %s\n", path.c_str());
        return false;
    }
    struct stat st {};
    const size_t expected = static_cast<size_t>(num_rows) * static_cast<size_t>(head_dim) * sizeof(uint16_t);
    if (fstat(nfd, &st) != 0 || static_cast<size_t>(st.st_size) < expected) {
        std::fprintf(stderr, "PleHostTable: %s too small (%lld bytes, expected >= %zu)\n",
                     path.c_str(), static_cast<long long>(st.st_size), expected);
        ::close(nfd);
        return false;
    }
    void * m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, nfd, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "PleHostTable: mmap failed for %s\n", path.c_str());
        ::close(nfd);
        return false;
    }
    madvise(m, static_cast<size_t>(st.st_size), MADV_RANDOM);

    close_owned();
    fd          = nfd;
    owns_fd     = true;
    mapped_base = static_cast<const uint8_t *>(m);
    mapped_size = static_cast<size_t>(st.st_size);
    file_offset = 0;
    type        = GgmlType::BF16;
    row_bytes   = static_cast<size_t>(head_dim) * sizeof(uint16_t);

    std::fprintf(stderr, "PleHostTable: overridden with BF16 table %s (%.2f GiB, %lld rows x %lld)\n",
                 path.c_str(), static_cast<double>(st.st_size) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<long long>(num_rows), static_cast<long long>(head_dim));
    return true;
}

void PleHostTable::gather_bf16(const int32_t * history, int32_t start_pos, int32_t n_tokens, uint16_t * out_bf16) const {
    if (!present || (!mapped_base && fd < 0)) {
        std::memset(out_bf16, 0, static_cast<size_t>(n_tokens) * ModelConfig::kHiddenSize * sizeof(uint16_t));
        return;
    }

    constexpr int32_t n_gram   = ModelConfig::kPleNgramSize;     // 3
    constexpr int32_t n_heads  = ModelConfig::kPleNumHeads;      // 16
    constexpr int32_t per_gram = ModelConfig::kPleHeadsPerNgram; // 8
    const int64_t     eos      = cfg.eos_token_id;

    uint64_t rows_stack[4 * n_heads];
    std::vector<uint64_t> rows_vec;
    uint64_t * row_ptr = rows_stack;
    if (n_tokens > 4) {
        rows_vec.resize(static_cast<size_t>(n_tokens) * n_heads);
        row_ptr = rows_vec.data();
    }

    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t pos = start_pos + i;
        int64_t ctx[n_gram];
        ctx[0] = history[pos];
        bool cut = false;
        for (int32_t s = 1; s < n_gram; ++s) {
            const int32_t p = pos - s;
            const int32_t t = (cut || p < 0) ? -1 : history[p];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
            for (int32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[j];
            }
            const int32_t base = (n - 2) * per_gram;
            for (int32_t g = 0; g < per_gram; ++g) {
                const int32_t h_i = base + g;
                row_ptr[i * n_heads + h_i] = (mixed % cfg.head_vocab_sizes[h_i]) + cfg.head_offsets[h_i];
            }
        }
    }

    const int32_t total_rows = n_tokens * n_heads;
    if (mapped_base) {
        // Deduplicate page-aligned MADV_WILLNEED for large batches
        constexpr uintptr_t kPageMask = ~static_cast<uintptr_t>(4095);
        if (n_tokens <= 8) {
            for (int32_t r = 0; r < total_rows; ++r) {
                const uint8_t * ptr = mapped_base + row_ptr[r] * row_bytes;
                void * page = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(ptr) & kPageMask);
                size_t len  = static_cast<size_t>((ptr + row_bytes) - static_cast<const uint8_t *>(page));
                madvise(page, len, MADV_WILLNEED);
            }
        } else {
            std::vector<uintptr_t> pages;
            pages.reserve(total_rows);
            for (int32_t r = 0; r < total_rows; ++r) {
                const uint8_t * ptr = mapped_base + row_ptr[r] * row_bytes;
                pages.push_back(reinterpret_cast<uintptr_t>(ptr) & kPageMask);
            }
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            for (uintptr_t pg : pages) {
                madvise(reinterpret_cast<void *>(pg), 4096, MADV_WILLNEED);
            }
        }

        auto decode_range = [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                const uint8_t * ptr = mapped_base + row_ptr[r] * row_bytes;
                uint16_t * dst = out_bf16 + static_cast<size_t>(r) * head_dim;
                if (type == GgmlType::BF16) {
                    std::memcpy(dst, ptr, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                } else if (type == GgmlType::Q8_0) {
                    dequantize_row_q8_0_to_bf16(reinterpret_cast<const block_q8_0 *>(ptr), dst, head_dim);
                } else if (type == GgmlType::Q4_0) {
                    dequantize_row_q4_0_to_bf16(reinterpret_cast<const block_q4_0 *>(ptr), dst, head_dim);
                } else {
                    dequantize_row_q5_1_to_bf16(reinterpret_cast<const block_q5_1 *>(ptr), dst, head_dim);
                }
            }
        };

        if (n_tokens < 32) {
            decode_range(0, total_rows);
        } else {
            constexpr int kThreads = 6;
            std::thread pool[kThreads];
            for (int t = 0; t < kThreads; ++t) {
                const int32_t r0 = (total_rows * t) / kThreads;
                const int32_t r1 = (total_rows * (t + 1)) / kThreads;
                pool[t] = std::thread(decode_range, r0, r1);
            }
            for (auto & th : pool) th.join();
        }
    } else {
        uint8_t row_buf[256];
        for (int32_t r = 0; r < total_rows; ++r) {
            const uint64_t off = file_offset + row_ptr[r] * row_bytes;
            ssize_t rd = ::pread(fd, row_buf, row_bytes, static_cast<off_t>(off));
            uint16_t * dst = out_bf16 + static_cast<size_t>(r) * head_dim;
            if (rd != static_cast<ssize_t>(row_bytes)) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                continue;
            }
            if (type == GgmlType::BF16) {
                std::memcpy(dst, row_buf, static_cast<size_t>(head_dim) * sizeof(uint16_t));
            } else if (type == GgmlType::Q8_0) {
                dequantize_row_q8_0_to_bf16(reinterpret_cast<const block_q8_0 *>(row_buf), dst, head_dim);
            } else if (type == GgmlType::Q4_0) {
                dequantize_row_q4_0_to_bf16(reinterpret_cast<const block_q4_0 *>(row_buf), dst, head_dim);
            } else {
                dequantize_row_q5_1_to_bf16(reinterpret_cast<const block_q5_1 *>(row_buf), dst, head_dim);
            }
        }
    }
}

ModelWeights::~ModelWeights() {
    free_all();
}

void ModelWeights::free_all() {
    for (int d = 0; d < 2; ++d) {
        if (gpus_[d].arena_ptr) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipFree(gpus_[d].arena_ptr));
            gpus_[d].arena_ptr   = nullptr;
            gpus_[d].arena_bytes = 0;
        }
        if (gpus_[d].host_arena_ptr) {
            HIP_CHECK(hipHostFree(gpus_[d].host_arena_ptr));
            gpus_[d].host_arena_ptr   = nullptr;
            gpus_[d].host_arena_bytes = 0;
        }
        gpus_[d] = GpuWeights{};
    }
    ple_table_.close_owned();
    ple_table_ = PleHostTable{};
}

bool ModelWeights::load(const GgufFile & gguf, const SplitPlan & plan) {
    free_all();
    plan_ = plan;
    auto t0 = std::chrono::steady_clock::now();

    // Validate SplitPlan invariants
    if (plan_.ssm_k_heads[0] + plan_.ssm_k_heads[1] != ModelConfig::kSsmNumKHeads ||
        plan_.attn_kv_heads[0] + plan_.attn_kv_heads[1] != ModelConfig::kNumKvHeads ||
        plan_.exp_ffn[0] + plan_.exp_ffn[1] != ModelConfig::kExpertFFN ||
        plan_.vocab_rows[0] + plan_.vocab_rows[1] != ModelConfig::kVocabSize) {
        std::fprintf(stderr, "ModelWeights: invalid BIA-TP SplitPlan dimensions\n");
        return false;
    }

    // 1. Setup lazy PLE host table
    if (const TensorInfo * ple_t = gguf.find_tensor("per_layer_token_embd.weight")) {
        const auto & mult = gguf.get_u64_array("qwen4exp.ple.layer_multipliers");
        const auto & offs = gguf.get_u64_array("qwen4exp.ple.head_offsets");
        const auto & vocs = gguf.get_u64_array("qwen4exp.ple.head_vocab_sizes");
        if (mult.size() >= ModelConfig::kPleNgramSize &&
            offs.size() >= ModelConfig::kPleNumHeads &&
            vocs.size() >= ModelConfig::kPleNumHeads) {
            ple_table_.present     = true;
            ple_table_.fd          = gguf.tensor_fd(*ple_t);
            ple_table_.mapped_base = gguf.tensor_data(*ple_t);
            ple_table_.file_offset = gguf.tensor_file_offset(*ple_t);
            ple_table_.type        = ple_t->type;
            ple_table_.head_dim    = ple_t->dims[0];
            ple_table_.num_rows    = ple_t->dims[1];
            ple_table_.row_bytes   = (static_cast<size_t>(ple_table_.head_dim) / ggml_type_block_size(ple_t->type)) *
                                     ggml_type_byte_size(ple_t->type);
            ple_table_.cfg.present        = true;
            ple_table_.cfg.eos_token_id   = static_cast<int32_t>(gguf.get_u32("qwen4exp.ple.eos_token_id", 248044));
            ple_table_.cfg.image_token_id = static_cast<int32_t>(gguf.get_u32("qwen4exp.ple.image_token_id", 248056));
            for (int i = 0; i < ModelConfig::kPleNgramSize; ++i) ple_table_.cfg.multipliers[i] = mult[i];
            for (int i = 0; i < ModelConfig::kPleNumHeads; ++i) {
                ple_table_.cfg.head_offsets[i]     = static_cast<uint32_t>(offs[i]);
                ple_table_.cfg.head_vocab_sizes[i] = static_cast<uint32_t>(vocs[i]);
            }
        }
    }

    const bool has_mtp_tensors = plan_.load_mtp && (gguf.find_tensor("blk.40.nextn.eh_proj.weight") != nullptr);

    // Select trunk MoE layers to offload to GPU 1 mapped host RAM (heaviest layers first, ties broken by higher layer idx)
    std::array<bool, ModelConfig::kTotalBlocks> host_moe_mask{};
    const int32_t n_host_moe = std::max(0, std::min(plan_.host_moe_layers, ModelConfig::kNumLayers));
    if (n_host_moe > 0) {
        struct LayerSize { size_t bytes; int32_t idx; };
        std::vector<LayerSize> sz;
        sz.reserve(ModelConfig::kNumLayers);
        for (int32_t il = 0; il < ModelConfig::kNumLayers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const auto * t_ge = gguf.find_tensor(p + "ffn_gate_exps.weight");
            const auto * t_ue = gguf.find_tensor(p + "ffn_up_exps.weight");
            const auto * t_de = gguf.find_tensor(p + "ffn_down_exps.weight");
            size_t b = (t_ge ? t_ge->nbytes : 0) + (t_ue ? t_ue->nbytes : 0) + (t_de ? t_de->nbytes : 0);
            sz.push_back({ b, il });
        }
        std::sort(sz.begin(), sz.end(), [](const LayerSize & a, const LayerSize & b) {
            if (a.bytes != b.bytes) return a.bytes > b.bytes;
            return a.idx > b.idx;
        });
        std::vector<int32_t> picked;
        picked.reserve(n_host_moe);
        for (int32_t i = 0; i < n_host_moe; ++i) {
            host_moe_mask[sz[i].idx] = true;
            picked.push_back(sz[i].idx);
        }
        std::sort(picked.begin(), picked.end());
        std::fprintf(stderr, "ModelWeights[BIA-TP]: offloading %d MoE layer(s) to GPU 1 mapped host RAM:", n_host_moe);
        for (int32_t il : picked) std::fprintf(stderr, " %d", il);
        std::fprintf(stderr, "\n");
    }

    auto req_tensor = [&](const std::string & name) -> const TensorInfo * {
        const TensorInfo * info = gguf.find_tensor(name);
        if (!info) {
            std::fprintf(stderr, "ModelWeights: missing required tensor '%s'\n", name.c_str());
        }
        return info;
    };

    // Two-pass ArenaBuilder per GPU: pass 0 measures exact byte size, pass 1 allocates & repacks/uploads!
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & gw = gpus_[d];
        gw.device_id = d;

        const auto k_heads = ssm_local_k_heads(d, plan_);
        const auto v_heads = ssm_local_v_heads(d, plan_);
        const int32_t k_local   = plan_.ssm_k_heads[d];
        const int32_t v_local   = plan_.ssm_v_heads(d);
        const int32_t kv_local  = plan_.attn_kv_heads[d];
        const int32_t q_local   = plan_.attn_q_heads(d);
        const int32_t exp_start = plan_.exp_ffn_offset(d);
        const int32_t exp_cnt   = plan_.exp_ffn[d];

        ArenaBuilder ab;
        ab.dev = d;
        ArenaBuilder host_ab;
        host_ab.dev     = d;
        host_ab.is_host = true;

        auto process_block = [&](int il, LayerWeights & lw, bool upload) -> bool {
            const int32_t shexp_start = plan_.shexp_ffn_offset(d);
            const int32_t shexp_cnt   = plan_.shexp_ffn[d];
            lw.layer_idx       = il;
            lw.device_id       = d;
            lw.is_full_attn    = ModelConfig::is_full_attn(il);
            lw.is_ple          = ModelConfig::is_ple(il);
            lw.shexp_ffn_local = shexp_cnt;
            lw.has_shexp       = (shexp_cnt > 0);
            lw.moe_on_host     = host_moe_mask[il];
            lw.has_routed_moe  = !lw.moe_on_host || (d == 1);

            const std::string p = "blk." + std::to_string(il) + ".";

            // Replicated Hyper-Connections
            const auto * t_hcan = req_tensor(p + "hc_attn_norm.weight");
            const auto * t_hcad = req_tensor(p + "hc_attn_down_inject.weight");
            const auto * t_hcau = req_tensor(p + "hc_attn_up.weight");
            const auto * t_hcfn = req_tensor(p + "hc_ffn_norm.weight");
            const auto * t_hcfd = req_tensor(p + "hc_ffn_down_inject.weight");
            const auto * t_hcfu = req_tensor(p + "hc_ffn_up.weight");
            if (!t_hcan || !t_hcad || !t_hcau || !t_hcfn || !t_hcfd || !t_hcfu) return false;

            ab.upload_raw(gguf.tensor_data(*t_hcan), lw.hc_attn_norm, t_hcan->type, ModelConfig::kHcDim, 1);
            ab.upload_raw(gguf.tensor_data(*t_hcfn), lw.hc_ffn_norm,  t_hcfn->type, ModelConfig::kHcDim, 1);
            if (!upload) {
                ab.reserve_wtile(t_hcad->type, 260, 8192, 1);
                ab.reserve_wtile(t_hcau->type, 8192, 256, 1);
                ab.reserve_wtile(t_hcfd->type, 260, 8192, 1);
                ab.reserve_wtile(t_hcfu->type, 8192, 256, 1);
            } else {
                auto pack_full = [&](const TensorInfo * t, WTileMatrix & dst) {
                    RepackSource rs{};
                    rs.data = gguf.tensor_data(*t); rs.type = t->type;
                    rs.src_cols = static_cast<int32_t>(t->dims[0]);
                    rs.src_rows = static_cast<int32_t>(t->dims[1]);
                    ab.upload_wtile_meta(repack_2d_to_wtile({ rs }), dst);
                };
                pack_full(t_hcad, lw.hc_attn_down_inject);
                pack_full(t_hcau, lw.hc_attn_up);
                pack_full(t_hcfd, lw.hc_ffn_down_inject);
                pack_full(t_hcfu, lw.hc_ffn_up);
            }

            // Layer-1 PLE (replicated)
            if (lw.is_ple) {
                const auto * t_pk  = req_tensor(p + "ple_key.weight");
                const auto * t_pv  = req_tensor(p + "ple_value.weight");
                const auto * t_pnk = req_tensor(p + "ple_norm_key.weight");
                const auto * t_pnq = req_tensor(p + "ple_norm_query.weight");
                const auto * t_pnc = req_tensor(p + "ple_norm_conv.weight");
                const auto * t_pcv = req_tensor(p + "ple_conv1d.weight");
                if (!t_pk || !t_pv || !t_pnk || !t_pnq || !t_pnc || !t_pcv) return false;

                if (!upload) {
                    ab.upload_raw(nullptr, lw.ple_kv, GgmlType::BF16, 2048, 8192 + 2048);
                } else {
                    std::vector<uint8_t> fused(t_pk->nbytes + t_pv->nbytes);
                    std::memcpy(fused.data(), gguf.tensor_data(*t_pk), t_pk->nbytes);
                    std::memcpy(fused.data() + t_pk->nbytes, gguf.tensor_data(*t_pv), t_pv->nbytes);
                    ab.upload_raw(fused.data(), lw.ple_kv, GgmlType::BF16, 2048, 8192 + 2048);
                }
                ab.upload_raw(gguf.tensor_data(*t_pnk), lw.ple_norm_key,   t_pnk->type, 8192, 1);
                ab.upload_raw(gguf.tensor_data(*t_pnq), lw.ple_norm_query, t_pnq->type, 8192, 1);
                ab.upload_raw(gguf.tensor_data(*t_pnc), lw.ple_norm_conv,  t_pnc->type, 8192, 1);
                ab.upload_raw(gguf.tensor_data(*t_pcv), lw.ple_conv1d,     t_pcv->type, 4, 8192);
            }

            if (lw.is_full_attn) {
                const auto * t_q   = req_tensor(p + "attn_q.weight");
                const auto * t_k   = req_tensor(p + "attn_k.weight");
                const auto * t_v   = req_tensor(p + "attn_v.weight");
                const auto * t_o   = req_tensor(p + "attn_output.weight");
                const auto * t_qn  = req_tensor(p + "attn_q_norm.weight");
                const auto * t_kn  = req_tensor(p + "attn_k_norm.weight");
                const auto * t_iq  = req_tensor(p + "indexer.q_proj.weight");
                const auto * t_ik  = req_tensor(p + "indexer.k_proj.weight");
                const auto * t_iqn = req_tensor(p + "indexer.q_norm.weight");
                const auto * t_ikn = req_tensor(p + "indexer.k_norm.weight");
                if (!t_q || !t_k || !t_v || !t_o || !t_qn || !t_kn || !t_iq || !t_ik || !t_iqn || !t_ikn) return false;

                const int32_t q_row0  = d * (q_local * ModelConfig::kHeadDim * 2);
                const int32_t q_rows  = q_local * ModelConfig::kHeadDim * 2; // 4096
                const int32_t kv_row0 = d * (kv_local * ModelConfig::kHeadDim);
                const int32_t kv_rows = kv_local * ModelConfig::kHeadDim;    // 256
                const int32_t o_col0  = d * (q_local * ModelConfig::kHeadDim);
                const int32_t o_cols  = q_local * ModelConfig::kHeadDim;     // 2048

                if (!upload) {
                    ab.reserve_wtile(t_q->type, q_rows + 2 * kv_rows, 2048, 1);
                    ab.reserve_wtile(t_o->type, 2048, o_cols, 1);
                    ab.upload_raw(nullptr, lw.index_qk_proj, GgmlType::BF16, 2048, 512 + 128);
                } else {
                    RepackSource sq{}, sk{}, sv{};
                    sq.data = gguf.tensor_data(*t_q); sq.type = t_q->type; sq.src_cols = 2048; sq.src_rows = 8192; sq.row_start = q_row0;  sq.row_count = q_rows;
                    sk.data = gguf.tensor_data(*t_k); sk.type = t_k->type; sk.src_cols = 2048; sk.src_rows = 512;  sk.row_start = kv_row0; sk.row_count = kv_rows;
                    sv.data = gguf.tensor_data(*t_v); sv.type = t_v->type; sv.src_cols = 2048; sv.src_rows = 512;  sv.row_start = kv_row0; sv.row_count = kv_rows;
                    ab.upload_wtile_meta(repack_2d_to_wtile({ sq, sk, sv }), lw.attn_qkv);

                    RepackSource so{};
                    so.data = gguf.tensor_data(*t_o); so.type = t_o->type; so.src_cols = 4096; so.src_rows = 2048;
                    so.col_start = o_col0; so.col_count = o_cols;
                    ab.upload_wtile_meta(repack_2d_to_wtile({ so }), lw.attn_output);

                    std::vector<uint8_t> iqk(t_iq->nbytes + t_ik->nbytes);
                    std::memcpy(iqk.data(), gguf.tensor_data(*t_iq), t_iq->nbytes);
                    std::memcpy(iqk.data() + t_iq->nbytes, gguf.tensor_data(*t_ik), t_ik->nbytes);
                    ab.upload_raw(iqk.data(), lw.index_qk_proj, GgmlType::BF16, 2048, 512 + 128);
                }
                ab.upload_raw(gguf.tensor_data(*t_qn),  lw.attn_q_norm,  t_qn->type,  256, 1);
                ab.upload_raw(gguf.tensor_data(*t_kn),  lw.attn_k_norm,  t_kn->type,  256, 1);
                ab.upload_raw(gguf.tensor_data(*t_iqn), lw.index_q_norm, t_iqn->type, 128, 1);
                ab.upload_raw(gguf.tensor_data(*t_ikn), lw.index_k_norm, t_ikn->type, 128, 1);
            } else {
                const auto * t_qkvz = req_tensor(p + "attn_qkv_gate.weight");
                const auto * t_ba   = req_tensor(p + "ssm_beta_alpha.weight");
                const auto * t_conv = req_tensor(p + "ssm_conv1d.weight");
                const auto * t_dt   = req_tensor(p + "ssm_dt.bias");
                const auto * t_a    = req_tensor(p + "ssm_a");
                const auto * t_sn   = req_tensor(p + "ssm_norm.weight");
                const auto * t_out  = req_tensor(p + "ssm_out.weight");
                if (!t_qkvz || !t_ba || !t_conv || !t_dt || !t_a || !t_sn || !t_out) return false;

                const int32_t conv_dim_local = (2 * k_local + v_local) * ModelConfig::kSsmStateSize;
                const int32_t qkvz_rows      = conv_dim_local + v_local * ModelConfig::kSsmStateSize;
                const int32_t ba_rows        = 2 * v_local;

                if (!upload) {
                    ab.reserve_wtile(t_qkvz->type, qkvz_rows + ba_rows, 2048, 1);
                    ab.reserve_wtile(t_out->type,  2048, v_local * ModelConfig::kSsmStateSize, 1);
                    ab.upload_raw(nullptr, lw.ssm_conv1d,  GgmlType::F32, 4, conv_dim_local);
                    ab.upload_raw(nullptr, lw.ssm_dt_bias, GgmlType::F32, v_local, 1);
                    ab.upload_raw(nullptr, lw.ssm_a,       GgmlType::F32, v_local, 1);
                } else {
                    // Build exact row index list for [Q_local | K_local | V_local | Z_local]
                    RepackSource sqkvz{};
                    sqkvz.data = gguf.tensor_data(*t_qkvz); sqkvz.type = t_qkvz->type;
                    sqkvz.src_cols = 2048; sqkvz.src_rows = 12288;
                    sqkvz.row_indices.reserve(qkvz_rows);
                    // Q: [0..2047]
                    for (int32_t kh : k_heads)
                        for (int32_t i = 0; i < 128; ++i) sqkvz.row_indices.push_back(0 + kh * 128 + i);
                    // K: [2048..4095]
                    for (int32_t kh : k_heads)
                        for (int32_t i = 0; i < 128; ++i) sqkvz.row_indices.push_back(2048 + kh * 128 + i);
                    // V: [4096..8191]
                    for (int32_t vh : v_heads)
                        for (int32_t i = 0; i < 128; ++i) sqkvz.row_indices.push_back(4096 + vh * 128 + i);
                    // Z: [8192..12287]
                    for (int32_t vh : v_heads)
                        for (int32_t i = 0; i < 128; ++i) sqkvz.row_indices.push_back(8192 + vh * 128 + i);

                    RepackSource sba{};
                    sba.data = gguf.tensor_data(*t_ba); sba.type = t_ba->type;
                    sba.src_cols = 2048; sba.src_rows = 64;
                    sba.row_indices.reserve(ba_rows);
                    for (int32_t vh : v_heads) sba.row_indices.push_back(vh);      // beta
                    for (int32_t vh : v_heads) sba.row_indices.push_back(32 + vh); // alpha

                    ab.upload_wtile_meta(repack_2d_to_wtile({ sqkvz, sba }), lw.attn_qkvz_ba);

                    // ssm_out: col-sharded by exact v_heads
                    RepackSource sout{};
                    sout.data = gguf.tensor_data(*t_out); sout.type = t_out->type;
                    sout.src_cols = 4096; sout.src_rows = 2048;
                    sout.col_head_indices = v_heads;
                    ab.upload_wtile_meta(repack_2d_to_wtile({ sout }), lw.ssm_out);

                    // Slice ssm_conv1d [4, 8192] -> [4, conv_dim_local]
                    const auto * c_src = reinterpret_cast<const float *>(gguf.tensor_data(*t_conv));
                    std::vector<float> c_loc(static_cast<size_t>(conv_dim_local) * 4);
                    int32_t dst_ch = 0;
                    for (int32_t kh : k_heads)
                        for (int32_t i = 0; i < 128; ++i, ++dst_ch)
                            std::memcpy(c_loc.data() + dst_ch * 4, c_src + (0 + kh * 128 + i) * 4, 16);
                    for (int32_t kh : k_heads)
                        for (int32_t i = 0; i < 128; ++i, ++dst_ch)
                            std::memcpy(c_loc.data() + dst_ch * 4, c_src + (2048 + kh * 128 + i) * 4, 16);
                    for (int32_t vh : v_heads)
                        for (int32_t i = 0; i < 128; ++i, ++dst_ch)
                            std::memcpy(c_loc.data() + dst_ch * 4, c_src + (4096 + vh * 128 + i) * 4, 16);
                    ab.upload_raw(c_loc.data(), lw.ssm_conv1d, GgmlType::F32, 4, conv_dim_local);

                    const auto * dt_src = reinterpret_cast<const float *>(gguf.tensor_data(*t_dt));
                    const auto * a_src  = reinterpret_cast<const float *>(gguf.tensor_data(*t_a));
                    std::vector<float> dt_loc(v_local), a_loc(v_local);
                    for (int32_t i = 0; i < v_local; ++i) {
                        dt_loc[i] = dt_src[v_heads[i]];
                        a_loc[i]  = a_src[v_heads[i]];
                    }
                    ab.upload_raw(dt_loc.data(), lw.ssm_dt_bias, GgmlType::F32, v_local, 1);
                    ab.upload_raw(a_loc.data(),  lw.ssm_a,       GgmlType::F32, v_local, 1);
                }
                ab.upload_raw(gguf.tensor_data(*t_sn), lw.ssm_norm, t_sn->type, 128, 1);
            }

            // MoE Router (replicated F32) + Sharded Routed Experts (or GPU 1 full-width mapped host RAM)
            if (lw.has_routed_moe) {
                const auto * t_rt = req_tensor(p + "ffn_gate_inp.weight");
                const auto * t_ge = req_tensor(p + "ffn_gate_exps.weight");
                const auto * t_ue = req_tensor(p + "ffn_up_exps.weight");
                const auto * t_de = req_tensor(p + "ffn_down_exps.weight");
                if (!t_rt || !t_ge || !t_ue || !t_de) return false;

                ab.upload_raw(gguf.tensor_data(*t_rt), lw.ffn_gate_inp, t_rt->type, 2048, 256);

                ArenaBuilder & moe_ab      = lw.moe_on_host ? host_ab : ab;
                const int32_t  m_exp_start = lw.moe_on_host ? 0 : exp_start;
                const int32_t  m_exp_cnt   = lw.moe_on_host ? ModelConfig::kExpertFFN : exp_cnt;

                if (!upload) {
                    moe_ab.reserve_wtile(t_ge->type, m_exp_cnt * 2, 2048, ModelConfig::kNumExperts);
                    moe_ab.reserve_wtile(t_de->type, 2048, m_exp_cnt, ModelConfig::kNumExperts);
                } else {
                    moe_ab.upload_wtile_meta(
                        repack_moe_3d_to_wtile(gguf.tensor_data(*t_ge), gguf.tensor_data(*t_ue), t_ge->type,
                                               2048, ModelConfig::kExpertFFN, ModelConfig::kNumExperts,
                                               m_exp_start, m_exp_cnt, 0, 2048),
                        lw.ffn_gate_up_exps);
                    moe_ab.upload_wtile_meta(
                        repack_moe_3d_to_wtile(gguf.tensor_data(*t_de), nullptr, t_de->type,
                                               ModelConfig::kExpertFFN, 2048, ModelConfig::kNumExperts,
                                               0, 2048, m_exp_start, m_exp_cnt),
                        lw.ffn_down_exps);
                }
            }

            // Shared Expert (sharded across GPUs by plan_.shexp_ffn[d], zero extra AR!)
            if (lw.has_shexp) {
                const auto * t_sgi = req_tensor(p + "ffn_gate_inp_shexp.weight");
                const auto * t_sg  = req_tensor(p + "ffn_gate_shexp.weight");
                const auto * t_su  = req_tensor(p + "ffn_up_shexp.weight");
                const auto * t_sd  = req_tensor(p + "ffn_down_shexp.weight");
                if (!t_sgi || !t_sg || !t_su || !t_sd) return false;

                ab.upload_raw(gguf.tensor_data(*t_sgi), lw.ffn_gate_inp_shexp, t_sgi->type, 2048, 1);
                if (!upload) {
                    ab.reserve_wtile(t_sg->type, shexp_cnt * 2, 2048, 1);
                    ab.reserve_wtile(t_sd->type, 2048, shexp_cnt, 1);
                } else {
                    ab.upload_wtile_meta(
                        repack_moe_3d_to_wtile(gguf.tensor_data(*t_sg), gguf.tensor_data(*t_su), t_sg->type,
                                               2048, ModelConfig::kSharedFFN, 1,
                                               shexp_start, shexp_cnt, 0, 2048),
                        lw.ffn_gate_up_shexp);
                    ab.upload_wtile_meta(
                        repack_moe_3d_to_wtile(gguf.tensor_data(*t_sd), nullptr, t_sd->type,
                                               ModelConfig::kSharedFFN, 2048, 1,
                                               0, 2048, shexp_start, shexp_cnt),
                        lw.ffn_down_shexp);
                }
            }
            return true;
        };

        auto run_pass = [&](bool upload) -> bool {
            ab.cur_offset      = 0;
            host_ab.cur_offset = 0;

            // token_embd on GPU 1 only!
            if (d == 1) {
                const auto * t_emb = req_tensor("token_embd.weight");
                if (!t_emb) return false;
                ab.upload_raw(gguf.tensor_data(*t_emb), gw.token_embd, t_emb->type,
                              ModelConfig::kHiddenSize, ModelConfig::kVocabSize);
            }

            for (int il = 0; il < ModelConfig::kNumLayers; ++il) {
                if (!process_block(il, gw.layers[il], upload)) return false;
            }

            // Output HC + Vocab-sharded LM head
            const auto * t_ohn = req_tensor("output_hc_norm.weight");
            const auto * t_ohd = req_tensor("output_hc_down.weight");
            const auto * t_ohu = req_tensor("output_hc_up.weight");
            const auto * t_out = req_tensor("output.weight");
            if (!t_ohn || !t_ohd || !t_ohu || !t_out) return false;

            ab.upload_raw(gguf.tensor_data(*t_ohn), gw.output_hc_norm, t_ohn->type, 8192, 1);
            if (!upload) {
                ab.reserve_wtile(t_ohd->type, 256, 8192, 1);
                ab.reserve_wtile(t_ohu->type, 8192, 256, 1);
                ab.reserve_wtile(t_out->type, plan_.vocab_rows[d], 2048, 1);
            } else {
                RepackSource sd{}, su{}, so{};
                sd.data = gguf.tensor_data(*t_ohd); sd.type = t_ohd->type; sd.src_cols = 8192; sd.src_rows = 256;
                su.data = gguf.tensor_data(*t_ohu); su.type = t_ohu->type; su.src_cols = 256;  su.src_rows = 8192;
                so.data = gguf.tensor_data(*t_out); so.type = t_out->type; so.src_cols = 2048; so.src_rows = ModelConfig::kVocabSize;
                so.row_start = plan_.vocab_offset(d); so.row_count = plan_.vocab_rows[d];
                ab.upload_wtile_meta(repack_2d_to_wtile({ sd }), gw.output_hc_down);
                ab.upload_wtile_meta(repack_2d_to_wtile({ su }), gw.output_hc_up);
                ab.upload_wtile_meta(repack_2d_to_wtile({ so }), gw.output);
            }

            // MTP blk.40 (BIA-TP sharded across BOTH GPUs!)
            if (has_mtp_tensors) {
                gw.mtp.present = true;
                const auto * t_en  = req_tensor("blk.40.nextn.enorm.weight");
                const auto * t_hn  = req_tensor("blk.40.nextn.hnorm.weight");
                const auto * t_eh  = req_tensor("blk.40.nextn.eh_proj.weight");
                const auto * t_mhn = req_tensor("blk.40.nextn.hc_head_norm.weight");
                const auto * t_mhd = req_tensor("blk.40.nextn.hc_head_down.weight");
                const auto * t_mhu = req_tensor("blk.40.nextn.hc_head_up.weight");
                if (!t_en || !t_hn || !t_eh || !t_mhn || !t_mhd || !t_mhu) return false;

                ab.upload_raw(gguf.tensor_data(*t_en),  gw.mtp.enorm,        t_en->type,  2048, 1);
                ab.upload_raw(gguf.tensor_data(*t_hn),  gw.mtp.hnorm,        t_hn->type,  8192, 1);
                ab.upload_raw(gguf.tensor_data(*t_mhn), gw.mtp.hc_head_norm, t_mhn->type, 8192, 1);
                if (!upload) {
                    ab.reserve_wtile(t_eh->type,  2048, 4096, 1);
                    ab.reserve_wtile(t_mhd->type, 256,  8192, 1);
                    ab.reserve_wtile(t_mhu->type, 8192, 256,  1);
                } else {
                    RepackSource seh{}, smd{}, smu{};
                    seh.data = gguf.tensor_data(*t_eh);  seh.type = t_eh->type;  seh.src_cols = 4096; seh.src_rows = 2048;
                    smd.data = gguf.tensor_data(*t_mhd); smd.type = t_mhd->type; smd.src_cols = 8192; smd.src_rows = 256;
                    smu.data = gguf.tensor_data(*t_mhu); smu.type = t_mhu->type; smu.src_cols = 256;  smu.src_rows = 8192;
                    ab.upload_wtile_meta(repack_2d_to_wtile({ seh }), gw.mtp.eh_proj);
                    ab.upload_wtile_meta(repack_2d_to_wtile({ smd }), gw.mtp.hc_head_down);
                    ab.upload_wtile_meta(repack_2d_to_wtile({ smu }), gw.mtp.hc_head_up);
                }
                if (!process_block(ModelConfig::kMtpLayerIndex, gw.mtp.block, upload)) return false;
            }
            return true;
        };

        // Pass 0: measure exact arena bytes
        if (!run_pass(false)) return false;
        gw.arena_bytes = align_up(ab.cur_offset, 4096);
        HIP_CHECK(hipMalloc(&gw.arena_ptr, gw.arena_bytes));
        ab.base = static_cast<uint8_t *>(gw.arena_ptr);
        if (host_ab.cur_offset > 0) {
            gw.host_arena_bytes = align_up(host_ab.cur_offset, 4096);
            HIP_CHECK(hipHostMalloc(&gw.host_arena_ptr, gw.host_arena_bytes, hipHostMallocMapped));
            void * host_dev_ptr = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&host_dev_ptr, gw.host_arena_ptr, 0));
            host_ab.base     = static_cast<uint8_t *>(gw.host_arena_ptr);
            host_ab.dev_base = static_cast<uint8_t *>(host_dev_ptr);
        }

        // Pass 1: repack & upload
        if (!run_pass(true)) return false;

        size_t free_b = 0, tot_b = 0;
        HIP_CHECK(hipMemGetInfo(&free_b, &tot_b));
        std::fprintf(stderr, "ModelWeights[BIA-TP]: GPU %d arena=%.2f GiB (host=%.2f GiB, free=%.2f / %.2f GiB) | "
                             "SSM=%dK/%dV Attn=%dQ/%dKV MoE=%d Vocab=%d Shexp=%d\n",
                     d,
                     static_cast<double>(gw.arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(gw.host_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(tot_b)  / (1024.0 * 1024.0 * 1024.0),
                     k_local, v_local, q_local, kv_local, exp_cnt, plan_.vocab_rows[d],
                     plan_.shexp_ffn[d]);
    }

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "ModelWeights[BIA-TP]: loaded & repacked in %.2f s (PLE=%s, MTP=%s)\n",
                 load_s, ple_table_.present ? "ON" : "OFF", has_mtp() ? "ON (BIA-TP)" : "OFF");
    return true;
}

} // namespace qwen4
