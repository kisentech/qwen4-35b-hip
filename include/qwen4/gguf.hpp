#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    BF16 = 30,
};

const char * ggml_type_name(GgmlType t);
size_t       ggml_type_block_size(GgmlType t);
size_t       ggml_type_byte_size(GgmlType t);

struct TensorInfo {
    std::string          name;
    std::vector<int64_t> dims;        // GGML order: ne[0] is contiguous (innermost)
    GgmlType             type       = GgmlType::F32;
    uint32_t             shard_idx  = 0;
    uint64_t             offset     = 0; // relative to shard's data_offset
    size_t               nbytes     = 0;
};

struct GgufShard {
    std::string path;
    int         fd          = -1;
    uint8_t *   mapped      = nullptr;
    size_t      file_size   = 0;
    size_t      data_offset = 0;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    // Opens a single GGUF or auto-discovers all shards of a split GGUF (*-00001-of-0000N.gguf).
    bool open(const std::string & path);
    // Appends an external GGUF shard (e.g. standalone PLE/engram table); overrides duplicate tensor names.
    bool add_extra_shard(const std::string & path);
    void close();

    uint32_t version() const { return version_; }
    size_t   num_shards() const { return shards_.size(); }
    size_t   total_file_size() const;

    const uint8_t * tensor_data(const TensorInfo & info) const {
        const auto & sh = shards_[info.shard_idx];
        return sh.mapped + sh.data_offset + info.offset;
    }

    // For lazy pread access (e.g. 15.4 GiB n-gram table on NVMe)
    int      tensor_fd(const TensorInfo & info) const { return shards_[info.shard_idx].fd; }
    uint64_t tensor_file_offset(const TensorInfo & info) const {
        return shards_[info.shard_idx].data_offset + info.offset;
    }

    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    const TensorInfo *              find_tensor(const std::string & name) const;

    bool has_u32(const std::string & key) const { return kv_u32_.count(key) > 0; }
    bool has_f32(const std::string & key) const { return kv_f32_.count(key) > 0; }
    bool has_str(const std::string & key) const { return kv_str_.count(key) > 0; }

    uint32_t    get_u32(const std::string & key, uint32_t def = 0) const;
    float       get_f32(const std::string & key, float def = 0.0f) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;

    const std::vector<std::string> & get_str_array(const std::string & key) const;
    const std::vector<int32_t> &     get_i32_array(const std::string & key) const;
    const std::vector<uint64_t> &    get_u64_array(const std::string & key) const;

private:
    bool open_shard(const std::string & path, uint32_t shard_idx, bool parse_kv);

    uint32_t                                 version_ = 0;
    std::vector<GgufShard>                   shards_;
    std::vector<TensorInfo>                  tensors_;
    std::unordered_map<std::string, size_t>  tensor_index_;

    std::unordered_map<std::string, uint32_t>                 kv_u32_;
    std::unordered_map<std::string, float>                    kv_f32_;
    std::unordered_map<std::string, std::string>              kv_str_;
    std::unordered_map<std::string, std::vector<std::string>> kv_str_arr_;
    std::unordered_map<std::string, std::vector<int32_t>>     kv_i32_arr_;
    std::unordered_map<std::string, std::vector<uint64_t>>    kv_u64_arr_;
};

} // namespace qwen4
