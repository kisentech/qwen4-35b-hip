#include "qwen4/gguf.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen4 {

namespace {

enum class GgufValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t * base = nullptr;
    size_t          size = 0;
    size_t          pos  = 0;

    bool check(size_t n) const { return pos <= size && n <= size - pos; }

    template <typename T>
    bool read(T & out) {
        if (!check(sizeof(T))) return false;
        std::memcpy(&out, base + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool skip(size_t n) {
        if (!check(n)) return false;
        pos += n;
        return true;
    }

    bool read_string(std::string & out) {
        uint64_t len = 0;
        if (!read(len) || !check(len)) return false;
        out.assign(reinterpret_cast<const char *>(base + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_value(GgufValueType vt) {
        switch (vt) {
            case GgufValueType::UINT8:
            case GgufValueType::INT8:
            case GgufValueType::BOOL:    return skip(1);
            case GgufValueType::UINT16:
            case GgufValueType::INT16:   return skip(2);
            case GgufValueType::UINT32:
            case GgufValueType::INT32:
            case GgufValueType::FLOAT32: return skip(4);
            case GgufValueType::UINT64:
            case GgufValueType::INT64:
            case GgufValueType::FLOAT64: return skip(8);
            case GgufValueType::STRING: {
                uint64_t len = 0;
                return read(len) && skip(static_cast<size_t>(len));
            }
            case GgufValueType::ARRAY: {
                uint32_t elem_type_raw = 0;
                uint64_t count         = 0;
                if (!read(elem_type_raw) || !read(count)) return false;
                auto elem_type = static_cast<GgufValueType>(elem_type_raw);
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(elem_type)) return false;
                }
                return true;
            }
        }
        return false;
    }
};

} // namespace

const char * ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return "F32";
        case GgmlType::F16:  return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::BF16: return "BF16";
    }
    return "UNKNOWN";
}

size_t ggml_type_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return 1;
        case GgmlType::F16:  return 1;
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0: return 32;
        case GgmlType::Q5_1: return 32;
        case GgmlType::Q8_0: return 32;
        case GgmlType::Q4_K: return 256;
        case GgmlType::Q5_K: return 256;
        case GgmlType::Q6_K: return 256;
    }
    return 1;
}

size_t ggml_type_byte_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return 4;
        case GgmlType::F16:  return 2;
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q5_1: return 24;
        case GgmlType::Q8_0: return 34;
        case GgmlType::Q4_K: return 144;
        case GgmlType::Q5_K: return 176;
        case GgmlType::Q6_K: return 210;
    }
    return 0;
}

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    for (auto & sh : shards_) {
        if (sh.mapped && sh.mapped != MAP_FAILED) {
            munmap(sh.mapped, sh.file_size);
        }
        if (sh.fd >= 0) {
            ::close(sh.fd);
        }
    }
    shards_.clear();
    tensors_.clear();
    tensor_index_.clear();
    kv_u32_.clear();
    kv_f32_.clear();
    kv_str_.clear();
    kv_str_arr_.clear();
    kv_i32_arr_.clear();
    kv_u64_arr_.clear();
    version_ = 0;
}

size_t GgufFile::total_file_size() const {
    size_t s = 0;
    for (const auto & sh : shards_) s += sh.file_size;
    return s;
}

bool GgufFile::open_shard(const std::string & path, uint32_t shard_idx, bool parse_kv) {
    GgufShard sh;
    sh.path = path;
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        std::fprintf(stderr, "GgufFile: failed to open %s\n", path.c_str());
        return false;
    }

    struct stat st {};
    if (fstat(sh.fd, &st) != 0 || st.st_size < 24) {
        std::fprintf(stderr, "GgufFile: invalid file size for %s\n", path.c_str());
        ::close(sh.fd);
        return false;
    }
    sh.file_size = static_cast<size_t>(st.st_size);

    void * m = mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "GgufFile: mmap failed for %s\n", path.c_str());
        ::close(sh.fd);
        return false;
    }
    sh.mapped = static_cast<uint8_t *>(m);
    if (shard_idx == 0) {
        madvise(sh.mapped, sh.file_size, MADV_SEQUENTIAL);
    } else {
        madvise(sh.mapped, sh.file_size, MADV_RANDOM);
    }

    Cursor cur{ sh.mapped, sh.file_size, 0 };

    char magic[4];
    if (!cur.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "GgufFile: bad magic in %s\n", path.c_str());
        munmap(sh.mapped, sh.file_size);
        ::close(sh.fd);
        return false;
    }

    uint32_t ver = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(ver) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        munmap(sh.mapped, sh.file_size);
        ::close(sh.fd);
        return false;
    }
    if (shard_idx == 0) version_ = ver;

    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt_raw = 0;
        if (!cur.read_string(key) || !cur.read(vt_raw)) {
            munmap(sh.mapped, sh.file_size);
            ::close(sh.fd);
            return false;
        }
        auto vt = static_cast<GgufValueType>(vt_raw);

        if (!parse_kv && key != "general.alignment") {
            if (!cur.skip_value(vt)) {
                munmap(sh.mapped, sh.file_size);
                ::close(sh.fd);
                return false;
            }
            continue;
        }

        if (vt == GgufValueType::UINT32) {
            uint32_t v = 0;
            if (!cur.read(v)) return false;
            if (key == "general.alignment") alignment = v;
            if (parse_kv) kv_u32_[key] = v;
        } else if (vt == GgufValueType::INT32) {
            int32_t v = 0;
            if (!cur.read(v)) return false;
            if (parse_kv) kv_u32_[key] = static_cast<uint32_t>(v);
        } else if (vt == GgufValueType::UINT16) {
            uint16_t v = 0;
            if (!cur.read(v)) return false;
            if (parse_kv) kv_u32_[key] = static_cast<uint32_t>(v);
        } else if (vt == GgufValueType::FLOAT32) {
            float v = 0;
            if (!cur.read(v)) return false;
            if (parse_kv) kv_f32_[key] = v;
        } else if (vt == GgufValueType::STRING) {
            std::string v;
            if (!cur.read_string(v)) return false;
            if (parse_kv) kv_str_[key] = std::move(v);
        } else if (vt == GgufValueType::ARRAY) {
            uint32_t et_raw = 0;
            uint64_t count = 0;
            if (!cur.read(et_raw) || !cur.read(count)) return false;
            auto et = static_cast<GgufValueType>(et_raw);

            const bool want_str_arr = parse_kv && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
            const bool want_i32_arr = parse_kv && (key == "tokenizer.ggml.token_type" ||
                                                   key == "qwen4exp.attention.compress_ratios" ||
                                                   key == "qwen4exp.ple.layers");
            const bool want_u64_arr = parse_kv && (key == "qwen4exp.ple.layer_multipliers" ||
                                                   key == "qwen4exp.ple.head_offsets" ||
                                                   key == "qwen4exp.ple.head_vocab_sizes");

            if (want_str_arr && et == GgufValueType::STRING) {
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    std::string s;
                    if (!cur.read_string(s)) return false;
                    arr.push_back(std::move(s));
                }
                kv_str_arr_[key] = std::move(arr);
            } else if (want_i32_arr && (et == GgufValueType::INT32 || et == GgufValueType::UINT32)) {
                std::vector<int32_t> arr(static_cast<size_t>(count));
                if (!cur.check(arr.size() * 4)) return false;
                std::memcpy(arr.data(), cur.base + cur.pos, arr.size() * 4);
                cur.pos += arr.size() * 4;
                kv_i32_arr_[key] = std::move(arr);
            } else if (want_u64_arr && (et == GgufValueType::UINT64 || et == GgufValueType::INT64)) {
                std::vector<uint64_t> arr(static_cast<size_t>(count));
                if (!cur.check(arr.size() * 8)) return false;
                std::memcpy(arr.data(), cur.base + cur.pos, arr.size() * 8);
                cur.pos += arr.size() * 8;
                kv_u64_arr_[key] = std::move(arr);
            } else {
                for (uint64_t j = 0; j < count; ++j) {
                    if (!cur.skip_value(et)) return false;
                }
            }
        } else {
            if (!cur.skip_value(vt)) return false;
        }
    }

    tensors_.reserve(tensors_.size() + static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo info;
        uint32_t ndims = 0;
        uint32_t type_raw = 0;
        if (!cur.read_string(info.name) || !cur.read(ndims)) return false;
        info.dims.resize(ndims);
        uint64_t nelems = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            uint64_t dim = 0;
            if (!cur.read(dim)) return false;
            info.dims[d] = static_cast<int64_t>(dim);
            nelems *= dim;
        }
        if (!cur.read(type_raw) || !cur.read(info.offset)) return false;
        info.type = static_cast<GgmlType>(type_raw);
        info.shard_idx = shard_idx;

        const size_t bs = ggml_type_block_size(info.type);
        const size_t ts = ggml_type_byte_size(info.type);
        info.nbytes = (static_cast<size_t>(nelems) / bs) * ts;

        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    const size_t align = alignment > 0 ? alignment : 32;
    sh.data_offset = ((cur.pos + align - 1) / align) * align;
    shards_.push_back(std::move(sh));
    return true;
}

bool GgufFile::open(const std::string & path) {
    close();
    if (!open_shard(path, 0, true)) {
        close();
        return false;
    }

    uint32_t split_count = get_u32("split.count", 1);
    if (split_count > 1) {
        // Replace -00001-of-0000N.gguf with -00002-of-0000N.gguf, etc.
        std::regex re("-([0-9]{5})-of-([0-9]{5})\\.gguf$");
        std::smatch m;
        if (std::regex_search(path, m, re)) {
            const std::string prefix = path.substr(0, static_cast<size_t>(m.position()));
            for (uint32_t s = 2; s <= split_count; ++s) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", s, split_count);
                std::string shard_path = prefix + buf;
                if (!open_shard(shard_path, s - 1, false)) {
                    close();
                    return false;
                }
            }
        }
    }
    return true;
}

bool GgufFile::add_extra_shard(const std::string & path) {
    return open_shard(path, static_cast<uint32_t>(shards_.size()), false);
}

const TensorInfo * GgufFile::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

uint32_t GgufFile::get_u32(const std::string & key, uint32_t def) const {
    auto it = kv_u32_.find(key);
    return it == kv_u32_.end() ? def : it->second;
}

float GgufFile::get_f32(const std::string & key, float def) const {
    auto it = kv_f32_.find(key);
    return it == kv_f32_.end() ? def : it->second;
}

std::string GgufFile::get_str(const std::string & key, const std::string & def) const {
    auto it = kv_str_.find(key);
    return it == kv_str_.end() ? def : it->second;
}

const std::vector<std::string> & GgufFile::get_str_array(const std::string & key) const {
    static const std::vector<std::string> empty;
    auto it = kv_str_arr_.find(key);
    return it == kv_str_arr_.end() ? empty : it->second;
}

const std::vector<int32_t> & GgufFile::get_i32_array(const std::string & key) const {
    static const std::vector<int32_t> empty;
    auto it = kv_i32_arr_.find(key);
    return it == kv_i32_arr_.end() ? empty : it->second;
}

const std::vector<uint64_t> & GgufFile::get_u64_array(const std::string & key) const {
    static const std::vector<uint64_t> empty;
    auto it = kv_u64_arr_.find(key);
    return it == kv_u64_arr_.end() ? empty : it->second;
}

} // namespace qwen4
