#pragma once

#include "qwen4/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string
};

struct ChatMessage {
    std::string           role;
    std::string           content;
    std::string           reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string           tool_call_id;
};

struct ChatTemplateOptions {
    bool                     add_generation_prompt = true;
    bool                     enable_thinking       = true;
    bool                     preserve_thinking     = true;
    std::string              reasoning_effort      = "high"; // "xhigh", "high", "low", "off" (or "none")
    std::vector<std::string> tools_json;                     // normalized {"type":"function","function":...} JSON strings
};

class Tokenizer {
public:
    bool load(const GgufFile & gguf);

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const;
    std::string          decode(const std::vector<int32_t> & ids, bool skip_special = false) const;
    std::string          decode_token(int32_t id, bool skip_special = false) const;
    bool                 is_special_token(int32_t id) const;

    std::string format_chat(const std::vector<ChatMessage> & messages,
                            const ChatTemplateOptions & opts) const;

    std::string format_chat(const std::vector<ChatMessage> & messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = true) const;

    std::vector<int32_t> encode_chat(const std::vector<ChatMessage> & messages,
                                     const ChatTemplateOptions & opts) const;

    std::vector<int32_t> encode_chat(const std::vector<ChatMessage> & messages,
                                     bool add_generation_prompt = true,
                                     bool enable_thinking = true) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    bool    is_stop_token(int32_t id) const { return id == eos_id_ || id == im_end_id_ || id == endoftext_id_; }

private:
    void bpe_encode_chunk(const std::string & utf8_chunk, std::vector<int32_t> & out) const;

    std::vector<std::string>                 vocab_;
    std::vector<int32_t>                     token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    int32_t eos_id_             = 248046;
    int32_t endoftext_id_       = 248044;
    int32_t im_start_id_        = -1;
    int32_t im_end_id_          = 248046;
    int32_t think_start_id_     = -1;
    int32_t think_end_id_       = -1;
    int32_t tool_call_start_id_ = -1;
    int32_t tool_call_end_id_   = -1;
    bool    ignore_merges_      = false;
};

} // namespace qwen4
