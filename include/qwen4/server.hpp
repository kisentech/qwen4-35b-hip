#pragma once

#include "qwen4/engine.hpp"
#include "qwen4/tokenizer.hpp"

#include <cstdint>
#include <string>

namespace qwen4 {

struct ServerConfig {
    std::string host       = "127.0.0.1";
    int         port       = 8080;
    std::string api_key;
    std::string model_name = "Qwen4-35B-A3B";
    int32_t     mtp_depth  = 3;     // maximum draft depth, see SamplingParams::mtp_adaptive
    bool        mtp_adaptive = true;   // pick the draft depth per cycle, up to mtp_depth
};

int run_http_server(Engine & engine, const Tokenizer & tokenizer, const ServerConfig & cfg);

// Self-test for ID-level chat encoding and ID-level output parsing (no GPU required).
bool run_chat_codec_self_test(const Tokenizer & tokenizer);

} // namespace qwen4
