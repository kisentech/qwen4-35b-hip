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
    int32_t     mtp_depth  = 2;
};

int run_http_server(Engine & engine, const Tokenizer & tokenizer, const ServerConfig & cfg);

} // namespace qwen4
