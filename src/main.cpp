#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "qwen4/config.hpp"
#include "qwen4/engine.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/hip_utils.hpp"
#include "qwen4/model.hpp"
#include "qwen4/server.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/wtile.hpp"

using namespace qwen4;

namespace {

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  %s --self-test\n"
        "  %s --probe <model.gguf>\n"
        "  %s --test-chat <model.gguf>\n"
        "  %s --test-wtile\n"
        "  %s <model.gguf> [--chat] [--no-think] [--prompt TEXT] [--gen N] [--temp F]\n"
        "                  [--ctx N] [--exp-split N] [--ssm-split N] [--vocab-split N] [--shexp-split N]\n"
        "                  [--host-moe-layers N] [--mtp N] [--mtp-fixed] [--ar-q4] [--ple PATH] [--no-graphs]\n"
        "  %s --serve <model.gguf> [--host ADDR] [--port N] [--ctx N] [--exp-split N] [--ssm-split N]\n"
        "                  [--vocab-split N] [--shexp-split N] [--host-moe-layers N] [--mtp N] [--mtp-fixed]\n"
        "                  [--ar-q4] [--ple PATH] [--api-key-file PATH] [--no-graphs]\n"
        "                  (default --host: 127.0.0.1)\n",
        prog, prog, prog, prog, prog, prog);
}

bool read_key_file(const std::string & path, std::string & out_key) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "Error: failed to open --api-key-file: %s\n", path.c_str());
        return false;
    }
    std::string line;
    if (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
    }
    if (line.empty()) {
        std::fprintf(stderr, "Error: --api-key-file is empty: %s\n", path.c_str());
        return false;
    }
    out_key = std::move(line);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    bool        self_test    = false;
    bool        probe_only   = false;
    bool        test_chat    = false;
    bool        test_wtile   = false;
    bool        serve_mode   = false;
    bool        chat_mode    = false;
    bool        no_think     = false;
    bool        use_graphs   = true;
    bool        use_ar_q4    = false;
    std::string model_path;
    std::string prompt       = "Hello! Tell me a short fact about GPUs.";
    int32_t     max_tokens   = 128;
    int32_t     max_ctx      = 131072;
    bool        ctx_explicit = false;
    int32_t     bench_pos    = 0;
    int32_t     bench_pp     = 0;
    int32_t     exp_split       = 256;
    int32_t     ssm_split       = 10;
    int32_t     vocab_split     = 158976;
    int32_t     shexp_split     = 256;
    int32_t     host_moe_layers = 0;
    int32_t     mtp_depth       = 3;     // maximum draft depth; --mtp-fixed makes it the fixed depth
    bool        mtp_adaptive    = true;   // --mtp-fixed: always draft mtp_depth tokens
    float       temperature  = 0.0f;
    std::string host         = "127.0.0.1";
    int         port         = 8080;
    std::string api_key_file;
    std::string ple_gguf_path;
    std::string ple_bf16_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") {
            self_test = true;
        } else if (a == "--probe") {
            probe_only = true;
        } else if (a == "--test-chat") {
            test_chat = true;
        } else if (a == "--test-wtile") {
            test_wtile = true;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--chat") {
            chat_mode = true;
        } else if (a == "--no-think") {
            no_think = true;
        } else if (a == "--no-graphs") {
            use_graphs = false;
        } else if (a == "--ar-q4") {
            use_ar_q4 = true;
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream ifs(argv[++i]);
            prompt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        } else if (a == "--gen" && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
        } else if (a == "--temp" && i + 1 < argc) {
            temperature = std::atof(argv[++i]);
        } else if (a == "--ctx" && i + 1 < argc) {
            max_ctx = std::atoi(argv[++i]);
            ctx_explicit = true;
        } else if (a == "--bench-pos" && i + 1 < argc) {
            bench_pos = std::atoi(argv[++i]);
        } else if (a == "--bench-pp" && i + 1 < argc) {
            bench_pp = std::atoi(argv[++i]);
        } else if (a == "--exp-split" && i + 1 < argc) {
            exp_split = std::atoi(argv[++i]);
        } else if (a == "--ssm-split" && i + 1 < argc) {
            ssm_split = std::atoi(argv[++i]);
        } else if (a == "--vocab-split" && i + 1 < argc) {
            vocab_split = std::atoi(argv[++i]);
        } else if (a == "--shexp-split" && i + 1 < argc) {
            shexp_split = std::atoi(argv[++i]);
        } else if (a == "--host-moe-layers" && i + 1 < argc) {
            host_moe_layers = std::atoi(argv[++i]);
        } else if (a == "--split-layer" && i + 1 < argc) {
            ++i; // legacy option ignored under BIA-TP
        } else if (a == "--mtp" && i + 1 < argc) {
            mtp_depth = std::atoi(argv[++i]);
        } else if (a == "--mtp-fixed") {
            mtp_adaptive = false;
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (a == "--api-key-file" && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (a == "--ple" && i + 1 < argc) {
            ple_gguf_path = argv[++i];
        } else if (a == "--ple-bf16" && i + 1 < argc) {
            ple_bf16_path = argv[++i];
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (model_path.empty() && a[0] != '-') {
            model_path = a;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (self_test) {
        return run_wtile_self_test() ? 0 : 1;
    }

    if (test_wtile) {
        return run_wtile_gpu_self_test() ? 0 : 1;
    }

    if (probe_only) {
        run_dual_gpu_probe();
        if (!model_path.empty()) {
            GgufFile gguf;
            if (!gguf.open(model_path)) return 1;
            std::printf("GGUF v%u: %zu shards, %zu tensors, total %.2f GiB\n",
                        gguf.version(), gguf.num_shards(), gguf.tensors().size(),
                        static_cast<double>(gguf.total_file_size()) / (1024.0 * 1024.0 * 1024.0));
            std::printf("  arch=%s, blocks=%u, experts=%u (used=%u), hc=%u, ple_layers=%zu\n",
                        gguf.get_str("general.architecture").c_str(),
                        gguf.get_u32("qwen4exp.block_count"),
                        gguf.get_u32("qwen4exp.expert_count"),
                        gguf.get_u32("qwen4exp.expert_used_count"),
                        gguf.get_u32("qwen4exp.hyper_connection.count"),
                        gguf.get_i32_array("qwen4exp.ple.layers").size());
        }
        return 0;
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (!ctx_explicit && model_path.find("Custom-Q6Q4") != std::string::npos) {
        max_ctx = 176128;
    }

    std::string loaded_api_key;
    if (serve_mode && !api_key_file.empty()) {
        if (!read_key_file(api_key_file, loaded_api_key)) {
            return 1;
        }
    }

    if (!test_chat) {
        int dev_count = 0;
        hipError_t dev_err = hipGetDeviceCount(&dev_count);
        if (dev_err != hipSuccess || dev_count < 2) {
            std::fprintf(stderr,
                "Error: qwen4-35b-hip requires 2 HIP GPUs (found %d, hipError=%s).\n"
                "This engine implements a fixed 2-GPU BIA-TP split (Device 0 + Device 1).\n",
                dev_count, hipGetErrorString(dev_err));
            return 1;
        }
    }

    GgufFile gguf;
    if (!gguf.open(model_path)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", model_path.c_str());
        return 1;
    }
    if (!ple_gguf_path.empty() && !gguf.add_extra_shard(ple_gguf_path)) {
        std::fprintf(stderr, "Failed to open external PLE GGUF: %s\n", ple_gguf_path.c_str());
        return 1;
    }

    Tokenizer tok;
    if (!tok.load(gguf)) {
        std::fprintf(stderr, "Failed to load tokenizer from GGUF\n");
        return 1;
    }

    if (test_chat) {
        return run_chat_codec_self_test(tok) ? 0 : 1;
    }

    if (exp_split < 32 || exp_split > ModelConfig::kExpertFFN - 32 || (exp_split % 32) != 0) {
        std::fprintf(stderr, "Error: --exp-split must be a multiple of 32 in [32, %d]\n", ModelConfig::kExpertFFN - 32);
        return 1;
    }
    if (ssm_split < 1 || ssm_split >= ModelConfig::kSsmNumKHeads) {
        std::fprintf(stderr, "Error: --ssm-split must be in [1, %d]\n", ModelConfig::kSsmNumKHeads - 1);
        return 1;
    }
    if (vocab_split < 16 || vocab_split > ModelConfig::kVocabSize - 16 || (vocab_split % 16) != 0) {
        std::fprintf(stderr, "Error: --vocab-split must be a multiple of 16 in [16, %d]\n", ModelConfig::kVocabSize - 16);
        return 1;
    }
    if (shexp_split < 0 || shexp_split > ModelConfig::kSharedFFN || (shexp_split % 32) != 0) {
        std::fprintf(stderr, "Error: --shexp-split must be a multiple of 32 in [0, %d]\n", ModelConfig::kSharedFFN);
        return 1;
    }

    SplitPlan plan;
    plan.exp_ffn[0]      = exp_split;
    plan.exp_ffn[1]      = ModelConfig::kExpertFFN - exp_split;
    plan.ssm_k_heads[0]  = ssm_split;
    plan.ssm_k_heads[1]  = ModelConfig::kSsmNumKHeads - ssm_split;
    plan.vocab_rows[0]   = vocab_split;
    plan.vocab_rows[1]   = ModelConfig::kVocabSize - vocab_split;
    plan.shexp_ffn[0]    = shexp_split;
    plan.shexp_ffn[1]    = ModelConfig::kSharedFFN - shexp_split;
    plan.host_moe_layers = host_moe_layers;
    plan.load_mtp        = (mtp_depth > 0 || serve_mode);

    ModelWeights weights;
    if (!weights.load(gguf, plan)) {
        std::fprintf(stderr, "Failed to load model weights\n");
        return 1;
    }
    if (!ple_bf16_path.empty() && !weights.override_ple_bf16(ple_bf16_path)) {
        return 1;
    }

    Engine engine;
    if (!engine.init(weights, max_ctx, use_graphs, use_ar_q4)) {
        std::fprintf(stderr, "Failed to init engine\n");
        return 1;
    }

    if (serve_mode) {
        ServerConfig scfg;
        scfg.host        = host;
        scfg.port        = port;
        scfg.mtp_depth   = mtp_depth;
        scfg.mtp_adaptive = mtp_adaptive;
        scfg.api_key     = loaded_api_key;
        return run_http_server(engine, tok, scfg);
    }

    if (bench_pp > 0) {
        engine.profile_prefill_chunk(bench_pp);
        return 0;
    }

    if (bench_pos > 0) {
        engine.prepare_bench_context(bench_pos);
        // Warmup 2 decode steps, then time `max_tokens` decode steps at `bench_pos`
        int32_t tok = 100;
        tok = engine.decode_step(tok);
        tok = engine.decode_step(tok);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_tokens; ++i) {
            tok = engine.decode_step(tok);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "[bench-pos=%d] gen=%d: %.2f ms (%.2f ms/tok, %.2f tok/s)\n",
                     bench_pos, max_tokens, ms, ms / max_tokens, max_tokens * 1000.0 / ms);
        engine.profile_decode_step();
        return 0;
    }

    std::vector<int32_t> prompt_ids;
    if (chat_mode) {
        ChatMessage um;
        um.role    = "user";
        um.content = prompt;
        prompt_ids = tok.encode_chat({ um }, true, !no_think);
    } else {
        prompt_ids = tok.encode(prompt, true);
    }
    std::fprintf(stderr, "Prompt tokens: %zu\n", prompt_ids.size());

    SamplingParams sp;
    sp.temperature  = temperature;
    sp.max_tokens   = max_tokens;
    sp.mtp_depth    = mtp_depth;
    sp.mtp_adaptive = mtp_adaptive;

    GenStats stats{};
    engine.generate(
        prompt_ids, sp,
        [&](int32_t id) { return tok.is_stop_token(id); },
        [&](int32_t id) {
            std::string piece = tok.decode_token(id, false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        },
        &stats);

    std::printf("\n");
    const double pp_tps  = stats.prefill_ms > 0 ? (stats.prompt_tokens * 1000.0 / stats.prefill_ms) : 0.0;
    const double dec_tps = stats.decode_ms > 0 ? ((stats.gen_tokens - 1) * 1000.0 / stats.decode_ms) : 0.0;
    const double ms_tok  = (stats.gen_tokens > 1) ? (stats.decode_ms / (stats.gen_tokens - 1)) : 0.0;
    std::fprintf(stderr,
        "[stats] prompt=%d (%.2f ms, %.2f tok/s) | gen=%d (%.2f ms, %.2f ms/tok, %.2f tok/s)",
        stats.prompt_tokens, stats.prefill_ms, pp_tps,
        stats.gen_tokens, stats.decode_ms, ms_tok, dec_tps);
    if (stats.mtp_steps > 0) {
        const double acc = stats.mtp_drafted > 0 ? (100.0 * stats.mtp_accepted / stats.mtp_drafted) : 0.0;
        std::fprintf(stderr, " | mtp: steps=%d drafted=%d accepted=%d (%.1f%%), depths 1/2/3=%d/%d/%d",
                     stats.mtp_steps, stats.mtp_drafted, stats.mtp_accepted, acc,
                     stats.mtp_depth_hist[1], stats.mtp_depth_hist[2], stats.mtp_depth_hist[3]);
    }
    std::fprintf(stderr, "\n");
    return 0;
}
