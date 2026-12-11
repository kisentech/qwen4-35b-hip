#include "qwen4/tokenizer.hpp"
#include "qwen4/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>

namespace qwen4 {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

size_t decode_utf8(const std::string & s, size_t pos, uint32_t & cp) {
    const size_t n = s.size();
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) {
        cp = c0;
        return 1;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x1F) << 6) |
              static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F));
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x0F) << 12) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
              static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F));
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x07) << 18) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
              static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 3]) & 0x3F));
        return 4;
    }
    cp = c0;
    return 1;
}

bool is_nl_cp(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool is_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_num_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_letter_or_mark_cp(uint32_t cp) {
    if (cp < 0x80) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    if (is_ws_cp(cp) || is_num_cp(cp)) return false;
    // Latin-1 punctuation / symbols (except ª, µ, º)
    if (cp >= 0x0080 && cp <= 0x00BF) {
        return cp == 0x00AA || cp == 0x00B5 || cp == 0x00BA;
    }
    if (cp == 0x00D7 || cp == 0x00F7) return false;
    // General Punctuation, Currency, Arrows, Math, Box Drawing, Geometric, Symbols, Dingbats
    if (cp >= 0x2000 && cp <= 0x206F) return false;
    if (cp >= 0x20A0 && cp <= 0x20CF) return false;
    if (cp >= 0x2190 && cp <= 0x2BFF) return false;
    // CJK Symbols & Punctuation (keep iteration marks 々 〆 〱..〵 〻 〼 as letters)
    if (cp >= 0x3000 && cp <= 0x303F) {
        return cp == 0x3005 || cp == 0x3006 || (cp >= 0x3031 && cp <= 0x3035) || cp == 0x303B || cp == 0x303C;
    }
    // Small form variants / CJK compatibility forms
    if (cp >= 0xFE30 && cp <= 0xFE6F) return false;
    // Fullwidth ASCII punctuation
    if ((cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65) ||
        (cp >= 0xFFE0 && cp <= 0xFFEF)) {
        return false;
    }
    // Emoji & pictographs
    if (cp >= 0x1F000 && cp <= 0x1FFFF) return false;
    return true;
}

bool is_punct_cp(uint32_t cp) {
    return !is_ws_cp(cp) && !is_letter_or_mark_cp(cp) && !is_num_cp(cp);
}

// Qwen3.5 / Qwen3.8 / Qwen4 exact pre-tokenizer (matches llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35):
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// | \p{N}
// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
std::vector<std::string> pretokenize(const std::string & text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        uint32_t cp = 0;
        const size_t clen = decode_utf8(text, i, cp);

        // 1. Contractions: (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if (cp == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                chunks.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    chunks.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark_cp(cp)) {
            size_t j = i + clen;
            while (j < n) {
                uint32_t ncp = 0;
                const size_t nlen = decode_utf8(text, j, ncp);
                if (!is_letter_or_mark_cp(ncp)) break;
                j += nlen;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_nl_cp(cp) && !is_num_cp(cp) && i + clen < n) {
            uint32_t ncp = 0;
            const size_t nlen = decode_utf8(text, i + clen, ncp);
            if (is_letter_or_mark_cp(ncp)) {
                size_t j = i + clen + nlen;
                while (j < n) {
                    uint32_t mcp = 0;
                    const size_t mlen = decode_utf8(text, j, mcp);
                    if (!is_letter_or_mark_cp(mcp)) break;
                    j += mlen;
                }
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if (is_num_cp(cp)) {
            chunks.push_back(text.substr(i, clen));
            i += clen;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t p = i;
            bool matched_punct = false;
            if (cp == ' ' && i + 1 < n) {
                uint32_t ncp = 0;
                const size_t nlen = decode_utf8(text, i + 1, ncp);
                if (is_punct_cp(ncp)) {
                    p = i + 1 + nlen;
                    matched_punct = true;
                }
            } else if (is_punct_cp(cp)) {
                p = i + clen;
                matched_punct = true;
            }
            if (matched_punct) {
                while (p < n) {
                    uint32_t ncp = 0;
                    const size_t nlen = decode_utf8(text, p, ncp);
                    if (!is_punct_cp(ncp)) break;
                    p += nlen;
                }
                while (p < n && (text[p] == '\r' || text[p] == '\n')) ++p;
                chunks.push_back(text.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // 5. \s*[\r\n]+  |  6. \s+(?!\S)  |  7. \s+
        if (is_ws_cp(cp)) {
            size_t j = i;
            size_t last_nl_end = std::string::npos;
            size_t prev_ws_start = i;
            size_t ws_count = 0;
            while (j < n) {
                uint32_t ncp = 0;
                const size_t nlen = decode_utf8(text, j, ncp);
                if (!is_ws_cp(ncp)) break;
                prev_ws_start = j;
                j += nlen;
                ++ws_count;
                if (is_nl_cp(ncp)) last_nl_end = j;
            }
            if (last_nl_end != std::string::npos) {
                // Branch 5: \s*[\r\n]+
                chunks.push_back(text.substr(i, last_nl_end - i));
                i = last_nl_end;
            } else if (j < n && ws_count > 1) {
                // Branch 6: \s+(?!\S) -> leave final whitespace char for next token
                chunks.push_back(text.substr(i, prev_ws_start - i));
                i = prev_ws_start;
            } else {
                // Branch 6 (at EOF) or Branch 7 (\s+)
                chunks.push_back(text.substr(i, j - i));
                i = j;
            }
            continue;
        }

        // Fallback: single codepoint
        chunks.push_back(text.substr(i, clen));
        i += clen;
    }
    return chunks;
}

} // namespace

bool Tokenizer::load(const GgufFile & gguf) {
    // Build standard GPT-2 byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = 33;  b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 256;
    unicode_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
        byte_to_unicode_[b] = cp_to_utf8(cp);
        unicode_to_byte_[byte_to_unicode_[b]] = static_cast<uint8_t>(b);
    }

    vocab_       = gguf.get_str_array("tokenizer.ggml.tokens");
    token_types_ = gguf.get_i32_array("tokenizer.ggml.token_type");
    const auto & merges = gguf.get_str_array("tokenizer.ggml.merges");

    if (vocab_.empty()) {
        std::fprintf(stderr, "Tokenizer: missing tokenizer.ggml.tokens in GGUF\n");
        return false;
    }

    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size() * 2);
    special_tokens_.clear();

    for (size_t i = 0; i < vocab_.size(); ++i) {
        const int32_t id = static_cast<int32_t>(i);
        token_to_id_[vocab_[i]] = id;
        const bool is_ctrl = (i < token_types_.size() && (token_types_[i] == 3 || token_types_[i] == 4));
        if (is_ctrl && !vocab_[i].empty()) {
            special_tokens_.emplace_back(vocab_[i], id);
        }
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i]] = static_cast<int32_t>(i);
    }

    eos_id_             = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", 248046));
    endoftext_id_       = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", 248044));
    im_start_id_        = -1;
    im_end_id_          = eos_id_;
    think_start_id_     = -1;
    think_end_id_       = -1;
    tool_call_start_id_ = -1;
    tool_call_end_id_   = -1;
    if (auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) im_start_id_        = it->second;
    if (auto it = token_to_id_.find("<|im_end|>");   it != token_to_id_.end()) im_end_id_          = it->second;
    if (auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) endoftext_id_      = it->second;
    if (auto it = token_to_id_.find("<think>");      it != token_to_id_.end()) think_start_id_     = it->second;
    if (auto it = token_to_id_.find("</think>");     it != token_to_id_.end()) think_end_id_       = it->second;
    if (auto it = token_to_id_.find("<tool_call>");  it != token_to_id_.end()) tool_call_start_id_ = it->second;
    if (auto it = token_to_id_.find("</tool_call>"); it != token_to_id_.end()) tool_call_end_id_   = it->second;

    const std::string pre_type = gguf.get_str("tokenizer.ggml.pre", "");
    ignore_merges_ = (pre_type == "qwen4");

    return true;
}

void Tokenizer::bpe_encode_chunk(const std::string & utf8_chunk, std::vector<int32_t> & out) const {
    if (utf8_chunk.empty()) return;

    if (ignore_merges_) {
        std::string whole;
        whole.reserve(utf8_chunk.size() * 2);
        for (unsigned char b : utf8_chunk) {
            whole += byte_to_unicode_[b];
        }
        if (auto it = token_to_id_.find(whole); it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Convert raw bytes into GPT-2 unicode symbols
    std::vector<std::string> syms;
    syms.reserve(utf8_chunk.size());
    for (unsigned char b : utf8_chunk) {
        syms.push_back(byte_to_unicode_[b]);
    }

    // Iterative BPE merge by lowest rank
    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t  best_idx  = std::string::npos;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string pair = syms[i];
            pair.push_back(' ');
            pair += syms[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx  = i;
            }
        }
        if (best_idx == std::string::npos) break;

        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto & s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool parse_special) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    const size_t n = text.size();

    auto encode_plain = [&](size_t start, size_t end) {
        if (start >= end) return;
        const auto chunks = pretokenize(text.substr(start, end - start));
        for (const auto & ch : chunks) {
            bpe_encode_chunk(ch, ids);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(0, n);
        return ids;
    }

    size_t plain_start = 0;
    while (pos < n) {
        // Fast check: special tokens in Qwen start with '<'
        if (text[pos] == '<') {
            bool matched = false;
            for (const auto & sp : special_tokens_) {
                if (pos + sp.first.size() <= n &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    encode_plain(plain_start, pos);
                    ids.push_back(sp.second);
                    pos += sp.first.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        ++pos;
    }
    encode_plain(plain_start, n);
    return ids;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
    const bool is_ctrl = (static_cast<size_t>(id) < token_types_.size() &&
                          (token_types_[id] == 3 || token_types_[id] == 4));
    if (is_ctrl) {
        return skip_special ? "" : vocab_[id];
    }

    const std::string & tok = vocab_[id];
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const size_t len = utf8_char_len(static_cast<unsigned char>(tok[i]));
        std::string ch   = tok.substr(i, std::min(len, tok.size() - i));
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

bool Tokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
    return token_types_[id] == 3 || token_types_[id] == 4;
}

namespace {

std::string trim_ws(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string resolve_qwen4_effort(bool enable_thinking, const std::string & req_effort) {
    if (!enable_thinking) return "off";
    if (req_effort == "off" || req_effort == "none") return "off";
    if (req_effort == "xhigh" || req_effort == "high" || req_effort == "low") return req_effort;
    return "high"; // Qwen4 default (also maps "medium" or empty -> "high")
}

// Reorder consecutive tool-result runs to match the preceding assistant's tool_calls order.
std::vector<const ChatMessage *> order_chat_messages(const std::vector<ChatMessage> & messages) {
    std::vector<const ChatMessage *> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string> call_ids;
    std::vector<std::pair<size_t, const ChatMessage *>> pending_tools;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto & a, const auto & b) { return a.first < b.first; });
        }
        for (const auto & item : pending_tools) ordered.push_back(item.second);
        pending_tools.clear();
        unresolved = false;
    };

    for (const auto & m : messages) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto & tc : m.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(&m);
        } else {
            size_t pos = call_ids.size();
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == m.tool_call_id) {
                        pos = k;
                        break;
                    }
                }
            }
            if (pos == call_ids.size()) unresolved = true;
            pending_tools.emplace_back(pos, &m);
        }
    }
    flush_pending();
    return ordered;
}

void append_tool_call_body(std::string & out, const ToolCall & tc) {
    out += "\n<function=";
    out += tc.name;
    out += ">\n";

    Json args_obj;
    if (!tc.arguments_json.empty() && Json::parse(tc.arguments_json, args_obj) && args_obj.is_object()) {
        for (const auto & kv : args_obj.as_object()) {
            out += "<parameter=";
            out += kv.first;
            out += ">\n";
            if (kv.second.is_string()) {
                out += kv.second.as_string();
            } else {
                out += kv.second.dump();
            }
            out += "\n</parameter>\n";
        }
    }
    out += "</function>\n";
}

} // namespace

std::string Tokenizer::format_chat(const std::vector<ChatMessage> & messages,
                                   const ChatTemplateOptions & opts) const {
    std::string out;

    // 1. Qwen4 always emits a leading system block with reasoning effort and optional tools
    const std::string effort = resolve_qwen4_effort(opts.enable_thinking, opts.reasoning_effort);
    out += "<|im_start|>system\nReasoning effort is set to ";
    out += effort;
    out += ".";
    if (!opts.tools_json.empty()) {
        out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto & tj : opts.tools_json) {
            out += tj;
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    out += "<|im_end|>\n";

    // 2. Reorder consecutive tool-result runs to match the preceding assistant's tool_calls order
    const auto ordered = order_chat_messages(messages);

    // 3. Find last user message index for preserve_thinking=false
    int64_t last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == "user") last_user = static_cast<int64_t>(i);
        }
    }

    // 4. Render messages (matches Qwen4 GGUF chat_template)
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto & m = *ordered[i];
        std::string role = (m.role == "developer") ? "system" : m.role;

        if (role == "system" || role == "user") {
            out += "<|im_start|>";
            out += role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning = trim_ws(m.reasoning_content);
            std::string content   = trim_ws(m.content);

            if (reasoning.empty() && content.compare(0, 7, "<think>") == 0) {
                size_t end_think = content.find("</think>");
                if (end_think != std::string::npos) {
                    reasoning = trim_ws(content.substr(7, end_think - 7));
                    content   = trim_ws(content.substr(end_think + 8));
                }
            }
            if (!opts.preserve_thinking && static_cast<int64_t>(i) < last_user) {
                reasoning.clear();
            }

            out += "<|im_start|>assistant\n<think>";
            out += reasoning;
            out += "</think>";
            out += content;

            for (const auto & tc : m.tool_calls) {
                out += "<tool_call>";
                append_tool_call_body(out, tc);
                out += "</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n";
            out += m.content;
            out += "\n<|im_end|>\n";
        } else {
            out += "<|im_start|>";
            out += role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
    }

    // 5. Generation prompt
    if (opts.add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (effort == "off") {
            out += "</think>";
        }
    }

    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage> & messages,
                                   bool add_generation_prompt,
                                   bool enable_thinking) const {
    ChatTemplateOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    opts.enable_thinking       = enable_thinking;
    opts.reasoning_effort      = enable_thinking ? "high" : "off";
    return format_chat(messages, opts);
}

std::vector<int32_t> Tokenizer::encode_chat(const std::vector<ChatMessage> & messages,
                                            const ChatTemplateOptions & opts) const {
    std::vector<int32_t> ids;
    std::string plain_buf;

    auto flush_plain = [&]() {
        if (plain_buf.empty()) return;
        const auto chunks = pretokenize(plain_buf);
        for (const auto & ch : chunks) {
            bpe_encode_chunk(ch, ids);
        }
        plain_buf.clear();
    };

    auto emit_special = [&](int32_t id, const char * fallback) {
        if (id >= 0) {
            flush_plain();
            ids.push_back(id);
        } else {
            plain_buf += fallback;
        }
    };

    // 1. Leading system block with reasoning effort and optional tools
    const std::string effort = resolve_qwen4_effort(opts.enable_thinking, opts.reasoning_effort);
    emit_special(im_start_id_, "<|im_start|>");
    plain_buf += "system\nReasoning effort is set to ";
    plain_buf += effort;
    plain_buf += ".";
    if (!opts.tools_json.empty()) {
        plain_buf += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                     "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto & tj : opts.tools_json) {
            plain_buf += tj;
            plain_buf += "\n";
        }
        plain_buf += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        emit_special(tool_call_start_id_, "<tool_call>");
        plain_buf += "\n<function={function-name}>\n<parameter={parameter-name}>\n"
                     "{parameter-value}\n</parameter>\n</function>\n";
        emit_special(tool_call_end_id_, "</tool_call>");
    }
    emit_special(im_end_id_, "<|im_end|>");
    plain_buf += "\n";

    // 2. Reorder consecutive tool-result runs to match the preceding assistant's tool_calls order
    const auto ordered = order_chat_messages(messages);

    // 3. Find last user message index for preserve_thinking=false
    int64_t last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == "user") last_user = static_cast<int64_t>(i);
        }
    }

    // 4. Encode messages directly to token IDs; user/tool/assistant text never parses special tokens
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto & m = *ordered[i];
        std::string role = (m.role == "developer") ? "system" : m.role;

        if (role == "system" || role == "user") {
            emit_special(im_start_id_, "<|im_start|>");
            plain_buf += role;
            plain_buf += "\n";
            plain_buf += m.content;
            emit_special(im_end_id_, "<|im_end|>");
            plain_buf += "\n";
        } else if (role == "assistant") {
            std::string reasoning = trim_ws(m.reasoning_content);
            std::string content   = trim_ws(m.content);

            if (reasoning.empty() && content.compare(0, 7, "<think>") == 0) {
                size_t end_think = content.find("</think>");
                if (end_think != std::string::npos) {
                    reasoning = trim_ws(content.substr(7, end_think - 7));
                    content   = trim_ws(content.substr(end_think + 8));
                }
            }
            if (!opts.preserve_thinking && static_cast<int64_t>(i) < last_user) {
                reasoning.clear();
            }

            emit_special(im_start_id_, "<|im_start|>");
            plain_buf += "assistant\n";
            emit_special(think_start_id_, "<think>");
            plain_buf += reasoning;
            emit_special(think_end_id_, "</think>");
            plain_buf += content;

            for (const auto & tc : m.tool_calls) {
                emit_special(tool_call_start_id_, "<tool_call>");
                append_tool_call_body(plain_buf, tc);
                emit_special(tool_call_end_id_, "</tool_call>");
            }
            emit_special(im_end_id_, "<|im_end|>");
            plain_buf += "\n";
        } else if (role == "tool") {
            emit_special(im_start_id_, "<|im_start|>");
            plain_buf += "tool\n";
            plain_buf += m.content;
            plain_buf += "\n";
            emit_special(im_end_id_, "<|im_end|>");
            plain_buf += "\n";
        } else {
            emit_special(im_start_id_, "<|im_start|>");
            plain_buf += role;
            plain_buf += "\n";
            plain_buf += m.content;
            emit_special(im_end_id_, "<|im_end|>");
            plain_buf += "\n";
        }
    }

    // 5. Generation prompt
    if (opts.add_generation_prompt) {
        emit_special(im_start_id_, "<|im_start|>");
        plain_buf += "assistant\n";
        emit_special(think_start_id_, "<think>");
        if (effort == "off") {
            emit_special(think_end_id_, "</think>");
        }
    }

    flush_plain();
    return ids;
}

std::vector<int32_t> Tokenizer::encode_chat(const std::vector<ChatMessage> & messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking) const {
    ChatTemplateOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    opts.enable_thinking       = enable_thinking;
    opts.reasoning_effort      = enable_thinking ? "high" : "off";
    return encode_chat(messages, opts);
}

} // namespace qwen4
