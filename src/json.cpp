#include "qwen4/json.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

namespace {

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_hex4(const std::string & s, size_t p, uint32_t & out) {
    if (p + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned char c = static_cast<unsigned char>(s[p + i]);
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (c - '0');
        else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

class Parser {
public:
    explicit Parser(const std::string & s) : s_(s) {}

    bool parse_root(Json & out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == s_.size();
    }

private:
    const std::string & s_;
    size_t              p_ = 0;

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) {
            ++p_;
        }
    }

    bool parse_value(Json & out, int depth) {
        if (depth > 128) return false;
        skip_ws();
        if (p_ >= s_.size()) return false;
        char c = s_[p_];
        if (c == '"') {
            std::string str;
            if (!parse_string(str)) return false;
            out = Json(std::move(str));
            return true;
        }
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == 't') {
            if (s_.compare(p_, 4, "true") == 0) { p_ += 4; out = Json(true); return true; }
            return false;
        }
        if (c == 'f') {
            if (s_.compare(p_, 5, "false") == 0) { p_ += 5; out = Json(false); return true; }
            return false;
        }
        if (c == 'n') {
            if (s_.compare(p_, 4, "null") == 0) { p_ += 4; out = Json(nullptr); return true; }
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_string(std::string & out) {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(s_, p_, cp)) return false;
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= s_.size() &&
                            s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t low = 0;
                            if (parse_hex4(s_, p_ + 2, low) && low >= 0xDC00 && low <= 0xDFFF) {
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(Json & out) {
        size_t start = p_;
        if (s_[p_] == '-') ++p_;
        if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) return false;
        if (s_[p_] == '0') {
            ++p_;
        } else {
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        }
        bool is_float = false;
        if (p_ < s_.size() && s_[p_] == '.') {
            is_float = true;
            ++p_;
            if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) return false;
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) return false;
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        }
        std::string num_str = s_.substr(start, p_ - start);
        if (!is_float) {
            char * end = nullptr;
            long long iv = std::strtoll(num_str.c_str(), &end, 10);
            if (end == num_str.c_str() + num_str.size()) {
                out = Json(static_cast<int64_t>(iv));
                return true;
            }
        }
        char * end = nullptr;
        double dv = std::strtod(num_str.c_str(), &end);
        if (end != num_str.c_str() + num_str.size()) return false;
        out = Json(dv);
        return true;
    }

    bool parse_array(Json & out, int depth) {
        ++p_;
        Json::Array arr;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') {
            ++p_;
            out = Json(std::move(arr));
            return true;
        }
        while (p_ < s_.size()) {
            Json elem;
            if (!parse_value(elem, depth)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (p_ >= s_.size()) return false;
            if (s_[p_] == ']') {
                ++p_;
                out = Json(std::move(arr));
                return true;
            }
            if (s_[p_] != ',') return false;
            ++p_;
        }
        return false;
    }

    bool parse_object(Json & out, int depth) {
        ++p_;
        Json::Object obj;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') {
            ++p_;
            out = Json(std::move(obj));
            return true;
        }
        while (p_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') return false;
            ++p_;
            Json val;
            if (!parse_value(val, depth)) return false;
            obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (p_ >= s_.size()) return false;
            if (s_[p_] == '}') {
                ++p_;
                out = Json(std::move(obj));
                return true;
            }
            if (s_[p_] != ',') return false;
            ++p_;
        }
        return false;
    }
};

void dump_into(const Json & j, std::string & out) {
    switch (j.type()) {
        case Json::Type::Null:
            out += "null";
            break;
        case Json::Type::Bool:
            out += j.as_bool() ? "true" : "false";
            break;
        case Json::Type::Number: {
            double d = j.as_number();
            int64_t iv = j.as_int();
            if (static_cast<double>(iv) == d && std::isfinite(d) && d >= -9e15 && d <= 9e15) {
                out += std::to_string(iv);
            } else if (std::isfinite(d)) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", d);
                out += buf;
            } else {
                out += "null";
            }
            break;
        }
        case Json::Type::String:
            out.push_back('"');
            out += Json::escape_string(j.as_string());
            out.push_back('"');
            break;
        case Json::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < j.as_array().size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_into(j.as_array()[i], out);
            }
            out.push_back(']');
            break;
        case Json::Type::Object:
            out.push_back('{');
            for (size_t i = 0; i < j.as_object().size(); ++i) {
                if (i > 0) out.push_back(',');
                out.push_back('"');
                out += Json::escape_string(j.as_object()[i].first);
                out += "\":";
                dump_into(j.as_object()[i].second, out);
            }
            out.push_back('}');
            break;
    }
}

} // namespace

bool Json::parse(const std::string & text, Json & out) {
    Parser p(text);
    return p.parse_root(out);
}

std::string Json::escape_string(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string Json::dump() const {
    std::string out;
    dump_into(*this, out);
    return out;
}

} // namespace qwen4
