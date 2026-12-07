#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

// Minimal, zero-dependency RFC 8259 JSON value / parser / serializer.
// Preserves object key insertion order (important for prompt determinism & prefix caching).
class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    using Array  = std::vector<Json>;
    using Object = std::vector<std::pair<std::string, Json>>;

    Json() : type_(Type::Null) {}
    Json(std::nullptr_t) : type_(Type::Null) {}
    Json(bool b) : type_(Type::Bool), bool_val_(b) {}
    Json(int v) : type_(Type::Number), num_val_(static_cast<double>(v)), is_int_(true), int_val_(v) {}
    Json(int64_t v) : type_(Type::Number), num_val_(static_cast<double>(v)), is_int_(true), int_val_(v) {}
    Json(double d) : type_(Type::Number), num_val_(d), is_int_(false) {}
    Json(const char * s) : type_(Type::String), str_val_(s ? s : "") {}
    Json(std::string s) : type_(Type::String), str_val_(std::move(s)) {}
    Json(Array a) : type_(Type::Array), arr_val_(std::move(a)) {}
    Json(Object o) : type_(Type::Object), obj_val_(std::move(o)) {}

    static Json array()  { return Json(Array{}); }
    static Json object() { return Json(Object{}); }

    Type type() const { return type_; }
    bool is_null()   const { return type_ == Type::Null; }
    bool is_bool()   const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array()  const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool                as_bool(bool def = false) const { return is_bool() ? bool_val_ : def; }
    double              as_number(double def = 0.0) const { return is_number() ? num_val_ : def; }
    int64_t             as_int(int64_t def = 0) const { return is_number() ? (is_int_ ? int_val_ : static_cast<int64_t>(num_val_)) : def; }
    const std::string & as_string() const { static const std::string empty; return is_string() ? str_val_ : empty; }
    const Array &       as_array()  const { static const Array empty; return is_array() ? arr_val_ : empty; }
    const Object &      as_object() const { static const Object empty; return is_object() ? obj_val_ : empty; }

    Array &  as_array_mut()  { return arr_val_; }
    Object & as_object_mut() { return obj_val_; }

    void push_back(Json v) {
        if (type_ != Type::Array) { type_ = Type::Array; arr_val_.clear(); }
        arr_val_.push_back(std::move(v));
    }

    void set(const std::string & key, Json v) {
        if (type_ != Type::Object) { type_ = Type::Object; obj_val_.clear(); }
        for (auto & kv : obj_val_) {
            if (kv.first == key) {
                kv.second = std::move(v);
                return;
            }
        }
        obj_val_.emplace_back(key, std::move(v));
    }

    const Json * find(const std::string & key) const {
        if (!is_object()) return nullptr;
        for (const auto & kv : obj_val_) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool contains(const std::string & key) const { return find(key) != nullptr; }

    static bool        parse(const std::string & text, Json & out);
    static std::string escape_string(const std::string & s);
    std::string        dump() const;

private:
    Type        type_     = Type::Null;
    bool        bool_val_ = false;
    double      num_val_  = 0.0;
    bool        is_int_   = false;
    int64_t     int_val_  = 0;
    std::string str_val_;
    Array       arr_val_;
    Object      obj_val_;
};

} // namespace qwen4
