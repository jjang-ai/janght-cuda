#pragma once

// ============================================================================
// glm54_json_fsm.h — Zero-Dependency C++17 Compiled JSON Schema FSM
//                    + 256-Slot FNV-1a Token Bitmask LRU
//
// Supported JSON Schema subset:
//   - type: object, array, string, integer, number, boolean, null, and arrays
//           of types (e.g. ["string", "null"])
//   - properties, required,
//     additionalProperties (false, true, or subschema)
//   - enum (string & scalar literals), const, items, minItems, maxItems
//   - anyOf, oneOf, $defs / definitions + local $ref
//   - Plain json_object mode (any valid RFC 8259 JSON object)
//   - Thinking-mode passthrough (allows tokens freely until </think> closes,
//     then enforces strict JSON Schema from the first non-whitespace byte,
//     allowing EOS only in accepting states)
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glm54::json_fsm {

// ============================================================================
// 64-bit FNV-1a Hashing
// ============================================================================
inline constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime  = 1099511628211ULL;

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) noexcept {
    return fnv1a_update(h, &v, sizeof(v));
}

inline uint64_t fnv1a_u32(uint64_t h, uint32_t v) noexcept {
    return fnv1a_update(h, &v, sizeof(v));
}

inline uint64_t fnv1a_u8(uint64_t h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    return h * kFnvPrime;
}

inline uint64_t fnv1a_str(const std::string& s, uint64_t seed = kFnvOffset) noexcept {
    return fnv1a_update(seed, s.data(), s.size());
}

// ============================================================================
// Self-Contained JSON DOM Parser (used only at schema-compile time)
// ============================================================================
namespace detail {

inline bool is_json_ws(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_hex_digit(uint8_t c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline uint32_t hex_val(uint8_t c) noexcept {
    if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(10 + c - 'a');
    return static_cast<uint32_t>(10 + c - 'A');
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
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

inline std::string json_quote_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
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
    out.push_back('"');
    return out;
}

struct JsonValue {
    enum Kind : uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };
    Kind kind = kNull;
    bool bval = false;
    std::string sval; // decoded string for kString, raw token for kNumber
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    // Types an enum item can have, as bits in the order of the names below.
    static unsigned declared_types(const JsonValue* declared) {
        static const char* const names[] = {"null", "boolean", "string", "number", "integer", "array", "object"};
        if (!declared) return ~0u;
        unsigned bits = 0;
        auto add = [&](const JsonValue& t) {
            size_t i = 0;
            while (i < 7 && !(t.kind == kString && t.sval == names[i])) ++i;
            bits |= i < 7 ? 1u << i : ~0u;
        };
        if (declared->kind == kArray) std::for_each(declared->arr.begin(), declared->arr.end(), add);
        else add(*declared);
        return bits ? bits : ~0u;
    }

    unsigned type_bits() const {
        switch (kind) {
            case kNull:   return 1;
            case kBool:   return 2;
            case kString: return 4;
            case kNumber: {
                double value = std::strtod(sval.c_str(), nullptr);
                return std::trunc(value) == value ? 8 | 16 : 8;
            }
            case kArray:  return 32;
            case kObject: return 64;
        }
        return 0;
    }

    const JsonValue* find(const char* key) const {
        if (kind != kObject) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string to_canonical_json(bool spaced = false) const {
        switch (kind) {
            case kNull:   return "null";
            case kBool:   return bval ? "true" : "false";
            case kNumber: return sval;
            case kString: return json_quote_escape(sval);
            case kArray: {
                std::string out = "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) out += spaced ? ", " : ",";
                    out += arr[i].to_canonical_json(spaced);
                }
                out.push_back(']');
                return out;
            }
            case kObject: {
                std::string out = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) out += spaced ? ", " : ",";
                    out += json_quote_escape(obj[i].first);
                    out += spaced ? ": " : ":";
                    out += obj[i].second.to_canonical_json(spaced);
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string* err = nullptr) {
        skip_ws();
        if (!parse_value(out, 0)) {
            if (err) *err = err_.empty() ? "invalid JSON" : err_;
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err_ = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) { err_ = "unescaped control character in string"; return false; }
            if (c == '\\') {
                if (pos_ >= s_.size()) { err_ = "unterminated escape"; return false; }
                char e = s_[pos_++];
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
                        if (pos_ + 4 > s_.size()) { err_ = "short \\u escape"; return false; }
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            uint8_t h = static_cast<uint8_t>(s_[pos_++]);
                            if (!is_hex_digit(h)) { err_ = "bad hex in \\u escape"; return false; }
                            cp = (cp << 4) | hex_val(h);
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int k = 0; k < 4; ++k) {
                                uint8_t h = static_cast<uint8_t>(s_[pos_ + 2 + k]);
                                if (!is_hex_digit(h)) { ok = false; break; }
                                lo = (lo << 4) | hex_val(h);
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                pos_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: err_ = "invalid escape sequence"; return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err_ = "unterminated string";
        return false;
    }

    bool parse_number(std::string& raw) {
        size_t beg = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) { err_ = "expected digit"; return false; }
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            err_ = "invalid number";
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err_ = "invalid fraction";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err_ = "invalid exponent";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        raw = s_.substr(beg, pos_ - beg);
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > 64) { err_ = "schema nesting too deep"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err_ = "unexpected end of input"; return false; }
        char c = s_[pos_];
        if (c == '{') {
            out = JsonValue{};
            out.kind = JsonValue::kObject;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err_ = "expected ':'"; return false; }
                ++pos_;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj.push_back({std::move(key), std::move(val)});
                skip_ws();
                if (pos_ >= s_.size()) { err_ = "unterminated object"; return false; }
                if (s_[pos_] == '}') { ++pos_; return true; }
                if (s_[pos_] != ',') { err_ = "expected ',' or '}'"; return false; }
                ++pos_;
            }
        }
        if (c == '[') {
            out = JsonValue{};
            out.kind = JsonValue::kArray;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            for (;;) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= s_.size()) { err_ = "unterminated array"; return false; }
                if (s_[pos_] == ']') { ++pos_; return true; }
                if (s_[pos_] != ',') { err_ = "expected ',' or ']'"; return false; }
                ++pos_;
            }
        }
        if (c == '"') {
            out = JsonValue{};
            out.kind = JsonValue::kString;
            return parse_string(out.sval);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::kBool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = JsonValue{};
            out.kind = JsonValue::kBool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::kNull;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out = JsonValue{};
            out.kind = JsonValue::kNumber;
            return parse_number(out.sval);
        }
        err_ = "unexpected character in JSON";
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
    std::string err_;
};

} // namespace detail

// ============================================================================
// Compiled Schema IR
// ============================================================================
struct SchemaNode {
    enum Kind : uint8_t {
        kAny = 0,
        kNull,
        kBool,
        kInteger,
        kNumber,
        kString,
        kObject,
        kArray,
        kEnum,
        kAnyOf,
        kOneOf,
    };

    struct PropEntry {
        std::string name;        // unescaped property name
        std::string escaped_key; // canonical JSON quoted key "\"...\""
        uint32_t    schema_id = 0;
        uint32_t    bit_index = UINT32_MAX;
    };

    Kind kind = kAny;

    // kObject fields
    std::vector<PropEntry> props;
    uint64_t required_mask        = 0;
    uint64_t all_props_mask       = 0;
    std::vector<uint32_t> required_high;
    bool     allow_additional     = true;
    uint32_t additional_schema_id = 0; // kAnyId

    // kArray fields
    uint32_t items_schema_id = 0; // kAnyId
    uint32_t min_items       = 0;
    uint32_t max_items       = std::numeric_limits<uint32_t>::max();

    // kEnum / const fields (sorted lexicographically, deduplicated)
    std::vector<std::string> literals;

    // kAnyOf / kOneOf fields
    std::vector<uint32_t> branches;
};

class CompiledSchema {
public:
    static constexpr uint32_t kAnyId    = 0;
    static constexpr uint32_t kNullId   = 1;
    static constexpr uint32_t kBoolId   = 2;
    static constexpr uint32_t kIntId    = 3;
    static constexpr uint32_t kNumId    = 4;
    static constexpr uint32_t kStrId    = 5;
    static constexpr uint32_t kAnyObjId = 6;
    static constexpr uint32_t kAnyArrId = 7;

    static std::shared_ptr<CompiledSchema> make_json_object() {
        auto sc = std::make_shared<CompiledSchema>();
        sc->init_builtins();
        sc->root_id_ = kAnyObjId;
        sc->schema_id_ = fnv1a_str("__glm54_plain_json_object__");
        return sc;
    }

    static std::shared_ptr<CompiledSchema> compile(const std::string& schema_json, std::string* err = nullptr) {
        detail::JsonValue root;
        detail::JsonParser parser(schema_json);
        if (!parser.parse(root, err)) return nullptr;
        if (root.kind != detail::JsonValue::kObject && root.kind != detail::JsonValue::kBool) {
            if (err) *err = "JSON schema must be an object or boolean";
            return nullptr;
        }
        auto sc = std::make_shared<CompiledSchema>();
        sc->init_builtins();
        sc->schema_id_ = fnv1a_str(schema_json);
        std::unordered_map<std::string, uint32_t> ref_cache;
        uint32_t rid = sc->compile_node(root, root, ref_cache, 0, err);
        if (rid == kInvalidId) return nullptr;
        sc->root_id_ = rid;
        return sc;
    }

    uint64_t schema_id() const noexcept { return schema_id_; }
    uint32_t root_id()   const noexcept { return root_id_; }
    const SchemaNode& node(uint32_t id) const noexcept { return nodes_[id]; }
    size_t num_nodes()   const noexcept { return nodes_.size(); }

private:
    static constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();

    void init_builtins() {
        nodes_.clear();
        nodes_.resize(8);
        nodes_[kAnyId].kind  = SchemaNode::kAny;
        nodes_[kNullId].kind = SchemaNode::kNull;
        nodes_[kBoolId].kind = SchemaNode::kBool;
        nodes_[kIntId].kind  = SchemaNode::kInteger;
        nodes_[kNumId].kind  = SchemaNode::kNumber;
        nodes_[kStrId].kind  = SchemaNode::kString;
        nodes_[kAnyObjId].kind = SchemaNode::kObject;
        nodes_[kAnyObjId].allow_additional = true;
        nodes_[kAnyObjId].additional_schema_id = kAnyId;
        nodes_[kAnyArrId].kind = SchemaNode::kArray;
        nodes_[kAnyArrId].items_schema_id = kAnyId;
    }

    static const detail::JsonValue* resolve_ref(const detail::JsonValue& root, const std::string& ref) {
        if (ref == "#") return &root;
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
        const detail::JsonValue* cur = &root;
        size_t i = 2;
        while (i <= ref.size()) {
            size_t sl = ref.find('/', i);
            std::string seg = (sl == std::string::npos) ? ref.substr(i) : ref.substr(i, sl - i);
            // Unescape JSON pointer ~1 -> /, ~0 -> ~
            std::string key;
            key.reserve(seg.size());
            for (size_t k = 0; k < seg.size(); ++k) {
                if (seg[k] == '~' && k + 1 < seg.size()) {
                    if (seg[k + 1] == '1') { key.push_back('/'); ++k; continue; }
                    if (seg[k + 1] == '0') { key.push_back('~'); ++k; continue; }
                }
                key.push_back(seg[k]);
            }
            cur = cur ? cur->find(key.c_str()) : nullptr;
            if (!cur) return nullptr;
            if (sl == std::string::npos) break;
            i = sl + 1;
        }
        return cur;
    }

    uint32_t compile_typed(
        const std::string& type_name,
        const detail::JsonValue& v,
        const detail::JsonValue& root,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth,
        std::string* err)
    {
        if (type_name == "null")    return kNullId;
        if (type_name == "boolean") return kBoolId;
        if (type_name == "integer") return kIntId;
        if (type_name == "number")  return kNumId;
        if (type_name == "string")  return kStrId;
        if (type_name == "array")   return compile_array(v, root, ref_cache, depth, err);
        if (type_name == "object")  return compile_object(v, root, ref_cache, depth, err);
        if (err) *err = "unsupported JSON schema type: " + type_name;
        return kInvalidId;
    }

    uint32_t compile_object(
        const detail::JsonValue& v,
        const detail::JsonValue& root,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth,
        std::string* err)
    {
        SchemaNode n;
        n.kind = SchemaNode::kObject;
        n.allow_additional = true;
        n.additional_schema_id = kAnyId;

        if (const auto* ap = v.find("additionalProperties")) {
            if (ap->kind == detail::JsonValue::kBool) {
                n.allow_additional = ap->bval;
                n.additional_schema_id = kAnyId;
            } else if (ap->kind == detail::JsonValue::kObject) {
                uint32_t sub = compile_node(*ap, root, ref_cache, depth + 1, err);
                if (sub == kInvalidId) return kInvalidId;
                n.allow_additional = true;
                n.additional_schema_id = sub;
            }
        }

        std::unordered_map<std::string, size_t> name_to_idx;
        if (const auto* props = v.find("properties")) {
            if (props->kind == detail::JsonValue::kObject) {
                for (const auto& kv : props->obj) {
                    uint32_t sub = compile_node(kv.second, root, ref_cache, depth + 1, err);
                    if (sub == kInvalidId) return kInvalidId;
                    SchemaNode::PropEntry pe;
                    pe.name = kv.first;
                    pe.escaped_key = detail::json_quote_escape(kv.first);
                    pe.schema_id = sub;
                    name_to_idx[kv.first] = n.props.size();
                    n.props.push_back(std::move(pe));
                }
            }
        }

        std::vector<std::string> req_names;
        if (const auto* req = v.find("required")) {
            if (req->kind == detail::JsonValue::kArray) {
                for (const auto& r : req->arr) {
                    if (r.kind == detail::JsonValue::kString) {
                        req_names.push_back(r.sval);
                        if (name_to_idx.find(r.sval) == name_to_idx.end()) {
                            // Required property not listed in "properties": allow any (or additional_schema_id)
                            SchemaNode::PropEntry pe;
                            pe.name = r.sval;
                            pe.escaped_key = detail::json_quote_escape(r.sval);
                            pe.schema_id = n.allow_additional ? n.additional_schema_id : kAnyId;
                            name_to_idx[r.sval] = n.props.size();
                            n.props.push_back(std::move(pe));
                        }
                    }
                }
            }
        }

        // Sort properties so byte-by-byte binary range narrowing works in O(log P)
        if (!n.allow_additional) {
            std::sort(n.props.begin(), n.props.end(),
                      [](const auto& a, const auto& b) { return a.escaped_key < b.escaped_key; });
        } else {
            std::sort(n.props.begin(), n.props.end(),
                      [](const auto& a, const auto& b) { return a.name < b.name; });
        }
        // A name has only one lookup result, even if declared twice.
        n.props.erase(std::unique(n.props.begin(), n.props.end(),
            [](const auto& a, const auto& b) { return a.name == b.name; }), n.props.end());

        n.all_props_mask = 0;
        n.required_mask = 0;
        for (size_t i = 0; i < n.props.size(); ++i) {
            if (i < 64) {
                n.props[i].bit_index = static_cast<uint8_t>(i);
                n.all_props_mask |= (1ULL << i);
            }
        }
        for (const auto& rn : req_names) {
            for (size_t i = 0; i < n.props.size() && i < 64; ++i) {
                if (n.props[i].name == rn) {
                    n.required_mask |= (1ULL << i);
                    break;
                }
            }
        }

        // Keep the first word's assignments, even when required names get bits first.
        if (n.props.size() > 64) {
            std::unordered_map<std::string, uint32_t> high;
            uint32_t next = 64;
            for (auto& p : n.props) {
                if (p.bit_index != UINT32_MAX) continue;
                p.bit_index = next++;
                high.emplace(p.name, p.bit_index);
            }
            if (const auto* req = v.find("required")) {
                for (const auto& r : req->arr) {
                    if (r.kind != detail::JsonValue::kString) continue;
                    auto it = high.find(r.sval);
                    if (it != high.end()) n.required_high.push_back(it->second);
                }
            }
        }
        uint32_t id = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return id;
    }

    uint32_t compile_array(
        const detail::JsonValue& v,
        const detail::JsonValue& root,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth,
        std::string* err)
    {
        SchemaNode n;
        n.kind = SchemaNode::kArray;
        n.items_schema_id = kAnyId;
        if (const auto* items = v.find("items")) {
            if (items->kind == detail::JsonValue::kObject || items->kind == detail::JsonValue::kBool) {
                uint32_t sub = compile_node(*items, root, ref_cache, depth + 1, err);
                if (sub == kInvalidId) return kInvalidId;
                n.items_schema_id = sub;
            }
        }
        if (const auto* mi = v.find("minItems"); mi && mi->kind == detail::JsonValue::kNumber) {
            long long val = std::strtoll(mi->sval.c_str(), nullptr, 10);
            if (val > 0) n.min_items = static_cast<uint32_t>(val);
        }
        if (const auto* mx = v.find("maxItems"); mx && mx->kind == detail::JsonValue::kNumber) {
            long long val = std::strtoll(mx->sval.c_str(), nullptr, 10);
            if (val >= 0) n.max_items = static_cast<uint32_t>(val);
        }
        uint32_t id = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return id;
    }

    uint32_t compile_node(
        const detail::JsonValue& v,
        const detail::JsonValue& root,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth,
        std::string* err)
    {
        if (depth > 48) {
            if (err) *err = "JSON schema recursion limit exceeded";
            return kInvalidId;
        }
        if (v.kind == detail::JsonValue::kBool) {
            return v.bval ? kAnyId : kInvalidId;
        }
        if (v.kind != detail::JsonValue::kObject) {
            if (err) *err = "JSON schema node must be object or bool";
            return kInvalidId;
        }

        // Local $ref resolution (e.g. "#/$defs/Item")
        if (const auto* ref = v.find("$ref"); ref && ref->kind == detail::JsonValue::kString) {
            auto it = ref_cache.find(ref->sval);
            if (it != ref_cache.end()) return it->second;
            const detail::JsonValue* target = resolve_ref(root, ref->sval);
            if (!target) {
                if (err) *err = "unresolvable $ref: " + ref->sval;
                return kInvalidId;
            }
            // Reserve placeholder for recursive schemas
            uint32_t slot = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(SchemaNode{});
            ref_cache[ref->sval] = slot;
            uint32_t compiled = compile_node(*target, root, ref_cache, depth + 1, err);
            if (compiled == kInvalidId) return kInvalidId;
            nodes_[slot] = nodes_[compiled];
            return slot;
        }

        // const
        if (const auto* c = v.find("const")) {
            SchemaNode n;
            n.kind = SchemaNode::kEnum;
            n.literals.push_back(c->to_canonical_json());
            uint32_t id = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return id;
        }

        // enum
        if (const auto* en = v.find("enum"); en && en->kind == detail::JsonValue::kArray && !en->arr.empty()) {
            SchemaNode n;
            n.kind = SchemaNode::kEnum;
            n.literals.reserve(en->arr.size());
            unsigned types = detail::JsonValue::declared_types(v.find("type"));
            // A schema whose type matches no choice still gets an answer from the list.
            if (std::none_of(en->arr.begin(), en->arr.end(),
                             [&](const auto& item) { return item.type_bits() & types; })) types = ~0u;
            for (const auto& item : en->arr) {
                if (item.type_bits() & types) n.literals.push_back(item.to_canonical_json());
            }
            std::sort(n.literals.begin(), n.literals.end());
            n.literals.erase(std::unique(n.literals.begin(), n.literals.end()), n.literals.end());
            uint32_t id = static_cast<uint32_t>(nodes_.size());
            nodes_.push_back(std::move(n));
            return id;
        }

        // anyOf / oneOf
        for (const char* kw : {"anyOf", "oneOf"}) {
            if (const auto* alts = v.find(kw); alts && alts->kind == detail::JsonValue::kArray && !alts->arr.empty()) {
                SchemaNode n;
                n.kind = (kw[0] == 'a') ? SchemaNode::kAnyOf : SchemaNode::kOneOf;
                for (const auto& sub : alts->arr) {
                    uint32_t bid = compile_node(sub, root, ref_cache, depth + 1, err);
                    if (bid == kInvalidId) return kInvalidId;
                    n.branches.push_back(bid);
                }
                if (n.branches.size() == 1) return n.branches[0];
                uint32_t id = static_cast<uint32_t>(nodes_.size());
                nodes_.push_back(std::move(n));
                return id;
            }
        }

        // type (string or array of strings)
        if (const auto* tp = v.find("type")) {
            if (tp->kind == detail::JsonValue::kString) {
                return compile_typed(tp->sval, v, root, ref_cache, depth, err);
            }
            if (tp->kind == detail::JsonValue::kArray && !tp->arr.empty()) {
                SchemaNode n;
                n.kind = SchemaNode::kAnyOf;
                for (const auto& t : tp->arr) {
                    if (t.kind != detail::JsonValue::kString) {
                        if (err) *err = "type array entries must be strings";
                        return kInvalidId;
                    }
                    uint32_t bid = compile_typed(t.sval, v, root, ref_cache, depth, err);
                    if (bid == kInvalidId) return kInvalidId;
                    n.branches.push_back(bid);
                }
                if (n.branches.size() == 1) return n.branches[0];
                uint32_t id = static_cast<uint32_t>(nodes_.size());
                nodes_.push_back(std::move(n));
                return id;
            }
        }

        // Inferred type when "type" is omitted
        if (v.find("properties") || v.find("required") || v.find("additionalProperties")) {
            return compile_object(v, root, ref_cache, depth, err);
        }
        if (v.find("items") || v.find("minItems") || v.find("maxItems")) {
            return compile_array(v, root, ref_cache, depth, err);
        }
        return kAnyId;
    }

    uint64_t schema_id_ = 0;
    uint32_t root_id_   = kAnyId;
    std::vector<SchemaNode> nodes_;
};

// ============================================================================
// Parser Frame & Deterministic NFA Branch-Set State
// ============================================================================
struct Frame {
    enum Kind : uint8_t {
        kValueStart = 0, // expecting a JSON value matching schema_id (skips leading ws)
        kNull,
        kBool,
        kInteger,
        kNumber,
        kString,
        kObject,
        kArray,
        kEnum,
        kOneOfSentinel,
        kRootDone,
    };

    // Sub-states per Kind
    enum Sub : uint8_t {
        // kInteger / kNumber
        kNumStart = 0,
        kNumAfterMinus,
        kNumZero,
        kNumIntDigits,
        kNumDot,
        kNumFracDigits,
        kNumExp,
        kNumExpSign,
        kNumExpDigits,

        // kString (and kObject open-key string parsing)
        kStrStart = 0,
        kStrBody,
        kStrEscape,
        kStrHex0,
        kStrHex1,
        kStrHex2,
        kStrHex3,

        // kObject
        kObjStart = 0,
        kObjFirstOrClose,
        kObjAfterComma,
        kObjKeyClosed, // additionalProperties == false
        kObjKeyOpen,   // additionalProperties == true
        kObjAfterKey,
        kObjAfterColon,
        kObjAfterValue,

        // kArray
        kArrStart = 0,
        kArrFirstOrClose,
        kArrAfterItem,
        kArrAfterComma,
    };

    Kind     kind       = kValueStart;
    uint8_t  sub        = 0;
    uint8_t  aux0       = 0; // utf8_rem / bool_is_true / str_sub in kObjKeyOpen / oneof pending_finish
    uint8_t  aux1       = 0; // lead_ws / trail_ws / utf8_rem in kObjKeyOpen / oneof forwarded
    uint32_t schema_id  = 0;
    uint32_t count      = 0; // array item count / hex accumulator / oneof branch_idx
    uint32_t lo         = 0; // enum / prop range lo
    uint32_t hi         = 0; // enum / prop range hi
    uint32_t pos        = 0; // literal/key byte offset
    int32_t  cur_prop   = -1;// matched property index for kObject
    uint64_t seen_mask  = 0; // 64-bit seen properties bitmask for kObject

    // No allocation for the first 64 fields. Only a completed key adds a bit.
    std::vector<uint64_t> seen_high;

    bool seen(size_t i) const noexcept {
        if (i < 64) return seen_mask & (1ULL << i);
        return i / 64 <= seen_high.size() && (seen_high[i / 64 - 1] & (1ULL << (i % 64)));
    }
    bool mark(size_t i) {
        if (seen(i)) return false;
        if (i < 64) seen_mask |= 1ULL << i;
        else {
            if (seen_high.size() < i / 64) seen_high.resize(i / 64);
            seen_high[i / 64 - 1] |= 1ULL << (i % 64);
        }
        return true;
    }

    bool complete(const SchemaNode& n) const noexcept {
        if ((seen_mask & n.required_mask) != n.required_mask) return false;
        for (auto i : n.required_high) if (!seen(i)) return false;
        return true;
    }

    bool operator==(const Frame& o) const noexcept {
        return kind == o.kind && sub == o.sub && aux0 == o.aux0 && aux1 == o.aux1 &&
               schema_id == o.schema_id && count == o.count && lo == o.lo && hi == o.hi &&
               pos == o.pos && cur_prop == o.cur_prop && seen_mask == o.seen_mask &&
               seen_high == o.seen_high;
    }

    bool operator<(const Frame& o) const noexcept {
        if (kind != o.kind) return kind < o.kind;
        if (sub != o.sub) return sub < o.sub;
        if (aux0 != o.aux0) return aux0 < o.aux0;
        if (aux1 != o.aux1) return aux1 < o.aux1;
        if (schema_id != o.schema_id) return schema_id < o.schema_id;
        if (count != o.count) return count < o.count;
        if (lo != o.lo) return lo < o.lo;
        if (hi != o.hi) return hi < o.hi;
        if (pos != o.pos) return pos < o.pos;
        if (cur_prop != o.cur_prop) return cur_prop < o.cur_prop;
        if (seen_mask != o.seen_mask) return seen_mask < o.seen_mask;
        return seen_high < o.seen_high;
    }

    void hash_into(uint64_t& h1, uint64_t& h2) const noexcept {
        uint64_t pack0 = static_cast<uint64_t>(kind) |
                         (static_cast<uint64_t>(sub) << 8) |
                         (static_cast<uint64_t>(aux0) << 16) |
                         (static_cast<uint64_t>(aux1) << 24) |
                         (static_cast<uint64_t>(schema_id) << 32);
        uint64_t pack1 = uint64_t(count) | (uint64_t(seen_high.size()) << 32);
        uint64_t pack2 = uint64_t(pos) | (uint64_t(uint32_t(cur_prop)) << 32);
        uint64_t range = uint64_t(lo) | (uint64_t(hi) << 32);
        h1 = fnv1a_u64(fnv1a_u64(fnv1a_u64(fnv1a_u64(h1, pack0), pack1), pack2), seen_mask);
        // Secondary mix with distinct odd multiplier to make collisions negligible (<2^-128)
        h2 = (h2 ^ (pack0 + 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ (pack1 + 0x9e3779b97f4a7c15ULL)) * 0x94d049bb133111ebULL;
        h2 = (h2 ^ pack2) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ seen_mask) * 0x94d049bb133111ebULL;
        h1 = fnv1a_u64(h1, range);
        h2 = (h2 ^ range) * 0x94d049bb133111ebULL;
        for (auto word : seen_high) {
            h1 = fnv1a_u64(h1, word);
            h2 = (h2 ^ word) * 0xbf58476d1ce4e5b9ULL;
        }
    }
};

struct BranchState {
    std::vector<Frame> stack;

    bool operator==(const BranchState& o) const noexcept { return stack == o.stack; }
    bool operator<(const BranchState& o) const noexcept { return stack < o.stack; }
};

// ============================================================================
// Byte-Level JSON Schema FSM State
// ============================================================================
// Formatting belongs to the byte stream, even when a token crosses a
// quote or a number ends on the first space. Count CRLF as one break.
struct JsonWhitespace {
    unsigned length = 0, lines = 0, indent = 0, depth = 0;
    bool quoted = false, escaped = false, cr = false;

    bool advance(uint8_t c) {
        if (quoted) {
            if (!escaped && c == '"') quoted = false;
            escaped = !escaped && c == '\\';
        } else if (detail::is_json_ws(c)) {
            const bool new_line = c == '\r' || (c == '\n' && !cr);
            if (length == 256) return false;
            // After a blank line only the next line's indentation may follow.
            if (lines == 2 && !(cr && c == '\n') && (new_line || indent++ == 8 * depth)) return false;
            ++length;
            lines += new_line;
            cr = c == '\r';
        } else {
            restart();
            quoted = c == '"';
            if (c == '{' || c == '[') ++depth;
            if (c == '}' || c == ']') --depth;
        }
        return true;
    }

    void restart() {
        length = lines = indent = 0;
        cr = false;
    }

    // The cache holds a mask starting with a fresh run. Only the leading
    // whitespace of an allowed token can extend the current run.
    void filter(std::vector<uint64_t>& bits, const std::vector<std::string>& tokens) const {
        if (!length) return;
        for (size_t w = 0; w < bits.size(); ++w) {
            for (uint64_t set = bits[w]; set; set &= set - 1) {
                unsigned b = __builtin_ctzll(set);
                auto run = *this;
                for (uint8_t c : tokens[64 * w + b]) {
                    if (!detail::is_json_ws(c)) break;
                    if (!run.advance(c)) {
                        bits[w] &= ~(1ULL << b);
                        break;
                    }
                }
            }
        }
    }
};

class FsmState {
public:
    JsonWhitespace whitespace;
    static constexpr size_t  kMaxDepth    = 32;
    static constexpr size_t  kMaxBranches = 64;

    static FsmState initial(const CompiledSchema& schema, bool start_in_think = false) {
        FsmState st;
        st.in_think_ = start_in_think;
        if (!start_in_think) {
            BranchState b;
            Frame f;
            f.kind = Frame::kValueStart;
            f.schema_id = schema.root_id();
            b.stack.push_back(f);
            st.branches_.push_back(std::move(b));
        }
        return st;
    }

    bool is_dead() const noexcept {
        return !in_think_ && branches_.empty();
    }

    bool in_thinking() const noexcept { return in_think_; }

    // True iff the FSM is in an accepting state where EOS is allowed!
    bool is_accepting(const CompiledSchema& schema) const {
        if (in_think_ || branches_.empty()) return false;
        // Collect branches that can finish to root right now.
        // If any branch passes through a kOneOfSentinel, verify exact count == 1 per (parent_hash, schema_id).
        struct OneOfFinishKey {
            uint64_t parent_h1;
            uint64_t parent_h2;
            uint32_t schema_id;
            bool operator==(const OneOfFinishKey& o) const noexcept {
                return parent_h1 == o.parent_h1 && parent_h2 == o.parent_h2 && schema_id == o.schema_id;
            }
        };
        struct OneOfFinishInfo {
            OneOfFinishKey key;
            uint32_t branch_idx;
        };
        std::vector<std::vector<OneOfFinishInfo>> per_branch_oneofs(branches_.size());
        std::vector<bool> can_finish(branches_.size(), false);

        for (size_t bi = 0; bi < branches_.size(); ++bi) {
            const auto& st = branches_[bi].stack;
            if (st.empty()) continue;
            // Check if top can close immediately at EOS
            size_t idx = st.size();
            bool ok = false;
            const Frame& top = st.back();
            if (top.kind == Frame::kRootDone) {
                ok = true;
                idx = st.size() - 1;
            } else if (is_implicit_accepting(schema, top)) {
                ok = true;
                idx = st.size() - 1;
            }
            if (!ok) continue;

            std::vector<OneOfFinishInfo> oneofs;
            while (idx > 0) {
                const Frame& below = st[idx - 1];
                if (below.kind == Frame::kOneOfSentinel) {
                    uint64_t ph1 = kFnvOffset, ph2 = 0x517cc1b727220a95ULL;
                    for (size_t k = 0; k + 1 < idx; ++k) st[k].hash_into(ph1, ph2);
                    oneofs.push_back({{ph1, ph2, below.schema_id}, below.count});
                    --idx;
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                can_finish[bi] = true;
                per_branch_oneofs[bi] = std::move(oneofs);
            }
        }

        // Check if any branch finishes while satisfying all oneOf uniqueness constraints
        for (size_t bi = 0; bi < branches_.size(); ++bi) {
            if (!can_finish[bi]) continue;
            bool valid = true;
            for (const auto& info : per_branch_oneofs[bi]) {
                // Count how many distinct branch_idx for this exact OneOfFinishKey can finish right now
                int matches = 0;
                uint64_t seen_br = 0;
                for (size_t bj = 0; bj < branches_.size(); ++bj) {
                    if (!can_finish[bj]) continue;
                    for (const auto& o2 : per_branch_oneofs[bj]) {
                        if (o2.key == info.key) {
                            uint64_t bit = (o2.branch_idx < 64) ? (1ULL << o2.branch_idx) : 0ULL;
                            if (bit == 0 || (seen_br & bit) == 0) {
                                seen_br |= bit;
                                ++matches;
                            }
                        }
                    }
                }
                if (matches != 1) { valid = false; break; }
            }
            if (valid) return true;
        }
        return false;
    }

    // True when state is guaranteed to accept any plain unescaped ASCII/UTF-8 string token
    // (no '"', no '\\', no bytes < 0x20, valid complete UTF-8).
    bool is_plain_str_body_fast_state() const noexcept {
        if (in_think_ || branches_.size() != 1) return false;
        const auto& st = branches_[0].stack;
        if (st.empty()) return false;
        const Frame& f = st.back();
        if (f.kind == Frame::kString && f.sub == Frame::kStrBody && f.aux0 == 0) return true;
        if (f.kind == Frame::kObject && f.sub == Frame::kObjKeyOpen &&
            f.aux0 == Frame::kStrBody && f.aux1 == 0) return true;
        return false;
    }

    // Advance one raw byte (handles </think> passthrough + JSON Schema FSM).
    FsmState advance_byte(const CompiledSchema& schema, uint8_t c) const {
        if (in_think_) {
            FsmState next = *this;
            next.think_tail_.push_back(static_cast<char>(c));
            static constexpr const char kClose[] = "</think>";
            if (next.think_tail_.size() >= 8 &&
                next.think_tail_.compare(next.think_tail_.size() - 8, 8, kClose, 8) == 0) {
                next.in_think_ = false;
                next.think_tail_.clear();
                BranchState b;
                Frame f;
                f.kind = Frame::kValueStart;
                f.schema_id = schema.root_id();
                b.stack.push_back(f);
                next.branches_.push_back(std::move(b));
            } else if (next.think_tail_.size() > 7) {
                next.think_tail_.erase(0, next.think_tail_.size() - 7);
            }
            return next;
        }

        FsmState out;
        if (branches_.empty()) return out;
        out.whitespace = whitespace;
        if (!out.whitespace.advance(c)) return out;

        std::vector<BranchState> next_branches;
        // Most candidate bytes die before producing a branch. Allocate only for survivors.
        if (branches_.size() > 1) next_branches.reserve(branches_.size() + 4);
        for (const auto& br : branches_) {
            step_branch(schema, br, c, next_branches);
            if (next_branches.size() >= kMaxBranches * 2) break;
        }

        // Resolve any completed kOneOfSentinel frames (enforcing exact count == 1!)
        resolve_oneof_completions(schema, c, next_branches);

        if (next_branches.size() > 1) {
            std::sort(next_branches.begin(), next_branches.end());
            next_branches.erase(std::unique(next_branches.begin(), next_branches.end()), next_branches.end());
        }
        if (next_branches.size() > kMaxBranches) {
            next_branches.resize(kMaxBranches);
        }
        out.branches_ = std::move(next_branches);
        return out;
    }

    // Advance a byte slice (returns dead state early if any byte fails).
    FsmState advance_bytes(const CompiledSchema& schema, const char* data, size_t len) const {
        FsmState cur = *this;
        for (size_t i = 0; i < len; ++i) {
            cur = cur.advance_byte(schema, static_cast<uint8_t>(data[i]));
            if (cur.is_dead()) return cur;
        }
        return cur;
    }

    // Canonical dual 64-bit FNV-1a state hash for 256-slot Bitmask LRU lookup
    std::pair<uint64_t, uint64_t> state_hash() const noexcept {
        uint64_t h1 = kFnvOffset;
        uint64_t h2 = 0x517cc1b727220a95ULL;
        h1 = fnv1a_u8(h1, in_think_ ? 1 : 0);
        h2 ^= in_think_ ? 0x9e3779b97f4a7c15ULL : 0x123456789abcdef0ULL;
        if (in_think_) {
            // Note: all thinking states allow the exact same bitmask (every non-EOS token),
            // so we hash ONLY the in_think_ flag to get 100% LRU hits during thinking!
            return {h1, h2};
        }
        h1 = fnv1a_u32(h1, static_cast<uint32_t>(branches_.size()));
        for (const auto& br : branches_) {
            h1 = fnv1a_u32(h1, static_cast<uint32_t>(br.stack.size()));
            h2 = (h2 ^ static_cast<uint64_t>(br.stack.size())) * 0xbf58476d1ce4e5b9ULL;
            for (const auto& f : br.stack) {
                f.hash_into(h1, h2);
            }
        }
        return {h1, h2};
    }

private:
    static bool is_implicit_accepting(const CompiledSchema& schema, const Frame& f) noexcept {
        if (f.kind == Frame::kInteger) {
            return f.sub == Frame::kNumZero || f.sub == Frame::kNumIntDigits;
        }
        if (f.kind == Frame::kNumber) {
            return f.sub == Frame::kNumZero || f.sub == Frame::kNumIntDigits ||
                   f.sub == Frame::kNumFracDigits || f.sub == Frame::kNumExpDigits;
        }
        if (f.kind == Frame::kEnum) {
            const auto& lits = schema.node(f.schema_id).literals;
            return f.lo < f.hi && f.lo < lits.size() && lits[f.lo].size() == f.pos;
        }
        return false;
    }

    // Finish the top value frame on `br`.
    // If `forwarded` is true, byte `c` was NOT consumed by the closing value and must be fed to the parent.
    static void finish_top_value(
        const CompiledSchema& schema,
        BranchState& br,
        bool forwarded,
        uint8_t c,
        std::vector<BranchState>& out)
    {
        br.stack.pop_back();
        if (br.stack.empty()) {
            Frame done;
            done.kind = Frame::kRootDone;
            done.aux1 = 0;
            br.stack.push_back(done);
            if (forwarded) {
                step_branch(schema, br, c, out);
            } else {
                out.push_back(std::move(br));
            }
            return;
        }
        if (br.stack.back().kind == Frame::kOneOfSentinel) {
            // Defer popping kOneOfSentinel until all branches finish this byte so we can enforce count == 1!
            br.stack.back().aux0 = 1; // pending_finish
            br.stack.back().aux1 = forwarded ? 1 : 0;
            out.push_back(std::move(br));
            return;
        }
        if (forwarded) {
            step_branch(schema, br, c, out);
        } else {
            out.push_back(std::move(br));
        }
    }

    static void resolve_oneof_completions(
        const CompiledSchema& schema,
        uint8_t c,
        std::vector<BranchState>& branches)
    {
        for (int round = 0; round < 8; ++round) {
            bool any_pending = false;
            for (const auto& b : branches) {
                if (!b.stack.empty() && b.stack.back().kind == Frame::kOneOfSentinel && b.stack.back().aux0 == 1) {
                    any_pending = true;
                    break;
                }
            }
            if (!any_pending) break;

            struct Key {
                uint64_t h1, h2;
                uint32_t schema_id;
                bool operator==(const Key& o) const noexcept {
                    return h1 == o.h1 && h2 == o.h2 && schema_id == o.schema_id;
                }
            };
            auto key_of = [](const BranchState& b) -> Key {
                uint64_t h1 = kFnvOffset, h2 = 0x517cc1b727220a95ULL;
                for (size_t i = 0; i + 1 < b.stack.size(); ++i) b.stack[i].hash_into(h1, h2);
                return {h1, h2, b.stack.back().schema_id};
            };

            // Count distinct completed branch_idx per (parent_stack, schema_id)
            std::vector<std::pair<Key, uint64_t>> group_masks;
            std::vector<int> group_counts;
            for (const auto& b : branches) {
                if (b.stack.empty() || b.stack.back().kind != Frame::kOneOfSentinel || b.stack.back().aux0 != 1) continue;
                Key k = key_of(b);
                uint32_t br_idx = b.stack.back().count;
                size_t gi = group_masks.size();
                for (size_t i = 0; i < group_masks.size(); ++i) {
                    if (group_masks[i].first == k) { gi = i; break; }
                }
                if (gi == group_masks.size()) {
                    group_masks.push_back({k, 0ULL});
                    group_counts.push_back(0);
                }
                uint64_t bit = (br_idx < 64) ? (1ULL << br_idx) : 0ULL;
                if (bit == 0 || (group_masks[gi].second & bit) == 0) {
                    group_masks[gi].second |= bit;
                    group_counts[gi]++;
                }
            }

            std::vector<BranchState> next;
            next.reserve(branches.size());
            for (auto& b : branches) {
                if (b.stack.empty() || b.stack.back().kind != Frame::kOneOfSentinel || b.stack.back().aux0 != 1) {
                    next.push_back(std::move(b));
                    continue;
                }
                Key k = key_of(b);
                int cnt = 0;
                for (size_t i = 0; i < group_masks.size(); ++i) {
                    if (group_masks[i].first == k) { cnt = group_counts[i]; break; }
                }
                if (cnt == 1) {
                    bool fwd = (b.stack.back().aux1 != 0);
                    finish_top_value(schema, b, fwd, c, next);
                }
                // cnt > 1: ambiguous oneOf -> drop branch!
            }
            branches = std::move(next);
        }
    }

    // Advance one byte inside a general JSON string (used for kString and kObjKeyOpen).
    // Returns: 0 = invalid, 1 = continue in string, 2 = closing quote reached!
    // If `decoded_byte` is set and a complete decoded byte/codepoint was produced, writes to `decoded_out`.
    static int step_json_string_byte(
        uint8_t& sub, uint8_t& utf8_rem, uint32_t& hex_acc, uint8_t c,
        std::string* decoded_out = nullptr)
    {
        switch (sub) {
            case Frame::kStrStart:
                if (c != '"') return 0;
                sub = Frame::kStrBody;
                utf8_rem = 0;
                return 1;
            case Frame::kStrBody:
                if (utf8_rem > 0) {
                    if ((c & 0xC0) != 0x80) return 0;
                    --utf8_rem;
                    if (decoded_out) decoded_out->push_back(static_cast<char>(c));
                    return 1;
                }
                if (c == '"') return 2;
                if (c == '\\') { sub = Frame::kStrEscape; return 1; }
                if (c < 0x20) return 0;
                if (c < 0x80) {
                    if (decoded_out) decoded_out->push_back(static_cast<char>(c));
                    return 1;
                }
                // Validate UTF-8 lead byte
                if (c >= 0xC2 && c < 0xE0) { utf8_rem = 1; }
                else if (c >= 0xE0 && c < 0xF0) { utf8_rem = 2; }
                else if (c >= 0xF0 && c < 0xF5) { utf8_rem = 3; }
                else return 0;
                if (decoded_out) decoded_out->push_back(static_cast<char>(c));
                return 1;
            case Frame::kStrEscape:
                switch (c) {
                    case '"':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('"');  return 1;
                    case '\\': sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\\'); return 1;
                    case '/':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('/');  return 1;
                    case 'b':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\b'); return 1;
                    case 'f':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\f'); return 1;
                    case 'n':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\n'); return 1;
                    case 'r':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\r'); return 1;
                    case 't':  sub = Frame::kStrBody; if (decoded_out) decoded_out->push_back('\t'); return 1;
                    case 'u':  sub = Frame::kStrHex0; hex_acc = 0; return 1;
                    default: return 0;
                }
            case Frame::kStrHex0:
            case Frame::kStrHex1:
            case Frame::kStrHex2:
            case Frame::kStrHex3:
                if (!detail::is_hex_digit(c)) return 0;
                hex_acc = (hex_acc << 4) | detail::hex_val(c);
                if (sub == Frame::kStrHex3) {
                    sub = Frame::kStrBody;
                    if (decoded_out) detail::append_utf8_cp(*decoded_out, hex_acc);
                } else {
                    ++sub;
                }
                return 1;
            default:
                return 0;
        }
    }

    static void dispatch_value_start(
        const CompiledSchema& schema,
        const BranchState& br,
        uint32_t schema_id,
        uint8_t c,
        std::vector<BranchState>& out,
        int expand_depth = 0)
    {
        if (expand_depth > 16 || br.stack.size() >= kMaxDepth) return;
        const SchemaNode& node = schema.node(schema_id);
        switch (node.kind) {
            case SchemaNode::kAny: {
                uint32_t target = CompiledSchema::kAnyId;
                if (c == '{')      target = CompiledSchema::kAnyObjId;
                else if (c == '[') target = CompiledSchema::kAnyArrId;
                else if (c == '"') target = CompiledSchema::kStrId;
                else if (c == 't' || c == 'f') target = CompiledSchema::kBoolId;
                else if (c == 'n') target = CompiledSchema::kNullId;
                else if (c == '-' || (c >= '0' && c <= '9')) target = CompiledSchema::kNumId;
                else return;
                dispatch_value_start(schema, br, target, c, out, expand_depth + 1);
                return;
            }
            case SchemaNode::kAnyOf: {
                for (uint32_t bid : node.branches) {
                    dispatch_value_start(schema, br, bid, c, out, expand_depth + 1);
                    if (out.size() >= kMaxBranches * 2) break;
                }
                return;
            }
            case SchemaNode::kOneOf: {
                for (uint32_t j = 0; j < node.branches.size(); ++j) {
                    BranchState nb = br;
                    Frame sent;
                    sent.kind = Frame::kOneOfSentinel;
                    sent.schema_id = schema_id;
                    sent.count = j;
                    nb.stack.push_back(sent);
                    dispatch_value_start(schema, nb, node.branches[j], c, out, expand_depth + 1);
                    if (out.size() >= kMaxBranches * 2) break;
                }
                return;
            }
            case SchemaNode::kNull: {
                if (c != 'n') return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kNull;
                f.pos = 1;
                nb.stack.push_back(f);
                out.push_back(std::move(nb));
                return;
            }
            case SchemaNode::kBool: {
                if (c != 't' && c != 'f') return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kBool;
                f.aux0 = (c == 't') ? 1 : 0;
                f.pos = 1;
                nb.stack.push_back(f);
                out.push_back(std::move(nb));
                return;
            }
            case SchemaNode::kInteger: {
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kInteger;
                f.sub = Frame::kNumStart;
                nb.stack.push_back(f);
                step_branch(schema, nb, c, out);
                return;
            }
            case SchemaNode::kNumber: {
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kNumber;
                f.sub = Frame::kNumStart;
                nb.stack.push_back(f);
                step_branch(schema, nb, c, out);
                return;
            }
            case SchemaNode::kString: {
                if (c != '"') return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kString;
                f.sub = Frame::kStrBody;
                nb.stack.push_back(f);
                out.push_back(std::move(nb));
                return;
            }
            case SchemaNode::kObject: {
                if (c != '{') return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kObject;
                f.sub = Frame::kObjFirstOrClose;
                f.schema_id = schema_id;
                nb.stack.push_back(f);
                out.push_back(std::move(nb));
                return;
            }
            case SchemaNode::kArray: {
                if (c != '[') return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kArray;
                f.sub = Frame::kArrFirstOrClose;
                f.schema_id = schema_id;
                nb.stack.push_back(f);
                out.push_back(std::move(nb));
                return;
            }
            case SchemaNode::kEnum: {
                if (node.literals.empty()) return;
                BranchState nb = br;
                Frame f;
                f.kind = Frame::kEnum;
                f.schema_id = schema_id;
                f.lo = 0;
                f.hi = static_cast<uint16_t>(std::min<size_t>(node.literals.size(), 65535));
                f.pos = 0;
                nb.stack.push_back(f);
                step_branch(schema, nb, c, out);
                return;
            }
        }
    }

    static void step_branch(
        const CompiledSchema& schema,
        const BranchState& br_in,
        uint8_t c,
        std::vector<BranchState>& out)
    {
        if (br_in.stack.empty()) return;
        // Reject impossible delimiters before copying the object's field masks.
        const auto& top = br_in.stack.back();
        if (top.kind == Frame::kObject && !detail::is_json_ws(c)) {
            if (top.sub == Frame::kObjAfterKey && c != ':') return;
            if (top.sub == Frame::kObjAfterValue && c != ',' && c != '}') return;
            if (top.sub == Frame::kObjAfterComma && c != '"') return;
            if (top.sub == Frame::kObjFirstOrClose && c != '"' && c != '}') return;
        }
        BranchState br = br_in;
        Frame& f = br.stack.back();

        switch (f.kind) {
            case Frame::kValueStart: {
                if (detail::is_json_ws(c)) {
                    out.push_back(std::move(br));
                    return;
                }
                uint32_t sid = f.schema_id;
                br.stack.pop_back();
                dispatch_value_start(schema, br, sid, c, out);
                return;
            }
            case Frame::kRootDone: {
                if (detail::is_json_ws(c)) {
                    out.push_back(std::move(br));
                }
                return;
            }
            case Frame::kNull: {
                static constexpr const char kLit[] = "null";
                if (f.pos < 4 && static_cast<char>(c) == kLit[f.pos]) {
                    ++f.pos;
                    if (f.pos == 4) finish_top_value(schema, br, false, c, out);
                    else out.push_back(std::move(br));
                }
                return;
            }
            case Frame::kBool: {
                const char* lit = f.aux0 ? "true" : "false";
                const uint16_t len = f.aux0 ? 4 : 5;
                if (f.pos < len && static_cast<char>(c) == lit[f.pos]) {
                    ++f.pos;
                    if (f.pos == len) finish_top_value(schema, br, false, c, out);
                    else out.push_back(std::move(br));
                }
                return;
            }
            case Frame::kInteger: {
                switch (f.sub) {
                    case Frame::kNumStart:
                        if (c == '-') { f.sub = Frame::kNumAfterMinus; out.push_back(std::move(br)); }
                        else if (c == '0') { f.sub = Frame::kNumZero; out.push_back(std::move(br)); }
                        else if (c >= '1' && c <= '9') { f.sub = Frame::kNumIntDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumAfterMinus:
                        if (c == '0') { f.sub = Frame::kNumZero; out.push_back(std::move(br)); }
                        else if (c >= '1' && c <= '9') { f.sub = Frame::kNumIntDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumZero:
                        if (c >= '0' && c <= '9') return; // leading zero disallowed
                        finish_top_value(schema, br, true, c, out);
                        return;
                    case Frame::kNumIntDigits:
                        if (c >= '0' && c <= '9') { out.push_back(std::move(br)); return; }
                        finish_top_value(schema, br, true, c, out);
                        return;
                    default:
                        return;
                }
            }
            case Frame::kNumber: {
                switch (f.sub) {
                    case Frame::kNumStart:
                        if (c == '-') { f.sub = Frame::kNumAfterMinus; out.push_back(std::move(br)); }
                        else if (c == '0') { f.sub = Frame::kNumZero; out.push_back(std::move(br)); }
                        else if (c >= '1' && c <= '9') { f.sub = Frame::kNumIntDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumAfterMinus:
                        if (c == '0') { f.sub = Frame::kNumZero; out.push_back(std::move(br)); }
                        else if (c >= '1' && c <= '9') { f.sub = Frame::kNumIntDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumZero:
                        if (c == '.') { f.sub = Frame::kNumDot; out.push_back(std::move(br)); }
                        else if (c == 'e' || c == 'E') { f.sub = Frame::kNumExp; out.push_back(std::move(br)); }
                        else if (c >= '0' && c <= '9') return;
                        else finish_top_value(schema, br, true, c, out);
                        return;
                    case Frame::kNumIntDigits:
                        if (c >= '0' && c <= '9') { out.push_back(std::move(br)); }
                        else if (c == '.') { f.sub = Frame::kNumDot; out.push_back(std::move(br)); }
                        else if (c == 'e' || c == 'E') { f.sub = Frame::kNumExp; out.push_back(std::move(br)); }
                        else finish_top_value(schema, br, true, c, out);
                        return;
                    case Frame::kNumDot:
                        if (c >= '0' && c <= '9') { f.sub = Frame::kNumFracDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumFracDigits:
                        if (c >= '0' && c <= '9') { out.push_back(std::move(br)); }
                        else if (c == 'e' || c == 'E') { f.sub = Frame::kNumExp; out.push_back(std::move(br)); }
                        else finish_top_value(schema, br, true, c, out);
                        return;
                    case Frame::kNumExp:
                        if (c == '+' || c == '-') { f.sub = Frame::kNumExpSign; out.push_back(std::move(br)); }
                        else if (c >= '0' && c <= '9') { f.sub = Frame::kNumExpDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumExpSign:
                        if (c >= '0' && c <= '9') { f.sub = Frame::kNumExpDigits; out.push_back(std::move(br)); }
                        return;
                    case Frame::kNumExpDigits:
                        if (c >= '0' && c <= '9') { out.push_back(std::move(br)); }
                        else finish_top_value(schema, br, true, c, out);
                        return;
                    default:
                        return;
                }
            }
            case Frame::kString: {
                int r = step_json_string_byte(f.sub, f.aux0, f.count, c);
                if (r == 1) out.push_back(std::move(br));
                else if (r == 2) finish_top_value(schema, br, false, c, out);
                return;
            }
            case Frame::kEnum: {
                const auto& lits = schema.node(f.schema_id).literals;
                // Option 1: continue matching a longer literal in [lo, hi)
                uint16_t nlo = f.lo, nhi = f.hi;
                while (nlo < nhi && (lits[nlo].size() <= f.pos || static_cast<uint8_t>(lits[nlo][f.pos]) < c)) ++nlo;
                uint16_t nend = nlo;
                while (nend < nhi && lits[nend].size() > f.pos && static_cast<uint8_t>(lits[nend][f.pos]) == c) ++nend;

                // Option 2: if lits[f.lo] already ended at f.pos, we can finish and forward delimiter c!
                const bool can_end_now = (f.lo < f.hi && lits[f.lo].size() == f.pos);
                if (nlo < nend) {
                    BranchState cont = br;
                    Frame& cf = cont.stack.back();
                    cf.lo = nlo;
                    cf.hi = nend;
                    cf.pos = static_cast<uint16_t>(f.pos + 1);
                    // If single exact string/boolean/null literal completed with no longer prefix, close immediately!
                    if (nlo + 1 == nend && lits[nlo].size() == cf.pos &&
                        !lits[nlo].empty() && (lits[nlo].back() == '"' || lits[nlo].back() == '}' ||
                                               lits[nlo].back() == ']' || lits[nlo] == "true" ||
                                               lits[nlo] == "false" || lits[nlo] == "null")) {
                        finish_top_value(schema, cont, false, c, out);
                    } else {
                        out.push_back(std::move(cont));
                    }
                }
                if (can_end_now) {
                    finish_top_value(schema, br, true, c, out);
                }
                return;
            }
            case Frame::kObject: {
                const SchemaNode& on = schema.node(f.schema_id);
                switch (f.sub) {
                    case Frame::kObjFirstOrClose:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == '}') {
                            if (f.complete(on)) {
                                finish_top_value(schema, br, false, c, out);
                            }
                            return;
                        }
                        if (c == '"') {
                            if (!on.allow_additional) {
                                // Must have at least one unseen declared property
                                bool has_unseen = false;
                                for (const auto& p : on.props) {
                                    if (!f.seen(p.bit_index)) {
                                        has_unseen = true;
                                        break;
                                    }
                                }
                                if (!has_unseen) return;
                                f.sub = Frame::kObjKeyClosed;
                                f.lo = 0;
                                f.hi = static_cast<uint32_t>(on.props.size());
                                f.pos = 1; // '"' matched escaped_key[0]
                            } else {
                                f.sub = Frame::kObjKeyOpen;
                                f.aux0 = Frame::kStrBody; // string substate
                                f.aux1 = 0;               // utf8_rem
                                f.count = 0;              // hex_acc
                                f.lo = 0;
                                f.hi = static_cast<uint32_t>(on.props.size());
                                f.pos = 0;                // decoded key byte offset
                            }
                            f.cur_prop = -1;
                            out.push_back(std::move(br));
                        }
                        return;
                    case Frame::kObjAfterComma:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == '"') {
                            if (!on.allow_additional) {
                                f.sub = Frame::kObjKeyClosed;
                                f.lo = 0;
                                f.hi = static_cast<uint32_t>(on.props.size());
                                f.pos = 1;
                            } else {
                                f.sub = Frame::kObjKeyOpen;
                                f.aux0 = Frame::kStrBody;
                                f.aux1 = 0;
                                f.count = 0;
                                f.lo = 0;
                                f.hi = static_cast<uint32_t>(on.props.size());
                                f.pos = 0;
                            }
                            f.cur_prop = -1;
                            out.push_back(std::move(br));
                        }
                        return;
                    case Frame::kObjKeyClosed: {
                        // Narrow sorted escaped_key range [lo, hi) at byte `pos`, keeping only unseen props
                        uint32_t nlo = f.lo, nhi = f.hi;
                        while (nlo < nhi &&
                               (on.props[nlo].escaped_key.size() <= f.pos ||
                                static_cast<uint8_t>(on.props[nlo].escaped_key[f.pos]) < c)) {
                            ++nlo;
                        }
                        uint32_t nend = nlo;
                        bool any_unseen = false;
                        while (nend < nhi &&
                               on.props[nend].escaped_key.size() > f.pos &&
                               static_cast<uint8_t>(on.props[nend].escaped_key[f.pos]) == c) {
                            const auto& p = on.props[nend];
                            if (!f.seen(p.bit_index)) {
                                any_unseen = true;
                            }
                            ++nend;
                        }
                        if (!any_unseen || nlo >= nend) return;
                        f.lo = nlo;
                        f.hi = nend;
                        ++f.pos;
                        if (on.props[nlo].escaped_key.size() == f.pos) {
                            // Exact complete key matched (closing '"' consumed)!
                            const auto& p = on.props[nlo];
                            if (!f.mark(p.bit_index)) return;
                            f.cur_prop = static_cast<int32_t>(nlo);
                            f.sub = Frame::kObjAfterKey;
                            f.lo = 0; f.hi = 0; f.pos = 0;
                        }
                        out.push_back(std::move(br));
                        return;
                    }
                    case Frame::kObjKeyOpen: {
                        std::string dec;
                        const auto prev = f.aux0;
                        int r = step_json_string_byte(f.aux0, f.aux1, f.count, c, &dec);
                        if (r == 0) return;
                        // Characters such as emoji take two escapes. Until the second one ends,
                        // cur_prop holds the ten bits of the first, otherwise -1.
                        if (f.cur_prop >= 0) {
                            if ((prev == Frame::kStrBody && c != '\\') ||
                                (prev == Frame::kStrEscape && c != 'u')) {
                                f.lo = f.hi;
                            } else if (prev == Frame::kStrHex3) {
                                if (f.count < 0xdc00 || f.count > 0xdfff) f.lo = f.hi;
                                dec.clear();
                                detail::append_utf8_cp(dec, 0x10000 + (f.cur_prop << 10) + (f.count & 1023));
                                f.cur_prop = -1;
                            }
                        } else if (prev == Frame::kStrHex3 && f.count >= 0xd800 && f.count <= 0xdbff) {
                            f.cur_prop = static_cast<int32_t>(f.count - 0xd800);
                            dec.clear();
                        }
                        for (unsigned char dc : dec) {
                            if (f.lo < f.hi) {
                                uint32_t nlo = f.lo, nhi = f.hi;
                                while (nlo < nhi &&
                                       (on.props[nlo].name.size() <= f.pos ||
                                        static_cast<uint8_t>(on.props[nlo].name[f.pos]) < dc)) {
                                    ++nlo;
                                }
                                uint32_t nend = nlo;
                                while (nend < nhi &&
                                       on.props[nend].name.size() > f.pos &&
                                       static_cast<uint8_t>(on.props[nend].name[f.pos]) == dc) {
                                    ++nend;
                                }
                                f.lo = nlo;
                                f.hi = nend;
                            }
                            ++f.pos;
                        }
                        if (r == 2) {
                            // Closing '"' of open key
                            f.cur_prop = -1;
                            if (f.lo < f.hi && on.props[f.lo].name.size() == f.pos) {
                                if (!f.mark(on.props[f.lo].bit_index)) return;
                                f.cur_prop = static_cast<int32_t>(f.lo);
                            }
                            f.sub = Frame::kObjAfterKey;
                            f.aux0 = 0; f.aux1 = 0; f.count = 0; f.lo = 0; f.hi = 0; f.pos = 0;
                        }
                        out.push_back(std::move(br));
                        return;
                    }
                    case Frame::kObjAfterKey:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == ':') {
                            f.sub = Frame::kObjAfterColon;
                            out.push_back(std::move(br));
                        }
                        return;
                    case Frame::kObjAfterColon: {
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        uint32_t val_sid = (f.cur_prop >= 0 && static_cast<size_t>(f.cur_prop) < on.props.size())
                            ? on.props[f.cur_prop].schema_id
                            : on.additional_schema_id;
                        f.sub = Frame::kObjAfterValue;
                        f.cur_prop = -1;
                        dispatch_value_start(schema, br, val_sid, c, out);
                        return;
                    }
                    case Frame::kObjAfterValue:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == '}') {
                            if (f.complete(on)) {
                                finish_top_value(schema, br, false, c, out);
                            }
                            return;
                        }
                        if (c == ',') {
                            if (!on.allow_additional) {
                                bool has_unseen = false;
                                for (const auto& p : on.props) {
                                    if (!f.seen(p.bit_index)) {
                                        has_unseen = true;
                                        break;
                                    }
                                }
                                if (!has_unseen) return;
                            }
                            f.sub = Frame::kObjAfterComma;
                            out.push_back(std::move(br));
                        }
                        return;
                    default:
                        return;
                }
            }
            case Frame::kArray: {
                const SchemaNode& an = schema.node(f.schema_id);
                switch (f.sub) {
                    case Frame::kArrFirstOrClose:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == ']') {
                            if (f.count >= an.min_items) finish_top_value(schema, br, false, c, out);
                            return;
                        }
                        if (f.count < an.max_items) {
                            ++f.count;
                            f.sub = Frame::kArrAfterItem;
                            dispatch_value_start(schema, br, an.items_schema_id, c, out);
                        }
                        return;
                    case Frame::kArrAfterItem:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        if (c == ']') {
                            if (f.count >= an.min_items) finish_top_value(schema, br, false, c, out);
                            return;
                        }
                        if (c == ',' && f.count < an.max_items) {
                            f.sub = Frame::kArrAfterComma;
                            out.push_back(std::move(br));
                        }
                        return;
                    case Frame::kArrAfterComma:
                        if (detail::is_json_ws(c)) { out.push_back(std::move(br)); return; }
                        ++f.count;
                        f.sub = Frame::kArrAfterItem;
                        dispatch_value_start(schema, br, an.items_schema_id, c, out);
                        return;
                    default:
                        return;
                }
            }
            case Frame::kOneOfSentinel:
                return;
        }
    }

    bool in_think_ = false;
    std::string think_tail_;
    std::vector<BranchState> branches_;
};

// ============================================================================
// Vocabulary Index for Fast Token-Level Bitmask Generation
// ============================================================================
struct TokenVocabIndex {
    size_t vocab_size   = 0;
    size_t bitset_words = 0;
    std::vector<std::string> token_bytes;
    std::vector<int32_t>     eos_ids;
    std::vector<uint32_t>    tokens_by_first_byte[256];
    std::vector<uint64_t>    plain_str_safe_mask;
    std::vector<uint32_t>    non_plain_str_tokens;
    std::vector<uint64_t>    thinking_mask;

    static bool check_plain_str_safe(const std::string& s) noexcept {
        if (s.empty()) return false;
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            uint8_t c = static_cast<uint8_t>(s[i]);
            if (c < 0x20 || c == '"' || c == '\\') return false;
            if (c < 0x80) { ++i; continue; }
            size_t len = (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
            if (len == 0 || i + len > n) return false;
            for (size_t k = 1; k < len; ++k) {
                if ((static_cast<uint8_t>(s[i + k]) & 0xC0) != 0x80) return false;
            }
            i += len;
        }
        return true;
    }

    // Build index from any tokenizer callback: `get_bytes(token_id) -> string`
    // (Return "" for non-text special tokens, "</think>" for think-close token, decoded bytes for normal tokens.)
    template <typename GetBytesFn, typename IsEosFn>
    void build(size_t v_size, GetBytesFn&& get_bytes, IsEosFn&& is_eos) {
        vocab_size = v_size;
        bitset_words = (v_size + 63) / 64;
        token_bytes.assign(v_size, {});
        eos_ids.clear();
        for (auto& bucket : tokens_by_first_byte) bucket.clear();
        plain_str_safe_mask.assign(bitset_words, 0ULL);
        non_plain_str_tokens.clear();
        thinking_mask.assign(bitset_words, 0ULL);

        for (size_t id = 0; id < v_size; ++id) {
            const int32_t tid = static_cast<int32_t>(id);
            if (is_eos(tid)) {
                eos_ids.push_back(tid);
                continue;
            }
            // During thinking-mode passthrough, allow all non-EOS tokens freely
            thinking_mask[id >> 6] |= (1ULL << (id & 63));

            std::string b = get_bytes(tid);
            if (b.empty()) continue;
            uint8_t fb = static_cast<uint8_t>(b[0]);
            tokens_by_first_byte[fb].push_back(static_cast<uint32_t>(id));
            if (check_plain_str_safe(b)) {
                plain_str_safe_mask[id >> 6] |= (1ULL << (id & 63));
            } else {
                non_plain_str_tokens.push_back(static_cast<uint32_t>(id));
            }
            token_bytes[id] = std::move(b);
        }
    }
};

// ============================================================================
// 256-Slot Thread-Safe FNV-1a Bitmask LRU Cache
// Key: (schema_id, state_hash, state_hash2) -> std::vector<uint64_t>[(V+63)/64]
// ============================================================================
struct BitmaskCacheKey {
    uint64_t schema_id   = 0;
    uint64_t state_hash  = 0;
    uint64_t state_hash2 = 0;

    bool operator==(const BitmaskCacheKey& o) const noexcept {
        return schema_id == o.schema_id && state_hash == o.state_hash && state_hash2 == o.state_hash2;
    }
};

struct BitmaskCacheKeyHash {
    size_t operator()(const BitmaskCacheKey& k) const noexcept {
        uint64_t h = fnv1a_u64(fnv1a_u64(fnv1a_u64(kFnvOffset, k.schema_id), k.state_hash), k.state_hash2);
        return static_cast<size_t>(h);
    }
};

class BitmaskLruCache {
public:
    static constexpr size_t kCapacity = 256;

    explicit BitmaskLruCache(size_t capacity = kCapacity) : cap_(capacity > 0 ? capacity : kCapacity) {}

    bool get(const BitmaskCacheKey& key, std::shared_ptr<const std::vector<uint64_t>>& out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out = it->second->second;
        ++hits_;
        return true;
    }

    void put(const BitmaskCacheKey& key, std::shared_ptr<const std::vector<uint64_t>> bits) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = std::move(bits);
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        if (lru_.size() >= cap_) {
            const auto& victim = lru_.back();
            map_.erase(victim.first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, std::move(bits));
        map_[key] = lru_.begin();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        lru_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }
    size_t capacity() const noexcept { return cap_; }
    uint64_t hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return hits_;
    }
    uint64_t misses() const {
        std::lock_guard<std::mutex> lk(mu_);
        return misses_;
    }

private:
    using Entry = std::pair<BitmaskCacheKey, std::shared_ptr<const std::vector<uint64_t>>>;
    size_t cap_;
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<BitmaskCacheKey, std::list<Entry>::iterator, BitmaskCacheKeyHash> map_;
    uint64_t hits_   = 0;
    uint64_t misses_ = 0;
};

// ============================================================================
// High-Level Constrained Decoding Session (Stateful per Request)
// ============================================================================
class JsonFsmSession {
public:
    JsonFsmSession(
        std::shared_ptr<const CompiledSchema> schema,
        const TokenVocabIndex& vocab,
        BitmaskLruCache& cache,
        bool start_in_think = false)
        : schema_(std::move(schema))
        , vocab_(vocab)
        , cache_(cache)
        , state_(FsmState::initial(*schema_, start_in_think)) {}

    bool in_thinking() const noexcept { return state_.in_thinking(); }
    bool is_dead()     const noexcept { return state_.is_dead(); }
    bool is_accepting() const { return state_.is_accepting(*schema_); }

    // Advance FSM by one generated token ID
    void advance_token(int32_t token_id) {
        if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.token_bytes.size()) return;
        const std::string& bytes = vocab_.token_bytes[static_cast<size_t>(token_id)];
        if (bytes.empty()) return;
        state_ = state_.advance_bytes(*schema_, bytes.data(), bytes.size());
    }

    // Advance FSM by raw bytes (useful for direct byte-level testing)
    void advance_bytes(const std::string& bytes) {
        state_ = state_.advance_bytes(*schema_, bytes.data(), bytes.size());
    }

    // Compute (or fetch from 256-slot FNV-1a LRU) allowed token bitmask for current state
    std::shared_ptr<const std::vector<uint64_t>> allowed_bitmask() {
        const auto [h1, h2] = state_.state_hash();
        const BitmaskCacheKey key{schema_->schema_id(), h1, h2};

        std::shared_ptr<const std::vector<uint64_t>> cached;
        auto filtered = [&](std::shared_ptr<const std::vector<uint64_t>> raw) {
            if (!state_.whitespace.length) return raw;
            auto copy = std::make_shared<std::vector<uint64_t>>(*raw);
            state_.whitespace.filter(*copy, vocab_.token_bytes);
            return std::shared_ptr<const std::vector<uint64_t>>(copy);
        };
        if (cache_.get(key, cached)) return filtered(cached);

        auto bits = std::make_shared<std::vector<uint64_t>>(vocab_.bitset_words, 0ULL);
        if (state_.in_thinking()) {
            *bits = vocab_.thinking_mask;
        } else if (!state_.is_dead()) {
            if (state_.is_plain_str_body_fast_state()) {
                // O(V/64) word-copy for all plain unescaped string tokens, then check only non-plain tokens!
                *bits = vocab_.plain_str_safe_mask;
                for (uint32_t tid : vocab_.non_plain_str_tokens) {
                    const std::string& tb = vocab_.token_bytes[tid];
                    if (!state_.advance_bytes(*schema_, tb.data(), tb.size()).is_dead()) {
                        (*bits)[tid >> 6] |= (1ULL << (tid & 63));
                    }
                }
            } else {
                FsmState start = state_;
                if (start.whitespace.length) start.whitespace.restart();
                // First-byte pruning: test each byte 0..255 once, then only walk surviving buckets!
                for (int b = 0; b < 256; ++b) {
                    const auto& bucket = vocab_.tokens_by_first_byte[b];
                    if (bucket.empty()) continue;
                    FsmState s1 = start.advance_byte(*schema_, static_cast<uint8_t>(b));
                    if (s1.is_dead()) continue;
                    for (uint32_t tid : bucket) {
                        const std::string& tb = vocab_.token_bytes[tid];
                        if (tb.size() == 1 ||
                            !s1.advance_bytes(*schema_, tb.data() + 1, tb.size() - 1).is_dead()) {
                            (*bits)[tid >> 6] |= (1ULL << (tid & 63));
                        }
                    }
                }
            }

            // EOS is allowed IF AND ONLY IF the current state is an accepting state!
            if (state_.is_accepting(*schema_)) {
                for (int32_t eos : vocab_.eos_ids) {
                    if (eos >= 0 && static_cast<size_t>(eos) < vocab_.vocab_size) {
                        (*bits)[static_cast<size_t>(eos) >> 6] |= (1ULL << (eos & 63));
                    }
                }
            }
        }

        cache_.put(key, bits);
        return filtered(bits);
    }

    // Fill caller's flat uint64_t bitset buffer (sized `(vocab_size + 63) / 64`) for C API callback!
    // Returns 1 if mask populated, 0 if unconstrained.
    int fill_logit_mask(int32_t last_token, size_t target_vocab_size, uint64_t* out_allowed_bits) {
        if (last_token >= 0) {
            advance_token(last_token);
        }
        auto bits = allowed_bitmask();
        const size_t dst_words = (target_vocab_size + 63) / 64;
        const size_t copy_words = std::min(dst_words, bits->size());
        if (copy_words > 0) {
            std::memcpy(out_allowed_bits, bits->data(), copy_words * sizeof(uint64_t));
        }
        for (size_t w = copy_words; w < dst_words; ++w) {
            out_allowed_bits[w] = 0ULL;
        }
        // Clear any out-of-range trailing bits in the last word
        const size_t rem = target_vocab_size & 63;
        if (rem != 0 && dst_words > 0) {
            out_allowed_bits[dst_words - 1] &= ((1ULL << rem) - 1ULL);
        }
        return 1;
    }

    // Static helper matching `glm54_logit_mask_cb_t` signature
    static int capi_mask_cb(int32_t last_token, size_t vocab_size, uint64_t* out_allowed_bits, void* ctx) {
        auto* self = static_cast<JsonFsmSession*>(ctx);
        return self ? self->fill_logit_mask(last_token, vocab_size, out_allowed_bits) : 0;
    }

    // Convenience full-string validator (checks complete UTF-8 JSON document against schema)
    static bool validate_json(const CompiledSchema& schema, const std::string& json_text) {
        FsmState st = FsmState::initial(schema, false);
        st = st.advance_bytes(schema, json_text.data(), json_text.size());
        return !st.is_dead() && st.is_accepting(schema);
    }

private:
    std::shared_ptr<const CompiledSchema> schema_;
    const TokenVocabIndex& vocab_;
    BitmaskLruCache& cache_;
    FsmState state_;
};

} // namespace glm54::json_fsm
