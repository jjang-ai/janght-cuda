#pragma once
// ============================================================================
// hy41_json_fsm.h — Self-Contained Header-Only C++17 Compiled JSON Schema FSM
//                   + 256-Slot FNV-1a Token Bitmask LRU Cache
//                   + Thinking-Mode Passthrough (</think> / </think:opensource>)
//
// Zero external dependencies. Zero overhead when unused.
//
// Supported JSON Schema constructs:
//  - type: object, array, string, integer, number, boolean, null, and type arrays
//  - properties, required (64-bit required_mask / seen_mask),
//    additionalProperties (false, true, or subschema)
//  - enum (exact string / scalar literals), const
//  - items, minItems, maxItems
//  - anyOf, oneOf
//  - $defs / definitions + local $ref (#/$defs/... or #/definitions/...)
//  - Plain json_object mode (any valid JSON object)
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hy41::json_fsm {

// ============================================================================
// FNV-1a 64-bit Hashing Utilities
// ============================================================================
inline constexpr uint64_t kFnvOffsetBasis  = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime        = 1099511628211ULL;
inline constexpr uint64_t kFnvOffsetBasis2 = 0x84222325CBF29CE4ULL;
inline constexpr uint64_t kFnvPrime2       = 0x00000100000001B3ULL;

inline uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t h = kFnvOffsetBasis) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t fnv1a_u64(uint64_t v, uint64_t h = kFnvOffsetBasis) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v & 0xFFULL);
        h *= kFnvPrime;
        v >>= 8;
    }
    return h;
}

inline uint64_t fnv1a_u64_alt(uint64_t v, uint64_t h = kFnvOffsetBasis2) noexcept {
    h ^= (v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    h *= kFnvPrime2;
    return h ^ (h >> 33);
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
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

// ============================================================================
// Minimal RFC 8259 JSON DOM Parser (Order-Preserving Object Keys)
// ============================================================================
struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val; // string value OR raw numeric lexeme for Int/Double
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_bool()   const noexcept { return type == Type::Bool; }
    bool is_int()    const noexcept { return type == Type::Int; }
    bool is_double() const noexcept { return type == Type::Double; }
    bool is_number() const noexcept { return type == Type::Int || type == Type::Double; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    const JsonValue* find(const std::string& key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string to_json_literal() const {
        switch (type) {
            case Type::Null:   return "null";
            case Type::Bool:   return bool_val ? "true" : "false";
            case Type::Int:    return !str_val.empty() ? str_val : std::to_string(int_val);
            case Type::Double: {
                if (!str_val.empty()) return str_val;
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", double_val);
                return buf;
            }
            case Type::String: return "\"" + json_escape_str(str_val) + "\"";
            case Type::Array: {
                std::string s = "[";
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i > 0) s.push_back(',');
                    s += arr_val[i].to_json_literal();
                }
                s.push_back(']');
                return s;
            }
            case Type::Object: {
                std::string s = "{";
                for (size_t i = 0; i < obj_val.size(); ++i) {
                    if (i > 0) s.push_back(',');
                    s += "\"" + json_escape_str(obj_val[i].first) + "\":" + obj_val[i].second.to_json_literal();
                }
                s.push_back('}');
                return s;
            }
        }
        return "null";
    }
};

namespace detail {

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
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

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string* err) {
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
    const std::string& s_;
    size_t pos_ = 0;
    std::string err_;

    void skip_ws() noexcept {
        while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s_[pos_ + k];
            v <<= 4;
            if      (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else return false;
        }
        pos_ += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err_ = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) { err_ = "unescaped control char"; return false; }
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
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err_ = "bad \\u escape"; return false; }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            size_t saved = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                pos_ = saved;
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: err_ = "unknown escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err_ = "unterminated string";
        return false;
    }

    bool parse_number(JsonValue& out) {
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) { err_ = "bad number"; return false; }
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            err_ = "bad number";
            return false;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') { err_ = "bad fraction"; return false; }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') { err_ = "bad exponent"; return false; }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string lex = s_.substr(start, pos_ - start);
        out.str_val = lex;
        if (is_float) {
            out.type = JsonValue::Type::Double;
            out.double_val = std::strtod(lex.c_str(), nullptr);
        } else {
            out.type = JsonValue::Type::Int;
            out.int_val = std::strtoll(lex.c_str(), nullptr, 10);
            out.double_val = static_cast<double>(out.int_val);
        }
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > 128) { err_ = "JSON nesting too deep"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err_ = "unexpected EOF"; return false; }
        char c = s_[pos_];
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            out.type = JsonValue::Type::Object;
            out.obj_val.clear();
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err_ = "expected ':'"; return false; }
                ++pos_;
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj_val.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                err_ = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            out.type = JsonValue::Type::Array;
            out.arr_val.clear();
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr_val.push_back(std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                err_ = "expected ',' or ']'";
                return false;
            }
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; out.type = JsonValue::Type::Bool; out.bool_val = true; return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; out.type = JsonValue::Type::Bool; out.bool_val = false; return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; out.type = JsonValue::Type::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        err_ = "unexpected token";
        return false;
    }
};

} // namespace detail

inline bool parse_json(const std::string& src, JsonValue& out, std::string* err = nullptr) {
    detail::JsonParser p(src);
    return p.parse(out, err);
}

// ============================================================================
// Compiled Schema IR
// ============================================================================
enum class NodeKind : uint8_t {
    Any = 0,
    Null,
    Boolean,
    String,
    Integer,
    Number,
    LiteralSet,
    Array,
    Object,
    Union,
};

struct CompactEdge {
    uint8_t  byte = 0;
    uint32_t next = 0;
};

struct KeyTrieNode {
    int32_t  prop_idx     = -1; // >= 0 if a declared property ends here
    uint64_t subtree_mask = 0;  // bit p set iff property p (<64) is reachable in subtree
    bool     has_over64   = false;
    uint32_t edge_begin   = 0;
    uint16_t edge_count   = 0;
};

struct LitTrieNode {
    bool     is_terminal = false;
    uint32_t edge_begin  = 0;
    uint16_t edge_count  = 0;
};

struct ObjectPropSpec {
    std::string name;
    std::string escaped_key; // inner JSON-escaped string bytes (without enclosing quotes)
    uint32_t    value_node = 0;
};

struct SchemaNode {
    NodeKind kind = NodeKind::Any;

    // For Array
    uint32_t items_node = 0;
    uint64_t min_items  = 0;
    uint64_t max_items  = UINT64_MAX;
    uint64_t counted_items() const noexcept { return max_items != UINT64_MAX ? max_items : min_items; } // more need not be told apart

    // For Object
    std::vector<ObjectPropSpec> properties;
    uint64_t required_mask = 0;
    uint64_t all_props_mask = 0;
    bool     additional_props_allowed = true;
    uint32_t additional_props_node = 0;
    std::vector<KeyTrieNode> key_trie;
    std::vector<CompactEdge> key_edges;

    // For LiteralSet (enum / const / boolean / null)
    std::vector<LitTrieNode> lit_trie;
    std::vector<CompactEdge> lit_edges;

    // For Union (anyOf / oneOf / type arrays)
    std::vector<uint32_t> branches;
};

class CompiledSchema {
public:
    std::vector<SchemaNode> nodes;
    uint32_t root_node       = 0;
    uint32_t any_node        = 0;
    uint32_t any_object_node = 0;
    uint32_t any_array_node  = 0;
    uint32_t string_node     = 0;
    uint32_t integer_node    = 0;
    uint32_t number_node     = 0;
    uint32_t boolean_node    = 0;
    uint32_t null_node       = 0;
    uint64_t id              = 0;

    uint64_t schema_id() const noexcept { return id; }
    bool valid() const noexcept { return !nodes.empty(); }

    static CompiledSchema make_json_object() {
        CompiledSchema sc;
        sc.init_primitives();
        sc.root_node = sc.any_object_node;
        sc.id = fnv1a_bytes("__hy41_json_object__", 20);
        return sc;
    }

    static bool compile(const std::string& schema_json, CompiledSchema& out, std::string* err = nullptr) {
        JsonValue root_val;
        if (!parse_json(schema_json, root_val, err)) return false;
        if (!root_val.is_object() && !root_val.is_bool()) {
            if (err) *err = "JSON schema root must be an object or boolean";
            return false;
        }
        CompiledSchema sc;
        sc.init_primitives();
        sc.id = fnv1a_bytes(schema_json.data(), schema_json.size());

        std::unordered_map<std::string, uint32_t> ref_cache;
        uint32_t root_id = 0;
        if (!sc.compile_node(root_val, root_val, ref_cache, 0, root_id, err)) {
            return false;
        }
        sc.root_node = root_id;
        if (!sc.flatten_unions(err)) return false;
        out = std::move(sc);
        return true;
    }

    static int32_t find_edge(const std::vector<CompactEdge>& edges,
                             uint32_t beg, uint16_t cnt, uint8_t b) noexcept {
        if (cnt == 0) return -1;
        if (cnt <= 8u) {
            for (uint32_t e = beg; e < beg + cnt; ++e) {
                if (edges[e].byte == b) return static_cast<int32_t>(edges[e].next);
                if (edges[e].byte > b) return -1;
            }
            return -1;
        }
        uint32_t lo = beg, hi = beg + cnt;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint8_t mb = edges[mid].byte;
            if (mb == b) return static_cast<int32_t>(edges[mid].next);
            if (mb < b) lo = mid + 1; else hi = mid;
        }
        return -1;
    }

private:
    static void build_lit_trie(const std::vector<std::string>& literals,
                               std::vector<LitTrieNode>& out_nodes,
                               std::vector<CompactEdge>& out_edges) {
        struct BN {
            bool term = false;
            std::vector<CompactEdge> edges;
        };
        std::vector<BN> bn(1);
        for (const auto& lit : literals) {
            if (lit.empty()) continue;
            uint32_t cur = 0;
            for (unsigned char ch : lit) {
                uint8_t b = static_cast<uint8_t>(ch);
                uint32_t nxt = 0;
                bool found = false;
                for (const auto& e : bn[cur].edges) {
                    if (e.byte == b) { nxt = e.next; found = true; break; }
                }
                if (!found) {
                    nxt = static_cast<uint32_t>(bn.size());
                    bn[cur].edges.push_back(CompactEdge{b, nxt});
                    bn.emplace_back();
                }
                cur = nxt;
            }
            bn[cur].term = true;
        }
        out_nodes.resize(bn.size());
        out_edges.clear();
        for (size_t u = 0; u < bn.size(); ++u) {
            auto& be = bn[u].edges;
            std::sort(be.begin(), be.end(),
                      [](const CompactEdge& a, const CompactEdge& b) { return a.byte < b.byte; });
            out_nodes[u].is_terminal = bn[u].term;
            out_nodes[u].edge_begin  = static_cast<uint32_t>(out_edges.size());
            out_nodes[u].edge_count  = static_cast<uint16_t>(be.size());
            out_edges.insert(out_edges.end(), be.begin(), be.end());
        }
    }

    static void build_key_trie(const std::vector<ObjectPropSpec>& props,
                               std::vector<KeyTrieNode>& out_nodes,
                               std::vector<CompactEdge>& out_edges) {
        out_nodes.clear();
        out_edges.clear();
        if (props.empty()) return;

        struct BN {
            int32_t prop_idx = -1;
            uint64_t mask = 0;
            bool over64 = false;
            std::vector<CompactEdge> edges;
        };
        std::vector<BN> bn(1);
        for (size_t p = 0; p < props.size(); ++p) {
            const uint64_t bit = (p < 64) ? (1ULL << p) : 0ULL;
            const bool o64 = (p >= 64);
            uint32_t cur = 0;
            bn[cur].mask |= bit;
            bn[cur].over64 = bn[cur].over64 || o64;
            for (unsigned char ch : props[p].escaped_key) {
                uint8_t b = static_cast<uint8_t>(ch);
                uint32_t nxt = 0;
                bool found = false;
                for (const auto& e : bn[cur].edges) {
                    if (e.byte == b) { nxt = e.next; found = true; break; }
                }
                if (!found) {
                    nxt = static_cast<uint32_t>(bn.size());
                    bn[cur].edges.push_back(CompactEdge{b, nxt});
                    bn.emplace_back();
                }
                cur = nxt;
                bn[cur].mask |= bit;
                bn[cur].over64 = bn[cur].over64 || o64;
            }
            if (bn[cur].prop_idx < 0) bn[cur].prop_idx = static_cast<int32_t>(p);
        }
        out_nodes.resize(bn.size());
        for (size_t u = 0; u < bn.size(); ++u) {
            auto& be = bn[u].edges;
            std::sort(be.begin(), be.end(),
                      [](const CompactEdge& a, const CompactEdge& b) { return a.byte < b.byte; });
            out_nodes[u].prop_idx     = bn[u].prop_idx;
            out_nodes[u].subtree_mask = bn[u].mask;
            out_nodes[u].has_over64   = bn[u].over64;
            out_nodes[u].edge_begin   = static_cast<uint32_t>(out_edges.size());
            out_nodes[u].edge_count   = static_cast<uint16_t>(be.size());
            out_edges.insert(out_edges.end(), be.begin(), be.end());
        }
    }

    uint32_t add_node(SchemaNode&& n) {
        uint32_t idx = static_cast<uint32_t>(nodes.size());
        nodes.push_back(std::move(n));
        return idx;
    }

    void init_primitives() {
        nodes.clear();
        // 0: Any
        { SchemaNode n; n.kind = NodeKind::Any; any_node = add_node(std::move(n)); }
        // 1: Null
        {
            SchemaNode n; n.kind = NodeKind::LiteralSet;
            build_lit_trie({"null"}, n.lit_trie, n.lit_edges);
            null_node = add_node(std::move(n));
        }
        // 2: Boolean
        {
            SchemaNode n; n.kind = NodeKind::LiteralSet;
            build_lit_trie({"false", "true"}, n.lit_trie, n.lit_edges);
            boolean_node = add_node(std::move(n));
        }
        // 3: String
        { SchemaNode n; n.kind = NodeKind::String; string_node = add_node(std::move(n)); }
        // 4: Integer
        { SchemaNode n; n.kind = NodeKind::Integer; integer_node = add_node(std::move(n)); }
        // 5: Number
        { SchemaNode n; n.kind = NodeKind::Number; number_node = add_node(std::move(n)); }
        // 6: Any Array
        {
            SchemaNode n; n.kind = NodeKind::Array; n.items_node = any_node;
            any_array_node = add_node(std::move(n));
        }
        // 7: Any Object
        {
            SchemaNode n; n.kind = NodeKind::Object;
            n.additional_props_allowed = true;
            n.additional_props_node = any_node;
            any_object_node = add_node(std::move(n));
        }
    }

    static const JsonValue* resolve_ref(const JsonValue& root, const std::string& ref) {
        // Supports local JSON Pointer refs like "#/$defs/Foo" or "#/definitions/Bar"
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
        const JsonValue* cur = &root;
        size_t pos = 2;
        while (pos <= ref.size()) {
            size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            // Unescape JSON pointer ~1 -> / and ~0 -> ~
            std::string key;
            key.reserve(seg.size());
            for (size_t i = 0; i < seg.size(); ++i) {
                if (seg[i] == '~' && i + 1 < seg.size()) {
                    if (seg[i + 1] == '1') { key.push_back('/'); ++i; continue; }
                    if (seg[i + 1] == '0') { key.push_back('~'); ++i; continue; }
                }
                key.push_back(seg[i]);
            }
            cur = cur->find(key);
            if (!cur) return nullptr;
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        return cur;
    }

    bool compile_single_type(const std::string& tname, const JsonValue& schema,
                             const JsonValue& root,
                             std::unordered_map<std::string, uint32_t>& ref_cache,
                             int depth, uint32_t& out_id, std::string* err) {
        if (tname == "null")    { out_id = null_node;    return true; }
        if (tname == "boolean") { out_id = boolean_node; return true; }
        if (tname == "string")  { out_id = string_node;  return true; }
        if (tname == "integer") { out_id = integer_node; return true; }
        if (tname == "number")  { out_id = number_node;  return true; }
        if (tname == "array") {
            uint32_t item_id = any_node;
            if (const JsonValue* items = schema.find("items")) {
                if (!compile_node(*items, root, ref_cache, depth + 1, item_id, err)) return false;
            }
            SchemaNode n;
            n.kind = NodeKind::Array;
            n.items_node = item_id;
            auto limit = [&](const char* key, uint64_t def) {
                const JsonValue* v = schema.find(key);
                const double d = !v ? -1.0 : v->type == JsonValue::Type::Int ? static_cast<double>(v->int_val) : v->type == JsonValue::Type::Double ? v->double_val : -1.0;
                return d >= 0.0 && d < 1e15 ? static_cast<uint64_t>(d) : def;
            };
            n.min_items = limit("minItems", 0);
            n.max_items = limit("maxItems", UINT64_MAX);
            if (n.min_items > n.max_items) {
                if (err) *err = "minItems is larger than maxItems";
                return false;
            }
            out_id = add_node(std::move(n));
            return true;
        }
        if (tname == "object") {
            SchemaNode obj;
            obj.kind = NodeKind::Object;
            obj.additional_props_allowed = true;
            obj.additional_props_node = any_node;

            // Reserve node slot first so cyclic $refs can reference it if needed
            const uint32_t my_id = add_node(std::move(obj));

            std::vector<ObjectPropSpec> props;
            std::unordered_map<std::string, size_t> prop_index;
            if (const JsonValue* pv = schema.find("properties"); pv && pv->is_object()) {
                for (const auto& kv : pv->obj_val) {
                    uint32_t val_id = any_node;
                    if (!compile_node(kv.second, root, ref_cache, depth + 1, val_id, err)) return false;
                    prop_index[kv.first] = props.size();
                    props.push_back(ObjectPropSpec{kv.first, json_escape_str(kv.first), val_id});
                }
            }

            bool addl_allowed = true;
            uint32_t addl_node = any_node;
            if (const JsonValue* ap = schema.find("additionalProperties")) {
                if (ap->is_bool()) {
                    addl_allowed = ap->bool_val;
                    addl_node = any_node;
                } else if (ap->is_object()) {
                    addl_allowed = true;
                    if (!compile_node(*ap, root, ref_cache, depth + 1, addl_node, err)) return false;
                }
            }

            uint64_t req_mask = 0ULL;
            if (const JsonValue* rv = schema.find("required"); rv && rv->is_array()) {
                for (const auto& elem : rv->arr_val) {
                    if (!elem.is_string()) continue;
                    auto it = prop_index.find(elem.str_val);
                    size_t pidx = 0;
                    if (it != prop_index.end()) {
                        pidx = it->second;
                    } else if (addl_allowed) {
                        pidx = props.size();
                        prop_index[elem.str_val] = pidx;
                        props.push_back(ObjectPropSpec{elem.str_val, json_escape_str(elem.str_val), addl_node});
                    } else {
                        if (err) *err = "required property '" + elem.str_val + "' forbidden by additionalProperties:false";
                        return false;
                    }
                    if (pidx < 64) req_mask |= (1ULL << pidx);
                }
            }

            uint64_t all_mask = 0ULL;
            if (props.size() >= 64) all_mask = ~0ULL;
            else if (!props.empty()) all_mask = (1ULL << props.size()) - 1ULL;

            SchemaNode& dst = nodes[my_id];
            dst.properties = std::move(props);
            dst.required_mask = req_mask;
            dst.all_props_mask = all_mask;
            dst.additional_props_allowed = addl_allowed;
            dst.additional_props_node = addl_node;
            build_key_trie(dst.properties, dst.key_trie, dst.key_edges);
            out_id = my_id;
            return true;
        }
        if (err) *err = "unsupported JSON Schema type: " + tname;
        return false;
    }

    // Point every union straight at the nodes it ends in. References can chain unions to any depth and back to
    // themselves, so following them while decoding could overflow the stack or take forever.
    bool flatten_unions(std::string* err) {
        static constexpr size_t kMaxLeaves = 64; // as many as FsmState keeps threads
        static constexpr size_t kMaxSteps  = 20000000;
        std::vector<uint32_t> seen(nodes.size(), 0), todo, leaves;
        size_t steps = 0;
        for (uint32_t u = 0; u < nodes.size(); ++u) {
            if (nodes[u].kind != NodeKind::Union) continue;
            leaves.clear();
            todo.assign(1, u);
            while (!todo.empty() && leaves.size() < kMaxLeaves) {
                const uint32_t id = todo.back();
                todo.pop_back();
                if (++steps > kMaxSteps) {
                    if (err) *err = "JSON Schema has too many nested unions";
                    return false;
                }
                if (seen[id] == u + 1) continue;
                seen[id] = u + 1;
                const SchemaNode& nd = nodes[id];
                if (nd.kind == NodeKind::Union) {
                    steps += nd.branches.size();
                    todo.insert(todo.end(), nd.branches.rbegin(), nd.branches.rend());
                } else {
                    leaves.push_back(id);
                }
            }
            nodes[u].branches = leaves;
        }
        return true;
    }

    bool compile_node(const JsonValue& schema, const JsonValue& root,
                      std::unordered_map<std::string, uint32_t>& ref_cache,
                      int depth, uint32_t& out_id, std::string* err) {
        if (depth > 64) {
            if (err) *err = "JSON Schema recursion depth exceeded";
            return false;
        }
        if (schema.is_bool()) {
            if (schema.bool_val) { out_id = any_node; return true; }
            // `false` schema accepts nothing: empty LiteralSet trie
            SchemaNode n; n.kind = NodeKind::LiteralSet;
            n.lit_trie.push_back(LitTrieNode{false, 0, 0});
            out_id = add_node(std::move(n));
            return true;
        }
        if (!schema.is_object()) {
            if (err) *err = "schema node must be object or boolean";
            return false;
        }

        // 1. $ref resolution
        if (const JsonValue* rv = schema.find("$ref"); rv && rv->is_string()) {
            auto it = ref_cache.find(rv->str_val);
            if (it != ref_cache.end()) { out_id = it->second; return true; }
            const JsonValue* target = resolve_ref(root, rv->str_val);
            if (!target) {
                if (err) *err = "unresolved $ref: " + rv->str_val;
                return false;
            }
            // Insert placeholder Union node to break recursive $ref cycles cleanly
            SchemaNode placeholder;
            placeholder.kind = NodeKind::Union;
            uint32_t pid = add_node(std::move(placeholder));
            ref_cache[rv->str_val] = pid;
            uint32_t resolved = 0;
            if (!compile_node(*target, root, ref_cache, depth + 1, resolved, err)) return false;
            nodes[pid].branches.push_back(resolved);
            out_id = resolved;
            return true;
        }

        // 2. const
        if (const JsonValue* cv = schema.find("const")) {
            SchemaNode n;
            n.kind = NodeKind::LiteralSet;
            build_lit_trie({cv->to_json_literal()}, n.lit_trie, n.lit_edges);
            out_id = add_node(std::move(n));
            return true;
        }

        // 3. enum
        if (const JsonValue* ev = schema.find("enum"); ev && ev->is_array()) {
            std::vector<std::string> lits;
            lits.reserve(ev->arr_val.size());
            for (const auto& item : ev->arr_val) lits.push_back(item.to_json_literal());
            SchemaNode n;
            n.kind = NodeKind::LiteralSet;
            build_lit_trie(lits, n.lit_trie, n.lit_edges);
            out_id = add_node(std::move(n));
            return true;
        }

        // 4. anyOf / oneOf
        const JsonValue* comb = schema.find("anyOf");
        if (!comb) comb = schema.find("oneOf");
        if (comb && comb->is_array() && !comb->arr_val.empty()) {
            std::vector<uint32_t> br;
            br.reserve(comb->arr_val.size());
            for (const auto& sub : comb->arr_val) {
                uint32_t bid = 0;
                if (!compile_node(sub, root, ref_cache, depth + 1, bid, err)) return false;
                br.push_back(bid);
            }
            if (br.size() == 1) { out_id = br[0]; return true; }
            SchemaNode n;
            n.kind = NodeKind::Union;
            n.branches = std::move(br);
            out_id = add_node(std::move(n));
            return true;
        }

        // 5. type (string or array of strings)
        if (const JsonValue* tv = schema.find("type")) {
            if (tv->is_string()) {
                return compile_single_type(tv->str_val, schema, root, ref_cache, depth, out_id, err);
            }
            if (tv->is_array() && !tv->arr_val.empty()) {
                std::vector<uint32_t> br;
                std::vector<std::string> seen;
                for (const auto& elem : tv->arr_val) {
                    if (!elem.is_string() || std::find(seen.begin(), seen.end(), elem.str_val) != seen.end()) continue;
                    seen.push_back(elem.str_val);
                    uint32_t bid = 0;
                    if (!compile_single_type(elem.str_val, schema, root, ref_cache, depth, bid, err)) return false;
                    br.push_back(bid);
                }
                if (br.empty()) { out_id = any_node; return true; }
                if (br.size() == 1) { out_id = br[0]; return true; }
                SchemaNode n;
                n.kind = NodeKind::Union;
                n.branches = std::move(br);
                out_id = add_node(std::move(n));
                return true;
            }
        }

        // 6. Implicit object/array when type omitted
        if (schema.find("properties") || schema.find("required") || schema.find("additionalProperties")) {
            return compile_single_type("object", schema, root, ref_cache, depth, out_id, err);
        }
        if (schema.find("items") || schema.find("minItems") || schema.find("maxItems")) {
            return compile_single_type("array", schema, root, ref_cache, depth, out_id, err);
        }

        // Empty / unconstrained schema `{}` -> Any JSON value
        out_id = any_node;
        return true;
    }
};

// ============================================================================
// Byte-Level JSON Schema FSM Execution State (NFA Powerset over Active Threads)
// ============================================================================
enum FrameSubstate : uint8_t {
    kSubStart = 0,
    // String
    kSubStrBody,
    kSubStrEsc,
    kSubStrHex1,
    kSubStrHex2,
    kSubStrHex3,
    kSubStrHex4,
    // Integer / Number
    kSubNumSign,
    kSubNumZero,
    kSubNumInt,
    kSubNumDot,
    kSubNumFrac,
    kSubNumExp,
    kSubNumExpSign,
    kSubNumExpDigits,
    // LiteralSet
    kSubLitMatch,
    // Array
    kSubArrAfterOpen,
    kSubArrAfterItem,
    kSubArrExpectItem,
    // Object
    kSubObjAfterOpen,
    kSubObjKeyBody,
    kSubObjKeyEsc,
    kSubObjKeyHex1,
    kSubObjKeyHex2,
    kSubObjKeyHex3,
    kSubObjKeyHex4,
    kSubObjColon,
    kSubObjAfterVal,
    kSubObjExpectKey,
};

struct Frame {
    uint32_t node_id       = 0;
    uint8_t  substate      = kSubStart;
    uint8_t  utf8_rem      = 0;
    int16_t  active_prop   = -1;
    int32_t  key_trie_node = 0; // also used for LiteralSet trie node
    uint64_t seen_mask     = 0; // Object: properties so far. Array: number of items so far, up to counted_items()

    bool operator==(const Frame& o) const noexcept {
        return node_id == o.node_id &&
               substate == o.substate &&
               utf8_rem == o.utf8_rem &&
               active_prop == o.active_prop &&
               key_trie_node == o.key_trie_node &&
               seen_mask == o.seen_mask;
    }
    bool operator<(const Frame& o) const noexcept {
        if (node_id != o.node_id) return node_id < o.node_id;
        if (substate != o.substate) return substate < o.substate;
        if (utf8_rem != o.utf8_rem) return utf8_rem < o.utf8_rem;
        if (active_prop != o.active_prop) return active_prop < o.active_prop;
        if (key_trie_node != o.key_trie_node) return key_trie_node < o.key_trie_node;
        return seen_mask < o.seen_mask;
    }
};

struct FsmThread {
    std::vector<Frame> frames;

    bool operator==(const FsmThread& o) const noexcept { return frames == o.frames; }
    bool operator<(const FsmThread& o) const noexcept { return frames < o.frames; }
};

class FsmState {
public:
    static constexpr size_t kMaxNestDepth = 32;
    static constexpr size_t kMaxThreads   = 64;

    std::vector<FsmThread> threads;

    static FsmState initial(const CompiledSchema& schema) {
        FsmState st;
        if (!schema.valid()) return st;
        FsmThread root;
        push_and_expand(schema, root, schema.root_node, st.threads);
        st.dedup();
        return st;
    }

    bool is_alive() const noexcept { return !threads.empty(); }

    bool is_accepting(const CompiledSchema& schema) const noexcept {
        for (const auto& th : threads) {
            if (thread_is_accepting(schema, th)) return true;
        }
        return false;
    }

    // Fast-path check: single thread inside an unconstrained JSON string body (utf8_rem == 0)
    bool is_simple_string_body(const CompiledSchema& schema) const noexcept {
        if (threads.size() != 1) return false;
        const auto& fs = threads[0].frames;
        if (fs.empty()) return false;
        const Frame& top = fs.back();
        const SchemaNode& nd = schema.nodes[top.node_id];
        if (nd.kind == NodeKind::String && top.substate == kSubStrBody && top.utf8_rem == 0) {
            return true;
        }
        if (nd.kind == NodeKind::Object && nd.additional_props_allowed &&
            top.substate == kSubObjKeyBody && top.key_trie_node < 0 && top.utf8_rem == 0) {
            return true;
        }
        return false;
    }

    bool advance_byte(const CompiledSchema& schema, uint8_t b) {
        if (threads.empty()) return false;
        std::vector<FsmThread> next;
        next.reserve(threads.size() + 2);
        for (const auto& th : threads) {
            dispatch_byte(schema, th, b, next, 0);
            if (next.size() >= kMaxThreads) break;
        }
        threads.swap(next);
        dedup();
        return !threads.empty();
    }

    bool advance_bytes(const CompiledSchema& schema, const char* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            if (!advance_byte(schema, static_cast<uint8_t>(data[i]))) return false;
        }
        return !threads.empty();
    }

    uint64_t state_hash() const noexcept {
        uint64_t h = fnv1a_u64(static_cast<uint64_t>(threads.size()), kFnvOffsetBasis);
        for (const auto& th : threads) {
            h = fnv1a_u64(static_cast<uint64_t>(th.frames.size()), h);
            for (const auto& f : th.frames) {
                uint64_t p1 = (static_cast<uint64_t>(f.node_id) << 32) |
                              (static_cast<uint64_t>(f.substate) << 24) |
                              (static_cast<uint64_t>(f.utf8_rem) << 16) |
                              static_cast<uint16_t>(f.active_prop);
                h = fnv1a_u64(p1, h);
                h = fnv1a_u64(static_cast<uint64_t>(static_cast<uint32_t>(f.key_trie_node)), h);
                h = fnv1a_u64(f.seen_mask, h);
            }
        }
        return h;
    }

    uint64_t state_hash2() const noexcept {
        uint64_t h = fnv1a_u64_alt(static_cast<uint64_t>(threads.size()), kFnvOffsetBasis2);
        for (const auto& th : threads) {
            h = fnv1a_u64_alt(static_cast<uint64_t>(th.frames.size()), h);
            for (const auto& f : th.frames) {
                uint64_t p1 = (static_cast<uint64_t>(f.node_id) << 32) ^
                              (static_cast<uint64_t>(f.substate) << 16) ^
                              (static_cast<uint64_t>(f.utf8_rem) << 8) ^
                              static_cast<uint16_t>(f.active_prop);
                h = fnv1a_u64_alt(p1, h);
                h = fnv1a_u64_alt(static_cast<uint64_t>(static_cast<uint32_t>(f.key_trie_node)), h);
                h = fnv1a_u64_alt(f.seen_mask, h);
            }
        }
        return h;
    }

private:
    void dedup() {
        if (threads.size() <= 1) return;
        std::sort(threads.begin(), threads.end());
        threads.erase(std::unique(threads.begin(), threads.end()), threads.end());
        if (threads.size() > kMaxThreads) threads.resize(kMaxThreads);
    }

    static bool frame_is_accepting_scalar(const CompiledSchema& schema, const Frame& f) noexcept {
        const SchemaNode& nd = schema.nodes[f.node_id];
        if (nd.kind == NodeKind::Integer) {
            return f.substate == kSubNumZero || f.substate == kSubNumInt;
        }
        if (nd.kind == NodeKind::Number) {
            return f.substate == kSubNumZero || f.substate == kSubNumInt ||
                   f.substate == kSubNumFrac || f.substate == kSubNumExpDigits;
        }
        if (nd.kind == NodeKind::LiteralSet && f.substate == kSubLitMatch) {
            return f.key_trie_node >= 0 &&
                   static_cast<size_t>(f.key_trie_node) < nd.lit_trie.size() &&
                   nd.lit_trie[f.key_trie_node].is_terminal;
        }
        return false;
    }

    static bool thread_is_accepting(const CompiledSchema& schema, const FsmThread& th) noexcept {
        if (th.frames.empty()) return true;
        if (th.frames.size() == 1 && frame_is_accepting_scalar(schema, th.frames[0])) return true;
        return false;
    }

    static void push_and_expand(const CompiledSchema& schema, const FsmThread& base,
                                uint32_t node_id, std::vector<FsmThread>& out) {
        if (base.frames.size() >= kMaxNestDepth) return;
        const SchemaNode& nd = schema.nodes[node_id];
        const bool is_union = nd.kind == NodeKind::Union; // its branches are never unions: flatten_unions()
        const size_t n = is_union ? nd.branches.size() : 1;
        for (size_t i = 0; i < n && out.size() < kMaxThreads; ++i) {
            FsmThread th = base;
            Frame f;
            f.node_id = is_union ? nd.branches[i] : node_id;
            f.substate = kSubStart;
            th.frames.push_back(f);
            out.push_back(std::move(th));
        }
    }

    static void push_expand_and_dispatch(const CompiledSchema& schema, const FsmThread& base,
                                         uint32_t node_id, uint8_t b,
                                         std::vector<FsmThread>& out, int rec_depth) {
        std::vector<FsmThread> expanded;
        push_and_expand(schema, base, node_id, expanded);
        for (const auto& eth : expanded) {
            dispatch_byte(schema, eth, b, out, rec_depth + 1);
            if (out.size() >= kMaxThreads) return;
        }
    }

    // Advance JSON string body/escape/hex/UTF-8 state.
    // Returns: 0 = invalid, 1 = continue string, 2 = unescaped closing '"' reached.
    static int advance_json_string_byte(uint8_t& sub, uint8_t& utf8_rem, uint8_t b,
                                        uint8_t kBody, uint8_t kEsc, uint8_t kH1,
                                        uint8_t kH2, uint8_t kH3, uint8_t kH4) noexcept {
        if (sub == kBody) {
            if (utf8_rem > 0) {
                if ((b & 0xC0u) == 0x80u) { --utf8_rem; return 1; }
                return 0;
            }
            if (b == '"')  return 2;
            if (b == '\\') { sub = kEsc; return 1; }
            if (b >= 0x20u && b <= 0x7Fu) return 1;
            if (b >= 0xC2u && b <= 0xDFu) { utf8_rem = 1; return 1; }
            if (b >= 0xE0u && b <= 0xEFu) { utf8_rem = 2; return 1; }
            if (b >= 0xF0u && b <= 0xF4u) { utf8_rem = 3; return 1; }
            return 0;
        }
        if (sub == kEsc) {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' ||
                b == 'f' || b == 'n'  || b == 'r' || b == 't') {
                sub = kBody;
                return 1;
            }
            if (b == 'u') { sub = kH1; return 1; }
            return 0;
        }
        if (sub == kH1) { if (detail::is_hex_digit(b)) { sub = kH2; return 1; } return 0; }
        if (sub == kH2) { if (detail::is_hex_digit(b)) { sub = kH3; return 1; } return 0; }
        if (sub == kH3) { if (detail::is_hex_digit(b)) { sub = kH4; return 1; } return 0; }
        if (sub == kH4) { if (detail::is_hex_digit(b)) { sub = kBody; return 1; } return 0; }
        return 0;
    }

    static void dispatch_byte(const CompiledSchema& schema, const FsmThread& in_th,
                              uint8_t b, std::vector<FsmThread>& out, int rec_depth) {
        if (out.size() >= kMaxThreads || rec_depth > 48) return;

        // Empty stack == RootDone: only trailing whitespace allowed
        if (in_th.frames.empty()) {
            if (detail::is_json_ws(b)) out.push_back(in_th);
            return;
        }

        FsmThread th = in_th;
        Frame& f = th.frames.back();
        const SchemaNode& nd = schema.nodes[f.node_id];

        switch (nd.kind) {
            case NodeKind::Any: {
                if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                th.frames.pop_back();
                uint32_t target = 0;
                if      (b == '{') target = schema.any_object_node;
                else if (b == '[') target = schema.any_array_node;
                else if (b == '"') target = schema.string_node;
                else if (b == '-' || (b >= '0' && b <= '9')) target = schema.number_node;
                else if (b == 't' || b == 'f') target = schema.boolean_node;
                else if (b == 'n') target = schema.null_node;
                else return;
                push_expand_and_dispatch(schema, th, target, b, out, rec_depth);
                return;
            }

            case NodeKind::String: {
                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '"') { f.substate = kSubStrBody; f.utf8_rem = 0; out.push_back(std::move(th)); }
                    return;
                }
                int r = advance_json_string_byte(f.substate, f.utf8_rem, b,
                                                 kSubStrBody, kSubStrEsc,
                                                 kSubStrHex1, kSubStrHex2, kSubStrHex3, kSubStrHex4);
                if (r == 1) { out.push_back(std::move(th)); }
                else if (r == 2) { th.frames.pop_back(); out.push_back(std::move(th)); }
                return;
            }

            case NodeKind::Integer: {
                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '-') { f.substate = kSubNumSign; out.push_back(std::move(th)); return; }
                    if (b == '0') { f.substate = kSubNumZero; out.push_back(std::move(th)); return; }
                    if (b >= '1' && b <= '9') { f.substate = kSubNumInt; out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubNumSign) {
                    if (b == '0') { f.substate = kSubNumZero; out.push_back(std::move(th)); return; }
                    if (b >= '1' && b <= '9') { f.substate = kSubNumInt; out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubNumInt && b >= '0' && b <= '9') {
                    out.push_back(std::move(th));
                    return;
                }
                // kSubNumZero or kSubNumInt with non-digit byte: finish integer and re-dispatch to parent
                th.frames.pop_back();
                dispatch_byte(schema, th, b, out, rec_depth + 1);
                return;
            }

            case NodeKind::Number: {
                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '-') { f.substate = kSubNumSign; out.push_back(std::move(th)); return; }
                    if (b == '0') { f.substate = kSubNumZero; out.push_back(std::move(th)); return; }
                    if (b >= '1' && b <= '9') { f.substate = kSubNumInt; out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubNumSign) {
                    if (b == '0') { f.substate = kSubNumZero; out.push_back(std::move(th)); return; }
                    if (b >= '1' && b <= '9') { f.substate = kSubNumInt; out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubNumZero) {
                    if (b == '.') { f.substate = kSubNumDot; out.push_back(std::move(th)); return; }
                    if (b == 'e' || b == 'E') { f.substate = kSubNumExp; out.push_back(std::move(th)); return; }
                    th.frames.pop_back();
                    dispatch_byte(schema, th, b, out, rec_depth + 1);
                    return;
                }
                if (f.substate == kSubNumInt) {
                    if (b >= '0' && b <= '9') { out.push_back(std::move(th)); return; }
                    if (b == '.') { f.substate = kSubNumDot; out.push_back(std::move(th)); return; }
                    if (b == 'e' || b == 'E') { f.substate = kSubNumExp; out.push_back(std::move(th)); return; }
                    th.frames.pop_back();
                    dispatch_byte(schema, th, b, out, rec_depth + 1);
                    return;
                }
                if (f.substate == kSubNumDot) {
                    if (b >= '0' && b <= '9') { f.substate = kSubNumFrac; out.push_back(std::move(th)); }
                    return;
                }
                if (f.substate == kSubNumFrac) {
                    if (b >= '0' && b <= '9') { out.push_back(std::move(th)); return; }
                    if (b == 'e' || b == 'E') { f.substate = kSubNumExp; out.push_back(std::move(th)); return; }
                    th.frames.pop_back();
                    dispatch_byte(schema, th, b, out, rec_depth + 1);
                    return;
                }
                if (f.substate == kSubNumExp) {
                    if (b == '+' || b == '-') { f.substate = kSubNumExpSign; out.push_back(std::move(th)); return; }
                    if (b >= '0' && b <= '9') { f.substate = kSubNumExpDigits; out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubNumExpSign) {
                    if (b >= '0' && b <= '9') { f.substate = kSubNumExpDigits; out.push_back(std::move(th)); }
                    return;
                }
                if (f.substate == kSubNumExpDigits) {
                    if (b >= '0' && b <= '9') { out.push_back(std::move(th)); return; }
                    th.frames.pop_back();
                    dispatch_byte(schema, th, b, out, rec_depth + 1);
                    return;
                }
                return;
            }

            case NodeKind::LiteralSet: {
                if (nd.lit_trie.empty()) return;
                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    const auto& root = nd.lit_trie[0];
                    int32_t nxt = CompiledSchema::find_edge(nd.lit_edges, root.edge_begin, root.edge_count, b);
                    if (nxt < 0) return;
                    const auto& cn = nd.lit_trie[nxt];
                    if (cn.is_terminal && cn.edge_count == 0) {
                        th.frames.pop_back();
                    } else {
                        f.substate = kSubLitMatch;
                        f.key_trie_node = nxt;
                    }
                    out.push_back(std::move(th));
                    return;
                }
                if (f.substate == kSubLitMatch) {
                    const auto& cur = nd.lit_trie[f.key_trie_node];
                    int32_t nxt = CompiledSchema::find_edge(nd.lit_edges, cur.edge_begin, cur.edge_count, b);
                    if (nxt >= 0) {
                        const auto& cn = nd.lit_trie[nxt];
                        if (cn.is_terminal && cn.edge_count == 0) {
                            th.frames.pop_back();
                        } else {
                            f.key_trie_node = nxt;
                        }
                        out.push_back(std::move(th));
                        return;
                    }
                    if (cur.is_terminal) {
                        th.frames.pop_back();
                        dispatch_byte(schema, th, b, out, rec_depth + 1);
                    }
                    return;
                }
                return;
            }

            case NodeKind::Array: {
                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '[') { f.substate = kSubArrAfterOpen; out.push_back(std::move(th)); }
                    return;
                }
                if (f.substate == kSubArrAfterOpen) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == ']') {
                        if (nd.min_items == 0) { th.frames.pop_back(); out.push_back(std::move(th)); }
                        return;
                    }
                    if (nd.max_items == 0) return;
                    if (f.seen_mask < nd.counted_items()) ++f.seen_mask;
                    f.substate = kSubArrAfterItem;
                    push_expand_and_dispatch(schema, th, nd.items_node, b, out, rec_depth);
                    return;
                }
                if (f.substate == kSubArrAfterItem) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == ',' && f.seen_mask < nd.max_items) { f.substate = kSubArrExpectItem; out.push_back(std::move(th)); return; }
                    if (b == ']' && f.seen_mask >= nd.min_items) { th.frames.pop_back(); out.push_back(std::move(th)); return; }
                    return;
                }
                if (f.substate == kSubArrExpectItem) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (f.seen_mask < nd.counted_items()) ++f.seen_mask;
                    f.substate = kSubArrAfterItem;
                    push_expand_and_dispatch(schema, th, nd.items_node, b, out, rec_depth);
                    return;
                }
                return;
            }

            case NodeKind::Object: {
                auto can_add_more_props = [&]() noexcept -> bool {
                    if (nd.additional_props_allowed) return true;
                    if (((~f.seen_mask) & nd.all_props_mask) != 0ULL) return true;
                    return nd.properties.size() > 64;
                };
                auto all_required_seen = [&]() noexcept -> bool {
                    return (f.seen_mask & nd.required_mask) == nd.required_mask;
                };

                if (f.substate == kSubStart) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '{') { f.substate = kSubObjAfterOpen; out.push_back(std::move(th)); }
                    return;
                }
                if (f.substate == kSubObjAfterOpen) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '}') {
                        if (all_required_seen()) { th.frames.pop_back(); out.push_back(std::move(th)); }
                        return;
                    }
                    if (b == '"' && can_add_more_props()) {
                        f.substate = kSubObjKeyBody;
                        f.key_trie_node = nd.key_trie.empty() ? -1 : 0;
                        f.utf8_rem = 0;
                        out.push_back(std::move(th));
                    }
                    return;
                }
                if (f.substate == kSubObjKeyBody || f.substate == kSubObjKeyEsc ||
                    f.substate == kSubObjKeyHex1 || f.substate == kSubObjKeyHex2 ||
                    f.substate == kSubObjKeyHex3 || f.substate == kSubObjKeyHex4) {
                    if (!nd.additional_props_allowed) {
                        if (f.key_trie_node < 0 || static_cast<size_t>(f.key_trie_node) >= nd.key_trie.size()) return;
                        const auto& kn = nd.key_trie[f.key_trie_node];
                        // Check trie edge first (handles escaped '\"' inside declared property names)
                        int32_t nxt = CompiledSchema::find_edge(nd.key_edges, kn.edge_begin, kn.edge_count, b);
                        if (nxt >= 0) {
                            const auto& cn = nd.key_trie[nxt];
                            if (cn.has_over64 || (cn.subtree_mask & ~f.seen_mask) != 0ULL) {
                                f.key_trie_node = nxt;
                                out.push_back(std::move(th));
                            }
                            return;
                        }
                        if (b == '"') {
                            if (kn.prop_idx >= 0 &&
                                (kn.prop_idx >= 64 || (f.seen_mask & (1ULL << kn.prop_idx)) == 0ULL)) {
                                f.active_prop = static_cast<int16_t>(kn.prop_idx);
                                if (kn.prop_idx < 64) f.seen_mask |= (1ULL << kn.prop_idx);
                                f.substate = kSubObjColon;
                                f.key_trie_node = 0;
                                out.push_back(std::move(th));
                            }
                        }
                        return;
                    }
                    // additionalProperties allowed: full JSON string key + parallel declared-key trie tracking
                    int r = advance_json_string_byte(f.substate, f.utf8_rem, b,
                                                     kSubObjKeyBody, kSubObjKeyEsc,
                                                     kSubObjKeyHex1, kSubObjKeyHex2,
                                                     kSubObjKeyHex3, kSubObjKeyHex4);
                    if (r == 0) return;
                    if (r == 2) {
                        if (f.key_trie_node >= 0 && static_cast<size_t>(f.key_trie_node) < nd.key_trie.size()) {
                            int32_t pidx = nd.key_trie[f.key_trie_node].prop_idx;
                            if (pidx >= 0) {
                                if (pidx < 64 && (f.seen_mask & (1ULL << pidx)) != 0ULL) return; // no duplicate declared key
                                f.active_prop = static_cast<int16_t>(pidx);
                                if (pidx < 64) f.seen_mask |= (1ULL << pidx);
                            } else {
                                f.active_prop = -1;
                            }
                        } else {
                            f.active_prop = -1;
                        }
                        f.substate = kSubObjColon;
                        f.key_trie_node = 0;
                        out.push_back(std::move(th));
                        return;
                    }
                    // r == 1: still inside key string
                    if (f.key_trie_node >= 0 && static_cast<size_t>(f.key_trie_node) < nd.key_trie.size()) {
                        const auto& kn = nd.key_trie[f.key_trie_node];
                        f.key_trie_node = CompiledSchema::find_edge(nd.key_edges, kn.edge_begin, kn.edge_count, b);
                    }
                    out.push_back(std::move(th));
                    return;
                }
                if (f.substate == kSubObjColon) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == ':') {
                        uint32_t val_node = (f.active_prop >= 0 && static_cast<size_t>(f.active_prop) < nd.properties.size())
                                                ? nd.properties[f.active_prop].value_node
                                                : nd.additional_props_node;
                        f.substate = kSubObjAfterVal;
                        f.active_prop = -1;
                        push_and_expand(schema, th, val_node, out);
                    }
                    return;
                }
                if (f.substate == kSubObjAfterVal) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == ',' && can_add_more_props()) {
                        f.substate = kSubObjExpectKey;
                        out.push_back(std::move(th));
                        return;
                    }
                    if (b == '}' && all_required_seen()) {
                        th.frames.pop_back();
                        out.push_back(std::move(th));
                        return;
                    }
                    return;
                }
                if (f.substate == kSubObjExpectKey) {
                    if (detail::is_json_ws(b)) { out.push_back(std::move(th)); return; }
                    if (b == '"') {
                        f.substate = kSubObjKeyBody;
                        f.key_trie_node = nd.key_trie.empty() ? -1 : 0;
                        f.utf8_rem = 0;
                        out.push_back(std::move(th));
                    }
                    return;
                }
                return;
            }

            case NodeKind::Union:
            case NodeKind::Null:
            case NodeKind::Boolean:
                return;
        }
    }
};

// ============================================================================
// Vocabulary Index for Fast Token-Level Bitmask Evaluation
// - Groups non-special tokens by first byte (skips ~95%+ of vocab on strict states)
// - Precomputes safe-ASCII string-body bitset for instant O(V/64) StrBody masking
// - Precomputes thinking-mode passthrough bitset (all tokens except EOS)
// ============================================================================
struct VocabIndex {
    int32_t vocab_size   = 0;
    int32_t eos_id       = -1;
    int32_t think_end_id = -1;
    std::vector<std::string> think_end_tags = {"</think:opensource>", "</think>"};
    size_t max_think_tag_len = 19;

    std::vector<std::string> token_bytes;
    std::vector<uint8_t>     token_is_special;
    std::array<std::vector<int32_t>, 256> by_first_byte;

    // Fast-path precomputed bitsets of size (vocab_size + 63) / 64
    std::vector<uint64_t> plain_str_safe_bitset;
    std::vector<int32_t>  str_complex_tokens; // normal non-empty tokens NOT in plain_str_safe_bitset
    std::vector<uint64_t> thinking_bitset;    // allowed during thinking passthrough (all non-EOS)

    size_t bitset_words() const noexcept {
        return static_cast<size_t>((vocab_size + 63) / 64);
    }

    template <typename DecodeFn, typename IsSpecialFn>
    void build(int32_t v_size, DecodeFn&& decode_fn, IsSpecialFn&& is_special_fn,
               int32_t eos_tok_id, int32_t think_end_tok_id = -1,
               std::vector<std::string> tags = {"</think:opensource>", "</think>"}) {
        vocab_size = v_size;
        eos_id = eos_tok_id;
        think_end_id = think_end_tok_id;
        think_end_tags = std::move(tags);
        max_think_tag_len = 0;
        for (const auto& t : think_end_tags) {
            if (t.size() > max_think_tag_len) max_think_tag_len = t.size();
        }

        const size_t words = bitset_words();
        token_bytes.resize(static_cast<size_t>(v_size));
        token_is_special.assign(static_cast<size_t>(v_size), 0u);
        for (auto& bucket : by_first_byte) bucket.clear();
        plain_str_safe_bitset.assign(words, 0ULL);
        str_complex_tokens.clear();
        thinking_bitset.assign(words, 0ULL);

        for (int32_t tid = 0; tid < v_size; ++tid) {
            std::string bs = decode_fn(tid);
            const bool sp = is_special_fn(tid);
            token_bytes[tid] = std::move(bs);
            token_is_special[tid] = sp ? 1u : 0u;

            // During thinking mode, allow every non-EOS token (including think_end_id!)
            if (tid != eos_id && (!token_bytes[tid].empty() || tid == think_end_id)) {
                thinking_bitset[static_cast<size_t>(tid) >> 6] |= (1ULL << (tid & 63));
            }
            if (tid == eos_id || sp || token_bytes[tid].empty()) continue;

            const std::string& bstr = token_bytes[tid];
            by_first_byte[static_cast<uint8_t>(bstr[0])].push_back(tid);

            bool pure_safe_ascii = true;
            for (unsigned char c : bstr) {
                if (c < 0x20u || c > 0x7Fu || c == '"' || c == '\\') {
                    pure_safe_ascii = false;
                    break;
                }
            }
            if (pure_safe_ascii) {
                plain_str_safe_bitset[static_cast<size_t>(tid) >> 6] |= (1ULL << (tid & 63));
            } else {
                str_complex_tokens.push_back(tid);
            }
        }
    }
};

// ============================================================================
// 256-Slot Thread-Safe FNV-1a Token Bitmask LRU Cache
// Key: (schema_id, state_hash) [+ secondary state_hash2 for 128-bit collision immunity]
// Value: std::vector<uint64_t>[(V + 63) / 64]
// ============================================================================
class BitmaskLruCache {
public:
    static constexpr size_t kCapacity = 256;

    struct Key {
        uint64_t schema_id   = 0;
        uint64_t state_hash  = 0;
        uint64_t state_hash2 = 0;

        bool operator==(const Key& o) const noexcept {
            return schema_id == o.schema_id &&
                   state_hash == o.state_hash &&
                   state_hash2 == o.state_hash2;
        }
    };

    struct KeyHasher {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = fnv1a_u64(k.schema_id, kFnvOffsetBasis);
            h = fnv1a_u64(k.state_hash, h);
            h = fnv1a_u64(k.state_hash2, h);
            return static_cast<size_t>(h);
        }
    };

    BitmaskLruCache() { map_.reserve(kCapacity * 2); }

    bool get(uint64_t schema_id, uint64_t state_hash, uint64_t state_hash2,
             std::vector<uint64_t>& out_bitset) {
        std::lock_guard<std::mutex> lk(mu_);
        Key k{schema_id, state_hash, state_hash2};
        auto it = map_.find(k);
        if (it == map_.end()) {
            ++misses_;
            return false;
        }
        ++hits_;
        lru_.splice(lru_.begin(), lru_, it->second);
        out_bitset = it->second->second;
        return true;
    }

    void put(uint64_t schema_id, uint64_t state_hash, uint64_t state_hash2,
             const std::vector<uint64_t>& bitset) {
        std::lock_guard<std::mutex> lk(mu_);
        Key k{schema_id, state_hash, state_hash2};
        auto it = map_.find(k);
        if (it != map_.end()) {
            it->second->second = bitset;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        if (lru_.size() >= kCapacity) {
            map_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(k, bitset);
        map_[k] = lru_.begin();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.clear();
        map_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    uint64_t hits() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return hits_;
    }
    uint64_t misses() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return misses_;
    }
    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

private:
    mutable std::mutex mu_;
    std::list<std::pair<Key, std::vector<uint64_t>>> lru_;
    std::unordered_map<Key, std::list<std::pair<Key, std::vector<uint64_t>>>::iterator, KeyHasher> map_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// ============================================================================
// Per-Request Constrained Decoding Session (with Thinking-Mode Passthrough)
// ============================================================================
class JsonSchemaConstrainedSession {
public:
    JsonSchemaConstrainedSession(const CompiledSchema& schema,
                                 const VocabIndex& vocab,
                                 BitmaskLruCache* cache = nullptr,
                                 bool start_in_thinking = false)
        : schema_(schema),
          vocab_(vocab),
          cache_(cache),
          state_(FsmState::initial(schema)),
          in_thinking_(start_in_thinking),
          start_in_thinking_(start_in_thinking) {}

    void reset() {
        state_ = FsmState::initial(schema_);
        in_thinking_ = start_in_thinking_;
        think_tail_.clear();
        consumed_tokens_ = 0;
    }

    bool in_thinking() const noexcept { return in_thinking_; }
    bool is_accepting() const noexcept { return !in_thinking_ && state_.is_accepting(schema_); }
    bool is_alive() const noexcept { return in_thinking_ || state_.is_alive(); }
    const FsmState& fsm_state() const noexcept { return state_; }

    void feed_token(int32_t token_id) {
        if (token_id < 0 || token_id >= vocab_.vocab_size) return;

        if (in_thinking_) {
            if (vocab_.think_end_id >= 0 && token_id == vocab_.think_end_id) {
                in_thinking_ = false;
                think_tail_.clear();
                return;
            }
            const std::string& bs = vocab_.token_bytes[token_id];
            if (!bs.empty()) {
                think_tail_ += bs;
                // Check if any configured think-end tag closed
                size_t best_pos = std::string::npos;
                size_t best_len = 0;
                for (const auto& tag : vocab_.think_end_tags) {
                    if (tag.empty()) continue;
                    size_t p = think_tail_.find(tag);
                    if (p != std::string::npos && p < best_pos) {
                        best_pos = p;
                        best_len = tag.size();
                    }
                }
                if (best_pos != std::string::npos) {
                    in_thinking_ = false;
                    const size_t after = best_pos + best_len;
                    if (after < think_tail_.size()) {
                        state_.advance_bytes(schema_, think_tail_.data() + after, think_tail_.size() - after);
                    }
                    think_tail_.clear();
                } else if (vocab_.max_think_tag_len > 1 && think_tail_.size() >= vocab_.max_think_tag_len) {
                    think_tail_.erase(0, think_tail_.size() - (vocab_.max_think_tag_len - 1));
                }
            }
            return;
        }

        if (token_id == vocab_.eos_id) return;
        const std::string& bs = vocab_.token_bytes[token_id];
        if (!bs.empty() && !vocab_.token_is_special[token_id]) {
            state_.advance_bytes(schema_, bs.data(), bs.size());
        }
    }

    // Incrementally sync with the `generated` vector passed by Hy41Engine::generate()
    void sync_generated(const std::vector<int32_t>& generated) {
        if (generated.size() < consumed_tokens_) {
            reset();
        }
        while (consumed_tokens_ < generated.size()) {
            feed_token(generated[consumed_tokens_++]);
        }
    }

    // Compute allowed token bitset for current state (using 256-slot FNV-1a Bitmask LRU)
    void compute_allowed_bitset(std::vector<uint64_t>& allowed_bitset) const {
        const size_t words = vocab_.bitset_words();
        if (in_thinking_) {
            allowed_bitset = vocab_.thinking_bitset;
            return;
        }

        const uint64_t h1 = state_.state_hash();
        const uint64_t h2 = state_.state_hash2();
        if (cache_ && cache_->get(schema_.schema_id(), h1, h2, allowed_bitset)) {
            return;
        }

        allowed_bitset.assign(words, 0ULL);
        auto set_bit = [&](int32_t tid) noexcept {
            allowed_bitset[static_cast<size_t>(tid) >> 6] |= (1ULL << (tid & 63));
        };

        if (state_.is_alive()) {
            if (state_.is_simple_string_body(schema_)) {
                // Fast path: bulk-copy pure-ASCII string-safe tokens (~95% of vocab) in ~2 us!
                allowed_bitset = vocab_.plain_str_safe_bitset;
                for (int32_t tid : vocab_.str_complex_tokens) {
                    const std::string& bs = vocab_.token_bytes[tid];
                    FsmState tmp = state_;
                    if (tmp.advance_bytes(schema_, bs.data(), bs.size())) {
                        set_bit(tid);
                    }
                }
            } else {
                // First-byte pruned simulation: test each first byte b0 ONCE across 256 buckets
                for (int b0 = 0; b0 < 256; ++b0) {
                    const auto& bucket = vocab_.by_first_byte[b0];
                    if (bucket.empty()) continue;
                    FsmState after_b0 = state_;
                    if (!after_b0.advance_byte(schema_, static_cast<uint8_t>(b0))) continue;
                    for (int32_t tid : bucket) {
                        const std::string& bs = vocab_.token_bytes[tid];
                        if (bs.size() == 1) {
                            set_bit(tid);
                        } else {
                            FsmState tmp = after_b0;
                            if (tmp.advance_bytes(schema_, bs.data() + 1, bs.size() - 1)) {
                                set_bit(tid);
                            }
                        }
                    }
                }
            }
            if (state_.is_accepting(schema_) && vocab_.eos_id >= 0 && vocab_.eos_id < vocab_.vocab_size) {
                set_bit(vocab_.eos_id);
            }
        }

        if (cache_) {
            cache_->put(schema_.schema_id(), h1, h2, allowed_bitset);
        }
    }

    // Ready-to-pass callback for SamplingParams::logit_mask_fn
    void operator()(const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset) {
        sync_generated(generated);
        compute_allowed_bitset(allowed_bitset);
    }

private:
    const CompiledSchema& schema_;
    const VocabIndex&     vocab_;
    BitmaskLruCache*      cache_ = nullptr;
    FsmState              state_;
    bool                  in_thinking_ = false;
    bool                  start_in_thinking_ = false;
    std::string           think_tail_;
    size_t                consumed_tokens_ = 0;
};

} // namespace hy41::json_fsm
