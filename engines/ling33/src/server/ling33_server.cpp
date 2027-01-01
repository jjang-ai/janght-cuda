// ============================================================================
// ling33_server.cpp — Zero-Dependency Production Agent HTTP/1.1 + SSE Server
//   Full API Parity across OpenAI / Responses / Anthropic / Legacy Endpoints:
//     - GET/HEAD /health, GET/HEAD /v1/models
//     - POST /v1/chat/completions (SSE 4ms smooth drip, JSON Schema FSM + LRU,
//       <think> reasoning_content, <tool_call><arg_key><arg_value> parser,
//       penalties, stop strings, enable_thinking)
//     - POST /v1/responses + GET/DELETE /v1/responses/{id} (previous_response_id)
//     - POST /v1/messages (Anthropic Messages API, exact stop_sequence, SSE)
//     - POST /v1/completions (echo + logprobs + max_tokens:0)
//     - 32 MiB payload cap (413), 400 malformed JSON, 503 busy/fault hardening
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <vector>

using namespace ling33;
using namespace ling33::json_fsm;

namespace {

constexpr size_t kMaxBodyBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kClientTimeoutSec = 30; // no bytes read or accepted by the client for this long

struct StoredResponse {
    std::string id;
    std::vector<Tokenizer::ChatMessage> history;
    std::string serialized;
    size_t bytes = 0;
};

// The prompt count includes the reused tokens in the OpenAI APIs, but not in Messages. A streamed
// message gives its prompt count before the reuse is known, so there it stays the whole prompt.
static std::string completion_usage(size_t prompt, int reused, size_t written) {
    return "\"usage\":{\"prompt_tokens\":" + std::to_string(prompt) +
           ",\"completion_tokens\":" + std::to_string(written) +
           ",\"total_tokens\":" + std::to_string(prompt + written) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(reused) + "}}";
}

static std::string response_usage(size_t prompt, int reused, size_t written) {
    return "\"usage\":{\"input_tokens\":" + std::to_string(prompt) +
           ",\"output_tokens\":" + std::to_string(written) +
           ",\"total_tokens\":" + std::to_string(prompt + written) +
           ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(reused) + "}}";
}

static std::string message_usage(size_t prompt, int reused, size_t written, bool stream) {
    const auto input = stream || !reused ? std::to_string(prompt) :
        std::to_string(prompt - reused) + ",\"cache_read_input_tokens\":" + std::to_string(reused);
    return "\"usage\":{\"input_tokens\":" + input + ",\"output_tokens\":" + std::to_string(written) + "}";
}

// Keep whole UTF-8 code points across streaming chunks (PR #163 parity)
static size_t finished_utf8_size(const std::string& buf) {
    size_t n = buf.size();
    size_t cut = n;
    // Walk back past up to 3 trailing continuation bytes (10xxxxxx)
    size_t i = n;
    while (i > 0 && n - i < 4 && (static_cast<unsigned char>(buf[i - 1]) & 0xC0u) == 0x80u) --i;
    if (i > 0) {
        unsigned char lead = static_cast<unsigned char>(buf[i - 1]);
        size_t need = 1;
        if ((lead & 0xE0u) == 0xC0u) need = 2;
        else if ((lead & 0xF0u) == 0xE0u) need = 3;
        else if ((lead & 0xF8u) == 0xF0u) need = 4;
        if (need > 1 && (n - (i - 1)) < need) cut = i - 1;
    }
    return cut;
}

static std::string take_finished_utf8(std::string& buf) {
    const size_t cut = finished_utf8_size(buf);
    std::string out = buf.substr(0, cut);
    buf.erase(0, cut);
    return out;
}

static bool is_tool_choice_none(const JsonValue& req) {
    const JsonValue* tc = req.find("tool_choice");
    if (!tc) return false;
    if (tc->is_string()) return tc->str_val == "none";
    if (tc->is_object()) {
        if (auto* ty = tc->find("type"); ty && ty->is_string()) return ty->str_val == "none";
    }
    return false;
}

// Full thinking-toggle precedence ignoring null / {} / {"effort": null} (PR #158 parity)
static bool resolve_enable_thinking(const JsonValue& req, bool default_on) {
    bool enabled = default_on;
    if (auto* et = req.find("enable_thinking"); et && et->is_bool()) enabled = et->bool_val;
    if (auto* th = req.find("thinking"); th && th->is_object()) {
        if (auto* ty = th->find("type"); ty && ty->is_string()) {
            if (ty->str_val == "disabled") enabled = false;
            else if (ty->str_val == "enabled") enabled = true;
        }
    }
    if (auto* re = req.find("reasoning_effort"); re && re->is_string() && !re->str_val.empty()) {
        enabled = (re->str_val != "none" && re->str_val != "disabled" && re->str_val != "off");
    }
    if (auto* r = req.find("reasoning"); r && r->is_object()) {
        if (auto* ef = r->find("effort"); ef && ef->is_string() && !ef->str_val.empty()) {
            enabled = (ef->str_val != "none" && ef->str_val != "disabled" && ef->str_val != "off");
        }
        if (auto* en = r->find("enabled"); en && en->is_bool()) enabled = en->bool_val;
    }
    if (auto* ctk = req.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (auto* et = ctk->find("enable_thinking"); et && et->is_bool()) enabled = et->bool_val;
    }
    return enabled;
}

static std::mutex g_engine_mu;
// A saved response includes a copy of the conversation so far. Bound both
// the number of conversations and their approximate size, as in hy41.
static std::mutex g_resp_mu;
static std::list<std::shared_ptr<const StoredResponse>> g_responses;
static size_t g_response_bytes = 0;

static void save_response(const std::string& id, StoredResponse r) {
    r.id = id;
    constexpr size_t max_bytes = 32 * 1024 * 1024;
    r.bytes = sizeof(r) + r.id.size() + r.serialized.size() +
              r.history.capacity() * sizeof(Tokenizer::ChatMessage);
    for (const auto& m : r.history) {
        r.bytes += m.role.size() + m.content.size() + m.reasoning_content.size() +
                   m.tool_calls_raw.size() + m.result_id.size() + m.call_ids.capacity() * sizeof(std::string);
        for (const auto& id : m.call_ids) r.bytes += id.size();
    }
    if (r.bytes > max_bytes) return;
    std::lock_guard<std::mutex> lk(g_resp_mu);
    while (g_responses.size() >= 256 || g_response_bytes + r.bytes > max_bytes) {
        g_response_bytes -= g_responses.back()->bytes;
        g_responses.pop_back();
    }
    g_response_bytes += r.bytes;
    g_responses.push_front(std::make_shared<StoredResponse>(std::move(r)));
}

// Hold the entry, not the store lock, while sending it to a client.
static std::shared_ptr<const StoredResponse> find_response(const std::string& id, bool erase = false) {
    std::lock_guard<std::mutex> lk(g_resp_mu);
    auto it = std::find_if(g_responses.begin(), g_responses.end(), [&](const auto& r) { return r->id == id; });
    if (it == g_responses.end()) return {};
    auto response = *it;
    if (erase) {
        g_response_bytes -= response->bytes;
        g_responses.erase(it);
    } else {
        g_responses.splice(g_responses.begin(), g_responses, it);
    }
    return response;
}

static std::atomic<uint64_t> g_id_seq{1};

static std::string gen_id(const char* pfx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llu-%lld", pfx,
                  static_cast<unsigned long long>(g_id_seq.fetch_add(1)),
                  static_cast<long long>(std::time(nullptr)));
    return buf;
}

// A saved id can come back to a different server with the same clock and request count.
static std::string new_response_id() {
    std::random_device rd;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "resp-%08x%08x%08x%08x", rd(), rd(), rd(), rd());
    return buf;
}

static bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    while (len > 0) {
        ssize_t w = ::send(fd, p, len, MSG_NOSIGNAL);
        if (w <= 0) { if (w < 0 && errno == EINTR) continue; return false; }
        p += w; len -= static_cast<size_t>(w);
    }
    return true;
}

static void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body, bool head_only = false, size_t sent = 0) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
                          "Access-Control-Allow-Methods: GET, POST, DELETE, HEAD, OPTIONS\r\n"
                          "Connection: close\r\n\r\n",
                          code, status, ctype, body.size());
    send_all(fd, hdr + sent, static_cast<size_t>(n) - sent);
    if (!head_only && !body.empty()) send_all(fd, body.data(), body.size());
}

// EOF alone cannot tell a complete stream from a shutdown mid-reply.
// On HTTP/1.1 only the last event carries the terminating zero chunk.
struct SseWriter {
    int fd;
    bool chunked = false;

    void start() const {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                          "Access-Control-Allow-Origin: *\r\nConnection: close\r\n";
        if (chunked) hdr += "Transfer-Encoding: chunked\r\n";
        hdr += "\r\n";
        send_all(fd, hdr.data(), hdr.size());
    }

    bool send(std::string_view data, bool last = false) const {
        if (!chunked) return send_all(fd, data.data(), data.size());
        if (data.empty() && !last) return true; // an empty chunk would end the stream
        char size[32];
        std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
        std::string chunk;
        chunk.reserve(data.size() + sizeof(size));
        chunk.append(size).append(data).append(last ? "\r\n0\r\n\r\n" : "\r\n");
        return send_all(fd, chunk.data(), chunk.size());
    }
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct LingTools {
    using Value = JsonValue;
    std::unordered_map<std::string, Value> params;
    std::unordered_set<std::string> selected, offered;
    bool parallel = true;

    // For a call without arguments the model sometimes writes a stray brace after the name.
    void trim_name(std::string& name) const {
        if (name.empty() || name.back() != '}' || offered.count(name)) return;
        const auto plain = name.substr(0, name.size() - 1);
        if (offered.count(plain)) name = plain;
    }

    // As in glm54_serve, use the schema to recover types, not to validate
    // the model's choice of function, required fields or argument values.
    using Types = std::unordered_set<std::string>;
    static void schema_types(const Value& s, const Value& root, Types& types,
                             std::unordered_set<const Value*>& visited) {
        if (!visited.insert(&s).second) return;
        if (visited.size() > 64) { types.insert("string"); return; }
        if (const auto* ref = s.find("$ref")) {
            const auto* at = json_fsm::CompiledSchema::resolve_ref(root, ref->str_val);
            if (at) schema_types(*at, root, types, visited);
            else types.insert("string");
            return;
        }
        if (const auto* t = s.find("type")) {
            if (t->is_string()) types.insert(t->str_val);
            for (const auto& item : t->arr_val) types.insert(item.str_val);
            return;
        }
        auto literal = [&](const Value& v) {
            types.insert(v.is_number() ? "number" : v.is_bool() ? "boolean" : v.is_null() ? "null" :
                         v.is_array() ? "array" : v.is_object() ? "object" : "string");
        };
        if (const auto* c = s.find("const")) literal(*c);
        if (const auto* en = s.find("enum")) for (const auto& x : en->arr_val) literal(x);
        for (const char* key : {"anyOf", "oneOf", "allOf"})
            if (const auto* opts = s.find(key))
                for (const auto& x : opts->arr_val) schema_types(x, root, types, visited);
    }

    // Whether a call with {} would miss an argument. A reference that can't be resolved counts as yes.
    static bool needs_argument(const Value& s, const Value& root, int& steps) {
        if (--steps < 0) return true;
        if (const auto* required = s.find("required"); required && !required->arr_val.empty()) return true;
        if (const auto* ref = s.find("$ref")) {
            const auto* at = json_fsm::CompiledSchema::resolve_ref(root, ref->str_val);
            if (!at || needs_argument(*at, root, steps)) return true;
        }
        auto needs = [&](const Value& x) { return needs_argument(x, root, steps); };
        if (const auto* all = s.find("allOf"); all && std::any_of(all->arr_val.begin(), all->arr_val.end(), needs)) return true;
        for (const char* key : {"anyOf", "oneOf"}) {
            const auto* any = s.find(key);
            if (any && !any->arr_val.empty() && std::all_of(any->arr_val.begin(), any->arr_val.end(), needs)) return true;
        }
        return false;
    }
    static bool needs_argument(const Value& params) {
        int steps = 64;
        return needs_argument(params, params, steps);
    }

    static std::string arg_json(const Value* params, const std::string& key, const std::string& text) {
        const std::string raw = json_fsm::valid_utf8(text);
        Value v;
        if (json_fsm::parse_json(raw, v) && !v.is_string()) {
            // A tool can add fields next to a reference. Look for a declared
            // field along the chain before treating the argument as an extra.
            const Value* p = nullptr;
            const Value* extras = nullptr;
            const auto* schema = params;
            for (int depth = 0; schema && depth < 64; ++depth) {
                if (const auto* props = schema->find("properties")) p = props->find(key);
                if (p) break;
                if (!extras && (schema->find("additionalProperties") || schema->find("patternProperties")))
                    extras = schema;
                const auto* ref = schema->find("$ref");
                if (!ref) break;
                schema = json_fsm::CompiledSchema::resolve_ref(*params, ref->str_val);
            }
            // The nearest pattern rule may cover an otherwise unknown key.
            if (!p && extras && !extras->find("patternProperties")) p = extras->find("additionalProperties");
            Types types;
            std::unordered_set<const Value*> visited;
            if (p) {
                schema_types(*p, *params, types, visited);
                if (types.empty() && p->find("$ref")) types.insert("string");
            }
            // An unconstrained argument can carry any JSON value. Preserve
            // ambiguous strings such as a digit-only account number.
            if (types.empty() || (v.is_null() && types.count("null"))) return raw;
            if (!types.count("string")) {
                if (v.is_bool() && types.count("boolean")) return raw;
                if (v.is_array() && types.count("array")) return raw;
                if (v.is_object() && types.count("object")) return raw;
                if (v.is_number() && types.count("number")) return raw;
                if (v.is_number() && types.count("integer") && std::isfinite(v.double_val) &&
                    std::trunc(v.double_val) == v.double_val) return raw;
            }
        }
        return "\"" + json_fsm::json_escape_str(raw) + "\"";
    }
};

// A delimiter may be a special token or ordinary bytes inside an argument.
// Keep the cursor across tokens and use the same rule on a complete reply.
struct ToolCallEnd {
    size_t pos;
    enum Part { Start, Body, Key, NeedValue, Value, Json, String, Escape, Invalid } part = Start;

    bool in_argument() const {
        return part == Key || part == Value || part == String || part == Escape;
    }

    size_t scan(const std::string& text) {
        while (pos < text.size()) {
            char c = text[pos++];
            if (part == Start) {
                if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
                part = c == '{' ? Json : Body;
            }
            if (part == Escape) { part = String; continue; }
            if (part == String) {
                if (c == '\\') part = Escape;
                if (c == '"') part = Json;
                continue;
            }
            if (part == Json && c == '"') { part = String; continue; }
            if (c != '>') continue;
            auto ends = [&](const char* tag) {
                size_t n = std::strlen(tag);
                return pos >= n && text.compare(pos - n, n, tag) == 0;
            };
            if (part == Key) {
                if (ends("</arg_key>")) part = NeedValue;
            } else if (part == NeedValue) {
                if (ends("<arg_value>")) part = Value;
            } else if (part == Value) {
                if (ends("</arg_value>")) part = Body;
            } else if (part == Body && ends("<arg_key>")) {
                part = Key;
            } else if (part == Body && ends("<arg_value>")) {
                part = Invalid; // no key, so the payload cannot safely become a call
            } else if (part != Invalid && ends("</tool_call>")) {
                return pos - 12;
            }
        }
        return std::string::npos;
    }
};

// Parse Ling-3.3 XML <tool_call>{name}\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>
// AND fallback JSON <tool_call>{"name":...,"arguments":...}</tool_call>
static void parse_think_and_tools(
    const std::string& raw, size_t content_start, bool allow_tools,
    std::string& out_reasoning, std::string& out_content,
    std::vector<ParsedToolCall>& out_tools, const LingTools* spec = nullptr)
{
    // A literal </think> can be ordinary text. Only the token callback knows the boundary.
    out_reasoning = raw.substr(0, content_start);
    const std::string rest = raw.substr(out_reasoning.size());

    if (!allow_tools) {
        out_content = rest;
        while (!out_content.empty() && (out_content[0] == '\n' || out_content[0] == '\r')) out_content.erase(0, 1);
        return;
    }

    // Extract <tool_call>...</tool_call>
    size_t pos = 0;
    while (true) {
        size_t s = rest.find("<tool_call>", pos);
        if (s == std::string::npos) { out_content += rest.substr(pos); break; }
        out_content += rest.substr(pos, s - pos);
        size_t e = ToolCallEnd{s + 11}.scan(rest);
        if (e == std::string::npos) { out_content += rest.substr(s); break; }
        std::string inner = rest.substr(s + 11, e - (s + 11));
        pos = e + 12;

        // Trim leading whitespace
        size_t t0 = inner.find_first_not_of(" \t\r\n");
        if (t0 == std::string::npos) continue;
        inner = inner.substr(t0);

        ParsedToolCall tc;
        tc.id = gen_id("call");
        if (!inner.empty() && inner[0] == '{') {
            JsonValue jv;
            if (parse_json(inner, jv) && jv.is_object()) {
                if (auto* nm = jv.find("name"); nm && nm->is_string()) tc.name = nm->str_val;
                if (auto* ag = jv.find("arguments")) tc.arguments_json = ag->is_string() ? ag->str_val : ag->to_json_literal();
                else tc.arguments_json = "{}";
            }
        } else {
            size_t nl = inner.find_first_of("\r\n<");
            tc.name = (nl == std::string::npos) ? inner : inner.substr(0, nl);
            while (!tc.name.empty() && (tc.name.back() == ' ' || tc.name.back() == '\t')) tc.name.pop_back();
            if (spec) spec->trim_name(tc.name);
            std::string args = "{";
            size_t kp = (nl == std::string::npos) ? inner.size() : nl;
            bool first = true;
            while (true) {
                size_t ks = inner.find("<arg_key>", kp);
                if (ks == std::string::npos) break;
                size_t ke = inner.find("</arg_key>", ks + 9);
                if (ke == std::string::npos) break;
                size_t vs = inner.find("<arg_value>", ke + 10);
                if (vs == std::string::npos) break;
                size_t ve = inner.find("</arg_value>", vs + 11);
                if (ve == std::string::npos) break;
                std::string k = inner.substr(ks + 9, ke - (ks + 9));
                std::string v = inner.substr(vs + 11, ve - (vs + 11));
                kp = ve + 12;
                if (!first) args.push_back(',');
                first = false;
                const JsonValue* params = nullptr;
                if (spec) {
                    auto it = spec->params.find(tc.name);
                    if (it != spec->params.end()) params = &it->second;
                }
                args += "\"" + json_escape_str(k) + "\":" + LingTools::arg_json(params, k, v);
            }
            args.push_back('}');
            tc.arguments_json = args;
        }
        if (tc.name.empty()) continue;
        if (spec && !spec->selected.empty() && !spec->selected.count(tc.name))
            out_content.append(rest, s, pos - s);
        else
            out_tools.push_back(std::move(tc));
    }
    // Trim leading newlines on content after </think>
    while (!out_content.empty() && (out_content[0] == '\n' || out_content[0] == '\r')) out_content.erase(0, 1);
}

static bool read_http_request(int fd, std::string& method, std::string& path, std::string& body, int& err_code, bool& http11) {
    err_code = 0;
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) { if (!raw.empty()) err_code = 400; return false; }
        raw.append(buf, static_cast<size_t>(r));
        if (raw.size() > 256 * 1024) { err_code = 413; return false; }
        hdr_end = raw.find("\r\n\r\n");
    }
    std::string hdrs = raw.substr(0, hdr_end);
    body = raw.substr(hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) { err_code = 400; return false; }
    http11 = hdrs.compare(sp2 + 1, 8, "HTTP/1.1") == 0;
    method = hdrs.substr(0, sp1);
    path   = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);

    size_t content_len = 0;
    bool has_length = false, chunked = false;
    err_code = 400;
    std::transform(hdrs.begin(), hdrs.end(), hdrs.begin(), [](unsigned char c) { return std::tolower(c); });
    std::istringstream headers(hdrs);
    std::string line;
    std::getline(headers, line);
    while (std::getline(headers, line)) {
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const auto key = line.substr(0, colon);
        const size_t start = line.find_first_not_of(" \t", colon + 1);
        const auto value = start == std::string::npos ? "" : line.substr(start, line.find_last_not_of(" \t\r") - start + 1);
        if (key == "content-length") {
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) return false;
            const auto len = std::strtoull(value.c_str(), nullptr, 10);
            if (len > kMaxBodyBytes) { err_code = 413; return false; }
            if (has_length && len != content_len) return false;
            content_len = len;
            has_length = true;
        } else if (key == "transfer-encoding") {
            if (chunked || value != "chunked") return false;
            chunked = true;
        }
    }
    if (!chunked) {
        if (!has_length) return true; // GET or an already buffered legacy request
        if (body.size() > content_len) body.resize(content_len); // some clients send a line break after it
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
            if (n <= 0) return false;
            body.append(buf, static_cast<size_t>(n));
        }
        return true;
    }
    if (has_length) return false;

    // Keep only unread wire data. The limit applies to the decoded body across all chunks.
    std::string wire;
    wire.swap(body);
    size_t pos = 0;
    auto more = [&]() {
        wire.erase(0, pos);
        pos = 0;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        wire.append(buf, static_cast<size_t>(n));
        return true;
    };
    auto read_line = [&]() {
        size_t end;
        while ((end = wire.find("\r\n", pos)) == std::string::npos)
            if (wire.size() - pos > 8192 || !more()) return false;
        if (end - pos > 8192) return false;
        line.assign(wire, pos, end - pos);
        pos = end + 2;
        return true;
    };
    while (read_line()) {
        auto hex = line.substr(0, line.find(';'));
        hex.resize(hex.find_last_not_of(" \t") + 1);
        if (hex.empty() || hex.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return false;
        const auto n = std::strtoull(hex.c_str(), nullptr, 16);
        if (n > kMaxBodyBytes - body.size()) { err_code = 413; return false; }
        if (!n) {
            size_t trailers = 0;
            while (read_line()) {
                if (line.empty()) return true;
                trailers += line.size() + 2;
                if (trailers > 256 * 1024 || line.find(':') == std::string::npos) return false;
            }
            return false;
        }
        size_t left = static_cast<size_t>(n);
        while (left) {
            if (wire.size() == pos && !more()) return false;
            const size_t take = std::min(left, wire.size() - pos);
            body.append(wire, pos, take);
            pos += take;
            left -= take;
        }
        while (wire.size() - pos < 2) if (!more()) return false;
        if (wire.compare(pos, 2, "\r\n") != 0) return false;
        pos += 2;
    }
    return false;
}

static std::string extract_msg_text(const JsonValue* cv) {
    if (!cv) return "";
    if (cv->is_string()) return cv->str_val;
    if (cv->is_array()) {
        std::string out;
        for (const auto& it : cv->arr_val) {
            if (it.is_object()) {
                if (auto* t = it.find("text"); t && t->is_string()) out += t->str_val;
            }
        }
        return out;
    }
    return "";
}

// The template uses tojson(ensure_ascii=False) for non-string arguments.
static std::string argument_json(const json_fsm::JsonValue& v) {
    if (!v.is_object() && !v.is_array()) return v.to_json_literal();
    std::string s = v.is_object() ? "{" : "[";
    for (const auto& kv : v.obj_val) {
        if (s.size() > 1) s += ", ";
        s += "\"" + json_fsm::json_escape_str(kv.first) + "\": " + argument_json(kv.second);
    }
    for (const auto& item : v.arr_val) {
        if (s.size() > 1) s += ", ";
        s += argument_json(item);
    }
    return s + (v.is_object() ? "}" : "]");
}

using ChatMessage = Tokenizer::ChatMessage;

static std::string field(const JsonValue& obj, const char* key) {
    const auto* v = obj.find(key);
    return v && v->is_string() ? v->str_val : "";
}

static std::string call_id(const JsonValue& obj, const char* key) {
    const auto* v = obj.find(key);
    return v && (v->is_int() || (v->is_string() && !v->str_val.empty())) ? v->to_json_literal() : "";
}

static void append_call(ChatMessage& msg, const JsonValue& call) {
    const auto* fn = call.find("function");
    if (!fn) fn = &call;
    const auto name = field(*fn, "name");
    if (name.empty()) return;
    const auto* args = fn->find("arguments");
    if (!args) args = fn->find("input");
    JsonValue decoded;
    if (args && args->is_string() && parse_json(args->str_val, decoded)) args = &decoded;
    msg.call_ids.push_back(call_id(call, call.find("call_id") ? "call_id" : "id"));
    if (!msg.tool_calls_raw.empty()) msg.tool_calls_raw += '\n';
    msg.tool_calls_raw += "<tool_call>" + name;
    if (args) for (const auto& kv : args->obj_val) {
        msg.tool_calls_raw += "\n<arg_key>" + kv.first + "</arg_key>\n<arg_value>" +
            (kv.second.is_string() ? kv.second.str_val : argument_json(kv.second)) + "</arg_value>";
    }
    msg.tool_calls_raw += "\n</tool_call>";
}

static void append_history(std::vector<ChatMessage>& history, const JsonValue& m, bool messages) {
    const auto type = field(m, "type");
    if (type == "function_call") {
        if (history.empty() || history.back().role != "assistant")
            history.push_back({"assistant", "", "", ""});
        append_call(history.back(), m);
        return;
    }
    if (type == "function_call_output") {
        history.push_back({"tool", extract_msg_text(m.find("output")), "", "", {}, call_id(m, "call_id")});
        return;
    }
    const auto role = field(m, "role");
    const auto* body = m.find("content");
    // One assistant turn can have text both before and after a call.
    if (type == "message" && role == "assistant" && !history.empty() &&
        history.back().role == "assistant" && !history.back().call_ids.empty()) {
        history.back().content += extract_msg_text(body);
        return;
    }
    ChatMessage msg{role.empty() ? "user" : role, extract_msg_text(body), field(m, "reasoning_content"), ""};
    if (msg.role == "developer") msg.role = "system";
    if (const auto* calls = m.find("tool_calls"))
        for (const auto& call : calls->arr_val) append_call(msg, call);
    if (msg.role == "tool") msg.result_id = call_id(m, "tool_call_id");
    if (!messages && role == "assistant") {
        if (const auto* rc = m.find("reasoning_content"); !rc || rc->is_null()) {
            const auto* thought = m.find("thinking");
            msg.reasoning_content = field(m, thought && !thought->is_null() ? "thinking" : "reasoning");
            // A client can send the thought at the start of the text too. Take it from there, or it would be
            // in the prompt twice. A later </think> is part of the answer.
            const size_t open = msg.content.find_first_not_of(" \t\r\n"), close = msg.content.find("</think>");
            if (!msg.reasoning_content.empty() && close != std::string::npos && msg.content.compare(open, 7, "<think>") == 0) {
                msg.reasoning_content = msg.content.substr(open + 7, close - open - 7);
                msg.content.erase(0, close + 8);
                msg.content.erase(0, msg.content.find_first_not_of('\n'));
                msg.split = true;
            }
        }
    }
    if (messages && body && body->is_array()) {
        bool result = false;
        for (const auto& part : body->arr_val) {
            const auto kind = field(part, "type");
            if (kind == "tool_use" && msg.role == "assistant") append_call(msg, part);
            if (kind == "thinking" && msg.role == "assistant") msg.reasoning_content += field(part, "thinking");
            if (kind == "tool_result" && msg.role == "user") {
                history.push_back({"tool", extract_msg_text(part.find("content")), "", "",
                                   {}, call_id(part, "tool_use_id")});
                result = true;
            }
        }
        if (result && msg.content.empty()) return;
    }
    history.push_back(std::move(msg));
}

// A wrong value is refused, not replaced by the default in silence. null means the default.
static std::string bad_number(const JsonValue& j) {
    auto check = [&](const char* key, double lo, double hi, bool whole) -> std::string {
        const auto* v = j.find(key);
        if (!v || v->is_null()) return {};
        const double x = v->double_val;
        if (v->is_number() && x >= lo && x <= hi && (!whole || x == std::trunc(x))) return {};
        char msg[96];
        std::snprintf(msg, sizeof(msg), hi < 1e9 ? "%s must be a%s number from %g to %g" : "%s must be a%s number of at least %g",
                      key, whole ? " whole" : "", lo, hi);
        return msg;
    };
    std::string err = check("temperature", 0, 1e30, false);
    if (err.empty()) err = check("top_p", 0, 1, false);
    for (const char* key : {"top_k", "max_tokens", "max_completion_tokens", "max_output_tokens"})
        if (err.empty()) err = check(key, -1, 1e30, true);
    return err;
}

static void parse_common_sampling(const JsonValue& j, SamplingParams& sp, std::vector<std::string>& stop_strs) {
    if (auto* v = j.find("temperature"); v && v->is_number()) sp.temperature = static_cast<float>(v->is_int() ? v->int_val : v->double_val);
    if (auto* v = j.find("top_p");       v && v->is_number()) sp.top_p = static_cast<float>(v->is_int() ? v->int_val : v->double_val);
    if (auto* v = j.find("top_k");       v && v->is_number()) sp.top_k = static_cast<int>(std::clamp(v->double_val, -1.0, double(INT32_MAX)));
    if (auto* v = j.find("seed"); v && v->is_int()) {
        // The signed JSON value saturates above INT64_MAX. Read the original digits.
        const auto& raw = v->str_val;
        if (std::from_chars(raw.data(), raw.data() + raw.size(), sp.seed).ec != std::errc{})
            sp.seed = static_cast<uint64_t>(v->int_val);
    }
    // Keep large limits from wrapping before the prompt's remaining space is known.
    for (const char* key : {"max_tokens", "max_completion_tokens", "max_output_tokens"}) {
        if (auto* v = j.find(key); v && v->is_number())
            sp.max_tokens = static_cast<int>(std::clamp(v->double_val, -1.0, double(INT32_MAX)));
    }
    if (auto* v = j.find("repetition_penalty"); v && v->is_number()) sp.repetition_penalty = static_cast<float>(v->is_int() ? v->int_val : v->double_val);
    if (auto* v = j.find("presence_penalty");   v && v->is_number()) sp.presence_penalty   = static_cast<float>(v->is_int() ? v->int_val : v->double_val);
    if (auto* v = j.find("frequency_penalty");  v && v->is_number()) sp.frequency_penalty  = static_cast<float>(v->is_int() ? v->int_val : v->double_val);
    auto add_stops = [&](const JsonValue* sv) {
        if (!sv) return;
        if (sv->is_string() && !sv->str_val.empty()) stop_strs.push_back(sv->str_val);
        else if (sv->is_array()) {
            for (const auto& it : sv->arr_val) if (it.is_string() && !it.str_val.empty()) stop_strs.push_back(it.str_val);
        }
    };
    add_stops(j.find("stop"));
    add_stops(j.find("stop_sequences"));
}

// Only a match touching the new piece can be new. Return the end of
// the safe-to-stream prefix, holding back any unfinished stop string. A
// buffered reply has no use for it, and looking for it on every token is slow.
static size_t append_piece(std::string& text, const std::string& piece,
                           const std::vector<std::string>& stops, std::string& matched,
                           size_t released = 0, bool streaming = false) {
    const size_t old = text.size();
    text += piece;
    size_t cut = text.size(), safe = cut;
    for (const auto& stop : stops) {
        const size_t start = old >= stop.size() ? old - stop.size() + 1 : 0;
        const size_t hit = text.find(stop, std::max(start, released));
        if (hit < cut) {
            cut = hit;
            matched = stop;
        }
        for (size_t n = streaming ? std::min(text.size() - released, stop.size() - 1) : 0; n; --n) {
            if (text.compare(text.size() - n, n, stop, 0, n) == 0) {
                safe = std::min(safe, text.size() - n);
                break;
            }
        }
    }
    if (!matched.empty()) text.resize(cut);
    return matched.empty() ? safe : cut;
}

// Compile JSON Schema FSM (if response_format / text.format requests json_object or json_schema)
static std::shared_ptr<CompiledSchema> maybe_compile_schema(const JsonValue& j, std::string* err) {
    const JsonValue* rf = j.find("response_format");
    if (!rf || rf->is_null()) {
        // An explicit null used to hide even unsupported formats. Keep those requests accepted.
        if (rf) err = nullptr;
        if (auto* tx = j.find("text"); tx && tx->is_object()) rf = tx->find("format");
    }
    if (!rf || !rf->is_object()) return nullptr;
    const JsonValue* ty = rf->find("type");
    if (!ty || !ty->is_string()) return nullptr;
    std::string schema_str;
    if (ty->str_val == "json_object") {
        schema_str = "{\"type\":\"object\"}";
    } else if (ty->str_val == "json_schema") {
        const JsonValue* sc = rf->find("schema");
        if (!sc) {
            if (auto* js = rf->find("json_schema"); js && js->is_object()) sc = js->find("schema");
        }
        if (sc && sc->is_object()) schema_str = sc->to_json_literal();
    }
    if (schema_str.empty()) return nullptr;
    auto cs = std::make_shared<CompiledSchema>();
    if (!CompiledSchema::compile(schema_str, *cs, err)) return nullptr;
    return cs;
}

// For Messages, start blocks lazily. A tool-only reply
// needs no text placeholder, even when it follows a thinking block.
struct MessageBlocks {
    const std::string& rid;
    bool stream;
    size_t index = 0, sent = 0;
    std::string events, output;

    MessageBlocks(const std::string& id, bool streaming) : rid(id), stream(streaming) {}

    void event(const std::string& kind, const std::string& fields = {}) {
        const auto type = "content_block_" + kind;
        events += "event: " + type + "\ndata: {\"type\":\"" + type + "\",\"index\":" +
                std::to_string(index) + fields + "}\n\n";
        if (kind == "stop") ++index;
    }
    void append(const std::string& block) {
        if (index) output += ',';
        output += block;
        ++index;
    }
    void start_text(bool thinking) {
        event("start", thinking ?
            ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}" :
            ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}");
    }
    void delta(const std::string& text, bool thinking) {
        if (text.empty()) return;
        if (!sent) start_text(thinking);
        event("delta", std::string(thinking ? ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" :
                                             ",\"delta\":{\"type\":\"text_delta\",\"text\":\"") +
                       json_escape_str(text) + "\"}");
        sent += text.size();
    }
    void close_text() {
        if (sent) event("stop");
        sent = 0;
    }
    void text(const std::string& value, bool thinking, bool) {
        if (stream) {
            delta(value.substr(sent), thinking);
            close_text();
        } else if (!value.empty()) {
            append(std::string(thinking ? "{\"type\":\"thinking\",\"signature\":\"\",\"thinking\":\"" :
                                          "{\"type\":\"text\",\"text\":\"") + json_escape_str(value) + "\"}");
        }
    }
    void tool(const ParsedToolCall& call) {
        const auto head = "{\"type\":\"tool_use\",\"id\":\"toolu_" + rid + "_" + std::to_string(index) +
                          "\",\"name\":\"" + json_escape_str(call.name) + "\",\"input\":";
        if (!stream) return append(head + call.arguments_json + "}");
        event("start", ",\"content_block\":" + head + "{}}");
        event("delta", ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                       json_escape_str(call.arguments_json) + "\"}");
        event("stop");
    }
};

// Responses items have the same IDs and order on the wire, in the final
// object and in storage. A message starts only when there is visible text.
struct ResponseItems {
    ResponseItems(const std::string& id, bool streaming) : rid(id), stream(streaming) {}
    const std::string& rid;
    bool stream;
    size_t index = 0, sequence = 0, sent = 0;
    std::string output, events, reasoning;

    void event(const std::string& type, const std::string& fields) {
        if (!stream) return;
        events += "event: response." + type + "\ndata: {\"type\":\"response." + type +
                  "\",\"sequence_number\":" + std::to_string(sequence++) + "," + fields + "}\n\n";
    }

    std::string position() const { return "\"output_index\":" + std::to_string(index); }
    std::string message_id() const { return "msg_" + rid + "_" + std::to_string(index); }
    std::string text_ref() const {
        return position() + ",\"item_id\":\"" + message_id() + "\",\"content_index\":0";
    }
    void done(const std::string& item) {
        event("output_item.done", position() + ",\"item\":" + item);
        if (index) output += ',';
        ++index;
        output += item;
    }

    void start_text() {
        event("output_item.added", position() + ",\"item\":{\"type\":\"message\",\"id\":\"" +
              message_id() + "\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}");
        event("content_part.added", text_ref() +
              ",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
    }
    void delta(const std::string& text, bool thinking = false) {
        if (thinking || !stream || text.empty()) return;
        if (!sent) start_text();
        event("output_text.delta", text_ref() + ",\"logprobs\":[],\"delta\":\"" + json_escape_str(text) + "\"");
        sent += text.size();
    }

    void text(const std::string& text, bool thinking, bool cut) {
        if (thinking) {
            reasoning += text;
            return;
        }
        if (text.empty()) return;
        if (stream) delta(text.substr(sent));
        const auto escaped = json_escape_str(text);
        const auto part = "{\"type\":\"output_text\",\"text\":\"" + escaped + "\",\"annotations\":[]}";
        event("output_text.done", text_ref() + ",\"logprobs\":[],\"text\":\"" + escaped + "\"");
        event("content_part.done", text_ref() + ",\"part\":" + part);
        done("{\"id\":\"" + message_id() + "\",\"type\":\"message\",\"status\":\"" +
             (cut ? "incomplete" : "completed") + "\",\"role\":\"assistant\",\"content\":[" + part + "]}");
        sent = 0;
    }

    void tool(const ParsedToolCall& call) {
        const auto key = rid + "_" + std::to_string(index);
        const auto name = "\"name\":\"" + json_escape_str(call.name) + "\"";
        const auto args = "\"" + json_escape_str(call.arguments_json) + "\"";
        const auto head = "{\"type\":\"function_call\",\"id\":\"fc_" + key +
                          "\",\"call_id\":\"call_" + key + "\"," + name;
        const auto ref = position() + ",\"item_id\":\"fc_" + key + "\",";
        event("output_item.added", position() + ",\"item\":" + head +
              ",\"status\":\"in_progress\",\"arguments\":\"\"}");
        event("function_call_arguments.delta", ref + "\"delta\":" + args);
        event("function_call_arguments.done", ref + name + ",\"arguments\":" + args);
        const auto item = head + ",\"status\":\"completed\",\"arguments\":" + args + "}";
        done(item);
    }
};

static void handle_client(int fd, Ling33Engine& engine, const Tokenizer& tok,
                          const VocabIndex& vidx, BitmaskLruCache& bitmask_lru,
                          const ServerConfig& cfg)
{
    std::string method, path, body;
    int err_code = 0;
    SseWriter sse{fd};
    if (!read_http_request(fd, method, path, body, err_code, sse.chunked)) {
        if (err_code == 413) send_http(fd, 413, "Payload Too Large", "application/json", "{\"error\":\"payload exceeds 32 MiB limit\"}");
        else if (err_code == 400) send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"malformed HTTP request\"}");
        ::close(fd);
        return;
    }

    const bool is_head = (method == "HEAD");
    if (method == "OPTIONS") { send_http(fd, 204, "No Content", "text/plain", ""); ::close(fd); return; }

    if ((method == "GET" || is_head) && (path == "/health" || path == "/v1/health")) {
        send_http(fd, 200, "OK", "application/json", "{\"status\":\"ok\",\"engine\":\"ling33\"}", is_head);
        ::close(fd); return;
    }
    if ((method == "GET" || is_head) && path == "/v1/models") {
        std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape_str(cfg.model_name) +
                           "\",\"object\":\"model\",\"owned_by\":\"janght-cuda\"}]}";
        send_http(fd, 200, "OK", "application/json", resp, is_head);
        ::close(fd); return;
    }

    // GET / DELETE /v1/responses/{id}
    if (path.rfind("/v1/responses/", 0) == 0 && (method == "GET" || method == "DELETE")) {
        std::string rid = path.substr(14);
        auto saved = find_response(rid, method == "DELETE");
        if (!saved) {
            send_http(fd, 404, "Not Found", "application/json", "{\"error\":\"response not found\"}");
            ::close(fd); return;
        }
        if (method == "DELETE") {
            send_http(fd, 200, "OK", "application/json", "{\"id\":\"" + json_escape_str(rid) + "\",\"deleted\":true}");
            ::close(fd); return;
        }
        send_http(fd, 200, "OK", "application/json", saved->serialized);
        ::close(fd); return;
    }

    if (method != "POST") {
        send_http(fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method not allowed\"}");
        ::close(fd); return;
    }

    JsonValue req;
    std::string jerr;
    if (!parse_json(body, req, &jerr) || !req.is_object()) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid JSON: " + json_escape_str(jerr) + "\"}");
        ::close(fd); return;
    }

    const auto* n = req.find("n");
    if ((path == "/v1/chat/completions" || path == "/v1/completions") &&
        n && !n->is_null() && (!n->is_number() || n->double_val != 1)) {
        send_http(fd, 400, "Bad Request", "application/json",
                  R"({"error":{"type":"invalid_request_error","message":"Only n=1 is supported"}})");
        ::close(fd); return;
    }

    if (const auto err = bad_number(req); !err.empty()) {
        send_http(fd, 400, "Bad Request", "application/json", R"({"error":{"type":"invalid_request_error","message":")" + err + "\"}}");
        ::close(fd); return;
    }

    SamplingParams sp = cfg.sampling;
    sp.max_tokens = -1; // left out: up to the context limit
    std::vector<std::string> stop_strs;
    parse_common_sampling(req, sp, stop_strs);
    const bool stream = (req.find("stream") && req.find("stream")->is_bool() && req.find("stream")->bool_val);

    bool aborted_disconnect = false, probed = false;
    // EOF can also mean shutdown(SHUT_WR). Probe once with real response
    // bytes and let a later piece see the reset. Never wait for an ACK.
    sp.cancel_prefill = [&] {
        pollfd p{fd, static_cast<short>(probed ? 0 : POLLIN | POLLOUT), 0};
        if (::poll(&p, 1, 0) <= 0) return false;
        if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) aborted_disconnect = true;
        else if ((p.revents & POLLIN) && (p.revents & POLLOUT)) {
            char c;
            if (::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) {
                probed = true;
                aborted_disconnect = !(stream ? sse.send(":\n\n") : send_all(fd, "H", 1));
            }
        }
        return aborted_disconnect;
    };
    auto send_json = [&](const std::string& body) {
        // A non-streaming probe already sent the H of HTTP/1.1.
        send_http(fd, 200, "OK", "application/json", body, false, probed ? 1 : 0);
    };

    std::string schema_err;
    auto schema = maybe_compile_schema(req, &schema_err);
    if (!schema_err.empty()) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid JSON schema: " + json_escape_str(schema_err) + "\"}");
        ::close(fd); return;
    }

    bool enable_thinking = resolve_enable_thinking(req, cfg.enable_thinking);
    if (schema) enable_thinking = false; // direct clean JSON under structured output!

    // Handle /v1/completions (raw prompt, supports echo + max_tokens:0, TP=2 safe!)
    if (path == "/v1/completions") {
        // The API also takes a list with one text, or the token IDs themselves.
        const auto* pv = req.find("prompt");
        if (pv && pv->is_array() && pv->arr_val.size() == 1 && !pv->arr_val[0].is_number()) pv = &pv->arr_val[0];
        std::string prompt;
        std::vector<int32_t> pids;
        bool prompt_ok = true;
        if (pv && pv->is_string()) {
            prompt = pv->str_val;
            pids = tok.encode(prompt);
        } else if (pv && pv->is_array() && !pv->arr_val.empty()) {
            for (const auto& id : pv->arr_val) {
                prompt_ok = id.is_number() && id.double_val >= 0 && id.double_val < kVocab && std::trunc(id.double_val) == id.double_val;
                if (!prompt_ok) break;
                pids.push_back(static_cast<int32_t>(id.double_val));
            }
            if (prompt_ok) prompt = tok.decode(pids, false);
        } else {
            prompt_ok = false;
        }
        if (!prompt_ok) {
            send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"prompt must be one text or one list of token IDs\"}");
            ::close(fd); return;
        }
        if (static_cast<int>(pids.size()) >= engine.max_seq_len()) {
            send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"prompt exceeds max_seq_len\"}");
            ::close(fd); return;
        }
        const int rem_ctx = engine.max_seq_len() - static_cast<int>(pids.size());
        sp.max_tokens = (sp.max_tokens < 0) ? rem_ctx : std::min(sp.max_tokens, rem_ctx);
        const bool echo = (req.find("echo") && req.find("echo")->is_bool() && req.find("echo")->bool_val);
        std::vector<int32_t> out_ids;
        std::string generated, stop;
        const std::string head = "{\"id\":\"" + gen_id("cmpl") + "\",\"object\":\"text_completion\",\"created\":" +
                                 std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                                 "\",\"choices\":[{\"text\":\"";
        size_t released = 0;
        std::string utf8 = stream && echo ? prompt : "";
        auto release_to = [&](size_t end) {
            utf8.append(generated, released, end - released);
            released = end;
            const auto piece = take_finished_utf8(utf8);
            if (piece.empty()) return true;
            const std::string ev = "data: " + head + json_escape_str(valid_utf8(piece)) +
                                   "\",\"index\":0,\"finish_reason\":null}]}\n\n";
            return sse.send(ev);
        };
        if (stream) {
            sse.start();
            if (!release_to(0)) { ::close(fd); return; } // echo is outside stop matching
        }
        StepTiming tm{};
        {
            std::unique_lock<std::mutex> lk(g_engine_mu, std::defer_lock);
            if (engine.max_batch_size() <= 1) lk.lock();
            if (sp.cancel_prefill()) { ::close(fd); return; }
            engine.generate(pids, sp, out_ids, &tm, [&](int32_t id) -> bool {
                if (sp.cancel_prefill()) return false;
                if ((stream || !stop_strs.empty()) && !tok.is_special(id)) {
                    const size_t safe = append_piece(generated, tok.decode_token(id), stop_strs, stop, released, stream);
                    if (stream && !release_to(safe)) aborted_disconnect = true;
                }
                return !aborted_disconnect && stop.empty();
            });
        }
        if (aborted_disconnect) { ::close(fd); return; }
        const bool cut = stop.empty() && (out_ids.empty() || !is_stop_token(out_ids.back())) &&
                         static_cast<int>(out_ids.size()) >= sp.max_tokens;
        std::string txt;
        if (stream) {
            // A possible stop prefix at the end was ordinary text after all.
            if (!release_to(generated.size())) { ::close(fd); return; }
        } else {
            txt = (echo ? prompt : "") + (stop_strs.empty() ? tok.decode(out_ids, true) : generated);
            txt.resize(finished_utf8_size(txt));
            txt = valid_utf8(txt);
        }
        std::string resp = head + json_escape_str(txt) + "\",\"index\":0,\"finish_reason\":\"" + (cut ? "length" : "stop") + "\"}]," +
                           completion_usage(pids.size(), tm.cached_tokens, out_ids.size()) + "}";
        if (stream) {
            resp = "data: " + resp + "\n\ndata: [DONE]\n\n";
            sse.send(resp, true);
        } else send_json(resp);
        ::close(fd); return;
    }

    // Build messages list for /v1/chat/completions, /v1/responses, /v1/messages
    std::string_view messages_path = path;
    constexpr std::string_view prefix = "/anthropic";
    if (messages_path.substr(0, prefix.size()) == prefix) messages_path.remove_prefix(prefix.size());
    if (!messages_path.empty() && messages_path.back() == '/') messages_path.remove_suffix(1);
    const bool count_tokens = messages_path == "/v1/messages/count_tokens";
    const bool is_anthropic = count_tokens || messages_path == "/v1/messages";
    const bool is_responses = (path == "/v1/responses");
    const bool store_resp   = !(req.find("store") && req.find("store")->is_bool() && !req.find("store")->bool_val);
    std::vector<Tokenizer::ChatMessage> msgs;
    std::vector<Tokenizer::ChatMessage> history_msgs; // clean turn history without per-call `instructions` (PR #172)

    if (is_responses) {
        if (auto* prev = req.find("previous_response_id"); prev && prev->is_string() && !prev->str_val.empty()) {
            auto saved = find_response(prev->str_val);
            if (!saved) {
                send_http(fd, 404, "Not Found", "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\",\"message\":\"previous_response_id not found\"}}");
                ::close(fd); return;
            }
            history_msgs = saved->history;
        }
        if (auto* inp = req.find("input")) {
            if (inp->is_string()) history_msgs.push_back({"user", inp->str_val, "", ""});
            else if (inp->is_array()) {
                std::unordered_set<std::string> answered;
                for (const auto& it : inp->arr_val) {
                    if (field(it, "type") != "function_call_output") continue;
                    const auto id = call_id(it, "call_id");
                    if (!id.empty()) answered.insert(id);
                }
                std::string reasoning;
                for (const auto& it : inp->arr_val) {
                    if (!it.is_object()) continue;
                    const auto type = field(it, "type");
                    // Join explicit thought text to the next answer or call. An opaque
                    // item between parallel calls must not start a new turn.
                    if (type == "reasoning") {
                        reasoning += extract_msg_text(it.find("content"));
                        continue;
                    }
                    // Keep a cut call only if the client sent a result for it.
                    if (type == "function_call" && field(it, "status") == "incomplete" &&
                        !answered.count(call_id(it, "call_id"))) continue;
                    append_history(history_msgs, it, false);
                    auto& turn = history_msgs.back();
                    if (turn.role == "assistant") turn.reasoning_content += reasoning;
                    reasoning.clear();
                }
            }
        }
        if (auto* ins = req.find("instructions"); ins && ins->is_string() && !ins->str_val.empty()) {
            msgs.push_back({"system", ins->str_val, "", ""});
        }
        msgs.insert(msgs.end(), history_msgs.begin(), history_msgs.end());
    } else {
        if (is_anthropic) {
            if (auto* sy = req.find("system")) msgs.push_back({"system", extract_msg_text(sy), "", ""});
        }
        if (auto* mv = req.find("messages"); mv && mv->is_array()) {
            for (const auto& m : mv->arr_val) {
                if (m.is_object()) append_history(msgs, m, is_anthropic);
            }
        }
    }

    if (msgs.empty()) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"messages/input cannot be empty\"}");
        ::close(fd); return;
    }

    bool allow_tools = !is_tool_choice_none(req);
    LingTools spec;
    if (const auto* p = req.find("parallel_tool_calls"); p && p->is_bool()) spec.parallel = p->bool_val;
    std::string tools_json;
    bool must_call = false;
    if (allow_tools) {
        const auto* choice = req.find("tool_choice");
        if (is_anthropic && choice) {
            const auto* single = choice->find("disable_parallel_tool_use");
            if (single && single->is_bool() && single->bool_val) spec.parallel = false;
        }
        const auto* selected = choice ? choice->find("function") : nullptr;
        const auto name = selected ? field(*selected, "name") : (choice ? field(*choice, "name") : "");
        if (!name.empty() && (field(*choice, "type") == "function" || field(*choice, "type") == "tool"))
            spec.selected.insert(name);
        must_call = !spec.selected.empty();
        if (choice) must_call |= choice->str_val == "required" || (is_anthropic && field(*choice, "type") == "any");
        const auto* allowed = choice && field(*choice, "type") == "allowed_tools" ? choice->find("tools") : nullptr;
        // Chat wraps the list in allowed_tools. Responses puts it on the choice itself.
        if (!allowed && choice && field(*choice, "type") == "allowed_tools") {
            if (const auto* nested = choice->find("allowed_tools")) allowed = nested->find("tools");
        }
        if (allowed && allowed->is_array() && !is_anthropic) {
            const auto* nested = choice->find("allowed_tools");
            must_call = field(nested ? *nested : *choice, "mode") == "required";
            auto function_name = [](const JsonValue& tool) -> std::string {
                if (const auto type = field(tool, "type"); !type.empty() && type != "function") return {};
                const auto* fn = tool.find("function");
                return field(fn ? *fn : tool, "name");
            };
            std::unordered_set<std::string> names;
            for (const auto& item : allowed->arr_val) names.insert(function_name(item));
            // Keep the prompt, the Responses tools field and the reply parser in sync.
            for (auto& [key, list] : req.obj_val) if (key == "tools") {
                auto& tools = list.arr_val;
                tools.erase(std::remove_if(tools.begin(), tools.end(), [&](const auto& tool) {
                    const auto n = function_name(tool);
                    if (n.empty() || !names.count(n)) return true;
                    spec.selected.insert(n);
                    return false;
                }), tools.end());
            }
            allow_tools = !spec.selected.empty();
        }
        if (const auto* tv = req.find("tools")) for (const auto& tool : tv->arr_val) {
            if (is_anthropic || (is_responses && !tool.find("function"))) {
                // Convert flat declarations to the template's chat form.
                if (is_anthropic ? !tool.find("input_schema") : field(tool, "type") != "function") continue;
                const auto n = field(tool, "name");
                if (n.empty() || (!name.empty() && name != n)) continue;
                spec.offered.insert(n);
                auto fn = tool;
                auto& fields = fn.obj_val;
                fields.erase(std::remove_if(fields.begin(), fields.end(),
                    [](const auto& kv) { return kv.first == "type"; }), fields.end());
                if (is_anthropic) {
                    fields.erase(std::remove_if(fields.begin(), fields.end(), [](const auto& kv) {
                        return kv.first != "name" && kv.first != "description" && kv.first != "input_schema";
                    }), fields.end());
                    for (auto& kv : fields) if (kv.first == "input_schema") kv.first = "parameters";
                }
                if (const auto* p = fn.find("parameters")) spec.params[n] = *p;
                if (!tools_json.empty()) tools_json += '\n';
                tools_json += "{\"type\": \"function\", \"function\": " + argument_json(fn) + "}";
                continue;
            }
            if (const auto* fn = tool.find("function")) {
                auto n = field(*fn, "name");
                if (!name.empty() && name != n) continue;
                spec.offered.insert(n);
                if (const auto* p = fn->find("parameters")) spec.params[n] = *p;
            }
            if (!tools_json.empty()) tools_json += '\n';
            tools_json += argument_json(tool);
        }
    }

    // The template has no word for a required call. Said last, so that the saved chat before it can be reused.
    must_call = must_call && !tools_json.empty();
    if (must_call)
        msgs.push_back({"system", "You MUST call at least one tool in your next response.", "", ""});

    const auto* kwargs = req.find("chat_template_kwargs");
    const auto* keep = kwargs ? kwargs->find("preserve_thinking") : nullptr;
    const bool preserve_thinking = !keep || !keep->is_bool() || keep->bool_val;
    std::string prompt_str = tok.format_chat(msgs, tools_json, true, enable_thinking, preserve_thinking);
    auto pids = tok.encode(prompt_str);
    // The saved tool thoughts must not take the room of the answer: what it may use, up to a quarter of the context.
    const int quarter = engine.max_seq_len() / 4;
    const int answer = std::max(1, sp.max_tokens < 0 ? quarter : std::min(sp.max_tokens, quarter));
    if (is_responses && static_cast<int>(pids.size()) > engine.max_seq_len() - answer) {
        bool retry = false;
        // The same goes for the thoughts of plain replies.
        for (auto& m : msgs) if (m.saved_thought) {
            m.reasoning_content.clear();
            retry = true;
        }
        if (retry) pids = tok.encode(tok.format_chat(msgs, tools_json, true, enable_thinking, preserve_thinking));
    }
    if (must_call) {
        const auto end = std::find(pids.rbegin(), pids.rend(), kEosTokId);
        if (end != pids.rend()) {
            const auto prev = std::find(end + 1, pids.rend(), kEosTokId);
            sp.save_len = static_cast<int>(pids.rend() - prev);
            // If the extra line alone would crowd out the prompt or the requested
            // reply, put the instruction in the existing tool description instead.
            const int room = engine.max_seq_len() - static_cast<int>(pids.size());
            const int without_line = room + static_cast<int>(prev - end);
            if (without_line > 0 && (room <= 0 || (room < sp.max_tokens && without_line >= sp.max_tokens))) {
                msgs.pop_back();
                auto shorter = tok.encode(tok.format_chat(msgs, tools_json, true, enable_thinking, preserve_thinking, true));
                if (shorter.size() < pids.size()) {
                    pids = std::move(shorter);
                    sp.save_len = 0;
                }
            }
        }
    }
    if (count_tokens) {
        send_http(fd, 200, "OK", "application/json",
                  "{\"input_tokens\":" + std::to_string(pids.size()) + "}");
        ::close(fd); return;
    }
    if (static_cast<int>(pids.size()) >= engine.max_seq_len()) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"prompt exceeds max_seq_len\"}");
        ::close(fd); return;
    }
    const int rem_ctx = engine.max_seq_len() - static_cast<int>(pids.size());
    sp.max_tokens = (sp.max_tokens < 0) ? rem_ctx : std::min(sp.max_tokens, rem_ctx);

    // Wire JSON Schema FSM bitmask callback with 256-slot FNV-1a LRU (keeps DSpark ON!)
    std::unique_ptr<JsonSchemaConstrainedSession> fsm;
    if (schema) {
        fsm = std::make_unique<JsonSchemaConstrainedSession>(*schema, vidx, &bitmask_lru, enable_thinking);
        sp.logit_mask_fn = [&fsm](const std::vector<int32_t>& gen, std::vector<uint64_t>& bitset) {
            (*fsm)(gen, bitset);
        };
    }

    const std::string req_id = is_responses ? new_response_id() : gen_id(is_anthropic ? "msg" : "chatcmpl");
    std::string full_raw;
    size_t content_start = enable_thinking ? std::string::npos : 0;
    auto close_thinking = [&] {
        full_raw.resize(finished_utf8_size(full_raw));
        if (content_start == std::string::npos) content_start = full_raw.size();
    };
    std::string matched_stop;
    std::vector<int32_t> out_ids;
    StepTiming tm{};
    size_t span_start = 0;
    auto cut_by_limit = [&] {
        // The engine records EOS in out_ids but can stop before calling the token callback.
        return matched_stop.empty() && (out_ids.empty() || !is_stop_token(out_ids.back())) &&
               static_cast<int>(out_ids.size()) >= sp.max_tokens;
    };

    // The tokenizer marks the delimiters special. Capture a complete call
    // before filtering special tokens or streaming its arguments as text.
    std::vector<ParsedToolCall> tools;
    std::string pending_call;
    ToolCallEnd call_end{11}; // skip the opening <tool_call>
    auto opens_thinking = [&](int32_t id) {
        return id == kThinkOpenId && (pending_call.empty() || !call_end.in_argument());
    };
    size_t call_text = 0; // start of the text after the last special token
    const bool chat_tools = !tools_json.empty() && (is_responses || is_anthropic || path == "/v1/chat/completions");
    bool thinking = enable_thinking;
    // Once thinking is over or off, a closing token is text: the model quotes the tag.
    auto ends_thinking = [&](int32_t id) {
        return id == kThinkCloseId && (chat_tools ? thinking : content_start == std::string::npos);
    };
    // Without tools the call delimiters are part of an example that the user asked for.
    auto hidden = [&](int32_t id) {
        if (!tok.is_special(id) || id == kThinkCloseId) return false;
        if (chat_tools) return true;
        const auto piece = tok.decode_token(id);
        for (const char* tag : {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"})
            if (piece == tag) return false;
        return true;
    };
    auto read_chat_call = [&](int32_t id, std::string& text) {
        if (!chat_tools) return false;
        if (opens_thinking(id) || ends_thinking(id)) {
            thinking = id == kThinkOpenId;
            pending_call.clear();
            return false;
        }
        if (thinking || (pending_call.empty() && id != kToolCallOpenId)) return false;
        if (pending_call.empty()) call_end = {11};
        if (tok.is_special(id) && id != kThinkCloseId && !call_end.in_argument()) {
            pending_call += tok.decode_token(id);
            call_text = pending_call.size();
        } else {
            append_piece(pending_call, tok.decode_token(id), stop_strs, matched_stop, call_text);
            if (!matched_stop.empty()) return true; // keep the prefix as text, just like a token limit
        }
        if (call_end.scan(pending_call) == std::string::npos) return true;
        if (id == kToolCallCloseId) {
            std::string reasoning, content;
            if (spec.parallel || tools.empty()) {
                parse_think_and_tools(pending_call, 0, true, reasoning, content, tools, &spec);
                if (!spec.selected.empty()) text += content; // an unselected call stays visible as text
            }
            pending_call.clear();
        }
        return true;
    };

    // A real opening token followed by just an offered name can end at EOS.
    auto end_open_call = [&] {
        if (pending_call.empty() || !matched_stop.empty() || out_ids.empty() || !is_stop_token(out_ids.back())) return false;
        auto name = pending_call.substr(std::strlen("<tool_call>"));
        name.resize(name.find_last_not_of(" \t\r\n") + 1);
        const auto written = name;
        spec.trim_name(name);
        if (name == written) {
            name.erase(0, name.find_first_not_of(" \t\r\n"));
            if (name.empty() || name.back() == '}' || !spec.offered.count(name)) return false;
            const auto p = spec.params.find(name);
            if (p != spec.params.end() && spec.needs_argument(p->second)) return false;
        }
        if ((!spec.selected.empty() && !spec.selected.count(name)) ||
            (!spec.parallel && !tools.empty())) return false;
        tools.push_back({gen_id("call"), name, "{}"});
        pending_call.clear();
        return true;
    };

    // Finish the current span at each real delimiter. Text can stream
    // immediately, while a call is emitted only once its closing token arrives.
    auto generate_items = [&](auto& items) {
        auto flush = [&]() {
            if (!stream || items.events.empty()) return true;
            const bool ok = sse.send(items.events);
            items.events.clear();
            return ok;
        };
        if (stream) sse.start();
        if (!flush()) return false;
        std::string span, utf8;
        size_t released = 0, quiet = 0;
        auto finish = [&](bool cut) {
            span.resize(finished_utf8_size(span));
            items.text(span, thinking, cut);
            span.clear();
            utf8.clear();
            released = 0;
        };
        {
            std::unique_lock<std::mutex> lk(g_engine_mu, std::defer_lock);
            if (engine.max_batch_size() <= 1) lk.lock();
            if (sp.cancel_prefill()) return false;
            engine.generate(pids, sp, out_ids, &tm, [&](int32_t id) {
                if (sp.cancel_prefill()) return false;
                if (is_stop_token(id)) return true;
                if (ends_thinking(id) || opens_thinking(id) ||
                    (chat_tools && !thinking && pending_call.empty() && id == kToolCallOpenId)) finish(false);
                const auto count = tools.size();
                const bool quoted = id == kThinkCloseId && !ends_thinking(id);
                if (read_chat_call(id, span)) {
                    if (tools.size() != count) items.tool(tools.back());
                } else if (quoted || (id != kThinkCloseId && !hidden(id))) {
                    const auto safe = append_piece(span, tok.decode_token(id), stop_strs, matched_stop, released, stream);
                    if (stream) {
                        utf8.append(span, released, safe - released);
                        released = safe;
                        items.delta(take_finished_utf8(utf8), thinking);
                    }
                }
                // Hidden thinking and a call being collected send nothing for a long time.
                if (!items.events.empty()) quiet = 0;
                else if (stream && ++quiet % 8 == 0) items.events = ":\n\n";
                if (!flush()) aborted_disconnect = true;
                return !aborted_disconnect && matched_stop.empty();
            });
        }
        if (end_open_call()) items.tool(tools.back());
        if (!pending_call.empty()) span = std::move(pending_call); // the reply ended inside a call: show it as text
        if (aborted_disconnect) return false;
        finish(cut_by_limit());
        return flush();
    };

    if (is_anthropic && chat_tools) {
        MessageBlocks blocks(req_id, stream);
        const auto head = "{\"id\":\"" + req_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
            json_escape_str(cfg.model_name) + "\",";
        if (stream) blocks.events = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":" + head +
            "\"usage\":{\"input_tokens\":" + std::to_string(pids.size()) + ",\"output_tokens\":0},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null}}\n\n";
        if (!generate_items(blocks)) { ::close(fd); return; }
        const bool cut = cut_by_limit();
        const std::string reason = cut ? "max_tokens" : !matched_stop.empty() ? "stop_sequence" :
                                   !tools.empty() ? "tool_use" : "end_turn";
        const auto stop = "\"stop_reason\":\"" + reason + "\",\"stop_sequence\":" +
            (matched_stop.empty() ? "null" : "\"" + json_escape_str(matched_stop) + "\"");
        const auto usage = message_usage(pids.size(), tm.cached_tokens, out_ids.size(), stream);
        if (stream) {
            const auto end = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{" + stop + "}," + usage + "}\n\n"
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            sse.send(end, true);
        } else {
            send_json(head + usage + ",\"content\":[" + blocks.output + "]," + stop + "}");
        }
        ::close(fd); return;
    }

    ResponseItems items(req_id, stream);
    std::string head;
    if (is_responses) {
        head = "{\"id\":\"" + req_id + "\",\"object\":\"response\",\"created_at\":" +
            std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
            "\",\"tools\":" + (chat_tools ? req.find("tools")->to_json_literal() : "[]") + ",\"status\":\"";
        const auto started = "\"response\":" + head + "in_progress\",\"output\":[]}";
        items.event("created", started);
        items.event("in_progress", started);
    }

    auto finish_response = [&](bool cut) {
        std::string content;
        if (!chat_tools) {
            // Use the same boundary as the stream. Even a leading newline can have opened an item.
            items.reasoning = full_raw.substr(0, content_start);
            content = full_raw.substr(items.reasoning.size());
            items.text(content, false, cut);
        }
        const std::string status = cut ? "incomplete" : "completed";
        const auto response = head + status + "\",\"incomplete_details\":" +
            (cut ? "{\"reason\":\"max_output_tokens\"}" : "null") + ",\"output\":[" + items.output +
            "]," + response_usage(pids.size(), tm.cached_tokens, out_ids.size()) + "}";
        if (store_resp) {
            StoredResponse saved;
            saved.serialized = response;
            saved.history = std::move(history_msgs);
            // The public items omit the thought that belongs to this assistant turn.
            JsonValue output;
            const size_t earlier = saved.history.size();
            if (!content.empty())
                saved.history.push_back({"assistant", std::move(content), "", ""});
            else if (chat_tools && parse_json("[" + items.output + "]", output))
                for (const auto& item : output.arr_val) append_history(saved.history, item, false);
            // A stop or token limit can end the thought before the first public item.
            if (items.output.empty() && !items.reasoning.empty())
                saved.history.push_back({"assistant", "", "", ""});
            for (size_t i = earlier; i < saved.history.size(); ++i) saved.history[i].split = true;
            if (earlier < saved.history.size() && !items.reasoning.empty()) {
                saved.history[earlier].reasoning_content = std::move(items.reasoning);
                saved.history[earlier].saved_thought = true;
            }
            save_response(req_id, std::move(saved));
        }
        if (stream) {
            items.event(status, "\"response\":" + response);
            sse.send(items.events, true);
        } else send_json(response);
    };

    if (is_responses && chat_tools) {
        if (generate_items(items)) finish_response(cut_by_limit());
        ::close(fd); return;
    }

    if (stream) {
        MessageBlocks blocks(req_id, stream);
        sse.start();
        if (is_responses) {
            if (!sse.send(items.events)) { ::close(fd); return; }
            items.events.clear();
        }
        if (is_anthropic) {
            std::string ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + req_id +
                             "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape_str(cfg.model_name) +
                             "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(pids.size()) + ",\"output_tokens\":0}}}\n\n";
            if (!sse.send(ev)) { ::close(fd); return; }
        } else if (!is_responses) {
            const std::string role = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!sse.send(role)) { ::close(fd); return; }
        }
        auto last_send = std::chrono::steady_clock::now();
        std::string utf8_buf;

        auto flush_delta = [&](const std::string& txt, bool is_reason) -> bool {
            if (txt.empty()) return true;
            if (is_responses && is_reason) return true; // never leak reasoning into output_text.delta
            if (cfg.sse_pace_ms > 0) {
                auto now = std::chrono::steady_clock::now();
                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_send).count();
                if (dt < cfg.sse_pace_ms) std::this_thread::sleep_for(std::chrono::milliseconds(cfg.sse_pace_ms - dt));
                last_send = std::chrono::steady_clock::now();
            }
            std::string chunk;
            if (is_anthropic) {
                blocks.delta(txt, is_reason);
                chunk.swap(blocks.events);
            } else if (is_responses) {
                items.delta(txt);
                chunk.swap(items.events);
            } else {
                const char* field = is_reason ? "reasoning_content" : "content";
                chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" + json_escape_str(txt) +
                        "\"},\"finish_reason\":null}]}\n\n";
            }
            if (!sse.send(chunk)) { aborted_disconnect = true; return false; }
            return true;
        };

        size_t released = 0;
        auto release_to = [&](size_t end) {
            utf8_buf.append(full_raw, released, end - released);
            released = end;
            return flush_delta(take_finished_utf8(utf8_buf), content_start == std::string::npos);
        };

        {
            std::unique_lock<std::mutex> lk(g_engine_mu, std::defer_lock);
            if (engine.max_batch_size() <= 1) lk.lock();
            if (sp.cancel_prefill()) { ::close(fd); return; }
            size_t tok_seen = 0;
            engine.generate(pids, sp, out_ids, &tm, [&](int32_t id) -> bool {
                ++tok_seen;
                if (sp.cancel_prefill()) return false;
                if (is_stop_token(id)) return true;
                const bool ended = ends_thinking(id);
                if (read_chat_call(id, full_raw)) {
                    if (tok_seen % 8 == 1 && !sse.send(":\n\n")) { aborted_disconnect = true; return false; }
                    return matched_stop.empty();
                }
                if (hidden(id)) return true;
                if (ended) {
                    if (released != full_raw.size() && !release_to(full_raw.size())) return false;
                    if (is_anthropic) blocks.close_text();
                    close_thinking();
                    utf8_buf.clear();
                    released = full_raw.size();
                    return true;
                }
                // Probe dropped client every 8 tokens during silent /v1/responses thinking (PR #174)
                if ((is_responses || is_anthropic) && content_start == std::string::npos && (tok_seen % 8 == 1)) {
                    if (!sse.send(":\n\n")) { aborted_disconnect = true; return false; }
                }
                size_t safe = append_piece(full_raw, tok.decode_token(id), stop_strs, matched_stop, released, true);
                return release_to(safe) && matched_stop.empty();
            });
            end_open_call();
            full_raw += pending_call; // the reply ended inside a call: show it as text
            if (!aborted_disconnect && released < full_raw.size()) release_to(full_raw.size());
            // The pending bytes are an unfinished code point at the token limit.
            full_raw.resize(finished_utf8_size(full_raw));
        }

        if (aborted_disconnect) { ::close(fd); return; }
        const bool cut_by_len = cut_by_limit();

        if (is_anthropic) {
            std::string sr = cut_by_len ? "max_tokens" : (matched_stop.empty() ? "end_turn" : "stop_sequence");
            std::string ss_j = matched_stop.empty() ? "null" : ("\"" + json_escape_str(matched_stop) + "\"");
            if (content_start == std::string::npos) blocks.close_text();
            // Whole replies include a text block even if the limit fell inside thinking.
            if (!blocks.sent) blocks.start_text(false);
            blocks.event("stop");
            std::string end_ev = blocks.events +
                                 "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + sr +
                                 "\",\"stop_sequence\":" + ss_j + "}," +
                                 message_usage(pids.size(), tm.cached_tokens, out_ids.size(), stream) + "}\n\n"
                                 "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            sse.send(end_ev, true);
        } else if (is_responses) {
            finish_response(cut_by_len);
        } else {
            for (size_t i = 0; i < tools.size(); ++i) {
                const auto& tc = tools[i];
                std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(i) +
                    ",\"id\":\"" + tc.id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                    json_escape_str(tc.name) + "\",\"arguments\":\"" + json_escape_str(tc.arguments_json) +
                    "\"}}]},\"finish_reason\":null}]}\n\n";
                if (!sse.send(ev)) { ::close(fd); return; }
            }
            const char* fr = cut_by_len ? "length" : (!tools.empty() ? "tool_calls" : "stop");
            std::string end_ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                 std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                                 "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]";
            const auto* options = req.find("stream_options");
            const auto* usage = options ? options->find("include_usage") : nullptr;
            if (!usage || !usage->is_bool() || usage->bool_val) {
                end_ev += "," + completion_usage(pids.size(), tm.cached_tokens, out_ids.size());
            }
            end_ev += "}\n\ndata: [DONE]\n\n";
            sse.send(end_ev, true);
        }
    } else {
        {
            std::unique_lock<std::mutex> lk(g_engine_mu, std::defer_lock);
            if (engine.max_batch_size() <= 1) lk.lock();
            if (sp.cancel_prefill()) { ::close(fd); return; }
            engine.generate(pids, sp, out_ids, &tm, [&](int32_t id) -> bool {
                if (sp.cancel_prefill()) return false;
                if (is_stop_token(id)) return true;
                const bool ended = ends_thinking(id);
                if (read_chat_call(id, full_raw)) return matched_stop.empty();
                if (ended) {
                    close_thinking();
                    span_start = full_raw.size();
                    return true;
                }
                if (hidden(id)) return true;
                append_piece(full_raw, tok.decode_token(id), stop_strs, matched_stop, span_start);
                return matched_stop.empty();
            });
        }
        end_open_call();
        full_raw += pending_call; // the reply ended inside a call: show it as text
        if (aborted_disconnect) { ::close(fd); return; }

        const bool cut_by_len = cut_by_limit();
        full_raw.resize(finished_utf8_size(full_raw));
        if (is_responses) {
            finish_response(cut_by_len);
            ::close(fd); return;
        }
        std::string reasoning, content;
        // Real calls were read as they came. Without tools, call markup is the model's own text.
        parse_think_and_tools(full_raw, content_start, false, reasoning, content, tools);

        if (is_anthropic) {
            std::string stop_r = !tools.empty() ? "tool_use" : (cut_by_len ? "max_tokens" : (!matched_stop.empty() ? "stop_sequence" : "end_turn"));
            std::string ss_j = matched_stop.empty() ? "null" : ("\"" + json_escape_str(matched_stop) + "\"");
            std::string cblocks = "[";
            bool first = true;
            if (!reasoning.empty()) { cblocks += "{\"type\":\"thinking\",\"thinking\":\"" + json_escape_str(reasoning) + "\"}"; first = false; }
            if (!content.empty() || tools.empty()) {
                if (!first) cblocks.push_back(',');
                cblocks += "{\"type\":\"text\",\"text\":\"" + json_escape_str(content) + "\"}"; first = false;
            }
            for (const auto& tc : tools) {
                if (!first) cblocks.push_back(',');
                cblocks += "{\"type\":\"tool_use\",\"id\":\"" + tc.id + "\",\"name\":\"" + json_escape_str(tc.name) + "\",\"input\":" + tc.arguments_json + "}";
                first = false;
            }
            cblocks.push_back(']');
            std::string resp = "{\"id\":\"" + req_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                               json_escape_str(cfg.model_name) + "\",\"content\":" + cblocks +
                               ",\"stop_reason\":\"" + stop_r + "\",\"stop_sequence\":" + ss_j + "," +
                               message_usage(pids.size(), tm.cached_tokens, out_ids.size(), stream) + "}";
            send_json(resp);
        } else {
            std::string fr = cut_by_len ? "length" : (!tools.empty() ? "tool_calls" : "stop");
            std::string msg_j = "{\"role\":\"assistant\",\"content\":\"" + json_escape_str(content) + "\"";
            if (!reasoning.empty()) msg_j += ",\"reasoning_content\":\"" + json_escape_str(reasoning) + "\"";
            if (!tools.empty()) {
                msg_j += ",\"tool_calls\":[";
                for (size_t i = 0; i < tools.size(); ++i) {
                    if (i > 0) msg_j.push_back(',');
                    msg_j += "{\"id\":\"" + tools[i].id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                             json_escape_str(tools[i].name) + "\",\"arguments\":\"" + json_escape_str(tools[i].arguments_json) + "\"}}";
                }
                msg_j.push_back(']');
            }
            msg_j.push_back('}');
            std::string resp = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
                               std::to_string(std::time(nullptr)) + ",\"model\":\"" + json_escape_str(cfg.model_name) +
                               "\",\"choices\":[{\"index\":0,\"message\":" + msg_j + ",\"finish_reason\":\"" + fr + "\"}]," +
                               completion_usage(pids.size(), tm.cached_tokens, out_ids.size()) + "}";
            send_json(resp);
        }
    }
    ::close(fd);
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

} // namespace

namespace ling33 {

int run_http_server(Ling33Engine& engine, const Tokenizer& tok, const ServerConfig& cfg) {
    ::signal(SIGPIPE, SIG_IGN);
    VocabIndex vidx;
    vidx.build(tok.vocab_size(),
               [&](int32_t id) { return tok.decode_token(id); },
               [&](int32_t id) { return tok.is_special(id); },
               kEosTokId, -1, {"</think>"});
    BitmaskLruCache bitmask_lru;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    addr.sin_addr.s_addr = (cfg.host == "0.0.0.0") ? INADDR_ANY : ::inet_addr(cfg.host.c_str());

    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 64) != 0) {
        std::perror("bind/listen"); ::close(lfd); return 1;
    }

    std::printf("[ling33_serve] Listening on http://%s:%d (model=%s, TP=%d, dspark=%d)\n",
                cfg.host.c_str(), cfg.port, cfg.model_name.c_str(),
                engine.world_size(), engine.has_dspark() ? 1 : 0);
    std::fflush(stdout);

    while (true) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            // Out of file descriptors, or a client that left before accept(): neither may end the server.
            if (errno != EINTR && errno != ECONNABORTED) {
                std::perror("accept");
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            continue;
        }
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        // A client that stops reading its stream would otherwise keep the engine from everyone else.
        const struct timeval io_timeout{kClientTimeoutSec, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));
        std::thread(handle_client, cfd, std::ref(engine), std::cref(tok), std::cref(vidx), std::ref(bitmask_lru), std::cref(cfg)).detach();
    }
    ::close(lfd);
    return 0;
}

} // namespace ling33

int main(int argc, char** argv) {
    EngineConfig ecfg;
    ServerConfig scfg;
    ecfg.rank = 0; ecfg.world_size = 1;
    ecfg.comm_cfg.rank = 0; ecfg.comm_cfg.world_size = 1; ecfg.comm_cfg.tcp_port = 29833;

    auto print_usage = []() {
        std::fprintf(stderr, "Usage: ling33_serve --pack <dir> [--tp 1|2] [--port 8000] [--comm-port 29833] [--ib-devs d0,d1] [--max-ctx 65536] [--draft-k 4] [--no-dspark] [--no-graphs]\n");
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[ling33_serve] missing argument for %s\n", opt); std::exit(1); }
            return argv[++i];
        };
        if (a == "--pack")             ecfg.pack_dir = need("--pack");
        else if (a == "--tp")          ecfg.world_size = ecfg.comm_cfg.world_size = std::atoi(need("--tp"));
        else if (a == "--comm-port")   ecfg.comm_cfg.tcp_port = std::atoi(need("--comm-port"));
        else if (a == "--ib-devs")     ecfg.comm_cfg.ib_devs = split_csv(need("--ib-devs"));
        else if (a == "--gid")         ecfg.comm_cfg.gid_index = std::atoi(need("--gid"));
        else if (a == "--max-ctx")     ecfg.max_seq_len = std::atoi(need("--max-ctx"));
        else if (a == "--draft-k")     ecfg.dspark_draft_k = std::atoi(need("--draft-k"));
        else if (a == "--conf-stop")   ecfg.dspark_conf_stop = std::strtof(need("--conf-stop"), nullptr);
        else if (a == "--no-dspark")   ecfg.enable_dspark = false;
        else if (a == "--no-graphs")   ecfg.enable_graphs = false;
        else if (a == "--host")        scfg.host = need("--host");
        else if (a == "--port")        scfg.port = std::atoi(need("--port"));
        else if (a == "--model-name")  scfg.model_name = need("--model-name");
        else if (a == "--tokenizer")   scfg.tokenizer_dir = need("--tokenizer");
        else if (a == "--no-thinking") scfg.enable_thinking = false;
        else if (a == "--sse-pace-ms") scfg.sse_pace_ms = std::atoi(need("--sse-pace-ms"));
        else { std::fprintf(stderr, "[ling33_serve] unknown option: %s\n", a.c_str()); print_usage(); return 1; }
    }
    if (ecfg.pack_dir.empty()) {
        print_usage();
        return 1;
    }

    Tokenizer tok;
    std::string err;
    const std::string tdir = scfg.tokenizer_dir.empty() ? ecfg.pack_dir : scfg.tokenizer_dir;
    if (!tok.load(tdir, &err)) { std::fprintf(stderr, "[ling33_serve] tokenizer: %s\n", err.c_str()); return 1; }

    std::ifstream gen_file(ecfg.pack_dir + "/generation_config.json");
    const std::string gen_text((std::istreambuf_iterator<char>(gen_file)), std::istreambuf_iterator<char>());
    JsonValue gen;
    std::vector<std::string> no_stops;
    if (json_fsm::parse_json(gen_text, gen) && gen.is_object()) {
        // generation_config.json leaves out a temperature of 1 when it samples.
        const auto* ds = gen.find("do_sample");
        if (ds && ds->is_bool() && ds->bool_val) scfg.sampling.temperature = 1.0f;
        parse_common_sampling(gen, scfg.sampling, no_stops);
        if (ds && ds->is_bool() && !ds->bool_val) scfg.sampling.temperature = 0.0f;
    }

    Ling33Engine engine;
    if (!engine.init(ecfg, &err)) { std::fprintf(stderr, "[ling33_serve] engine: %s\n", err.c_str()); return 1; }

    int rc = run_http_server(engine, tok, scfg);
    engine.stop_workers();
    return rc;
}
