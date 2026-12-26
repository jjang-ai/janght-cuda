// ============================================================================
// hy41_server.cpp — Zero-Dependency OpenAI + Anthropic HTTP/1.1 + SSE Server
//                   for Hy4.1-flash on 2x / 4x DGX Spark
//
// Endpoints:
//   GET    /health
//   GET    /v1/models
//   POST   /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, response_format)
//   POST   /v1/completions       (streaming SSE & non-streaming)
//   POST   /v1/messages          (Anthropic Messages API, streaming & non-streaming, exact stop_sequence)
//   POST   /v1/responses         (Stateful OpenAI Responses API, streaming & non-streaming, text.format)
//   GET    /v1/responses/{id}
//   DELETE /v1/responses/{id}
// ============================================================================

#include "hy41_json_fsm.h"
#include "hy41_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hy41::server {
namespace {

static std::atomic<bool> g_stop{false};
static constexpr int kClientTimeoutSec = 30; // no bytes read or accepted by the client for this long
static void sig_handler(int) { g_stop.store(true); }

// Length of the UTF-8 character at s[i]: 0 if it is not valid, -1 if the text ends inside it.
static int utf8_len(const std::string& s, size_t i) {
    const auto at = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = at(i);
    const int len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
    for (int k = 1; k < len; ++k) {
        if (i + k >= s.size()) return -1;
        const unsigned char d = at(i + k);
        if ((d & 0xC0) != 0x80) return 0;
        if (k == 1 && ((c == 0xE0 && d < 0xA0) || (c == 0xED && d >= 0xA0) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d >= 0x90))) return 0;
    }
    return len;
}

// Moves the finished characters out of `pending`. One token can end in the middle of a character;
// those bytes stay for the next token.
static std::string take_finished_utf8(std::string& pending) {
    size_t end = pending.size();
    for (size_t i = pending.size() > 3 ? pending.size() - 3 : 0; i < pending.size(); ++i) {
        if (utf8_len(pending, i) == -1) { end = i; break; }
    }
    std::string out = pending.substr(0, end);
    pending.erase(0, end);
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x80) {
            const int len = utf8_len(s, i);
            if (len <= 0) { out += "\xEF\xBF\xBD"; continue; } // not UTF-8: U+FFFD keeps the JSON valid
            out.append(s, i, static_cast<size_t>(len));
            i += static_cast<size_t>(len) - 1;
            continue;
        }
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

static bool send_all(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            ::shutdown(fd, SHUT_RDWR); // so later sends do not wait for this client again
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

static bool client_gone(int fd) {
    char c;
    const ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static const char* http_status_text(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "OK";
    }
}

static void send_http(int fd, int status, const char* ctype, const std::string& body) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, http_status_text(status), ctype, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

static constexpr size_t kMaxRequestBytes = 32u << 20; // as in janght-serve

// Answers 413, then reads on for a moment: closing with unread data would reset the connection before the client has the answer.
static void refuse_large_request(int fd) {
    send_http(fd, 413, "application/json", "{\"error\":{\"message\":\"request larger than 32 MiB\",\"type\":\"invalid_request_error\"}}");
    ::shutdown(fd, SHUT_WR);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const timeval tv{1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[65536];
    while (std::chrono::steady_clock::now() < end && ::recv(fd, buf, sizeof(buf), 0) > 0) {}
}

static void send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    send_all(fd, hdr, std::strlen(hdr));
}

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

// Finds `key` among the top-level keys of the object starting at body[i], leaving `i` at its value.
static bool find_json_key(const std::string& body, const std::string& key, size_t& i) {
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    std::string k;
    while (json_read_string(body, i, k)) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ':') return false;
        ++i;
        skip_ws(body, i);
        if (k == key) return i < body.size();
        json_skip_value(body, i);
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ',') return false;
        ++i;
    }
    return false;
}

// Calls fn(pos) at the start of each element of the array starting at body[i].
template <class Fn>
static void for_json_array(const std::string& body, size_t i, Fn fn) {
    ++i;
    while (true) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == ']') return;
        const size_t start = i;
        fn(start);
        json_skip_value(body, i);
        skip_ws(body, i);
        if (i <= start || i >= body.size() || body[i] != ',') return;
        ++i;
    }
}

static bool extract_json_string(const std::string& body, const std::string& key, std::string& out, size_t p = 0) {
    std::string v;
    if (!find_json_key(body, key, p) || !json_read_string(body, p, v)) return false;
    out = std::move(v);
    return true;
}

static bool extract_json_raw(const std::string& body, const std::string& key, std::string& out, size_t p = 0) {
    if (!find_json_key(body, key, p)) return false;
    const size_t start = p;
    json_skip_value(body, p);
    if (p <= start) return false;
    out = body.substr(start, p - start);
    return true;
}

// Text given either as a string or as a list of strings or {"type":"text"|"input_text"|"output_text","text":...} parts.
static bool extract_json_text(const std::string& body, const std::string& key, std::string& out,
                              size_t p = 0, const char* sep = "") {
    if (extract_json_string(body, key, out, p)) return true;
    if (!find_json_key(body, key, p) || body[p] != '[') return false;
    out.clear();
    for_json_array(body, p, [&](size_t part) {
        std::string text;
        if (!json_read_string(body, part, text) && !extract_json_string(body, "text", text, part)) return;
        if (!out.empty()) out += sep;
        out += text;
    });
    return true;
}

static bool extract_json_bool(const std::string& body, const std::string& key, bool def) {
    size_t p = 0;
    if (!find_json_key(body, key, p)) return def;
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return def;
}

static double extract_json_num(const std::string& body, const std::string& key, double def) {
    size_t p = 0;
    if (!find_json_key(body, key, p)) return def;
    char* end = nullptr;
    double v = std::strtod(body.c_str() + p, &end);
    return (end != body.c_str() + p) ? v : def;
}

// A JSON number within [lo, hi], compared before it is rounded to float. False for anything else, a number in quotes included.
static bool read_num_in(const std::string& s, size_t i, double lo, double hi, float& out) {
    const size_t end = std::min(s.find_first_not_of("0123456789+-.eE", i), s.size());
    if (i >= end || (s[i] != '-' && (s[i] < '0' || s[i] > '9'))) return false;
    char* stop = nullptr;
    const double v = std::strtod(s.c_str() + i, &stop);
    if (stop != s.c_str() + end || (v != 0.0 && !(v >= lo && v <= hi))) return false; // 0 = off
    out = static_cast<float>(v);
    return true;
}

static void extract_json_string_list(const std::string& body, const std::string& key,
                                     std::vector<std::string>& out, size_t p = 0) {
    std::string single;
    if (extract_json_string(body, key, single, p)) {
        if (!single.empty()) out.push_back(std::move(single));
        return;
    }
    if (!find_json_key(body, key, p) || body[p] != '[') return;
    for_json_array(body, p, [&](size_t elem) {
        std::string s;
        if (json_read_string(body, elem, s) && !s.empty()) {
            out.push_back(std::move(s));
        }
    });
}

static std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t p = 0;
    if (!find_json_key(body, "messages", p) || body[p] != '[') return msgs;
    for_json_array(body, p, [&](size_t obj) {
        ChatMessage m;
        extract_json_string(body, "role", m.role, obj);
        extract_json_text(body, "content", m.content, obj);
        extract_json_string(body, "reasoning_content", m.reasoning_content, obj);
        if (m.role == "developer") m.role = "system"; // OpenAI's newer name for it
        if (!m.role.empty()) msgs.push_back(std::move(m));
    });
    return msgs;
}

static std::vector<ChatMessage> extract_responses_input(const std::string& body) {
    std::vector<ChatMessage> msgs;
    std::string single;
    if (extract_json_string(body, "input", single)) {
        msgs.push_back(ChatMessage{"user", std::move(single), "", "", ""});
        return msgs;
    }
    size_t p = 0;
    if (!find_json_key(body, "input", p) || body[p] != '[') return msgs;
    for_json_array(body, p, [&](size_t elem) {
        std::string s;
        if (json_read_string(body, elem, s)) {
            msgs.push_back(ChatMessage{"user", std::move(s), "", "", ""});
            return;
        }
        ChatMessage m;
        extract_json_string(body, "role", m.role, elem);
        if (!extract_json_text(body, "content", m.content, elem)) {
            extract_json_string(body, "text", m.content, elem);
        }
        if (m.role == "developer") m.role = "system";
        if (m.role.empty() && !m.content.empty()) m.role = "user";
        if (!m.role.empty()) msgs.push_back(std::move(m));
    });
    return msgs;
}

// ============================================================================
// Exact Cross-Token-Boundary Stop Sequence Matcher
// Holds back the longest suffix matching any proper prefix of a stop sequence
// so stop strings split across arbitrary token boundaries are detected cleanly
// and stripped completely before reaching the client.
// ============================================================================
struct StopSequenceFilter {
    std::vector<std::string> stops;
    std::string buf;
    std::string matched;
    bool triggered = false;

    bool active() const noexcept { return !stops.empty(); }

    bool feed(const std::string& chunk, std::string& safe_out) {
        if (triggered) return false;
        if (stops.empty()) {
            safe_out += chunk;
            return true;
        }
        buf += chunk;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t idx = 0; idx < stops.size(); ++idx) {
            const size_t p = buf.find(stops[idx]);
            if (p != std::string::npos && p < best_pos) {
                best_pos = p;
                best_idx = idx;
            }
        }
        if (best_pos != std::string::npos) {
            safe_out.append(buf, 0, best_pos);
            matched = stops[best_idx];
            buf.clear();
            triggered = true;
            return false;
        }
        size_t hold = 0;
        for (const auto& s : stops) {
            const size_t max_k = std::min(buf.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (std::memcmp(buf.data() + buf.size() - k, s.data(), k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t emit_len = buf.size() - hold;
        if (emit_len > 0) {
            safe_out.append(buf, 0, emit_len);
            buf.erase(0, emit_len);
        }
        return true;
    }

    void flush(std::string& safe_out) {
        if (!triggered && !buf.empty()) {
            safe_out += buf;
            buf.clear();
        }
    }
};

// ============================================================================
// Bounded Thread-Safe ResponseStore LRU for Stateful /v1/responses
//   max_entries = 256, max_bytes = 32 MiB
// ============================================================================
struct StoredResponse {
    std::string id;
    std::string response_json;
    std::vector<ChatMessage> clean_messages;
    std::string instructions;
    int64_t created_at = 0;
    size_t approx_bytes = 0;
};

class ResponseStore {
public:
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxBytes   = 32ULL * 1024ULL * 1024ULL;

    void put(StoredResponse entry) {
        size_t bytes = entry.id.size() + entry.response_json.size() + entry.instructions.size() + 256;
        for (const auto& m : entry.clean_messages) {
            bytes += m.role.size() + m.content.size() + m.reasoning_content.size() + 64;
        }
        entry.approx_bytes = bytes;
        if (entry.approx_bytes > kMaxBytes) return;

        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(entry.id);
        if (it != index_.end()) {
            total_bytes_ -= it->second->approx_bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        while (!lru_.empty() &&
               (lru_.size() >= kMaxEntries || total_bytes_ + entry.approx_bytes > kMaxBytes)) {
            total_bytes_ -= lru_.back().approx_bytes;
            index_.erase(lru_.back().id);
            lru_.pop_back();
        }
        total_bytes_ += entry.approx_bytes;
        lru_.push_front(std::move(entry));
        index_[lru_.front().id] = lru_.begin();
    }

    bool get(const std::string& id, StoredResponse& out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        out = *(it->second);
        return true;
    }

    bool erase(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        total_bytes_ -= it->second->approx_bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

private:
    std::mutex mu_;
    std::list<StoredResponse> lru_;
    std::unordered_map<std::string, std::list<StoredResponse>::iterator> index_;
    size_t total_bytes_ = 0;
};

// Parse `response_format` (/v1/chat/completions) or `text.format` (/v1/responses)
// Returns: 0 = unconstrained, 1 = compiled schema ready in `out_schema`, -1 = invalid schema (`err` set)
static int parse_schema_format_obj(const std::string& fmt_raw,
                                   json_fsm::CompiledSchema& out_schema,
                                   std::string& err) {
    std::string ftype;
    if (!extract_json_string(fmt_raw, "type", ftype)) return 0;
    if (ftype == "text" || ftype.empty()) return 0;
    if (ftype == "json_object") {
        out_schema = json_fsm::CompiledSchema::make_json_object();
        return 1;
    }
    if (ftype == "json_schema") {
        std::string schema_raw;
        // Support both OpenAI chat (`json_schema.schema`) and OpenAI responses (`schema`)
        std::string nested;
        if (extract_json_raw(fmt_raw, "json_schema", nested)) {
            if (!extract_json_raw(nested, "schema", schema_raw)) {
                err = "json_schema.schema is required";
                return -1;
            }
        } else if (!extract_json_raw(fmt_raw, "schema", schema_raw)) {
            err = "schema is required for type=json_schema";
            return -1;
        }
        if (!json_fsm::CompiledSchema::compile(schema_raw, out_schema, &err)) {
            return -1;
        }
        return 1;
    }
    return 0;
}

static std::string build_responses_json(const std::string& rid, int64_t created_at,
                                        const std::string& model,
                                        const std::string& instructions,
                                        const std::string& prev_id,
                                        const std::string& output_text,
                                        bool cut, int input_tokens, int output_tokens) {
    const std::string status = cut ? "incomplete" : "completed";
    const std::string instr_json = instructions.empty() ? "null" : ("\"" + json_escape(instructions) + "\"");
    const std::string prev_json  = prev_id.empty() ? "null" : ("\"" + json_escape(prev_id) + "\"");
    const std::string incomp_json = cut ? "{\"reason\":\"max_output_tokens\"}" : "null";
    const std::string esc_text = json_escape(output_text);
    return "{\"id\":\"" + rid + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
           ",\"status\":\"" + status + "\",\"incomplete_details\":" + incomp_json +
           ",\"model\":\"" + json_escape(model) + "\",\"instructions\":" + instr_json +
           ",\"previous_response_id\":" + prev_json +
           ",\"output\":[{\"id\":\"msg_" + rid + "\",\"type\":\"message\",\"status\":\"" + status +
           "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" + esc_text +
           "\",\"annotations\":[]}]}],\"output_text\":\"" + esc_text +
           "\",\"usage\":{\"input_tokens\":" + std::to_string(input_tokens) +
           ",\"output_tokens\":" + std::to_string(output_tokens) +
           ",\"total_tokens\":" + std::to_string(input_tokens + output_tokens) + "}}";
}

// Clients keep these ids and send them back later. A plain count would start over with the server,
// and an old id would then open someone else's conversation.
static std::string new_response_id() {
    std::random_device rd;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "resp_%08x%08x%08x%08x", rd(), rd(), rd(), rd());
    return buf;
}

struct PrefillGuard {
    std::atomic<int>& cnt;
    bool active = true;
    explicit PrefillGuard(std::atomic<int>& c) noexcept : cnt(c) {
        cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void mark_done() noexcept {
        if (active) {
            active = false;
            cnt.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    ~PrefillGuard() { mark_done(); }
};

struct ServerState {
    Hy41Engine& engine;
    const Hy41Tokenizer& tok;
    const ServerConfig& cfg;

    std::mutex eng_mu;
    std::atomic<int> eng_fd{-1}; // the client whose reply holds eng_mu
    std::atomic<uint64_t> req_counter{1};
    std::atomic<int> active_prefills{0};
    std::atomic<int> active_conns{0};
    int sse_pace_ms = 4;

    ResponseStore response_store;

    // Lazily built once on first JSON-schema constrained request (0 ns / 0 bytes when unused)
    std::once_flag vocab_once;
    json_fsm::VocabIndex vocab_index;
    json_fsm::BitmaskLruCache bitmask_cache;

    ServerState(Hy41Engine& e, const Hy41Tokenizer& t, const ServerConfig& c)
        : engine(e), tok(t), cfg(c) {}

    const json_fsm::VocabIndex& get_vocab_index() {
        std::call_once(vocab_once, [&]() {
            const int32_t vs = static_cast<int32_t>(std::max<size_t>(tok.vocab_size(), static_cast<size_t>(kVocab)));
            const int32_t think_end_id = tok.token_to_id("</think:opensource>");
            vocab_index.build(
                vs,
                [&](int32_t id) { return tok.decode_token(id); },
                [&](int32_t id) { return tok.is_special_token(id); },
                tok.eos_id(),
                think_end_id,
                {"</think:opensource>"}); // this model's only one: a plain </think> is text it thinks about
        });
        return vocab_index;
    }
};

// False if the body isn't one whole JSON object, for example because Content-Length is too short or missing.
// Looks at brackets and strings only: the fields are read later.
static bool is_whole_object(const std::string& s) {
    std::string open; // closing brackets still to come
    bool in_string = false, ended = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        } else if (ended || (open.empty() && c != '{')) {
            return false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            open += c == '{' ? '}' : ']';
        } else if (c == '}' || c == ']') {
            if (open.back() != c) return false;
            open.pop_back();
            ended = open.empty();
        }
    }
    return ended;
}

static size_t parse_content_length(const std::string& req, size_t hdr_end) {
    size_t pos = 0;
    while (pos < hdr_end) {
        size_t eol = req.find("\r\n", pos);
        if (eol == std::string::npos || eol > hdr_end) eol = hdr_end;
        if (eol - pos >= 15) {
            static constexpr const char kHdr[] = "content-length:";
            bool match = true;
            for (size_t k = 0; k < 15; ++k) {
                if (std::tolower(static_cast<unsigned char>(req[pos + k])) != kHdr[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return std::strtoull(req.c_str() + pos + 15, nullptr, 10);
            }
        }
        pos = eol + 2;
    }
    return 0;
}

static bool is_chunked(const std::string& req, size_t hdr_end) {
    std::string head = req.substr(0, hdr_end);
    std::transform(head.begin(), head.end(), head.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const size_t p = head.find("\r\ntransfer-encoding:");
    return p != std::string::npos && head.substr(p, head.find("\r\n", p + 2) - p).find("chunked") != std::string::npos;
}

// Moves the chunks that have arrived whole from req[pos..] to `body`.
// Returns 1 after the last one, 0 when more has to be read, -1 if it is not chunked data.
static int take_chunks(const std::string& req, size_t& pos, std::string& body) {
    while (true) {
        const size_t eol = req.find("\r\n", pos);
        if (eol == std::string::npos) return req.size() - pos > 4096 ? -1 : 0;
        if (!std::isxdigit(static_cast<unsigned char>(req[pos]))) return -1;
        const size_t len = std::strtoull(req.c_str() + pos, nullptr, 16);
        if (len > (1ULL << 32)) return -1;
        if (len == 0) { // trailer lines, then an empty one
            return req.find("\r\n\r\n", eol) != std::string::npos ? 1 : 0;
        }
        const size_t data = eol + 2;
        if (req.size() < data + len + 2) return 0;
        if (req.compare(data + len, 2, "\r\n") != 0) return -1;
        body.append(req, data, len);
        pos = data + len + 2;
    }
}

static void handle_client(int cfd, ServerState& st) {
    struct ConnGuard {
        std::atomic<int>& c;
        int fd;
        ~ConnGuard() { ::close(fd); c.fetch_sub(1, std::memory_order_relaxed); }
    } cg{st.active_conns, cfd};

    // Read HTTP request headers + body
    std::string req;
    req.reserve(8192);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    bool chunked = false;
    int chunks_done = 0;
    size_t chunk_pos = 0;
    std::string body;
    while (true) {
        ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        req.append(buf, static_cast<size_t>(r));
        if (req.size() > kMaxRequestBytes) { refuse_large_request(cfd); return; }
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                content_len = parse_content_length(req, hdr_end);
                chunked = is_chunked(req, hdr_end);
                chunk_pos = hdr_end + 4;
            }
        }
        if (chunked) {
            chunks_done = take_chunks(req, chunk_pos, body);
            if (chunks_done != 0) break;
            continue;
        }
        if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
    }

    if (chunks_done < 0) {
        send_http(cfd, 400, "application/json", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"bad chunked request body\"}}");
        return;
    }
    if (hdr_end == std::string::npos || (chunked ? chunks_done == 0 : req.size() < hdr_end + 4 + content_len)) return; // gone, or silent for too long
    std::string head = req.substr(0, hdr_end);
    if (!chunked) body = req.substr(hdr_end + 4, content_len);

    size_t sp1 = head.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? head.find(' ', sp1 + 1) : std::string::npos;
    std::string method = (sp1 != std::string::npos) ? head.substr(0, sp1) : "";
    std::string path   = (sp2 != std::string::npos) ? head.substr(sp1 + 1, sp2 - sp1 - 1) : "";
    if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);

    if (method == "OPTIONS") {
        const char* resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                           "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\r\n";
        send_all(cfd, resp, std::strlen(resp));
        return;
    }
    if (path == "/health") {
        send_http(cfd, 200, "application/json", "{\"status\":\"ok\"}");
        return;
    }
    if (path == "/v1/models") {
        std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.cfg.served_name) +
                        "\",\"object\":\"model\",\"owned_by\":\"janght-cuda\"}]}";
        send_http(cfd, 200, "application/json", m);
        return;
    }

    // GET / DELETE /v1/responses/{id}
    if (path.rfind("/v1/responses/", 0) == 0 && path.size() > 14 && path.find('/', 14) == std::string::npos) {
        const std::string target_id = path.substr(14);
        if (method == "GET") {
            StoredResponse sr;
            if (!st.response_store.get(target_id, sr)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Response '" + json_escape(target_id) + "' not found\"}}");
                return;
            }
            send_http(cfd, 200, "application/json", sr.response_json);
            return;
        }
        if (method == "DELETE") {
            if (!st.response_store.erase(target_id)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Response '" + json_escape(target_id) + "' not found\"}}");
                return;
            }
            send_http(cfd, 200, "application/json",
                      "{\"id\":\"" + json_escape(target_id) + "\",\"object\":\"response.deleted\",\"deleted\":true}");
            return;
        }
        send_http(cfd, 405, "application/json", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"method not allowed\"}}");
        return;
    }

    const bool is_chat = (method == "POST" && path == "/v1/chat/completions");
    const bool is_comp = (method == "POST" && path == "/v1/completions");
    const bool is_anth = (method == "POST" && path == "/v1/messages");
    const bool is_resp = (method == "POST" && path == "/v1/responses");
    if (!is_chat && !is_comp && !is_anth && !is_resp) {
        send_http(cfd, 404, "application/json", "{\"error\":\"not found\"}");
        return;
    }
    if (!is_whole_object(body)) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"the request body is not a complete JSON object\"}}");
        return;
    }

    auto refuse = [&](const std::string& why) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(why) + "\"}}");
    };

    SamplingParams sp;
    if (is_resp) {
        sp.max_tokens = static_cast<int>(extract_json_num(body, "max_output_tokens",
                                                          extract_json_num(body, "max_tokens", 512)));
    } else {
        sp.max_tokens = static_cast<int>(extract_json_num(body, "max_completion_tokens",
                                                          extract_json_num(body, "max_tokens", 512)));
    }
    sp.temperature = static_cast<float>(extract_json_num(body, "temperature", 0.0));
    sp.top_p       = static_cast<float>(extract_json_num(body, "top_p", 1.0));
    sp.top_k       = static_cast<int>(extract_json_num(body, "top_k", -1));
    sp.seed        = static_cast<uint64_t>(extract_json_num(body, "seed", 42));
    // null means the default. Below 0.01 a repetition penalty can overflow the scores.
    auto bad_penalty = [&](const char* key, double lo, double hi, float& v) {
        size_t p = 0;
        if (!find_json_key(body, key, p) || body.compare(p, 4, "null") == 0 || read_num_in(body, p, lo, hi, v)) return false;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"%s must be a number from %g to %g%s\"}}", key, lo, hi, lo > 0 ? ", or 0 for off" : "");
        send_http(cfd, 400, "application/json", msg);
        return true;
    };
    if (bad_penalty("repetition_penalty", 0.01, 100, sp.repetition_penalty) || bad_penalty("presence_penalty", -2, 2, sp.presence_penalty) ||
        bad_penalty("frequency_penalty", -2, 2, sp.frequency_penalty)) return;
    if (sp.repetition_penalty == 0.0f) sp.repetition_penalty = 1.0f;
    sp.use_dfly2   = extract_json_bool(body, "use_dfly2", true);
    const bool stream = extract_json_bool(body, "stream", false);

    std::string reasoning_effort = "high";
    if (!extract_json_string(body, "reasoning_effort", reasoning_effort)) {
        // An empty options object (or null) supplies no override.
        std::string r_raw, eff, flag;
        if (extract_json_raw(body, "reasoning", r_raw) && extract_json_string(r_raw, "effort", eff)) {
            reasoning_effort = (eff == "none" || eff == "no_think") ? "no_think" : "high";
        } else if (extract_json_raw(body, "chat_template_kwargs", r_raw) &&
                   ((extract_json_raw(r_raw, "enable_thinking", flag) && flag != "null") ||
                    extract_json_string(r_raw, "reasoning_effort", eff))) {
            if (!extract_json_bool(r_raw, "enable_thinking", true)) {
                reasoning_effort = "no_think";
            } else {
                extract_json_string(r_raw, "reasoning_effort", reasoning_effort); // the template's own name for it
            }
        } else if (extract_json_raw(body, "thinking", r_raw)) {
            std::string ttype;
            if (extract_json_string(r_raw, "type", ttype) && ttype == "disabled") {
                reasoning_effort = "no_think";
            }
        }
    }

    if (reasoning_effort == "none") reasoning_effort = "no_think"; // OpenAI's name for it

    // Parse stop sequences (`stop_sequences` on Anthropic, `stop` on OpenAI endpoints)
    StopSequenceFilter stop_filter;
    if (is_anth) {
        extract_json_string_list(body, "stop_sequences", stop_filter.stops);
    } else {
        extract_json_string_list(body, "stop", stop_filter.stops);
    }

    // Parse optional JSON Schema constraint (`response_format` on chat, `text.format` on responses)
    json_fsm::CompiledSchema compiled_schema;
    bool has_schema = false;
    if (is_chat) {
        std::string rf_raw;
        if (extract_json_raw(body, "response_format", rf_raw)) {
            std::string serr;
            int rc = parse_schema_format_obj(rf_raw, compiled_schema, serr);
            if (rc < 0) {
                send_http(cfd, 400, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"invalid_schema\",\"message\":\"" +
                          json_escape(serr) + "\"}}");
                return;
            }
            has_schema = (rc == 1);
        }
    } else if (is_resp) {
        std::string text_raw, fmt_raw;
        if (extract_json_raw(body, "text", text_raw) && extract_json_raw(text_raw, "format", fmt_raw)) {
            std::string serr;
            int rc = parse_schema_format_obj(fmt_raw, compiled_schema, serr);
            if (rc < 0) {
                send_http(cfd, 400, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"invalid_schema\",\"message\":\"" +
                          json_escape(serr) + "\"}}");
                return;
            }
            has_schema = (rc == 1);
        }
    }

    // Responses API state preparation
    std::string resp_instructions;
    std::string prev_resp_id;
    bool resp_store = true;
    std::vector<ChatMessage> resp_clean_msgs;

    std::string prompt_str;
    if (is_comp) {
        size_t p = 0;
        bool ok = extract_json_string(body, "prompt", prompt_str);
        if (!ok && find_json_key(body, "prompt", p) && body[p] == '[') {
            int n = 0;
            for_json_array(body, p, [&](size_t elem) { ok = n++ == 0 && json_read_string(body, elem, prompt_str); });
        }
        if (!ok) return refuse("prompt must be one text (several prompts or token ids in one request are not supported)");
    } else if (is_resp) {
        resp_store = extract_json_bool(body, "store", true);
        const bool has_instr_key = [&]() { size_t p = 0; return find_json_key(body, "instructions", p); }();
        extract_json_string(body, "instructions", resp_instructions);
        extract_json_string(body, "previous_response_id", prev_resp_id);

        if (!prev_resp_id.empty()) {
            StoredResponse prev;
            if (!st.response_store.get(prev_resp_id, prev)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Previous response '" + json_escape(prev_resp_id) + "' not found\"}}");
                return;
            }
            resp_clean_msgs = prev.clean_messages;
            if (!has_instr_key && !prev.instructions.empty()) {
                resp_instructions = prev.instructions;
            }
        }

        auto input_msgs = extract_responses_input(body);
        if (input_msgs.empty()) return refuse("input has no message, or the request is not valid JSON");
        for (auto& m : input_msgs) resp_clean_msgs.push_back(std::move(m));

        std::vector<ChatMessage> prompt_msgs;
        if (!resp_instructions.empty()) {
            prompt_msgs.push_back(ChatMessage{"system", resp_instructions, "", "", ""});
        }
        prompt_msgs.insert(prompt_msgs.end(), resp_clean_msgs.begin(), resp_clean_msgs.end());
        prompt_str = st.tok.apply_chat_template(prompt_msgs, reasoning_effort, "", true);
    } else {
        auto msgs = extract_messages(body);
        if (msgs.empty()) return refuse("messages has no message, or the request is not valid JSON");
        std::string sys_top;
        if (is_anth && extract_json_text(body, "system", sys_top, 0, "\n") && !sys_top.empty()) {
            msgs.insert(msgs.begin(), ChatMessage{"system", sys_top, "", "", ""});
        }
        prompt_str = st.tok.apply_chat_template(msgs, reasoning_effort, "", true);
    }

    auto prompt_ids = st.tok.encode(prompt_str, false);
    if (prompt_ids.empty()) prompt_ids.push_back(kBosTokId);
    if (prompt_ids.size() > static_cast<size_t>(st.engine.max_seq_len())) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"message\":\"The prompt has " +
                  std::to_string(prompt_ids.size()) + " tokens, the limit is " + std::to_string(st.engine.max_seq_len()) + " (--max-seq)\"}}");
        return;
    }

    const uint64_t req_num = st.req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string rid = is_resp ? new_response_id() : "hy41-" + std::to_string(req_num);
    const int64_t created_at = static_cast<int64_t>(std::time(nullptr));
    std::vector<int32_t> out_ids;
    StepTiming tm{};

    const bool thinking = !is_comp && reasoning_effort != "no_think"; // prompt ends in <think:opensource>

    // Attach JSON Schema FSM logit mask only when requested (0 ns overhead otherwise!)
    std::shared_ptr<json_fsm::JsonSchemaConstrainedSession> fsm_session;
    if (has_schema) {
        const auto& vidx = st.get_vocab_index();
        fsm_session = std::make_shared<json_fsm::JsonSchemaConstrainedSession>(
            compiled_schema, vidx, &st.bitmask_cache, thinking);
        sp.logit_mask_fn = [fsm_session](const std::vector<int32_t>& generated,
                                         std::vector<uint64_t>& allowed_bitset) {
            (*fsm_session)(generated, allowed_bitset);
        };
    }

    // Track active/queued prefill for the 4 ms zero-overhead Smooth SSE Token Pacer
    PrefillGuard pf_guard(st.active_prefills);
    std::lock_guard<std::mutex> lk(st.eng_mu);
    if (g_stop.load() || client_gone(cfd)) return; // left while waiting for its turn
    struct FdGuard {
        std::atomic<int>& f;
        ~FdGuard() { f.store(-1); }
    } fg{st.eng_fd};
    st.eng_fd.store(cfd);

    const std::string think_end_tag = "</think:opensource>";
    static const std::string kEngineError =
        "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"code\":\"engine_error\",\"message\":\"The engine failed, see the server log\"}}";
    bool engine_ok = true;

    if (stream) {
        send_sse_headers(cfd);
        SsePacer pacer(st.active_prefills, st.sse_pace_ms);
        auto raw_send = [&](const std::string& chunk) -> bool {
            return send_all(cfd, chunk.data(), chunk.size());
        };

        bool in_think = thinking;
        std::string pending;
        std::string resp_acc_text; // accumulated clean output_text for /v1/responses

        // Anthropic: thinking goes in its own block, followed by the text block.
        int block = 0;
        auto block_start = [&]() {
            return "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(block) +
                   ",\"content_block\":" + (in_think ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"
                                                    : "{\"type\":\"text\",\"text\":\"\"}") + "}\n\n";
        };
        auto block_stop = [&]() {
            return "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(block) + "}\n\n";
        };

        if (is_anth) {
            std::string ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + rid +
                             "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(st.cfg.served_name) +
                             "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(prompt_ids.size()) +
                             ",\"output_tokens\":0}}}\n\n" + block_start();
            raw_send(ev);
        } else if (is_resp) {
            std::string ev = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"" + rid +
                             "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
                             ",\"status\":\"in_progress\",\"model\":\"" + json_escape(st.cfg.served_name) +
                             "\",\"output\":[]}}\n\n"
                             "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,"
                             "\"item\":{\"id\":\"msg_" + rid + "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n"
                             "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg_" + rid +
                             "\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n";
            raw_send(ev);
        }

        auto emit_piece = [&](const std::string& piece, bool is_think_piece) -> bool {
            if (piece.empty()) return true;
            if (is_chat) {
                const char* field = is_think_piece ? "reasoning_content" : "content";
                std::string chunk = "data: {\"id\":\"" + rid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                                    json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                                    field + "\":\"" + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                return pacer.emit(chunk, raw_send);
            } else if (is_comp) {
                std::string chunk = "data: {\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                                    json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                    json_escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                return pacer.emit(chunk, raw_send);
            } else if (is_resp) {
                if (is_think_piece) return true; // Keep reasoning out of output_text deltas
                resp_acc_text += piece;
                std::string chunk = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_" +
                                    rid + "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" +
                                    json_escape(piece) + "\"}\n\n";
                return pacer.emit(chunk, raw_send);
            } else {
                std::string chunk = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(block) +
                                    ",\"delta\":" + (is_think_piece ? "{\"type\":\"thinking_delta\",\"thinking\":\"" : "{\"type\":\"text_delta\",\"text\":\"") +
                                    json_escape(piece) + "\"}}\n\n";
                return pacer.emit(chunk, raw_send);
            }
        };

        auto flush_utf8 = [&](bool is_think_piece) -> bool {
            if (pending.empty()) return true;
            std::string finished = take_finished_utf8(pending);
            if (finished.empty()) return true;
            return emit_piece(finished, is_think_piece);
        };

        engine_ok = st.engine.generate(prompt_ids, sp, out_ids, &tm, [&](int32_t tid) -> bool {
            // Token 0 arrived: prefill is complete!
            pf_guard.mark_done();
            if (g_stop.load()) return false;
            if (tid == kEosTokId) return true;
            std::string piece = st.tok.decode_token(tid);

            if (in_think && piece == think_end_tag) {
                if (!pending.empty()) {
                    if (!emit_piece(pending, true)) return false;
                    pending.clear();
                }
                in_think = false;
                if (is_anth) {
                    std::string ev = block_stop();
                    ++block;
                    ev += block_start();
                    if (!raw_send(ev)) return false;
                }
                return true;
            }

            if (in_think) {
                pending += piece;
                return flush_utf8(true);
            }

            // Not in think: apply exact cross-boundary stop sequence filter
            std::string safe;
            const bool keep_going = stop_filter.feed(piece, safe);
            if (!safe.empty()) {
                pending += safe;
                if (!flush_utf8(false)) return false;
            }
            if (!keep_going) {
                if (!pending.empty()) {
                    emit_piece(pending, false);
                    pending.clear();
                }
                return false;
            }
            return true;
        });
        pf_guard.mark_done();

        if (!stop_filter.triggered) {
            std::string tail;
            stop_filter.flush(tail);
            if (!tail.empty()) pending += tail;
        }
        if (!pending.empty()) {
            emit_piece(pending, in_think);
            pending.clear();
        }
        if (!engine_ok) {
            pacer.emit_terminal("event: error\ndata: " + kEngineError + "\n\n", raw_send);
            return;
        }

        const bool stopped_by_seq = stop_filter.triggered;
        const bool cut = !stopped_by_seq && !out_ids.empty() && out_ids.back() != kEosTokId;

        if (is_anth) {
            const std::string stop_reason = stopped_by_seq ? "stop_sequence" : (cut ? "max_tokens" : "end_turn");
            const std::string stop_seq_json = stopped_by_seq ? ("\"" + json_escape(stop_filter.matched) + "\"") : "null";
            std::string end_ev = block_stop() +
                                 "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                                 stop_reason + "\",\"stop_sequence\":" + stop_seq_json + "},\"usage\":{\"output_tokens\":" +
                                 std::to_string(out_ids.size()) + "}}\n\n"
                                 "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            pacer.emit_terminal(end_ev, raw_send);
        } else if (is_resp) {
            const std::string resp_json = build_responses_json(
                rid, created_at, st.cfg.served_name, resp_instructions, prev_resp_id,
                resp_acc_text, cut, tm.prompt_tokens, tm.generated_tokens);
            if (resp_store) {
                resp_clean_msgs.push_back(ChatMessage{"assistant", resp_acc_text, "", "", ""});
                st.response_store.put(StoredResponse{
                    rid, resp_json, std::move(resp_clean_msgs), resp_instructions, created_at, 0});
            }
            const std::string part = "{\"type\":\"output_text\",\"text\":\"" + json_escape(resp_acc_text) + "\",\"annotations\":[]}";
            std::string end_ev =
                "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_" +
                rid + "\",\"output_index\":0,\"content_index\":0,\"text\":\"" + json_escape(resp_acc_text) + "\"}\n\n"
                "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg_" +
                rid + "\",\"output_index\":0,\"content_index\":0,\"part\":" + part + "}\n\n"
                "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_" +
                rid + "\",\"type\":\"message\",\"status\":\"" + (cut ? "incomplete" : "completed") +
                "\",\"role\":\"assistant\",\"content\":[" + part + "]}}\n\n"
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + resp_json + "}\n\n";
            pacer.emit_terminal(end_ev, raw_send);
        } else {
            const std::string finish = stopped_by_seq ? "stop" : (cut ? "length" : "stop");
            std::string done = "data: {\"id\":\"" + rid + "\",\"choices\":[{\"index\":0," + (is_comp ? "\"text\":\"\"" : "\"delta\":{}") +
                               ",\"finish_reason\":\"" + finish + "\"}],"
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                               ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}\n\n"
                               "data: [DONE]\n\n";
            pacer.emit_terminal(done, raw_send);
        }
    } else {
        std::string acc_reasoning;
        std::string acc_content;
        bool in_think = thinking;

        if (stop_filter.active()) {
            engine_ok = st.engine.generate(prompt_ids, sp, out_ids, &tm, [&](int32_t tid) -> bool {
                pf_guard.mark_done();
                if (g_stop.load() || client_gone(cfd)) return false;
                if (tid == kEosTokId) return true;
                std::string piece = st.tok.decode_token(tid);
                if (in_think && piece == think_end_tag) {
                    in_think = false;
                    return true;
                }
                if (in_think) {
                    acc_reasoning += piece;
                    return true;
                }
                std::string safe;
                const bool keep_going = stop_filter.feed(piece, safe);
                acc_content += safe;
                return keep_going;
            });
            stop_filter.flush(acc_content);
        } else {
            engine_ok = st.engine.generate(prompt_ids, sp, out_ids, &tm, [&](int32_t) -> bool {
                pf_guard.mark_done();
                return !g_stop.load() && !client_gone(cfd);
            });
        }
        pf_guard.mark_done();
        if (!engine_ok) {
            send_http(cfd, 500, "application/json", kEngineError);
            return;
        }

        const bool stopped_by_seq = stop_filter.triggered;
        const bool cut = !stopped_by_seq && !out_ids.empty() && out_ids.back() != kEosTokId;
        const std::string finish = stopped_by_seq ? "stop" : (cut ? "length" : "stop");

        std::string raw_text;
        ParsedOutput parsed;
        if (stop_filter.active()) {
            parsed.reasoning = std::move(acc_reasoning);
            parsed.content = std::move(acc_content);
            raw_text = parsed.content;
        } else {
            if (!out_ids.empty() && !cut && out_ids.back() == kEosTokId) out_ids.pop_back();
            raw_text = st.tok.decode(out_ids, false);
            parsed = Hy41Tokenizer::parse_assistant_output(raw_text, thinking);
        }

        if (is_comp) {
            std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                               json_escape(raw_text) + "\",\"finish_reason\":\"" + finish + "\"}],"
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                               ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}";
            send_http(cfd, 200, "application/json", resp);
        } else if (is_anth) {
            const std::string stop_reason = stopped_by_seq ? "stop_sequence" : (cut ? "max_tokens" : "end_turn");
            const std::string stop_seq_json = stopped_by_seq ? ("\"" + json_escape(stop_filter.matched) + "\"") : "null";
            std::string resp = "{\"id\":\"" + rid + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"content\":[{\"type\":\"text\",\"text\":\"" +
                               json_escape(parsed.content) + "\"}],\"stop_reason\":\"" + stop_reason +
                               "\",\"stop_sequence\":" + stop_seq_json + ","
                               "\"usage\":{\"input_tokens\":" + std::to_string(tm.prompt_tokens) +
                               ",\"output_tokens\":" + std::to_string(tm.generated_tokens) + "}}";
            send_http(cfd, 200, "application/json", resp);
        } else if (is_resp) {
            const std::string resp_json = build_responses_json(
                rid, created_at, st.cfg.served_name, resp_instructions, prev_resp_id,
                parsed.content, cut, tm.prompt_tokens, tm.generated_tokens);
            if (resp_store) {
                resp_clean_msgs.push_back(ChatMessage{"assistant", parsed.content, "", "", ""});
                st.response_store.put(StoredResponse{
                    rid, resp_json, std::move(resp_clean_msgs), resp_instructions, created_at, 0});
            }
            send_http(cfd, 200, "application/json", resp_json);
        } else {
            std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"chat.completion\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                               "\"content\":\"" + json_escape(parsed.content) + "\",\"reasoning_content\":\"" +
                               json_escape(parsed.reasoning) + "\"},\"finish_reason\":\"" + finish + "\"}],"
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                               ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}";
            send_http(cfd, 200, "application/json", resp);
        }
    }
}

} // namespace

int run_http_server(Hy41Engine& engine, const Hy41Tokenizer& tok, const ServerConfig& cfg) {
    ::signal(SIGINT, sig_handler);
    ::signal(SIGTERM, sig_handler);
    ::signal(SIGPIPE, SIG_IGN);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (cfg.host == "0.0.0.0" || cfg.host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, cfg.host == "localhost" ? "127.0.0.1" : cfg.host.c_str(), &addr.sin_addr) != 1) {
        // Going on would leave the address at 0.0.0.0, open to the whole network.
        std::fprintf(stderr, "[hy41_serve] --host needs an IPv4 address or localhost, not \"%s\"\n", cfg.host.c_str());
        ::close(lfd);
        engine.stop_workers();
        return 1;
    }

    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 64) != 0) {
        std::perror("bind/listen");
        ::close(lfd);
        return 1;
    }

    ServerState state(engine, tok, cfg);
    if (const char* env_pace = std::getenv("HY41_SSE_PACE_MS")) {
        int v = std::atoi(env_pace);
        state.sse_pace_ms = (v > 0) ? v : 0;
    }

    std::fprintf(stderr, "[hy41_serve] Listening on http://%s:%d (model=%s, TP=%d, DFly2.1=%s, pace=%dms)\n",
                 cfg.host.c_str(), cfg.port, cfg.served_name.c_str(),
                 engine.world_size(), engine.has_dfly2() ? "ON" : "OFF", state.sse_pace_ms);

    while (!g_stop.load()) {
        struct timeval tv{1, 0};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        // A client that stops reading its stream would otherwise keep the engine from everyone else.
        const struct timeval io_timeout{kClientTimeoutSec, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));

        state.active_conns.fetch_add(1, std::memory_order_relaxed);
        std::thread([cfd, &state]() { handle_client(cfd, state); }).detach();
    }

    ::close(lfd);
    // A request that is reading a long prompt only notices the stop at its next token. The engine must outlive it.
    // If that takes over 2 s, the reply may be stuck in send() to a client that stopped reading: end that connection.
    for (int w = 0; !state.eng_mu.try_lock(); ++w) {
        const int fd = w >= 200 ? state.eng_fd.load() : -1;
        if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    state.eng_mu.unlock();
    for (int w = 0; w < 200 && state.active_conns.load(std::memory_order_relaxed) > 0; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    engine.stop_workers();
    return 0;
}

} // namespace hy41::server

// ============================================================================
// Standalone hy41_serve Binary Entry Point (Rank 0)
// ============================================================================
int main(int argc, char** argv) {
    hy41::EngineConfig ecfg;
    hy41::server::ServerConfig scfg;
    ecfg.rank = 0;
    ecfg.chat_cache_mb = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--pack" && i + 1 < argc)        ecfg.pack_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc)  ecfg.engram_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc)          ecfg.world_size = std::atoi(argv[++i]);
        else if (a == "--peer-ip" && i + 1 < argc)     ecfg.comm_cfg.peer_ip = argv[++i];
        else if (a == "--peers" && i + 1 < argc) {
            std::string list = argv[++i];
            size_t p = 0;
            while (p < list.size()) {
                size_t c = list.find(',', p);
                if (c == std::string::npos) c = list.size();
                ecfg.comm_cfg.all_peer_ips.push_back(list.substr(p, c - p));
                p = c + 1;
            }
        }
        else if (a == "--tcp-port" && i + 1 < argc)    ecfg.comm_cfg.tcp_port = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc)     ecfg.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--chat-cache-mb" && i + 1 < argc) ecfg.chat_cache_mb = std::atoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc)     ecfg.dfly_draft_k = std::atoi(argv[++i]);
        else if (a == "--conf-stop" && i + 1 < argc)   ecfg.dfly_conf_stop = std::strtof(argv[++i], nullptr);
        else if (a == "--no-dfly2")                    ecfg.enable_dfly2 = false;
        else if (a == "--no-engram")                   ecfg.enable_engram = false;
        else if (a == "--no-fuse012")                  ecfg.dfly_fuse012 = false;
        else if (a == "--host" && i + 1 < argc)        scfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc)        scfg.port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc)  scfg.served_name = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc)   scfg.tokenizer_path = argv[++i];
    }
    if (ecfg.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --pack <dir> --tp <1|2|4> [--peers r0,r1,...] [--port 8000]\n", argv[0]);
        return 1;
    }
    if (ecfg.chat_cache_mb < 0) ecfg.chat_cache_mb = (ecfg.world_size == 1) ? 4096 : 0; // about 8 chats of 32K tokens; not yet run on several Sparks
    if (scfg.tokenizer_path.empty()) scfg.tokenizer_path = ecfg.pack_dir + "/tokenizer.json";

    hy41::server::Hy41Tokenizer tok;
    std::string err;
    if (!tok.load(scfg.tokenizer_path, &err)) {
        std::fprintf(stderr, "[hy41_serve] Tokenizer error: %s\n", err.c_str());
        return 1;
    }
    hy41::Hy41Engine engine;
    if (!engine.init(ecfg, &err)) {
        std::fprintf(stderr, "[hy41_serve] Engine init error: %s\n", err.c_str());
        return 1;
    }
    return hy41::server::run_http_server(engine, tok, scfg);
}
