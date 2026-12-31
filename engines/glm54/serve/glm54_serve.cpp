// ============================================================================
// glm54_serve.cpp — Clean-Room Zero-Dependency Production Agent HTTP/1.1 + SSE
//                   API Server for RadixArk/GLM-5.4-NVFP4 on 4x DGX Spark
//
// Endpoints:
//   GET    /health
//   GET    /v1/models
//   POST   /v1/chat/completions  (streaming SSE & JSON, reasoning_content, tool_calls, response_format, stop)
//   POST   /v1/completions       (streaming SSE & JSON, stop)
//   POST   /v1/responses         (stateful LRU, previous_response_id, instructions, store, stream, text.format)
//   GET    /v1/responses/{id}
//   DELETE /v1/responses/{id}
//   POST   /v1/messages          (Anthropic Messages API, streaming SSE & JSON, exact stop_sequences)
//   POST   /tokenize
//   POST   /detokenize
// ============================================================================

#include "glm54_capi.h"
#include "glm54_unicode.h"
#include "glm54_config.h"
#include "glm54_json_fsm.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace glm54::serve {
namespace {

static std::atomic<bool> g_stop{false};
static std::atomic<int>  g_active_prefills{0};
static std::atomic<uint64_t> g_req_seq{1};

static void sig_handler(int) { g_stop.store(true); }

static int g_client_timeout_sec = 30; // no bytes read or accepted by the client for this long

// FIN by itself just ends the request. With no events requested, poll
// reports only an error or hangup, even when EOF stays readable.
static bool client_gone(int fd, int wait_ms = 0) {
    pollfd p{fd, 0, 0};
    return ::poll(&p, 1, wait_ms) > 0;
}

static bool send_all(int fd, const void* data, size_t n);
static constexpr std::string_view kHttpVersion = "HTTP/1.1 ";

// A closed socket alone cannot distinguish a complete answer from a shutdown.
struct Client {
    int fd;
    bool chunked = false;

    bool send_sse(std::string_view data) const {
        if (data.empty()) return true; // Only the last event may end the reply.
        if (!chunked) return send_all(fd, data.data(), data.size());
        char size[32];
        std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
        std::string chunk;
        chunk.reserve(data.size() + sizeof(size));
        chunk.append(size).append(data).append("\r\n");
        return send_all(fd, chunk.data(), chunk.size());
    }
};

static const std::string kSseHeaders =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
    "Access-Control-Allow-Origin: *\r\nConnection: close\r\n";
static const std::string kChunkedHeaders = kSseHeaders + "Transfer-Encoding: chunked\r\n\r\n";
static const std::string kPlainHeaders = kSseHeaders + "\r\n";

// Optional constrained-generation hook so unit tests that include glm54_serve.cpp
// without libglm54 can either install a custom mock or rely on glm54_engine_generate,
// while production builds strongly link glm54_engine_generate_constrained.
using GenerateConstrainedFn = int (*)(
    glm54_engine_t*, const int32_t*, size_t, const glm54_sample_params_t*,
    glm54_token_cb_t, void*, glm54_logit_mask_cb_t, void*, glm54_gen_stats_t*);

[[maybe_unused]] static GenerateConstrainedFn g_generate_constrained_hook = nullptr;

static constexpr int kShuttingDown = -503; // server-side cancellation, separate from engine failures

static int invoke_engine_generate(
    glm54_engine_t* eng,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t* params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    glm54_gen_stats_t* out_stats,
    Client client_fd,
    int* line_sent = nullptr) // bytes of kHttpVersion sent early. Null for streams, whose headers have already been sent
{
    // Remember when shutdown, rather than the token callback, cut off the reply.
    struct Watch {
        glm54_token_cb_t cb;
        void* ctx;
        Client client;
        int* line_sent;
        bool interrupted = false;
        int probes = 0;
        std::chrono::steady_clock::time_point first{};

        bool gone(int reset_wait_ms = 0) {
            const int fd = client.fd;
            pollfd p{fd, POLLRDHUP, 0};
            if (::poll(&p, 1, 0) <= 0) return false;
            if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;

            // FIN alone means the request is over. Only a write can show that
            // the peer has closed, and it may read some of them before it does.
            // So write now, then after 1, 2, 4... seconds. For JSON send one byte
            // of the version each time, since generation can still fail and
            // change the status. SSE allows comments.
            const auto now = std::chrono::steady_clock::now();
            if (probes == 0) first = now;
            else if (now - first < std::chrono::seconds(1LL << std::min(probes - 1, 30))) return false;
            ++probes;
            if (line_sent) {
                if (*line_sent >= static_cast<int>(kHttpVersion.size())) return false;
                if (!send_all(fd, kHttpVersion.data() + (*line_sent)++, 1)) return true;
            } else if (!client.send_sse(":\n\n")) return true;

            // A reset takes a round trip. Wait only before starting the engine.
            return client_gone(fd, reset_wait_ms);
        }
    } watch{cb, user_ctx, client_fd, line_sent};
    if (watch.gone(50)) return -1;
    if (g_stop.load()) return kShuttingDown;
    cb = [](int32_t tid, int fin, void* u) -> int {
        auto* w = static_cast<Watch*>(u);
        const int rc = w->cb(tid, fin, w->ctx);
        // A final token or a matched stop sequence already ended the reply.
        if (rc || fin) return rc;
        w->interrupted = g_stop.load();
        return w->interrupted || w->gone();
    };
    auto constrained = g_generate_constrained_hook;
#ifndef main
    if (!constrained) constrained = glm54_engine_generate_constrained;
#endif
    const int rc = mask_cb && constrained
        ? constrained(eng, prompt_tokens, prompt_len, params, cb, &watch, mask_cb, mask_ctx, out_stats)
        : glm54_engine_generate(eng, prompt_tokens, prompt_len, params, cb, &watch, out_stats);
    // The engine can return success when the callback asked it to stop.
    return watch.interrupted ? kShuttingDown : rc;
}

static json_fsm::BitmaskLruCache& default_bitmask_cache() {
    static json_fsm::BitmaskLruCache cache(json_fsm::BitmaskLruCache::kCapacity);
    return cache;
}

static int64_t unix_now_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

static std::string make_unique_id(const char* prefix) {
    const uint64_t seq = g_req_seq.fetch_add(1, std::memory_order_relaxed);
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::string(prefix) + std::to_string(seq) + "_" + std::to_string(ts);
}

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

// ============================================================================
// Minimal JSON helpers (escape/unescape + field extraction)
// ============================================================================
static std::string json_escape(const std::string& s) {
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

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static void append_utf8(std::string& out, uint32_t cp) {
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

// Takes the finished UTF-8 characters out of `buf` and leaves a character that is still missing bytes for the next token.
// With `last`, and for bytes that are not UTF-8, U+FFFD is written instead: JSON must be valid UTF-8.
static std::string take_utf8(std::string& buf, bool last) {
    std::string out;
    size_t i = 0;
    while (i < buf.size()) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        const size_t len = (c < 0x80) ? 1 : (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
        size_t k = 1;
        while (k < len && i + k < buf.size()) {
            const auto d = static_cast<unsigned char>(buf[i + k]);
            if ((d & 0xC0) != 0x80) break;
            // Reject overlong encodings, surrogates and values above U+10FFFF.
            if (k == 1 && ((c == 0xE0 && d < 0xA0) || (c == 0xED && d >= 0xA0) ||
                           (c == 0xF0 && d < 0x90) || (c == 0xF4 && d >= 0x90))) break;
            ++k;
        }
        if (k < len && i + k == buf.size() && !last) break;
        if (len != 0 && k == len) out.append(buf, i, len);
        else out += "\xEF\xBF\xBD";
        i += k;
    }
    buf.erase(0, i);
    return out;
}

static uint32_t parse_hex4(const std::string& s, size_t i) {
    uint32_t v = 0;
    for (int k = 0; k < 4 && i + k < s.size(); ++k) {
        char c = s[i + k];
        v <<= 4;
        if      (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
    }
    return v;
}

static bool parse_jstr(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char e = s[++i];
            ++i;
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
                    uint32_t cp = parse_hex4(s, i);
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = parse_hex4(s, i + 2);
                        i += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
}

static bool skip_jval(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') { std::string tmp; return parse_jstr(s, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        int depth = 0;
        bool in_s = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_s) {
                if (c == '\\' && i < s.size()) ++i;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') { if (--depth == 0) break; }
            }
        }
        return depth == 0;
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    return i != start;
}

// Text given as a string, a list of strings, or a list of parts like {"type":"text","text":"..."}. Anything else is skipped.
// Return the number of plain strings so completions can distinguish a batch from text parts.
static size_t parse_text(const std::string& s, size_t& i, std::string& out) {
    out.clear();
    if (i < s.size() && s[i] == '"') { parse_jstr(s, i, out); return 1; }
    if (i >= s.size() || s[i] != '[') { skip_jval(s, i); return 0; }
    const size_t beg = i;
    skip_jval(s, i); // one past the closing bracket
    size_t p = beg + 1;
    std::string k, v;
    size_t strings = 0;
    bool in_part = false;
    while (p < i) {
        skip_ws(s, p);
        if (p >= i) break;
        if (s[p] == '{' && !in_part) { in_part = true; ++p; continue; }
        if (s[p] == '}') { in_part = false; ++p; continue; }
        if (s[p] != '"') { const size_t at = p; skip_jval(s, p); if (p == at) ++p; continue; }
        if (!parse_jstr(s, p, k)) break;
        if (!in_part) { ++strings; out += k; continue; }
        skip_ws(s, p);
        if (p < i && s[p] == ':') ++p;
        skip_ws(s, p);
        if (k == "text" && p < i && s[p] == '"') { if (parse_jstr(s, p, v)) out += v; }
        else skip_jval(s, p);
    }
    return strings;
}

static void parse_stop_field(const std::string& s, size_t& i, std::vector<std::string>& out) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
        std::string v;
        if (parse_jstr(s, i, v) && !v.empty()) out.push_back(std::move(v));
        return;
    }
    if (s[i] != '[') { skip_jval(s, i); return; }
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == ']') { if (i < s.size()) ++i; break; }
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '"') {
            std::string v;
            if (parse_jstr(s, i, v) && !v.empty()) out.push_back(std::move(v));
        } else {
            const size_t at = i;
            skip_jval(s, i);
            if (i == at) ++i;
        }
    }
}

// ============================================================================
// O(N) Flat Byte Trie for Special Tokens (1-cycle reject, O(L_max) lookup)
// ============================================================================
class SpecialTokenTrie {
public:
    struct Edge {
        uint8_t  byte = 0;
        uint32_t next = 0;
    };
    struct TrieNode {
        uint32_t edge_offset = 0;
        uint16_t edge_count  = 0;
        int32_t  token_id    = -1;
    };

    SpecialTokenTrie() { clear(); }

    void clear() {
        start_mask_[0] = start_mask_[1] = start_mask_[2] = start_mask_[3] = 0ULL;
        nodes_.clear();
        edges_.clear();
        max_len_ = 0;
    }

    void build(const std::vector<std::pair<std::string, int32_t>>& specials) {
        clear();
        struct BuildNode {
            std::vector<Edge> edges;
            int32_t token_id = -1;
        };
        std::vector<BuildNode> bn(1);

        for (const auto& sp : specials) {
            if (sp.first.empty()) continue;
            const uint8_t b0 = static_cast<uint8_t>(sp.first[0]);
            start_mask_[b0 >> 6] |= (1ULL << (b0 & 63));
            if (sp.first.size() > max_len_) max_len_ = sp.first.size();

            uint32_t cur = 0;
            for (unsigned char uc : sp.first) {
                uint8_t b = static_cast<uint8_t>(uc);
                uint32_t nxt = 0;
                bool found = false;
                for (const auto& e : bn[cur].edges) {
                    if (e.byte == b) { nxt = e.next; found = true; break; }
                }
                if (!found) {
                    nxt = static_cast<uint32_t>(bn.size());
                    bn[cur].edges.push_back({b, nxt});
                    bn.emplace_back();
                }
                cur = nxt;
            }
            if (bn[cur].token_id < 0) {
                bn[cur].token_id = sp.second;
            }
        }

        nodes_.resize(bn.size());
        size_t total_edges = 0;
        for (const auto& n : bn) total_edges += n.edges.size();
        edges_.reserve(total_edges);

        for (size_t i = 0; i < bn.size(); ++i) {
            auto& ev = bn[i].edges;
            std::sort(ev.begin(), ev.end(), [](const Edge& a, const Edge& b) { return a.byte < b.byte; });
            nodes_[i].edge_offset = static_cast<uint32_t>(edges_.size());
            nodes_[i].edge_count  = static_cast<uint16_t>(ev.size());
            nodes_[i].token_id    = bn[i].token_id;
            edges_.insert(edges_.end(), ev.begin(), ev.end());
        }
    }

    inline bool could_start(uint8_t b) const noexcept {
        return ((start_mask_[b >> 6] >> (b & 63)) & 1ULL) != 0ULL;
    }

    inline bool match_longest(const char* data, size_t len, int32_t& out_id, size_t& out_len) const noexcept {
        if (len == 0 || nodes_.empty()) return false;
        const uint8_t b0 = static_cast<uint8_t>(data[0]);
        if (!could_start(b0)) return false; // 1-cycle fast reject

        uint32_t node = 0;
        int32_t best_id = -1;
        size_t best_len = 0;
        const size_t limit = std::min(len, max_len_);

        for (size_t i = 0; i < limit; ++i) {
            const uint8_t c = static_cast<uint8_t>(data[i]);
            const TrieNode& tn = nodes_[node];
            const Edge* base = edges_.data() + tn.edge_offset;
            const uint16_t cnt = tn.edge_count;
            uint32_t next_node = 0;
            bool found = false;

            if (cnt <= 8) {
                for (uint16_t k = 0; k < cnt; ++k) {
                    if (base[k].byte == c) { next_node = base[k].next; found = true; break; }
                    if (base[k].byte > c) break;
                }
            } else {
                uint16_t lo = 0, hi = cnt;
                while (lo < hi) {
                    uint16_t mid = static_cast<uint16_t>(lo + ((hi - lo) >> 1));
                    if (base[mid].byte < c) lo = static_cast<uint16_t>(mid + 1);
                    else hi = mid;
                }
                if (lo < cnt && base[lo].byte == c) {
                    next_node = base[lo].next;
                    found = true;
                }
            }
            if (!found) break;
            node = next_node;
            if (nodes_[node].token_id >= 0) {
                best_id = nodes_[node].token_id;
                best_len = i + 1;
            }
        }
        if (best_len > 0) {
            out_id = best_id;
            out_len = best_len;
            return true;
        }
        return false;
    }

    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }
    size_t max_len()    const noexcept { return max_len_; }
    bool   empty()      const noexcept { return max_len_ == 0; }

private:
    uint64_t start_mask_[4] = {0, 0, 0, 0};
    std::vector<TrieNode> nodes_;
    std::vector<Edge> edges_;
    size_t max_len_ = 0;
};

// ============================================================================
// HuggingFace tokenizer.json Byte-Level BPE Tokenizer (Zero External Deps)
// ============================================================================
class HfBpeTokenizer {
public:
    bool load(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

        // A partial download may already contain a usable-looking vocabulary.
        size_t end = 0;
        skip_ws(s, end);
        if (end == s.size() || s[end] != '{' || !skip_jval(s, end)) return false;

        piece_to_id_.clear();
        special_to_id_.clear();
        special_list_.clear();
        id_to_piece_.clear();
        id_is_special_.clear();
        id_is_added_.clear();
        merge_rank_.clear();
        special_trie_.clear();

        // Build GPT-2 / HuggingFace ByteLevel unicode bijection (bytes 0..255 <-> printable UTF-8)
        init_byte_tables();

        // Read direct members in any order. A merge operand or vocabulary
        // entry can have the same name as a tokenizer setting.
        auto member = [&](size_t pos, const char* name) -> size_t {
            if (pos == std::string::npos) return pos;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos++] != '{') return std::string::npos;
            for (;;) {
                skip_ws(s, pos);
                std::string key;
                if (!parse_jstr(s, pos, key)) break;
                skip_ws(s, pos);
                if (pos >= s.size() || s[pos++] != ':') break;
                skip_ws(s, pos);
                if (key == name && pos < s.size()) return pos;
                if (!skip_jval(s, pos)) break;
                skip_ws(s, pos);
                if (pos >= s.size() || s[pos++] != ',') break;
            }
            return std::string::npos;
        };

        // 1. Parse "added_tokens" (special tokens like <|system|>, <|user|>, <|assistant|>, <think>, ...)
        if (size_t arr = member(0, "added_tokens"); arr != std::string::npos) {
            if (s[arr] == '[') {
                size_t i = arr + 1;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] == ']') break;
                    if (s[i] == ',') { ++i; continue; }
                    if (s[i] != '{') { skip_jval(s, i); continue; }
                    ++i;
                    int32_t tid = -1;
                    std::string content;
                    bool special = false;
                    while (i < s.size()) {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] == '}') { ++i; break; }
                        if (s[i] == ',') { ++i; continue; }
                        std::string k;
                        if (!parse_jstr(s, i, k)) break;
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ':') ++i;
                        skip_ws(s, i);
                        if (k == "id") {
                            tid = std::atoi(s.c_str() + i);
                            skip_jval(s, i);
                        } else if (k == "content") {
                            parse_jstr(s, i, content);
                        } else if (k == "special") {
                            special = (s.compare(i, 4, "true") == 0);
                            skip_jval(s, i);
                        } else {
                            skip_jval(s, i);
                        }
                    }
                    if (tid >= 0 && !content.empty()) {
                        special_to_id_[content] = tid;
                        special_list_.push_back({content, tid});
                        if (tid >= static_cast<int32_t>(id_to_piece_.size())) {
                            id_to_piece_.resize(static_cast<size_t>(tid) + 1);
                            id_is_special_.resize(static_cast<size_t>(tid) + 1, false);
                            id_is_added_.resize(static_cast<size_t>(tid) + 1, false);
                        }
                        id_to_piece_[tid] = content;
                        id_is_special_[tid] = special;
                        id_is_added_[tid] = true;
                    }
                }
            }
        }
        // Sort specials longest-first and build flat O(N) SpecialTokenTrie
        std::sort(special_list_.begin(), special_list_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        special_trie_.build(special_list_);

        const size_t model = member(0, "model");
        const size_t flag = member(model, "ignore_merges");
        ignore_merges_ = flag != std::string::npos && s.compare(flag, 4, "true") == 0;

        // Also accept files with vocab and merges at the top level.
        auto bpe_member = [&](const char* name) {
            const size_t pos = member(model, name);
            return pos == std::string::npos ? member(0, name) : pos;
        };
        size_t i = bpe_member("vocab");
        if (i == std::string::npos || s[i] != '{') return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size() || s[i] == '}') { ++i; break; }
            if (s[i] == ',') { ++i; continue; }
            std::string tok;
            if (!parse_jstr(s, i, tok)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_ws(s, i);
            int32_t tid = std::atoi(s.c_str() + i);
            skip_jval(s, i);
            if (tid >= 0) {
                piece_to_id_[tok] = tid;
                if (tid >= static_cast<int32_t>(id_to_piece_.size())) {
                    id_to_piece_.resize(static_cast<size_t>(tid) + 1);
                    id_is_special_.resize(static_cast<size_t>(tid) + 1, false);
                    id_is_added_.resize(static_cast<size_t>(tid) + 1, false);
                }
                if (id_to_piece_[tid].empty()) id_to_piece_[tid] = tok;
            }
        }

        // 3. Parse model.merges (handles both ["a b", ...] and [["a","b"], ...] formats!)
        if (size_t mi = bpe_member("merges"); mi != std::string::npos) {
            if (s[mi] == '[') {
                ++mi;
                int rank = 0;
                while (mi < s.size()) {
                    skip_ws(s, mi);
                    if (mi >= s.size() || s[mi] == ']') break;
                    if (s[mi] == ',') { ++mi; continue; }
                    std::string a, b;
                    if (s[mi] == '"') {
                        std::string pair;
                        if (!parse_jstr(s, mi, pair)) break;
                        size_t sp = pair.find(' ');
                        if (sp != std::string::npos) {
                            a = pair.substr(0, sp);
                            b = pair.substr(sp + 1);
                        }
                    } else if (s[mi] == '[') {
                        ++mi;
                        parse_jstr(s, mi, a);
                        skip_ws(s, mi);
                        if (mi < s.size() && s[mi] == ',') ++mi;
                        parse_jstr(s, mi, b);
                        skip_ws(s, mi);
                        if (mi < s.size() && s[mi] == ']') ++mi;
                    } else {
                        skip_jval(s, mi);
                        continue;
                    }
                    if (!a.empty() && !b.empty()) {
                        merge_rank_[a + '\0' + b] = rank++;
                    }
                }
            }
        }

        // Build vocab index once for O(1) first-byte pruned JSON Schema FSM bitmasks
        vocab_index_.build(
            id_to_piece_.size(),
            [this](int32_t tid) -> std::string {
                if (tid < 0 || static_cast<size_t>(tid) >= id_to_piece_.size()) return "";
                const std::string& p = id_to_piece_[static_cast<size_t>(tid)];
                if (p.empty()) return "";
                if (p == "</think>") return p;
                if (id_is_special_[static_cast<size_t>(tid)]) return "";
                if (id_is_added_[static_cast<size_t>(tid)]) return p;
                return byte_level_decode(p);
            },
            [](int32_t tid) -> bool { return glm54::is_eos_token(tid); });

        std::printf("[glm54_serve] Loaded tokenizer: vocab=%zu, merges=%zu, specials=%zu\n",
                    piece_to_id_.size(), merge_rank_.size(), special_list_.size());
        return !piece_to_id_.empty();
    }

    // Strict O(N) encoding via flat SpecialTokenTrie (no O(N^2) special-token scan!)
    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        const size_t n = text.size();
        const char* data = text.data();
        size_t pos = 0;
        size_t plain_start = 0;
        while (pos < n) {
            int32_t sp_id = -1;
            size_t sp_len = 0;
            if (special_trie_.match_longest(data + pos, n - pos, sp_id, sp_len)) {
                if (pos > plain_start) {
                    encode_plain(text.substr(plain_start, pos - plain_start), ids);
                }
                ids.push_back(sp_id);
                pos += sp_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
        if (n > plain_start) {
            encode_plain(text.substr(plain_start, n - plain_start), ids);
        }
        return ids;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
        if (id_is_special_[id]) return skip_special ? "" : id_to_piece_[id];
        if (id_is_added_[id]) return id_to_piece_[id];
        return byte_level_decode(id_to_piece_[id]);
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

    size_t vocab_size() const noexcept { return id_to_piece_.size(); }
    const SpecialTokenTrie& special_trie() const noexcept { return special_trie_; }
    const json_fsm::TokenVocabIndex& vocab_index() const noexcept { return vocab_index_; }

private:
    void init_byte_tables() {
        std::vector<bool> keep(256, false);
        for (int b = 33;  b <= 126; ++b) keep[b] = true;
        for (int b = 161; b <= 172; ++b) keep[b] = true;
        for (int b = 174; b <= 255; ++b) keep[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = keep[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
            std::string u;
            append_utf8(u, cp);
            byte_to_utf8_[b] = u;
            utf8_to_byte_[u] = static_cast<uint8_t>(b);
        }
    }

    std::string byte_level_decode(const std::string& piece) const {
        std::string out;
        size_t i = 0;
        while (i < piece.size()) {
            unsigned char c = static_cast<unsigned char>(piece[i]);
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > piece.size()) len = piece.size() - i;
            std::string ch = piece.substr(i, len);
            auto it = utf8_to_byte_.find(ch);
            if (it != utf8_to_byte_.end()) out.push_back(static_cast<char>(it->second));
            else out += ch;
            i += len;
        }
        return out;
    }

    void bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        if (ignore_merges_) {
            std::string whole;
            whole.reserve(chunk.size());
            for (unsigned char b : chunk) whole += byte_to_utf8_[b];
            const auto it = piece_to_id_.find(whole);
            if (it != piece_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char b : chunk) syms.push_back(byte_to_utf8_[b]);

        // Merge the best-ranked pair first, leftmost on a tie. A queue of pairs keeps long chunks
        // (a paragraph of Chinese is one chunk) from rescanning everything after each merge.
        const int n = static_cast<int>(syms.size());
        std::vector<int> prev(syms.size()), next(syms.size());
        for (int k = 0; k < n; ++k) { prev[k] = k - 1; next[k] = k + 1; }
        struct Pair { int rank, left; size_t len; }; // len: joined size, to notice that a side has changed
        auto later = [](const Pair& a, const Pair& b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(later)> queue(later);
        auto add_pair = [&](int k) {
            if (k < 0 || next[k] >= n) return;
            const auto it = merge_rank_.find(syms[k] + '\0' + syms[next[k]]);
            if (it != merge_rank_.end()) queue.push({it->second, k, syms[k].size() + syms[next[k]].size()});
        };
        for (int k = 0; k + 1 < n; ++k) add_pair(k);
        while (!queue.empty()) {
            const Pair p = queue.top();
            queue.pop();
            const int k = p.left;
            if (syms[k].empty() || next[k] >= n || syms[k].size() + syms[next[k]].size() != p.len) continue;
            const int r = next[k];
            syms[k] += syms[r];
            syms[r].clear();
            next[k] = next[r];
            if (next[k] < n) prev[next[k]] = k;
            add_pair(prev[k]);
            add_pair(k);
        }
        for (const auto& sym : syms) {
            if (sym.empty()) continue;
            auto it = piece_to_id_.find(sym);
            if (it != piece_to_id_.end()) out.push_back(it->second);
        }
    }

    void encode_plain(const std::string& bytes, std::vector<int32_t>& out) const {
        // Keep ASCII (including contractions) verbatim. Give each other
        // character one class byte, so the same matcher counts characters.
        std::string classes;
        std::vector<size_t> offsets;
        const size_t first = std::find_if(bytes.begin(), bytes.end(),
            [](unsigned char c) { return c >= 0x80; }) - bytes.begin();
        if (first < bytes.size()) {
            classes.assign(bytes, 0, first);
            for (size_t i = first; i < bytes.size();) {
                offsets.push_back(i);
                const auto b = static_cast<unsigned char>(bytes[i]);
                if (b < 0x80) { classes.push_back(bytes[i++]); continue; }
                size_t len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
                uint32_t cp = b & (0x7F >> len);
                for (size_t k = 1; k < len; ++k) {
                    if (i+k >= bytes.size() || (bytes[i+k] & 0xC0) != 0x80) { len = 1; break; }
                    cp = (cp << 6) | (bytes[i+k] & 0x3F);
                }
                classes.push_back(len == 1 ? '.' : split_class(cp));
                i += len;
            }
            offsets.push_back(bytes.size());
        }
        const auto& text = offsets.empty() ? bytes : classes;
        auto offset = [&](size_t i) { return i <= first ? i : offsets[i-first]; };
        auto emit = [&](size_t i, size_t count) {
            bpe_chunk(bytes.substr(offset(i), offset(i + count) - offset(i)), out);
        };

        // Exact GLM-5.4 / cl100k_base pre-tokenizer regex:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        auto is_letter = [](unsigned char c) { return std::isalpha(c) != 0; };
        auto is_digit  = [](unsigned char c) { return std::isdigit(c) != 0; };
        auto is_ws     = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
        auto is_nl     = [](unsigned char c) { return c == '\n' || c == '\r'; };
        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c == '\'' && i + 1 < n) {
                char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
                char c2 = (i + 2 < n) ? static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2]))) : '\0';
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    emit(i, 2); i += 2; continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit(i, 3); i += 3; continue;
                }
            }
            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
                emit(i, j - i); i = j; continue;
            }
            if (!is_nl(c) && !is_digit(c) && i + 1 < n && is_letter(static_cast<unsigned char>(text[i + 1]))) {
                size_t j = i + 2;
                while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
                emit(i, j - i); i = j; continue;
            }
            // 3. \p{N}{1,3} (NO leading space!)
            if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && j - i < 3 && is_digit(static_cast<unsigned char>(text[j]))) ++j;
                emit(i, j - i); i = j; continue;
            }
            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            if ((!is_ws(c) && !is_letter(c) && !is_digit(c)) ||
                (c == ' ' && i + 1 < n && !is_ws(static_cast<unsigned char>(text[i + 1])) &&
                 !is_letter(static_cast<unsigned char>(text[i + 1])) &&
                 !is_digit(static_cast<unsigned char>(text[i + 1])))) {
                size_t j = (c == ' ') ? (i + 1) : i;
                while (j < n) {
                    unsigned char cj = static_cast<unsigned char>(text[j]);
                    if (is_ws(cj) || is_letter(cj) || is_digit(cj)) break;
                    ++j;
                }
                while (j < n && is_nl(static_cast<unsigned char>(text[j]))) ++j;
                emit(i, j - i); i = j; continue;
            }
            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_ws(c)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws(static_cast<unsigned char>(text[j]))) {
                    if (is_nl(static_cast<unsigned char>(text[j]))) last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    size_t end_nl = last_nl + 1;
                    emit(i, end_nl - i); i = end_nl; continue;
                }
                if (j < n && j - i > 1) {
                    // \s+(?!\S): leave last space for the next token!
                    emit(i, (j - 1) - i); i = j - 1; continue;
                }
                emit(i, j - i); i = j; continue;
            }
            emit(i, 1);
            ++i;
        }
    }

    bool ignore_merges_ = false;
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_list_;
    SpecialTokenTrie special_trie_;
    std::vector<std::string> id_to_piece_;
    std::vector<bool> id_is_special_;
    std::vector<bool> id_is_added_;
    std::unordered_map<std::string, int> merge_rank_;
    json_fsm::TokenVocabIndex vocab_index_;
};

// ============================================================================
// Exact Cross-Token-Boundary Stop Sequence Matcher (0 ns when empty)
// ============================================================================
class StopSequenceMatcher {
public:
    void reset(const std::vector<std::string>& stop_seqs) {
        seqs_.clear();
        pending_.clear();
        matched_.clear();
        max_len_ = 0;
        hit_ = false;
        for (const auto& s : stop_seqs) {
            if (!s.empty()) {
                seqs_.push_back(s);
                if (s.size() > max_len_) max_len_ = s.size();
            }
        }
    }

    bool active() const noexcept { return !seqs_.empty(); }
    bool hit()    const noexcept { return hit_; }
    const std::string& matched() const noexcept { return matched_; }

    // Push decoded UTF-8 piece. Returns text safe to emit immediately.
    // On match, strips the matched stop sequence and trailing text, and sets hit() == true.
    std::string push(const std::string& piece, bool is_final) {
        if (seqs_.empty()) return piece;
        if (hit_) return {};
        pending_ += piece;

        size_t best_end = std::string::npos;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t si = 0; si < seqs_.size(); ++si) {
            const size_t pos = pending_.find(seqs_[si]);
            if (pos != std::string::npos) {
                const size_t end = pos + seqs_[si].size();
                if (end < best_end || (end == best_end && pos < best_pos)) {
                    best_end = end;
                    best_pos = pos;
                    best_idx = si;
                }
            }
        }
        if (best_pos != std::string::npos) {
            hit_ = true;
            matched_ = seqs_[best_idx];
            std::string emit = pending_.substr(0, best_pos);
            pending_.clear();
            return emit;
        }
        if (is_final) {
            std::string emit;
            emit.swap(pending_);
            return emit;
        }
        // Hold back the longest suffix that is a proper prefix of any stop sequence
        size_t hold = 0;
        const size_t max_check = std::min(pending_.size(), max_len_ > 0 ? max_len_ - 1 : 0);
        for (size_t len = max_check; len > 0; --len) {
            const size_t off = pending_.size() - len;
            bool is_prefix = false;
            for (const auto& seq : seqs_) {
                if (seq.size() > len && pending_.compare(off, len, seq, 0, len) == 0) {
                    is_prefix = true;
                    break;
                }
            }
            if (is_prefix) { hold = len; break; }
        }
        const size_t emit_len = pending_.size() - hold;
        std::string emit = pending_.substr(0, emit_len);
        pending_.erase(0, emit_len);
        return emit;
    }

private:
    std::vector<std::string> seqs_;
    std::string pending_;
    std::string matched_;
    size_t max_len_ = 0;
    bool hit_ = false;
};

// ============================================================================
// Socket Send & 4 ms Zero-Overhead Smooth SSE Token Pacer
// ============================================================================
static bool send_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            ::shutdown(fd, SHUT_RDWR); // so later sends do not wait for this client again
            return false;
        }
        sent += static_cast<size_t>(w);
    }
    return true;
}

class ActivePrefillGuard {
public:
    explicit ActivePrefillGuard(std::atomic<int>& counter) : counter_(counter), active_(true) {
        counter_.fetch_add(1, std::memory_order_relaxed);
    }
    ~ActivePrefillGuard() { release(); }
    ActivePrefillGuard(const ActivePrefillGuard&) = delete;
    ActivePrefillGuard& operator=(const ActivePrefillGuard&) = delete;

    void release() noexcept {
        if (active_) {
            active_ = false;
            counter_.fetch_sub(1, std::memory_order_relaxed);
        }
    }

private:
    std::atomic<int>& counter_;
    bool active_;
};

class SseTokenPacer {
public:
    using SendFn = std::function<bool(const void*, size_t)>;

    static int env_pace_ms() noexcept {
        const char* e = std::getenv("GLM54_SSE_PACE_MS");
        if (!e || !*e) return 4;
        int v = std::atoi(e);
        return v > 0 ? v : 0;
    }

    explicit SseTokenPacer(
        int fd,
        std::atomic<int>* active_prefills = &g_active_prefills,
        int pace_ms = env_pace_ms())
        : client_{fd}, active_prefills_(active_prefills), pace_ms_(pace_ms) {}

    SseTokenPacer(
        SendFn custom_send,
        std::atomic<int>* active_prefills = &g_active_prefills,
        int pace_ms = env_pace_ms())
        : custom_send_(std::move(custom_send)), active_prefills_(active_prefills), pace_ms_(pace_ms) {}

    Client client() const { return client_; }

    // Headers are plain even when the opening write includes the first event.
    bool send_immediate(std::string_view payload) {
        if (payload.substr(0, kChunkedHeaders.size()) == kChunkedHeaders) {
            if (!send_all(client_.fd, kChunkedHeaders.data(), kChunkedHeaders.size())) return false;
            client_.chunked = true;
            payload.remove_prefix(kChunkedHeaders.size());
        }
        if (payload.empty()) return true;
        return write_bytes(payload.data(), payload.size());
    }

    // A finish reason can be followed by usage. End the body after all events.
    void finish() const {
        if (client_.chunked && sent_terminal_) send_all(client_.fd, "0\r\n\r\n", 5);
    }

    // Zero overhead (0 ns) when active_prefills == 0, pace_ms == 0, Token 0 (immediate TTFT),
    // or terminal/done event. When active_prefills > 0 and bursts arrive, drips at pace_ms.
    bool send_event(const std::string& payload, bool is_terminal = false) {
        if (payload.empty()) return true;
        const uint64_t idx = emitted_events_++;
        if (idx == 0 || is_terminal || pace_ms_ <= 0 ||
            active_prefills_ == nullptr ||
            active_prefills_->load(std::memory_order_relaxed) <= 0) {
            const bool ok = write_bytes(payload.data(), payload.size());
            if (is_terminal) sent_terminal_ = ok;
            if (idx == 0 && !is_terminal && pace_ms_ > 0 &&
                active_prefills_ != nullptr &&
                active_prefills_->load(std::memory_order_relaxed) > 0) {
                last_emit_ = std::chrono::steady_clock::now();
                has_last_emit_ = true;
            }
            return ok;
        }
        const auto now = std::chrono::steady_clock::now();
        if (has_last_emit_) {
            const auto target = last_emit_ + std::chrono::milliseconds(pace_ms_);
            if (now < target) {
                std::this_thread::sleep_until(target);
            }
        }
        const bool ok = write_bytes(payload.data(), payload.size());
        last_emit_ = std::chrono::steady_clock::now();
        has_last_emit_ = true;
        return ok;
    }

    int pace_ms() const noexcept { return pace_ms_; }
    uint64_t emitted_events() const noexcept { return emitted_events_; }

private:
    bool write_bytes(const void* data, size_t n) {
        if (custom_send_) return custom_send_(data, n);
        return client_.send_sse({static_cast<const char*>(data), n});
    }

    Client client_{-1};
    bool sent_terminal_ = false;
    SendFn custom_send_;
    std::atomic<int>* active_prefills_ = nullptr;
    int pace_ms_ = 4;
    uint64_t emitted_events_ = 0;
    bool has_last_emit_ = false;
    std::chrono::steady_clock::time_point last_emit_{};
};

// ============================================================================
// Bounded Thread-Safe LRU ResponseStore (max_entries = 256, max_bytes = 32 MiB)
// ============================================================================
struct ChatMsg {
    std::string role;
    std::string content;
    std::string reasoning{};
    std::string result_id{};
    std::vector<std::string> call_ids{};
    size_t first_call = std::string::npos;
    bool reasoning_parsed = false;

    void append_calls(const std::string& markup) {
        if (first_call == std::string::npos) first_call = content.size();
        content += markup;
    }
};

struct StoredResponse {
    std::string          id;
    std::string          response_json;
    std::vector<ChatMsg> clean_messages;
    std::string          instructions;
    int64_t              created_at   = 0;
    size_t               approx_bytes = 0;

    static size_t compute_bytes(const StoredResponse& e) noexcept {
        size_t b = sizeof(StoredResponse) + e.id.size() + e.response_json.size() + e.instructions.size();
        for (const auto& m : e.clean_messages) {
            b += sizeof(ChatMsg) + m.role.size() + m.content.size() + m.reasoning.size() + m.result_id.size();
            for (const auto& id : m.call_ids) b += sizeof(id) + id.size();
        }
        return b;
    }
};

class ResponseStore {
public:
    static constexpr size_t kDefaultMaxEntries = 256;
    static constexpr size_t kDefaultMaxBytes   = 32ULL * 1024ULL * 1024ULL;

    explicit ResponseStore(size_t max_entries = kDefaultMaxEntries,
                           size_t max_bytes   = kDefaultMaxBytes)
        : max_entries_(max_entries > 0 ? max_entries : 1)
        , max_bytes_(max_bytes > 0 ? max_bytes : 1) {}

    void put(StoredResponse entry) {
        entry.approx_bytes = StoredResponse::compute_bytes(entry);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(entry.id);
        if (it != index_.end()) {
            total_bytes_ -= it->second->approx_bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        if (entry.approx_bytes > max_bytes_) {
            // Single response exceeds budget; do not evict everything for an oversized item
            return;
        }
        while (!lru_.empty() &&
               (lru_.size() >= max_entries_ || total_bytes_ + entry.approx_bytes > max_bytes_)) {
            const auto& victim = lru_.back();
            total_bytes_ -= victim.approx_bytes;
            index_.erase(victim.id);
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
        out = *it->second;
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

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        index_.clear();
        lru_.clear();
        total_bytes_ = 0;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

private:
    size_t max_entries_;
    size_t max_bytes_;
    mutable std::mutex mu_;
    std::list<StoredResponse> lru_;
    std::unordered_map<std::string, std::list<StoredResponse>::iterator> index_;
    size_t total_bytes_ = 0;
};

static ResponseStore& default_response_store() {
    static ResponseStore store;
    return store;
}

// ============================================================================
// Response Format / JSON Schema Spec Parser
// ============================================================================
struct ResponseFormatSpec {
    enum Mode { kNone = 0, kJsonObject, kJsonSchema };
    Mode mode = kNone;
    std::string schema_name;
    std::string schema_json;
};

static void parse_response_format_obj(const std::string& raw, ResponseFormatSpec& out) {
    size_t i = raw.find('{');
    if (i == std::string::npos) return;
    ++i;
    std::string fmt_type;
    std::string inline_schema;
    std::string nested_schema;
    std::string name;
    while (i < raw.size()) {
        skip_ws(raw, i);
        if (i >= raw.size() || raw[i] == '}') break;
        if (raw[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_jstr(raw, i, k)) break;
        skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ':') ++i;
        skip_ws(raw, i);
        if (k == "type" && i < raw.size() && raw[i] == '"') {
            parse_jstr(raw, i, fmt_type);
        } else if (k == "name" && i < raw.size() && raw[i] == '"') {
            parse_jstr(raw, i, name);
        } else if (k == "schema" && i < raw.size() && (raw[i] == '{' || raw[i] == 't' || raw[i] == 'f')) {
            size_t beg = i;
            skip_jval(raw, i);
            inline_schema = raw.substr(beg, i - beg);
        } else if (k == "json_schema" && i < raw.size() && raw[i] == '{') {
            size_t beg = i;
            skip_jval(raw, i);
            std::string js = raw.substr(beg, i - beg);
            // Parse inner {"name": ..., "schema": {...}}
            size_t ji = js.find('{');
            if (ji != std::string::npos) {
                ++ji;
                while (ji < js.size()) {
                    skip_ws(js, ji);
                    if (ji >= js.size() || js[ji] == '}') break;
                    if (js[ji] == ',') { ++ji; continue; }
                    std::string jk;
                    if (!parse_jstr(js, ji, jk)) break;
                    skip_ws(js, ji);
                    if (ji < js.size() && js[ji] == ':') ++ji;
                    skip_ws(js, ji);
                    if (jk == "name" && ji < js.size() && js[ji] == '"') {
                        parse_jstr(js, ji, name);
                    } else if (jk == "schema" && ji < js.size() && (js[ji] == '{' || js[ji] == 't' || js[ji] == 'f')) {
                        size_t sb = ji;
                        skip_jval(js, ji);
                        nested_schema = js.substr(sb, ji - sb);
                    } else {
                        const size_t at = ji;
                        skip_jval(js, ji);
                        if (ji == at) ++ji;
                    }
                }
            }
        } else {
            const size_t at = i;
            skip_jval(raw, i);
            if (i == at) ++i;
        }
    }
    if (fmt_type == "json_object") {
        out.mode = ResponseFormatSpec::kJsonObject;
    } else if (fmt_type == "json_schema") {
        out.mode = ResponseFormatSpec::kJsonSchema;
        out.schema_name = std::move(name);
        out.schema_json = !nested_schema.empty() ? std::move(nested_schema) : std::move(inline_schema);
    }
}

static bool build_compiled_schema(
    const ResponseFormatSpec& rf,
    std::shared_ptr<const json_fsm::CompiledSchema>& out,
    std::string& err)
{
    out.reset();
    if (rf.mode == ResponseFormatSpec::kNone) return true;
    if (rf.mode == ResponseFormatSpec::kJsonObject) {
        out = json_fsm::CompiledSchema::make_json_object();
        return true;
    }
    if (rf.schema_json.empty()) {
        err = "response_format json_schema is missing 'schema' object";
        return false;
    }
    out = json_fsm::CompiledSchema::compile(rf.schema_json, &err);
    return out != nullptr;
}

// ============================================================================
// GLM-5.4 Chat / Responses / Anthropic Request Parsers & Template Formatter
// ============================================================================
struct ParsedReq {
    std::string model = "GLM-5.4-NVFP4";
    std::vector<ChatMsg> messages;
    std::vector<std::string> tools_json;
    std::vector<std::string> stop_sequences;
    bool text_only = false;
    bool require_tool = false;
    std::string chosen_tool;
    std::unordered_set<std::string> allowed_tools;
    std::string prompt; // for /v1/completions
    size_t prompt_strings = 0;
    std::string reasoning_effort = "max";
    bool clear_thinking = false;
    bool stream = false;
    bool include_usage = false;
    bool echo = false;
    bool single_call = false;
    bool enable_thinking = true;
    ResponseFormatSpec response_format{};
    glm54_sample_params_t sp{};
    std::string bad_setting; // why the request is refused; empty = fine

    void check_roles() {
        for (const auto& m : messages) {
            if (!m.role.empty() && m.role != "system" && m.role != "developer" &&
                m.role != "user" && m.role != "assistant" && m.role != "tool") {
                bad_setting = "Unsupported message role. Use system, developer, user, assistant or tool";
                return;
            }
        }
    }
};

static glm54_sample_params_t default_sample_params() {
    glm54_sample_params_t sp{};
    sp.temperature = 0.7f;
    sp.top_p = 0.95f;
    sp.top_k = 0;
    sp.repetition_penalty = 1.0f;
    sp.seed = 42;
    sp.max_tokens = 2048;
    return sp;
}

// A tool call from the history, written the way format_glm54_chat asks the model to write one. `args` is a JSON object.
static std::string tool_call_text(const std::string& name, const std::string& args) {
    using V = json_fsm::detail::JsonValue;
    std::string out = "<tool_call>" + name;
    V a;
    if (!json_fsm::detail::JsonParser(args).parse(a)) out += args;
    for (const auto& kv : a.obj) {
        // The chat template uses the default JSON separators inside lists and objects.
        out += "<arg_key>" + kv.first + "</arg_key><arg_value>" +
               (kv.second.kind == V::kString ? kv.second.sval : kv.second.to_canonical_json(/*spaced=*/true)) + "</arg_value>";
    }
    return out + "</tool_call>";
}

// The template uses tool_call_id first, then id.
static std::string history_id(const json_fsm::detail::JsonValue& item) {
    const auto* id = item.find("tool_call_id");
    if (!id || id->sval.empty()) id = item.find("id");
    return id ? id->sval : "";
}

// The "tool_calls" list of an OpenAI assistant message.
static std::string openai_calls_text(const std::string& raw, std::vector<std::string>& ids) {
    using V = json_fsm::detail::JsonValue;
    std::string out;
    V list;
    if (!json_fsm::detail::JsonParser(raw).parse(list)) return out;
    for (const V& tc : list.arr) {
        ids.push_back(history_id(tc));
        const V* fn = tc.find("function");
        const V* name = fn ? fn->find("name") : nullptr;
        const V* args = fn ? fn->find("arguments") : nullptr;
        if (name) out += tool_call_text(name->sval, !args ? "{}" : args->kind == V::kString ? args->sval : args->to_canonical_json());
    }
    return out;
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

// Chat nests the name under function. Responses and Messages put it next to type.
static void read_tool_choice(const std::string& body, size_t& i, ParsedReq& r, bool messages = false) {
    const size_t start = i;
    skip_jval(body, i);
    json_fsm::detail::JsonValue choice;
    if (!json_fsm::detail::JsonParser(body.substr(start, i - start)).parse(choice)) return;
    if (messages) {
        const auto* single = choice.find("disable_parallel_tool_use");
        if (single && single->kind == json_fsm::detail::JsonValue::kBool) r.single_call = single->bval;
    }
    const auto* type = choice.find("type");
    if (!type) return;
    if (messages && type->sval == "none") r.text_only = true;
    if (messages && type->sval == "any") r.require_tool = true;
    if (!messages && type->sval == "allowed_tools") {
        const auto* nested = choice.find("allowed_tools");
        const auto* list = nested ? nested : &choice;
        const auto* tools = list->find("tools");
        if (!tools || tools->kind != json_fsm::detail::JsonValue::kArray) return;
        for (const auto& item : tools->arr) {
            const auto* kind = item.find("type");
            if (kind && kind->sval != "function") continue;
            const auto* fn = item.find("function");
            const auto* name = (fn ? fn : &item)->find("name");
            if (name && name->kind == json_fsm::detail::JsonValue::kString && !name->sval.empty())
                r.allowed_tools.insert(name->sval);
        }
        r.text_only = r.allowed_tools.empty();
        const auto* mode = list->find("mode");
        r.require_tool = !r.text_only && mode && mode->sval == "required";
        return;
    }
    if (type->sval != (messages ? "tool" : "function")) return;
    const auto* fn = choice.find("function");
    const auto* name = (fn ? fn : &choice)->find("name");
    if (!name || name->kind != json_fsm::detail::JsonValue::kString || name->sval.empty())
        r.bad_setting = "tool_choice needs a tool name";
    else r.chosen_tool = name->sval;
}

// Wait until both fields have been read, in either order.
static void select_tool(ParsedReq& r) {
    if (r.text_only) r.tools_json.clear();
    if (!r.allowed_tools.empty()) {
        // Chat has already unwrapped each function. Keep the original schema text.
        std::unordered_set<std::string> selected;
        auto& tools = r.tools_json;
        tools.erase(std::remove_if(tools.begin(), tools.end(), [&](const auto& raw) {
            json_fsm::detail::JsonValue tool;
            if (!json_fsm::detail::JsonParser(raw).parse(tool)) return true;
            const auto* type = tool.find("type");
            const auto* name = tool.find("name");
            if (type && type->sval != "function") return true;
            if (!name || name->kind != json_fsm::detail::JsonValue::kString || !r.allowed_tools.count(name->sval))
                return true;
            selected.insert(name->sval);
            return false;
        }), tools.end());
        r.allowed_tools = std::move(selected);
        r.text_only = tools.empty();
        if (r.text_only) r.require_tool = false; // none of the list is offered: answer with text
        return;
    }
    if (r.chosen_tool.empty()) return;
    for (const auto& raw : r.tools_json) {
        json_fsm::detail::JsonValue tool;
        if (!json_fsm::detail::JsonParser(raw).parse(tool)) continue;
        const auto* name = tool.find("name");
        if (name && name->sval == r.chosen_tool) {
            r.tools_json = {raw};
            r.require_tool = true;
            return;
        }
    }
    r.bad_setting = "tool_choice names a tool not in tools";
}

static ParsedReq parse_openai_req(const std::string& body) {
    ParsedReq r{};
    r.sp = default_sample_params();

    bool have_completion_limit = false;
    bool have_effort = false;
    size_t i = body.find('{');
    if (i == std::string::npos) return r;
    ++i;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_jstr(body, i, k)) break;
        skip_ws(body, i);
        if (i < body.size() && body[i] == ':') ++i;
        skip_ws(body, i);

        if (body.compare(i, 4, "null") == 0) skip_jval(body, i); // null means the default
        else if (k == "model")            parse_jstr(body, i, r.model);
        else if (k == "prompt")           r.prompt_strings = parse_text(body, i, r.prompt);
        else if (k == "reasoning_effort") {
            have_effort = parse_jstr(body, i, r.reasoning_effort);
        }
        else if (k == "chat_template_kwargs") {
            const size_t beg = i;
            skip_jval(body, i);
            const std::string raw = body.substr(beg, i - beg); // the parser keeps a reference
            using V = json_fsm::detail::JsonValue;
            V kw;
            json_fsm::detail::JsonParser(raw).parse(kw);
            const auto* clear = kw.find("clear_thinking");
            if (clear && clear->kind == V::kBool) r.clear_thinking = clear->bval;
            const auto* effort = kw.find("reasoning_effort");
            if (!have_effort && effort && effort->kind == V::kString)
                r.reasoning_effort = effort->sval;
            const auto* et = kw.find("enable_thinking");
            if (et && et->kind == V::kBool) r.enable_thinking = et->bval;
            if (i == beg) ++i;
        }
        else if (k == "stream_options" && i < body.size() && body[i] == '{') {
            const size_t beg = i;
            skip_jval(body, i);
            using V = json_fsm::detail::JsonValue;
            V options;
            if (json_fsm::detail::JsonParser(body.substr(beg, i - beg)).parse(options)) {
                const auto* usage = options.find("include_usage");
                r.include_usage = usage && usage->kind == V::kBool && usage->bval;
            }
        }
        else if (k == "echo")            { r.echo = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "parallel_tool_calls") { r.single_call = body.compare(i, 5, "false") == 0; skip_jval(body, i); }
        else if (k == "stream")          { r.stream = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "enable_thinking") { r.enable_thinking = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "temperature")     { r.sp.temperature = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_p")           { r.sp.top_p = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_k")           { r.sp.top_k = std::atoi(body.c_str() + i); skip_jval(body, i); }
        else if (k == "n") {
            float n;
            if (!read_num_in(body, i, 1, 1, n) || n != 1) r.bad_setting = "Only n=1 is supported";
            skip_jval(body, i);
        }
        else if (k == "repetition_penalty") { if (!read_num_in(body, i, 0.01, 100, r.sp.repetition_penalty)) r.bad_setting = "repetition_penalty must be a number from 0.01 to 100, or 0 for off"; skip_jval(body, i); }
        else if (k == "presence_penalty") { if (!read_num_in(body, i, -2, 2, r.sp.presence_penalty)) r.bad_setting = "presence_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "frequency_penalty") { if (!read_num_in(body, i, -2, 2, r.sp.frequency_penalty)) r.bad_setting = "frequency_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "max_tokens" || k == "max_completion_tokens") {
            if (!have_completion_limit || k == "max_completion_tokens") {
                const char* start = body.c_str() + i;
                char* end = nullptr;
                const double limit = std::strtod(start, &end);
                r.sp.max_tokens = end != start && limit >= 0 && limit <= INT32_MAX && limit == static_cast<int32_t>(limit)
                    ? static_cast<int32_t>(limit) : -1;
                have_completion_limit = k == "max_completion_tokens";
            }
            skip_jval(body, i);
        } else if (k == "seed")          { r.sp.seed = std::strtoull(body.c_str() + i, nullptr, 10); skip_jval(body, i); }
        else if (k == "stop")            { parse_stop_field(body, i, r.stop_sequences); }
        else if (k == "response_format" && i < body.size() && body[i] == '{') {
            size_t beg = i;
            skip_jval(body, i);
            parse_response_format_obj(body.substr(beg, i - beg), r.response_format);
        } else if (k == "tool_choice" && i < body.size() && body[i] == '{') {
            read_tool_choice(body, i, r);
        } else if (k == "messages" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; } // a stray '}' must not loop
                ++i;
                ChatMsg cm{};
                std::string calls, id, thinking, reasoning;
                size_t parts = std::string::npos;
                while (i < body.size()) {
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] == '}') { if (i < body.size()) ++i; break; }
                    if (body[i] == ',') { ++i; continue; }
                    std::string mk;
                    if (!parse_jstr(body, i, mk)) break;
                    skip_ws(body, i);
                    if (i < body.size() && body[i] == ':') ++i;
                    skip_ws(body, i);
                    if (mk == "role") parse_jstr(body, i, cm.role);
                    else if (mk == "content") {
                        if (i < body.size() && body[i] == '[') parts = i;
                        parse_text(body, i, cm.content);
                    }
                    else if (mk == "id" && i < body.size() && body[i] == '"') parse_jstr(body, i, id);
                    else if (mk == "tool_call_id" && i < body.size() && body[i] == '"') parse_jstr(body, i, cm.result_id);
                    else if (mk == "reasoning_content" && i < body.size() && body[i] == '"') cm.reasoning_parsed = parse_jstr(body, i, cm.reasoning);
                    else if (mk == "thinking" && i < body.size() && body[i] == '"') parse_jstr(body, i, thinking);
                    else if (mk == "reasoning" && i < body.size() && body[i] == '"') parse_jstr(body, i, reasoning);
                    else {
                        const size_t at = i;
                        skip_jval(body, i);
                        if (mk == "tool_calls") calls = openai_calls_text(body.substr(at, i - at), cm.call_ids);
                        if (i == at) ++i;
                    }
                }
                if (cm.role == "tool") {
                    if (cm.result_id.empty()) cm.result_id = std::move(id);
                    // A single tool message can carry several {id, output} results.
                    if (parts != std::string::npos) {
                        size_t end = parts;
                        skip_jval(body, end);
                        json_fsm::detail::JsonValue list;
                        if (json_fsm::detail::JsonParser(body.substr(parts, end - parts)).parse(list) &&
                            !list.arr.empty() && list.arr.front().find("output")) {
                            for (const auto& entry : list.arr) {
                                const auto* output = entry.find("output");
                                std::string text;
                                size_t pos = 0;
                                if (output) parse_text(output->to_canonical_json(), pos, text);
                                r.messages.push_back({"tool", std::move(text), {}, history_id(entry)});
                            }
                            continue;
                        }
                    }
                }
                // Without reasoning_content, a leading <think> marks thoughts. It goes before the other two names,
                // so a client that sends the same thought twice doesn't get it into the prompt twice.
                // A later tag can be part of the answer and stays visible.
                if (cm.role == "assistant" && !cm.reasoning_parsed) {
                    const size_t close = cm.content.find("</think>");
                    const size_t open = cm.content.find_first_not_of(" \t\r\n");
                    const bool tagged = close != std::string::npos && open != std::string::npos &&
                                        open < close && cm.content.compare(open, 7, "<think>") == 0;
                    if (tagged) {
                        cm.reasoning = cm.content.substr(open + 7, close - (open + 7));
                        cm.content.erase(0, close + 8);
                    } else {
                        cm.reasoning = thinking.empty() ? std::move(reasoning) : std::move(thinking);
                    }
                    cm.reasoning_parsed = true;
                }
                if (!calls.empty()) cm.append_calls(calls);
                r.messages.push_back(std::move(cm));
            }
        } else if (k == "tool_choice" && i < body.size() && body[i] == '"') {
            std::string choice;
            if (parse_jstr(body, i, choice)) {
                r.text_only = choice == "none";
                r.require_tool = choice == "required";
            }
        } else if (k == "tools" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; } // a stray '}' must not loop
                size_t t_beg = i;
                skip_jval(body, i);
                std::string raw_obj = body.substr(t_beg, i - t_beg);
                // Unwrap only a top-level "function" object. Keep its original
                // spelling and spacing, since this text goes into the prompt.
                size_t p = 1;
                std::string key;
                while (parse_jstr(raw_obj, p, key)) {
                    skip_ws(raw_obj, p);
                    if (p == raw_obj.size() || raw_obj[p++] != ':') break;
                    skip_ws(raw_obj, p);
                    const size_t begin = p;
                    if (!skip_jval(raw_obj, p)) break;
                    if (key == "function" && raw_obj[begin] == '{') {
                        raw_obj = raw_obj.substr(begin, p - begin);
                        break;
                    }
                    skip_ws(raw_obj, p);
                    if (p == raw_obj.size() || raw_obj[p++] != ',') break;
                }
                if (!raw_obj.empty()) r.tools_json.push_back(std::move(raw_obj));
            }
        } else {
            const size_t at = i;
            skip_jval(body, i);
            if (i == at) ++i;
        }
    }
    // Resolve the effort after both the top-level and template settings are known.
    if (r.reasoning_effort == "none") r.enable_thinking = false;
    select_tool(r);
    return r;
}

struct ParsedResponsesReq {
    ParsedReq base{};
    std::string instructions;
    std::string previous_response_id;
    std::string output_limit;
    bool store = true;
};

// Results can follow several calls. Only look ahead if a call was cut short.
static std::unordered_set<std::string> response_result_ids(const std::string& body, size_t i) {
    std::unordered_set<std::string> ids;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i == body.size() || body[i] == ']') break;
        if (body[i] == ',') { ++i; continue; }
        const size_t start = i;
        if (!skip_jval(body, i)) break;
        if (body[start] != '{') continue;
        json_fsm::detail::JsonValue item;
        if (!json_fsm::detail::JsonParser(body.substr(start, i - start)).parse(item)) continue;
        const auto* type = item.find("type");
        const auto* id = item.find("call_id");
        if (type && type->sval == "function_call_output" && id && !id->sval.empty()) ids.insert(id->sval);
    }
    return ids;
}

static ParsedResponsesReq parse_responses_req(const std::string& body) {
    ParsedResponsesReq rr{};
    rr.base.sp = default_sample_params();
    rr.base.enable_thinking = false; // clean output_text by default unless reasoning / enable_thinking enabled

    size_t i = body.find('{');
    if (i == std::string::npos) return rr;
    ++i;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_jstr(body, i, k)) break;
        skip_ws(body, i);
        if (i < body.size() && body[i] == ':') ++i;
        skip_ws(body, i);

        if (body.compare(i, 4, "null") == 0) skip_jval(body, i);
        else if (k == "model")                parse_jstr(body, i, rr.base.model);
        else if (k == "instructions")         parse_jstr(body, i, rr.instructions);
        else if (k == "previous_response_id") parse_jstr(body, i, rr.previous_response_id);
        else if (k == "store")               { rr.store = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "parallel_tool_calls") { rr.base.single_call = body.compare(i, 5, "false") == 0; skip_jval(body, i); }
        else if (k == "stream")              { rr.base.stream = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "enable_thinking")     { rr.base.enable_thinking = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "reasoning_effort")    { parse_jstr(body, i, rr.base.reasoning_effort); rr.base.enable_thinking = true; }
        else if (k == "temperature")         { rr.base.sp.temperature = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_p")               { rr.base.sp.top_p = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_k")               { rr.base.sp.top_k = std::atoi(body.c_str() + i); skip_jval(body, i); }
        else if (k == "repetition_penalty")  { if (!read_num_in(body, i, 0.01, 100, rr.base.sp.repetition_penalty)) rr.base.bad_setting = "repetition_penalty must be a number from 0.01 to 100, or 0 for off"; skip_jval(body, i); }
        else if (k == "presence_penalty")  { if (!read_num_in(body, i, -2, 2, rr.base.sp.presence_penalty)) rr.base.bad_setting = "presence_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "frequency_penalty")  { if (!read_num_in(body, i, -2, 2, rr.base.sp.frequency_penalty)) rr.base.bad_setting = "frequency_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "seed")                { rr.base.sp.seed = std::strtoull(body.c_str() + i, nullptr, 10); skip_jval(body, i); }
        else if (k == "max_output_tokens" || k == "max_tokens") {
            const size_t start = i;
            skip_jval(body, i);
            rr.output_limit = body.substr(start, i - start);
        } else if (k == "stop" || k == "stop_sequences") {
            parse_stop_field(body, i, rr.base.stop_sequences);
        } else if (k == "reasoning" && i < body.size() && body[i] == '{') {
            size_t beg = i;
            skip_jval(body, i);
            std::string robj = body.substr(beg, i - beg);
            size_t ri = robj.find('{');
            if (ri != std::string::npos) {
                ++ri;
                while (ri < robj.size()) {
                    skip_ws(robj, ri);
                    if (ri >= robj.size() || robj[ri] == '}') break;
                    if (robj[ri] == ',') { ++ri; continue; }
                    std::string rk;
                    if (!parse_jstr(robj, ri, rk)) break;
                    skip_ws(robj, ri);
                    if (ri < robj.size() && robj[ri] == ':') ++ri;
                    skip_ws(robj, ri);
                    if (rk == "effort" && ri < robj.size() && robj[ri] == '"') {
                        parse_jstr(robj, ri, rr.base.reasoning_effort);
                        rr.base.enable_thinking = true;
                    } else {
                        const size_t at = ri;
                        skip_jval(robj, ri);
                        if (ri == at) ++ri;
                    }
                }
            }
        } else if (k == "text" && i < body.size() && body[i] == '{') {
            size_t beg = i;
            skip_jval(body, i);
            std::string tobj = body.substr(beg, i - beg);
            size_t ti = tobj.find('{');
            if (ti != std::string::npos) {
                ++ti;
                while (ti < tobj.size()) {
                    skip_ws(tobj, ti);
                    if (ti >= tobj.size() || tobj[ti] == '}') break;
                    if (tobj[ti] == ',') { ++ti; continue; }
                    std::string tk;
                    if (!parse_jstr(tobj, ti, tk)) break;
                    skip_ws(tobj, ti);
                    if (ti < tobj.size() && tobj[ti] == ':') ++ti;
                    skip_ws(tobj, ti);
                    if (tk == "format" && ti < tobj.size() && tobj[ti] == '{') {
                        size_t fb = ti;
                        skip_jval(tobj, ti);
                        parse_response_format_obj(tobj.substr(fb, ti - fb), rr.base.response_format);
                    } else {
                        const size_t at = ti;
                        skip_jval(tobj, ti);
                        if (ti == at) ++ti;
                    }
                }
            }
        } else if (k == "tool_choice" && i < body.size() && body[i] == '{') {
            read_tool_choice(body, i, rr.base);
        } else if (k == "input") {
            if (i < body.size() && body[i] == '"') {
                std::string s;
                if (parse_jstr(body, i, s)) rr.base.messages.push_back({"user", std::move(s)});
            } else if (i < body.size() && body[i] == '[') {
                const size_t input_start = ++i;
                std::unordered_set<std::string> result_ids;
                bool checked_results = false;
                while (i < body.size()) {
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                    if (body[i] == ',') { ++i; continue; }
                    if (body[i] == '"') {
                        std::string s;
                        if (parse_jstr(body, i, s)) rr.base.messages.push_back({"user", std::move(s)});
                        continue;
                    }
                    if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; }
                    ++i;
                    ChatMsg cm{};
                    std::string item_type, status;
                    std::string fn_output, fn_name, fn_args;
                    while (i < body.size()) {
                        skip_ws(body, i);
                        if (i >= body.size() || body[i] == '}') { if (i < body.size()) ++i; break; }
                        if (body[i] == ',') { ++i; continue; }
                        std::string mk;
                        if (!parse_jstr(body, i, mk)) break;
                        skip_ws(body, i);
                        if (i < body.size() && body[i] == ':') ++i;
                        skip_ws(body, i);
                        if (mk == "type") parse_jstr(body, i, item_type);
                        else if (mk == "role") parse_jstr(body, i, cm.role);
                        else if (mk == "content") parse_text(body, i, cm.content);
                        else if (mk == "status" && i < body.size() && body[i] == '"') parse_jstr(body, i, status);
                        else if (mk == "call_id" && i < body.size() && body[i] == '"') parse_jstr(body, i, cm.result_id);
                        else if (mk == "output") parse_text(body, i, fn_output);
                        else if (mk == "name") parse_jstr(body, i, fn_name);
                        else if (mk == "arguments") parse_jstr(body, i, fn_args);
                        else { const size_t at = i; skip_jval(body, i); if (i == at) ++i; }
                    }
                    if (item_type == "function_call_output") {
                        rr.base.messages.push_back({"tool", std::move(fn_output), {}, std::move(cm.result_id)});
                    } else if (item_type == "function_call") { // part of the same turn as the text and calls before it
                        if (status == "incomplete") {
                            if (!checked_results) {
                                result_ids = response_result_ids(body, input_start);
                                checked_results = true;
                            }
                            if (!result_ids.count(cm.result_id)) continue;
                        }
                        if (rr.base.messages.empty() || rr.base.messages.back().role != "assistant") rr.base.messages.push_back({"assistant", ""});
                        rr.base.messages.back().call_ids.push_back(std::move(cm.result_id));
                        rr.base.messages.back().append_calls(tool_call_text(fn_name, fn_args));
                    } else if (item_type.empty() || item_type == "message") { // a "reasoning" item is not a user message
                        if (cm.role.empty()) cm.role = "user";
                        rr.base.messages.push_back(std::move(cm));
                    }
                }
            } else {
                const size_t at = i;
                skip_jval(body, i);
                if (i == at) ++i;
            }
        } else if (k == "tool_choice" && i < body.size() && body[i] == '"') {
            std::string choice;
            if (parse_jstr(body, i, choice)) {
                rr.base.text_only = choice == "none";
                rr.base.require_tool = choice == "required";
            }
        } else if (k == "tools" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; }
                size_t tb = i;
                skip_jval(body, i);
                rr.base.tools_json.push_back(body.substr(tb, i - tb));
            }
        } else {
            const size_t at = i;
            skip_jval(body, i);
            if (i == at) ++i;
        }
    }
    if (rr.base.reasoning_effort == "none") rr.base.enable_thinking = false;
    select_tool(rr.base);
    return rr;
}

static ParsedReq parse_anthropic_req(const std::string& body) {
    ParsedReq r{};
    r.sp = default_sample_params();
    r.enable_thinking = false; // Anthropic Messages enables thinking only when requested

    std::string system_text;
    size_t i = body.find('{');
    if (i == std::string::npos) return r;
    ++i;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_jstr(body, i, k)) break;
        skip_ws(body, i);
        if (i < body.size() && body[i] == ':') ++i;
        skip_ws(body, i);

        if (body.compare(i, 4, "null") == 0) skip_jval(body, i);
        else if (k == "model")           parse_jstr(body, i, r.model);
        else if (k == "system")          parse_text(body, i, system_text);
        else if (k == "stream")         { r.stream = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "enable_thinking"){ r.enable_thinking = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "temperature")    { r.sp.temperature = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_p")          { r.sp.top_p = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_k")          { r.sp.top_k = std::atoi(body.c_str() + i); skip_jval(body, i); }
        else if (k == "repetition_penalty") { if (!read_num_in(body, i, 0.01, 100, r.sp.repetition_penalty)) r.bad_setting = "repetition_penalty must be a number from 0.01 to 100, or 0 for off"; skip_jval(body, i); }
        else if (k == "presence_penalty") { if (!read_num_in(body, i, -2, 2, r.sp.presence_penalty)) r.bad_setting = "presence_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "frequency_penalty") { if (!read_num_in(body, i, -2, 2, r.sp.frequency_penalty)) r.bad_setting = "frequency_penalty must be a number from -2 to 2"; skip_jval(body, i); }
        else if (k == "seed")           { r.sp.seed = std::strtoull(body.c_str() + i, nullptr, 10); skip_jval(body, i); }
        else if (k == "max_tokens")     { r.sp.max_tokens = std::max(1, std::atoi(body.c_str() + i)); skip_jval(body, i); }
        else if (k == "stop_sequences" || k == "stop") { parse_stop_field(body, i, r.stop_sequences); }
        else if (k == "thinking" && i < body.size() && body[i] == '{') {
            size_t beg = i;
            skip_jval(body, i);
            std::string tobj = body.substr(beg, i - beg);
            if (tobj.find("\"enabled\"") != std::string::npos) r.enable_thinking = true;
            else if (tobj.find("\"disabled\"") != std::string::npos) r.enable_thinking = false;
        } else if (k == "tool_choice" && i < body.size() && body[i] == '{') {
            read_tool_choice(body, i, r, true);
        } else if (k == "messages" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; }
                ++i;
                ChatMsg cm{};
                bool has_results = false;
                while (i < body.size()) {
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] == '}') { if (i < body.size()) ++i; break; }
                    if (body[i] == ',') { ++i; continue; }
                    std::string mk;
                    if (!parse_jstr(body, i, mk)) break;
                    skip_ws(body, i);
                    if (i < body.size() && body[i] == ':') ++i;
                    skip_ws(body, i);
                    if (mk == "role") parse_jstr(body, i, cm.role);
                    else if (mk == "content") {
                        if (i < body.size() && body[i] == '"') {
                            parse_jstr(body, i, cm.content);
                        } else if (i < body.size() && body[i] == '[') {
                            // Anthropic content blocks: text, tool_result, etc.
                            size_t abeg = i;
                            skip_jval(body, i);
                            size_t p = abeg + 1;
                            while (p < i) {
                                skip_ws(body, p);
                                if (p >= i || body[p] == ']') break;
                                if (body[p] == ',') { ++p; continue; }
                                if (body[p] != '{') { const size_t at = p; skip_jval(body, p); if (p == at) ++p; continue; }
                                ++p;
                                std::string btype, btext, bcontent, bname, binput, thought, bid, use_id;
                                while (p < i) {
                                    skip_ws(body, p);
                                    if (p >= i || body[p] == '}') { if (p < i) ++p; break; }
                                    if (body[p] == ',') { ++p; continue; }
                                    std::string bk;
                                    if (!parse_jstr(body, p, bk)) break;
                                    skip_ws(body, p);
                                    if (p < i && body[p] == ':') ++p;
                                    skip_ws(body, p);
                                    if (bk == "type") parse_jstr(body, p, btype);
                                    else if (bk == "text") parse_jstr(body, p, btext);
                                    else if (bk == "thinking" && p < i && body[p] == '"') parse_jstr(body, p, thought);
                                    else if (bk == "content") parse_text(body, p, bcontent);
                                    else if (bk == "name") parse_jstr(body, p, bname);
                                    else if (bk == "id" && p < i && body[p] == '"') parse_jstr(body, p, bid);
                                    else if (bk == "tool_use_id" && p < i && body[p] == '"') parse_jstr(body, p, use_id);
                                    else {
                                        const size_t at = p;
                                        skip_jval(body, p);
                                        if (bk == "input") binput = body.substr(at, p - at);
                                        if (p == at) ++p;
                                    }
                                }
                                if (btype == "tool_result") {
                                    // A result ends the preceding run of user text.
                                    if (!cm.content.empty())
                                        r.messages.push_back({"user", std::exchange(cm.content, {})});
                                    r.messages.push_back({"tool", std::move(bcontent), {}, std::move(use_id)}); // one message a result; text beside them stays the user's
                                    has_results = true;
                                } else if (btype == "thinking") {
                                    cm.reasoning += thought;
                                } else if (btype == "tool_use") {
                                    cm.call_ids.push_back(std::move(bid));
                                    cm.append_calls(tool_call_text(bname, binput));
                                } else if (!btext.empty()) {
                                    cm.content += btext;
                                }
                            }
                        } else {
                            skip_jval(body, i);
                        }
                    } else {
                        const size_t at = i;
                        skip_jval(body, i);
                        if (i == at) ++i;
                    }
                }
                if (cm.role.empty()) cm.role = "user";
                if (!has_results || !cm.content.empty()) r.messages.push_back(std::move(cm));
            }
        } else if (k == "tools" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { if (i < body.size()) ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; }
                size_t tb = i;
                skip_jval(body, i);
                r.tools_json.push_back(body.substr(tb, i - tb));
            }
        } else {
            const size_t at = i;
            skip_jval(body, i);
            if (i == at) ++i;
        }
    }
    select_tool(r);
    if (r.messages.empty()) r.bad_setting = "messages must be a non-empty array";
    if (!system_text.empty()) {
        r.messages.insert(r.messages.begin(), ChatMsg{"system", std::move(system_text)});
    }
    return r;
}

// Order a consecutive result group only when every result maps to a unique
// call on the preceding turn. The template allows a subset of the calls.
static void append_results(std::string& out, const std::vector<ChatMsg>& msgs, size_t first, size_t end) {
    auto emit = [&](const ChatMsg& m) { out += "<tool_response>" + m.content + "</tool_response>"; };
    out += "<|observation|>";
    if (end - first > 1 && first && msgs[first - 1].role == "assistant") {
        const auto& ids = msgs[first - 1].call_ids;
        std::unordered_map<std::string, const ChatMsg*> by_id;
        bool matched = true;
        for (const auto& id : ids) {
            if (id.empty() || !by_id.emplace(id, nullptr).second) { matched = false; break; }
        }
        for (size_t j = first; matched && j < end; ++j) {
            auto it = by_id.find(msgs[j].result_id);
            if (it == by_id.end() || it->second) { matched = false; break; }
            it->second = &msgs[j];
        }
        if (matched) {
            for (const auto& id : ids) if (auto* result = by_id.at(id)) emit(*result);
            return;
        }
    }
    for (size_t j = first; j < end; ++j) emit(msgs[j]);
}

// Match the template's str.strip() on complete UTF-8 characters, independent of locale.
static void append_stripped(std::string& out, const std::string& text, size_t begin, size_t end) {
    static const std::string spaces =
        "\t\n\v\f\r\x1c\x1d\x1e\x1f \u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
        "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";
    while (begin < end) {
        size_t next = begin + 1;
        while (next < end && (text[next] & 0xc0) == 0x80) ++next;
        if (spaces.find(text.data() + begin, 0, next - begin) == std::string::npos) break;
        begin = next;
    }
    while (end > begin) {
        size_t last = end - 1;
        while (last > begin && (text[last] & 0xc0) == 0x80) --last;
        if (spaces.find(text.data() + last, 0, end - last) == std::string::npos) break;
        end = last;
    }
    out.append(text, begin, end - begin);
}

static std::string format_glm54_chat(const ParsedReq& req) {
    std::string out = "[gMASK]<sop>";
    std::string eff = "Max";
    if (req.reasoning_effort == "low") eff = "Low";
    else if (req.reasoning_effort == "high") eff = "High";
    out += "<|system|>Reasoning Effort: " + eff;
    if (!req.tools_json.empty()) {
        out += "<|system|>\n# Tools\n\n";
        out += req.require_tool ? "You MUST call at least one tool in your next response.\n\n"
                                : "You may call one or more functions to assist with the user query.\n\n";
        out += "You are provided with function signatures within <tools></tools> XML tags:\n"
               "<tools>\n";
        for (const auto& tj : req.tools_json) out += tj + "\n";
        out += "</tools>\n\n"
               "For each function call, output the function name and arguments within the following XML format:\n"
               "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
               "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";
    }
    size_t last_user = 0;
    if (req.clear_thinking) {
        for (size_t i = 0; i < req.messages.size(); ++i)
            if (req.messages[i].role == "user") last_user = i;
    }
    for (size_t i = 0; i < req.messages.size(); ++i) {
        const auto& m = req.messages[i];
        if      (m.role == "system" || m.role == "developer") out += "<|system|>" + m.content;
        else if (m.role == "user")      out += "<|user|>" + m.content;
        else if (m.role == "assistant") {
            // The template includes the thinking span even on turns with no reasoning.
            out += "<|assistant|>";
            const size_t end = std::min(m.first_call, m.content.size());
            const size_t close = m.reasoning_parsed ? std::string::npos : m.content.find("</think>");
            size_t begin = 0;
            if (i < last_user) {
                out += "<think></think>";
            } else if (m.reasoning.empty() && m.content.rfind("<think>", 0) == 0 && close < end) {
                begin = close + 8;
                out.append(m.content, 0, begin);
            } else {
                out += "<think>" + m.reasoning + "</think>";
            }
            append_stripped(out, m.content, begin, end);
            out.append(m.content, end, std::string::npos); // Keep calls and any later blocks in place.
        }
        else if (m.role == "tool") {
            const size_t first = i;
            while (i + 1 < req.messages.size() && req.messages[i + 1].role == "tool") ++i;
            append_results(out, req.messages, first, i + 1);
        }
    }
    out += req.enable_thinking ? "<|assistant|><think>" : "<|assistant|><think></think>";
    return out;
}

// What a "#/..." reference points at, or nullptr.
static const json_fsm::detail::JsonValue* schema_at(const json_fsm::detail::JsonValue& root, const std::string& ref) {
    if (ref.empty() || ref[0] != '#') return nullptr;
    const json_fsm::detail::JsonValue* at = &root;
    for (size_t p = 1; at && p < ref.size();) {
        const size_t e = std::min(ref.find('/', p + 1), ref.size());
        at = at->find(ref.substr(p + 1, e - p - 1).c_str());
        p = e;
    }
    return at;
}

// JSON types a parameter's schema allows, also through $ref, enum, const and anyOf / oneOf / allOf. "any" where it says
// nothing about the type; "string" where the reference can't be followed, so that the argument stays as written.
static void schema_types(const json_fsm::detail::JsonValue& s, const json_fsm::detail::JsonValue& root,
                         std::vector<std::string>& out, int depth = 0) {
    using V = json_fsm::detail::JsonValue;
    const size_t before = out.size();
    if (const V* ref = s.find("$ref")) {
        const V* target = depth < 16 ? schema_at(root, ref->sval) : nullptr;
        if (target) schema_types(*target, root, out, depth + 1);
        else out.push_back("string");
        return;
    }
    if (const V* t = s.find("type")) {
        if (t->kind == V::kString) out.push_back(t->sval);
        for (const V& x : t->arr) out.push_back(x.sval);
        return;
    }
    auto add_value = [&](const V& v) {
        static const char* const names[] = {"null", "boolean", "number", "string", "array", "object"}; // as V::Kind
        out.push_back(names[v.kind]);
    };
    if (const V* c = s.find("const")) add_value(*c);
    if (const V* en = s.find("enum")) for (const V& x : en->arr) add_value(x);
    for (const char* kw : {"anyOf", "oneOf", "allOf"}) {
        if (const V* alts = s.find(kw); alts && depth < 16) for (const V& x : alts->arr) schema_types(x, root, out, depth + 1);
    }
    if (out.size() == before) out.push_back("any");
}

// The model writes every argument as plain text. Give numbers, booleans, null, lists and objects their JSON type back
// where the tool's schema asks for one; anything else stays a string.
static std::string arg_json(const std::vector<std::string>& tools, const std::string& fname,
                            const std::string& key, const std::string& val) {
    using V = json_fsm::detail::JsonValue;
    V parsed;
    if (json_fsm::detail::JsonParser(val).parse(parsed) && parsed.kind != V::kString) {
        for (const auto& tj : tools) {
            V tool;
            if (!json_fsm::detail::JsonParser(tj).parse(tool)) continue;
            const V* name = tool.find("name");
            if (!name || name->sval != fname) continue;
            const V* schema = tool.find("parameters");
            if (!schema) schema = tool.find("input_schema");
            // The parameter object itself may be a reference. Keep the original
            // schema as the base for any references inside that object.
            const V* root = schema;
            for (int depth = 0; schema && depth < 16; ++depth) {
                const V* ref = schema->find("$ref");
                if (!ref || schema->find("properties")) break;
                schema = schema_at(*root, ref->sval);
            }
            const V* props = schema ? schema->find("properties") : nullptr;
            const V* param = props ? props->find(key.c_str()) : nullptr;
            // A map can give its unnamed fields a type. A boolean only
            // permits or forbids extra keys, and says nothing about their type.
            if (!param && schema && !schema->find("patternProperties")) {
                const V* extra = schema->find("additionalProperties");
                if (extra && extra->kind == V::kObject) param = extra;
            }
            if (!param) break;
            std::vector<std::string> types;
            schema_types(*param, *root, types);
            auto allows = [&](const char* t) { return std::find(types.begin(), types.end(), t) != types.end(); };
            const bool str = allows("string"), any = allows("any");
            if ((parsed.kind == V::kNull && allows("null")) ||
                (parsed.kind == V::kBool && !str && allows("boolean")) ||
                (parsed.kind == V::kNumber && !str && (allows("integer") || allows("number"))) ||
                (parsed.kind == V::kArray && !str && (any || allows("array"))) ||
                (parsed.kind == V::kObject && !str && (any || allows("object")))) return val;
            break;
        }
    }
    return "\"" + json_escape(val) + "\"";
}

static std::string tool_name(const std::string& text, size_t start, size_t end) {
    std::string name;
    append_stripped(name, text, start, end);
    return name;
}

// Whether a value runs into another argument: <arg_key>k</arg_key><arg_value>. Single tags can be part of the text.
static bool starts_argument(const std::string& s, size_t pos, size_t end) {
    while ((pos = s.find("<arg_key>", pos)) < end) {
        pos += 9;
        size_t v = s.find("</arg_key>", pos);
        if (v >= end) return false;
        v += 10;
        skip_ws(s, v);
        if (v < end && s.compare(v, 11, "<arg_value>") == 0) return true;
    }
    return false;
}

// Parse <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> blocks from assistant content
static void split_reasoning_and_tools(
    const std::string& raw, bool started_in_think, const ParsedReq& req,
    std::string& reasoning, std::string& content,
    std::vector<std::pair<std::string, std::string>>& tool_calls,
    std::vector<size_t>* call_offsets = nullptr)
{
    std::string body = raw;
    if (started_in_think) {
        size_t end_th = body.find("</think>");
        if (end_th != std::string::npos) {
            reasoning = body.substr(0, end_th);
            body = body.substr(end_th + 8);
        } else {
            reasoning = body;
            body.clear();
        }
    }
    size_t pos = 0;
    while (pos < body.size()) {
        size_t tc = body.find("<tool_call>", pos);
        if (tc == std::string::npos) {
            content += body.substr(pos);
            break;
        }
        content += body.substr(pos, tc - pos);
        size_t end_tc = body.find("</tool_call>", tc + 11);
        if (end_tc == std::string::npos) { content += body.substr(tc); break; }
        std::string inner = body.substr(tc + 11, end_tc - (tc + 11));
        size_t first_key = inner.find("<arg_key>");
        const std::string fname = tool_name(inner, 0, std::min(first_key, inner.size()));
        if ((!req.chosen_tool.empty() && fname != req.chosen_tool) ||
            (!req.allowed_tools.empty() && !req.allowed_tools.count(fname))) {
            content.append(body, tc, end_tc + 12 - tc);
            pos = end_tc + 12;
            continue;
        }
        std::string args = "{";
        size_t kp = first_key;
        bool first_arg = true;
        while (kp != std::string::npos) {
            size_t ke = inner.find("</arg_key>", kp + 9);
            if (ke == std::string::npos) break;
            std::string ak = inner.substr(kp + 9, ke - (kp + 9));
            size_t vb = inner.find("<arg_value>", ke + 10);
            if (vb == std::string::npos) break;
            size_t ve = inner.find("</arg_value>", vb + 11);
            // Do not borrow the next argument's value or closing tag.
            if (ve == std::string::npos || inner.find("<arg_key>", kp + 9) < vb ||
                starts_argument(inner, vb + 11, ve)) break;
            std::string av = inner.substr(vb + 11, ve - (vb + 11));
            if (!first_arg) args += ",";
            first_arg = false;
            args += "\"" + json_escape(ak) + "\":" + arg_json(req.tools_json, fname, ak, av);
            kp = inner.find("<arg_key>", ve + 12);
        }
        if (kp != std::string::npos) {
            // A key without a complete value invalidates the entire call.
            content.append(body, tc, end_tc + 12 - tc);
            pos = end_tc + 12;
            continue;
        }
        // Consume extra calls without putting them back into the answer or the next prompt.
        if (!req.single_call || tool_calls.empty()) {
            args += "}";
            if (call_offsets) call_offsets->push_back(content.size());
            tool_calls.push_back({fname, args});
        }
        pos = end_tc + 12;
    }
}

// The k-th tool call of reply `cid`, without the opening brace (a stream puts an "index" first).
static std::string tool_call_fields(const std::string& cid, size_t k, const std::pair<std::string, std::string>& tc) {
    return "\"id\":\"call_" + cid.substr(cid.rfind('-') + 1) + "_" + std::to_string(k) +
           "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.first) +
           "\",\"arguments\":\"" + json_escape(tc.second) + "\"}}";
}

static ChatMsg saved_answer(const std::string& rid, const std::string& text,
                            const std::vector<std::pair<std::string, std::string>>& calls) {
    ChatMsg m{"assistant", text};
    m.reasoning_parsed = true; // The server already separated thinking from visible text.
    for (const auto& tc : calls) {
        m.call_ids.push_back("call_" + rid + "_" + std::to_string(m.call_ids.size()));
        m.append_calls(tool_call_text(tc.first, tc.second));
    }
    return m;
}

// The k-th tool call of response `rid` as an output item.
static std::string function_call_item(const std::string& rid, size_t k, const std::string& name, const std::string& args) {
    const std::string id = json_escape(rid) + "_" + std::to_string(k);
    return "{\"id\":\"fc_" + id + "\",\"type\":\"function_call\",\"call_id\":\"call_" + id +
           "\",\"name\":\"" + json_escape(name) + "\",\"arguments\":\"" + json_escape(args) + "\"}";
}

// Takes the text to show out of `held`: finished <tool_call> blocks are left out, what may still become one waits unless `last`.
static std::string take_plain_text(std::string& held, bool last, const ParsedReq& req) {
    static const std::string kOpen = "<tool_call>", kClose = "</tool_call>";
    std::string out;
    while (!held.empty()) {
        size_t at = held.find(kOpen);
        const bool open = at != std::string::npos;
        if (!open) {
            at = held.size();
            for (size_t n = std::min(at, kOpen.size() - 1); n > 0 && !last; --n) {
                if (held.compare(at - n, n, kOpen, 0, n) == 0) { at -= n; break; }
            }
        }
        out += held.substr(0, at);
        held.erase(0, at);
        const size_t end = open ? held.find(kClose) : std::string::npos;
        if (end == std::string::npos) {
            if (last) { out += held; held.clear(); }
            break;
        }
        // Use the same completeness check as the final response. Argument
        // types are irrelevant here, only the text is sent in these deltas.
        std::string unused;
        std::vector<std::pair<std::string, std::string>> calls;
        split_reasoning_and_tools(held.substr(0, end + kClose.size()), false, req, unused, out, calls);
        held.erase(0, end + kClose.size());
    }
    return out;
}

static void send_json(int fd, int code, const char* status, const std::string& body, int line_sent = 0) {
    std::ostringstream oss;
    oss << kHttpVersion.substr(static_cast<size_t>(line_sent)) << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

static constexpr size_t kMaxRequestBytes = 32u << 20; // as in janght-serve

// Answers 413, then reads on for a moment: closing with unread data would reset the connection before the client has the answer.
static void refuse_large_request(int fd) {
    send_json(fd, 413, "Payload Too Large", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"request larger than 32 MiB\"}}");
    ::shutdown(fd, SHUT_WR);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const timeval tv{1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[65536];
    while (std::chrono::steady_clock::now() < end && ::recv(fd, buf, sizeof(buf), 0) > 0) {}
}

static void send_response_not_found(int fd, const std::string& id) {
    send_json(fd, 404, "Not Found",
              "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
              "\"message\":\"Response '" + json_escape(id) + "' not found\"}}");
}

// The engine turned the request down (-2: prompt + max_tokens over the context) or failed.
static std::string engine_error_json(int rc, size_t prompt_len, int max_tokens) {
    if (rc == kShuttingDown)
        return R"({"type":"error","error":{"type":"api_error","code":"server_shutdown","message":"Server is shutting down. Please retry."}})";
    const std::string msg = rc == -2
        ? "the prompt (" + std::to_string(prompt_len) + " tokens) plus max_tokens (" + std::to_string(max_tokens) + ") does not fit the context"
        : "engine error " + std::to_string(rc);
    return "{\"error\":{\"message\":\"" + msg + "\",\"type\":\"" + (rc == -2 ? "invalid_request_error" : "server_error") + "\"}}";
}

static void send_generation_error(int fd, int rc, size_t prompt_len, int max_tokens, int line_sent = 0) {
    send_json(fd, rc == kShuttingDown ? 503 : rc == -2 ? 400 : 500,
              rc == kShuttingDown ? "Service Unavailable" : rc == -2 ? "Bad Request" : "Internal Server Error",
              engine_error_json(rc, prompt_len, max_tokens), line_sent);
}

static bool ready_to_generate(int fd) {
    if (client_gone(fd)) return false;
    if (!g_stop.load()) return true;
    send_generation_error(fd, kShuttingDown, 0, 0);
    return false;
}

// Helper for non-streaming generation with optional live stop-sequence cancellation + JSON Schema FSM
struct NonStreamResult {
    std::string reasoning;
    std::string content;
    std::vector<std::pair<std::string, std::string>> tool_calls;
    std::vector<size_t> call_offsets; // byte position of each tool call in content
    std::string matched_stop;
    bool hit_stop = false;
    bool ended_with_eos = false;
    int line_sent = 0;
    glm54_gen_stats_t stats{};
    int rc = 0;
};

static NonStreamResult run_non_streaming(
    glm54_engine_t* eng,
    const HfBpeTokenizer& tok,
    const std::vector<int32_t>& prompt_ids,
    const glm54_sample_params_t& sp,
    bool started_in_think,
    const ParsedReq* req, // null: do not look for tool calls
    const std::vector<std::string>& stop_sequences,
    json_fsm::JsonFsmSession* fsm_session,
    int client_fd)
{
    NonStreamResult res{};
    ActivePrefillGuard prefill_guard(g_active_prefills);
    glm54_logit_mask_cb_t mask_cb = fsm_session ? &json_fsm::JsonFsmSession::capi_mask_cb : nullptr;
    void* mask_ctx = fsm_session;

    // The incremental path can separate reasoning without interpreting tool tags.
    if (stop_sequences.empty() && (req || !started_in_think)) {
        struct SimpleCtx {
            std::vector<int32_t> out_ids;
            ActivePrefillGuard* guard;
        } sctx{{}, &prefill_guard};
        auto cb = [](int32_t tid, int, void* u) -> int {
            auto* c = static_cast<SimpleCtx*>(u);
            c->guard->release();
            c->out_ids.push_back(tid);
            return 0;
        };
        res.rc = invoke_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &sp,
                                        cb, &sctx, mask_cb, mask_ctx, &res.stats, {client_fd}, &res.line_sent);
        if (res.rc < 0) return res;
        res.ended_with_eos = (!sctx.out_ids.empty() && glm54::is_eos_token(sctx.out_ids.back()));
        std::string raw = tok.decode(sctx.out_ids, true);
        std::string text = take_utf8(raw, true);
        if (req) {
            split_reasoning_and_tools(text, started_in_think, *req, res.reasoning, res.content, res.tool_calls, &res.call_offsets);
        } else {
            res.content = std::move(text);
        }
        return res;
    }

    // Live cross-token-boundary stop sequence matching with immediate generation cancellation
    struct StopCtx {
        const HfBpeTokenizer* tok;
        ActivePrefillGuard* guard;
        bool in_think;
        std::string partial;
        std::string think_buf;
        std::string reasoning;
        std::string content_raw;
        StopSequenceMatcher matcher;
        bool ended_eos = false;
    } sctx{&tok, &prefill_guard, started_in_think, {}, {}, {}, {}, {}, false};
    sctx.matcher.reset(stop_sequences);

    auto cb = [](int32_t tid, int fin, void* u) -> int {
        auto* c = static_cast<StopCtx*>(u);
        c->guard->release();
        if (glm54::is_eos_token(tid)) c->ended_eos = true;
        c->partial += c->tok->decode_token(tid, true);
        std::string piece = take_utf8(c->partial, fin != 0);
        if (c->in_think) {
            c->think_buf += piece;
            size_t e = c->think_buf.find("</think>");
            if (e != std::string::npos) {
                c->reasoning += c->think_buf.substr(0, e);
                std::string after = c->think_buf.substr(e + 8);
                c->think_buf.clear();
                c->in_think = false;
                if (!after.empty() || fin) {
                    c->content_raw += c->matcher.push(after, fin != 0);
                    if (c->matcher.hit()) return 1;
                }
            } else if (fin) {
                c->reasoning += c->think_buf;
                c->think_buf.clear();
            } else if (c->think_buf.size() > 7) {
                size_t keep = 7;
                c->reasoning += c->think_buf.substr(0, c->think_buf.size() - keep);
                c->think_buf.erase(0, c->think_buf.size() - keep);
            }
        } else {
            c->content_raw += c->matcher.push(piece, fin != 0);
            if (c->matcher.hit()) return 1;
        }
        return 0;
    };

    res.rc = invoke_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &sp,
                                    cb, &sctx, mask_cb, mask_ctx, &res.stats, {client_fd}, &res.line_sent);
    if (res.rc < 0) return res;
    if (sctx.in_think && !sctx.think_buf.empty()) {
        sctx.reasoning += sctx.think_buf;
    }
    if (!sctx.matcher.hit() && !sctx.in_think) {
        sctx.content_raw += sctx.matcher.push("", true);
    }
    res.hit_stop = sctx.matcher.hit();
    res.matched_stop = sctx.matcher.matched();
    res.ended_with_eos = sctx.ended_eos;
    res.reasoning = std::move(sctx.reasoning);
    if (req) {
        std::string dummy_r;
        split_reasoning_and_tools(sctx.content_raw, false, *req, dummy_r, res.content, res.tool_calls, &res.call_offsets);
    } else {
        res.content = std::move(sctx.content_raw);
    }
    return res;
}

static std::string build_responses_json(
    const std::string& rid,
    int64_t created_at,
    const std::string& model_name,
    const std::string& instructions,
    const std::string& prev_id,
    const std::string& output_limit,
    const std::string& status,
    const std::string& reasoning,
    const std::string& content,
    const std::vector<std::pair<std::string, std::string>>& tool_calls,
    const glm54_gen_stats_t& st)
{
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(rid)
        << "\",\"object\":\"response\",\"created_at\":" << created_at
        << ",\"status\":\"" << status
        << "\",\"model\":\"" << json_escape(model_name) << "\",\"instructions\":";
    if (instructions.empty()) oss << "null";
    else oss << "\"" << json_escape(instructions) << "\"";
    oss << ",\"previous_response_id\":";
    if (prev_id.empty()) oss << "null";
    else oss << "\"" << json_escape(prev_id) << "\"";
    if (!output_limit.empty() && output_limit.front() != '0' &&
        output_limit.find_first_not_of("0123456789") == std::string::npos)
        oss << ",\"max_output_tokens\":" << output_limit;
    if (status == "incomplete") oss << R"(,"incomplete_details":{"reason":"max_output_tokens"})";
    oss << ",\"output\":[";
    bool first_item = true;
    if (!reasoning.empty()) {
        oss << "{\"id\":\"rs_" << json_escape(rid)
            << "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\""
            << json_escape(reasoning) << "\"}]}";
        first_item = false;
    }
    // response.created precedes output_item.added, which owns the message slot.
    if (status != "in_progress") {
        if (!first_item) oss << ",";
        oss << "{\"id\":\"msg_" << json_escape(rid)
            << "\",\"type\":\"message\",\"status\":\"" << status
            << "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\""
            << json_escape(content) << "\",\"annotations\":[]}]}";
    }
    for (size_t k = 0; k < tool_calls.size(); ++k) {
        oss << "," << function_call_item(rid, k, tool_calls[k].first, tool_calls[k].second);
    }
    oss << "],\"output_text\":\"" << json_escape(content)
        << "\",\"usage\":{\"input_tokens\":" << st.prompt_tokens
        << ",\"output_tokens\":" << st.generated_tokens
        << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens)
        << ",\"input_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}";
    return oss.str();
}

static std::string chat_usage(const glm54_gen_stats_t& st) {
    std::ostringstream oss;
    oss << "{\"prompt_tokens\":" << st.prompt_tokens << ",\"completion_tokens\":" << st.generated_tokens
        << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens)
        << ",\"cached_tokens\":" << st.cached_tokens << "}";
    return oss.str();
}

// A header's value, whatever the case of its name. `hdrs` starts with the request line.
static std::string header_value(const std::string& hdrs, const std::string& name) {
    for (size_t p = hdrs.find("\r\n"); p != std::string::npos; p = hdrs.find("\r\n", p)) {
        p += 2;
        size_t k = 0;
        while (k < name.size() && p + k < hdrs.size() && std::tolower(static_cast<unsigned char>(hdrs[p + k])) == name[k]) ++k;
        if (k == name.size() && hdrs[p + k] == ':') return hdrs.substr(p + k + 1, hdrs.find("\r\n", p) - (p + k + 1));
    }
    return {};
}

// Moves the chunks of a "Transfer-Encoding: chunked" body that have arrived from req[at..] to `body`.
// 1 = that was all of it, 0 = more to come, -1 = not a chunked body.
static int read_chunks(const std::string& req, size_t& at, std::string& body) {
    for (;;) {
        const size_t eol = req.find("\r\n", at);
        if (eol == std::string::npos) return 0;
        if (!std::isxdigit(static_cast<unsigned char>(req[at]))) return -1;
        const unsigned long long n = std::strtoull(req.c_str() + at, nullptr, 16);
        if (n > (1ULL << 40)) return -1;
        if (n == 0) return req.find("\r\n\r\n", eol) != std::string::npos; // trailers, if any, end with an empty line
        if (req.size() < eol + 2 + n + 2) return 0;
        if (req.compare(eol + 2 + n, 2, "\r\n") != 0) return -1;
        body.append(req, eol + 2, n);
        at = eol + 2 + n + 2;
    }
}

static void handle_client(int cfd, glm54_engine_t* eng, const HfBpeTokenizer& tok, std::mutex& eng_mu,
                          const std::string& model_name, const glm54_config_t& cfg = {}) {
    std::string req;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_len = 0;
    bool chunked = false;
    int chunks = 0;
    size_t chunk_at = 0;
    std::string body;
    while (true) {
        ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        req.append(buf, static_cast<size_t>(r));
        if (req.size() > kMaxRequestBytes) { refuse_large_request(cfd); ::close(cfd); return; }
        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = req.substr(0, header_end);
                content_len = static_cast<size_t>(std::strtoull(header_value(hdrs, "content-length").c_str(), nullptr, 10));
                std::string te = header_value(hdrs, "transfer-encoding");
                std::transform(te.begin(), te.end(), te.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                chunked = te.find("chunked") != std::string::npos;
                if (chunked) { content_len = 0; chunk_at = header_end + 4; }
            }
        }
        if (chunked) {
            if ((chunks = read_chunks(req, chunk_at, body)) != 0) break;
            continue;
        }
        if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
    }
    if (header_end == std::string::npos || req.size() < header_end + 4 + content_len || (chunked && chunks != 1)) { ::close(cfd); return; } // gone, or silent for too long

    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) { ::close(cfd); return; }
    const auto& shdr = req.compare(sp2 + 1, 8, "HTTP/1.1") == 0 ? kChunkedHeaders : kPlainHeaders;
    std::string method = req.substr(0, sp1);
    std::string path   = req.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);
    if (!chunked) body = req.substr(header_end + 4, content_len);

    if (method == "GET" && path == "/health") {
        send_json(cfd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"janght-glm54\",\"model\":\"" + json_escape(model_name) + "\"}");
        ::close(cfd);
        return;
    }
    if (method == "GET" && path == "/v1/models") {
        send_json(cfd, 200, "OK",
                  "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) +
                  "\",\"object\":\"model\",\"owned_by\":\"jjang-ai\"}]}");
        ::close(cfd);
        return;
    }
    const bool takes_json = path == "/tokenize" || path == "/detokenize" || path == "/v1/responses" || path == "/v1/messages" ||
                            path == "/v1/chat/completions" || path == "/v1/completions";
    if (method == "POST" && takes_json && !is_whole_object(body)) {
        send_json(cfd, 400, "Bad Request",
                  "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"the request body is not a complete JSON object\"}}");
        ::close(cfd);
        return;
    }
    if (method == "POST" && path == "/tokenize") {
        ParsedReq pr = parse_openai_req(body);
        // An explicit empty string is still a raw prompt unless there are chat messages.
        const bool raw = !pr.prompt.empty() || (pr.prompt_strings == 1 && pr.messages.empty());
        std::string txt = raw ? pr.prompt : format_glm54_chat(pr);
        auto ids = tok.encode(txt);
        std::ostringstream oss;
        oss << "{\"tokens\":[";
        for (size_t k = 0; k < ids.size(); ++k) oss << (k ? "," : "") << ids[k];
        oss << "],\"count\":" << ids.size() << "}";
        send_json(cfd, 200, "OK", oss.str());
        ::close(cfd);
        return;
    }
    if (method == "POST" && path == "/detokenize") {
        std::vector<int32_t> ids;
        size_t tp = body.find("\"tokens\"");
        if (tp != std::string::npos) {
            size_t ab = body.find('[', tp);
            if (ab != std::string::npos) {
                size_t i = ab + 1;
                while (i < body.size()) {
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] == ']') break;
                    if (body[i] == ',') { ++i; continue; }
                    ids.push_back(std::atoi(body.c_str() + i));
                    const size_t at = i;
                    skip_jval(body, i);
                    if (i == at) ++i;
                }
            }
        }
        std::string raw = tok.decode(ids, false);
        send_json(cfd, 200, "OK", "{\"text\":\"" + json_escape(take_utf8(raw, true)) + "\"}");
        ::close(cfd);
        return;
    }

    // ------------------------------------------------------------------------
    // Stateful Responses API: GET /v1/responses/{id}, DELETE /v1/responses/{id}
    // ------------------------------------------------------------------------
    static const std::string kRespPrefix = "/v1/responses/";
    if (path.size() > kRespPrefix.size() && path.compare(0, kRespPrefix.size(), kRespPrefix) == 0) {
        std::string rid = path.substr(kRespPrefix.size());
        if (rid.find('/') == std::string::npos) {
            if (method == "GET") {
                StoredResponse stored{};
                if (default_response_store().get(rid, stored)) {
                    send_json(cfd, 200, "OK", stored.response_json);
                } else {
                    send_response_not_found(cfd, rid);
                }
                ::close(cfd);
                return;
            }
            if (method == "DELETE") {
                if (default_response_store().erase(rid)) {
                    send_json(cfd, 200, "OK",
                              "{\"id\":\"" + json_escape(rid) + "\",\"object\":\"response.deleted\",\"deleted\":true}");
                } else {
                    send_response_not_found(cfd, rid);
                }
                ::close(cfd);
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stateful Responses API: POST /v1/responses
    // ------------------------------------------------------------------------
    if (method == "POST" && path == "/v1/responses") {
        ParsedResponsesReq rr = parse_responses_req(body);
        rr.base.check_roles();
        if (rr.base.require_tool && rr.base.tools_json.empty())
            rr.base.bad_setting = "tool_choice required needs at least one tool";
        if (const std::string& bad = rr.base.bad_setting; !bad.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + bad + "\"}}");
            ::close(cfd);
            return;
        }

        std::shared_ptr<const json_fsm::CompiledSchema> schema;
        std::string schema_err;
        if (!build_compiled_schema(rr.base.response_format, schema, schema_err)) {
            send_json(cfd, 400, "Bad Request",
                      "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(schema_err) + "\"}}");
            ::close(cfd);
            return;
        }

        std::vector<ChatMsg> clean_history;
        if (!rr.previous_response_id.empty()) {
            StoredResponse prev{};
            if (!default_response_store().get(rr.previous_response_id, prev)) {
                send_response_not_found(cfd, rr.previous_response_id);
                ::close(cfd);
                return;
            }
            clean_history = prev.clean_messages;
        }
        // Append new input messages to clean conversation history
        for (const auto& m : rr.base.messages) {
            clean_history.push_back(m);
        }

        // Build prompt messages: optional per-request instructions + clean_history
        ParsedReq prompt_req = rr.base;
        prompt_req.messages.clear();
        if (!rr.instructions.empty()) {
            prompt_req.messages.push_back({"system", rr.instructions});
        }
        for (const auto& m : clean_history) {
            prompt_req.messages.push_back(m);
        }

        std::string full_prompt = format_glm54_chat(prompt_req);
        std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
        if (prompt_ids.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"empty input\"}}");
            ::close(cfd);
            return;
        }

        if (!rr.output_limit.empty()) {
            // The engine requires prompt + budget < max_ctx. Keep its refusal if even one token won't fit.
            const int ctx = std::max(2048, static_cast<int>(cfg.max_ctx_len ? cfg.max_ctx_len : 16384u));
            const int room = ctx - static_cast<int>(prompt_ids.size());
            const double requested = std::max(1.0, std::strtod(rr.output_limit.c_str(), nullptr));
            int budget = std::max(1, room - 1);
            const char* tree = std::getenv("GLM54_DF2_BTREE");
            if (requested > budget && budget > 4 && cfg.dflash2_pack_path &&
                rr.base.sp.temperature <= 0 && tree && std::atoi(tree)) {
                // With the optional branch, a capped budget B needs at most
                // B + min(depth, B - 3) rows after the first token is emitted.
                const char* depth = std::getenv("GLM54_DF2_BDEPTH");
                const int extra = depth && *depth ? std::clamp(std::atoi(depth), 1, 7) : 4;
                budget = std::max(room - extra, (room + 3) / 2);
            }
            rr.base.sp.max_tokens = static_cast<int>(std::min<double>(requested, budget));
        }

        const std::string rid = make_unique_id("resp_glm54_");
        const int64_t created_at = unix_now_sec();
        const std::string eff_model = rr.base.model.empty() ? model_name : rr.base.model;
        std::unique_ptr<json_fsm::JsonFsmSession> fsm_session;
        if (schema) {
            fsm_session = std::make_unique<json_fsm::JsonFsmSession>(
                schema, tok.vocab_index(), default_bitmask_cache(), rr.base.enable_thinking);
        }

        std::lock_guard<std::mutex> lk(eng_mu);
        if (!ready_to_generate(cfd)) { ::close(cfd); return; }
        if (rr.base.stream) {
            SseTokenPacer pacer(cfd);
            if (!pacer.send_immediate(shdr)) { ::close(cfd); return; }

            std::string created_resp = build_responses_json(
                rid, created_at, eff_model, rr.instructions, rr.previous_response_id, rr.output_limit,
                "in_progress", "", "", {}, glm54_gen_stats_t{});
            std::string init_evs =
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":" + created_resp + "}\n\n";
            if (!pacer.send_immediate(init_evs)) { ::close(cfd); return; }

            ActivePrefillGuard prefill_guard(g_active_prefills);
            struct RespStreamCtx {
                SseTokenPacer* pacer;
                ActivePrefillGuard* guard;
                const HfBpeTokenizer* tok;
                std::string rid;
                const ParsedReq& req;
                bool in_think;
                bool client_gone;
                bool ended_eos;
                std::string partial;
                std::string think_buf;
                std::string full_reasoning;
                std::string full_content;
                std::string held; // answer text that may be, or is, an unfinished <tool_call> block
                StopSequenceMatcher stop_matcher;
                bool text_only;
                bool opened = false;

                std::string answer_text(const std::string& piece, bool last) {
                    full_content += piece;
                    if (text_only) return piece;
                    held += piece;
                    return take_plain_text(held, last, req);
                }

                // Place of the message in the finished response: behind the reasoning, if there was any.
                std::string msg_index() const { return full_reasoning.empty() ? "0" : "1"; }
                // The reasoning is over: report it as an item and open the message.
                bool open_message() {
                    if (opened) return true;
                    opened = true;
                    std::string ev;
                    if (!full_reasoning.empty()) {
                        const std::string item = "\"output_index\":0,\"item\":{\"id\":\"rs_" + json_escape(rid) + "\",\"type\":\"reasoning\",\"summary\":[";
                        ev = "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\"," + item + "]}}\n\n"
                             "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\"," + item +
                             "{\"type\":\"summary_text\",\"text\":\"" + json_escape(full_reasoning) + "\"}]}}\n\n";
                    }
                    ev += "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":" + msg_index() +
                          ",\"item\":{\"id\":\"msg_" + json_escape(rid) + "\",\"type\":\"message\",\"status\":\"in_progress\","
                          "\"role\":\"assistant\",\"content\":[]}}\n\n" +
                          "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"msg_" +
                          json_escape(rid) + "\",\"output_index\":" + msg_index() + ",\"content_index\":0,\"part\":{\"type\":\"output_text\","
                          "\"text\":\"\",\"annotations\":[]}}\n\n";
                    return pacer->send_event(ev, false);
                }
            } sctx{&pacer, &prefill_guard, &tok, rid, rr.base, rr.base.enable_thinking, false, false, {}, {}, {}, {}, {}, {}, rr.base.text_only};
            sctx.stop_matcher.reset(rr.base.stop_sequences);

            auto cb = [](int32_t tid, int fin, void* u) -> int {
                auto* ctx = static_cast<RespStreamCtx*>(u);
                ctx->guard->release();
                if (ctx->client_gone) return 1;
                if (glm54::is_eos_token(tid)) ctx->ended_eos = true;
                ctx->partial += ctx->tok->decode_token(tid, true);
                std::string piece = take_utf8(ctx->partial, fin != 0);

                std::string r_part, c_part;
                if (ctx->in_think) {
                    ctx->think_buf += piece;
                    size_t e = ctx->think_buf.find("</think>");
                    if (e != std::string::npos) {
                        r_part = ctx->think_buf.substr(0, e);
                        c_part = ctx->think_buf.substr(e + 8);
                        ctx->think_buf.clear();
                        ctx->in_think = false;
                    } else if (fin) {
                        r_part = ctx->think_buf;
                        ctx->think_buf.clear();
                    } else if (ctx->think_buf.size() > 7) {
                        size_t emit_n = ctx->think_buf.size() - 7;
                        while (emit_n && (static_cast<unsigned char>(ctx->think_buf[emit_n]) & 0xC0) == 0x80) --emit_n;
                        r_part = ctx->think_buf.substr(0, emit_n);
                        ctx->think_buf.erase(0, emit_n);
                    }
                } else {
                    c_part = piece;
                }

                if (!r_part.empty()) {
                    ctx->full_reasoning += r_part;
                    std::string ev = "event: response.reasoning_summary_text.delta\ndata: {\"type\":"
                                     "\"response.reasoning_summary_text.delta\",\"delta\":\"" +
                                     json_escape(r_part) + "\"}\n\n";
                    if (!ctx->pacer->send_event(ev, false)) { ctx->client_gone = true; return 1; }
                }

                if (!ctx->in_think) {
                    std::string emit_c = ctx->stop_matcher.push(c_part, fin != 0);
                    emit_c = ctx->answer_text(emit_c, fin != 0 || ctx->stop_matcher.hit());
                    if (!emit_c.empty()) {
                        if (!ctx->open_message()) { ctx->client_gone = true; return 1; }
                        std::string ev = "event: response.output_text.delta\ndata: {\"type\":"
                                         "\"response.output_text.delta\",\"item_id\":\"msg_" +
                                         json_escape(ctx->rid) + "\",\"output_index\":" + ctx->msg_index() + ",\"content_index\":0,\"delta\":\"" +
                                         json_escape(emit_c) + "\"}\n\n";
                        if (!ctx->pacer->send_event(ev, false)) { ctx->client_gone = true; return 1; }
                    }
                    if (ctx->stop_matcher.hit()) return 1;
                }
                return 0;
            };

            glm54_gen_stats_t st{};
            glm54_logit_mask_cb_t mask_cb = fsm_session ? &json_fsm::JsonFsmSession::capi_mask_cb : nullptr;
            const int rc = invoke_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &rr.base.sp,
                                                  cb, &sctx, mask_cb, fsm_session.get(), &st, pacer.client());
            if (rc < 0 && !sctx.client_gone) {
                std::string err_ev = "event: error\ndata: " + engine_error_json(rc, prompt_ids.size(), rr.base.sp.max_tokens) + "\n\n";
                pacer.send_event(err_ev, true);
                pacer.finish();
                ::close(cfd);
                return;
            }
            if (!sctx.client_gone) {
                if (!sctx.stop_matcher.hit() && !sctx.in_think) {
                    std::string tail = sctx.answer_text(sctx.stop_matcher.push("", true), true);
                    if (!tail.empty()) {
                        sctx.open_message();
                        std::string ev = "event: response.output_text.delta\ndata: {\"type\":"
                                         "\"response.output_text.delta\",\"item_id\":\"msg_" +
                                         json_escape(rid) + "\",\"output_index\":" + sctx.msg_index() + ",\"content_index\":0,\"delta\":\"" +
                                         json_escape(tail) + "\"}\n\n";
                        pacer.send_event(ev, false);
                    }
                }
                std::string dummy_r, clean_content;
                std::vector<std::pair<std::string, std::string>> tcs;
                if (rr.base.text_only) clean_content = std::move(sctx.full_content);
                else split_reasoning_and_tools(sctx.full_content, false, rr.base, dummy_r, clean_content, tcs);
                const bool cut_len = (!sctx.stop_matcher.hit() && !sctx.ended_eos &&
                                      static_cast<int>(st.generated_tokens) >= rr.base.sp.max_tokens);
                const std::string status = cut_len ? "incomplete" : "completed";
                std::string final_json = build_responses_json(
                    rid, created_at, eff_model, rr.instructions, rr.previous_response_id, rr.output_limit,
                    status, sctx.full_reasoning, clean_content, tcs, st);

                if (rr.store) {
                    clean_history.push_back(saved_answer(rid, clean_content, tcs));
                    StoredResponse entry{};
                    entry.id = rid;
                    entry.response_json = final_json;
                    entry.clean_messages = std::move(clean_history);
                    entry.instructions = rr.instructions;
                    entry.created_at = created_at;
                    default_response_store().put(std::move(entry));
                }

                sctx.open_message();
                std::string done_evs =
                    "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_" +
                    json_escape(rid) + "\",\"output_index\":" + sctx.msg_index() + ",\"content_index\":0,\"text\":\"" +
                    json_escape(clean_content) + "\"}\n\n" +
                    "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":" + sctx.msg_index() +
                    ",\"item\":{\"id\":\"msg_" + json_escape(rid) + "\",\"type\":\"message\",\"status\":\"" + status +
                    "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                    json_escape(clean_content) + "\",\"annotations\":[]}]}}\n\n";
                for (size_t k = 0; k < tcs.size(); ++k) {
                    const std::string idx = "\"output_index\":" + std::to_string(k + (sctx.full_reasoning.empty() ? 1 : 2));
                    const std::string at = "\"item_id\":\"fc_" + json_escape(rid) + "_" + std::to_string(k) + "\"," + idx;
                    const std::string args = json_escape(tcs[k].second);
                    done_evs +=
                        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\"," + idx +
                        ",\"item\":" + function_call_item(rid, k, tcs[k].first, "") + "}\n\n" +
                        "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\"," +
                        at + ",\"delta\":\"" + args + "\"}\n\n" +
                        "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\"," +
                        at + ",\"arguments\":\"" + args + "\"}\n\n" +
                        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\"," + idx +
                        ",\"item\":" + function_call_item(rid, k, tcs[k].first, tcs[k].second) + "}\n\n";
                }
                done_evs +=
                    "event: response." + status + "\ndata: {\"type\":\"response." + status + "\",\"response\":" + final_json + "}\n\n";
                pacer.send_event(done_evs, true);
            }
            pacer.finish();
        } else {
            NonStreamResult res = run_non_streaming(
                eng, tok, prompt_ids, rr.base.sp, rr.base.enable_thinking,
                rr.base.text_only ? nullptr : &rr.base, rr.base.stop_sequences, fsm_session.get(), cfd);
            if (res.rc < 0) {
                send_generation_error(cfd, res.rc, prompt_ids.size(), rr.base.sp.max_tokens, res.line_sent);
                ::close(cfd);
                return;
            }
            const bool cut_len = (!res.hit_stop && !res.ended_with_eos &&
                                  static_cast<int>(res.stats.generated_tokens) >= rr.base.sp.max_tokens);
            const std::string status = cut_len ? "incomplete" : "completed";
            std::string resp_json = build_responses_json(
                rid, created_at, eff_model, rr.instructions, rr.previous_response_id, rr.output_limit,
                status, res.reasoning, res.content, res.tool_calls, res.stats);

            if (rr.store) {
                clean_history.push_back(saved_answer(rid, res.content, res.tool_calls));
                StoredResponse entry{};
                entry.id = rid;
                entry.response_json = resp_json;
                entry.clean_messages = std::move(clean_history);
                entry.instructions = rr.instructions;
                entry.created_at = created_at;
                default_response_store().put(std::move(entry));
            }
            send_json(cfd, 200, "OK", resp_json, res.line_sent);
        }
        ::close(cfd);
        return;
    }

    // ------------------------------------------------------------------------
    // Anthropic Messages API: POST /v1/messages (exact stop_sequences support)
    // ------------------------------------------------------------------------
    if (method == "POST" && path == "/v1/messages") {
        ParsedReq pr = parse_anthropic_req(body);
        pr.check_roles();
        if (const std::string& bad = pr.bad_setting; !bad.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + bad + "\"}}");
            ::close(cfd);
            return;
        }
        std::string full_prompt = format_glm54_chat(pr);
        std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
        if (prompt_ids.empty()) {
            send_json(cfd, 400, "Bad Request",
                      "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"empty messages\"}}");
            ::close(cfd);
            return;
        }

        const std::string mid = make_unique_id("msg_glm54_");
        const std::string eff_model = pr.model.empty() ? model_name : pr.model;
        std::lock_guard<std::mutex> lk(eng_mu);
        if (!ready_to_generate(cfd)) { ::close(cfd); return; }

        if (pr.stream) {
            SseTokenPacer pacer(cfd);
            if (!pacer.send_immediate(shdr)) { ::close(cfd); return; }

            std::string start_ev =
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + mid +
                "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(eff_model) +
                "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                std::to_string(prompt_ids.size()) + ",\"output_tokens\":0}}}\n\n";
            if (!pacer.send_immediate(start_ev)) { ::close(cfd); return; }

            ActivePrefillGuard prefill_guard(g_active_prefills);
            struct AnthStreamCtx {
                SseTokenPacer* pacer;
                ActivePrefillGuard* guard;
                const HfBpeTokenizer* tok;
                const ParsedReq* req;
                std::string mid;
                bool in_think;
                bool client_gone;
                bool done_sent;
                bool ended_eos;
                bool think_block_open;
                bool text_block_open;
                size_t block_idx;
                size_t n_tools;
                size_t input_tokens;
                uint32_t out_tokens;
                std::string partial;
                std::string think_buf;
                std::string held;
                StopSequenceMatcher stop_matcher;
            } sctx{&pacer, &prefill_guard, &tok, &pr, mid, pr.enable_thinking, false, false, false,
                   false, false, 0, 0, prompt_ids.size(), 0, {}, {}, {}, {}};
            sctx.stop_matcher.reset(pr.stop_sequences);

            auto cb = [](int32_t tid, int fin, void* u) -> int {
                auto* ctx = static_cast<AnthStreamCtx*>(u);
                ctx->guard->release();
                if (ctx->client_gone) return 1;
                ++ctx->out_tokens;
                if (glm54::is_eos_token(tid)) ctx->ended_eos = true;

                ctx->partial += ctx->tok->decode_token(tid, true);
                std::string piece = take_utf8(ctx->partial, fin != 0);

                std::string r_part, c_part;
                if (ctx->in_think) {
                    ctx->think_buf += piece;
                    size_t e = ctx->think_buf.find("</think>");
                    if (e != std::string::npos) {
                        r_part = ctx->think_buf.substr(0, e);
                        c_part = ctx->think_buf.substr(e + 8);
                        ctx->think_buf.clear();
                        ctx->in_think = false;
                    } else if (fin) {
                        r_part = ctx->think_buf;
                        ctx->think_buf.clear();
                    } else if (ctx->think_buf.size() > 7) {
                        size_t emit_n = ctx->think_buf.size() - 7;
                        while (emit_n && (static_cast<unsigned char>(ctx->think_buf[emit_n]) & 0xC0) == 0x80) --emit_n;
                        r_part = ctx->think_buf.substr(0, emit_n);
                        ctx->think_buf.erase(0, emit_n);
                    }
                } else {
                    c_part = piece;
                }

                if (!r_part.empty()) {
                    if (!ctx->think_block_open) {
                        std::string open_ev =
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                            std::to_string(ctx->block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                        if (!ctx->pacer->send_immediate(open_ev)) { ctx->client_gone = true; return 1; }
                        ctx->think_block_open = true;
                    }
                    std::string delta_ev =
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                        std::to_string(ctx->block_idx) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" +
                        json_escape(r_part) + "\"}}\n\n";
                    if (!ctx->pacer->send_event(delta_ev, false)) { ctx->client_gone = true; return 1; }
                }

                if (!ctx->in_think && ctx->think_block_open) {
                    std::string close_ev =
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                        std::to_string(ctx->block_idx) + "}\n\n";
                    if (!ctx->pacer->send_immediate(close_ev)) { ctx->client_gone = true; return 1; }
                    ctx->think_block_open = false;
                    ++ctx->block_idx;
                }

                bool did_stop = false;
                if (!ctx->in_think) {
                    ctx->held += ctx->stop_matcher.push(c_part, fin != 0);
                    did_stop = ctx->stop_matcher.hit();
                }

                // Emit each stretch of text before the call that follows it.
                // The stop matcher can release a whole call and more text together.
                while (!ctx->held.empty()) {
                    const bool flush_all = ctx->req->text_only || fin || did_stop;
                    static const std::string kOpen = "<tool_call>", kClose = "</tool_call>";
                    size_t at = ctx->req->text_only ? std::string::npos : ctx->held.find(kOpen);
                    const size_t end = ctx->held.find(kClose, at);
                    if (at == std::string::npos) {
                        at = ctx->held.size();
                        for (size_t n = std::min(at, kOpen.size() - 1); n > 0 && !flush_all; --n) {
                            if (ctx->held.compare(at - n, n, kOpen, 0, n) == 0) { at -= n; break; }
                        }
                    } else if (end == std::string::npos && flush_all) {
                        at = ctx->held.size(); // unfinished call stays text
                    }

                    std::vector<std::pair<std::string, std::string>> ready_tcs;
                    size_t consumed = at;
                    if (end != std::string::npos) {
                        consumed = end + kClose.size();
                        std::string dummy_r, dummy_c;
                        split_reasoning_and_tools(ctx->held.substr(at, consumed - at), false, *ctx->req, dummy_r, dummy_c, ready_tcs);
                        if (ready_tcs.empty()) at = consumed;
                    }
                    if (at) {
                        if (!ctx->text_block_open) {
                            std::string open_ev =
                                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(ctx->block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                            if (!ctx->pacer->send_immediate(open_ev)) { ctx->client_gone = true; return 1; }
                            ctx->text_block_open = true;
                        }
                        std::string delta_ev =
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(ctx->block_idx) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                            json_escape(ctx->held.substr(0, at)) + "\"}}\n\n";
                        if (!ctx->pacer->send_event(delta_ev, false)) { ctx->client_gone = true; return 1; }
                    }

                    ctx->held.erase(0, consumed);
                    if (end == std::string::npos) break;
                    for (const auto& tc : ready_tcs) {
                        if (ctx->req->single_call && ctx->n_tools) break;
                        if (ctx->text_block_open) {
                            std::string close_ev =
                                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                                std::to_string(ctx->block_idx) + "}\n\n";
                            if (!ctx->pacer->send_immediate(close_ev)) { ctx->client_gone = true; return 1; }
                            ctx->text_block_open = false;
                            ++ctx->block_idx;
                        }
                        const std::string tuid = "toolu_" + ctx->mid + "_" + std::to_string(ctx->n_tools);
                        std::string tc_evs =
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                            std::to_string(ctx->block_idx) + ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" +
                            json_escape(tuid) + "\",\"name\":\"" + json_escape(tc.first) + "\",\"input\":{}}}\n\n" +
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(ctx->block_idx) + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                            json_escape(tc.second) + "\"}}\n\n" +
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                            std::to_string(ctx->block_idx) + "}\n\n";
                        if (!ctx->pacer->send_event(tc_evs, false)) { ctx->client_gone = true; return 1; }
                        ++ctx->block_idx;
                        ++ctx->n_tools;
                    }
                }

                if (fin || did_stop) {
                    std::string tail_evs;
                    if (ctx->think_block_open) {
                        tail_evs += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                                    std::to_string(ctx->block_idx) + "}\n\n";
                        ctx->think_block_open = false;
                        ++ctx->block_idx;
                    }
                    if (ctx->text_block_open) {
                        tail_evs += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                                    std::to_string(ctx->block_idx) + "}\n\n";
                        ctx->text_block_open = false;
                        ++ctx->block_idx;
                    }
                    const std::string stop_reason = did_stop ? "stop_sequence"
                        : (ctx->n_tools > 0 ? "tool_use"
                           : (ctx->ended_eos ? "end_turn" : "max_tokens"));
                    const std::string stop_seq_json = did_stop
                        ? ("\"" + json_escape(ctx->stop_matcher.matched()) + "\"")
                        : "null";
                    tail_evs += "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                                stop_reason + "\",\"stop_sequence\":" + stop_seq_json +
                                "},\"usage\":{\"input_tokens\":" + std::to_string(ctx->input_tokens) +
                                ",\"output_tokens\":" + std::to_string(ctx->out_tokens) + "}}\n\n"
                                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    ctx->pacer->send_event(tail_evs, true);
                    ctx->done_sent = true;
                    if (did_stop) return 1;
                }
                return 0;
            };

            glm54_gen_stats_t st{};
            const int rc = invoke_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &pr.sp,
                                                  cb, &sctx, nullptr, nullptr, &st, pacer.client());
            if (rc < 0 && !sctx.client_gone) {
                std::string ev = "event: error\ndata: " + engine_error_json(rc, prompt_ids.size(), pr.sp.max_tokens) + "\n\n";
                pacer.send_event(ev, true);
            } else if (!sctx.done_sent && !sctx.client_gone) {
                std::string fin_ev =
                    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\","
                    "\"stop_sequence\":null},\"usage\":{\"input_tokens\":" + std::to_string(sctx.input_tokens) +
                    ",\"output_tokens\":" + std::to_string(sctx.out_tokens) +
                    "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                pacer.send_event(fin_ev, true);
            }
            pacer.finish();
        } else {
            NonStreamResult res = run_non_streaming(
                eng, tok, prompt_ids, pr.sp, pr.enable_thinking, pr.text_only ? nullptr : &pr, pr.stop_sequences, nullptr, cfd);
            if (res.rc < 0) {
                send_generation_error(cfd, res.rc, prompt_ids.size(), pr.sp.max_tokens, res.line_sent);
                ::close(cfd);
                return;
            }
            const char* stop_reason = res.hit_stop ? "stop_sequence"
                : (!res.tool_calls.empty() ? "tool_use"
                   : ((static_cast<int>(res.stats.generated_tokens) >= pr.sp.max_tokens && !res.ended_with_eos)
                          ? "max_tokens" : "end_turn"));

            std::ostringstream oss;
            oss << "{\"id\":\"" << mid
                << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" << json_escape(eff_model)
                << "\",\"content\":[";
            bool first_blk = true;
            if (!res.reasoning.empty()) {
                oss << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(res.reasoning) << "\"}";
                first_blk = false;
            }
            size_t pos = 0;
            for (size_t k = 0; k <= res.tool_calls.size(); ++k) {
                const bool last = k == res.tool_calls.size();
                const size_t end = last ? res.content.size() : res.call_offsets[k];
                if (end > pos || (last && first_blk)) {
                    if (!first_blk) oss << ",";
                    oss << "{\"type\":\"text\",\"text\":\"" << json_escape(res.content.substr(pos, end - pos)) << "\"}";
                    first_blk = false;
                }
                if (last) break;
                pos = end;
                if (!first_blk) oss << ",";
                oss << "{\"type\":\"tool_use\",\"id\":\"toolu_" << mid << "_" << k
                    << "\",\"name\":\"" << json_escape(res.tool_calls[k].first)
                    << "\",\"input\":" << res.tool_calls[k].second << "}";
                first_blk = false;
            }
            oss << "],\"stop_reason\":\"" << stop_reason << "\",\"stop_sequence\":";
            if (res.hit_stop) oss << "\"" << json_escape(res.matched_stop) << "\"";
            else oss << "null";
            oss << ",\"usage\":{\"input_tokens\":" << res.stats.prompt_tokens
                << ",\"output_tokens\":" << res.stats.generated_tokens << "}}";
            send_json(cfd, 200, "OK", oss.str(), res.line_sent);
        }
        ::close(cfd);
        return;
    }

    // ------------------------------------------------------------------------
    // OpenAI Chat Completions & Completions
    // ------------------------------------------------------------------------
    if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        bool is_chat = (path == "/v1/chat/completions");
        ParsedReq pr = parse_openai_req(body);
        if (!is_chat && pr.prompt_strings > 1) pr.bad_setting = "Send one prompt per request";
        else if (is_chat && pr.messages.empty()) pr.bad_setting = "messages must be a non-empty array";
        else if (is_chat && pr.require_tool && pr.tools_json.empty())
            pr.bad_setting = "tool_choice required needs at least one tool";
        if (is_chat) pr.check_roles();
        if (const std::string& bad = pr.bad_setting; !bad.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + bad + "\"}}");
            ::close(cfd);
            return;
        }

        if (pr.sp.max_tokens < (is_chat ? 1 : 0)) {
            const std::string why = is_chat ? "max_tokens or max_completion_tokens must be positive"
                                            : "max_tokens must be non-negative";
            send_json(cfd, 400, "Bad Request", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + why + "\"}}");
            ::close(cfd);
            return;
        }

        std::shared_ptr<const json_fsm::CompiledSchema> schema;
        if (is_chat) {
            std::string schema_err;
            if (!build_compiled_schema(pr.response_format, schema, schema_err)) {
                send_json(cfd, 400, "Bad Request",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(schema_err) + "\"}}");
                ::close(cfd);
                return;
            }
        }

        std::string full_prompt = is_chat ? format_glm54_chat(pr) : pr.prompt;
        std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
        if (prompt_ids.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"error\":\"empty prompt\"}");
            ::close(cfd);
            return;
        }

        std::unique_ptr<json_fsm::JsonFsmSession> fsm_session;
        if (schema) {
            fsm_session = std::make_unique<json_fsm::JsonFsmSession>(
                schema, tok.vocab_index(), default_bitmask_cache(), pr.enable_thinking);
        }

        const std::string cid = make_unique_id("chatcmpl-glm54-");
        // A zero-token text request only needs the tokenizer.
        if (pr.sp.max_tokens == 0) {
            const auto count = std::to_string(prompt_ids.size());
            const auto text = pr.echo ? json_escape(pr.prompt) : "";
            const std::string reply = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"model\":\"" +
                json_escape(model_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" + text +
                "\",\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":" + count +
                ",\"completion_tokens\":0,\"total_tokens\":" + count + "}}";
            if (pr.stream) {
                SseTokenPacer pacer(cfd);
                if (pacer.send_immediate(shdr) && pacer.send_event("data: " + reply + "\n\ndata: [DONE]\n\n", true))
                    pacer.finish();
            } else send_json(cfd, 200, "OK", reply);
            ::close(cfd);
            return;
        }

        std::lock_guard<std::mutex> lk(eng_mu);
        if (!ready_to_generate(cfd)) { ::close(cfd); return; }
        if (pr.stream) {
            SseTokenPacer pacer(cfd);
            std::string opening = shdr;
            if (is_chat) {
                opening += "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                           json_escape(model_name) + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            }
            if (!pacer.send_immediate(opening)) { ::close(cfd); return; }

            ActivePrefillGuard prefill_guard(g_active_prefills);
            struct StreamCtx {
                SseTokenPacer* pacer;
                ActivePrefillGuard* guard;
                const HfBpeTokenizer* tok;
                const ParsedReq* req;
                std::string cid;
                std::string model;
                bool text_only = false;
                bool is_chat;
                bool in_think;
                bool client_gone;
                std::string partial; // unfinished UTF-8 character or prefix of </think>
                std::string held; // answer text that may be, or is, an unfinished <tool_call> block
                size_t n_tools;
                StopSequenceMatcher stop_matcher;

                std::string text_chunk(const std::string& piece) const {
                    return "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"model\":\"" +
                           json_escape(model) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                           json_escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                }
            } sctx{&pacer, &prefill_guard, &tok, &pr, cid, model_name, pr.text_only, is_chat, is_chat && pr.enable_thinking, false, {}, {}, 0, {}};
            if (!is_chat && pr.echo && !pacer.send_immediate(sctx.text_chunk(pr.prompt))) {
                ::close(cfd);
                return;
            }
            sctx.stop_matcher.reset(pr.stop_sequences);

            auto cb = [](int32_t tid, int fin, void* u) -> int {
                auto* ctx = static_cast<StreamCtx*>(u);
                ctx->guard->release();
                if (ctx->client_gone) return 1;
                ctx->partial += ctx->tok->decode_token(tid, true);
                std::string piece = take_utf8(ctx->partial, fin != 0);
                bool did_stop = false;

                if (!piece.empty() || (fin && (!ctx->held.empty() || ctx->stop_matcher.active()))) {
                    if (ctx->is_chat) {
                        std::string r_part, c_part;
                        if (ctx->in_think) {
                            constexpr std::string_view close = "</think>";
                            size_t e = piece.find(close);
                            if (e != std::string::npos) {
                                r_part = piece.substr(0, e);
                                c_part = piece.substr(e + close.size());
                                ctx->in_think = false;
                            } else {
                                // Only hold a possible closing tag. Put it before any
                                // unfinished character left by take_utf8.
                                const size_t at = piece.rfind('<');
                                if (!fin && at != std::string::npos &&
                                    std::string_view(piece).substr(at) == close.substr(0, piece.size() - at)) {
                                    ctx->partial.insert(0, piece, at);
                                    piece.resize(at);
                                }
                                r_part = piece;
                            }
                        } else {
                            c_part = piece;
                        }
                        if (!ctx->in_think && ctx->stop_matcher.active()) {
                            c_part = ctx->stop_matcher.push(c_part, fin != 0);
                            did_stop = ctx->stop_matcher.hit();
                        }
                        const bool flush_tools = (fin != 0) || did_stop;

                        // Hold a <tool_call> back until it is complete, then send it as tool_calls instead of text.
                        std::string calls;
                        if (!ctx->text_only) {
                            ctx->held += c_part;
                            c_part.clear();
                        }
                        while (!ctx->held.empty()) {
                            static const std::string kOpen = "<tool_call>", kClose = "</tool_call>";
                            size_t at = ctx->held.find(kOpen);
                            if (at == std::string::npos) {
                                at = ctx->held.size();
                                for (size_t n = std::min(at, kOpen.size() - 1); n > 0 && !flush_tools; --n) {
                                    if (ctx->held.compare(at - n, n, kOpen, 0, n) == 0) { at -= n; break; }
                                }
                                c_part += ctx->held.substr(0, at);
                                ctx->held.erase(0, at);
                                break;
                            }
                            c_part += ctx->held.substr(0, at);
                            ctx->held.erase(0, at);
                            const size_t end = ctx->held.find(kClose);
                            if (end == std::string::npos) {
                                if (flush_tools) { c_part += ctx->held; ctx->held.clear(); }
                                break;
                            }
                            std::string reasoning;
                            std::vector<std::pair<std::string, std::string>> tcs;
                            split_reasoning_and_tools(ctx->held.substr(0, end + kClose.size()), false, *ctx->req, reasoning, c_part, tcs);
                            ctx->held.erase(0, end + kClose.size());
                            for (const auto& tc : tcs) {
                                if (ctx->req->single_call && ctx->n_tools) break;
                                if (!calls.empty()) calls += ",";
                                calls += "{\"index\":" + std::to_string(ctx->n_tools) + "," + tool_call_fields(ctx->cid, ctx->n_tools, tc);
                                ++ctx->n_tools;
                            }
                        }
                        std::string delta;
                        if (!r_part.empty()) delta += "\"reasoning_content\":\"" + json_escape(r_part) + "\"";
                        if (!c_part.empty()) {
                            if (!delta.empty()) delta += ",";
                            delta += "\"content\":\"" + json_escape(c_part) + "\"";
                        }
                        if (!calls.empty()) {
                            if (!delta.empty()) delta += ",";
                            delta += "\"tool_calls\":[" + calls + "]";
                        }
                        if (!delta.empty()) {
                            std::string ev = "data: {\"id\":\"" + ctx->cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                                             json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"delta\":{" + delta +
                                             "},\"finish_reason\":null}]}\n\n";
                            if (!ctx->pacer->send_event(ev, false)) { ctx->client_gone = true; return 1; }
                        }
                    } else {
                        std::string out_piece = ctx->stop_matcher.active()
                            ? ctx->stop_matcher.push(piece, fin != 0) : piece;
                        did_stop = ctx->stop_matcher.hit();
                        if (!out_piece.empty() && !ctx->pacer->send_event(ctx->text_chunk(out_piece), false)) {
                            ctx->client_gone = true;
                            return 1;
                        }
                    }
                }
                if (fin || did_stop) {
                    const std::string fr = did_stop ? "stop"
                        : (ctx->n_tools ? "tool_calls" : (glm54::is_eos_token(tid) ? "stop" : "length"));
                    std::string fin_ev = ctx->is_chat
                        ? ("data: {\"id\":\"" + ctx->cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                           json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\n")
                        : ("data: {\"id\":\"" + ctx->cid + "\",\"object\":\"text_completion\",\"model\":\"" +
                           json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + fr + "\"}]}\n\n");
                    // The engine fills in the counts after the last callback.
                    if (!ctx->is_chat || !ctx->req->include_usage) fin_ev += "data: [DONE]\n\n";
                    if (!ctx->pacer->send_event(fin_ev, true)) { ctx->client_gone = true; return 1; }
                    if (did_stop) return 1;
                }
                return 0;
            };
            glm54_gen_stats_t st{};
            glm54_logit_mask_cb_t mask_cb = fsm_session ? &json_fsm::JsonFsmSession::capi_mask_cb : nullptr;
            const int rc = invoke_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &pr.sp,
                                                  cb, &sctx, mask_cb, fsm_session.get(), &st, pacer.client());
            if (rc < 0 && !sctx.client_gone) {
                const auto error = engine_error_json(rc, prompt_ids.size(), pr.sp.max_tokens);
                const std::string ev = rc == kShuttingDown ? "event: error\ndata: " + error + "\n\n"
                                                           : "data: " + error + "\n\ndata: [DONE]\n\n";
                pacer.send_event(ev, true);
            } else if (!sctx.client_gone && is_chat && pr.include_usage) {
                const std::string ev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                    json_escape(model_name) + "\",\"choices\":[],\"usage\":" + chat_usage(st) + "}\n\ndata: [DONE]\n\n";
                pacer.send_event(ev, true);
            }
            pacer.finish();
        } else {
            NonStreamResult res = run_non_streaming(
                eng, tok, prompt_ids, pr.sp, is_chat && pr.enable_thinking,
                is_chat && !pr.text_only ? &pr : nullptr, pr.stop_sequences, fsm_session.get(), cfd);
            if (res.rc < 0) {
                send_generation_error(cfd, res.rc, prompt_ids.size(), pr.sp.max_tokens, res.line_sent);
                ::close(cfd);
                return;
            }
            if (is_chat) {
                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(model_name)
                    << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(res.content) << "\"";
                if (!res.reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(res.reasoning) << "\"";
                if (!res.tool_calls.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t k = 0; k < res.tool_calls.size(); ++k) {
                        if (k) oss << ",";
                        oss << "{" << tool_call_fields(cid, k, res.tool_calls[k]);
                    }
                    oss << "]";
                }
                const char* fr = res.hit_stop ? "stop"
                    : (!res.tool_calls.empty() ? "tool_calls"
                       : ((static_cast<int>(res.stats.generated_tokens) >= pr.sp.max_tokens && !res.ended_with_eos)
                              ? "length" : "stop"));
                oss << "},\"finish_reason\":\"" << fr << "\"}],\"usage\":" << chat_usage(res.stats) << "}";
                send_json(cfd, 200, "OK", oss.str(), res.line_sent);
            } else {
                std::ostringstream oss;
                const char* fr = res.hit_stop ? "stop"
                    : ((static_cast<int>(res.stats.generated_tokens) >= pr.sp.max_tokens && !res.ended_with_eos)
                           ? "length" : "stop");
                oss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"model\":\"" << json_escape(model_name)
                    << "\",\"choices\":[{\"index\":0,\"text\":\"" << (pr.echo ? json_escape(pr.prompt) : "") << json_escape(res.content)
                    << "\",\"finish_reason\":\"" << fr << "\"}],\"usage\":{\"prompt_tokens\":" << res.stats.prompt_tokens
                    << ",\"completion_tokens\":" << res.stats.generated_tokens
                    << ",\"total_tokens\":" << (res.stats.prompt_tokens + res.stats.generated_tokens) << "}}";
                send_json(cfd, 200, "OK", oss.str(), res.line_sent);
            }
        }
        ::close(cfd);
        return;
    }

    send_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
    ::close(cfd);
}

} // namespace
} // namespace glm54::serve

int main(int argc, char** argv) {
    using namespace glm54::serve;
    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);

    glm54_config_t cfg{};
    cfg.abi_version         = GLM54_CAPI_VERSION;
    cfg.rank                = 0;
    cfg.world_size          = 4;
    cfg.max_ctx_len         = 16384;
    cfg.mtp_draft_steps     = 3;
    cfg.enable_prefix_cache = 1;
    cfg.enable_vision       = 0;
    cfg.enable_cuda_graphs  = 1;
    cfg.force_w4a4_decode   = 0;
    cfg.enable_fp8_attn     = 1;
    cfg.enable_dcp          = 2;

    std::string pack_path, dflash2_path, peers, verbs, tok_path;
    std::string host = "0.0.0.0";
    std::string model_name = "RadixArk/GLM-5.4-NVFP4";
    int port = 8080;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "glm54_serve: missing argument for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--pack")       pack_path = next();
        else if (a == "--dflash2")    dflash2_path = next();
        else if (a == "--peers")      peers = next();
        else if (a == "--verbs")      verbs = next();
        else if (a == "--tokenizer")  tok_path = next();
        else if (a == "--tp")         cfg.world_size = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--max-ctx")    cfg.max_ctx_len = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--mtp")        cfg.mtp_draft_steps = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--host")       host = next();
        else if (a == "--port")       port = std::atoi(next().c_str());
        else if (a == "--model-name") model_name = next();
        else if (a == "--vision")     cfg.enable_vision = 1;
        else if (a == "--w4a4")       cfg.force_w4a4_decode = 1;
        else if (a == "--fp8-attn")   cfg.enable_fp8_attn = 1;
        else if (a == "--bf16-attn")  cfg.enable_fp8_attn = 0;
        else if (a == "--cuda-graphs") cfg.enable_cuda_graphs = 1;
        else if (a == "--no-graphs")  cfg.enable_cuda_graphs = 0;
        else if (a == "--dcp")        cfg.enable_dcp = 1;
        else if (a == "--no-dcp")     cfg.enable_dcp = 0;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: glm54_serve --pack <rank0.glm54> --tokenizer <tokenizer.json> "
                        "[--tp 4] [--peers ip0:p,ip1:p,ip2:p,ip3:p] [--max-ctx 16384] [--mtp 0] "
                        "[--dcp|--no-dcp] [--fp8-attn|--bf16-attn] [--cuda-graphs|--no-graphs] "
                        "[--dflash2 <path>] [--host 0.0.0.0] [--port 8080]\n");
            return 0;
        } else {
            std::fprintf(stderr, "glm54_serve: unknown option %s (see --help)\n", a.c_str());
            return 1;
        }
    }
    if (pack_path.empty() || tok_path.empty()) {
        std::fprintf(stderr, "glm54_serve: --pack and --tokenizer are required\n");
        return 1;
    }
    cfg.pack_path         = pack_path.c_str();
    cfg.dflash2_pack_path = dflash2_path.empty() ? nullptr : dflash2_path.c_str();
    cfg.peers             = peers.empty() ? nullptr : peers.c_str();
    cfg.verbs             = verbs.empty() ? nullptr : verbs.c_str();

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host == "localhost" ? "127.0.0.1" : host.c_str(), &addr.sin_addr) != 1) {
        // Going on would leave the address at 0.0.0.0, open to the whole network.
        std::fprintf(stderr, "glm54_serve: --host needs an IPv4 address or localhost, not \"%s\"\n", host.c_str());
        return 1;
    }

    HfBpeTokenizer tok;
    if (!tok.load(tok_path)) {
        std::fprintf(stderr, "glm54_serve: failed loading tokenizer %s\n", tok_path.c_str());
        return 1;
    }
    glm54_engine_t* eng = nullptr;
    if (glm54_engine_open(&cfg, &eng) != 0) return 1;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 64) != 0) {
        std::fprintf(stderr, "glm54_serve: bind/listen %s:%d failed\n", host.c_str(), port);
        glm54_engine_close(eng);
        return 1;
    }
    std::printf("[glm54_serve] Listening on http://%s:%d (/v1/chat/completions, /v1/responses, /v1/messages, /v1/models, /health)\n",
                host.c_str(), port);
    std::fflush(stdout);

    std::mutex eng_mu;
    std::atomic<int> active_conns{0};
    std::mutex conns_mu;
    std::vector<int> conns; // a second descriptor of every open connection, to end it at the stop
    const timeval io_timeout{g_client_timeout_sec, 0};
    while (!g_stop.load()) {
        pollfd pf{lfd, POLLIN, 0};
        if (::poll(&pf, 1, 500) <= 0) continue; // signal() restarts accept(), so look at g_stop twice a second
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        // A client that stops reading its stream would otherwise keep the engine from everyone else.
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));
        active_conns.fetch_add(1, std::memory_order_relaxed);
        std::thread([cfd, eng, &tok, &eng_mu, &cfg, &model_name, &active_conns, &conns_mu, &conns]() {
            const int fd2 = ::dup(cfd);
            { std::lock_guard<std::mutex> lk(conns_mu); conns.push_back(fd2); }
            handle_client(cfd, eng, tok, eng_mu, model_name, cfg);
            {
                std::lock_guard<std::mutex> lk(conns_mu);
                conns.erase(std::find(conns.begin(), conns.end(), fd2));
                ::close(fd2);
            }
            active_conns.fetch_sub(1, std::memory_order_relaxed);
        }).detach();
    }

    ::close(lfd);
    // After 2 s wake silent readers and blocked writers. A slow prefill may still need to send its error.
    for (int w = 0; active_conns.load(std::memory_order_relaxed) > 0; ++w) {
        if (w >= 200) {
            std::lock_guard<std::mutex> lk(conns_mu);
            for (int fd : conns) {
                pollfd p{fd, POLLOUT, 0};
                ::shutdown(fd, ::poll(&p, 1, 0) > 0 && (p.revents & POLLOUT) ? SHUT_RD : SHUT_RDWR);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    glm54_engine_close(eng);
    return 0;
}
