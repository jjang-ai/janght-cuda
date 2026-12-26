// ============================================================================
// muse_server.cpp — Lightweight Zero-Dependency Token & SSE HTTP Backend
//                   for Muse-Glimmer-1.5-30B (1x & 2x DGX Spark)
//
// Exposes:
//   GET  /health                (engine status, quant profile, TP world_size, dflash2, max_ctx)
//   GET  /v1/models             (loaded model metadata)
//   POST /v1/token_completions  (JSON or real-time SSE token-ID streaming via `"stream": true`)
//
// Frontend `scripts/muse_http_server.py` sits in front of `muse_server` to serve
// full OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic
// (`/v1/messages`) streaming SSE APIs with Muse-Glimmer `chat_template.jinja`,
// `to=self` reasoning channel, and `<atem:function_calls>` ATEM tool parsing.
// ============================================================================

#include "muse_engine.h"
#include "muse_json_fsm.h"

#include <arpa/inet.h>
#include <malloc.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static std::atomic<bool> g_stop{false};
static void on_sig(int) { g_stop.store(true); }

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

static void parse_peers_arg(const std::string& s, muse::EngineOptions& opts) {
    auto items = split_csv(s);
    opts.all_peer_ips.clear();
    for (const auto& it : items) {
        size_t col = it.find(':');
        if (col != std::string::npos) {
            opts.all_peer_ips.push_back(it.substr(0, col));
            opts.tcp_port = std::atoi(it.substr(col + 1).c_str());
        } else {
            opts.all_peer_ips.push_back(it);
        }
    }
    if (!opts.all_peer_ips.empty() && opts.peer_ip.empty()) opts.peer_ip = opts.all_peer_ips[0];
}

static bool send_str(int fd, const std::string& s) {
    const char* p = s.data();
    size_t n = s.size();
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) return false;
        p += r; n -= static_cast<size_t>(r);
    }
    return true;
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

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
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

static std::string http_json(int code, const char* msg, const std::string& body) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << " " << msg << "\r\n"
       << "Content-Type: application/json\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n\r\n" << body;
    return os.str();
}

static constexpr size_t kMaxRequestBytes = 32u << 20; // as in janght-serve
static constexpr int kClientTimeoutSec = 30;          // silence after which a client is given up
static constexpr int kMaxReaders = 128;
static constexpr size_t kMaxWaiting = 64;             // whole requests that wait for the engine
static constexpr size_t kMaxHeldBytes = 128u << 20;   // all requests that are being read or wait, together

struct Request { int fd; std::string head, body; size_t held; };

// Whole requests that wait for the engine, and how many are still being read.
struct Inbox {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Request> ready;
    std::function<std::string()> health; // under mu, cleared before the engine goes away
    std::atomic<int> readers{0};
    std::atomic<size_t> held{0};

    bool pop(Request& r) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return !ready.empty(); })) return false;
        r = std::move(ready.front());
        ready.pop_front();
        held -= r.held;
        return true;
    }
};

static bool connection_broken(int fd) {
    char c;
    return ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

// Makes room by dropping the waiting requests whose client has closed. Only when room is needed: a client may
// also close just its sending side and still want the answer, which looks the same from here. Needs in.mu.
static void drop_closed(Inbox& in) {
    for (auto it = in.ready.begin(); it != in.ready.end();) {
        char c;
        // One look only: a reset is reported once, the next look says "closed".
        const ssize_t r = ::recv(it->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r > 0 || (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))) { ++it; continue; }
        in.held -= it->held;
        ::close(it->fd);
        it = in.ready.erase(it);
    }
}

static void refuse(int cfd, int status, const char* reason, const char* message) {
    send_str(cfd, http_json(status, reason, std::string("{\"error\":\"") + message + "\"}"));
    // Read on for a moment: closing with unread data would reset the connection before the client has the answer.
    ::shutdown(cfd, SHUT_WR);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const struct timeval tv{1, 0};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[65536];
    while (std::chrono::steady_clock::now() < end && ::recv(cfd, buf, sizeof(buf), 0) > 0) {}
    ::close(cfd);
}

// Reads one request into the inbox. Runs in its own thread, so that a slow client holds up nobody.
static void read_request(int cfd, Inbox& in) {
    std::string req;
    char buf[65536];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    bool is_health_probe = false;
    while (true) {
        ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) { if (!is_health_probe) in.held -= req.size(); ::close(cfd); return; } // gone, or silent for too long
        if (req.empty() && r >= 11 && std::memcmp(buf, "GET /health", 11) == 0) {
            is_health_probe = true;
        }
        const bool too_large = req.size() + static_cast<size_t>(r) > (is_health_probe ? 4096u : kMaxRequestBytes);
        bool full = false;
        if (!too_large && !is_health_probe) {
            full = (in.held += static_cast<size_t>(r)) > kMaxHeldBytes;
            if (full) {
                std::lock_guard<std::mutex> lk(in.mu);
                drop_closed(in);
                full = in.held > kMaxHeldBytes;
            }
        }
        if (too_large || full) {
            if (!is_health_probe) in.held -= req.size() + (too_large ? 0 : static_cast<size_t>(r));
            std::string().swap(req);
            if (too_large) refuse(cfd, 413, "Payload Too Large", "request larger than 32 MiB");
            else refuse(cfd, 503, "Service Unavailable", "too many requests are waiting");
            return;
        }
        req.append(buf, static_cast<size_t>(r));
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                size_t cl = req.find("Content-Length:");
                if (cl == std::string::npos) cl = req.find("content-length:");
                if (cl != std::string::npos && cl < hdr_end) {
                    content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl + 15, nullptr, 10));
                }
            }
        }
        if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
    }
    if (req.rfind("GET /health", 0) == 0) {
        if (!is_health_probe) in.held -= req.size();
        std::string reply;
        {
            std::lock_guard<std::mutex> lk(in.mu);
            if (in.health) reply = in.health();
        }
        send_str(cfd, reply);
        ::close(cfd);
        return;
    }
    Request whole{cfd, req.substr(0, hdr_end), req.substr(hdr_end + 4, content_len), req.size()};
    std::string().swap(req);
    {
        std::lock_guard<std::mutex> lk(in.mu);
        if (in.ready.size() >= kMaxWaiting) drop_closed(in);
        if (in.ready.size() < kMaxWaiting) {
            in.ready.push_back(std::move(whole));
            in.cv.notify_one();
            return;
        }
    }
    std::string().swap(whole.body); // refuse() takes a while: free the memory before others may use its share
    in.held -= whole.held;
    refuse(cfd, 503, "Service Unavailable", "too many requests are waiting");
}

static double extract_num(const std::string& body, const std::string& key, double def) {
    size_t k = body.find("\"" + key + "\"");
    if (k == std::string::npos) return def;
    size_t c = body.find(':', k + key.size() + 2);
    if (c == std::string::npos) return def;
    const char* p = body.c_str() + c + 1;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    char* ep = nullptr;
    double v = std::strtod(p, &ep);
    return (ep == p) ? def : v;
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

static bool extract_bool(const std::string& body, const std::string& key, bool def) {
    size_t k = body.find("\"" + key + "\"");
    if (k == std::string::npos) return def;
    size_t c = body.find(':', k + key.size() + 2);
    if (c == std::string::npos) return def;
    const char* p = body.c_str() + c + 1;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

static std::vector<int32_t> extract_int_array(const std::string& body, const std::string& key) {
    std::vector<int32_t> out;
    size_t k = body.find("\"" + key + "\"");
    if (k == std::string::npos) return out;
    size_t lb = body.find('[', k + key.size() + 2);
    size_t rb = (lb != std::string::npos) ? body.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return out;
    const char* p = body.c_str() + lb + 1;
    const char* end = body.c_str() + rb;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
        if (p >= end) break;
        char* ep = nullptr;
        long v = std::strtol(p, &ep, 10);
        if (ep == p) break;
        out.push_back(static_cast<int32_t>(v));
        p = ep;
    }
    return out;
}

int main(int argc, char** argv) {
    muse::EngineOptions opts;
    std::string host = "127.0.0.1";
    int port = 8090;
    std::string model_name = "muse-glimmer-1.5-30b";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")           opts.model_dir = next();
        else if (a == "--drafter")    opts.drafter_dir = next();
        else if (a == "--world-size") opts.world_size = std::atoi(next().c_str());
        else if (a == "--peer-ip")    opts.peer_ip = next();
        else if (a == "--peers")      parse_peers_arg(next(), opts);
        else if (a == "--tcp-port")   opts.tcp_port = std::atoi(next().c_str());
        else if (a == "--verbs")      opts.ib_devs = split_csv(next());
        else if (a == "--max-ctx")    opts.max_ctx = std::atoi(next().c_str());
        else if (a == "--chunk")      opts.prefill_chunk = std::atoi(next().c_str());
        else if (a == "--host")       host = next();
        else if (a == "--port")       port = std::atoi(next().c_str());
        else if (a == "--model-name") model_name = next();
        else if (a == "--no-dflash2") opts.enable_dflash2 = false;
        else if (a == "--no-tree")    opts.enable_tree = false;
        else if (a == "--no-lookup")  opts.enable_lookup = false;
        else if (a == "--no-graphs")  opts.enable_graphs = false;
        else if (a == "--no-prefix")  opts.enable_prefix = false;
    }
    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "Usage: muse_server --model <dir> [--host 127.0.0.1] [--port 8090] [--max-ctx 65536] [--world-size 1|2|4] [--peer-ip IP | --peers ip0:p,...] [--verbs d0,d1]\n");
        return 2;
    }

    // Only the engine thread advances this clock. A responsive reader alone proves nothing.
    std::atomic<int64_t> progress{0}; // positive during a request, negative on each idle poll
    auto now_ms = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto advance = [&] { progress.store(now_ms()); };
    opts.on_prefill_chunk = advance;

    ::signal(SIGINT, on_sig);
    ::signal(SIGTERM, on_sig);
    ::signal(SIGPIPE, SIG_IGN);

    const bool default_dflash2 = opts.enable_dflash2;

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host == "localhost" ? "127.0.0.1" : host.c_str(), &addr.sin_addr) != 1) {
        // Going on would leave the address at 0.0.0.0, open to the whole network.
        std::fprintf(stderr, "[muse_server] --host needs an IPv4 address or localhost, not \"%s\"\n", host.c_str());
        return 1;
    }

    muse::MuseEngine eng;
    std::string err;
    if (!eng.init(opts, &err)) {
        std::fprintf(stderr, "[muse_server] init failed: %s\n", err.c_str());
        return 1;
    }

    // Otherwise glibc keeps the memory of finished large requests, up to 64 MiB for each thread that read one.
    ::mallopt(M_MMAP_THRESHOLD, 1 << 20);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 32) != 0) {
        std::fprintf(stderr, "[muse_server] bind/listen failed on %s:%d\n", host.c_str(), port);
        return 1;
    }
    std::printf("[muse_server] Listening on http://%s:%d (model=%s, profile=%s, tp=%d, dflash2=%d, max_ctx=%d)\n",
                host.c_str(), port, model_name.c_str(), eng.config().quant_profile.c_str(),
                eng.world_size(), (int)(eng.has_dflash2() && default_dflash2), opts.max_ctx);
    std::fflush(stdout);

    std::mutex eng_mu;
    bool vocab_attempted = false;
    muse::json_fsm::CompiledVocab compiled_vocab;
    muse::json_fsm::BitmaskLruCache bitmask_lru;
    std::unordered_map<uint64_t, std::shared_ptr<const muse::json_fsm::CompiledSchema>> schema_cache;

    auto ensure_vocab_locked = [&]() -> bool {
        if (!vocab_attempted) {
            vocab_attempted = true;
            const std::string tok_path = opts.model_dir + "/tokenizer.json";
            std::string verr;
            if (compiled_vocab.load_tokenizer_json(tok_path, eng.config().vocab_size, &verr)) {
                std::printf("[muse_server] Lazy-loaded tokenizer.json (%d tokens) for JSON Schema FSM\n",
                            compiled_vocab.vocab_size());
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "[muse_server] Warning: cannot load %s (%s); constrained JSON FSM disabled\n",
                             tok_path.c_str(), verr.c_str());
            }
        }
        return !compiled_vocab.empty();
    };

    const auto shared = std::make_shared<Inbox>(); // the readers share it: one may still wait for its client at the end
    Inbox& inbox = *shared;
    auto accept_loop = [&] {
        while (!g_stop.load()) {
            struct timeval tv{0, 250000};
            fd_set rfds; FD_ZERO(&rfds); FD_SET(lfd, &rfds);
            if (inbox.readers.load() >= kMaxReaders) { ::usleep(10000); continue; }
            if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            const struct timeval io_timeout{kClientTimeoutSec, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));
            ++inbox.readers;
            std::thread([cfd, shared] { read_request(cfd, *shared); --shared->readers; }).detach();
        }
    };

    inbox.health = [&] {
        const auto last = progress.load();
        auto describe = [&] {
            std::ostringstream os;
            os << "{\"status\":\"" << (eng.healthy() ? "ok" : "error") << "\",\"engine\":\"musej\""
               << ",\"model\":\"" << json_escape(model_name) << "\""
               << ",\"quant_profile\":\"" << json_escape(eng.config().quant_profile) << "\""
               << ",\"world_size\":" << eng.world_size()
               << ",\"dflash2\":" << ((eng.has_dflash2() && default_dflash2) ? "true" : "false")
               << ",\"max_ctx\":" << opts.max_ctx
               << ",\"busy\":" << (last > 0 ? "true" : "false") << "}";
            return os.str();
        };
        const auto body = describe();
        if (last && now_ms() - std::abs(last) >= 10000) { // same silence budget as the front end
            // Preserve an explicit engine error even if progress has also stopped.
            std::string status;
            if (muse::json_fsm::JsonValue::extract_top_level_field(body, "status", status)
                && status == R"("ok")")
                return http_json(503, "Service Unavailable", R"({"status":"unavailable"})");
        }
        return http_json(200, "OK", body);
    };
    std::thread acceptor(accept_loop);
    while (!g_stop.load()) {
        progress.store(-now_ms());
        Request r;
        if (!inbox.pop(r)) continue;
        if (connection_broken(r.fd)) { ::close(r.fd); continue; }
        advance();
        const int cfd = r.fd;
        const std::string& req = r.head;
        const std::string& body = r.body;

        if (req.rfind("GET /v1/models", 0) == 0) {
            send_str(cfd, http_json(200, "OK",
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) + "\",\"object\":\"model\",\"owned_by\":\"musej\"}]}"));
        } else if (req.rfind("POST /v1/token_completions", 0) == 0) {
            if (!is_whole_object(body)) {
                send_str(cfd, http_json(400, "Bad Request", "{\"error\":\"the request body is not a complete JSON object\"}"));
                ::close(cfd);
                continue;
            }
            std::unordered_map<std::string, std::pair<size_t, size_t>> top_fields;
            const bool parsed_top = muse::json_fsm::JsonValue::scan_top_level_fields(body, top_fields);
            auto field_num = [&](const std::string& key, double def) -> double {
                if (parsed_top) {
                    auto it = top_fields.find(key);
                    if (it == top_fields.end()) return def;
                    const char* p = body.c_str() + it->second.first;
                    char* ep = nullptr;
                    double v = std::strtod(p, &ep);
                    return (ep == p) ? def : v;
                }
                return extract_num(body, key, def);
            };
            auto field_bool = [&](const std::string& key, bool def) -> bool {
                if (parsed_top) {
                    auto it = top_fields.find(key);
                    if (it == top_fields.end()) return def;
                    const size_t n = it->second.second - it->second.first;
                    if (n == 4 && std::memcmp(body.data() + it->second.first, "true", 4) == 0) return true;
                    if (n == 5 && std::memcmp(body.data() + it->second.first, "false", 5) == 0) return false;
                    return def;
                }
                return extract_bool(body, key, def);
            };
            auto field_int_array = [&](const std::string& key) -> std::vector<int32_t> {
                if (!parsed_top) return extract_int_array(body, key);
                std::vector<int32_t> out;
                auto it = top_fields.find(key);
                if (it == top_fields.end()) return out;
                const size_t s = it->second.first, e = it->second.second;
                if (e <= s + 1 || body[s] != '[' || body[e - 1] != ']') return out;
                const char* p = body.c_str() + s + 1;
                const char* end = body.c_str() + e - 1;
                while (p < end) {
                    while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
                    if (p >= end) break;
                    char* ep = nullptr;
                    long v = std::strtol(p, &ep, 10);
                    if (ep == p) break;
                    out.push_back(static_cast<int32_t>(v));
                    p = ep;
                }
                return out;
            };

            auto ptoks = field_int_array("prompt_tokens");
            if (ptoks.empty()) {
                send_str(cfd, http_json(400, "Bad Request", "{\"error\":\"prompt_tokens must be a non-empty int array\"}"));
                ::close(cfd);
                continue;
            }
            auto stop_ids = field_int_array("stop_token_ids");
            muse::SamplingParams sp;
            sp.max_tokens  = std::max(1, static_cast<int>(field_num("max_tokens", 1024)));
            sp.temperature = static_cast<float>(field_num("temperature", 0.0));
            sp.top_k       = static_cast<int>(field_num("top_k", 64));
            sp.top_p       = static_cast<float>(field_num("top_p", 0.95));
            sp.min_p       = static_cast<float>(field_num("min_p", 0.0));
            sp.seed        = static_cast<uint64_t>(field_num("seed", 42));
            // null means the default. Below 0.01 a repetition penalty can overflow the scores.
            std::string bad_penalty;
            auto read_penalty = [&](const char* key, double lo, double hi, float& v) {
                auto it = top_fields.find(key);
                if (it == top_fields.end() || body.compare(it->second.first, 4, "null") == 0 || read_num_in(body, it->second.first, lo, hi, v)) return;
                char msg[120];
                std::snprintf(msg, sizeof(msg), "%s must be a number from %g to %g%s", key, lo, hi, lo > 0 ? ", or 0 for off" : "");
                bad_penalty = msg;
            };
            read_penalty("repetition_penalty", 0.01, 100, sp.repetition_penalty);
            if (sp.repetition_penalty == 0.0f) sp.repetition_penalty = 1.0f;
            read_penalty("presence_penalty", -2, 2, sp.presence_penalty);
            read_penalty("frequency_penalty", -2, 2, sp.frequency_penalty);
            if (!bad_penalty.empty()) {
                send_str(cfd, http_json(400, "Bad Request", "{\"error\":\"" + bad_penalty + "\"}"));
                ::close(cfd);
                continue;
            }
            sp.draw_scale  = static_cast<float>(field_num("draw_scale", 0.7));
            sp.ignore_eos  = field_bool("ignore_eos", false);

            const bool stream_sse   = field_bool("stream", false);
            const bool clear_cache  = field_bool("clear_cache", false);
            const bool req_dflash2  = field_bool("enable_dflash2", default_dflash2);

            // Optional JSON Schema / json_object constrained decoding via response_format
            std::string rf_raw;
            if (parsed_top) {
                auto rf_it = top_fields.find("response_format");
                if (rf_it != top_fields.end()) {
                    rf_raw.assign(body, rf_it->second.first, rf_it->second.second - rf_it->second.first);
                }
            } else {
                muse::json_fsm::JsonValue::extract_top_level_field(body, "response_format", rf_raw);
            }
            std::shared_ptr<const muse::json_fsm::CompiledSchema> req_schema;
            if (!rf_raw.empty()) {
                muse::json_fsm::CompiledSchema parsed_schema;
                bool rf_active = false;
                std::string rf_err;
                if (!muse::json_fsm::CompiledSchema::compile_from_response_format(rf_raw, parsed_schema, rf_active, &rf_err)) {
                    send_str(cfd, http_json(400, "Bad Request", "{\"error\":\"invalid response_format: " + json_escape(rf_err) + "\"}"));
                    ::close(cfd);
                    continue;
                }
                if (rf_active) {
                    req_schema = std::make_shared<const muse::json_fsm::CompiledSchema>(std::move(parsed_schema));
                }
            }

            auto bind_fsm_locked = [&]() {
                if (!req_schema) return;
                if (!ensure_vocab_locked()) return;
                auto it = schema_cache.find(req_schema->schema_id);
                std::shared_ptr<const muse::json_fsm::CompiledSchema> cached_schema;
                if (it != schema_cache.end()) {
                    cached_schema = it->second;
                } else {
                    if (schema_cache.size() >= 256) schema_cache.clear();
                    schema_cache.emplace(req_schema->schema_id, req_schema);
                    cached_schema = req_schema;
                }
                std::vector<int32_t> all_stops = stop_ids;
                for (int e : eng.config().eos_token_ids) all_stops.push_back(static_cast<int32_t>(e));
                auto fsm_sess = std::make_shared<muse::json_fsm::MuseConstrainedSession>(
                    compiled_vocab, cached_schema, &bitmask_lru, ptoks, all_stops);
                sp.logit_mask_fn = [fsm_sess](const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset) {
                    fsm_sess->next_mask(generated, allowed_bitset);
                };
            };

            auto is_custom_stop = [&](int32_t t) -> bool {
                return !stop_ids.empty() && std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
            };

            auto context_full = [&](const muse::GenerateResult& r) -> bool {
                return r.max_tokens < sp.max_tokens && static_cast<int>(r.tokens.size()) >= r.max_tokens;
            };

            muse::GenerateResult res;
            std::string gerr;
            bool ok = false;

            if (stream_sse) {
                const std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\n"
                    "Connection: close\r\n\r\n";
                bool client_alive = send_str(cfd, sse_hdr);
                {
                    std::lock_guard<std::mutex> lk(eng_mu);
                    bind_fsm_locked();
                    eng.set_dflash2_enabled(req_dflash2);
                    if (clear_cache) eng.clear_kv_cache();
                    ok = eng.generate(ptoks, sp, res, [&](int32_t tok, bool /*fin*/) -> bool {
                        advance();
                        if (!client_alive) return false;
                        char line[96];
                        std::snprintf(line, sizeof(line), "data: {\"t\":%d}\n\n", tok);
                        if (!send_str(cfd, line)) {
                            client_alive = false;
                            return false;
                        }
                        if (is_custom_stop(tok)) return false;
                        return true;
                    }, &gerr);
                    eng.set_dflash2_enabled(default_dflash2);
                }
                if (client_alive) {
                    std::ostringstream os;
                    if (!ok) {
                        os << "data: {\"error\":\"" << json_escape(gerr) << "\"}\n\ndata: [DONE]\n\n";
                    } else {
                        os << "data: {\"done\":true"
                           << ",\"prompt_tokens\":" << res.prompt_tokens
                           << ",\"cached_tokens\":" << res.cached_tokens
                           << ",\"completion_tokens\":" << res.tokens.size()
                           << ",\"context_full\":" << (context_full(res) ? "true" : "false")
                           << ",\"ttft_ms\":" << res.ttft_ms
                           << ",\"decode_ms\":" << res.decode_ms
                           << ",\"prefill_tps\":" << res.prefill_tps
                           << ",\"decode_tps\":" << res.decode_tps
                           << ",\"avg_accept_len\":" << res.spec.avg_accept_len
                           << ",\"avg_draft_ms\":" << res.spec.avg_draft_ms
                           << ",\"avg_verify_ms\":" << res.spec.avg_verify_ms
                           << ",\"tree_hits\":" << res.spec.tree_hits
                           << ",\"lookup_accepted\":" << res.spec.lookup_accepted
                           << "}\n\ndata: [DONE]\n\n";
                    }
                    send_str(cfd, os.str());
                }
            } else {
                {
                    std::lock_guard<std::mutex> lk(eng_mu);
                    bind_fsm_locked();
                    eng.set_dflash2_enabled(req_dflash2);
                    if (clear_cache) eng.clear_kv_cache();
                    ok = eng.generate(ptoks, sp, res, [&](int32_t tok, bool) {
                        advance();
                        return !is_custom_stop(tok);
                    }, &gerr);
                    eng.set_dflash2_enabled(default_dflash2);
                }
                if (!ok) {
                    send_str(cfd, http_json(500, "Error", "{\"error\":\"" + json_escape(gerr) + "\"}"));
                } else {
                    std::ostringstream os;
                    os << "{\"tokens\":[";
                    for (size_t i = 0; i < res.tokens.size(); ++i) os << (i ? "," : "") << res.tokens[i];
                    os << "],\"prompt_tokens\":" << res.prompt_tokens
                       << ",\"cached_tokens\":" << res.cached_tokens
                       << ",\"completion_tokens\":" << res.tokens.size()
                       << ",\"context_full\":" << (context_full(res) ? "true" : "false")
                       << ",\"ttft_ms\":" << res.ttft_ms
                       << ",\"decode_ms\":" << res.decode_ms
                       << ",\"prefill_tps\":" << res.prefill_tps
                       << ",\"decode_tps\":" << res.decode_tps
                       << ",\"avg_accept_len\":" << res.spec.avg_accept_len
                       << ",\"avg_draft_ms\":" << res.spec.avg_draft_ms
                       << ",\"avg_verify_ms\":" << res.spec.avg_verify_ms
                       << ",\"tree_hits\":" << res.spec.tree_hits
                       << ",\"lookup_accepted\":" << res.spec.lookup_accepted
                       << "}";
                    send_str(cfd, http_json(200, "OK", os.str()));
                }
            }
        } else {
            send_str(cfd, http_json(404, "Not Found", "{\"error\":\"not found\"}"));
        }
        ::close(cfd);
    }
    acceptor.join();
    {
        std::lock_guard<std::mutex> lk(inbox.mu);
        inbox.health = {};
    }
    ::close(lfd);
    return 0;
}
