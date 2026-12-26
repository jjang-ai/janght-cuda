// CPU check of glm54_serve: an idle client or a long reply must not block the other clients, and SIGTERM must stop the server.
// g++ -std=c++17 -O1 -Iengines/glm54/include engines/glm54/tests/test_serve_connections.cpp -o /tmp/t -lpthread && /tmp/t
#define main glm54_serve_main
#include "../serve/glm54_serve.cpp"
#undef main

// Stand-in engine: remembers the prompt and settings and replays g_reply, one token at a time.
static std::vector<int32_t> g_reply, g_prompt;
static glm54_sample_params_t g_sp;
static int g_rc = 0, g_token_ms = 0;
static size_t g_short = 0; // a prompt this short gets a two-token reply
extern "C" {
int glm54_engine_open(const glm54_config_t*, glm54_engine_t** out) { *out = reinterpret_cast<glm54_engine_t*>(&g_rc); return 0; }
void glm54_engine_close(glm54_engine_t*) {}
int glm54_engine_generate(glm54_engine_t*, const int32_t* p, size_t n, const glm54_sample_params_t* sp,
                          glm54_token_cb_t cb, void* u, glm54_gen_stats_t* st) {
    g_prompt.assign(p, p + n);
    g_sp = *sp;
    if (g_rc) return g_rc;
    int gen = 0;
    if (n <= g_short) { cb(0, 0, u); cb(0, 1, u); st->prompt_tokens = 1; st->generated_tokens = 2; return 0; }
    for (int32_t t : g_reply) {
        if (g_token_ms) ::usleep(g_token_ms * 1000);
        ++gen;
        const bool fin = glm54::is_eos_token(t) || gen >= sp->max_tokens;
        if (cb(t, fin, u) || fin) break;
    }
    st->prompt_tokens = static_cast<uint32_t>(n);
    st->generated_tokens = static_cast<uint32_t>(gen);
    return 0;
}
}

using namespace glm54::serve;
static HfBpeTokenizer tok;
static std::mutex eng_mu;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

// A tokenizer with one token per byte plus the GLM markers.
static void load_tokenizer() {
    std::string vocab, added;
    int extra = 256, id = 300;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b != 173);
        std::string u;
        append_utf8(u, static_cast<uint32_t>(keep ? b : extra++));
        vocab += (b ? ",\"" : "\"") + json_escape(u) + "\":" + std::to_string(b);
    }
    for (const char* s : {"[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>",
                          "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}) {
        const bool special = s[0] == '[' || s[1] == '|' || s[1] == 's';
        added += "{\"id\":" + std::to_string(id++) + ",\"content\":\"" + s + "\",\"special\":" + (special ? "true" : "false") + "},";
    }
    added += "{\"id\":" + std::to_string(glm54::kEosTokenIds[0]) + ",\"content\":\"<|endoftext|>\",\"special\":true}";
    char path[] = "/tmp/glm54_tok_XXXXXX";
    ::close(::mkstemp(path));
    std::ofstream(path) << "{\"added_tokens\":[" << added << "],\"model\":{\"vocab\":{" << vocab << "},\"merges\":[]}}";
    CHECK(tok.load(path), "tokenizer did not load");
    ::unlink(path);
}
[[maybe_unused]] static void reply(const std::string& s, bool eos = true) {
    g_reply = tok.encode(s);
    if (eos) g_reply.push_back(glm54::kEosTokenIds[0]);
}
[[maybe_unused]] static std::string post(const std::string& path, const std::string& body) {
    int sv[2];
    ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { handle_client(sv[0], nullptr, tok, eng_mu, "m"); });
    const std::string r = "POST " + path + " HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(sv[1], r.data(), r.size(), 0);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(sv[1], buf, sizeof(buf), 0)) > 0;) out.append(buf, static_cast<size_t>(n));
    th.join();
    ::close(sv[1]);
    return out;
}
[[maybe_unused]] static bool has(const std::string& s, const std::string& w) { return s.find(w) != std::string::npos; }
// All text of one delta field, unescaped and joined.
[[maybe_unused]] static std::string joined(const std::string& s, const std::string& key) {
    std::string out, part;
    for (size_t p = 0; (p = s.find("\"" + key + "\":\"", p)) != std::string::npos;) {
        p += key.size() + 3;
        if (parse_jstr(s, p, part)) out += part;
    }
    return out;
}
#include <sys/wait.h>

static int dial(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    timeval tv{3, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int i = 0; i < 100 && ::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0; ++i) ::usleep(50000);
    return fd;
}
static bool healthy(int port) {
    const int fd = dial(port);
    const std::string q = "GET /health HTTP/1.1\r\n\r\n";
    ::send(fd, q.data(), q.size(), 0);
    char buf[512];
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    ::close(fd);
    return n > 0 && has(std::string(buf, static_cast<size_t>(n)), "\"ok\"");
}

// Seconds until a short request is answered, or -1.
static double ask_short(int port, int limit) {
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = dial(port);
    timeval tv{limit, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const std::string body = R"({"prompt":"a"})";
    const std::string q = "POST /v1/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(fd, q.data(), q.size(), 0);
    char buf[512];
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    ::close(fd);
    return n > 0 ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : -1.0;
}

int main() {
    load_tokenizer();
    // A free port: bind to 0, read the number, let the server have it.
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
    ::close(fd);
    const int port = ntohs(a.sin_port);

    char path[] = "/tmp/glm54_tok_XXXXXX";
    ::close(::mkstemp(path));
    std::ofstream(path) << R"({"model":{"vocab":{"a":0},"merges":[]}})";
    auto start = [&](const char* host = "127.0.0.1") {
        const pid_t pid = ::fork();
        if (pid != 0) return pid;
        g_reply.assign(600, 0); // a 6 s reply
        g_token_ms = 10;
        std::string p = std::to_string(port);
        const char* av[] = {"glm54_serve", "--pack", "x", "--tokenizer", path, "--host", host, "--port", p.c_str()};
        ::_exit(glm54_serve_main(9, const_cast<char**>(av)));
    };
    // --host must never quietly open the server to the whole network.
    pid_t pid = start("localhost");
    CHECK(healthy(port), "--host localhost does not answer");
    const int other = ::socket(AF_INET, SOCK_STREAM, 0);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK + 1); // 127.0.0.2 stands for any other address of this machine
    CHECK(::connect(other, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0, "--host localhost listens on every address");
    ::close(other);
    ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0);
    pid = start("no-such-address");
    ::usleep(1000000);
    int refused = 0;
    CHECK(::waitpid(pid, &refused, WNOHANG) == pid && WIFEXITED(refused) && WEXITSTATUS(refused) == 1, "an unknown --host is not refused");
    ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0);

    pid = start();
    auto stops = [&](const char* when) {
        ::kill(pid, SIGTERM);
        int st = 0, waited = 0;
        while (::waitpid(pid, &st, WNOHANG) == 0 && waited++ < 40) ::usleep(100000);
        CHECK(waited < 40 && WIFEXITED(st) && WEXITSTATUS(st) == 0, "still running 4 s after SIGTERM %s", when);
        if (waited >= 40) { ::kill(pid, SIGKILL); ::waitpid(pid, &st, 0); }
    };
    CHECK(healthy(port), "server did not start");
    const int idle = dial(port); // connects and says nothing, like a browser's spare connection
    ::usleep(100000);
    CHECK(healthy(port), "/health not answered while another client is idle");
    ::close(idle);
    // 300 MB of request: refused after 32 MiB, not kept in memory.
    const int big = dial(port);
    const std::string head = "POST /v1/completions HTTP/1.1\r\nContent-Length: 300000000\r\n\r\n", mb(1000000, ' ');
    ::send(big, head.data(), head.size(), 0);
    for (int i = 0; i < 300 && ::send(big, mb.data(), mb.size(), MSG_NOSIGNAL) > 0; ++i) {}
    char got[64] = {};
    ::recv(big, got, sizeof(got) - 1, 0);
    ::close(big);
    CHECK(has(got, "HTTP/1.1 413"), "a request of 300 MB got: %s", got);
    std::ifstream status("/proc/" + std::to_string(pid) + "/status");
    for (std::string line; std::getline(status, line);)
        if (line.rfind("VmHWM:", 0) == 0) CHECK(std::stol(line.substr(6)) < 150 * 1024, "held in memory: %s", line.c_str());
    const int busy = dial(port);
    const std::string body = R"({"stream":true,"prompt":"a"})";
    const std::string q = "POST /v1/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(busy, q.data(), q.size(), 0);
    ::usleep(100000);
    CHECK(healthy(port), "/health not answered while a reply is being written");
    stops("while a reply is being written");
    ::close(busy);
    pid = start();
    CHECK(healthy(port), "server did not start again");
    stops("while idle");
    pid = start();
    CHECK(healthy(port), "server did not start again");
    const int silent = dial(port); // the server waits up to 30 s for its request
    ::usleep(100000);
    stops("while a client is silent");
    ::close(silent);

    // A client that left, then one that stopped reading: the next request must get its turn.
    ::setenv("GLM54_SSE_PACE_MS", "0", 1);
    g_short = 1;
    auto start_long = [&](int tokens, int ms) {
        const pid_t p2 = ::fork();
        if (p2 != 0) return p2;
        g_reply.assign(static_cast<size_t>(tokens), 0);
        g_token_ms = ms;
        std::string p = std::to_string(port);
        const char* av[] = {"glm54_serve", "--pack", "x", "--tokenizer", path, "--host", "127.0.0.1", "--port", p.c_str()};
        ::_exit(glm54_serve_main(9, const_cast<char**>(av)));
    };
    auto ask_long = [&](const char* b) {
        const int c = dial(port);
        const std::string bs = b, r = "POST /v1/completions HTTP/1.1\r\nContent-Length: " + std::to_string(bs.size()) + "\r\n\r\n" + bs;
        ::send(c, r.data(), r.size(), 0);
        return c;
    };
    pid = start_long(2000, 10); // 20 s
    CHECK(healthy(port), "server did not start again");
    const int left = ask_long(R"({"prompt":"aaaa","max_tokens":2000})");
    ::usleep(300000);
    ::close(left);
    double t = ask_short(port, 5);
    CHECK(t >= 0 && t < 2, "a client that left still holds the engine (%.1f s)", t);
    ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0);
    g_client_timeout_sec = 2;
    pid = start_long(200000, 0);
    CHECK(healthy(port), "server did not start again");
    const int mute = ask_long(R"({"stream":true,"prompt":"aaaa","max_tokens":200000})");
    ::usleep(1000000);
    t = ask_short(port, g_client_timeout_sec + 10);
    CHECK(t >= 0, "a client that stopped reading holds the engine");
    ::close(mute);
    ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0);
    ::unlink(path);
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
