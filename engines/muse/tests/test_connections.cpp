// CPU check of muse_server: a silent client blocks nobody, half a request gets no answer,
// a huge one is not kept in memory, and neither are many large ones that wait for a long answer.
//   g++ -std=c++17 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_connections.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -lpthread -o /tmp/t && /tmp/t
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define main muse_server_main
#include "../src/muse_server.cpp"
#undef main
#include <fstream>
#include <sys/wait.h>

static int g_asked = 0;
namespace muse { // stand-in engine
MuseEngine::~MuseEngine() { std::_Exit(0); }
bool MuseEngine::init(const EngineOptions&, std::string*) { return true; }
bool MuseEngine::generate(const std::vector<int32_t>& p, const SamplingParams&, GenerateResult& res,
                          TokenCallback, std::string*) {
    ++g_asked;
    if (p.size() == 5) ::sleep(4); // a long answer
    res.tokens = {static_cast<int32_t>(p.size()), g_asked};
    return true;
}
// alive(), by its symbol so that this also builds where the class doesn't have it.
extern "C" bool _ZNK4muse4comm10DirectComm5aliveEv(const void*) { return true; }
}

static int port = 0;
static int dial() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    timeval tv{8, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int i = 0; i < 100 && ::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0; ++i) ::usleep(50000);
    return fd;
}
static std::string answer(int fd) {
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) out.append(buf, static_cast<size_t>(n));
    ::close(fd);
    return out;
}
static std::string ask(const std::string& q) {
    const int fd = dial();
    ::send(fd, q.data(), q.size(), MSG_NOSIGNAL);
    return answer(fd);
}
static std::string post(const std::string& body, size_t length) {
    return "POST /v1/token_completions HTTP/1.1\r\nContent-Length: " + std::to_string(length) + "\r\n\r\n" + body;
}

static void send_all(int fd, const std::string& s) {
    for (size_t n = 0; n < s.size();) {
        const ssize_t k = ::send(fd, s.data() + n, s.size() - n, MSG_NOSIGNAL);
        if (k <= 0) break;
        n += static_cast<size_t>(k);
    }
}

int main() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0); // a free port: bind to 0, read the number, let the server have it
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    ::bind(fd, reinterpret_cast<sockaddr*>(&a), len);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
    ::close(fd);
    port = ntohs(a.sin_port);
    const pid_t pid = ::fork();
    if (pid == 0) {
        const std::string p = std::to_string(port);
        const char* av[] = {"muse_server", "--model", "x", "--host", "127.0.0.1", "--port", p.c_str()};
        std::_Exit(muse_server_main(7, const_cast<char**>(av)));
    }
    int fails = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s: %s\n", ok ? "ok" : "FAIL", what); std::fflush(stdout); fails += !ok; };
    const std::string health = "GET /health HTTP/1.1\r\n\r\n", body = "{\"prompt_tokens\":[1,2,3],\"max_tokens\":4}";
    check(ask(health).find("200 OK") != std::string::npos, "the server answers");

    const int silent = dial();
    ::usleep(200000);
    check(ask(health).find("200 OK") != std::string::npos, "and also while another client is silent");
    ::close(silent);
    ::usleep(200000);

    const int half = dial();
    const std::string q = post(body, body.size() + 10);
    ::send(half, q.data(), q.size(), 0);
    ::shutdown(half, SHUT_WR);
    check(answer(half).empty(), "half a request gets no answer");
    check(ask(post(body, body.size())).find("[3,1]") != std::string::npos, "a whole one does, as the engine's first");
    const int closed = dial();
    send_all(closed, post(body, body.size()));
    ::shutdown(closed, SHUT_WR);
    check(answer(closed).find("[3,2]") != std::string::npos, "and so does one whose client only closed its sending side");

    const int big = dial();
    const std::string head = post("", 300000000), mb(1000000, ' ');
    ::send(big, head.data(), head.size(), 0);
    for (int i = 0; i < 300 && ::send(big, mb.data(), mb.size(), MSG_NOSIGNAL) > 0; ++i) {}
    check(answer(big).find("413") != std::string::npos, "a request of 300 MB is refused");
    std::ifstream status("/proc/" + std::to_string(pid) + "/status");
    long peak = 0;
    for (std::string line; std::getline(status, line);) if (line.rfind("VmHWM:", 0) == 0) peak = std::stol(line.substr(6)) / 1024;
    check(peak > 0 && peak < 150, "and not held in memory");

    const std::string busy_body = "{\"prompt_tokens\":[1,2,3,4,5]}";
    const auto full_house = [&](std::vector<int>& queue) { // a long answer, and as many small requests as may wait
        const int c = dial();
        send_all(c, post(busy_body, busy_body.size()));
        ::usleep(200000);
        for (int i = 0; i < 64; ++i) send_all(queue.emplace_back(dial()), post(body, body.size()));
        ::usleep(200000);
        return c;
    };
    std::vector<int> queue, large_ones;
    const int first = full_house(queue);
    const std::string mb24 = post(body + std::string((24u << 20) - body.size(), ' '), 24u << 20);
    for (int i = 0; i < 12; ++i) send_all(large_ones.emplace_back(dial()), mb24); // refused, but these don't hang up
    ::usleep(100000);
    std::ifstream after("/proc/" + std::to_string(pid) + "/status");
    for (std::string line; std::getline(after, line);) if (line.rfind("VmHWM:", 0) == 0) peak = std::stol(line.substr(6)) / 1024;
    std::printf("12 refused requests of 24 MiB: server at most %ld MiB\n", peak);
    check(peak < 200, "refused requests don't stay in memory");
    for (const int c : large_ones) check(answer(c).find(" 503 ") != std::string::npos, "each is told so");
    for (const int c : queue) {
        const linger now{1, 0}; // closes with a reset
        ::setsockopt(c, SOL_SOCKET, SO_LINGER, &now, sizeof(now));
        ::close(c);
    }
    ::usleep(100000);
    check(ask(post(body, body.size())).find("[3,4]") != std::string::npos, "waiting clients that reset the connection make room at once");
    ::close(first);

    const int busy = dial();
    send_all(busy, post(busy_body, busy_body.size()));
    ::usleep(300000);
    // 32 MiB with its header, so that four of them are exactly all the server holds.
    const size_t rest = (32u << 20) - post("", 32u << 20).size();
    const std::string large = post(body + std::string(rest - body.size(), ' '), rest);
    std::vector<int> waiting;
    int refused = 0;
    for (int i = 0; i < 20; ++i) {
        const int c = dial();
        send_all(c, large);
        char buf[64] = {};
        ::usleep(20000);
        if (::recv(c, buf, sizeof(buf) - 1, MSG_DONTWAIT) > 0 && std::string(buf).find(" 503 ") != std::string::npos) ++refused, ::close(c);
        else waiting.push_back(c);
    }
    std::ifstream again("/proc/" + std::to_string(pid) + "/status");
    for (std::string line; std::getline(again, line);) if (line.rfind("VmHWM:", 0) == 0) peak = std::stol(line.substr(6)) / 1024;
    std::printf("beside a long answer: %d of 20 requests of 32 MiB refused, server at most %ld MiB\n", refused, peak);
    check(refused >= 14 && peak < 400, "a busy server refuses what it can't hold");
    for (const int c : waiting) ::close(c);
    ::usleep(100000);
    check(ask(post(body, body.size())).find("[3,6]") != std::string::npos, "the ones that left make room, and aren't answered");
    ::close(busy);

    const int last = dial(); // silent again: it must not hold up the stop
    ::usleep(200000);
    ::kill(pid, SIGTERM);
    int waited = 0;
    while (::waitpid(pid, nullptr, WNOHANG) == 0 && ++waited < 30) ::usleep(100000);
    check(waited < 30, "SIGTERM stops the server");
    if (waited >= 30) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); }
    ::close(last);
    return fails != 0;
}
