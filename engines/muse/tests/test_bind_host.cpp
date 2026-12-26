// CPU check of muse_server: --host must never quietly open the server to the whole network.
//   g++ -std=c++17 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_bind_host.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -lpthread -o /tmp/t && /tmp/t
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define main muse_server_main
#include "../src/muse_server.cpp"
#undef main
#include <sys/wait.h>

namespace muse { // stand-in engine, never asked for a token
MuseEngine::~MuseEngine() { std::_Exit(0); }
bool MuseEngine::init(const EngineOptions&, std::string*) { return true; }
}

static bool reachable(uint32_t ip, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(ip);
    const bool ok = ::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0;
    ::close(fd);
    return ok;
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
    const int port = ntohs(a.sin_port);
    auto start = [&](const char* host) {
        const pid_t pid = ::fork();
        if (pid) return pid;
        const std::string p = std::to_string(port);
        const char* av[] = {"muse_server", "--model", "x", "--host", host, "--port", p.c_str()};
        std::_Exit(muse_server_main(7, const_cast<char**>(av)));
    };
    int fails = 0, st = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s: %s\n", ok ? "ok" : "FAIL", what); std::fflush(stdout); fails += !ok; };

    pid_t pid = start("localhost");
    for (int i = 0; i < 100 && !reachable(INADDR_LOOPBACK, port); ++i) ::usleep(50000);
    check(reachable(INADDR_LOOPBACK, port), "--host localhost answers on 127.0.0.1");
    check(!reachable(INADDR_LOOPBACK + 1, port), "and on no other address"); // 127.0.0.2 stands for any other one
    ::kill(pid, SIGKILL);
    ::waitpid(pid, nullptr, 0);

    pid = start("no-such-address");
    ::usleep(1000000);
    check(::waitpid(pid, &st, WNOHANG) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 1, "an unknown name is refused");
    ::kill(pid, SIGKILL);
    return fails != 0;
}
