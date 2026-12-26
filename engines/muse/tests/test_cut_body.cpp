// CPU check of muse_server: a request that arrives only in part (Content-Length too short or missing) gets a 400, not an answer.
//   g++ -std=c++17 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_cut_body.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -lpthread -o /tmp/t && /tmp/t
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define main muse_server_main
#include "../src/muse_server.cpp"
#undef main

namespace muse { // stand-in engine
MuseEngine::~MuseEngine() { std::_Exit(0); }
bool MuseEngine::init(const EngineOptions&, std::string*) { return true; }
bool MuseEngine::generate(const std::vector<int32_t>&, const SamplingParams&, GenerateResult& res, TokenCallback, std::string*) {
    res.tokens = {7};
    return true;
}
// alive(), by its symbol so that this also builds where the class doesn't have it.
extern "C" bool _ZNK4muse4comm10DirectComm5aliveEv(const void*) { return true; }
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
    const pid_t pid = ::fork();
    if (pid == 0) {
        const std::string p = std::to_string(ntohs(a.sin_port));
        const char* av[] = {"muse_server", "--model", "x", "--host", "127.0.0.1", "--port", p.c_str()};
        std::_Exit(muse_server_main(7, const_cast<char**>(av)));
    }
    const std::string body = "{\"note\":\"brackets ]} and \\\" in a text\",\"prompt_tokens\":[1,2,3],\"max_tokens\":4}";
    auto status = [&](const std::string& length) {
        const int c = ::socket(AF_INET, SOCK_STREAM, 0);
        for (int i = 0; i < 100 && ::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0; ++i) ::usleep(50000);
        const std::string q = "POST /v1/token_completions HTTP/1.1\r\n" + length + "\r\n" + body;
        ::send(c, q.data(), q.size(), MSG_NOSIGNAL);
        char buf[64] = {};
        ::recv(c, buf, sizeof(buf) - 1, 0);
        ::close(c);
        return std::atoi(buf + 9);
    };
    int fails = 0;
    auto check = [&](int got, int want, const char* what) { std::printf("%s: %s: %d\n", got == want ? "ok" : "FAIL", what, got); fails += got != want; };
    check(status("Content-Length: " + std::to_string(body.size()) + "\r\n"), 200, "a whole request");
    check(status("Content-Length: " + std::to_string(body.size() - 3) + "\r\n"), 400, "the length is 3 too short");
    check(status(""), 400, "no length");
    ::kill(pid, SIGKILL);
    return fails != 0;
}
