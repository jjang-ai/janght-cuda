#!/usr/bin/env python3
"""CPU only: something else that connects to the startup port (port scan, health check) must not end the start.

Compiles the real startup code of each engine. Strangers connect first, then the workers: all must join, for 2 and 4 Sparks."""
from pathlib import Path
import subprocess as sp
import tempfile

ENGINES = Path(__file__).resolve().parents[2]
FILES = {"ds41j": "src/comm/ds41j_comm.cpp", "glm54": "src/comm/glm54_comm.cpp", "muse": "src/muse_comm.cpp"}
CODE = r"""
#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
constexpr int kMaxWorld = 4;
struct Tp4Guard { void attach(int, int) {} void begin(unsigned) {} void end() {} } guard;
static void cpu_relax() {}
ENGINE
template <class F> static auto tp4(F f, int rank, const std::string& ip, int port, int* fds, std::string* err) {
    if constexpr (std::is_invocable_v<F, int, const std::string&, int, int*, Tp4Guard&, std::string*>) return f(rank, ip, port, fds, guard, err);
    else return f(rank, ip, port, fds, err);
}
static bool join(int n, int rank, int port, int* fds, std::string* err) {
    if (n == 4) return tp4(tcp_bootstrap_tp4, rank, "127.0.0.1", port, fds, err);
    return (fds[1 - rank] = tcp_bootstrap_connect(rank, "127.0.0.1", port, err)) >= 0;
}
int main() {
    ::alarm(40);
    int fails = 0;
    for (int n : {2, 4}) for (const char* stranger : {"closes", "GET / HTTP/1.1\r\n\r\n", "silent"}) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof(a);
        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        ::bind(s, (sockaddr*)&a, len);
        ::getsockname(s, (sockaddr*)&a, &len);
        ::close(s);
        const int port = ntohs(a.sin_port);
        int fds[4] = {-1, -1, -1, -1}, joined = 0;
        bool ok = false;
        std::string err;
        std::thread rank0([&] { ok = join(n, 0, port, fds, &err); });
        for (s = ::socket(AF_INET, SOCK_STREAM, 0); ::connect(s, (sockaddr*)&a, len) != 0;) {
            ::close(s);
            ::usleep(10000);
            s = ::socket(AF_INET, SOCK_STREAM, 0);
        }
        if (stranger[0] == 'G') ::send(s, stranger, std::strlen(stranger), MSG_NOSIGNAL);
        if (stranger[0] == 'c') ::close(s);
        ::usleep(200000);
        std::vector<std::thread> workers;
        std::atomic<int> heard{0};
        for (int r = 1; r < n; ++r) workers.emplace_back([&, r] {
            int w[4] = {-1, -1, -1, -1};
            std::string e;
            char c = 0;
            if (!join(n, r, port, w, &e)) return;
            if (::recv(w[0], &c, 1, 0) == 1 && c == 'A' + r) ++heard;
            ::close(w[0]);
        });
        rank0.join();
        for (int r = 1; r < n; ++r) if (fds[r] >= 0) { const char c = 'A' + r; ::send(fds[r], &c, 1, MSG_NOSIGNAL); ++joined; }
        if (!ok || joined < n - 1) for (int fd : fds) if (fd >= 0) ::close(fd);
        if (stranger[0] != 'c') ::close(s);
        // Without rank 0 the workers try for 20 seconds: no need to wait for that.
        if (!ok) for (auto& t : workers) t.detach(); else for (auto& t : workers) t.join();
        const bool good = ok && heard == n - 1;
        std::printf("%s %d Sparks, stranger: %.6s%s%s\n", good ? "ok  " : "FAIL", n, stranger, err.empty() ? "" : ", ", err.c_str());
        std::fflush(stdout);
        fails += !good;
        if (!ok) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::_Exit(fails != 0);
}
"""

bad = 0
for engine, file in FILES.items():
    src = (ENGINES / engine / file).read_text()
    start = src.index("static bool send_exact(")
    code = src[start : src.index("_HAS_IBVERBS", start)].rsplit("\n", 1)[0]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.cpp").write_text("#include <atomic>\n#include <type_traits>\n" + CODE.replace("ENGINE", code))
        sp.run(["g++", "-std=c++17", "-w", "-pthread", "t.cpp", "-o", "t"], cwd=d, check=True)
        print(engine, flush=True)
        bad += sp.run([Path(d) / "t"]).returncode != 0
raise SystemExit(bad != 0)
