#!/usr/bin/env python3
"""Run the real bootstrap functions on CPU. Only the wait interval is reduced."""
from pathlib import Path
import subprocess as sp
import tempfile

src = (Path(__file__).resolve().parents[1] / "src/comm/hy41_comm.cpp").read_text()
start = src.index("static inline void cpu_relax")
code = src[start:src.index("#ifdef HY41_HAS_IBVERBS", start)]
code = code.replace("kJoinSeconds = 300;", "kJoinSeconds = 1;")
test = r'''
#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netinet/tcp.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
constexpr int kMaxWorld = 4;
''' + code + r'''
static void check_socket(int fd) {
    timeval tv{};
    socklen_t n = sizeof(tv);
    assert(fd >= 0 && !getsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, &n));
    assert(!tv.tv_sec && !tv.tv_usec);
    close(fd);
}

int main(int argc, char** argv) {
    int n = std::stoi(argv[1]), workers = std::stoi(argv[2]);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    int probe = socket(AF_INET, SOCK_STREAM, 0);
    assert(!bind(probe, (sockaddr*)&a, len) && !getsockname(probe, (sockaddr*)&a, &len));
    close(probe);
    std::string ip = inet_ntoa(a.sin_addr), err;
    int port = ntohs(a.sin_port);
    std::vector<std::thread> peers;
    if (workers < 0) peers.emplace_back([&] {
        std::string msg;
        int fd = tcp_bootstrap_connect(1, ip, port, &msg);
        assert(fd >= 0 && send(fd, "x", 1, MSG_NOSIGNAL) == 1);
        char byte;
        assert(recv(fd, &byte, 1, 0) == 0);
        close(fd);
    });
    for (int r = 1; r <= workers; ++r) peers.emplace_back([&, r] {
        std::string msg;
        int fds[4];
        if (n == 2) check_socket(tcp_bootstrap_connect(r, ip, port, &msg));
        else {
            assert(tcp_bootstrap_tp4(r, ip, port, fds, &msg));
            check_socket(fds[0]);
        }
    });
    int fds[4] = {-1,-1,-1,-1};
    bool ok = n == 2 ? (fds[1] = tcp_bootstrap_connect(0, ip, port, &err)) >= 0
                     : tcp_bootstrap_tp4(0, ip, port, fds, &err);
    for (auto& t : peers) t.join();
    assert(ok == (n == workers+1));
    if (!ok) assert(err.find(workers < 0 ? "handshake" : "timed out") != std::string::npos);
    for (int r = 1; r < n; ++r) {
        if (ok) check_socket(fds[r]);
        else assert(fds[r] == -1);
    }
}
'''
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "join.cpp"
    path.write_text(test)
    exe = path.with_suffix("")
    sp.run(["g++", "-std=c++17", "-pthread", path, "-o", exe], check=True)
    stuck = []
    for n, workers in ((2, 1), (4, 3), (2, 0), (4, 0), (4, 2), (4, -1)):
        try:
            sp.run([exe, str(n), str(workers)], timeout=3, check=True)
        except sp.TimeoutExpired:
            stuck.append((n, workers))
    assert not stuck, ("startup still waiting", stuck)
    print("normal, absent and partial groups plus incomplete hello passed")
