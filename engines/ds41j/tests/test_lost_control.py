#!/usr/bin/env python3
"""CPU test: an engine that misses a control message stops instead of going on with a plan of its own.

    python3 engines/ds41j/tests/test_lost_control.py"""
from pathlib import Path
import re, subprocess as sp, tempfile

src = (Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()

# Every send or receive has to go through the checked helpers. The startup settings are checked where they are sent.
raw = [x.strip() for x in src.splitlines() if re.search(r"comm_\.(bcast_ctrl|bcast_step|send_step)\(", x)
       and "if (!comm_." not in x and "need_sync(comm_." not in x]
assert not raw, f"{len(raw)} control messages without a check, the first: {raw[0]}"

helpers = src[src.index("void Engine::need_sync("):src.index("bool Engine::answer_next()")]
main = r'''
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
[[noreturn]] static void die(const char* f, ...) { va_list a; va_start(a, f); std::vprintf(f, a); std::fflush(stdout); std::_Exit(7); }
struct Comm {
    bool ok, pcie;
    bool is_pcie_p2p() const { return pcie; }
    bool bcast_ctrl(void*, size_t) { return ok; }
    bool bcast_step(void*, size_t) { return ok; }
};
struct Engine {
    Comm comm_; struct { int rank; } weights_;
    void need_sync(bool ok); void sync_ctrl(void*, size_t); void sync_step(void*, size_t);
};
''' + helpers + r'''
int main(int, char** v) {
    Engine e{{v[1][0] == '1', v[2][0] == '1'}, {1}};
    int x = 0;
    if (v[3][0] == 's') e.sync_step(&x, 4); else e.sync_ctrl(&x, 4);
}
'''
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(main)
    sp.run(["g++", "-std=c++17", f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
    for ok, pcie, want in (("1", "0", 0), ("0", "0", 7), ("0", "1", 0)):
        for kind in ("ctrl", "step"):
            r = sp.run([f"{d}/t", ok, pcie, kind], capture_output=True, text=True)
            assert r.returncode == want and ("Rank 1" in r.stdout) == (want == 7), (ok, pcie, kind, r)

# A worker between two steps. "shutdown" is the only end that counts as a clean one.
comm = (Path(__file__).resolve().parents[1] / "src/comm/ds41j_comm.cpp").read_text()
recv_op = comm[comm.index("bool DirectComm::recv_op("):comm.index("bool DirectComm::bcast_step(")]
once = src[src.index("janght_rc_t Engine::run_worker_once()"):src.index("} else if (op == CtrlOp::Submit) {")] + "}\n    return JANGHT_OK;\n}\n"
loop = src[src.index("int Engine::run_worker_loop()"):]
loop = loop[:loop.index("\n}\n") + 3]
main = r'''
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include "janght_capi.h"
struct Guard { void fatal(const char*, unsigned) {} };
template <bool idle = false> static bool recv_exact(int fd, void* p, size_t n, Guard* = nullptr) { return ::recv(fd, p, n, MSG_WAITALL) == (ssize_t)n; }
static void cpu_relax() {}
struct Impl { int tp4_fds[4]; int tcp_fd; Guard guard; };
struct DirectComm {
    Impl* impl_; int rank_ = 1; uint64_t mbox_seq_ = 0, wm_ = 0; bool wm_pending_ = false;
    bool mbox_on() { return true; }
    bool is_roce_tp4() { return false; }
    bool is_distributed() { return true; }
    bool mbox_take(void*, size_t) { return false; }
    bool bcast_ctrl(void* p, size_t n) { wm_pending_ = false; return recv_exact(impl_->tcp_fd, p, n); }
    void orderly_shutdown(uint32_t) {}
    bool recv_op(uint32_t*);
};
enum class CtrlOp : uint32_t { Shutdown = 77 };
struct Engine {
    DirectComm comm_; struct { int rank; } weights_{1}; bool initialized_ = true;
    janght_rc_t run_worker_once(); int run_worker_loop();
};
''' + recv_op.replace("std::chrono::seconds(60)", "std::chrono::seconds(1)") + once + loop + r'''
int main(int, char** v) {
    int fd[2]; ::socketpair(AF_UNIX, SOCK_STREAM, 0, fd);
    Impl im{}; im.tcp_fd = fd[0];
    Engine e; e.comm_.impl_ = &im;
    uint64_t before = v[1][0] == 'm' ? 1 : 0; uint32_t op = 77;   // "missing": one mailbox message goes first and never comes
    if (v[1][0] != 'l') { ::send(fd[1], &before, 8, 0); ::send(fd[1], &op, 4, 0); }
    if (v[1][0] == 'l') ::close(fd[1]);
    return e.run_worker_loop();
}
'''
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(main)
    sp.run(["g++", "-std=c++17", "-O1", "-I", Path(__file__).resolve().parents[1] / "include", f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
    for how, want in (("shutdown", 0), ("lost link", 1), ("missing message", 1)):
        try:
            got = sp.run([f"{d}/t", how], capture_output=True, timeout=20).returncode
        except sp.TimeoutExpired:
            got = "still waiting"
        assert got == want, (how, got)
print("PASS")
