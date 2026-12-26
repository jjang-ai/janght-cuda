#!/usr/bin/env python3
"""Four Sparks send control messages of 4 KiB and more (prompts, JSON masks) through exchange slot 0. The GPU may still be copying the
last exchange out of that slot: the ring only says that the network is done. Runs the engine's own bcast_ctrl and tp4_bcast_host_r0
for four ranks on a CPU (g++ only), with memcpy as the network and a GPU whose copy runs when the host waits for it, or later."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = r'''
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/socket.h>
#include <thread>
#include <vector>
#define DS41J_HAS_IBVERBS 1
constexpr int kPeerCw = 0, kPeerCcw = 1, kPeerOpp = 2, kWorld = 4;
constexpr size_t kBuf = 1 << 16;
enum class Tp4BufKind { SendCw, SendCcw, RecvCw, RecvCcw };

// The part of the GPU's work that is still queued when the network reports the last exchange done.
thread_local std::function<void()> gpu_queue;
static void gpu_run() { if (gpu_queue) { gpu_queue(); gpu_queue = nullptr; } }
using cudaError_t = int; constexpr int cudaSuccess = 0;
static int cudaDeviceSynchronize() { gpu_run(); return cudaSuccess; }

struct Buffers { std::vector<uint8_t> send = std::vector<uint8_t>(kBuf), recv[3] = {send, send, send}; } mem[kWorld];
struct Tp4Rail { std::atomic<int> hop[4]{}; } cw_of[kWorld], ccw_of[kWorld];
static bool send_exact(int fd, const void* p, size_t n) { return ::send(fd, p, n, 0) == static_cast<ssize_t>(n); }
static bool recv_exact(int fd, void* p, size_t n) { return ::recv(fd, p, n, MSG_WAITALL) == static_cast<ssize_t>(n); }
struct Guard {
    void begin(unsigned) {} void end() {}
    [[noreturn]] void fatal(const char* why, unsigned = 0) { std::printf("FAIL %s\n", why); std::exit(1); }
};
struct DirectComm {
    struct Impl {
        int me; Tp4Rail *cw_rails, *ccw_rails; int tp4_cw_n = 1, tp4_ccw_n = 1, tp4_fds[kWorld]{}; Guard guard;
        // An RDMA write lands in the neighbour's memory, then its arrival can be seen there.
        bool tp4_post_dir(Tp4Rail* dr, int, Tp4BufKind kind, int, size_t src, int, int peer, size_t dst, size_t n, unsigned hop, bool = false, bool = true) {
            const bool cw = dr == cw_rails; const int to = (me + (cw ? 1 : 3)) & 3; auto& b = mem[me];
            const auto& from = kind == Tp4BufKind::RecvCw ? b.recv[kPeerCw] : kind == Tp4BufKind::RecvCcw ? b.recv[kPeerCcw] : b.send;
            std::memcpy(mem[to].recv[peer].data() + dst, from.data() + src, n);
            (cw ? ccw_of : cw_of)[to].hop[hop].fetch_add(1, std::memory_order_release);
            return true;
        }
        bool tp4_wait_hop(Tp4Rail* dr, int, size_t, unsigned hop, bool) {
            while (dr->hop[hop].load(std::memory_order_acquire) == 0) std::this_thread::yield();
            dr->hop[hop].fetch_sub(1); return true;
        }
        bool tp4_drain_sends(Tp4Rail*, int) { return true; }
        bool tp4_drain_all_sends() { return true; }
'''
MID = r'''
    };
    struct Pcie { bool host_bcast_ctrl(int, void*, size_t) { return false; } }* pcie_group_ = nullptr;
    int world_size_ = kWorld, rank_ = 0; Impl* impl_ = nullptr; bool ring_active_ = true, wm_pending_ = false, rdma_steps = true;
    uint64_t mbox_seq_ = 0, wm_ = 0, ctrl_tcp_ = 0; size_t buf_bytes_ = kBuf; void *h_send_[2]{}, *h_tp4_recv_[2][3]{};
    bool is_pcie_p2p() const { return false; } bool is_roce_tp4() const { return true; } bool mbox_on() const { return rdma_steps; }
    bool ring_wait_idle() { return true; }                                     // the network is done, the GPU's copy is not
    bool tcp_send_all(const void*, size_t) { return false; } bool tcp_recv_all(void*, size_t) { return false; }
    bool bcast_ctrl(void* buf, size_t nbytes);
};
'''
MAIN = r'''
int main() {
    int link[kWorld][2], bad = 0;
    for (int r = 1; r < kWorld; ++r) if (::socketpair(AF_UNIX, SOCK_STREAM, 0, link[r])) return 2;
    for (bool steps : {true, false}) for (size_t n : {size_t{64}, size_t{4092}, size_t{4096}, size_t{16384}, 3 * kBuf + 20}) {
        std::vector<uint8_t> msg(n); for (size_t i = 0; i < n; ++i) msg[i] = static_cast<uint8_t>(i * 7 + (i >> 8) + 1);
        std::atomic<int> lost{0}, wrong{0}; std::vector<std::thread> ranks;
        for (int r = 0; r < kWorld; ++r) for (int p = 0; p < 3; ++p) std::fill(mem[r].recv[p].begin(), mem[r].recv[p].end(), uint8_t(0x40 + p));
        for (int r = 0; r < kWorld; ++r) ranks.emplace_back([&, r] {
            DirectComm::Impl im{}; im.me = r; im.cw_rails = &cw_of[r]; im.ccw_rails = &ccw_of[r];
            if (r) im.tp4_fds[0] = link[r][1]; else for (int p = 1; p < kWorld; ++p) im.tp4_fds[p] = link[p][0];
            DirectComm c; c.rank_ = r; c.impl_ = &im; c.rdma_steps = steps; c.h_send_[0] = mem[r].send.data();
            for (int p = 0; p < 3; ++p) c.h_tp4_recv_[0][p] = mem[r].recv[p].data();
            std::vector<uint8_t> got[3], buf = r ? std::vector<uint8_t>(n) : msg;
            gpu_queue = [&] { for (int p = 0; p < 3; ++p) got[p] = mem[r].recv[p]; };
            c.bcast_ctrl(buf.data(), n);
            gpu_run();
            for (int p = 0; p < 3; ++p) for (uint8_t v : got[p]) if (v != 0x40 + p) { ++lost; break; }
            wrong += buf != msg;
        });
        for (auto& t : ranks) t.join();
        if (lost || wrong) std::printf("FAIL %zu-byte message: %d received exchanges overwritten before the GPU had them, %d ranks got a wrong message\n", n, lost.load(), wrong.load()), ++bad;
    }
    if (!bad) std::printf("ok: control messages arrive whole and leave the last exchange alone\n");
    return bad != 0;
}
'''


def function(text, head):
    start = text.index(head); i = text.index("{", start); depth = 0
    while True:
        depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if not depth: return text[start:i] + "\n"


def main():
    with open(f"{HERE}/../src/comm/ds41j_comm.cpp") as f: text = f.read()
    code = HEAD + function(text, "    bool tp4_bcast_host_r0(") + MID + function(text, "bool DirectComm::bcast_ctrl(") + MAIN
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/t.cpp", "w") as f: f.write(code)
        if subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-pthread", f"{tmp}/t.cpp", "-o", f"{tmp}/t"]).returncode: sys.exit(2)
        sys.exit(subprocess.run([f"{tmp}/t"], timeout=60).returncode)


if __name__ == "__main__": main()
