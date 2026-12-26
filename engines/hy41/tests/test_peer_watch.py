#!/usr/bin/env python3
"""CPU test, no GPU: what the two ranks do when the other one dies while they wait for it.
Builds the real hy41_comm.cpp with a stand-in for the few CUDA calls it makes and without libibverbs, and runs two processes
over loopback. A rank busy in an endless wait (as in the RoCE ring) has to stop once its peer is gone, not after a normal end.

    python3 tests/test_peer_watch.py"""
import pathlib, signal, socket, subprocess as sp, tempfile, time

root = pathlib.Path(__file__).resolve().parents[1]
CUDA = r'''
#pragma once
#include <cstdlib>
#include <cstring>
typedef int cudaError_t; typedef void* cudaStream_t;
enum { cudaSuccess = 0, cudaHostAllocMapped = 2 };
inline const char* cudaGetErrorString(cudaError_t) { return ""; }
inline int cudaHostAlloc(void** p, size_t n, unsigned) { *p = std::aligned_alloc(4096, (n + 4095) & ~size_t(4095)); return *p ? 0 : 2; }
inline int cudaFreeHost(void* p) { std::free(p); return 0; }
inline int cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return 0; }
template <class T> int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::malloc(n)); return 0; }
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return 0; }
'''
MAIN = r'''
#include "hy41_comm.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
int main(int, char** argv) {
    const int rank = std::atoi(argv[1]); const std::string mode = argv[3];
    hy41::comm::CommConfig c; c.rank = rank; c.world_size = 2; c.peer_ip = "127.0.0.1"; c.tcp_port = std::atoi(argv[2]);
    hy41::comm::DirectComm comm; std::string err;
    if (!comm.init(c, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    int v = 41 + rank, all[2]{};
    if (!comm.allgather_small(&v, all, sizeof(v)) || all[0] != 41 || all[1] != 42) return 4;
    std::printf("ready\n"); std::fflush(stdout);
    if (mode == "end") { comm.expect_close(); if (rank == 1) return 0; ::sleep(4); return 0; }
    for (;;) ::usleep(1000);
}
'''

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    (t / "cuda_runtime.h").write_text(CUDA)
    (t / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n")
    (t / "main.cpp").write_text(MAIN)
    sp.run(["g++", "-std=c++17", "-O2", "-DHY41_WITH_CUDA=1", f"-I{t}", f"-I{root}/include", str(t / "main.cpp"),
            str(root / "src/comm/hy41_comm.cpp"), "-o", str(t / "ranks"), "-lpthread"], check=True)

    def pair(mode):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])
        p = [sp.Popen([str(t / "ranks"), str(r), port, mode], stdout=sp.PIPE, stderr=sp.PIPE, text=True) for r in (0, 1)]
        for q in p:
            while (line := q.stdout.readline()) and line != "ready\n":
                pass
            assert line, q.stderr.read()
        return p

    def finish(q, limit):
        try:
            return q.wait(limit)
        except sp.TimeoutExpired:
            q.kill()
            q.wait()
            return "still waiting"

    bad = 0
    for dies in (1, 0):
        p = pair("wait")
        time.sleep(3)
        assert p[0].poll() is None and p[1].poll() is None, "stopped with a healthy peer"
        t0 = time.time()
        p[dies].send_signal(signal.SIGKILL)
        p[dies].wait()
        rc = finish(p[1 - dies], 10)
        print(f"rank {dies} killed: rank {1 - dies} after {time.time() - t0:.1f} s: exit {rc}")
        bad += rc != 70
    rc = [finish(q, 10) for q in pair("end")]
    print(f"normal end: exits {rc}")
    assert not bad and rc == [0, 0], "FAIL"
print("PASS")
