#!/usr/bin/env python3
"""CPU test, no GPU and no model: which Engram tables a rank reads once the ranks have agreed on the owners.
Small made-up tables. Checks the rows read, the memory kept over many steps, ranks without tables, and a cut-off file.

    python3 tests/test_engram_owners.py"""
import os, pathlib, random, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
PRIME = 1009  # rows per head, 16 heads
code = r'''
#include "hy41_engram.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
using namespace hy41; using namespace hy41::engram;
static long rss_mb() { long a = 0, b = 0; FILE* f = std::fopen("/proc/self/statm", "r"); if (std::fscanf(f, "%ld %ld", &a, &b) != 2) b = -1; std::fclose(f); return b * sysconf(_SC_PAGESIZE) >> 20; }
int main(int argc, char** argv) {
    // dir rank world owner0..3 steps
    int owner[kNumEngramLayers]; for (int s = 0; s < 4; ++s) owner[s] = std::atoi(argv[4 + s]);
    const int steps = std::atoi(argv[8]), n = 512;
    std::vector<int32_t> lut(kVocab); for (int i = 0; i < kVocab; ++i) lut[i] = i % kEngramCompressedVocab;
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers> primes; for (auto& l : primes) l.fill(PRIME);
    EngramConfig cfg; cfg.dir = argv[1]; cfg.rank = std::atoi(argv[2]); cfg.world_size = std::atoi(argv[3]); cfg.lru_bytes = 1 << 20;
    EngramProvider p; std::string err;
    if (!p.init(cfg, lut, primes, &err)) { std::printf("refused: %s\n", err.c_str()); return 0; }
    p.set_owners(owner);
    std::printf("active %d\n", int(p.active()));
    if (!p.active()) return 0;
    std::vector<int32_t> ids(n); std::vector<uint16_t> got(size_t(n) * kEngramDim), want(kEngramHeadDim);
    EngramTail tail = p.initial_tail(); long base = 0;
    for (int st = 0; st < steps; ++st) {
        for (int i = 0; i < n; ++i) ids[i] = int32_t((uint64_t(st) * n + i) * 7919 % kVocab);
        auto sp = p.hash_tokens(ids.data(), n, tail); tail = sp.tail_after(n);
        const uint64_t job = p.prefetch_async(sp);
        for (int s = 0; s < 4; ++s) {
            if (owner[s] != -1 && owner[s] != cfg.rank) continue;
            if (!(p.is_ram_resident(s) ? p.lookup_ram_direct(sp, s, got.data()) : p.wait_slot(job, s, got.data()))) { std::printf("slot %d not read\n", s); return 1; }
            if (st % 50) continue;
            FILE* f = std::fopen((cfg.dir + "/engram_L" + std::to_string(kEngramLayerIds[s]) + ".bin").c_str(), "rb");
            for (int i = 0; i < n * kEngramHeads; ++i) {
                std::fseek(f, long(sp.rows[s][i]) * 192, SEEK_SET);
                if (std::fread(want.data(), 2, 96, f) != 96 || std::memcmp(want.data(), got.data() + size_t(i) * 96, 192)) { std::printf("wrong row\n"); return 1; }
            }
            std::fclose(f);
        }
        if (st == 20) base = rss_mb();
    }
    std::printf("grew %ld MiB\n", rss_mb() - base);
}
'''

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    (t / "t.cpp").write_text(code)
    # The engine loads a table into RAM while 22 GiB stay free: let the test say how much there is
    engram = (root / "src/engram/hy41_engram.cpp").read_text()
    assert engram.count('"/proc/meminfo"') == 1
    (t / "engram.cpp").write_text(engram.replace('"/proc/meminfo"', 'std::getenv("MEMINFO")'))
    (t / "low").write_text("MemAvailable: 1000 kB\n")
    (t / "high").write_text("MemAvailable: 99000000 kB\n")
    sp.run(["g++", "-std=c++17", "-O2", f"-DPRIME={PRIME}", f"-I{root}/include", str(t / "t.cpp"),
            str(t / "engram.cpp"), "-o", str(t / "t"), "-lpthread"], check=True)

    def tables(name, layers, cut=None):
        d = t / name
        d.mkdir()
        for l in layers:
            b = random.Random(l).randbytes(16 * PRIME * 192)
            (d / f"engram_L{l}.bin").write_bytes(b[:-4096] if l == cut else b)
        return d

    everything, none = tables("all", (1, 11, 21, 31)), tables("none", ())
    failed = 0

    def run(what, d, rank, world, owner, want, steps=200, ram=False):
        global failed
        r = sp.run([str(t / "t"), str(d), str(rank), str(world), *map(str, owner), str(steps)], capture_output=True, text=True,
                   env=os.environ | {"MEMINFO": str(t / ("high" if ram else "low"))})
        out = r.stdout.split("\n")
        ok = r.returncode == 0 and want(r.stdout)
        failed += not ok
        print(("ok   " if ok else "FAIL ") + what + ": " + " | ".join(x for x in out if x), "" if r.returncode == 0 else f"(exit {r.returncode})")

    small = lambda o: "active 1" in o and int(o.split("grew ")[1].split()[0]) < 100
    run("one rank, all tables", everything, 0, 1, (-1,) * 4, small)
    run("four ranks, rank 0 holds every table and owns one", everything, 0, 4, (0, 1, 2, 3), small)
    run("four ranks, all hold all, rank 3 has one table in RAM", everything, 3, 4, (-1,) * 4, small, ram=True)
    run("two ranks, both hold all, two tables in RAM", everything, 1, 2, (-1,) * 4, small, ram=True)
    run("one rank, all in RAM", everything, 0, 1, (-1,) * 4, small, ram=True)
    run("two ranks, both hold all", everything, 1, 2, (-1,) * 4, small)
    run("two ranks, only rank 1 has tables: rank 0", none, 0, 2, (1,) * 4, small)
    run("two ranks, only rank 1 has tables: rank 1", everything, 1, 2, (1,) * 4, small)
    run("two ranks, no tables: rank 0", none, 0, 2, (-2,) * 4, lambda o: "active 0" in o)
    run("two ranks, no tables: rank 1", none, 1, 2, (-2,) * 4, lambda o: "active 0" in o)
    run("one rank, no tables", none, 0, 1, (-2,) * 4, lambda o: "active 0" in o)
    run("a table cut off while copying", tables("cut", (1, 11, 21, 31), cut=21), 0, 1, (-1,) * 4,
        lambda o: "engram_L21.bin is incomplete" in o)
assert not failed, f"{failed} checks failed"
print("PASS")
