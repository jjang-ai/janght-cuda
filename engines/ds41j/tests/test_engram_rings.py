#!/usr/bin/env python3
"""CPU test, no GPU: the Engram reader when only some of its workers can open an io_uring ring.
Two small made-up shards are read with every ring available, with some missing (low open-file limit) and with none.
Every read must return the bytes in the file, also if there is no memory for the scale table of one or both layers."""
import json, os, pathlib, struct, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
ROWS = 200000
code = r'''
#include "ds41j_engram.h"
#include "ds41j_config.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
using namespace ds41j; using namespace ds41j::engram;
static int scale_maps = 0, refuse = 0;   // refuse the n-th scale table, 0: none, -1: keep the scales on disk
static size_t scale_bytes = 0;
extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" void* __wrap_mmap(void* a, size_t n, int p, int f, int fd, off_t o) {
    if (fd < 0 && n == scale_bytes && ++scale_maps == refuse) return MAP_FAILED;
    return __real_mmap(a, n, p, f, fd, o);
}
int main(int, char** argv) {
    const int spare = std::atoi(argv[2]), rows = std::atoi(argv[3]);
    EngramHashMeta meta; meta.valid = true; meta.token_map.assign(kVocabSize, 0);
    for (auto& l : meta.primes) for (auto& p : l) p = 1;
    if (spare >= 0) { const int next = ::dup(0); ::close(next); rlimit r{rlim_t(next + spare), rlim_t(next + spare)}; setrlimit(RLIMIT_NOFILE, &r); }
    EngramConfig cfg; cfg.engram_dir = argv[1]; cfg.ram_cache_bytes = 64ULL << 20; cfg.num_workers = 8;
    refuse = std::atoi(argv[4]); scale_bytes = size_t(rows) * 8; cfg.resident_scales = refuse >= 0;
    EngramStore st; std::string err;
    if (!st.init(meta, cfg, &err)) { std::printf("init: %s\n", err.c_str()); return 3; }
    const auto s = st.stats();
    std::printf("rings %d of %d%s%s\n", s.io_uring_workers, s.workers, s.io_uring_workers < s.workers ? ", " : "",
                s.io_uring_workers < s.workers ? std::strerror(s.io_uring_errno) : ""); std::fflush(stdout);
    for (int M : {1, 6, 700, 2048}) for (int l = 0; l < 2; ++l) {
        std::vector<int64_t> ids(size_t(M) * 24);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t((i * 7919 + size_t(M) * 31 + size_t(l)) % size_t(rows));
        std::vector<uint8_t> out(size_t(M) * kEngramPackedTokBytes);
        st.begin_prefetch_packed_fp8(l, ids.data(), M, out.data());
        if (!st.wait_prefetch(l)) return 4;
        for (int t = 0; t < M; ++t) for (int k = 0; k < 24; ++k) {
            const uint32_t id = uint32_t(ids[size_t(t) * 24 + k]) + uint32_t(l) * 1000000u;
            const uint8_t* tok = out.data() + size_t(t) * kEngramPackedTokBytes;
            uint32_t w, sc; std::memcpy(&w, tok + k * 256 + 252, 4); std::memcpy(&sc, tok + 6144 + k * 8, 4);
            if (w != id || sc != id) { std::printf("wrong row M=%d l=%d t=%d k=%d\n", M, l, t, k); return 5; }
        }
    }
    return 0;
}
'''
with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_DIR")) as t:
    t = pathlib.Path(t)
    for l, (f, layer) in enumerate((("model-00047-of-00048.safetensors", 1), ("model-00048-of-00048.safetensors", 14))):
        n = f"layers.{layer}.engram.embed."
        h = json.dumps({n + "weight": {"dtype": "U8", "shape": [ROWS, 256], "data_offsets": [0, ROWS * 256]},
                        n + "scale": {"dtype": "U8", "shape": [ROWS, 8], "data_offsets": [ROWS * 256, ROWS * 264]}}).encode()
        h += b" " * (-(len(h) + 8) % 4096)
        ids = [struct.pack("<I", i + l * 1000000) for i in range(ROWS)]
        (t / f).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(i * 64 for i in ids) + b"".join(i * 2 for i in ids))
    (t / "t.cpp").write_text(code)
    sp.run(["g++", "-std=c++17", "-O2", "-Wno-unused-result", "-I", root / "include", "-I", root / "src", t / "t.cpp", root / "src/engram/ds41j_engram.cpp",
            "-o", t / "t", "-lpthread", "-Wl,--wrap=mmap"], check=True)
    seen = set()
    for spare in (-1, 4, 5, 8, 11, 13):
        r = sp.run([t / "t", t, str(spare), str(ROWS), "-1"], text=True, capture_output=True, timeout=120)
        print(f"spare files {spare}: exit {r.returncode}, {r.stdout.strip()}", flush=True)
        assert r.returncode == 0, r.stderr
        have, total = map(int, r.stdout.split(",")[0].split()[1::2])
        seen.add("all" if have == total else "some" if have else "none")
    if "all" not in seen:
        print("io_uring is not available here: only the slow path was tested")
    else:
        assert seen == {"all", "some", "none"}, seen
    for refuse in (0, 1, 2):
        r = sp.run([t / "t", t, "-1", str(ROWS), str(refuse)], text=True, capture_output=True, timeout=120)
        print(f"scale table {refuse or 'none'} refused: exit {r.returncode}, {r.stdout.strip()}", flush=True)
        assert r.returncode == 0, r.stderr
print("ok")
