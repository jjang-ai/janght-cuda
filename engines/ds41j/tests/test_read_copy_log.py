#!/usr/bin/env python3
"""CPU only: the log says so when the loader has no room for the 4-bit copy for reading prompts.

Compiles that part of the real loader with stand-ins for CUDA and the kernels."""
from pathlib import Path
import subprocess as sp
import tempfile

src = (Path(__file__).resolve().parents[1] / "src/weights/ds41j_loader.cpp").read_text()
part = lambda start, end: src[src.index(start) : src.index(end, src.index(start))]
CODE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
constexpr size_t GiB = 1ULL << 30;
static size_t gpu_free;
enum { cudaSuccess = 0 };
static int cudaMemGetInfo(size_t* f, size_t* t) { *f = gpu_free; *t = 128 * GiB; return 0; }
static int cudaMalloc(uint8_t** p, size_t) { static uint8_t x; *p = &x; return 0; }
static int cudaGetLastError() { return 0; }
static int cudaDeviceSynchronize() { return 0; }
#define CUDA_CHECK(x) (void)(x)
constexpr int kNumLayers = 40;
struct MxFp8Linear { int N = 4096, K = 4096; float* weight = 0; float* scales_raw = 0; void* w_nvfp4 = 0; void* s_nvfp4 = 0; float nvfp4_gscale = 0; bool valid() { return true; } };
struct Layer { MxFp8Linear wq_a, wq_b, wkv, wo_a, wo_b, engram_wkv, shared_w1, shared_w3, shared_w2; };
namespace kernels { // 9 a layer, together 3.5 GiB
static size_t mxfp8_nvfp4_w_bytes(int, int) { return 10 * 1024 * 1024; }
static size_t mxfp8_nvfp4_s_bytes(int, int) { return 1024; }
static float mxfp8_build_nvfp4_shadow_gpu(...) { return 1; }
}
static size_t align256(size_t v) { return (v + 255) & ~size_t(255); }
static bool copied(size_t free_gib, bool is_uma) {
    gpu_free = free_gib * GiB;
    static Layer layers[kNumLayers];
    uint8_t* d_nvfp4_slab = nullptr; size_t d_nvfp4_bytes = 0; const int rank = 0;
    PART
    return d_nvfp4_bytes != 0;
}
int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };
    check(copied(20, true), "20 GiB free: the copy is made");
    check(!copied(6, true), "6 GiB free: it is left out");
    setenv("DS41J_PF_DENSE_NVFP4", "0", 1);
    check(!copied(6, true), "switched off");
    return bad != 0;
}
"""
code = CODE.replace("PART", part('const char* nvf4_env = std::getenv("DS41J_PF_DENSE_NVFP4");', "    load_seconds = "))
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(code)
    sp.run(["g++", "-std=c++17", "-w", "t.cpp", "-o", "t"], cwd=d, check=True)
    out = sp.run([Path(d) / "t"], stdout=sp.PIPE, text=True)
print(out.stdout, end="")
logged = out.stdout.count("no 4-bit copy") == 1
print("ok  " if logged else "FAIL", "the log says it once: only when there is no room")
raise SystemExit(out.returncode or not logged)
