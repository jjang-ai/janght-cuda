"""CPU only: the scratch memory of the kernels is there before a CUDA graph is captured, and stays where it is.

Compiles the real scratch code and fused_gate_up_swiglu_forward() from muse_kernels_int8.cu, with stand-ins for CUDA and the kernels.
Goes through it as the engine does: start, a one-word step while a graph is captured, a long prompt, and the graph again."""
import os, re, subprocess, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
read = lambda f: open(os.path.join(ROOT, f)).read()
KERNELS, ENGINE = read("src/muse_kernels_int8.cu"), read("src/muse_engine.cpp")


def body(src, start):
    """The text from `start` to the end of the {...} block that follows it."""
    i, depth = src.index(start), 0
    for m in re.finditer(r"[{}]", src[i:]):
        depth += 1 if m[0] == "{" else -1
        if depth == 0:
            return src[i:i + m.end()]


i = KERNELS.index("struct ScratchQ8 {")
const = re.search(r"^static constexpr size_t kScratchQ8Elems.*\n", KERNELS, re.M)
scratch = (const[0] if const else "") + KERNELS[i:KERNELS.index("template <u32 BITS>\nstatic void launch_affine_tc(", i)]
mlp = body(KERNELS, "void fused_gate_up_swiglu_forward(")
mlp = re.sub(r"\bk_\w+(<[^;<>]*>)?<<<.*?>>>\(", "launched(", mlp)
init = body(ENGINE, "bool MuseEngine::init(")
reserve = "reserve_scratch_q8();" if "reserve_scratch_q8();" in init else ""
define = "\nvoid reserve_scratch_q8() {"
if reserve:  # after the unnamed namespace, or the engine can't find it at startup
    assert KERNELS.index(define) > KERNELS.index("\n} // namespace\n"), "reserve_scratch_q8() can't be called from the engine"
    scratch += body(KERNELS, define)

CODE = r"""
#include "muse_config.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <type_traits>
using namespace muse;
using u32 = uint32_t; using i64 = long long; using __nv_bfloat16 = uint16_t; using __half = uint16_t; using cudaStream_t = void*;
static bool capturing = false; static int refused = 0; static std::set<void*> live;
template <class T> static int cudaMalloc(T** p, size_t) {
    if (capturing) { ++refused; return 900; }
    *p = static_cast<T*>(std::malloc(16)); live.insert(*p); return 0;
}
static void cudaFree(void* p) { live.erase(p); } // not given back, so that no address comes twice
#define MUSE_CUDA_CHECK(x) (void)(x)
static const void* last_up = nullptr;
template <class... A> static void launched(A...) {}
template <u32, bool> static void launch_fused_mlp_tc(...) {}
static bool fp8_prefill_fused_gate_up_swiglu(...) { return false; }
static void quantize_bf16_to_q8(...) {}
static void hadamard32_to_q8(...) {}
static void hadamard32_bf16(...) {}
static void linear_forward(const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16* out, int, cudaStream_t, const int8_t*, const float*,
                           const float*, int, bool) { last_up = out; }
void swiglu_inplace_bf16(__nv_bfloat16*, const __nv_bfloat16*, size_t, cudaStream_t) {}
SCRATCH
MLP
int main() {
    int fails = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s: %s\n", ok ? "ok" : "FAIL", what); fails += !ok; };
    LinearWeight gate, up; // a model that isn't quantized
    gate.kind = up.kind = QuantKind::Bf16; gate.bits = up.bits = 16; gate.K = up.K = 6656; gate.N = up.N = 19968;
    auto step = [&](int rows) { fused_gate_up_swiglu_forward(gate, up, nullptr, nullptr, rows, nullptr, nullptr, nullptr, nullptr, 64, false, false, nullptr, nullptr, nullptr, 64); };
    RESERVE
    capturing = true; step(1); capturing = false;
    check(refused == 0, "no allocation while a graph is captured");
    if (refused) step(1); // for the next check
    void* const captured = const_cast<void*>(last_up);
    step(2048);
    check(live.count(captured) == 1, "a long prompt leaves the graph's memory alone");
    return fails != 0;
}
""".replace("SCRATCH", scratch).replace("MLP", mlp).replace("RESERVE", reserve)

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-w", "-I", os.path.join(ROOT, "include"), src, "-o", exe], check=True)
    raise SystemExit(subprocess.run([exe]).returncode)
