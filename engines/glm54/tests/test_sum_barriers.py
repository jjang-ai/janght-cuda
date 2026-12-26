#!/usr/bin/env python3
"""These kernels use one piece of shared memory twice: every thread reads a value from it, then each warp puts its next sum
there. The sums have to wait until all threads have read the value. Runs the engines' own kernels on a CPU (g++ only), once
with the threads side by side and once with the first warp far ahead. Both have to give the same numbers."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINES = f"{HERE}/../.."
KERNELS = [("k_loop_damp_gate", "glm54/src/kernels/glm54_mla_loop.cu"), ("k_mla_decode_m1_short", "glm54/src/kernels/glm54_mla_loop.cu"),
           ("k_vis_layernorm_gelu", "glm54/src/kernels/glm54_vision.cu"), ("k_logprobs_shard_stats", "ds41j/src/model/ds41j_engine.cu")]
HEAD = r'''
#include "cuda_on_cpu.h"
#include "glm54_config.h"
static inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
using namespace glm54;
'''
MAIN = r'''
static __nv_bfloat16 val(int i, float scale) { return __float2bfloat16(scale * static_cast<float>((i * 7919 + 13) % 257 - 128) / 128.0f); }
static std::vector<double> run(int which) {
    std::vector<double> r;
    auto fill = [](std::vector<uint4>& v, float scale) { auto* p = reinterpret_cast<__nv_bfloat16*>(v.data()); for (size_t i = 0; i < v.size() * 8; ++i) p[i] = val(static_cast<int>(i), scale); return p; };
    if (which == 0) {
        std::vector<uint4> x(kHiddenSize / 8), w(x.size()); float b = 0.1f, beta = -1.0f;
        auto* X = fill(x, 3.0f); auto* W = fill(w, 0.0002f);
        cpu_launch(1, 256, [&] { k_loop_damp_gate(X, W, &b, &beta, 1); });
        r = {beta};
    } else if (which == 1) {
        const int H = 1, KV = 200; const int32_t pos = KV - 1;
        std::vector<uint4> q(H * 64), qf(H * 32), kv(KV * 72), out(H * 64);
        auto* Q = fill(q, 2.0f); auto* F = fill(qf, 2.0f); auto* K = fill(kv, 2.0f); auto* O = reinterpret_cast<__nv_bfloat16*>(out.data());
        cpu_launch(H, 256, [&] { k_mla_decode_m1_short(Q, F, K, nullptr, &pos, O, H, KV, nullptr, nullptr, nullptr); });
        for (int i = 0; i < 512; ++i) r.push_back(__bfloat162float(O[i]));
    } else if (which == 2) {
        const int D = 6144;
        std::vector<uint4> x(D / 8), w(D / 8), y(D / 8);
        auto* X = fill(x, 3.0f); auto* W = fill(w, 1.0f); auto* Y = reinterpret_cast<__nv_bfloat16*>(y.data());
        for (int i = 0; i < D; ++i) X[i] = __float2bfloat16(__bfloat162float(X[i]) + 0.5f);
        cpu_launch(1, 256, [&] { k_vis_layernorm_gelu(X, W, nullptr, Y, 1, D, 1e-5f); });
        for (int i = 0; i < D; ++i) r.push_back(__bfloat162float(Y[i]));
    } else {
        const int V = 4096; const int32_t target = 5; int32_t id = -1; double top = 0, sum = 0, at = 0;
        std::vector<float> l(V); for (int i = 0; i < V; ++i) l[i] = 10.0f * __bfloat162float(val(i, 1.0f));
        cpu_launch(1, 256, [&] { k_logprobs_shard_stats(l.data(), &target, &top, &sum, &at, &id, 1, V, 0); });
        r = {top, sum, at, static_cast<double>(id)};
    }
    return r;
}
int main(int, char** a) {
    const int which = std::atoi(a[1]);
    const auto want = run(which); cpu::eager = true; const auto got = run(which);
    int bad = 0; size_t first = 0;
    for (size_t i = 0; i < want.size(); ++i) if (!(got[i] == want[i]) && !bad++) first = i;
    if (bad) std::printf("%d of %zu numbers are wrong, the first is %g instead of %g\n", bad, want.size(), got[first], want[first]);
    else std::printf("%zu numbers, all the same\n", want.size());
    return bad != 0;
}
'''


def function(text, name):
    start = re.search(r"^(?:__global__|__device__)[^;{}]*?\b" + name + r"\s*\(", text, re.M).start()
    i = text.index("{", start); depth = 0
    while True:
        depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if not depth: return text[start:i] + "\n"


def main():
    code = ""
    for name, path in [("warp_sum_f32", KERNELS[0][1]), ("decode_tree_par", KERNELS[0][1]), *KERNELS]:
        with open(f"{ENGINES}/{path}") as f: code += function(f.read(), name)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/t.cpp", "w") as f: f.write(HEAD + code + MAIN)
        if subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", f"-I{ENGINES}/hy41/tests", f"-I{HERE}/../include", f"{tmp}/t.cpp", "-o", f"{tmp}/t"]).returncode: sys.exit(2)
        for i, (name, _) in enumerate(KERNELS):
            r = subprocess.run([f"{tmp}/t", str(i)], capture_output=True, text=True); bad += r.returncode != 0
            print("FAIL" if r.returncode else "ok  ", name + ":", r.stdout.strip()[:120] or f"ended with {r.returncode}")
    sys.exit(bad != 0)


if __name__ == "__main__": main()
