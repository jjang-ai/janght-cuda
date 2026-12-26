#!/usr/bin/env python3
"""CPU test, no GPU: takes the expert reduce-scatter out of ds41j_engine.cu and the Down format choice out of ds41j_janght_moe.cu.
The engine may only send the network buffers as they are when the expert combine has written into them. With BF16 Down
(DS41J_PF_DOWN_FP8=0, DS41J_PF_JANGHT_FP4=0, DS41J_PF_MXFP4_K64=0) it doesn't, so the sum in d_branch_ has to be sent."""
import os, pathlib, re, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
eng = (root / "src/model/ds41j_engine.cu").read_text()
moe = (root / "src/kernels/ds41j_janght_moe.cu").read_text()


def cut(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i)]


def func(name):
    m = re.search(r"^(static inline )?bool " + name + r"\(.*?^}\n", moe, re.S | re.M)
    return m.group(0) if m else ""


def line(a):
    return cut(moe, a, "\n") + "\n"


code = r'''
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
enum class ExpertScheme { None, Jangt, Jangh, Mxfp4 };
struct ExpertProjWeights { ExpertScheme scheme; int N, K; };
constexpr int kHiddenSize = 5120;
int current_device_sm_count() { return 48; }
namespace comm { struct RsFp8DirectSlot { bool active = false, filled = false; }; }
namespace kernels {
''' + "".join(map(func, ("pf_down_fp8_active", "pf_mxfp4_k64_active", "pf_janght_fp4_active", "pf_down_writes_fp8"))) + r'''
bool writes_slots(const ExpertProjWeights& gate, const ExpertProjWeights& down) {   // the choices of janght_moe_routed_forward
    if (gate.scheme == ExpertScheme::Mxfp4) {
''' + line("const bool use_k64 =") + line("const bool use_dn_fp8 =") + r'''
        return use_k64 && use_dn_fp8;
    }
''' + line("const bool use_jt_fp4 =") + line("const bool use_jt_dn_fp8 =") + r'''
    (void)use_jt_fp4;
    return use_jt_dn_fp8;
}
}
int stream_comm_, ev_moe_comb_[2], ev_ffn_rs_[2], direct, normal, bad;
#define CUDA_CHECK(x)
struct Comm {
    bool prepare_rs_bf16_fp8_direct(size_t, int, comm::RsFp8DirectSlot& s) { s = {}; return s.active = true; }
    void finish_rs_bf16_fp8_direct(const comm::RsFp8DirectSlot& s, float*, int, void*) { ++direct; bad += !s.filled; }
    void reduce_scatter_bf16_fp8(float*, float*, size_t, int, void*) { ++normal; }
    void reduce_scatter_bf16(float*, float*, size_t, int) { ++normal; }
} comm_;
int main() {
    float* d_branch_ = nullptr;
    const bool own_shared = true, use_rs_fp8 = true;
    for (auto scheme : {ExpertScheme::Jangt, ExpertScheme::Jangh, ExpertScheme::Mxfp4})
        for (int W : {2, 4}) for (int M : {512, 4096, 16384}) for (int rank = 0; rank < W; ++rank) {
            const int M_h = M / 2, M_h_loc = M_h / W;
            const size_t sh_half_n = size_t(M_h_loc) * kHiddenSize;
            const int I = W == 2 ? 1152 : (scheme == ExpertScheme::Mxfp4 ? 576 : (rank < 2 ? 640 : 512));
            struct { int world_size; } weights_{W};
            struct { ExpertProjWeights exp_gate, exp_down; } lw{{scheme, I, kHiddenSize}, {scheme, kHiddenSize, I}};
''' + cut(eng, "            comm::RsFp8DirectSlot rs_dir[2]{};", "            bool ce_early_eng_sc = false;") + r'''
            for (auto& s : rs_dir) s.filled = s.active && kernels::writes_slots(lw.exp_gate, lw.exp_down);
''' + cut(eng, "            CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_moe_comb_[0], 0));\n            if (rs_dir_ok)",
         "            // Wave 2G: Run own_shared(Half 1)") + r'''
        }
    printf("%d direct, %d normal, %d sent without the expert output\n", direct, normal, bad);
    if (!getenv("OPTED_OUT")) assert(normal == 0);   // the default settings keep the direct path
    return bad != 0;
}
'''
fail = []
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)
    base = {k: v for k, v in os.environ.items() if not k.startswith("DS41J_")}
    for off in (None, "DS41J_PF_DOWN_FP8", "DS41J_PF_JANGHT_FP4", "DS41J_PF_MXFP4_K64"):
        print(f"{off}=0:" if off else "default:", end=" ", flush=True)
        if sp.run([exe], env={**base, **({off: "0", "OPTED_OUT": "1"} if off else {})}, timeout=120).returncode:
            fail.append(off or "default")
assert not fail, f"stale network buffers sent as expert output with {fail}"
