"""CPU check of Glm54Engine::generate(): prefix reuse with the 8192-row SWA ring, and draft accept/reject on top of it.

Compiles the real generate() and sample_from_logits() from src/model/glm54_engine.cu with g++ and a stand-in model that keeps
the same KV rows and SWA ring the GPU does, so a prompt read on stale rows is caught. Needs the CUDA headers, no GPU.
Run: CUDA_HOME=/usr/local/cuda python3 engines/glm54/tests/test_prefix_swa_ring.py
"""
import os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA = os.environ.get("CUDA_HOME", "/usr/local/cuda")
src = (ROOT / "src/model/glm54_engine.cu").read_text()

def func(head):
    a = src.index(head)
    return src[a:src.index("\n}\n", a) + 3]

HARNESS = r'''
#define GLM54_WITH_CUDA 1
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define private public
#include "glm54_engine.h"
#undef private
// The snapshot copies are the only CUDA calls generate() needs here; the model below tracks what they move.
struct Row { int pos = -1; int32_t tok = -1; };
static std::vector<Row> g_ring(glm54::kLoopSwaCap), g_ring_saved;
static int32_t g_kv[65536];
static glm54::Glm54Engine* g_e;
static int g_stale = 0, g_stale_at = -1;
extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    if (src == (void*)g_e->d_kv_swa_) g_ring_saved = g_ring;
    if (dst == (void*)g_e->d_kv_swa_) g_ring = g_ring_saved;
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
namespace glm54 {
namespace {
static inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
}
@SAMPLE@
@GENERATE@
// Stand-in model: the next token is a hash of every KV token up to the row.
static int32_t next_of(int pos) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i <= pos; ++i) h = (h ^ (uint64_t)g_kv[i]) * 1099511628211ULL;
    return 100 + (int32_t)((h >> 20) % 50000);
}
void Glm54Engine::forward_106_layers(const int32_t* t, const int32_t* p, int M, int, bool logits, int32_t* out, float*,
                                     const int32_t*, const int32_t*, bool) {
    for (int q = std::max(0, p[0] - (kLoopSwaWindow - 1)); q < p[0]; ++q) {   // earlier rows of the window come from the ring
        const Row& r = g_ring[q & (kLoopSwaCap - 1)];
        if (r.pos != q || r.tok != g_kv[q]) { ++g_stale; if (g_stale_at < 0) g_stale_at = q; }
    }
    for (int i = 0; i < M; ++i) { g_kv[p[i]] = t[i]; g_ring[p[i] & (kLoopSwaCap - 1)] = {p[i], t[i]}; }
    if (logits && out) { if (M > 64) out[0] = next_of(p[M - 1]); else for (int i = 0; i < M; ++i) out[i] = next_of(p[i]); }
}
void Glm54Engine::lm_head_and_select(const __nv_bfloat16*, int, int32_t* out, float*, bool) { if (out) *out = next_of(cur_kv_len_ - 1); }
static int g_bad_draft = 3;
int32_t Glm54Engine::run_mtp_step(int32_t tok, const __nv_bfloat16*, int pos, int) {
    // Right most of the time, wrong every g_bad_draft-th position.
    const int at = pos + 1;
    const int32_t keep = g_kv[at];
    g_kv[at] = tok;
    const int32_t n = next_of(at); g_kv[at] = keep;
    return (at % g_bad_draft == 0) ? n + 1 : n;
}
void Glm54Engine::run_mtp_prefill(const int32_t*, const __nv_bfloat16*, const int32_t*, int, int) {}
Glm54Engine::~Glm54Engine() {}
LoadedRankWeights::~LoadedRankWeights() {}
DFlash2RankWeights::~DFlash2RankWeights() {}
DFlash2Runtime::~DFlash2Runtime() {}
void DFlash2Runtime::commit_taps(const __nv_bfloat16*, int, cudaStream_t) {}
void DFlash2Runtime::propose(const int32_t*, int, int, float, float, uint64_t, int, std::vector<int32_t>&, std::vector<int32_t>*, std::vector<float>*, std::vector<float>*, cudaStream_t) {}
void AdaptiveDraftController::reset(int, bool) {}
int AdaptiveDraftController::try_prompt_lookup(const std::vector<int32_t>&, int, std::vector<int32_t>&) { return 0; }
int AdaptiveDraftController::extend_with_verified_sam(const std::vector<int32_t>&, int, std::vector<int32_t>&, const std::vector<float>&) { return 0; }
int AdaptiveDraftController::choose_verify_k(const std::vector<float>&, int, bool) const { return 0; }
bool AdaptiveDraftController::should_chain_second_block(int, bool, const std::vector<float>&) const { return false; }
bool AdaptiveDraftController::should_chain_third_block(int, bool, const std::vector<float>&) const { return false; }
bool AdaptiveDraftController::should_chain_fourth_block(int, bool, const std::vector<float>&) const { return false; }
int AdaptiveDraftController::build_same_m_tree(int, int, int32_t, const std::vector<int32_t>&, const std::vector<int32_t>&, const std::vector<float>&, const std::vector<float>&, int32_t*, int32_t*, int32_t*, int32_t*, int*, int*) const { return 0; }
void AdaptiveDraftController::observe_spec(int, int, double, double, bool, bool, bool) {}
namespace comm { DirectComm::~DirectComm() {} bool DirectComm::send_step(uint32_t) { return true; } bool DirectComm::bcast_step(void*, size_t) { return true; } }
void Glm54Engine::need_sync(bool) {}
namespace kernels { void copy_kv_tree_slot(__nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, int, int, int, int, cudaStream_t, int) {} }
} // namespace glm54
using namespace glm54;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

static std::vector<int32_t> text(int n, int seed) { std::vector<int32_t> v(n); for (int i = 0; i < n; ++i) v[i] = 100 + (seed * 7919 + i * 31) % 40000; return v; }
static std::vector<int32_t> run(const std::vector<int32_t>& p, int gen, bool bypass = false, glm54_gen_stats_t* st = nullptr) {
    std::vector<int32_t> out;
    glm54_sample_params_t sp{}; sp.repetition_penalty = 1.0f; sp.top_p = 1.0f; sp.max_tokens = gen; sp.bypass_cache = bypass;
    glm54_gen_stats_t s{};
    g_stale = 0; g_stale_at = -1;
    int rc = g_e->generate(p.data(), p.size(), sp, [](int32_t t, int, void* u) { ((std::vector<int32_t>*)u)->push_back(t); return 0; }, &out, &s);
    CHECK(rc == 0, "generate returned %d", rc);
    if (st) *st = s;
    return out;
}
@BODY@
int main() {
    static Glm54Engine e; g_e = &e;
    e.initialized_ = true; e.cfg_.rank = 0; e.cfg_.enable_prefix_cache = 1; e.max_ctx_ = 32768;
    e.d_kv_swa_ = reinterpret_cast<__nv_bfloat16*>(0x1000);
    body(e);
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
'''
BODY = r'''
static void body(Glm54Engine& e) {
    // These users of the same KV buffer do not save a prefix of their own.
    const auto other = text(512, 77);
    for (int mode = 0; mode < 4; ++mode) {
        const auto a = text(512, 11 + mode);
        auto follow = a;
        follow.push_back(1234);
        const auto expected = run(follow, 8, true);
        const auto first = run(a, 8);
        glm54_gen_stats_t stats{};
        CHECK(run(a, 8, false, &stats) == first && stats.cached_tokens == a.size(), "ordinary replay");
        if (mode == 0) {
            run(other, 4, true);
        } else if (mode == 1) {
            glm54_sample_params_t sp{};
            sp.bypass_cache = 1; sp.max_tokens = 1; sp.repetition_penalty = 1;
            auto mask = [](int32_t, size_t, uint64_t*, void*) { return 0; };
            CHECK(e.generate_constrained(other.data(), other.size(), sp, nullptr, nullptr, mask, nullptr, &stats) == 0, "constrained");
        } else if (mode == 2) {
            CHECK(e.bench_batch(1, other.data(), other.size(), 1, nullptr, nullptr, nullptr) == 0, "bench");
        } else {
            double loss = 0;
            CHECK(e.eval_nll(other.data(), 2, &loss) == 0, "eval");
        }
        const auto replay = run(follow, 8, false, &stats);
        CHECK(stats.cached_tokens == 0 && replay == expected && !g_stale, "mode %d cached %u, same tokens %d", mode, stats.cached_tokens, int(replay == expected));
    }
    // Prefix reuse vs. the same prompt read from scratch, for a spread of lengths.
    std::vector<int32_t> doc = text(20000, 1);
    glm54_gen_stats_t st{};
    run(doc, 64);
    std::vector<int32_t> b(doc.begin(), doc.begin() + 5000); auto tail = text(200, 2); b.insert(b.end(), tail.begin(), tail.end());
    auto got = run(b, 32, false, &st);
    CHECK(g_stale == 0, "prompt sharing 5000 tokens with a 20000-token one: %d SWA rows from the wrong position (first at %d), cached=%u", g_stale, g_stale_at, st.cached_tokens);
    CHECK(got == run(b, 32), "exact replay differs"); CHECK(g_stale == 0, "exact replay stale");
    CHECK(got == run(b, 32, true), "differs from a fresh read");
    uint64_t rng = 7;
    for (int it = 0; it < 400; ++it) {
        // Random walk: keep a random part of the last prompt, add new text; sometimes repeat it exactly.
        auto r = [&](int n) { return (int)(splitmix64(rng) % n); };
        if (r(5)) { b.resize(1 + r((int)b.size())); auto t2 = text(1 + r(r(3) ? 300 : 14000), 10 + it); b.insert(b.end(), t2.begin(), t2.end()); if (b.size() > 24000) b.resize(r(24000) + 1); }
        const bool mtp = r(2); e.w_.mtp.valid = mtp; e.cfg_.mtp_draft_steps = mtp ? 1 + r(5) : 0;
        const int gen = 1 + r(r(4) ? 60 : 3000);
        auto x = run(b, gen, false, &st);
        CHECK(g_stale == 0, "step %d (prompt %zu, cached %u): %d stale SWA rows, first at %d", it, b.size(), st.cached_tokens, g_stale, g_stale_at);
        // The reference: every token in order from the KV text alone.
        for (size_t i = 0; i < b.size(); ++i) g_kv[i] = b[i];
        bool same = (int)x.size() == gen;
        for (int i = 0; i < gen && same; ++i) { same = x[i] == next_of((int)b.size() - 1 + i); g_kv[b.size() + i] = x[i]; }
        CHECK(same, "step %d: wrong tokens (mtp=%d)", it, (int)mtp);
        if (fails > 12) return;
    }
}
'''

code = (HARNESS.replace("@SAMPLE@", func("int32_t Glm54Engine::sample_from_logits("))
        .replace("@GENERATE@", "\n".join(func("int Glm54Engine::" + name + "(")
        for name in ("generate", "generate_constrained", "bench_batch", "eval_nll"))).replace("@BODY@", BODY))
with tempfile.TemporaryDirectory() as d:
    cpp, exe = Path(d, "t.cpp"), Path(d, "t")
    cpp.write_text(code)
    subprocess.run(["g++", "-std=c++17", "-O1", "-w", f"-I{ROOT}/include", f"-I{CUDA}/include", str(cpp), "-o", str(exe)], check=True)
    sys.exit(subprocess.run([str(exe)]).returncode)
