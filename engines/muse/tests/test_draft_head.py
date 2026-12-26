"""CPU only: the drafter picks the best words with every kind of output layer.

Takes the code that chooses the active rows and scores them from muse_dflash2.cu and muse_kernels_int8.cu,
with stand-ins for the GPU kernels: each word has a fixed made-up score, and the top-16 step reads d_logits as the real kernel does."""
import os, re, subprocess, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
read = lambda f: open(os.path.join(ROOT, "src", f)).read()
DRAFT, KERNELS = read("muse_dflash2.cu"), read("muse_kernels_int8.cu")


def body(src, start):
    """The text from `start` to the end of the {...} block that follows it."""
    i = src.index(start)
    depth = 0
    for m in re.finditer(r"[{}]", src[i:]):
        depth += 1 if m[0] == "{" else -1
        if depth == 0:
            return src[i:i + m.end()]


def cut(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


SETUP = cut(DRAFT, "    active_base_vocab_ = 32768;", "    initialized_ = true;")
USE = cut(DRAFT, "    const bool use_indexed =", "\n")
SCORE = cut(DRAFT, "    if (!use_indexed) {\n        kernels::lm_head_forward_f32(", "    const kernels::TopKCand* final_top16")

CODE = r"""
#include "muse_config.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using cudaStream_t = void*; using __nv_bfloat16 = uint16_t; using i64 = long long;
#define MUSE_CUDA_CHECK(x) x
static void cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); }
namespace muse { namespace kernels {
struct TopKCand { float val; int32_t id; };
PREDICATE
static float score(int word) { return static_cast<float>((static_cast<uint32_t>(word) * 2654435761u) >> 8); }
struct Scratch { int8_t* d_xq = nullptr; float *d_dx = nullptr, *d_sx = nullptr; void ensure(size_t) {} };
static Scratch& scratch_q8(size_t = 0) { static Scratch s; return s; }
static void quantize_bf16_to_q8(const __nv_bfloat16*, int8_t*, float*, float*, int, int, int, cudaStream_t) {}
static void lm_head_forward_f32(const LinearWeight& w, const __nv_bfloat16*, float* out, int M, float, float, cudaStream_t,
                                const int8_t*, const float*, const float*, int) {
    for (int m = 0; m < M; ++m) for (int r = 0; r < w.N; ++r) out[static_cast<size_t>(m) * w.N + r] = score(r);
}
template <int BITS> static void launch_affine_dp4a(const LinearWeight&, const int32_t* rows, int n, const int8_t*, const float*,
                                                   const float*, void*, float* out, int M, float, float, cudaStream_t) {
    for (int m = 0; m < M; ++m) for (int r = 0; r < n; ++r) out[static_cast<size_t>(m) * n + r] = score(rows[r]);
}
static void dflash2_extract_top16_shard(const float* logits, int depth, int n, int off, TopKCand* top, cudaStream_t,
                                        const int32_t* rows, int, int) {
    for (int m = 0; m < depth; ++m) {
        const float* row = logits + static_cast<size_t>(m) * n;
        const int best = static_cast<int>(std::max_element(row, row + n) - row);
        top[m * 16] = {row[best], off + (rows ? rows[best] : best)};
    }
}
INDEXED
}
struct Cfg { int vocab_size; float output_multiplier = 1; std::vector<int> eos_token_ids; };
struct Target { LinearWeight lm_head; Cfg cfg; int vocab_loc, vocab_off = 0, rank = 0, world_size = 1; bool vocab_block16 = false; };
struct DFlash2Runtime {
    Target* target_; int active_base_vocab_ = 0, d_active_count_ = 0; bool active_rows_dirty_ = false;
    std::vector<int32_t> h_active_rows_; std::vector<uint8_t> h_active_bitmap_;
    void reset_active_vocab();
    int wrong(int depth) { // positions that don't get the best of the words the drafter chose from
        SETUP
        reset_active_vocab();
        const auto& c = target_->cfg;
        USE
        if (use_indexed) d_active_count_ = static_cast<int>(h_active_rows_.size());
        std::vector<float> logits(static_cast<size_t>(depth) * target_->vocab_loc);
        std::vector<kernels::TopKCand> top(depth * 16);
        float* d_logits_ = logits.data(); kernels::TopKCand* top_loc = top.data();
        const int32_t* d_active_rows_ = h_active_rows_.data();
        const __nv_bfloat16* d_x_ = nullptr; const int8_t* d_xq_ = nullptr; const float *d_dx_ = nullptr, *d_sx_ = nullptr;
        cudaStream_t stream = nullptr; const float pre_cap = 0; const int shard_lo = target_->vocab_off, b16_ws = 1, b16_rank = 0;
        SCORE
        std::vector<int32_t> words(h_active_rows_);
        if (!use_indexed) for (int w = 0; w < target_->vocab_loc; ++w) words.push_back(w);
        const auto less = [](int a, int b) { return kernels::score(a) < kernels::score(b); };
        const int32_t best = *std::max_element(words.begin(), words.end(), less);
        int bad = 0;
        for (int m = 0; m < depth; ++m) bad += top[m * 16].id != best;
        return bad;
    }
};
RESET
}
int main() {
    using namespace muse;
    struct { const char* name; QuantKind kind; int bits, group; } heads[] = {
        {"affine, groups of 64", QuantKind::Affine, 8, 64}, {"affine, groups of 32", QuantKind::Affine, 8, 32},
        {"JANGH", QuantKind::Jangh, 4, 32}, {"BF16", QuantKind::Bf16, 16, 64}};
    int fails = 0;
    for (const auto& h : heads) {
        Target t; t.cfg.vocab_size = t.vocab_loc = 60000;
        t.lm_head.kind = h.kind; t.lm_head.bits = h.bits; t.lm_head.group_size = h.group; t.lm_head.N = t.vocab_loc; t.lm_head.K = 6656;
        DFlash2Runtime d{&t};
        const int bad = d.wrong(8);
        std::printf("%s: %s, %d of 8 draft words wrong\n", bad ? "FAIL" : "ok", h.name, bad);
        fails += bad != 0;
    }
    return fails != 0;
}
"""

header = open(os.path.join(ROOT, "include", "muse_kernels.h")).read()
name = "inline bool lm_head_has_row_index("
for key, text in {"PREDICATE": body(header, name) if name in header else "",
                  "INDEXED": body(KERNELS, "void lm_head_forward_indexed_f32("),
                  "SETUP": SETUP, "USE": USE, "SCORE": SCORE,
                  "RESET": body(DRAFT, "void DFlash2Runtime::reset_active_vocab()")}.items():
    CODE = re.sub(rf"^( *){key}$", lambda _: text, CODE, flags=re.M)

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-O1", "-I", os.path.join(ROOT, "include"), src, "-o", exe], check=True)
    raise SystemExit(subprocess.run([exe]).returncode)
