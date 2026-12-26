#!/usr/bin/env python3
"""CPU test, no GPU: takes the startup copy of the full embedding out of ds41j_engine.cu and lets the allocation fail on any
set of ranks. Every rank must make the same calls to the others, or one waits for ever, and all must end up with the full
table or all with their own part. Each rank runs twice on its own, the second time with everyone's votes, so nothing hangs."""
import pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()
i = s.index("    embed_active_    = weights_.embed;")
block = s[i : s.index("    if (!dspark_.init(", i)]

code = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#define CUDA_CHECK(x) x
constexpr int cudaMemcpyDeviceToDevice = 0, cudaSuccess = 0;
using __nv_bfloat16 = uint16_t;
namespace comm { constexpr int kMaxWorld = 4; }
[[noreturn]] void die(const char* m) { puts(m); std::abort(); }
int stream_;
bool no_room, pending;
int live;
int cudaMalloc(uint8_t** p, size_t n) {
    if (no_room) { pending = true; return 2; }
    *p = static_cast<uint8_t*>(std::malloc(n)); ++live;
    return 0;
}
void cudaFree(void* p) { std::free(p); --live; }
int cudaGetLastError() { pending = false; return 0; }
void cudaMemcpyAsync(void* d, const void* a, size_t n, int, int) { std::memcpy(d, a, n); }
void cudaStreamSynchronize(int) {}
struct Embed {
    int N = 64, K = 128, bits = 16;
    const void* bf16_weight = nullptr; const uint32_t* weight = nullptr;
    const void *scales = nullptr, *biases = nullptr, *w_i4 = nullptr, *s_i4 = nullptr;
    bool valid() const { return true; }
};
struct Comm {
    int n, rank;
    std::string calls;
    uint8_t send_[2][4096], recv_[2][4096];
    static inline uint8_t votes[4][8];
    bool is_distributed() { return n > 1; }
    bool is_pcie_p2p() { return false; }
    bool is_roce_tp4() { return n == 4; }
    bool allgather_small(const void* mine, void* all, size_t b) {
        calls += "vote ";
        std::memcpy(votes[rank], mine, b);
        for (int r = 0; r < n; ++r) std::memcpy(static_cast<uint8_t*>(all) + r * b, votes[r], b);
        return true;
    }
    void allgather_bytes_gpu(const void* a, uint8_t* d, size_t b, int) {
        calls += "copy" + std::to_string(b) + " ";
        for (int r = 0; r < n; ++r) std::memcpy(d + r * b, a, b);
    }
    size_t slot_capacity() { return 4096; }
    uint8_t* d_send_bf16(int k) { return send_[k]; }
    uint8_t* d_recv_bf16(int k) { return recv_[k]; }
    bool rdma_exchange_pinned(int k, size_t b) {
        calls += "piece" + std::to_string(b) + " ";
        std::memcpy(recv_[k], send_[k], b);
        return true;
    }
};
int main() {
    static uint8_t table[1 << 16];
    int bad = 0, total = 0;
    for (int n : {1, 2, 4}) for (int bits : {16, 4}) for (int mask = 0; mask < (1 << n); ++mask) {
        std::string calls[4];
        bool ok = true;
        for (int pass = 0; pass < 2; ++pass) for (int r = 0; r < n; ++r) {
            no_room = (mask >> r) & 1; pending = false;
            struct { bool is_uma; int world_size, rank; Embed embed; } weights_{true, n, r, {}};
            weights_.embed.bits = bits;
            weights_.embed.bf16_weight = weights_.embed.scales = weights_.embed.biases = table;
            weights_.embed.weight = reinterpret_cast<const uint32_t*>(table);
            Comm comm_{n, r};
            Embed embed_active_;
            uint8_t* d_embed_full_slab_ = nullptr;
            int embed_vocab_off_ = 0;
            const int vocab_offset_ = 64 * r;
''' + block + r'''
            if (pass) {
                const bool full = n > 1 && mask == 0;
                calls[r] = comm_.calls;
                ok &= calls[r] == calls[0] && (d_embed_full_slab_ != nullptr) == full && !pending
                   && embed_active_.N == (full ? 64 * n : 64) && embed_vocab_off_ == (full ? 0 : vocab_offset_);
            }
            if (d_embed_full_slab_) cudaFree(d_embed_full_slab_);
            ok &= live == 0;
        }
        ++total;
        if (!ok) { ++bad; fprintf(stderr, "FAIL %d ranks, %d bits, no room on mask %x\n", n, bits, mask); }
    }
    fprintf(stderr, "%d of %d cases failed\n", bad, total);
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", src, "-o", exe], check=True)
    r = sp.run([exe], stdout=sp.DEVNULL, stderr=sp.PIPE, text=True, timeout=60)
    print("\n".join(l for l in r.stderr.splitlines() if not l.startswith("[ds41j]")))
    raise SystemExit(r.returncode)
