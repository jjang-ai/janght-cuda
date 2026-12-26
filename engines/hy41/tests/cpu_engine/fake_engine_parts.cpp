// What hy41_engine.cu calls, without a GPU, a pack or a network. The "model" answers next_word(last word), and every KV row
// holds the position and word it was written for, so attention can tell whether it is reading the current text.
// Kernels that are not here do nothing (build.py writes them from hy41_kernels.h).
#include "fake_engine_parts.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sys/socket.h>

namespace fake {
Counters count;
uint32_t engram_masks[4] = {0, 0, 0, 0};
size_t memory = 0, used = 0;
int peer_fd = -1;
long steps_left = -1;
static bool lost() { if (steps_left > 0) { --steps_left; return false; } return steps_left == 0; }
static bool put(const void* p, size_t n) { return send(peer_fd, p, n, MSG_NOSIGNAL) == ssize_t(n); }
static bool get(void* p, size_t n) { return recv(peer_fd, p, n, MSG_WAITALL) == ssize_t(n); }
static std::map<const uint8_t*, size_t> blocks;
std::vector<int32_t> text;
static std::vector<int32_t> words;           // words of this step
int draft_calls = 0;
struct KvTag { int32_t pos, word; };

static bool drafting = false;
std::function<void(const int32_t*, int, float*, int)> target_logits;
std::function<void(int, float*, int)> draft_logits;
std::function<int32_t(int32_t)> draft_word;

static bool inside(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    auto it = blocks.upper_bound(b);
    return it != blocks.begin() && (--it, b + n <= it->first + it->second);
}
static bool overruns(const void* p, size_t n) { return inside(p, 1) && !inside(p, n); }
} // namespace fake
using namespace fake;

cudaError_t fake_malloc(void** p, size_t n) { *p = std::calloc(1, n); blocks[static_cast<uint8_t*>(*p)] = n; used += n; return cudaSuccess; }
cudaError_t cudaFree(void* p) {
    auto it = blocks.find(static_cast<uint8_t*>(p));
    if (it != blocks.end()) { used -= it->second; blocks.erase(it); }
    std::free(p); return cudaSuccess;
}
cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (overruns(dst, n) || overruns(src, n)) { ++count.copies_outside; return cudaSuccess; }
    std::memmove(dst, src, n); return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *t = memory; *f = memory > used ? memory - used : 0; return cudaSuccess; }

namespace hy41::kernels {
void launch_embed_broadcast_hc(const int32_t* ids, const __nv_bfloat16*, __nv_bfloat16*, int M, int, cudaStream_t) { words.assign(ids, ids + M); drafting = false; }
void launch_embed_rows(const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t) { drafting = true; }
void launch_bf16_linear_f32_out(const __nv_bfloat16*, const __nv_bfloat16*, float* out, int M, int N, int, cublasHandle_t, cudaStream_t) {
    for (int m = 0; m < M; ++m) {
        if (drafting && draft_logits) draft_logits(m, out + static_cast<size_t>(m) * N, N);
        if (!drafting && target_logits) target_logits(text.data(), static_cast<int>(text.size()) - M + m + 1, out + static_cast<size_t>(m) * N, N);
    }
}

void launch_kv_append(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16* c_kv, __nv_bfloat16*, int M, int prev, int ring, cudaStream_t, const int32_t* d_pos) {
    if (d_pos) prev = *d_pos;
    text.resize(prev); text.insert(text.end(), words.begin(), words.end());
    for (int m = 0; m < M; ++m) {
        const int pos = prev + m, slot = ring > 0 ? pos % ring : pos;
        void* row = c_kv + static_cast<size_t>(slot) * kKvLoraRank;
        const KvTag tag{pos, words[m]};
        if (inside(row, kKvLoraRank * 2)) std::memcpy(row, &tag, sizeof(tag)); else ++count.kv_rows_outside;
    }
}

void launch_absorbed_flash_mla(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16* c_kv, const __nv_bfloat16*, const __nv_bfloat16*,
                               const int32_t* sparse, __nv_bfloat16*, float*, int M, int, int prev, int, int window, int ring, float, cudaStream_t, const int32_t* d_pos MLA_MORE) {
    if (sparse) return;
    if (d_pos) prev = *d_pos;
    for (int p = window > 0 ? std::max(0, prev + 1 - window) : 0; p < prev + M; ++p) {
        KvTag tag;
        const void* row = c_kv + static_cast<size_t>(ring > 0 ? p % ring : p) * kKvLoraRank;
        if (!inside(row, kKvLoraRank * 2)) continue;
        std::memcpy(&tag, row, sizeof(tag));
        if (tag.pos != p || tag.word != text[p]) ++count.kv_rows_of_other_text;
    }
}

// The 8-bit copy of the KV rows a longer step reads: row i of the copy is for position start + i
static int copy_start = 0;
void launch_quant_kv_bf16_to_fp8(const __nv_bfloat16* c_kv, const __nv_bfloat16*, uint8_t* out, float2*, int rows, int start, int ring, cudaStream_t) {
    copy_start = start;
    for (int i = 0; i < rows; ++i) {
        const void* row = c_kv + static_cast<size_t>(ring > 0 ? (start + i) % ring : start + i) * kKvLoraRank;
        void* copy = out + static_cast<size_t>(i) * (kKvLoraRank + kQkRopeDim);
        if (inside(row, kKvLoraRank * 2) && inside(copy, kKvLoraRank + kQkRopeDim)) std::memcpy(copy, row, sizeof(KvTag)); else ++count.kv_rows_outside;
    }
}

void launch_absorbed_flash_mla_fp8(const __nv_bfloat16*, const __nv_bfloat16*, const uint8_t* kv, const float2*, const __nv_bfloat16*, const int32_t* sparse,
                                   __nv_bfloat16*, int M, int, int prev, int, int, int window, float, cudaStream_t) {
    if (sparse) return;
    for (int i = window > 0 ? std::max(0, prev + 1 - window) : 0; i < prev + M; ++i) {
        KvTag tag;
        const void* row = kv + static_cast<size_t>(i) * (kKvLoraRank + kQkRopeDim);
        if (!inside(row, sizeof(tag))) continue;
        std::memcpy(&tag, row, sizeof(tag));
        if (tag.pos != copy_start + i || tag.word != text[copy_start + i]) ++count.kv_rows_of_other_text;
    }
}

void launch_local_argmax_f32(const float*, ArgmaxPair* out, int M, int, int, cudaStream_t) {
    for (int m = 0; m < M && !words.empty(); ++m) out[m] = {1.0f, next_word(words[words.size() - M + m]), 0, 0};
}

// Every fourth guess is wrong
void launch_dfly_argmax_to_tok(const ArgmaxPair*, int, int32_t* prev, int32_t* out, cudaStream_t) {
    if (draft_word) { *prev = *out = draft_word(*prev); return; }
    *prev = *out = next_word(*prev) + (++draft_calls % 4 == 0);
}
} // namespace hy41::kernels

namespace hy41::comm {
DirectComm::~DirectComm() = default;
bool DirectComm::init(const CommConfig& cfg, std::string*) { rank_ = cfg.rank; world_size_ = cfg.world_size; return true; }
void DirectComm::destroy() {}
void DirectComm::expect_close() {}
bool DirectComm::tcp_barrier() { return true; }
bool DirectComm::send_step(uint32_t op) { if (lost()) return false; return peer_fd < 0 || put(&op, 4); }
bool DirectComm::recv_op(uint32_t* op) { return peer_fd >= 0 && get(op, 4); }
bool DirectComm::bcast_step(void* p, size_t n) { if (lost()) return false; return peer_fd < 0 || (rank_ == 0 ? put(p, n) : get(p, n)); }
bool DirectComm::ring_wait_idle() { return true; }
bool DirectComm::allgather_small(const void* mine, void* all, size_t n) {
    if (lost()) return false;
    if (peer_fd >= 0 && world_size_ == 2) {
        std::memcpy(static_cast<uint8_t*>(all) + n * rank_, mine, n);
        return put(mine, n) && get(static_cast<uint8_t*>(all) + n * (1 - rank_), n);
    }
    std::memcpy(all, engram_masks, n * world_size_);
    std::memcpy(static_cast<uint8_t*>(all) + n * rank_, mine, n);
    return true;
}
void DirectComm::allreduce_bf16_inplace(__nv_bfloat16*, size_t, cudaStream_t) {}
void DirectComm::allreduce_post_norm_bf16(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t) {}
void DirectComm::ring_allgather_raw(const void* mine, void* all, size_t n, cudaStream_t) {
    for (int r = 0; r < world_size_; ++r) std::memcpy(static_cast<uint8_t*>(all) + n * r, mine, n);
}
void DirectComm::ring_allgather_bulk(const void* mine, void* all, size_t n, cudaStream_t s) { ring_allgather_raw(mine, all, n, s); }
void DirectComm::ring_shift_right_raw(const void* mine, void* got, size_t n, cudaStream_t) { std::memcpy(got, mine, n); }
void DirectComm::ring_reduce_scatter_bf16(const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t) {}
void DirectComm::ring_broadcast_raw(int, void*, size_t, cudaStream_t) { ++count.broadcasts; }
} // namespace hy41::comm

namespace hy41 {
ModelWeights::~ModelWeights() = default;
void ModelWeights::destroy() {}
bool ModelWeights::build_dp_prefill_weights(comm::DirectComm&, std::string*) { return true; } // none here, so prompts take the normal path
bool ModelWeights::load(const std::string&, int rank, int world, std::string*) {
    tp_rank_ = rank; tp_world_ = world; vocab_loc_ = kVocab / world; vocab_off_ = rank * vocab_loc_;
    for (int i = 0; i < kNumLayers; ++i) {
        layers[i].is_moe = i > 0;
        layers[i].attn.is_dsa = is_dsa_layer(i);
        layers[i].attn.heads_loc = num_heads_for_layer(i) / world;
        layers[i].dense.inter_loc = kDenseInter / world;
        layers[i].moe.inter_loc = kMoeInter / world;
    }
    for (auto& l : dfly.layers) { l.heads_loc = kDflyHeads / world; l.inter_loc = kDflyInter / world; }
    dfly.present = true;
    engram_lookup_table.assign(kVocab, 0);
    for (int i = 0; i < kVocab; ++i) engram_lookup_table[i] = i % kEngramCompressedVocab;
    for (auto& s : engram_head_primes) s.fill(61);
    return true;
}
} // namespace hy41
