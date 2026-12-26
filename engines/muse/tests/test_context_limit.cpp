// CPU test, no GPU: the real MuseEngine::generate with the kernels replaced by checks.
// Every KV row it asks for must lie inside the cache, for long prompts, long answers and draft rounds with tree forks.
//   g++ -std=c++17 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_context_limit.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -o /tmp/t && /tmp/t
// test_penalties.cpp includes this file with OWN_MODEL set and brings a model that picks words.
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#define private public
#include "../src/muse_engine.cpp"
#undef private

static int g_last_row = -1, g_fail = 0;
static bool g_forks = false;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

extern "C" {
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { std::memmove(d, s, n); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaGetStreamDeviceId(cudaStream_t) { return cudaSuccess; }
}

namespace muse {
bool kernels::fp8_prefill_enabled() { return false; }
#ifndef OWN_MODEL
void kernels::embed_and_rms_norm(const LinearWeight&, const int32_t*, __nv_bfloat16*, int, float, cudaStream_t) {}
#endif
void kernels::rms_norm_bf16(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t, int8_t*, float*, float*, int, bool) {}
void kernels::fused_qkva_forward(const LinearWeight&, const LinearWeight&, const LinearWeight&, const LinearWeight&, const __nv_bfloat16*,
    __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t, const int8_t*, const float*, const float*, int) {}
#ifndef OWN_MODEL
void kernels::qk_norm_rope_kv_store(__nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
    const int32_t*, int start_pos, __nv_bfloat16*, __nv_bfloat16*, int M, int, int, int, int kv_cap, bool is_sliding, float, cudaStream_t, const int32_t*) {
    g_last_row = std::max(g_last_row, start_pos + M - 1);
    CHECK(is_sliding || start_pos + M <= kv_cap);
}
void kernels::gated_gqa_attention(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, int, int, int,
    int, int, int, bool, bool, float, cudaStream_t, const uint32_t*, int, const int32_t*, int, const int32_t*) {}
#endif
void kernels::quantize_bf16_to_q8(const __nv_bfloat16*, int8_t*, float*, float*, int, int, int, cudaStream_t) {}
void kernels::linear_forward(const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t, const int8_t*, const float*, const float*, int, bool) {}
void kernels::fused_gate_up_swiglu_forward(const LinearWeight&, const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t,
    const int8_t*, const float*, const float*, int, bool, bool, int8_t*, float*, float*, int) {}
#ifndef OWN_MODEL
void kernels::lm_head_forward_f32(const LinearWeight&, const __nv_bfloat16*, float*, int, float, float, cudaStream_t, const int8_t*, const float*, const float*, int) {}
void kernels::sample_shard_rows(const float*, int M, int, int, float, uint64_t, int, int, float, float, TopKCand* best, RowFilterPacket*, cudaStream_t, int, int) {
    for (int r = 0; r < M; ++r) best[r] = {1.0f, 5};
}
#endif
void comm::DirectComm::allreduce_sandwich_norm_bf16(const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, float,
    cudaStream_t, int8_t*, float*, float*, int, bool) {}
bool comm::DirectComm::ring_bulk_ok() const noexcept { return false; }
comm::DirectComm::~DirectComm() {}
DFlash2Runtime::~DFlash2Runtime() {}
void DFlash2Runtime::reset_kv() { kv_len_ = 0; }
void DFlash2Runtime::reset_active_vocab() {}
void DFlash2Runtime::note_token(int32_t) {}
void DFlash2Runtime::note_tokens(const int32_t*, int) {}
void DFlash2Runtime::commit_taps(const __nv_bfloat16*, int n, cudaStream_t) { kv_len_ += n; }
#ifndef OWN_MODEL
void DFlash2Runtime::propose(int32_t, int depth, float, float, uint64_t, int, std::vector<int32_t>& ids, std::vector<int32_t>* alt, std::vector<float>* m, cudaStream_t) {
    ids.assign(depth, 5);
    if (alt) alt->assign(depth, 6);
    if (m) m->assign(depth, 0.1f);
}
#endif
void AdaptiveDraftController::reset(int, bool) {}
int  AdaptiveDraftController::try_prompt_lookup(const std::vector<int32_t>&, int, std::vector<int32_t>&) { return 0; }
int  AdaptiveDraftController::choose_depth(int rem, bool) const { return std::min(15, rem - 1); }
int  AdaptiveDraftController::select_tree_forks(int depth, bool, const std::vector<int32_t>&, const std::vector<int32_t>&, const std::vector<float>&, int f[2]) const {
    if (!g_forks || depth < 4) return 0;
    f[0] = 0; f[1] = 1;
    return 2;
}
void AdaptiveDraftController::observe_ar(double) {}
void AdaptiveDraftController::observe_spec(int, int, double, double, bool, bool) {}
}  // namespace muse

#ifndef OWN_MODEL
int main() {
    using namespace muse;
    alignas(MuseEngine) static char mem[sizeof(MuseEngine)];
    auto& e = *new (mem) MuseEngine;  // never destroyed: there is no GPU state to free
    static std::vector<char> dev(1 << 20);
    e.full_cap_ = 4096;
    e.max_chunk_ = 512;
    e.initialized_ = true;
    e.opts_.enable_graphs = false;
    e.d_tokens_ = e.d_positions_ = reinterpret_cast<int32_t*>(dev.data());
    e.d_tree_mask_ = reinterpret_cast<uint32_t*>(dev.data());
    e.d_best_ = e.h_best_ = dev.data() + 65536;
    e.weights_.cfg.vocab_size = 1000;
    e.weights_.cfg.eos_token_ids = {7};
    e.weights_.cfg.num_layers = 1;  // one NoPE layer
    e.weights_.layers.resize(1);
    e.weights_.layers[0].is_sliding = false;
    e.d_k_cache_.resize(1);
    e.d_v_cache_.resize(1);
    e.dflash2_.weights_ = &e.dflash_weights_;
    e.dflash_weights_.cfg.target_layer_ids.clear();

    for (int mode = 0; mode < 3; ++mode) {  // plain decode, drafts, drafts with tree forks
        e.dflash2_.initialized_ = mode > 0;
        g_forks = mode == 2;
        for (int plen : {10, 4000, 4090, 4094, 4095, 4096, 9000}) {
            for (int want : {1, 50, 100000}) {
                e.cached_seq_.clear();
                g_last_row = -1;
                GenerateResult res;
                SamplingParams sp;
                sp.max_tokens = want;
                std::string err;
                const bool ok = e.generate(std::vector<int32_t>(plen, 3), sp, res, nullptr, &err);
                CHECK(ok == (plen <= 4094));
                if (!ok) { CHECK(!err.empty()); CHECK(g_last_row < 0); continue; }
                CHECK(static_cast<int>(res.tokens.size()) == std::min(want, 4096 - plen - 1));  // unchanged when it fits
            }
        }
    }
    e.dflash2_.initialized_ = false;
    for (int32_t bad : {-1, 1000, 2000000000}) {
        GenerateResult res;
        std::string err;
        CHECK(!e.generate({3, bad, 3}, SamplingParams{}, res, nullptr, &err));
        CHECK(!err.empty());
    }
    std::printf(g_fail ? "%d checks failed\n" : "OK\n", g_fail);
    std::fflush(stdout);
    std::_Exit(g_fail != 0);
}
#endif
