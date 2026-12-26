// CPU only. Build as for test_context_limit.cpp, reusing its no-op kernels.
#define main run_context_limits
#include "test_context_limit.cpp"
#undef main
#include <cassert>

static int calls, fail_at, later_gathers;
namespace muse {
bool comm::DirectComm::send_step(uint32_t) { return ++calls != fail_at; }
bool comm::DirectComm::bcast_step(void*, size_t) { return ++calls != fail_at; }
bool comm::DirectComm::bcast_ctrl(void*, size_t) { return ++calls != fail_at; }
bool comm::DirectComm::allgather_small(const void* src, void* dst, size_t n) {
    if (fail_at && calls >= fail_at) ++later_gathers;
    for (int r = 0; r < world_size_; ++r) std::memcpy(static_cast<char*>(dst) + r*n, src, n);
    return true;
}
void kernels::apply_logit_mask_f32(float*, const uint64_t*, int, int, int, cudaStream_t, int, int) {}
void kernels::apply_token_penalties(float*, const TokenPenalty*, int, int, int, int, cudaStream_t) {}
}

// DirectComm::alive(), by its symbol so that this also builds where the class doesn't have it.
extern "C" bool _ZNK4muse4comm10DirectComm5aliveEv(const void*) { return true; }

int main() {
    using namespace muse;
    auto& e = *new MuseEngine; // CPU stand-ins have no device teardown
    static std::vector<char> mem(1 << 20);
    e.full_cap_ = 4096;
    e.max_chunk_ = 512;
    e.opts_.enable_graphs = false;
    e.opts_.enable_dflash2 = true;
    e.d_tokens_ = e.d_positions_ = reinterpret_cast<int32_t*>(mem.data());
    e.d_tree_mask_ = reinterpret_cast<uint32_t*>(mem.data());
    e.d_best_ = e.h_best_ = mem.data() + 65536;
    uint64_t mask[16];
    e.d_logit_mask_ = mask;
    e.d_logit_mask_words_ = 16;
    static kernels::TokenPenalty penalties[256];
    e.d_penalties_ = penalties;
    e.d_penalties_cap_ = 256;
    e.weights_.cfg.vocab_size = 1000;
    e.weights_.vocab_loc = 1000;
    e.weights_.cfg.num_layers = 1;
    e.weights_.layers.resize(1);
    e.d_k_cache_.resize(1);
    e.d_v_cache_.resize(1);
    e.dflash2_.weights_ = &e.dflash_weights_;
    const std::vector<int32_t> input(520, 3);
    for (int world : {1, 2, 4}) for (int mode : {0, 1, 2, 3, 4, 5}) { // plain, drafts, mask; then the same with penalties
        e.comm_.world_size_ = e.opts_.world_size = world;
        e.dflash2_.initialized_ = g_forks = (mode % 3 == 1);
        SamplingParams sp;
        sp.max_tokens = 12;
        if (mode >= 3) { sp.repetition_penalty = 1.2f; sp.presence_penalty = 0.5f; }
        if (mode % 3 == 2) sp.logit_mask_fn = [](const auto&, auto& bits) { bits.assign(16, ~0ULL); };
        int total = 0, missed = 0;
        for (fail_at = 0; fail_at <= total; ++fail_at) {
            calls = later_gathers = 0;
            e.initialized_ = true;
            e.cached_seq_.clear();
            GenerateResult result;
            std::string error;
            const bool ok = e.generate(input, sp, result, nullptr, &error);
            if (!fail_at) {
                assert(ok && result.tokens == std::vector<int32_t>(12, 5));
                total = calls;
                assert(world == 1 ? !total : total > 6);
            } else if (ok || error.empty() || calls != fail_at || later_gathers ||
                       e.generate(input, sp, result, nullptr, &error) || calls != fail_at) {
                ++missed;
            }
        }
        std::printf("world=%d mode=%d calls=%d missed=%d\n", world, mode, total, missed);
        g_fail += missed;
    }
    return g_fail != 0;
}
