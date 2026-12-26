// CPU test, no GPU: repetition_penalty, presence_penalty and frequency_penalty give the same answer with drafts and tree forks as without,
// on one rank and on two. The real generate() and worker loop run against a made-up model that likes to repeat itself; the right answer is
// worked out here word by word, counting afresh each time.
//   g++ -std=c++17 -O1 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_penalties.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -lpthread -o /tmp/t && /tmp/t
#define OWN_MODEL
#include "test_context_limit.cpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <thread>

static constexpr int kWords = 96, kRows = 32;
using Words = std::vector<int32_t>;

static uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352d; h ^= h >> 15; h *= 0x846ca68b; return h ^ (h >> 16); }
static uint32_t g_salt = 1;
// Logits above and below 0; they depend on the last two words, and the last word is liked again
static std::vector<float> model(const Words& text) {
    uint32_t h = mix(g_salt * 7919);
    for (size_t i = text.size() < 2 ? 0 : text.size() - 2; i < text.size(); ++i) h = mix(h * 31 + text[i]);
    std::vector<float> l(kWords);
    for (int t = 0; t < kWords; ++t) l[t] = 3.0f * (mix(h + t * 2654435761u) % 65536) / 65536.0f - 1.0f;
    l[text.back()] += 1.5f;
    return l;
}
static float noise(uint64_t seed, int at, int tok) { return -std::log(-std::log((mix(uint32_t(seed) + at * 131071u + tok * 2654435761u) % 65535 + 1) / 65537.0f)); }

// What one rank holds: its columns, the word in each KV slot, and the text each row of this pass has seen
struct Rank { int id = 0, world = 1; bool block16 = false; const int32_t* tokens = nullptr; Words kv = Words(4096); std::vector<Words> rows; };
static thread_local Rank me;
static int word_of(int loc) { return me.block16 ? ((loc >> 4) * me.world + me.id) * 16 + (loc & 15) : me.id * (kWords / me.world) + loc; }
static int g_applied = 0;
static std::function<void(int depth, int at, Words& ids, Words* alt)> g_draft;

extern "C" {
cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
}

// The control link between the ranks
static std::mutex g_mu;
static std::condition_variable g_cv;
static std::deque<std::vector<char>> g_link;
static std::vector<char> g_share[2];
static int g_round[2];

namespace muse {
namespace comm {
bool DirectComm::bcast_ctrl(void* p, size_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    if (rank_ == 0) { g_link.emplace_back(static_cast<char*>(p), static_cast<char*>(p) + n); g_cv.notify_all(); return true; }
    g_cv.wait(lk, [] { return !g_link.empty(); });
    if (g_link.front().size() != n) { std::printf("FAIL: rank 1 expects %zu bytes, rank 0 sent %zu\n", n, g_link.front().size()); std::fflush(stdout); std::_Exit(1); }
    std::memcpy(p, g_link.front().data(), n);
    g_link.pop_front();
    return true;
}
bool DirectComm::bcast_step(void* p, size_t n) { return bcast_ctrl(p, n); }
bool DirectComm::send_step(uint32_t op) { return bcast_ctrl(&op, 4); }
bool DirectComm::recv_op(uint32_t* op) { return bcast_ctrl(op, 4); }
bool DirectComm::allgather_small(const void* mine, void* all, size_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    const int round = ++g_round[rank_];
    g_cv.wait(lk, [&] { return g_round[1 - rank_] >= round - 1 && g_share[rank_].empty(); });   // the last round is read
    g_share[rank_].assign(static_cast<const char*>(mine), static_cast<const char*>(mine) + n);
    g_cv.notify_all();
    g_cv.wait(lk, [&] { return g_share[1 - rank_].size() == n; });
    std::memcpy(static_cast<char*>(all) + (1 - rank_) * n, g_share[1 - rank_].data(), n);
    std::memcpy(static_cast<char*>(all) + rank_ * n, mine, n);
    g_share[1 - rank_].clear();
    g_cv.notify_all();
    return true;
}
}  // namespace comm

void kernels::embed_and_rms_norm(const LinearWeight&, const int32_t* tokens, __nv_bfloat16*, int, float, cudaStream_t) { me.tokens = tokens; }
void kernels::qk_norm_rope_kv_store(__nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
    const int32_t*, int start_pos, __nv_bfloat16*, __nv_bfloat16*, int M, int, int, int, int, bool, float, cudaStream_t, const int32_t*) {
    std::copy(me.tokens, me.tokens + M, me.kv.begin() + start_pos);
}
void kernels::gated_gqa_attention(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, int M, int, int, int,
    int, int start_pos, int, bool, bool, float, cudaStream_t, const uint32_t* tree_mask, int, const int32_t*, int, const int32_t*) {
    me.rows.assign(M, Words(me.kv.begin(), me.kv.begin() + start_pos));
    for (int r = 0; r < M; ++r) for (int b = 0; b < M; ++b) if (tree_mask ? tree_mask[r] >> b & 1 : b <= r) me.rows[r].push_back(me.kv[start_pos + b]);
}
void kernels::copy_kv_slot_bf16(__nv_bfloat16*, __nv_bfloat16*, int, int, int, int src, int dst, bool, cudaStream_t) { me.kv[dst] = me.kv[src]; }
void kernels::lm_head_forward_f32(const LinearWeight&, const __nv_bfloat16*, float* out, int M, float, float, cudaStream_t, const int8_t*, const float*, const float*, int) {
    const int loc = kWords / me.world;
    for (int r = 0; r < M; ++r) {
        const auto l = model(me.rows[me.rows.size() - M + r]);
        for (int i = 0; i < loc; ++i) out[r * loc + i] = l[word_of(i)];
    }
}
void kernels::apply_token_penalties(float* logits, const TokenPenalty* p, int n_all, int n_rows, int M, int loc, cudaStream_t) {
    std::set<std::pair<int, int>> once;
    ++g_applied;
    for (int e = 0; e < n_all + n_rows; ++e) {
        CHECK(p[e].loc >= 0 && p[e].loc < loc && p[e].row >= 0 && p[e].row < M);
        for (int r = 0; r < M; ++r) if (e < n_all || r == p[e].row) CHECK(once.insert({r, p[e].loc}).second);   // the GPU does all of them at once
    }
    for (int i = 0; i < n_all * M + n_rows; ++i) apply_token_penalty(logits, p, i, n_all, M, loc);
}
void kernels::sample_shard_rows(const float* l, int M, int loc, int, float temp, uint64_t seed, int at, int, float, float, TopKCand* best, RowFilterPacket*, cudaStream_t, int, int) {
    for (int r = 0; r < M; ++r) {
        best[r] = {-1e30f, 0};
        for (int i = 0; i < loc; ++i) {
            const int t = word_of(i);
            const float v = temp > 0 ? l[r * loc + i] / temp + noise(seed, at + r, t) : l[r * loc + i];
            if (v > best[r].val || (v == best[r].val && t < best[r].id)) best[r] = {v, t};
        }
    }
}
void DFlash2Runtime::propose(int32_t, int depth, float, float, uint64_t, int at, std::vector<int32_t>& ids, std::vector<int32_t>* alt, std::vector<float>* m, cudaStream_t) {
    ids.assign(depth, 0);
    if (m) m->assign(depth, 0.1f);
    if (me.id == 0) g_draft(depth, at, ids, alt);
}
}  // namespace muse

using namespace muse;
static MuseEngine& engine(int rank, int world, bool block16) {
    auto& e = *new (std::calloc(1, sizeof(MuseEngine) + 64)) MuseEngine;   // never destroyed: there is no GPU state to free
    char* dev = static_cast<char*>(std::calloc(1, 1 << 20));
    e.full_cap_ = 4096; e.max_chunk_ = 512; e.initialized_ = true; e.opts_.enable_graphs = false; e.opts_.rank = rank;
    e.d_tokens_ = reinterpret_cast<int32_t*>(dev); e.d_positions_ = reinterpret_cast<int32_t*>(dev + 65536); e.d_tree_mask_ = reinterpret_cast<uint32_t*>(dev + 131072);
    e.d_best_ = dev + 196608; e.h_best_ = dev + 262144;
    e.d_logits_ = static_cast<float*>(std::malloc(kRows * kWords * sizeof(float)));
    e.weights_.cfg.vocab_size = kWords; e.weights_.cfg.eos_token_ids = {}; e.weights_.cfg.num_layers = 1;
    e.weights_.layers.resize(1); e.weights_.layers[0].is_sliding = false;
    e.weights_.world_size = world; e.weights_.rank = rank; e.weights_.vocab_loc = kWords / world;
    e.weights_.vocab_off = block16 ? 0 : rank * kWords / world; e.weights_.vocab_block16 = block16;
    e.d_k_cache_.resize(1); e.d_v_cache_.resize(1);
    e.dflash2_.weights_ = &e.dflash_weights_; e.dflash_weights_.cfg.target_layer_ids.clear();
    e.dflash2_.initialized_ = true;
    e.comm_.rank_ = rank; e.comm_.world_size_ = world;
    me = Rank{}; me.id = rank; me.world = world; me.block16 = block16;
    return e;
}

// DirectComm::alive(), by its symbol so that this also builds where the class doesn't have it.
extern "C" bool _ZNK4muse4comm10DirectComm5aliveEv(const void*) { return true; }

int main() {
    long words = 0, changed = 0, answers = 0;
    for (int mode = 0; mode < 3; ++mode) {   // one rank; two ranks; two ranks with the word list dealt out in blocks of 16
        const int world = mode ? 2 : 1;
        std::thread other;
        if (world == 2) other = std::thread([&] { std::string err; CHECK(engine(1, 2, mode == 2).run_worker_loop(&err)); });
        auto& e = engine(0, world, mode == 2);
        const float sets[][3] = {{1, 0, 0}, {1.3f, 0, 0}, {1, 0.7f, 0}, {1, 0, 0.4f}, {1.2f, 0.5f, 0.3f}, {0.9f, -0.5f, -0.1f}};
        for (int i = 0; i < 120; ++i) {
            g_salt = 100 + i / 24;
            SamplingParams sp;
            sp.max_tokens = i % 7 == 6 ? 9 : 80; sp.top_k = 0; sp.top_p = 1.0f; sp.temperature = i / 6 % 2 ? 0.7f : 0.0f; sp.seed = 9 + i;
            sp.repetition_penalty = sets[i % 6][0]; sp.presence_penalty = sets[i % 6][1]; sp.frequency_penalty = sets[i % 6][2];
            const bool off = i % 6 == 0;
            Words prompt(20 + i);
            for (size_t k = 0; k < prompt.size(); ++k) prompt[k] = (k * 7 + i) % 23;
            auto next = [&](const Words& text, bool penalties) {
                auto l = model(text);
                int best = 0; float top = -1e30f;
                for (int t = 0; t < kWords; ++t) {
                    const auto in_answer = std::count(text.begin() + prompt.size(), text.end(), t), in_all = std::count(text.begin(), text.end(), t);
                    if (penalties && in_all) l[t] = l[t] > 0 ? l[t] / sp.repetition_penalty : l[t] * sp.repetition_penalty;
                    if (penalties && in_answer) l[t] -= sp.presence_penalty + sp.frequency_penalty * float(in_answer);
                    const float v = sp.temperature > 0 ? l[t] / sp.temperature + noise(sp.seed, int(text.size()), t) : l[t];
                    if (v > top) { top = v; best = t; }
                }
                return best;
            };
            Words right = prompt, plain = prompt;
            for (int k = 0; k < sp.max_tokens; ++k) { right.push_back(next(right, true)); plain.push_back(next(plain, false)); }
            CHECK(!off || right == plain);
            changed += right != plain; ++answers;

            for (int how = 0; how < 3; ++how) {   // no drafts; drafts; drafts with tree forks
                e.opts_.enable_dflash2 = how > 0; g_forks = how == 2;
                uint32_t guesses = i * 1000;
                // Mostly right; else blind to the penalties, or wrong with the right word as second choice, or plain wrong
                g_draft = [&](int depth, int at, Words& ids, Words* alt) {
                    if (alt) alt->assign(depth, 1);
                    Words text(right.begin(), right.begin() + std::min<size_t>(at, right.size()));
                    for (int j = 0; j < depth; ++j) {
                        const uint32_t luck = mix(++guesses) % 12;
                        const int good = next(text, true);
                        ids[j] = luck == 0 ? 2 : luck < 3 ? next(text, false) : luck < 5 ? (good + 1) % kWords : good;
                        if (alt && ids[j] != good) (*alt)[j] = good;
                        text.push_back(ids[j]);
                    }
                };
                GenerateResult res;
                std::string err;
                g_applied = 0;
                CHECK(e.generate(prompt, sp, res, nullptr, &err));
                if (res.tokens != Words(right.begin() + prompt.size(), right.end())) { ++g_fail; std::printf("FAIL: ranks %d, answer %d, way %d differs\n", mode, i, how); }
                CHECK(off ? g_applied == 0 : g_applied > 0);   // off: nothing extra runs
                words += res.tokens.size();
            }
        }
        if (world == 2) { e.comm_.send_step(static_cast<uint32_t>(CtrlOp::Shutdown)); other.join(); CHECK(g_link.empty()); }
    }
    std::printf("%ld words, the penalties changed %ld of %ld answers\n", words, changed, answers);
    CHECK(changed > answers / 2);
    std::printf(g_fail ? "%d checks failed\n" : "OK\n", g_fail);
    std::fflush(stdout);
    std::_Exit(g_fail != 0);
}
