// ============================================================================
// hy41_engine.cu — Full 42-Layer Hy4.1-flash Native Blackwell Engine
//                  (TP=1 / TP=2 / TP=4, SSD io_uring Engram, Super-iHC,
//                   Compressed Indexer + FlashMLA, NVFP4 LatentMoE,
//                   Prefix Cache, O(1) DFly2.1 Rollback & Speculative Loop)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_engine.h"
#include "hy41_sampling.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace hy41 {
namespace {

// Zero-cost O(1) 4-gram Suffix Drafter (Skeleton-SAM, K <= 15 draft tokens in <1 us!)
// Strictly 0-ULP target-verified; falls back seamlessly to DFly2.1 on novel prose!
struct FastSuffixDrafter {
    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x9e3779b97f4a7c15ULL;
        h = (h ^ (h >> 31)) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d));
        return h ^ (h >> 30);
    }

    std::unordered_map<uint64_t, int32_t> head_;
    std::vector<int32_t> prev_;
    int indexed_ = 0;

    void reset() { head_.clear(); prev_.clear(); indexed_ = 0; }

    void sync(const std::vector<int32_t>& hist) {
        const int n = static_cast<int>(hist.size());
        if (n < indexed_) reset();
        if (n < 4) return;
        if (static_cast<int>(prev_.size()) < n) prev_.resize(n, -1);
        // Keep history indexed up to n - 1 (don't index the active tip n-1 yet until next token)
        int start = std::max(3, indexed_);
        for (int i = start; i < n - 1; ++i) {
            uint64_t h = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
            auto it = head_.find(h);
            prev_[i] = (it != head_.end()) ? it->second : -1;
            head_[h] = i;
        }
        indexed_ = std::max(indexed_, n - 1);
    }

    int propose(const std::vector<int32_t>& hist, int32_t anchor_tok, int min_match, int max_k,
                std::vector<int32_t>& out)
    {
        out.clear();
        const int n = static_cast<int>(hist.size());
        if (n < 3 || max_k <= 0) return 0;
        // Virtual sequence ends with [..., hist[n-3], hist[n-2], hist[n-1], anchor_tok]
        int32_t t0 = hist[n - 3], t1 = hist[n - 2], t2 = hist[n - 1], t3 = anchor_tok;
        auto it = head_.find(hash4(t0, t1, t2, t3));
        if (it == head_.end()) return 0;

        int best_p = -1;
        int best_len = 0;
        int p = it->second;
        for (int hops = 0; p >= 3 && hops < 6; ++hops, p = prev_[p]) {
            if (p + 1 >= n) continue;
            if (hist[p] != t3 || hist[p - 1] != t2 || hist[p - 2] != t1 || hist[p - 3] != t0) continue;
            int mlen = 4;
            int lim = std::min(p - 3, std::min(n - 3, 28));
            while (mlen - 4 < lim && hist[p - mlen] == hist[n - mlen]) ++mlen;
            if (mlen > best_len) {
                best_len = mlen;
                best_p = p;
                if (best_len >= 12) break;
            }
        }
        if (best_p < 0 || best_len < min_match) return 0;
        const int avail = (n - 1) - best_p;
        const int want = std::min(max_k, std::min(avail, 2 + best_len));
        if (want < 3) return 0;
        out.reserve(want);
        for (int j = 1; j <= want; ++j) {
            int32_t tok = hist[best_p + j];
            out.push_back(tok);
            if (tok == kEosTokId) break;
        }
        return static_cast<int>(out.size());
    }
};

#define HY41_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[hy41] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

enum WorkerOp : uint32_t {
    kOpShutdown = 0u,
    kOpReset    = 1u,
    kOpTruncate = 2u,
    kOpForward  = 3u,
    kOpRollback = 4u,
    kOpDfly     = 5u,
    kOpNllScore = 6u,
    kOpChat     = 7u,
};

// Steps on the list of earlier chats
enum ChatOp : int32_t {
    kChatRoom = 0, // is there still kChatKeepFree on every rank?
    kChatSave = 1, // copy the current chat to the end of the list, SWA rows from `arg` on, if every rank has room
    kChatLoad = 2, // make chat `arg` the current one and take it off the list
    kChatDrop = 3, // forget chat `arg`
};
struct ChatHeader {
    int32_t op;
    int32_t arg;
};
constexpr size_t kChatKeepFree  = 8ULL << 30; // earlier chats never take the last 8 GiB (the Engram LRU still grows after startup)
constexpr int    kChatMinTokens = 512;        // shorter chats are read again quickly
constexpr int    kChatSlack     = 64;         // a follow-up may differ in the last few tokens of the previous prompt

struct NllScoreHeader {
    int32_t row_off;
    int32_t row_cnt;
};

struct ForwardHeader {
    int32_t n;
    int32_t logit_rows;
    uint8_t record_rollback;
    uint8_t need_full_logits;
    uint8_t allow_graph;
    uint8_t gather_all_hidden;
};

struct RollbackHeader {
    int32_t retained;
    int32_t verify_n;
};

struct DflyHeader {
    int32_t anchor_tok;
    int32_t draft_k;
    int32_t accept_row_idx; // which row of post_norm_hidden to use (-1 = use d_last_post_norm_)
    float   temperature;
    float   top_p;
    float   conf_stop;
    uint8_t fuse012;
    uint8_t pad[3];
    uint64_t rng_state;
};

static std::vector<float> make_inv_freq(float theta) {
    std::vector<float> f(kQkRopeDim / 2);
    for (int i = 0; i < kQkRopeDim / 2; ++i) {
        f[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / kQkRopeDim));
    }
    return f;
}

} // namespace

struct Hy41Engine::Workspace {
    int max_m = 0;
    int max_h_loc = 0;
    int max_groups = 0;

    int32_t*       d_ids              = nullptr; // [max_m]
    __nv_bfloat16* d_hc_a             = nullptr; // [max_m, 4, 3072]
    __nv_bfloat16* d_hc_b             = nullptr; // [max_m, 4, 3072]
    __nv_bfloat16* d_normed           = nullptr; // [max_m, 3072]
    __nv_bfloat16* d_branch           = nullptr; // [max_m, 3072]
    __nv_bfloat16* d_branch_local     = nullptr; // [max_m, 3072]
    __nv_bfloat16* d_post_norm_hidden = nullptr; // [max_m, 3072]
    float*         d_post_gates       = nullptr; // [max_m, 4]
    float*         d_ihc_scratch      = nullptr; // [max_m * 9 * 64]
    int32_t*       d_ihc_done         = nullptr; // [max_m] zero-initialized atomic counter!

    // Engram (4 separate pinned buffers — zero H2D overwrite race on TP=1/TP=2!)
    uint16_t*      h_eng_pin[kNumEngramLayers] = {nullptr, nullptr, nullptr, nullptr}; // pinned host [max_m, 1536] each
    __nv_bfloat16* d_eng_slot_raw[kNumEngramLayers] = {nullptr, nullptr, nullptr, nullptr}; // [16, 1536] for monolithic 1-graph RAM Engram!
    __nv_bfloat16* d_eng_raw          = nullptr; // [max_m, 1536]
    __nv_bfloat16* d_eng_normed       = nullptr; // [max_m, 1536]
    __nv_bfloat16* d_eng_vk           = nullptr; // [16, 5 * 3072] K-sharded decode buffer
    __nv_bfloat16* d_eng_val          = nullptr; // [max_m, 3072]
    __nv_bfloat16* d_eng_keys         = nullptr; // [max_m, 4, 3072]
    uint8_t*       d_eng_mask         = nullptr; // [max_m]

    // Attention & Indexer
    __nv_bfloat16* d_qkvl             = nullptr; // [max_m, 1600 + max_h_loc * 256]
    __nv_bfloat16* d_q_c              = nullptr; // [max_m, 1024]
    __nv_bfloat16* d_c_kv_cur         = nullptr; // [max_m, 512]
    __nv_bfloat16* d_k_pe_cur         = nullptr; // [max_m, 64]
    __nv_bfloat16* d_gate             = nullptr; // [max_m, max_h_loc * 256]
    __nv_bfloat16* d_q_b              = nullptr; // [max_m, max_h_loc * 256]
    __nv_bfloat16* d_q_abs            = nullptr; // [max_m, max_h_loc * 512]
    __nv_bfloat16* d_q_pe             = nullptr; // [max_m, max_h_loc * 64]
    __nv_bfloat16* d_out_lat          = nullptr; // [max_m, max_h_loc * 512]
    __nv_bfloat16* d_attn_out         = nullptr; // [max_m, max_h_loc * 256]
    __nv_bfloat16* d_mla_tmp1         = nullptr; // [max_h_loc, max_m, 512]
    __nv_bfloat16* d_mla_tmp2         = nullptr; // [max_h_loc, max_m, 512]
    float*         d_mla_split        = nullptr; // [16 * max_h_loc * 16 * 514]

    __nv_bfloat16* d_ix_ktok          = nullptr; // [max_m, 128]
    __nv_bfloat16* d_ix_kfull         = nullptr; // [max_m + 4, 128]
    __nv_bfloat16* d_ix_q             = nullptr; // [max_m, 16 * 128]
    __nv_bfloat16* d_ix_w             = nullptr; // [max_m, 16]
    float*         d_ix_scores        = nullptr; // [max_m, max_groups]
    int32_t*       d_ix_tok_ids       = nullptr; // [max_m, 2048]

    // FFN & MoE
    __nv_bfloat16* d_dense_gu         = nullptr; // [max_m, 2 * dense_inter_loc]
    __nv_bfloat16* d_dense_mid        = nullptr; // [max_m, dense_inter_loc]
    float*         d_router_logits    = nullptr; // [max_m, 512]
    int32_t*       d_route_ids        = nullptr; // [max_m, 16]
    float*         d_route_w          = nullptr; // [max_m, 16]
    __nv_bfloat16* d_latent_in        = nullptr; // [max_m, 1536]
    __nv_bfloat16* d_latent_out       = nullptr; // [max_m, 1536]
    __nv_bfloat16* d_sh_gu            = nullptr; // [max_m, 2 * moe_inter_loc]
    __nv_bfloat16* d_sh_mid           = nullptr; // [max_m, moe_inter_loc]
    __nv_bfloat16* d_sh_out           = nullptr; // [max_m, 3072]
    kernels::Nvfp4MoeScratch moe_sc;

    // LM Head & Logits
    float*               d_logits_loc    = nullptr; // [16, vocab_loc]
    float*               d_logits_all    = nullptr; // [16, kVocab]
    kernels::ArgmaxPair* d_argmax_loc    = nullptr; // [16]
    kernels::ArgmaxPair* d_argmax_all    = nullptr; // [4 * 16]
    kernels::ArgmaxPair* h_argmax_all    = nullptr; // pinned [4 * 16]

    // Blackwell Block-32 MXFP8 & Certified INT8-g32 LM Head Workspaces
    kernels::MxFp8Workspace mx_ws;
    kernels::CertLmScratch  cert_sc;

    // Wave 6C DP-Prefill & Blackwell FP8 FlashMLA Buffers (~80 MB)
    int            max_m_loc          = 0;
    uint8_t*       d_kv_f8            = nullptr; // [max_seq, 576] E4M3 KV cache staging
    float2*        d_kv_sc            = nullptr; // [max_seq] dual (sc_nope, sc_rope)
    __nv_bfloat16* d_dp_swa_kv_loc    = nullptr; // [max_m_loc, 576]
    __nv_bfloat16* d_dp_swa_kv_win    = nullptr; // [max_m + kSlidingWindow, 576]
    __nv_bfloat16* d_dp_swa_ckv       = nullptr; // [max_swa_kv, 512]
    __nv_bfloat16* d_dp_swa_kpe       = nullptr; // [max_swa_kv, 64]
    __nv_bfloat16* d_dp_swa_k_nope    = nullptr; // [max_swa_kv, kSwaHeads * 192]
    __nv_bfloat16* d_dp_swa_v         = nullptr; // [max_swa_kv, kSwaHeads * 256]
    __nv_bfloat16* d_dp_dsa_pack_loc  = nullptr; // [max_m_loc, 704]
    __nv_bfloat16* d_dp_dsa_pack_all  = nullptr; // [max_m, 704]
    uint8_t*       d_dp_moe_pack_loc  = nullptr; // [max_m_loc, kMoeAgPackBytes]
    uint8_t*       d_dp_moe_pack_all  = nullptr; // [max_m, kMoeAgPackBytes]
    __nv_bfloat16* d_dp_latent_loc    = nullptr; // [max_m_loc, 1536]
    __nv_bfloat16* d_dp_hidden_all    = nullptr; // [max_m, 3072] (only used for gather_all_hidden NLL gate)

    // 5-Subgraph Distributed CUDA Graph staging & plan cache (M=1 AR & M=2..8 DFly2.1 Verify!)
    kernels::GraphStepMeta* d_graph_meta   = nullptr;
    kernels::GraphStepMeta* h_graph_meta   = nullptr; // pinned [1]
    int32_t*                h_ids_pin      = nullptr; // pinned [16]
    uint8_t*                h_eng_mask_pin = nullptr; // pinned [16]
    struct GraphPlan {
        int      n               = 0;
        int      logit_rows      = 0;
        bool     record_rollback = false;
        bool     has_engram      = false;
        int      num_subgraphs   = 0;
        cudaGraphExec_t exec[kNumEngramLayers + 1]{};
        uint64_t ring_ops[kNumEngramLayers + 1]{};
    };
    std::vector<GraphPlan> graph_plans;

    // Negotiated Engram owner per slot: -1=all local, >=0=owner rank, -2=disabled
    int  eng_owner[kNumEngramLayers] = {-2, -2, -2, -2};
    bool all_eng_ram                 = false; // True when every active Engram slot is RAM-resident -> 1 monolithic 42-layer CUDA graph!
};

Hy41Engine::Hy41Engine() = default;
Hy41Engine::~Hy41Engine() { destroy(); }

void Hy41Engine::destroy() {
    dfly2_destroy();
    if (ws_) {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(ws_->d_ids); cf(ws_->d_hc_a); cf(ws_->d_hc_b); cf(ws_->d_normed);
        cf(ws_->d_branch); cf(ws_->d_branch_local); cf(ws_->d_post_norm_hidden);
        cf(ws_->d_post_gates); cf(ws_->d_ihc_scratch); cf(ws_->d_ihc_done);
        for (int s = 0; s < kNumEngramLayers; ++s) {
            if (ws_->h_eng_pin[s]) { cudaFreeHost(ws_->h_eng_pin[s]); ws_->h_eng_pin[s] = nullptr; }
            cf(ws_->d_eng_slot_raw[s]);
        }
        cf(ws_->d_eng_raw); cf(ws_->d_eng_normed); cf(ws_->d_eng_vk); cf(ws_->d_eng_val); cf(ws_->d_eng_keys); cf(ws_->d_eng_mask);
        cf(ws_->d_qkvl); cf(ws_->d_q_c); cf(ws_->d_c_kv_cur); cf(ws_->d_k_pe_cur); cf(ws_->d_gate);
        cf(ws_->d_q_b); cf(ws_->d_q_abs); cf(ws_->d_q_pe); cf(ws_->d_out_lat); cf(ws_->d_attn_out);
        cf(ws_->d_mla_tmp1); cf(ws_->d_mla_tmp2); cf(ws_->d_mla_split);
        cf(ws_->d_ix_ktok); cf(ws_->d_ix_kfull); cf(ws_->d_ix_q); cf(ws_->d_ix_w);
        cf(ws_->d_ix_scores); cf(ws_->d_ix_tok_ids);
        cf(ws_->d_dense_gu); cf(ws_->d_dense_mid); cf(ws_->d_router_logits);
        cf(ws_->d_route_ids); cf(ws_->d_route_w); cf(ws_->d_latent_in); cf(ws_->d_latent_out);
        cf(ws_->d_sh_gu); cf(ws_->d_sh_mid); cf(ws_->d_sh_out);
        cf(ws_->moe_sc.d_mid); cf(ws_->moe_sc.d_exp_counts); cf(ws_->moe_sc.d_exp_offsets);
        cf(ws_->moe_sc.d_sorted_pairs); cf(ws_->moe_sc.d_active_exps); cf(ws_->moe_sc.d_num_active);
        cf(ws_->moe_sc.d_act_fp4); cf(ws_->moe_sc.d_act_sf); cf(ws_->moe_sc.d_act_row_s2); cf(ws_->moe_sc.d_out_f32); cf(ws_->moe_sc.d_pair_out);
        cf(ws_->d_logits_loc); cf(ws_->d_logits_all); cf(ws_->d_argmax_loc); cf(ws_->d_argmax_all);
        if (ws_->h_argmax_all) { cudaFreeHost(ws_->h_argmax_all); ws_->h_argmax_all = nullptr; }
        cf(ws_->mx_ws.d_lt_ws); cf(ws_->mx_ws.d_act_fp8); cf(ws_->mx_ws.d_act_sc_swz);
        if (ws_->mx_ws.lt) { cublasLtDestroy(ws_->mx_ws.lt); ws_->mx_ws.lt = nullptr; }
        cf(ws_->cert_sc.d_x_i8); cf(ws_->cert_sc.d_x_sc); cf(ws_->cert_sc.d_x_l2); cf(ws_->cert_sc.d_dx_l2);
        cf(ws_->cert_sc.d_lb); cf(ws_->cert_sc.d_approx_am); cf(ws_->cert_sc.d_cand_ids); cf(ws_->cert_sc.d_cand_cnt);
        cf(ws_->d_kv_f8); cf(ws_->d_kv_sc);
        cf(ws_->d_dp_swa_kv_loc); cf(ws_->d_dp_swa_kv_win);
        cf(ws_->d_dp_swa_ckv); cf(ws_->d_dp_swa_kpe); cf(ws_->d_dp_swa_k_nope); cf(ws_->d_dp_swa_v);
        cf(ws_->d_dp_dsa_pack_loc); cf(ws_->d_dp_dsa_pack_all);
        cf(ws_->d_dp_moe_pack_loc); cf(ws_->d_dp_moe_pack_all);
        cf(ws_->d_dp_latent_loc); cf(ws_->d_dp_hidden_all);
        cf(ws_->d_graph_meta);
        if (ws_->h_graph_meta)   { cudaFreeHost(ws_->h_graph_meta);   ws_->h_graph_meta = nullptr; }
        if (ws_->h_ids_pin)      { cudaFreeHost(ws_->h_ids_pin);      ws_->h_ids_pin = nullptr; }
        if (ws_->h_eng_mask_pin) { cudaFreeHost(ws_->h_eng_mask_pin); ws_->h_eng_mask_pin = nullptr; }
        for (auto& p : ws_->graph_plans) {
            for (int s = 0; s < p.num_subgraphs; ++s) {
                if (p.exec[s]) { cudaGraphExecDestroy(p.exec[s]); p.exec[s] = nullptr; }
            }
        }
        ws_->graph_plans.clear();
        ws_.reset();
    }
    for (auto& c : saved_chats_) cudaFree(c.d_rows);
    saved_chats_.clear();
    for (auto& d : state_.dsa) {
        if (d.d_c_kv) cudaFree(d.d_c_kv);
        if (d.d_k_pe) cudaFree(d.d_k_pe);
        if (d.d_grp_keys) cudaFree(d.d_grp_keys);
        if (d.d_tail_keys) cudaFree(d.d_tail_keys);
        if (d.d_last_topk_row) cudaFree(d.d_last_topk_row);
        if (d.d_saved_tok_keys) cudaFree(d.d_saved_tok_keys);
        if (d.d_saved_topk_rows) cudaFree(d.d_saved_topk_rows);
        if (d.d_prev_topk_row) cudaFree(d.d_prev_topk_row);
        d = DsaLayerState{};
    }
    for (auto& s : state_.swa) {
        if (s.d_c_kv) cudaFree(s.d_c_kv);
        if (s.d_k_pe) cudaFree(s.d_k_pe);
        s = SwaLayerState{};
    }
    if (d_last_post_norm_) { cudaFree(d_last_post_norm_); d_last_post_norm_ = nullptr; }
    if (d_inv_freq_dsa_) { cudaFree(d_inv_freq_dsa_); d_inv_freq_dsa_ = nullptr; }
    if (d_inv_freq_swa_) { cudaFree(d_inv_freq_swa_); d_inv_freq_swa_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (ev_comp_to_comm_) { cudaEventDestroy(ev_comp_to_comm_); ev_comp_to_comm_ = nullptr; }
    if (ev_comm_to_comp_) { cudaEventDestroy(ev_comm_to_comp_); ev_comm_to_comp_ = nullptr; }
    if (comm_stream_) { cudaStreamDestroy(comm_stream_); comm_stream_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    engram_.destroy();
    weights_.destroy();
    comm_.destroy();
}

bool Hy41Engine::init(const EngineConfig& cfg, std::string* err) {
    destroy();
    cfg_ = cfg;
    if (cfg_.engram_dir.empty()) cfg_.engram_dir = cfg_.pack_dir;

    HY41_CUDA_CHECK(cudaSetDevice(0));
    int prio_lo = 0, prio_hi = 0;
    HY41_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    HY41_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, prio_lo));
    HY41_CUDA_CHECK(cudaStreamCreateWithPriority(&comm_stream_, cudaStreamNonBlocking, prio_hi));
    HY41_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_to_comm_, cudaEventDisableTiming));
    HY41_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comm_to_comp_, cudaEventDisableTiming));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        return false;
    }
    cublasSetStream(cublas_, stream_);
    cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH);

    // 1. Initialize ConnectX-7 RoCEv2 Comm (TP=1/2/4)
    comm::CommConfig cc = cfg_.comm_cfg;
    cc.rank = cfg_.rank;
    cc.world_size = cfg_.world_size;
    if (!comm_.init(cc, err)) return false;

    // 2. Load sharded rank{r}.hy41 weight pack via parallel O_DIRECT
    std::string pack_path = cfg_.pack_dir + "/rank" + std::to_string(cfg_.rank) + ".hy41";
    if (!weights_.load(pack_path, cfg_.rank, cfg_.world_size, err)) return false;

    // 2b. Build GPU-resident Block-32 OCP MXFP8 + 100% 0-ULP Certified INT8-g32 LM Head shadows (~40ms)
    const char* exact_bf16_env = std::getenv("HY41_EXACT_BF16");
    const bool force_bf16 = (exact_bf16_env != nullptr && std::atoi(exact_bf16_env) != 0);
    const char* cert_env = std::getenv("HY41_CERT_HEAD");
    const bool want_mxfp8 = cfg_.enable_mxfp8 && !force_bf16;
    const bool want_cert  = cfg_.enable_cert_lm && !force_bf16 && (cert_env == nullptr || std::atoi(cert_env) != 0);
    if (!weights_.build_runtime_shadows(want_mxfp8, want_cert, err)) return false;

    // 3. Initialize SSD io_uring Engram + negotiate distributed ownership across all ranks!
    ws_ = std::make_unique<Workspace>();
    if (cfg_.enable_engram) {
        engram::EngramConfig ecfg;
        ecfg.dir = cfg_.engram_dir;
        ecfg.rank = cfg_.rank;
        ecfg.world_size = cfg_.world_size;
        ecfg.lru_bytes = cfg_.engram_lru_mb << 20;
        if (!engram_.init(ecfg, weights_.engram_lookup_table, weights_.engram_head_primes, err)) return false;

        uint32_t my_mask = 0u;
        uint32_t my_ram  = 0u;
        for (int s = 0; s < kNumEngramLayers; ++s) {
            if (engram_.local_owns(s))      my_mask |= (1u << s);
            if (engram_.is_ram_resident(s)) my_ram  |= (1u << s);
        }
        // With one rank no peer can supply a missing table. Keep automatic no-table mode.
        if (cfg_.world_size == 1 && (my_mask || !cfg.engram_dir.empty())) {
            for (int s = 0; s < kNumEngramLayers; ++s) {
                if (my_mask & (1u << s)) continue;
                if (err) *err = "Cannot open engram_L" + std::to_string(kEngramLayerIds[s]) +
                                ".bin in " + cfg_.engram_dir + ". Supply all four tables or use --no-engram.";
                return false;
            }
        }
        uint32_t my_packed = my_mask | (my_ram << 8);
        uint32_t all_packed[comm::kMaxWorld]{};
        if (!comm_.allgather_small(&my_packed, all_packed, sizeof(uint32_t))) {
            if (err) *err = "Engram ownership allgather failed";
            return false;
        }
        bool every_slot_ram = true;
        for (int s = 0; s < kNumEngramLayers; ++s) {
            bool all_have = true;
            bool all_ram  = true;
            for (int r = 0; r < cfg_.world_size; ++r) {
                if (!((all_packed[r] & 0xFFu) & (1u << s))) all_have = false;
                if (!(((all_packed[r] >> 8) & 0xFFu) & (1u << s))) all_ram = false;
            }
            if (all_have) {
                ws_->eng_owner[s] = -1; // Every rank reads locally!
                if (!all_ram) every_slot_ram = false;
            } else {
                int pref = s % cfg_.world_size;
                if ((all_packed[pref] & 0xFFu) & (1u << s)) {
                    ws_->eng_owner[s] = pref;
                } else {
                    ws_->eng_owner[s] = -2;
                    for (int r = 0; r < cfg_.world_size; ++r) {
                        if ((all_packed[r] & 0xFFu) & (1u << s)) { ws_->eng_owner[s] = r; break; }
                    }
                }
                if (ws_->eng_owner[s] >= 0 && !(((all_packed[ws_->eng_owner[s]] >> 8) & 0xFFu) & (1u << s))) {
                    every_slot_ram = false;
                }
            }
        }
        ws_->all_eng_ram = every_slot_ram && (ws_->eng_owner[0] != -2);
        engram_.set_owners(ws_->eng_owner);
        if (cfg_.rank == 0) {
            std::fprintf(stderr, "[hy41_engine] Engram owners (L1,L11,L21,L31) = [%d, %d, %d, %d] | AllRAM=%s (1-Graph=%s)\n",
                         ws_->eng_owner[0], ws_->eng_owner[1], ws_->eng_owner[2], ws_->eng_owner[3],
                         ws_->all_eng_ram ? "YES" : "NO", ws_->all_eng_ram ? "ON" : "5-Sub");
        }
    }

    // 3b. Wave 6C: Gather full-head DP-Prefill MXFP8 weights (~5.93 GiB in ~0.16s, ZERO Attention AllReduces!)
    if (want_mxfp8 && cfg_.world_size > 1) {
        // Work areas and 64K tokens of context take ~6 GiB on two Sparks, the Engram LRU up to 7 GiB, more context 23 KiB a token.
        weights_.dp_spare_bytes = (14ULL << 30) + static_cast<size_t>(std::max(cfg_.max_seq_len - 65536, 0)) * (24ULL << 10);
        if (!weights_.build_dp_prefill_weights(comm_, err)) return false;
    }

    // 4. Precompute RoPE inv_freq
    auto f_dsa = make_inv_freq(kRopeThetaDsa);
    auto f_swa = make_inv_freq(kRopeThetaSwa);
    HY41_CUDA_CHECK(cudaMalloc(&d_inv_freq_dsa_, f_dsa.size() * 4));
    HY41_CUDA_CHECK(cudaMalloc(&d_inv_freq_swa_, f_swa.size() * 4));
    HY41_CUDA_CHECK(cudaMemcpy(d_inv_freq_dsa_, f_dsa.data(), f_dsa.size() * 4, cudaMemcpyHostToDevice));
    HY41_CUDA_CHECK(cudaMemcpy(d_inv_freq_swa_, f_swa.data(), f_swa.size() * 4, cudaMemcpyHostToDevice));
    HY41_CUDA_CHECK(cudaMalloc(&d_last_post_norm_, kHidden * sizeof(__nv_bfloat16)));

    // 5. Allocate KV + Compressed Indexer caches (12 DSA long-ctx + 30 SWA fixed 2048-slot rings!)
    const int max_seq = std::max(cfg_.max_seq_len, 4096);
    const int max_grps = max_seq / kIdxCompressRatio + 16;
    for (auto& d : state_.dsa) {
        HY41_CUDA_CHECK(cudaMalloc(&d.d_c_kv, static_cast<size_t>(max_seq) * kKvLoraRank * 2));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_k_pe, static_cast<size_t>(max_seq) * kQkRopeDim * 2));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_grp_keys, static_cast<size_t>(max_grps) * kIdxHeadDim * 2));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_tail_keys, 4 * kIdxHeadDim * 2));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_last_topk_row, kIdxCandidateTopK * 4));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_saved_tok_keys, 20 * kIdxHeadDim * 2));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_saved_topk_rows, 16 * kIdxCandidateTopK * 4));
        HY41_CUDA_CHECK(cudaMalloc(&d.d_prev_topk_row, kIdxCandidateTopK * 4));
    }
    for (auto& s : state_.swa) {
        HY41_CUDA_CHECK(cudaMalloc(&s.d_c_kv, static_cast<size_t>(SwaLayerState::kRingCap) * kKvLoraRank * 2));
        HY41_CUDA_CHECK(cudaMalloc(&s.d_k_pe, static_cast<size_t>(SwaLayerState::kRingCap) * kQkRopeDim * 2));
    }

    // 6. Allocate target workspace (aligned for both TP-Prefill M_pad16 and DP-Prefill M_loc_pad16!)
    const int base_chunk = std::max(cfg_.prefill_chunk, 64);
    const int max_m_loc  = ((base_chunk + cfg_.world_size - 1) / cfg_.world_size + 15) & ~15;
    const int max_m      = max_m_loc * cfg_.world_size + 16;
    const int max_h      = kSwaHeads / cfg_.world_size;
    const int dense_inter_loc = kDenseInter / cfg_.world_size;
    const int moe_inter_loc   = kMoeInter / cfg_.world_size;
    ws_->max_m = max_m;
    ws_->max_m_loc = max_m_loc;
    ws_->max_h_loc = max_h;
    ws_->max_groups = max_grps;

    auto alloc = [](auto*& p, size_t count) {
        HY41_CUDA_CHECK(cudaMalloc(&p, count * sizeof(*p)));
    };
    alloc(ws_->d_ids, max_m);
    alloc(ws_->d_hc_a, static_cast<size_t>(max_m) * 4 * kHidden);
    alloc(ws_->d_hc_b, static_cast<size_t>(max_m) * 4 * kHidden);
    alloc(ws_->d_normed, static_cast<size_t>(max_m) * kHidden);
    alloc(ws_->d_branch, static_cast<size_t>(max_m) * kHidden);
    alloc(ws_->d_branch_local, static_cast<size_t>(max_m) * kHidden);
    alloc(ws_->d_post_norm_hidden, static_cast<size_t>(max_m) * kHidden);
    alloc(ws_->d_post_gates, static_cast<size_t>(max_m) * 4);
    alloc(ws_->d_ihc_scratch, static_cast<size_t>(max_m) * 9 * 64);
    alloc(ws_->d_ihc_done, max_m);
    HY41_CUDA_CHECK(cudaMemset(ws_->d_ihc_done, 0, static_cast<size_t>(max_m) * sizeof(int32_t)));

    for (int s = 0; s < kNumEngramLayers; ++s) {
        HY41_CUDA_CHECK(cudaHostAlloc(&ws_->h_eng_pin[s], static_cast<size_t>(max_m) * kEngramDim * 2, cudaHostAllocDefault));
        alloc(ws_->d_eng_slot_raw[s], static_cast<size_t>(16) * kEngramDim);
    }
    alloc(ws_->d_eng_raw, static_cast<size_t>(max_m) * kEngramDim);
    alloc(ws_->d_eng_normed, static_cast<size_t>(max_m) * kEngramDim);
    alloc(ws_->d_eng_vk, static_cast<size_t>(16) * 5 * kHidden);
    alloc(ws_->d_eng_val, static_cast<size_t>(max_m) * kHidden);
    alloc(ws_->d_eng_keys, static_cast<size_t>(max_m) * 4 * kHidden);
    alloc(ws_->d_eng_mask, max_m);

    alloc(ws_->d_qkvl, static_cast<size_t>(max_m) * (kQLoraRank + kKvLoraRank + kQkRopeDim + max_h * kVHeadDim));
    alloc(ws_->d_q_c, static_cast<size_t>(max_m) * kQLoraRank);
    alloc(ws_->d_c_kv_cur, static_cast<size_t>(max_m) * kKvLoraRank);
    alloc(ws_->d_k_pe_cur, static_cast<size_t>(max_m) * kQkRopeDim);
    alloc(ws_->d_gate, static_cast<size_t>(max_m) * max_h * kVHeadDim);
    alloc(ws_->d_q_b, static_cast<size_t>(max_m) * max_h * kQkHeadDim);
    alloc(ws_->d_q_abs, static_cast<size_t>(max_m) * max_h * kKvLoraRank);
    alloc(ws_->d_q_pe, static_cast<size_t>(max_m) * max_h * kQkRopeDim);
    alloc(ws_->d_out_lat, static_cast<size_t>(max_m) * max_h * kKvLoraRank);
    alloc(ws_->d_attn_out, static_cast<size_t>(max_m) * max_h * kVHeadDim);
    alloc(ws_->d_mla_tmp1, static_cast<size_t>(max_h) * max_m * kKvLoraRank);
    alloc(ws_->d_mla_tmp2, static_cast<size_t>(max_h) * max_m * kKvLoraRank);
    alloc(ws_->d_mla_split, static_cast<size_t>(16) * max_h * 16 * 514);

    alloc(ws_->d_ix_ktok, static_cast<size_t>(max_m) * kIdxHeadDim);
    alloc(ws_->d_ix_kfull, static_cast<size_t>(max_m + 4) * kIdxHeadDim);
    alloc(ws_->d_ix_q, static_cast<size_t>(max_m) * kIdxNumHeads * kIdxHeadDim);
    alloc(ws_->d_ix_w, static_cast<size_t>(max_m) * kIdxNumHeads);
    alloc(ws_->d_ix_scores, static_cast<size_t>(max_m) * max_grps);
    alloc(ws_->d_ix_tok_ids, static_cast<size_t>(max_m) * kIdxCandidateTopK);

    alloc(ws_->d_dense_gu, static_cast<size_t>(max_m) * 2 * dense_inter_loc);
    alloc(ws_->d_dense_mid, static_cast<size_t>(max_m) * dense_inter_loc);
    alloc(ws_->d_router_logits, static_cast<size_t>(max_m) * kNumRoutedExperts);
    alloc(ws_->d_route_ids, static_cast<size_t>(max_m) * kTopK);
    alloc(ws_->d_route_w, static_cast<size_t>(max_m) * kTopK);
    alloc(ws_->d_latent_in, static_cast<size_t>(max_m) * kLatentDim);
    alloc(ws_->d_latent_out, static_cast<size_t>(max_m) * kLatentDim);
    alloc(ws_->d_sh_gu, static_cast<size_t>(max_m) * 2 * moe_inter_loc);
    alloc(ws_->d_sh_mid, static_cast<size_t>(max_m) * moe_inter_loc);
    alloc(ws_->d_sh_out, static_cast<size_t>(max_m) * kHidden);

    alloc(ws_->moe_sc.d_mid, static_cast<size_t>(max_m) * kTopK * moe_inter_loc);
    alloc(ws_->moe_sc.d_exp_counts, kNumRoutedExperts);
    alloc(ws_->moe_sc.d_exp_offsets, kNumRoutedExperts + 1);
    alloc(ws_->moe_sc.d_sorted_pairs, static_cast<size_t>(max_m) * kTopK);
    alloc(ws_->moe_sc.d_active_exps, kNumRoutedExperts);
    alloc(ws_->moe_sc.d_num_active, 1);
    const size_t max_act_k = std::max<size_t>(kLatentDim, moe_inter_loc);
    alloc(ws_->moe_sc.d_act_fp4, static_cast<size_t>(max_m) * kTopK * (max_act_k / 2));
    alloc(ws_->moe_sc.d_act_sf, static_cast<size_t>(max_m) * kTopK * (max_act_k / 16));
    alloc(ws_->moe_sc.d_act_row_s2, static_cast<size_t>(max_m) * kTopK);
    alloc(ws_->moe_sc.d_out_f32, static_cast<size_t>(max_m) * kLatentDim);
    alloc(ws_->moe_sc.d_pair_out, static_cast<size_t>(256) * kTopK * kLatentDim);

    alloc(ws_->d_logits_loc, static_cast<size_t>(16) * weights_.vocab_loc());
    alloc(ws_->d_logits_all, static_cast<size_t>(16) * kVocab);
    alloc(ws_->d_argmax_loc, 16);
    alloc(ws_->d_argmax_all, 4 * 16);
    HY41_CUDA_CHECK(cudaHostAlloc(&ws_->h_argmax_all, 4 * 16 * sizeof(kernels::ArgmaxPair), cudaHostAllocDefault));
    if (cublasLtCreate(&ws_->mx_ws.lt) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasLtCreate failed";
        return false;
    }
    ws_->mx_ws.lt_ws_bytes = 32ULL << 20;
    HY41_CUDA_CHECK(cudaMalloc(&ws_->mx_ws.d_lt_ws, ws_->mx_ws.lt_ws_bytes));
    const int max_k_mx = std::max({kHidden, max_h * kVHeadDim, dense_inter_loc});
    const int max_k_dp = kSwaHeads * kVHeadDim; // 16384 (full-head SWA o_proj_full_mx!)
    const int max_swa_kv = std::max(max_m_loc + kSlidingWindow,
                                    std::min(max_m, kSlidingWindow * cfg_.world_size) + kSlidingWindow) + 16;
    ws_->mx_ws.act_fp8_bytes = std::max({
        static_cast<size_t>(max_m) * max_k_mx,
        static_cast<size_t>(max_m_loc) * max_k_dp,
        static_cast<size_t>((max_swa_kv + 15) & ~15) * kKvLoraRank});
    HY41_CUDA_CHECK(cudaMalloc(&ws_->mx_ws.d_act_fp8, ws_->mx_ws.act_fp8_bytes));
    const size_t act_sc_bytes = std::max({
        kernels::mxfp8_swz_scale_bytes(max_m, max_k_mx),
        kernels::mxfp8_swz_scale_bytes(max_m_loc, max_k_dp),
        kernels::mxfp8_swz_scale_bytes(max_swa_kv, kKvLoraRank)});
    HY41_CUDA_CHECK(cudaMalloc(&ws_->mx_ws.d_act_sc_swz, act_sc_bytes));

    // Wave 6C DP-Prefill & Blackwell FP8 FlashMLA + Unabsorbed SWA workspace (enabled on TP=1/2/4!)
    alloc(ws_->d_kv_f8, static_cast<size_t>(max_seq) * (kKvLoraRank + kQkRopeDim));
    alloc(ws_->d_kv_sc, static_cast<size_t>(max_seq));
    alloc(ws_->d_dp_swa_kv_win, static_cast<size_t>(max_m + kSlidingWindow) * (kKvLoraRank + kQkRopeDim));
    alloc(ws_->d_dp_swa_ckv, static_cast<size_t>(max_swa_kv) * kKvLoraRank);
    alloc(ws_->d_dp_swa_kpe, static_cast<size_t>(max_swa_kv) * kQkRopeDim);
    alloc(ws_->d_dp_swa_k_nope, static_cast<size_t>(max_swa_kv) * kSwaHeads * kQkNopeDim);
    alloc(ws_->d_dp_swa_v, static_cast<size_t>(max_swa_kv) * kSwaHeads * kVHeadDim);
    if (cfg_.world_size > 1) {
        alloc(ws_->d_dp_swa_kv_loc, static_cast<size_t>(max_m_loc) * (kKvLoraRank + kQkRopeDim));
        alloc(ws_->d_dp_dsa_pack_loc, static_cast<size_t>(max_m_loc) * (kKvLoraRank + kQkRopeDim + kIdxHeadDim));
        alloc(ws_->d_dp_dsa_pack_all, static_cast<size_t>(max_m) * (kKvLoraRank + kQkRopeDim + kIdxHeadDim));
        alloc(ws_->d_dp_moe_pack_loc, static_cast<size_t>(max_m_loc) * kernels::kMoeAgPackBytes);
        alloc(ws_->d_dp_moe_pack_all, static_cast<size_t>(max_m) * kernels::kMoeAgPackBytes);
        alloc(ws_->d_dp_latent_loc, static_cast<size_t>(max_m_loc) * kLatentDim);
        alloc(ws_->d_dp_hidden_all, static_cast<size_t>(max_m) * kHidden);
    }
    alloc(ws_->cert_sc.d_x_i8, 16 * kHidden);
    alloc(ws_->cert_sc.d_x_sc, 16 * (kHidden >> 5));
    alloc(ws_->cert_sc.d_x_l2, 16 * 8);
    alloc(ws_->cert_sc.d_dx_l2, 16 * 8);
    alloc(ws_->cert_sc.d_lb, 16);
    alloc(ws_->cert_sc.d_approx_am, 16);
    alloc(ws_->cert_sc.d_cand_ids, 16 * kernels::CertLmScratch::kMaxCands);
    alloc(ws_->cert_sc.d_cand_cnt, 16);
    alloc(ws_->d_graph_meta, 1);
    HY41_CUDA_CHECK(cudaHostAlloc(&ws_->h_graph_meta, sizeof(kernels::GraphStepMeta), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&ws_->h_ids_pin, 16 * sizeof(int32_t), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&ws_->h_eng_mask_pin, 16 * sizeof(uint8_t), cudaHostAllocDefault));

    // 7. Pre-warm Blackwell cuBLASLt MXFP8 + cuBLAS StridedBatched algos (eliminates ~170ms first-prefill stall!)
    if (want_mxfp8) {
        kernels::prewarm_cublaslt_mxfp8(
            ws_->mx_ws, weights_, ws_->d_eng_keys,
            static_cast<size_t>(max_m) * 4 * kHidden * sizeof(__nv_bfloat16), stream_);
    }
    {
        float alpha = 1.0f, beta = 0.0f;
        const int Hw = weights_.layers[0].attn.heads_loc;
        cublasSetStream(cublas_, stream_);
        cublasGemmStridedBatchedEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            kKvLoraRank, 32, kQkNopeDim,
            &alpha,
            weights_.layers[0].attn.w_uk, CUDA_R_16BF, kQkNopeDim, static_cast<long long>(kKvLoraRank) * kQkNopeDim,
            ws_->d_mla_tmp1, CUDA_R_16BF, kQkNopeDim, 32LL * kQkNopeDim,
            &beta,
            ws_->d_q_abs, CUDA_R_16BF, kKvLoraRank, 32LL * kKvLoraRank,
            Hw, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // 8. Initialize DFly2.1 drafter workspace if weights present
    if (weights_.dfly.present && cfg_.enable_dfly2) {
        if (!dfly2_init(err)) return false;
    }

    reset_sequence();
    if (!comm_.tcp_barrier()) {
        if (err) *err = "Startup barrier failed on rank " + std::to_string(cfg_.rank);
        return false;
    }

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::fprintf(stderr, "[hy41_engine] Rank %d/%d READY | Weights %.2f GiB | MaxCtx %d | Free %.2f / %.2f GiB | DFly2.1=%s\n",
                 cfg_.rank, cfg_.world_size, weights_.gpu_bytes() / double(1ULL << 30),
                 max_seq, free_b / double(1ULL << 30), tot_b / double(1ULL << 30),
                 has_dfly2() ? "ON" : "OFF");
    return true;
}

void Hy41Engine::reset_sequence() {
    state_.seq_len = 0;
    state_.swa_valid_from = 0;
    state_.written_len = 0;
    state_.token_history.clear();
    state_.engram_tail = engram_.active() ? engram_.initial_tail() : engram::EngramTail{{0, 0}};
    for (auto& d : state_.dsa) {
        d.len = 0; d.group_count = 0; d.tail_len = 0; d.tail_base_pos = 0; d.last_topk_k = 0;
    }
    for (auto& s : state_.swa) {
        s.len = 0;
    }
}

// How much of `history` a prompt can reuse. SWA rows from swa_valid_from on are there, except those overwritten up to written_len.
static int reusable_prefix(const std::vector<int32_t>& history, int swa_valid_from, int written_len, const std::vector<int32_t>& prompt_ids) {
    const int lim = std::min<int>(static_cast<int>(history.size()),
                                  static_cast<int>(prompt_ids.size()));
    int match = 0;
    while (match < lim && history[match] == prompt_ids[match]) ++match;
    // Never reuse the very last token so we always get fresh logits for prompt_ids.back()!
    if (match > 0 && match == static_cast<int>(prompt_ids.size())) --match;
    // Prefix cache safety for SWA circular ring: only reuse if SWA window hasn't overwritten [keep_len - 512 .. keep_len)
    // (counted from the longest text since the reset: an earlier truncation does not bring overwritten rows back)
    if (match > 0 && written_len - match > SwaLayerState::kRingCap - kSlidingWindow - 64) {
        return 0;
    }
    // DSA Indexer tail safety: align prefix reuse to multiple of 4 (group boundary) when > 0!
    if (match > 0 && match < static_cast<int>(history.size())) {
        match &= ~3;
    }
    // Wave 6C DP-Prefill SWA tail safety: ensure [match - min(match, 512) .. match) is populated on all ranks!
    if (match > 0 && (match - std::min(match, kSlidingWindow)) < swa_valid_from) {
        return 0;
    }
    return match;
}

int Hy41Engine::prefix_match_len(const std::vector<int32_t>& prompt_ids) const {
    return reusable_prefix(state_.token_history, state_.swa_valid_from, state_.written_len, prompt_ids);
}

bool Hy41Engine::truncate_sequence_to(int keep_len) {
    if (keep_len == state_.seq_len) return true;
    if (keep_len <= 0) { reset_sequence(); return true; }
    state_.seq_len = keep_len;
    state_.token_history.resize(keep_len);
    for (auto& s : state_.swa) s.len = keep_len;
    for (auto& d : state_.dsa) {
        d.len = keep_len;
        d.group_count = keep_len / kIdxCompressRatio;
        d.tail_len = 0; // guaranteed by keep_len % 4 == 0
        d.tail_base_pos = keep_len;
        d.last_topk_k = 0;
    }
    if (engram_.active()) {
        auto sp = engram_.hash_tokens(state_.token_history.data(), keep_len, engram_.initial_tail());
        state_.engram_tail = sp.tail_after(keep_len);
    }
    return true;
}

// ============================================================================
// Earlier chats: one generate() works on state_, the chats before it wait as compact copies in device memory
// ============================================================================
int Hy41Engine::first_swa_row_to_save() const {
    const int len = state_.seq_len;
    if (len < kChatMinTokens) return -1;
    // A follow-up shares at least the previous prompt; its reply may come back without the thinking part.
    int from = std::max(0, std::min(last_prompt_len_, len) - kChatSlack - kSlidingWindow);
    from = std::max({from, state_.swa_valid_from, state_.written_len - (SwaLayerState::kRingCap - 64)});
    return from <= std::max(0, len - kSlidingWindow) ? from : -1;
}

static size_t chat_bytes(int len, int group_count, int swa_from) {
    constexpr size_t kRow = (kKvLoraRank + kQkRopeDim) * 2, kKey = kIdxHeadDim * 2;
    return 12 * (len * kRow + (group_count + 4) * kKey) + 30 * (len - swa_from) * kRow;
}

void Hy41Engine::copy_chat(SavedChat& c, bool save) {
    const int len = static_cast<int>(c.tokens.size());
    uint8_t* at = c.d_rows;
    auto move = [&](__nv_bfloat16* live, size_t values) {
        if (values == 0) return;
        void* dst = save ? static_cast<void*>(at) : static_cast<void*>(live);
        const void* src = save ? static_cast<const void*>(live) : static_cast<const void*>(at);
        HY41_CUDA_CHECK(cudaMemcpyAsync(dst, src, values * 2, cudaMemcpyDeviceToDevice, stream_));
        at += values * 2;
    };
    for (auto& d : state_.dsa) {
        move(d.d_c_kv, static_cast<size_t>(len) * kKvLoraRank);
        move(d.d_k_pe, static_cast<size_t>(len) * kQkRopeDim);
        move(d.d_grp_keys, static_cast<size_t>(c.group_count) * kIdxHeadDim);
        move(d.d_tail_keys, 4 * kIdxHeadDim);
    }
    const int ring = SwaLayerState::kRingCap;
    for (auto& s : state_.swa) {
        for (int pos = c.swa_from; pos < len;) {
            const size_t slot = pos % ring;
            const int rows = std::min(len - pos, ring - pos % ring);
            move(s.d_c_kv + slot * kKvLoraRank, static_cast<size_t>(rows) * kKvLoraRank);
            move(s.d_k_pe + slot * kQkRopeDim, static_cast<size_t>(rows) * kQkRopeDim);
            pos += rows;
        }
    }
    HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// On a Spark cudaMemGetInfo leaves out the page cache, which the system gives back on demand: 6 GiB instead of 20 after loading a pack
static size_t free_memory() {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return 0;
    int dev = 0, unified = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&unified, cudaDevAttrIntegrated, dev) != cudaSuccess || !unified) return free_b;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) if (std::sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
        std::fclose(f);
        free_b = std::max<size_t>(free_b, kb * 1024ULL);
    }
    return free_b;
}

bool Hy41Engine::run_chat_step(int op, int arg, bool* room) {
    if (op == kChatDrop || op == kChatLoad) {
        if (arg < 0 || arg >= static_cast<int>(saved_chats_.size())) return false;
        SavedChat& c = saved_chats_[arg];
        if (op == kChatLoad) {
            const int len = static_cast<int>(c.tokens.size());
            copy_chat(c, false);
            state_.seq_len = state_.written_len = len;
            state_.swa_valid_from = c.swa_from;
            state_.token_history = std::move(c.tokens);
            state_.engram_tail = c.engram_tail;
            for (auto& s : state_.swa) s.len = len;
            for (auto& d : state_.dsa) {
                d.len = len;
                d.group_count = c.group_count;
                d.tail_len = c.tail_len;
                d.tail_base_pos = c.tail_base_pos;
                d.last_topk_k = 0;
            }
        }
        cudaFree(c.d_rows);
        saved_chats_.erase(saved_chats_.begin() + arg);
        return true;
    }

    // Room and Save need the same answer on every rank
    const size_t free_b = free_memory();
    SavedChat c;
    uint32_t ok = 0, all_ok[4] = {0, 0, 0, 0};
    if (op == kChatRoom) {
        ok = free_b >= kChatKeepFree;
    } else {
        c.bytes = chat_bytes(state_.seq_len, state_.dsa[0].group_count, arg);
        ok = free_b >= kChatKeepFree + c.bytes && cudaMalloc(&c.d_rows, c.bytes) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
    }
    const bool reached = comm_.allgather_small(&ok, all_ok, sizeof(ok));
    bool all = reached;
    for (int r = 0; r < cfg_.world_size; ++r) all = all && all_ok[r] != 0;
    if (room) *room = all;
    if (op == kChatRoom) return reached;
    if (!all) {
        if (ok) cudaFree(c.d_rows);
        return reached;
    }
    c.tokens = state_.token_history;
    c.swa_from = arg;
    c.group_count = state_.dsa[0].group_count;
    c.tail_len = state_.dsa[0].tail_len;
    c.tail_base_pos = state_.dsa[0].tail_base_pos;
    c.engram_tail = state_.engram_tail;
    copy_chat(c, true);
    saved_chats_.push_back(std::move(c));
    return true;
}

bool Hy41Engine::chat_step(int op, int arg, bool* room) {
    if (cfg_.world_size > 1) {
        ChatHeader ch{op, arg};
        if (!comm_.send_step(kOpChat) || !comm_.bcast_step(&ch, sizeof(ch))) return false;
    }
    return run_chat_step(op, arg, room);
}

bool Hy41Engine::switch_chat(const std::vector<int32_t>& prompt_ids) {
    while (!saved_chats_.empty()) {
        bool room = false;
        if (!chat_step(kChatRoom, 0, &room)) return false;
        if (room) break;
        if (!chat_step(kChatDrop, 0)) return false;
    }

    const int here = prefix_match_len(prompt_ids);
    int best = here, pick = -1;
    for (int i = 0; i < static_cast<int>(saved_chats_.size()); ++i) {
        const SavedChat& c = saved_chats_[i];
        const int m = reusable_prefix(c.tokens, c.swa_from, static_cast<int>(c.tokens.size()), prompt_ids);
        if (m > best) { best = m; pick = i; }
    }

    // The current chat is kept unless this prompt simply continues it
    const int from = first_swa_row_to_save();
    const bool continues = pick < 0 && here >= std::min(last_prompt_len_, state_.seq_len) - kChatSlack;
    if (from >= 0 && !continues) {
        const size_t budget = static_cast<size_t>(cfg_.chat_cache_mb) << 20;
        const size_t need = chat_bytes(state_.seq_len, state_.dsa[0].group_count, from);
        for (;;) {
            size_t used = 0;
            for (int i = 0; i < static_cast<int>(saved_chats_.size()); ++i) if (i != pick) used += saved_chats_[i].bytes; // `pick` leaves below
            bool saved = false;
            if (used + need <= budget && !chat_step(kChatSave, from, &saved)) return false;
            if (saved) break;
            const int oldest = (pick == 0) ? 1 : 0; // never the one this prompt needs
            if (need > budget || oldest >= static_cast<int>(saved_chats_.size())) break;
            if (!chat_step(kChatDrop, oldest)) return false;
            if (pick > oldest) --pick;
        }
    }
    return pick < 0 || chat_step(kChatLoad, pick);
}

bool Hy41Engine::execute_dp_prefill_impl(
    const int32_t* tokens, int n, int logit_rows,
    bool gather_all_hidden, bool need_full_logits,
    float* h_full_logits_out, int32_t* h_greedy_out)
{
    const int world      = cfg_.world_size;
    const int rank       = cfg_.rank;
    const int prev_len   = state_.seq_len;
    const int M_loc      = (n + world - 1) / world;
    const int M_pad      = M_loc * world;
    const int m_beg      = rank * M_loc;
    const int valid_loc  = std::max(0, std::min(M_loc, n - m_beg));
    const int last_rk    = (n - 1) / M_loc;
    const int last_in_rk = (n - 1) - last_rk * M_loc;

    const char* fp8_env      = std::getenv("HY41_MLA_FP8");
    const bool use_mla_fp8   = (fp8_env == nullptr || std::atoi(fp8_env) != 0);
    const char* swa_unab_env = std::getenv("HY41_SWA_UNABSORBED");
    const bool use_swa_unab  = (swa_unab_env == nullptr || std::atoi(swa_unab_env) != 0);

    const bool do_prof = cfg_.profile_layers && (rank == 0);
    const bool use_overlap = !do_prof;
    cudaStream_t cstream = use_overlap ? comm_stream_ : stream_;
    auto handoff_to_comm = [&]() {
        if (use_overlap) {
            HY41_CUDA_CHECK(cudaEventRecord(ev_comp_to_comm_, stream_));
            HY41_CUDA_CHECK(cudaStreamWaitEvent(comm_stream_, ev_comp_to_comm_, 0));
        }
    };
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_mark = 0.0;
    auto mark_start = [&]() { if (do_prof) { cudaStreamSynchronize(stream_); t_mark = now_ms(); } };
    auto mark_add   = [&](double& acc) { if (do_prof) { cudaStreamSynchronize(stream_); acc += (now_ms() - t_mark); } };

    // 0. Hash tokens & launch async SSD Engram prefetch BEFORE Layer 0 (skipped if all RAM!)
    uint64_t eng_job = 0;
    const bool has_engram = engram_.active() && (ws_->eng_owner[0] != -2);
    if (has_engram) {
        last_engram_span_ = engram_.hash_tokens(tokens, n, state_.engram_tail);
        if (!ws_->all_eng_ram) {
            eng_job = engram_.prefetch_async(last_engram_span_);
        }
        std::vector<uint8_t> loc_mask(M_loc, 0u);
        for (int j = 0; j < valid_loc; ++j) loc_mask[j] = last_engram_span_.mask[m_beg + j];
        HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_mask, loc_mask.data(), M_loc, cudaMemcpyHostToDevice, stream_));
    }

    // 1. Copy rank's local M_loc token slice & embed + broadcast 4-stream iHC (4x less work on TP=4!)
    std::vector<int32_t> loc_ids(M_loc, tokens[n - 1]);
    if (valid_loc > 0) std::memcpy(loc_ids.data(), tokens + m_beg, static_cast<size_t>(valid_loc) * sizeof(int32_t));
    HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ids, loc_ids.data(), static_cast<size_t>(M_loc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    kernels::launch_embed_broadcast_hc(
        ws_->d_ids, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
        ws_->d_hc_a, M_loc, kHidden, stream_);

    bool use_a = true;
    bool attn_ready = false;
    bool head_ready = false;
    int dsa_cursor = 0;
    int swa_cursor = 0;
    bool swa_used_shift = false;
    int  swa_tail_k_min = n;

    for (int i = 0; i < kNumLayers; ++i) {
        const LayerWeights& L = weights_.layers[i];
        __nv_bfloat16* hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        __nv_bfloat16* hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;

        // 2a. Engram injection at [1, 11, 21, 31] — broadcast raw table lookups, then project ONLY M_loc locally!
        const int eslot = engram_index_of_layer(i);
        if (eslot >= 0 && has_engram && ws_->eng_owner[eslot] != -2) {
            mark_start();
            const int owner = ws_->eng_owner[eslot];
            const size_t eng_bytes = static_cast<size_t>(M_pad) * kEngramDim * 2;
            if (owner == -1 || owner == rank) {
                if (engram_.is_ram_resident(eslot)) {
                    engram_.lookup_ram_direct(last_engram_span_, eslot, ws_->h_eng_pin[eslot]);
                } else {
                    engram_.wait_slot(eng_job, eslot, ws_->h_eng_pin[eslot]);
                }
                if (M_pad > n) {
                    std::memset(ws_->h_eng_pin[eslot] + static_cast<size_t>(n) * kEngramDim, 0,
                                static_cast<size_t>(M_pad - n) * kEngramDim * 2);
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_raw, ws_->h_eng_pin[eslot], eng_bytes, cudaMemcpyHostToDevice, stream_));
            }
            if (owner >= 0) {
                comm_.ring_broadcast_raw(owner, ws_->d_eng_raw, eng_bytes, stream_);
            }
            const __nv_bfloat16* eng_loc = ws_->d_eng_raw + static_cast<size_t>(m_beg) * kEngramDim;
            kernels::launch_engram_head_norm(
                eng_loc, reinterpret_cast<const __nv_bfloat16*>(L.engram.head_norms),
                ws_->d_eng_normed, M_loc, stream_);
            const bool eng_reuse_act = (M_loc > 16) && L.engram.val_mx.valid() && L.engram.key_mx.valid() &&
                                       (static_cast<size_t>((M_loc + 15) & ~15) * kEngramDim <= ws_->mx_ws.act_fp8_bytes);
            if (eng_reuse_act) kernels::launch_mxfp8_quantize_act(ws_->d_eng_normed, ws_->mx_ws, M_loc, kEngramDim, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_eng_normed, L.engram.val_mx,
                reinterpret_cast<const __nv_bfloat16*>(L.engram.val_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.val_b),
                ws_->d_eng_val, M_loc, kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_, eng_reuse_act);
            kernels::launch_mxfp8_linear(
                ws_->d_eng_normed, L.engram.key_mx,
                reinterpret_cast<const __nv_bfloat16*>(L.engram.key_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.key_b),
                ws_->d_eng_keys, M_loc, 4 * kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_, eng_reuse_act);
            kernels::launch_engram_gate_add(
                hc_in, ws_->d_eng_val, ws_->d_eng_keys,
                reinterpret_cast<const __nv_bfloat16*>(L.engram.pre_gamma),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_key_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_query_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.per_hc_scales),
                ws_->d_eng_mask, hc_out, M_loc, kHidden, stream_);
            use_a = !use_a;
            hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
            hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;
            attn_ready = false;
            mark_add(prof_.engram_ms);
        }

        // 2b. Attention iHC pre-reduce + input_norm on M_loc (4x less work!)
        if (!attn_ready) {
            mark_start();
            kernels::launch_ihc_pre_norm(
                hc_in, L.hc_attn.fn, L.hc_attn.base, L.hc_attn.scale,
                reinterpret_cast<const __nv_bfloat16*>(L.input_norm),
                ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                M_loc, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(L.hc_attn.fn_bf16), ws_->d_ihc_done);
            mark_add(prof_.ihc_ms);
        }

        // 2c. Full-Head Sequence-Parallel Attention (ZERO Attention AllReduces!)
        mark_start();
        const int H_full = L.attn.heads_full;
        const int qkvl_n_full = kQLoraRank + kKvLoraRank + kQkRopeDim + H_full * kVHeadDim;
        const bool reuse_normed_attn = (M_loc > 16) && L.attn.is_dsa &&
                                       (static_cast<size_t>((M_loc + 15) & ~15) * kHidden <= ws_->mx_ws.act_fp8_bytes);
        if (reuse_normed_attn) {
            kernels::launch_mxfp8_quantize_act(ws_->d_normed, ws_->mx_ws, M_loc, kHidden, stream_);
        }
        kernels::launch_mxfp8_linear(
            ws_->d_normed, L.attn.qkvl_full_mx, nullptr, nullptr,
            ws_->d_qkvl, M_loc, qkvl_n_full, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_attn);
        if (L.attn.is_dsa) {
            const IndexerWeights& ix = L.attn.indexer;
            kernels::launch_mxfp8_linear(
                ws_->d_normed, ix.tok_k_mx, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_proj_w), nullptr,
                ws_->d_ix_ktok, M_loc, kIdxHeadDim, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_attn);
        }
        kernels::launch_split_qkvl_norm_rope(
            ws_->d_qkvl,
            reinterpret_cast<const __nv_bfloat16*>(L.attn.q_a_norm_w),
            reinterpret_cast<const __nv_bfloat16*>(L.attn.kv_a_norm_w),
            L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
            ws_->d_q_c, ws_->d_c_kv_cur, ws_->d_k_pe_cur, ws_->d_gate,
            M_loc, H_full, prev_len + m_beg, kRmsNormEps, stream_);
        const bool do_swa_unab = (!L.attn.is_dsa) && use_swa_unab &&
                                 L.attn.w_uk_t_full_mx.valid() && L.attn.w_uv_full_mx.valid();
        const bool swa_shift_path = (!L.attn.is_dsa) && (do_swa_unab || use_mla_fp8) && (M_loc >= kSlidingWindow);

        // OVERLAP #1 & #2A: Kick off DSA AllGather OR SWA Boundary Shift on comm_stream_ WHILE stream_ computes q_b + RoPE!
        if (L.attn.is_dsa) {
            const IndexerWeights& ix = L.attn.indexer;
            handoff_to_comm();
            kernels::launch_rms_norm(
                ws_->d_ix_ktok, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_norm_w),
                ws_->d_ix_ktok, M_loc, kIdxHeadDim, kRmsNormEps, cstream);
            kernels::launch_pack_dsa_kv_ktok(
                ws_->d_c_kv_cur, ws_->d_k_pe_cur, ws_->d_ix_ktok, ws_->d_dp_dsa_pack_loc, M_loc, cstream);
            comm_.ring_allgather_bulk(
                ws_->d_dp_dsa_pack_loc, ws_->d_dp_dsa_pack_all,
                static_cast<size_t>(M_loc) * (kKvLoraRank + kQkRopeDim + kIdxHeadDim) * sizeof(__nv_bfloat16), cstream);
            if (use_overlap) HY41_CUDA_CHECK(cudaEventRecord(ev_comm_to_comp_, comm_stream_));
        } else {
            handoff_to_comm();
            kernels::launch_pack_swa_kv(ws_->d_c_kv_cur, ws_->d_k_pe_cur, ws_->d_dp_swa_kv_loc, M_loc, cstream);
            if (swa_shift_path) {
                comm_.ring_shift_right_raw(
                    ws_->d_dp_swa_kv_loc + static_cast<size_t>(M_loc - kSlidingWindow) * 576,
                    ws_->d_dp_swa_kv_win,
                    static_cast<size_t>(kSlidingWindow) * 576 * sizeof(__nv_bfloat16), cstream);
            } else {
                comm_.ring_allgather_bulk(
                    ws_->d_dp_swa_kv_loc, ws_->d_dp_swa_kv_win,
                    static_cast<size_t>(M_loc) * 576 * sizeof(__nv_bfloat16), cstream);
            }
            if (use_overlap) HY41_CUDA_CHECK(cudaEventRecord(ev_comm_to_comp_, comm_stream_));
        }

        kernels::launch_mxfp8_linear(
            ws_->d_q_c, L.attn.q_b_full_mx, nullptr, nullptr,
            ws_->d_q_b, M_loc, H_full * kQkHeadDim, kQLoraRank, ws_->mx_ws, cublas_, stream_);
        if (do_swa_unab) {
            kernels::launch_rope_qb_inplace(
                ws_->d_q_b, d_inv_freq_swa_, M_loc, H_full, prev_len + m_beg, stream_);
        } else {
            kernels::launch_mla_q_absorb_rope(
                ws_->d_q_b, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uk_full),
                L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
                ws_->d_q_abs, ws_->d_q_pe, M_loc, H_full, prev_len + m_beg,
                cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_);
        }
        if (use_overlap) HY41_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_comm_to_comp_, 0));

        if (L.attn.is_dsa) {
            DsaLayerState& dsa = state_.dsa[dsa_cursor++];
            const IndexerWeights& ix = L.attn.indexer;
            mark_add(prof_.attn_ms);

            mark_start();
            kernels::launch_unpack_dsa_kv_ktok(
                ws_->d_dp_dsa_pack_all, dsa.d_c_kv, dsa.d_k_pe, ws_->d_ix_ktok, n, prev_len, stream_);
            const int total = prev_len + n;

            // Update 4:1 Compressed Indexer identically on all ranks
            const int prev_gc  = dsa.group_count;
            const int prev_tl  = dsa.tail_len;
            const int base_pos = (prev_tl > 0) ? dsa.tail_base_pos : prev_len;
            const int tot_toks = prev_tl + n;
            if (prev_tl > 0) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ix_kfull, dsa.d_tail_keys, prev_tl * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            }
            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ix_kfull + prev_tl * kIdxHeadDim, ws_->d_ix_ktok, static_cast<size_t>(n) * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            const int n_new  = tot_toks / kIdxCompressRatio;
            const int usable = n_new * kIdxCompressRatio;
            const int rem    = tot_toks - usable;
            if (n_new > 0) {
                kernels::launch_index_pool_r4(
                    ws_->d_ix_kfull, ix.key_val_w, ix.key_gate_w, ix.intra_ape, ix.key_norm_w,
                    d_inv_freq_dsa_, dsa.d_grp_keys + static_cast<size_t>(prev_gc) * kIdxHeadDim,
                    n_new, base_pos, kRmsNormEps, stream_);
                dsa.group_count = prev_gc + n_new;
            }
            dsa.tail_len = rem;
            dsa.tail_base_pos = base_pos + usable;
            if (rem > 0) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_tail_keys, ws_->d_ix_kfull + usable * kIdxHeadDim, rem * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            }

            const int32_t* sparse_ptr = nullptr;
            int out_topk = 0;
            if (total > kIdxCandidateTopK && dsa.group_count > 0) {
                const int hist_k = std::min(kIdxHistTopK, dsa.group_count);
                out_topk = (hist_k + 1) * kIdxCompressRatio;
                kernels::launch_mxfp8_linear(
                    ws_->d_q_c, ix.q_proj_mx, reinterpret_cast<const __nv_bfloat16*>(ix.q_proj_w), nullptr,
                    ws_->d_ix_q, M_loc, kIdxNumHeads * kIdxHeadDim, kQLoraRank, ws_->mx_ws, cublas_, stream_);
                kernels::launch_indexer_q_rope(ws_->d_ix_q, d_inv_freq_dsa_, M_loc, prev_len + m_beg, stream_);
                kernels::launch_bf16_linear(
                    ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(ix.head_w_proj_w), nullptr,
                    ws_->d_ix_w, M_loc, kIdxNumHeads, kHidden, cublas_, stream_);
                kernels::launch_indexer_score_topk_expand(
                    ws_->d_ix_q, ws_->d_ix_w, dsa.d_grp_keys,
                    ws_->d_ix_scores, ws_->d_ix_tok_ids, M_loc, prev_len + m_beg, dsa.group_count, hist_k, stream_);
                sparse_ptr = ws_->d_ix_tok_ids;
                dsa.last_topk_k = out_topk;
                if (rank == last_rk) {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        dsa.d_last_topk_row, ws_->d_ix_tok_ids + static_cast<size_t>(last_in_rk) * out_topk,
                        static_cast<size_t>(out_topk) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
                }
                comm_.ring_broadcast_raw(last_rk, dsa.d_last_topk_row, static_cast<size_t>(out_topk) * sizeof(int32_t), stream_);
            } else {
                dsa.last_topk_k = 0;
            }
            dsa.len = total;

            if (use_mla_fp8) {
                kernels::launch_quant_kv_bf16_to_fp8(dsa.d_c_kv, dsa.d_k_pe, ws_->d_kv_f8, ws_->d_kv_sc, total, 0, 0, stream_);
                kernels::launch_absorbed_flash_mla_fp8(
                    ws_->d_q_abs, ws_->d_q_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full),
                    sparse_ptr, ws_->d_out_lat,
                    M_loc, H_full, prev_len + m_beg, total, out_topk, 0, kMlaSoftmaxScale, stream_);
            } else {
                kernels::launch_absorbed_flash_mla(
                    ws_->d_q_abs, ws_->d_q_pe, dsa.d_c_kv, dsa.d_k_pe,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full),
                    sparse_ptr, ws_->d_out_lat, ws_->d_mla_split,
                    M_loc, H_full, prev_len + m_beg, out_topk, 0, 0, kMlaSoftmaxScale, stream_);
            }
        } else {
            SwaLayerState& swa = state_.swa[swa_cursor++];
            mark_add(prof_.attn_ms);

            auto run_swa_unabsorbed = [&](int kv_rows, int q_start_in_kv) {
                kernels::launch_unpack_swa_kv_split(
                    ws_->d_dp_swa_kv_win, ws_->d_dp_swa_ckv, ws_->d_dp_swa_kpe, kv_rows, stream_);
                kernels::launch_mxfp8_quantize_act(ws_->d_dp_swa_ckv, ws_->mx_ws, kv_rows, kKvLoraRank, stream_);
                kernels::launch_mxfp8_linear(
                    ws_->d_dp_swa_ckv, L.attn.w_uk_t_full_mx, nullptr, nullptr,
                    ws_->d_dp_swa_k_nope, kv_rows, H_full * kQkNopeDim, kKvLoraRank, ws_->mx_ws, cublas_, stream_, true);
                kernels::launch_mxfp8_linear(
                    ws_->d_dp_swa_ckv, L.attn.w_uv_full_mx, nullptr, nullptr,
                    ws_->d_dp_swa_v, kv_rows, H_full * kVHeadDim, kKvLoraRank, ws_->mx_ws, cublas_, stream_, true);
                kernels::launch_swa_unabsorbed_fa_bf16(
                    ws_->d_q_b, ws_->d_dp_swa_k_nope, ws_->d_dp_swa_kpe, ws_->d_dp_swa_v,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full), ws_->d_gate, ws_->d_attn_out,
                    M_loc, H_full, q_start_in_kv, kv_rows, kSlidingWindow, kMlaSoftmaxScale, stream_);
            };

            if (swa_shift_path) {
                mark_start();
                int win_pre = kSlidingWindow;
                if (rank == 0) {
                    win_pre = std::min(prev_len, kSlidingWindow);
                    if (win_pre > 0) {
                        kernels::launch_gather_swa_ring_to_packed(
                            swa.d_c_kv, swa.d_k_pe, ws_->d_dp_swa_kv_win,
                            prev_len - win_pre, win_pre, SwaLayerState::kRingCap, stream_);
                    }
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(
                    ws_->d_dp_swa_kv_win + static_cast<size_t>(win_pre) * 576,
                    ws_->d_dp_swa_kv_loc,
                    static_cast<size_t>(M_loc) * 576 * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
                const int kv_rows = win_pre + M_loc;
                if (do_swa_unab) {
                    run_swa_unabsorbed(kv_rows, win_pre);
                } else {
                    kernels::launch_quant_packed_kv_bf16_to_fp8(ws_->d_dp_swa_kv_win, ws_->d_kv_f8, ws_->d_kv_sc, kv_rows, stream_);
                    kernels::launch_absorbed_flash_mla_fp8(
                        ws_->d_q_abs, ws_->d_q_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full),
                        nullptr, ws_->d_out_lat,
                        M_loc, H_full, win_pre, kv_rows, 0, kSlidingWindow, kMlaSoftmaxScale, stream_);
                }
                mark_add(prof_.attn_ms);

                // OVERLAP #2B: Broadcast trailing 528 SWA KV rows on comm_stream_ WHILE stream_ computes o_proj + Super-iHC!
                mark_start();
                handoff_to_comm();
                const int last_valid = (last_rk == 0 ? std::min(prev_len, kSlidingWindow) : kSlidingWindow) + (n - last_rk * M_loc);
                const int tail_k = std::min({n, kSlidingWindow + 16, last_valid});
                if (rank == last_rk) {
                    const int src_off = last_valid - tail_k;
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        ws_->d_dp_swa_kv_loc,
                        ws_->d_dp_swa_kv_win + static_cast<size_t>(src_off) * 576,
                        static_cast<size_t>(tail_k) * 576 * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, cstream));
                }
                comm_.ring_broadcast_raw(last_rk, ws_->d_dp_swa_kv_loc, static_cast<size_t>(tail_k) * 576 * sizeof(__nv_bfloat16), cstream);
                kernels::launch_scatter_packed_to_swa_ring(
                    ws_->d_dp_swa_kv_loc, swa.d_c_kv, swa.d_k_pe,
                    prev_len + n - tail_k, tail_k, SwaLayerState::kRingCap, cstream);
                swa_used_shift = true;
                swa_tail_k_min = std::min(swa_tail_k_min, tail_k);
                mark_add(prof_.comm_ms);
                mark_start();
            } else {
                mark_start();
                kernels::launch_scatter_packed_to_swa_ring(
                    ws_->d_dp_swa_kv_win, swa.d_c_kv, swa.d_k_pe, prev_len, n, SwaLayerState::kRingCap, stream_);
                if (do_swa_unab) {
                    const int win_pre = std::min(prev_len, kSlidingWindow);
                    const int kv_rows = win_pre + n;
                    kernels::launch_gather_swa_ring_to_packed(
                        swa.d_c_kv, swa.d_k_pe, ws_->d_dp_swa_kv_win,
                        prev_len - win_pre, kv_rows, SwaLayerState::kRingCap, stream_);
                    run_swa_unabsorbed(kv_rows, win_pre + m_beg);
                } else if (use_mla_fp8) {
                    const int win_pre = std::min(prev_len, kSlidingWindow);
                    kernels::launch_quant_kv_bf16_to_fp8(
                        swa.d_c_kv, swa.d_k_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                        win_pre + n, prev_len - win_pre, SwaLayerState::kRingCap, stream_);
                    kernels::launch_absorbed_flash_mla_fp8(
                        ws_->d_q_abs, ws_->d_q_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full),
                        nullptr, ws_->d_out_lat,
                        M_loc, H_full, win_pre + m_beg, win_pre + n, 0, kSlidingWindow, kMlaSoftmaxScale, stream_);
                } else {
                    kernels::launch_absorbed_flash_mla(
                        ws_->d_q_abs, ws_->d_q_pe, swa.d_c_kv, swa.d_k_pe,
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks_full),
                        nullptr, ws_->d_out_lat, ws_->d_mla_split,
                        M_loc, H_full, prev_len + m_beg, 0, kSlidingWindow, SwaLayerState::kRingCap, kMlaSoftmaxScale, stream_);
                }
            }
            swa.len = prev_len + n;
        }

        if (!do_swa_unab) {
            kernels::launch_mla_v_unembed_gate(
                ws_->d_out_lat, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uv_full), ws_->d_gate,
                ws_->d_attn_out, M_loc, H_full, cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_);
        }
        kernels::launch_mxfp8_linear(
            ws_->d_attn_out, L.attn.o_proj_full_mx, nullptr, nullptr,
            ws_->d_branch_local, M_loc, kHidden, H_full * kVHeadDim, ws_->mx_ws, cublas_, stream_);
        kernels::launch_rms_norm(
            ws_->d_branch_local, reinterpret_cast<const __nv_bfloat16*>(L.attn.post_proj_norm),
            ws_->d_branch, M_loc, kHidden, kRmsNormEps, stream_);
        mark_add(prof_.attn_ms);

        // 2d. Fused Super-iHC: Attn post-expand -> MLP pre-reduce -> post_attn_norm on M_loc!
        mark_start();
        kernels::launch_super_ihc_post_pre_norm(
            hc_in, ws_->d_branch, ws_->d_post_gates,
            L.hc_mlp.fn, L.hc_mlp.base, L.hc_mlp.scale,
            reinterpret_cast<const __nv_bfloat16*>(L.post_attn_norm),
            hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
            M_loc, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
            reinterpret_cast<const __nv_bfloat16*>(L.hc_mlp.fn_bf16), ws_->d_ihc_done);
        use_a = !use_a;
        hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;
        mark_add(prof_.ihc_ms);

        // 2e. FFN: Full L0 Dense on M_loc (ZERO comm!) OR NVFP4 MoE AG + RS + Local Shared Expert!
        mark_start();
        if (!L.is_moe) {
            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.dense.gu_full_mx, nullptr, nullptr,
                ws_->d_dense_gu, M_loc, 2 * L.dense.inter_full, kHidden, ws_->mx_ws, cublas_, stream_);
            kernels::launch_swiglu_fused(ws_->d_dense_gu, ws_->d_dense_mid, M_loc, L.dense.inter_full, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_dense_mid, L.dense.dn_full_mx, nullptr, nullptr,
                ws_->d_branch_local, M_loc, kHidden, L.dense.inter_full, ws_->mx_ws, cublas_, stream_);
            kernels::launch_rms_norm(
                ws_->d_branch_local, reinterpret_cast<const __nv_bfloat16*>(L.dense.post_fc2_norm),
                ws_->d_branch, M_loc, kHidden, kRmsNormEps, stream_);
            mark_add(prof_.moe_ms);
        } else {
            // Quantize d_normed [M_loc, 3072] ONCE for router + sh_gu_full + lat_dn!
            const bool reuse_normed_moe = (M_loc > 16) && L.moe.router_mx.valid() && L.moe.lat_dn_mx.valid() && L.moe.sh_gu_full_mx.valid() &&
                                          (static_cast<size_t>((M_loc + 15) & ~15) * kHidden <= ws_->mx_ws.act_fp8_bytes);
            if (reuse_normed_moe) {
                kernels::launch_mxfp8_quantize_act(ws_->d_normed, ws_->mx_ws, M_loc, kHidden, stream_);
            }
            kernels::launch_mxfp8_linear_f32_out(
                ws_->d_normed, L.moe.router_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.router_w),
                ws_->d_router_logits, M_loc, kNumRoutedExperts, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);
            kernels::launch_moe_router_topk16_from_logits(
                ws_->d_router_logits, L.moe.router_bias, ws_->d_route_ids, ws_->d_route_w,
                M_loc, kRoutedScale, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.moe.lat_dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_dn_w), nullptr,
                ws_->d_dp_latent_loc, M_loc, kLatentDim, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);

            // Pack local NVFP4 activations + routing (976 B/tok = 3.2x less wire!)
            kernels::launch_pack_moe_ag_nvfp4(
                ws_->d_dp_latent_loc, ws_->d_route_ids, ws_->d_route_w,
                ws_->d_dp_moe_pack_loc, M_loc, valid_loc, stream_);
            mark_add(prof_.moe_ms);

            // OVERLAP #3A: Run MoE AG on comm_stream_ WHILE stream_ computes sh_gu_full_mx + swiglu!
            mark_start();
            handoff_to_comm();
            comm_.ring_allgather_bulk(
                ws_->d_dp_moe_pack_loc, ws_->d_dp_moe_pack_all,
                static_cast<size_t>(M_loc) * kernels::kMoeAgPackBytes, cstream);
            mark_add(prof_.comm_ms);
            if (use_overlap) HY41_CUDA_CHECK(cudaEventRecord(ev_comm_to_comp_, comm_stream_));

            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.moe.sh_gu_full_mx, nullptr, nullptr,
                ws_->d_sh_gu, M_loc, 2 * L.moe.inter_full, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);
            kernels::launch_swiglu_fused(ws_->d_sh_gu, ws_->d_sh_mid, M_loc, L.moe.inter_full, stream_);
            if (use_overlap) HY41_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_comm_to_comp_, 0));

            mark_start();
            kernels::launch_unpack_moe_ag_nvfp4(
                ws_->d_dp_moe_pack_all,
                ws_->moe_sc.d_act_fp4, ws_->moe_sc.d_act_sf, ws_->moe_sc.d_act_row_s2,
                ws_->d_route_ids, ws_->d_route_w, M_pad, stream_);
            kernels::launch_nvfp4_latent_moe_prequant(
                ws_->d_route_ids, ws_->d_route_w,
                L.moe.exp_gu_w, L.moe.exp_gu_s, L.moe.exp_g_s2, L.moe.exp_u_s2,
                L.moe.exp_dn_w, L.moe.exp_dn_s, L.moe.exp_dn_s2,
                ws_->d_latent_out, ws_->moe_sc, M_pad, L.moe.inter_loc, kSwigluLimit, stream_);
            mark_add(prof_.moe_ms);

            // OVERLAP #3B: Run ReduceScatter on comm_stream_ WHILE stream_ computes sh_dn_full_mx!
            mark_start();
            handoff_to_comm();
            comm_.ring_reduce_scatter_bf16(ws_->d_latent_out, ws_->d_dp_latent_loc, M_loc, kLatentDim, cstream);
            mark_add(prof_.comm_ms);
            if (use_overlap) HY41_CUDA_CHECK(cudaEventRecord(ev_comm_to_comp_, comm_stream_));

            mark_start();
            kernels::launch_mxfp8_linear(
                ws_->d_sh_mid, L.moe.sh_dn_full_mx, nullptr, nullptr,
                ws_->d_sh_out, M_loc, kHidden, L.moe.inter_full, ws_->mx_ws, cublas_, stream_);
            if (use_overlap) HY41_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_comm_to_comp_, 0));
            kernels::launch_mxfp8_linear(
                ws_->d_dp_latent_loc, L.moe.lat_up_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_up_w), nullptr,
                ws_->d_branch_local, M_loc, kHidden, kLatentDim, ws_->mx_ws, cublas_, stream_);
            kernels::launch_add_rms_norm(
                ws_->d_branch_local, ws_->d_sh_out,
                reinterpret_cast<const __nv_bfloat16*>(L.moe.combine_norm),
                ws_->d_branch, M_loc, kHidden, kRmsNormEps, stream_);
            mark_add(prof_.moe_ms);
        }

        // 2f. Post-FFN Super-iHC on M_loc!
        mark_start();
        const bool next_has_eng = (i + 1 < kNumLayers) && has_engram &&
                                  (engram_index_of_layer(i + 1) >= 0) &&
                                  (ws_->eng_owner[engram_index_of_layer(i + 1)] != -2);
        if (i + 1 < kNumLayers && !next_has_eng) {
            const LayerWeights& NL = weights_.layers[i + 1];
            kernels::launch_super_ihc_post_pre_norm(
                hc_in, ws_->d_branch, ws_->d_post_gates,
                NL.hc_attn.fn, NL.hc_attn.base, NL.hc_attn.scale,
                reinterpret_cast<const __nv_bfloat16*>(NL.input_norm),
                hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                M_loc, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(NL.hc_attn.fn_bf16), ws_->d_ihc_done);
            use_a = !use_a;
            attn_ready = true;
        } else if (i + 1 == kNumLayers) {
            kernels::launch_super_ihc_post_pre_norm(
                hc_in, ws_->d_branch, ws_->d_post_gates,
                weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
                reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
                hc_out, ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
                M_loc, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
            use_a = !use_a;
            head_ready = true;
        } else {
            kernels::launch_ihc_post(hc_in, ws_->d_branch, ws_->d_post_gates, hc_out, M_loc, kHidden, stream_);
            use_a = !use_a;
            attn_ready = false;
        }
        mark_add(prof_.ihc_ms);
    }

    if (!head_ready) {
        __nv_bfloat16* hc_final = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        kernels::launch_ihc_pre_norm(
            hc_final, weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
            reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
            ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
            M_loc, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
            reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
    }

    // Broadcast last token's post-norm hidden from last_rk -> d_last_post_norm_ on ALL ranks!
    if (rank == last_rk) {
        HY41_CUDA_CHECK(cudaMemcpyAsync(
            d_last_post_norm_, ws_->d_post_norm_hidden + static_cast<size_t>(last_in_rk) * kHidden,
            kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }
    comm_.ring_broadcast_raw(last_rk, d_last_post_norm_, kHidden * sizeof(__nv_bfloat16), stream_);

    // Optional full hidden gather (used by exact prompt NLL gate!)
    if (gather_all_hidden) {
        comm_.ring_allgather_bulk(
            ws_->d_post_norm_hidden, ws_->d_dp_hidden_all,
            static_cast<size_t>(M_loc) * kHidden * sizeof(__nv_bfloat16), stream_);
        HY41_CUDA_CHECK(cudaMemcpyAsync(
            ws_->d_post_norm_hidden, ws_->d_dp_hidden_all,
            static_cast<size_t>(n) * kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    }

    // 3. Vocab-sharded LM Head (only trailing 1 row via d_last_post_norm_!)
    if (logit_rows == 1) {
        mark_start();
        if (!need_full_logits && weights_.cert_lm_head.valid()) {
            kernels::launch_cert_i8_lm_head_argmax(
                d_last_post_norm_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                weights_.cert_lm_head, ws_->d_logits_loc, ws_->d_argmax_loc,
                ws_->cert_sc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
            const size_t pbytes = sizeof(kernels::ArgmaxPair);
            comm_.ring_allgather_raw(ws_->d_argmax_loc, ws_->d_argmax_all, pbytes, stream_);
            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_all, pbytes * world, cudaMemcpyDeviceToHost, stream_));
        } else {
            kernels::launch_bf16_linear_f32_out(
                d_last_post_norm_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                ws_->d_logits_loc, 1, weights_.vocab_loc(), kHidden, cublas_, stream_);
            if (need_full_logits) {
                comm_.ring_allgather_raw(
                    ws_->d_logits_loc, ws_->d_logits_all,
                    static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
                if (h_full_logits_out && rank == 0) {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        h_full_logits_out, ws_->d_logits_all,
                        static_cast<size_t>(kVocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                }
            }
            if (h_greedy_out || !need_full_logits) {
                kernels::launch_local_argmax_f32(
                    ws_->d_logits_loc, ws_->d_argmax_loc, 1,
                    weights_.vocab_loc(), weights_.vocab_off(), stream_);
                const size_t pbytes = sizeof(kernels::ArgmaxPair);
                comm_.ring_allgather_raw(ws_->d_argmax_loc, ws_->d_argmax_all, pbytes, stream_);
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_all, pbytes * world, cudaMemcpyDeviceToHost, stream_));
            }
        }
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_greedy_out && rank == 0) {
            float bv = -INFINITY;
            int32_t bi = 0;
            for (int rk = 0; rk < world; ++rk) {
                const auto& p = ws_->h_argmax_all[rk];
                if (p.val > bv || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
            }
            h_greedy_out[0] = bi;
        }
        mark_add(prof_.lm_ms);
    } else {
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // 4. Commit logical lengths & Engram tail
    if (swa_used_shift) {
        state_.swa_valid_from = std::max(state_.swa_valid_from, prev_len + n - swa_tail_k_min);
    }
    state_.seq_len = prev_len + n;
    for (int t = 0; t < n; ++t) state_.token_history.push_back(tokens[t]);
    if (has_engram) state_.engram_tail = last_engram_span_.tail_after(n);
    if (do_prof) prof_.steps++;
    return true;
}

bool Hy41Engine::execute_forward_impl(
    const int32_t* tokens, int n, int logit_rows,
    bool record_rollback, bool need_full_logits,
    float* h_full_logits_out, int32_t* h_greedy_out,
    bool allow_graph, bool gather_all_hidden)
{
    if (n <= 0 || n > ws_->max_m) return false;
    if (logit_rows > n) logit_rows = n;
    if (logit_rows > 16) logit_rows = 16;

    state_.written_len = std::max(state_.written_len, state_.seq_len + n);

    // Wave 6C Fast Path: Sequence-Parallel DP-Prefill + Blackwell FP8 FlashMLA!
    const char* dp_env = std::getenv("HY41_DP_PREFILL");
    const bool allow_dp = (dp_env == nullptr || std::atoi(dp_env) != 0);
    if (allow_dp && cfg_.world_size > 1 && weights_.has_dp_weights() &&
        n >= 256 && logit_rows <= 1 && !record_rollback) {
        return execute_dp_prefill_impl(tokens, n, logit_rows, gather_all_hidden, need_full_logits, h_full_logits_out, h_greedy_out);
    }

    const int prev_len = state_.seq_len;
    const bool do_prof = cfg_.profile_layers && (cfg_.rank == 0);
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_mark = 0.0;
    auto mark_start = [&]() { if (do_prof) { cudaStreamSynchronize(stream_); t_mark = now_ms(); } };
    auto mark_add   = [&](double& acc) { if (do_prof) { cudaStreamSynchronize(stream_); acc += (now_ms() - t_mark); } };

    // 0. Hash tokens & launch async SSD io_uring Engram prefetch BEFORE Layer 0 (skipped if all RAM!)
    uint64_t eng_job = 0;
    bool has_engram = engram_.active() && (ws_->eng_owner[0] != -2);
    if (has_engram) {
        last_engram_span_ = engram_.hash_tokens(tokens, n, state_.engram_tail);
        if (!ws_->all_eng_ram) {
            eng_job = engram_.prefetch_async(last_engram_span_);
        }
    }

    // ------------------------------------------------------------------------
    // FAST PATH: 5-Subgraph Distributed CUDA Graphs for M=1 AR & M=2..8 Verify!
    // Cuts ~1,000 host kernel launches + 48 D2D memcpys per step -> 5 graph launches!
    // ------------------------------------------------------------------------
    const bool use_graph = allow_graph && cfg_.enable_graphs && !need_full_logits &&
                           (n == 1 || (record_rollback && n <= 16)) &&
                           (prev_len + n <= kIdxCandidateTopK);
    if (use_graph) {
        Workspace::GraphPlan* plan = nullptr;
        for (auto& p : ws_->graph_plans) {
            if (p.n == n && p.logit_rows == logit_rows &&
                p.record_rollback == record_rollback && p.has_engram == has_engram) {
                plan = &p;
                break;
            }
        }

        if (!plan) {
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (cfg_.world_size > 1) {
                comm_.ring_wait_idle();
                comm_.set_next_slot(0);
            }

            Workspace::GraphPlan np{};
            np.n               = n;
            np.logit_rows      = logit_rows;
            np.record_rollback = record_rollback;
            np.has_engram      = has_engram;
            const bool split_subs = has_engram && !ws_->all_eng_ram;
            np.num_subgraphs   = split_subs ? (kNumEngramLayers + 1) : 1;

            const int seg_bounds[kNumEngramLayers + 2] = {0, 1, 11, 21, 31, kNumLayers};
            const int32_t* d_pos_ptr = &ws_->d_graph_meta->prev_len;

            bool use_a = true;
            bool attn_ready = false;
            bool head_ready = false;
            int dsa_cursor = 0;
            int swa_cursor = 0;

            for (int seg = 0; seg < np.num_subgraphs; ++seg) {
                const int l_beg = split_subs ? seg_bounds[seg]     : 0;
                const int l_end = split_subs ? seg_bounds[seg + 1] : kNumLayers;

                comm_.reset_capture_ring_ops();
                HY41_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));

                if (seg == 0) {
                    kernels::launch_embed_broadcast_hc(
                        ws_->d_ids, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
                        ws_->d_hc_a, n, kHidden, stream_);
                }

                for (int i = l_beg; i < l_end; ++i) {
                    const LayerWeights& L = weights_.layers[i];
                    __nv_bfloat16* hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
                    __nv_bfloat16* hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;

                    const int eslot = engram_index_of_layer(i);
                    if (eslot >= 0 && has_engram && ws_->eng_owner[eslot] != -2) {
                        const int owner = ws_->eng_owner[eslot];
                        const size_t eng_bytes = static_cast<size_t>(n) * kEngramDim * 2;
                        __nv_bfloat16* eng_raw_ptr = ws_->all_eng_ram ? ws_->d_eng_slot_raw[eslot] : ws_->d_eng_raw;
                        if (owner >= 0 && cfg_.world_size > 1) {
                            comm_.ring_broadcast_raw(owner, eng_raw_ptr, eng_bytes, stream_);
                        }
                        kernels::launch_engram_head_norm(
                            eng_raw_ptr, reinterpret_cast<const __nv_bfloat16*>(L.engram.head_norms),
                            ws_->d_eng_normed, n, stream_);
                        if (cfg_.world_size > 1 && L.engram.vk_shard_mx.valid()) {
                            const int ek_loc = kEngramDim / cfg_.world_size;
                            kernels::launch_mxfp8_linear_kslice_small(
                                ws_->d_eng_normed, kEngramDim, cfg_.rank * ek_loc,
                                L.engram.vk_shard_mx, ws_->d_eng_vk, n, 5 * kHidden, ek_loc, stream_);
                            comm_.allreduce_bf16_inplace(ws_->d_eng_vk, static_cast<size_t>(n) * 5 * kHidden, stream_);
                            kernels::launch_engram_vk_bias_split(
                                ws_->d_eng_vk,
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.val_b),
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.key_b),
                                ws_->d_eng_val, ws_->d_eng_keys, n, kHidden, stream_);
                        } else {
                            kernels::launch_mxfp8_linear(
                                ws_->d_eng_normed, L.engram.val_mx,
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.val_w),
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.val_b),
                                ws_->d_eng_val, n, kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_);
                            kernels::launch_mxfp8_linear(
                                ws_->d_eng_normed, L.engram.key_mx,
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.key_w),
                                reinterpret_cast<const __nv_bfloat16*>(L.engram.key_b),
                                ws_->d_eng_keys, n, 4 * kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_);
                        }
                        kernels::launch_engram_gate_add(
                            hc_in, ws_->d_eng_val, ws_->d_eng_keys,
                            reinterpret_cast<const __nv_bfloat16*>(L.engram.pre_gamma),
                            reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_key_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_query_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.engram.per_hc_scales),
                            ws_->d_eng_mask, hc_out, n, kHidden, stream_);
                        use_a = !use_a;
                        hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
                        hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;
                        attn_ready = false;
                    }

                    if (!attn_ready) {
                        kernels::launch_ihc_pre_norm(
                            hc_in, L.hc_attn.fn, L.hc_attn.base, L.hc_attn.scale,
                            reinterpret_cast<const __nv_bfloat16*>(L.input_norm),
                            ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                            n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                            reinterpret_cast<const __nv_bfloat16*>(L.hc_attn.fn_bf16), ws_->d_ihc_done);
                    }

                    const int H_loc = L.attn.heads_loc;
                    const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim;
                    kernels::launch_mxfp8_linear(
                        ws_->d_normed, L.attn.qkvl_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.qkvl_w), nullptr,
                        ws_->d_qkvl, n, qkvl_n, kHidden, ws_->mx_ws, cublas_, stream_);
                    kernels::launch_split_qkvl_norm_rope(
                        ws_->d_qkvl,
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.q_a_norm_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.kv_a_norm_w),
                        L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
                        ws_->d_q_c, ws_->d_c_kv_cur, ws_->d_k_pe_cur, ws_->d_gate,
                        n, H_loc, 0, kRmsNormEps, stream_, d_pos_ptr);
                    kernels::launch_mxfp8_linear(
                        ws_->d_q_c, L.attn.q_b_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.q_b_w), nullptr,
                        ws_->d_q_b, n, H_loc * kQkHeadDim, kQLoraRank, ws_->mx_ws, cublas_, stream_);
                    kernels::launch_mla_q_absorb_rope_mxfp8(
                        ws_->d_q_b, L.attn.w_uk_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uk),
                        L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
                        ws_->d_q_abs, ws_->d_q_pe, n, H_loc, 0,
                        cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_, d_pos_ptr);

                    if (L.attn.is_dsa) {
                        DsaLayerState& dsa = state_.dsa[dsa_cursor++];
                        kernels::launch_kv_append(ws_->d_c_kv_cur, ws_->d_k_pe_cur, dsa.d_c_kv, dsa.d_k_pe, n, 0, 0, stream_, d_pos_ptr);
                        const IndexerWeights& ix = L.attn.indexer;
                        kernels::launch_mxfp8_linear(
                            ws_->d_normed, ix.tok_k_mx, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_proj_w), nullptr,
                            ws_->d_ix_ktok, n, kIdxHeadDim, kHidden, ws_->mx_ws, cublas_, stream_);
                        kernels::launch_rms_norm(
                            ws_->d_ix_ktok, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_norm_w),
                            ws_->d_ix_ktok, n, kIdxHeadDim, kRmsNormEps, stream_);
                        kernels::launch_dsa_tail_and_pool_meta(
                            ws_->d_ix_ktok, dsa.d_tail_keys, ws_->d_ix_kfull,
                            record_rollback ? dsa.d_saved_tok_keys : nullptr,
                            ix.key_val_w, ix.key_gate_w, ix.intra_ape, ix.key_norm_w, d_inv_freq_dsa_,
                            dsa.d_grp_keys, ws_->d_graph_meta, n, kRmsNormEps, stream_);
                        kernels::launch_absorbed_flash_mla(
                            ws_->d_q_abs, ws_->d_q_pe, dsa.d_c_kv, dsa.d_k_pe,
                            reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                            nullptr, ws_->d_out_lat, ws_->d_mla_split,
                            n, H_loc, 0, 0, 0, 0, kMlaSoftmaxScale, stream_, d_pos_ptr);
                    } else {
                        SwaLayerState& swa = state_.swa[swa_cursor++];
                        kernels::launch_kv_append(ws_->d_c_kv_cur, ws_->d_k_pe_cur, swa.d_c_kv, swa.d_k_pe, n, 0, SwaLayerState::kRingCap, stream_, d_pos_ptr);
                        kernels::launch_absorbed_flash_mla(
                            ws_->d_q_abs, ws_->d_q_pe, swa.d_c_kv, swa.d_k_pe,
                            reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                            nullptr, ws_->d_out_lat, ws_->d_mla_split,
                            n, H_loc, 0, 0, kSlidingWindow, SwaLayerState::kRingCap, kMlaSoftmaxScale, stream_, d_pos_ptr);
                    }

                    kernels::launch_mla_v_unembed_gate_mxfp8(
                        ws_->d_out_lat, L.attn.w_uv_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uv), ws_->d_gate,
                        ws_->d_attn_out, n, H_loc, cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_);
                    kernels::launch_mxfp8_linear(
                        ws_->d_attn_out, L.attn.o_proj_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.o_proj_w), nullptr,
                        ws_->d_branch_local, n, kHidden, H_loc * kVHeadDim, ws_->mx_ws, cublas_, stream_);

                    comm_.allreduce_post_norm_bf16(
                        ws_->d_branch_local, nullptr,
                        reinterpret_cast<const __nv_bfloat16*>(L.attn.post_proj_norm),
                        ws_->d_branch, n, kHidden, kRmsNormEps, stream_);

                    kernels::launch_super_ihc_post_pre_norm(
                        hc_in, ws_->d_branch, ws_->d_post_gates,
                        L.hc_mlp.fn, L.hc_mlp.base, L.hc_mlp.scale,
                        reinterpret_cast<const __nv_bfloat16*>(L.post_attn_norm),
                        hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                        n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                        reinterpret_cast<const __nv_bfloat16*>(L.hc_mlp.fn_bf16), ws_->d_ihc_done);
                    use_a = !use_a;
                    hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
                    hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;

                    if (!L.is_moe) {
                        kernels::launch_mxfp8_linear(
                            ws_->d_normed, L.dense.gu_mx, reinterpret_cast<const __nv_bfloat16*>(L.dense.gu_w), nullptr,
                            ws_->d_dense_gu, n, 2 * L.dense.inter_loc, kHidden, ws_->mx_ws, cublas_, stream_);
                        kernels::launch_swiglu_fused(ws_->d_dense_gu, ws_->d_dense_mid, n, L.dense.inter_loc, stream_);
                        kernels::launch_mxfp8_linear(
                            ws_->d_dense_mid, L.dense.dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.dense.dn_w), nullptr,
                            ws_->d_branch_local, n, kHidden, L.dense.inter_loc, ws_->mx_ws, cublas_, stream_);
                        comm_.allreduce_post_norm_bf16(
                            ws_->d_branch_local, nullptr,
                            reinterpret_cast<const __nv_bfloat16*>(L.dense.post_fc2_norm),
                            ws_->d_branch, n, kHidden, kRmsNormEps, stream_);
                    } else {
                        if (L.moe.router_mx.valid()) {
                            kernels::launch_mxfp8_linear_f32_out(
                                ws_->d_normed, L.moe.router_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.router_w),
                                ws_->d_router_logits, n, kNumRoutedExperts, kHidden, ws_->mx_ws, cublas_, stream_);
                            kernels::launch_moe_router_topk16_from_logits(
                                ws_->d_router_logits, L.moe.router_bias, ws_->d_route_ids, ws_->d_route_w,
                                n, kRoutedScale, stream_);
                        } else {
                            kernels::launch_moe_router_topk16(
                                ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(L.moe.router_w),
                                L.moe.router_bias, ws_->d_route_ids, ws_->d_route_w,
                                n, kRoutedScale, cublas_, ws_->d_router_logits, stream_);
                        }
                        kernels::launch_mxfp8_linear(
                            ws_->d_normed, L.moe.lat_dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_dn_w), nullptr,
                            ws_->d_latent_in, n, kLatentDim, kHidden, ws_->mx_ws, cublas_, stream_);
                        kernels::launch_nvfp4_latent_moe(
                            ws_->d_latent_in, ws_->d_route_ids, ws_->d_route_w,
                            L.moe.exp_gu_w, L.moe.exp_gu_s, L.moe.exp_g_s2, L.moe.exp_u_s2,
                            L.moe.exp_dn_w, L.moe.exp_dn_s, L.moe.exp_dn_s2,
                            ws_->d_latent_out, ws_->moe_sc, n, L.moe.inter_loc, kSwigluLimit, stream_);
                        kernels::launch_mxfp8_linear(
                            ws_->d_latent_out, L.moe.lat_up_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_up_w), nullptr,
                            ws_->d_branch_local, n, kHidden, kLatentDim, ws_->mx_ws, cublas_, stream_);
                        kernels::launch_mxfp8_linear(
                            ws_->d_normed, L.moe.sh_gu_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.sh_gu_w), nullptr,
                            ws_->d_sh_gu, n, 2 * L.moe.inter_loc, kHidden, ws_->mx_ws, cublas_, stream_);
                        kernels::launch_swiglu_fused(ws_->d_sh_gu, ws_->d_sh_mid, n, L.moe.inter_loc, stream_);
                        kernels::launch_mxfp8_linear(
                            ws_->d_sh_mid, L.moe.sh_dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.sh_dn_w), nullptr,
                            ws_->d_sh_out, n, kHidden, L.moe.inter_loc, ws_->mx_ws, cublas_, stream_);
                        comm_.allreduce_post_norm_bf16(
                            ws_->d_branch_local, ws_->d_sh_out,
                            reinterpret_cast<const __nv_bfloat16*>(L.moe.combine_norm),
                            ws_->d_branch, n, kHidden, kRmsNormEps, stream_);
                    }

                    const bool next_has_eng = (i + 1 < kNumLayers) && has_engram &&
                                              (engram_index_of_layer(i + 1) >= 0) &&
                                              (ws_->eng_owner[engram_index_of_layer(i + 1)] != -2);
                    if (i + 1 < kNumLayers && !next_has_eng) {
                        const LayerWeights& NL = weights_.layers[i + 1];
                        kernels::launch_super_ihc_post_pre_norm(
                            hc_in, ws_->d_branch, ws_->d_post_gates,
                            NL.hc_attn.fn, NL.hc_attn.base, NL.hc_attn.scale,
                            reinterpret_cast<const __nv_bfloat16*>(NL.input_norm),
                            hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                            n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                            reinterpret_cast<const __nv_bfloat16*>(NL.hc_attn.fn_bf16), ws_->d_ihc_done);
                        use_a = !use_a;
                        attn_ready = true;
                    } else if (i + 1 == kNumLayers) {
                        kernels::launch_super_ihc_post_pre_norm(
                            hc_in, ws_->d_branch, ws_->d_post_gates,
                            weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
                            reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
                            hc_out, ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
                            n, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                            reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
                        use_a = !use_a;
                        head_ready = true;
                    } else {
                        kernels::launch_ihc_post(hc_in, ws_->d_branch, ws_->d_post_gates, hc_out, n, kHidden, stream_);
                        use_a = !use_a;
                        attn_ready = false;
                    }
                }

                if (seg == np.num_subgraphs - 1) {
                    if (!head_ready) {
                        __nv_bfloat16* hc_final = use_a ? ws_->d_hc_a : ws_->d_hc_b;
                        kernels::launch_ihc_pre_norm(
                            hc_final, weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
                            reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
                            ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
                            n, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                            reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
                    }
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        d_last_post_norm_, ws_->d_post_norm_hidden + static_cast<size_t>(n - 1) * kHidden,
                        kHidden * 2, cudaMemcpyDeviceToDevice, stream_));
                    if (logit_rows > 0) {
                        const int first = n - logit_rows;
                        const __nv_bfloat16* h_tail = ws_->d_post_norm_hidden + static_cast<size_t>(first) * kHidden;
                        if (weights_.cert_lm_head.valid() && logit_rows <= 16) {
                            kernels::launch_cert_i8_lm_head_argmax(
                                h_tail, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                                weights_.cert_lm_head, ws_->d_logits_loc, ws_->d_argmax_loc,
                                ws_->cert_sc, logit_rows, weights_.vocab_loc(), weights_.vocab_off(), stream_);
                        } else {
                            kernels::launch_bf16_linear_f32_out(
                                h_tail, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                                ws_->d_logits_loc, logit_rows, weights_.vocab_loc(), kHidden, cublas_, stream_);
                            kernels::launch_local_argmax_f32(
                                ws_->d_logits_loc, ws_->d_argmax_loc, logit_rows,
                                weights_.vocab_loc(), weights_.vocab_off(), stream_);
                        }
                        const size_t pbytes = static_cast<size_t>(logit_rows) * sizeof(kernels::ArgmaxPair);
                        if (cfg_.world_size > 1) {
                            comm_.ring_allgather_raw(ws_->d_argmax_loc, ws_->d_argmax_all, pbytes, stream_);
                            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_all, pbytes * cfg_.world_size, cudaMemcpyDeviceToHost, stream_));
                        } else {
                            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_loc, pbytes, cudaMemcpyDeviceToHost, stream_));
                        }
                    }
                }

                cudaGraph_t g = nullptr;
                HY41_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                HY41_CUDA_CHECK(cudaGraphInstantiate(&np.exec[seg], g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
                np.ring_ops[seg] = comm_.take_capture_ring_ops();
            }

            ws_->graph_plans.push_back(np);
            plan = &ws_->graph_plans.back();
        }

        // Update tiny pinned metadata + token IDs + Engram mask asynchronously!
        std::memcpy(ws_->h_ids_pin, tokens, static_cast<size_t>(n) * 4);
        ws_->h_graph_meta->prev_len  = prev_len;
        ws_->h_graph_meta->dsa_gc    = state_.dsa[0].group_count;
        ws_->h_graph_meta->dsa_tl    = state_.dsa[0].tail_len;
        ws_->h_graph_meta->dsa_tbase = state_.dsa[0].tail_base_pos;
        HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ids, ws_->h_ids_pin, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, stream_));
        HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_graph_meta, ws_->h_graph_meta, sizeof(kernels::GraphStepMeta), cudaMemcpyHostToDevice, stream_));
        if (has_engram) {
            std::memcpy(ws_->h_eng_mask_pin, last_engram_span_.mask.data(), n);
            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_mask, ws_->h_eng_mask_pin, n, cudaMemcpyHostToDevice, stream_));
            if (ws_->all_eng_ram) {
                const size_t eng_bytes = static_cast<size_t>(n) * kEngramDim * 2;
                for (int s = 0; s < kNumEngramLayers; ++s) {
                    const int owner = ws_->eng_owner[s];
                    if (owner == -1 || owner == cfg_.rank) {
                        engram_.lookup_ram_direct(last_engram_span_, s, ws_->h_eng_pin[s]);
                        HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_slot_raw[s], ws_->h_eng_pin[s], eng_bytes, cudaMemcpyHostToDevice, stream_));
                    }
                }
            }
        }

        // Launch Subgraph 0 (FULL 42 layers in ONE monolithic graph when all_eng_ram=true!)
        HY41_CUDA_CHECK(cudaGraphLaunch(plan->exec[0], stream_));
        if (cfg_.world_size > 1) comm_.ring_note_submitted(plan->ring_ops[0]);

        // Launch Subgraphs 1..4 ONLY when some Engram slots are still SSD-backed!
        const size_t eng_bytes = static_cast<size_t>(n) * kEngramDim * 2;
        for (int s = 0; s < plan->num_subgraphs - 1; ++s) {
            const int owner = ws_->eng_owner[s];
            if (owner == -1 || owner == cfg_.rank) {
                if (engram_.is_ram_resident(s)) {
                    engram_.lookup_ram_direct(last_engram_span_, s, ws_->h_eng_pin[s]);
                } else {
                    engram_.wait_slot(eng_job, s, ws_->h_eng_pin[s]);
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_raw, ws_->h_eng_pin[s], eng_bytes, cudaMemcpyHostToDevice, stream_));
            }
            HY41_CUDA_CHECK(cudaGraphLaunch(plan->exec[s + 1], stream_));
            if (cfg_.world_size > 1) comm_.ring_note_submitted(plan->ring_ops[s + 1]);
        }

        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (cfg_.world_size > 1) {
            uint64_t tot_ops = 0;
            for (int s = 0; s < plan->num_subgraphs; ++s) tot_ops += plan->ring_ops[s];
            comm_.set_next_slot(static_cast<int>(tot_ops & 3ULL));
        }

        if (logit_rows > 0 && h_greedy_out && cfg_.rank == 0) {
            for (int r = 0; r < logit_rows; ++r) {
                float bv = -INFINITY;
                int32_t bi = 0;
                for (int rk = 0; rk < cfg_.world_size; ++rk) {
                    const auto& p = ws_->h_argmax_all[rk * logit_rows + r];
                    if (p.val > bv || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
                }
                h_greedy_out[r] = bi;
            }
        }

        // Update CPU sequence & DSA/SWA metadata identically to eager path!
        const int prev_gc   = state_.dsa[0].group_count;
        const int prev_tl   = state_.dsa[0].tail_len;
        const int base_pos  = (prev_tl > 0) ? state_.dsa[0].tail_base_pos : prev_len;
        const int tot_toks  = prev_tl + n;
        const int n_new     = tot_toks / kIdxCompressRatio;
        const int usable    = n_new * kIdxCompressRatio;
        const int rem       = tot_toks - usable;
        for (auto& dsa : state_.dsa) {
            if (record_rollback) {
                dsa.saved_len       = prev_len;
                dsa.saved_grp_count = prev_gc;
                dsa.saved_tail_len  = prev_tl;
                dsa.saved_tail_base = base_pos;
                dsa.prev_topk_k     = 0;
                dsa.saved_topk_k    = 0;
            }
            dsa.len           = prev_len + n;
            dsa.group_count   = prev_gc + n_new;
            dsa.tail_len      = rem;
            dsa.tail_base_pos = base_pos + usable;
            dsa.last_topk_k   = 0;
        }
        for (auto& swa : state_.swa) swa.len = prev_len + n;
        state_.seq_len = prev_len + n;
        for (int t = 0; t < n; ++t) state_.token_history.push_back(tokens[t]);
        if (has_engram) state_.engram_tail = last_engram_span_.tail_after(n);
        return true;
    }

    if (has_engram) {
        HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_mask, last_engram_span_.mask.data(), n, cudaMemcpyHostToDevice, stream_));
    }

    // 1. Copy token IDs & embed + broadcast 4-stream iHC
    HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ids, tokens, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, stream_));
    kernels::launch_embed_broadcast_hc(
        ws_->d_ids, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
        ws_->d_hc_a, n, kHidden, stream_);

    bool use_a = true;
    bool attn_ready = false;
    bool head_ready = false;
    int dsa_cursor = 0;
    int swa_cursor = 0;

    for (int i = 0; i < kNumLayers; ++i) {
        const LayerWeights& L = weights_.layers[i];
        __nv_bfloat16* hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        __nv_bfloat16* hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;

        // 2a. Engram injection at layers [1, 11, 21, 31]
        const int eslot = engram_index_of_layer(i);
        if (eslot >= 0 && has_engram && ws_->eng_owner[eslot] != -2) {
            mark_start();
            const int owner = ws_->eng_owner[eslot];
            const size_t eng_bytes = static_cast<size_t>(n) * kEngramDim * 2;
            if (owner == -1 || owner == cfg_.rank) {
                if (engram_.is_ram_resident(eslot)) {
                    engram_.lookup_ram_direct(last_engram_span_, eslot, ws_->h_eng_pin[eslot]);
                } else {
                    engram_.wait_slot(eng_job, eslot, ws_->h_eng_pin[eslot]);
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_eng_raw, ws_->h_eng_pin[eslot], eng_bytes, cudaMemcpyHostToDevice, stream_));
            }
            if (owner >= 0 && cfg_.world_size > 1) {
                comm_.ring_broadcast_raw(owner, ws_->d_eng_raw, eng_bytes, stream_);
            }
            kernels::launch_engram_head_norm(
                ws_->d_eng_raw, reinterpret_cast<const __nv_bfloat16*>(L.engram.head_norms),
                ws_->d_eng_normed, n, stream_);
            if (n <= 16 && cfg_.world_size > 1 && L.engram.vk_shard_mx.valid()) {
                const int ek_loc = kEngramDim / cfg_.world_size;
                kernels::launch_mxfp8_linear_kslice_small(
                    ws_->d_eng_normed, kEngramDim, cfg_.rank * ek_loc,
                    L.engram.vk_shard_mx, ws_->d_eng_vk, n, 5 * kHidden, ek_loc, stream_);
                comm_.allreduce_bf16_inplace(ws_->d_eng_vk, static_cast<size_t>(n) * 5 * kHidden, stream_);
                kernels::launch_engram_vk_bias_split(
                    ws_->d_eng_vk,
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.val_b),
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.key_b),
                    ws_->d_eng_val, ws_->d_eng_keys, n, kHidden, stream_);
            } else {
                const bool eng_reuse_act = (n > 16) && L.engram.val_mx.valid() && L.engram.key_mx.valid() &&
                                           (static_cast<size_t>((n + 15) & ~15) * kEngramDim <= ws_->mx_ws.act_fp8_bytes);
                if (eng_reuse_act) kernels::launch_mxfp8_quantize_act(ws_->d_eng_normed, ws_->mx_ws, n, kEngramDim, stream_);
                kernels::launch_mxfp8_linear(
                    ws_->d_eng_normed, L.engram.val_mx,
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.val_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.val_b),
                    ws_->d_eng_val, n, kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_, eng_reuse_act);
                // Stacked 4 key_projs: [4*3072, 1536] -> produces [n, 4*3072] in ONE single GEMV/GEMM!
                kernels::launch_mxfp8_linear(
                    ws_->d_eng_normed, L.engram.key_mx,
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.key_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.engram.key_b),
                    ws_->d_eng_keys, n, 4 * kHidden, kEngramDim, ws_->mx_ws, cublas_, stream_, eng_reuse_act);
            }
            kernels::launch_engram_gate_add(
                hc_in, ws_->d_eng_val, ws_->d_eng_keys,
                reinterpret_cast<const __nv_bfloat16*>(L.engram.pre_gamma),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_key_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.norm_query_w),
                reinterpret_cast<const __nv_bfloat16*>(L.engram.per_hc_scales),
                ws_->d_eng_mask, hc_out, n, kHidden, stream_);
            use_a = !use_a;
            hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
            hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;
            attn_ready = false;
            mark_add(prof_.engram_ms);
        }

        // 2b. Attention iHC pre-reduce + input_norm
        if (!attn_ready) {
            mark_start();
            kernels::launch_ihc_pre_norm(
                hc_in, L.hc_attn.fn, L.hc_attn.base, L.hc_attn.scale,
                reinterpret_cast<const __nv_bfloat16*>(L.input_norm),
                ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(L.hc_attn.fn_bf16), ws_->d_ihc_done);
            mark_add(prof_.ihc_ms);
        }

        // 2c. Gated MLA Attention (DSA 32H/TP or SWA 64H/TP)
        mark_start();
        const int H_loc = L.attn.heads_loc;
        const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim;
        const bool reuse_normed_attn = (n > 16) && L.attn.qkvl_mx.valid() && L.attn.is_dsa &&
                                       (static_cast<size_t>((n + 15) & ~15) * kHidden <= ws_->mx_ws.act_fp8_bytes);
        if (reuse_normed_attn) {
            kernels::launch_mxfp8_quantize_act(ws_->d_normed, ws_->mx_ws, n, kHidden, stream_);
        }
        kernels::launch_mxfp8_linear(
            ws_->d_normed, L.attn.qkvl_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.qkvl_w), nullptr,
            ws_->d_qkvl, n, qkvl_n, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_attn);
        if (L.attn.is_dsa) {
            const IndexerWeights& ix = L.attn.indexer;
            kernels::launch_mxfp8_linear(
                ws_->d_normed, ix.tok_k_mx, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_proj_w), nullptr,
                ws_->d_ix_ktok, n, kIdxHeadDim, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_attn);
        }
        kernels::launch_split_qkvl_norm_rope(
            ws_->d_qkvl,
            reinterpret_cast<const __nv_bfloat16*>(L.attn.q_a_norm_w),
            reinterpret_cast<const __nv_bfloat16*>(L.attn.kv_a_norm_w),
            L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
            ws_->d_q_c, ws_->d_c_kv_cur, ws_->d_k_pe_cur, ws_->d_gate,
            n, H_loc, prev_len, kRmsNormEps, stream_);
        kernels::launch_mxfp8_linear(
            ws_->d_q_c, L.attn.q_b_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.q_b_w), nullptr,
            ws_->d_q_b, n, H_loc * kQkHeadDim, kQLoraRank, ws_->mx_ws, cublas_, stream_);
        const char* ex_env_a     = std::getenv("HY41_EXACT_BF16");
        const char* swa_unab_env = std::getenv("HY41_SWA_UNABSORBED");
        const bool  ex_bf16_a    = (ex_env_a != nullptr && std::atoi(ex_env_a) != 0);
        const bool  use_swa_unab = (swa_unab_env == nullptr || std::atoi(swa_unab_env) != 0);
        const bool  do_swa_unab  = (cfg_.world_size == 1) && (!L.attn.is_dsa) && (n > 16) && !ex_bf16_a && use_swa_unab &&
                                   L.attn.w_uk_t_full_mx.valid() && L.attn.w_uv_full_mx.valid();
        if (do_swa_unab) {
            kernels::launch_rope_qb_inplace(ws_->d_q_b, d_inv_freq_swa_, n, H_loc, prev_len, stream_);
        } else {
            kernels::launch_mla_q_absorb_rope_mxfp8(
                ws_->d_q_b, L.attn.w_uk_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uk),
                L.attn.is_dsa ? d_inv_freq_dsa_ : d_inv_freq_swa_,
                ws_->d_q_abs, ws_->d_q_pe, n, H_loc, prev_len,
                cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_);
        }

        if (L.attn.is_dsa) {
            DsaLayerState& dsa = state_.dsa[dsa_cursor++];
            kernels::launch_kv_append(ws_->d_c_kv_cur, ws_->d_k_pe_cur, dsa.d_c_kv, dsa.d_k_pe, n, prev_len, 0, stream_);
            const int total = prev_len + n;

            // Compressed Indexer (4:1 gated key pooling)
            const IndexerWeights& ix = L.attn.indexer;
            kernels::launch_rms_norm(
                ws_->d_ix_ktok, reinterpret_cast<const __nv_bfloat16*>(ix.tok_k_norm_w),
                ws_->d_ix_ktok, n, kIdxHeadDim, kRmsNormEps, stream_);

            const int prev_gc = dsa.group_count;
            const int prev_tl = dsa.tail_len;
            const int base_pos = (prev_tl > 0) ? dsa.tail_base_pos : prev_len;
            const int tot_toks = prev_tl + n;
            if (prev_tl > 0) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ix_kfull, dsa.d_tail_keys, prev_tl * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            }
            HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->d_ix_kfull + prev_tl * kIdxHeadDim, ws_->d_ix_ktok, static_cast<size_t>(n) * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));

            if (record_rollback) {
                dsa.saved_len = prev_len;
                dsa.saved_grp_count = prev_gc;
                dsa.saved_tail_len = prev_tl;
                dsa.saved_tail_base = base_pos;
                dsa.prev_topk_k = dsa.last_topk_k;
                if (dsa.last_topk_k > 0) {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_prev_topk_row, dsa.d_last_topk_row, dsa.last_topk_k * 4, cudaMemcpyDeviceToDevice, stream_));
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_saved_tok_keys, ws_->d_ix_kfull, tot_toks * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            }

            const int n_new = tot_toks / kIdxCompressRatio;
            const int usable = n_new * kIdxCompressRatio;
            const int rem = tot_toks - usable;
            if (n_new > 0) {
                kernels::launch_index_pool_r4(
                    ws_->d_ix_kfull, ix.key_val_w, ix.key_gate_w, ix.intra_ape, ix.key_norm_w,
                    d_inv_freq_dsa_, dsa.d_grp_keys + static_cast<size_t>(prev_gc) * kIdxHeadDim,
                    n_new, base_pos, kRmsNormEps, stream_);
                dsa.group_count = prev_gc + n_new;
            }
            dsa.tail_len = rem;
            dsa.tail_base_pos = base_pos + usable;
            if (rem > 0) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_tail_keys, ws_->d_ix_kfull + usable * kIdxHeadDim, rem * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
            }

            const int32_t* sparse_ptr = nullptr;
            int out_topk = 0;
            if (total > kIdxCandidateTopK && dsa.group_count > 0) {
                const int hist_k = std::min(kIdxHistTopK, dsa.group_count);
                out_topk = (hist_k + 1) * kIdxCompressRatio;
                kernels::launch_mxfp8_linear(
                    ws_->d_q_c, ix.q_proj_mx, reinterpret_cast<const __nv_bfloat16*>(ix.q_proj_w), nullptr,
                    ws_->d_ix_q, n, kIdxNumHeads * kIdxHeadDim, kQLoraRank, ws_->mx_ws, cublas_, stream_);
                kernels::launch_indexer_q_rope(ws_->d_ix_q, d_inv_freq_dsa_, n, prev_len, stream_);
                kernels::launch_bf16_linear(
                    ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(ix.head_w_proj_w), nullptr,
                    ws_->d_ix_w, n, kIdxNumHeads, kHidden, cublas_, stream_);
                kernels::launch_indexer_score_topk_expand(
                    ws_->d_ix_q, ws_->d_ix_w, dsa.d_grp_keys,
                    ws_->d_ix_scores, ws_->d_ix_tok_ids, n, prev_len, dsa.group_count, hist_k, stream_);
                sparse_ptr = ws_->d_ix_tok_ids;
                dsa.last_topk_k = out_topk;
                HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_last_topk_row, ws_->d_ix_tok_ids + static_cast<size_t>(n - 1) * out_topk, out_topk * 4, cudaMemcpyDeviceToDevice, stream_));
                if (record_rollback) {
                    dsa.saved_topk_k = out_topk;
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_saved_topk_rows, ws_->d_ix_tok_ids, static_cast<size_t>(n) * out_topk * 4, cudaMemcpyDeviceToDevice, stream_));
                }
            } else {
                dsa.last_topk_k = 0;
                if (record_rollback) dsa.saved_topk_k = 0;
            }
            dsa.len = total;

            const char* fp8_env = std::getenv("HY41_MLA_FP8");
            const char* ex_env  = std::getenv("HY41_EXACT_BF16");
            const bool ex_bf16  = (ex_env != nullptr && std::atoi(ex_env) != 0);
            const bool use_mla_fp8 = (n > 16) && !ex_bf16 && (fp8_env == nullptr || std::atoi(fp8_env) != 0);
            if (use_mla_fp8) {
                kernels::launch_quant_kv_bf16_to_fp8(dsa.d_c_kv, dsa.d_k_pe, ws_->d_kv_f8, ws_->d_kv_sc, total, 0, 0, stream_);
                kernels::launch_absorbed_flash_mla_fp8(
                    ws_->d_q_abs, ws_->d_q_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                    sparse_ptr, ws_->d_out_lat,
                    n, H_loc, prev_len, total, out_topk, 0, kMlaSoftmaxScale, stream_);
            } else {
                kernels::launch_absorbed_flash_mla(
                    ws_->d_q_abs, ws_->d_q_pe, dsa.d_c_kv, dsa.d_k_pe,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                    sparse_ptr, ws_->d_out_lat, ws_->d_mla_split,
                    n, H_loc, prev_len, out_topk, 0, 0, kMlaSoftmaxScale, stream_);
            }
        } else {
            SwaLayerState& swa = state_.swa[swa_cursor++];
            kernels::launch_kv_append(ws_->d_c_kv_cur, ws_->d_k_pe_cur, swa.d_c_kv, swa.d_k_pe, n, prev_len, SwaLayerState::kRingCap, stream_);
            swa.len = prev_len + n;
            const char* fp8_env = std::getenv("HY41_MLA_FP8");
            const bool use_mla_fp8 = (n > 16) && !ex_bf16_a && (fp8_env == nullptr || std::atoi(fp8_env) != 0);
            if (do_swa_unab) {
                const int win_pre = std::min(prev_len, kSlidingWindow);
                const int kv_rows = win_pre + n;
                kernels::launch_gather_swa_ring_to_packed(
                    swa.d_c_kv, swa.d_k_pe, ws_->d_dp_swa_kv_win,
                    prev_len - win_pre, kv_rows, SwaLayerState::kRingCap, stream_);
                kernels::launch_unpack_swa_kv_split(
                    ws_->d_dp_swa_kv_win, ws_->d_dp_swa_ckv, ws_->d_dp_swa_kpe, kv_rows, stream_);
                kernels::launch_mxfp8_quantize_act(ws_->d_dp_swa_ckv, ws_->mx_ws, kv_rows, kKvLoraRank, stream_);
                kernels::launch_mxfp8_linear(
                    ws_->d_dp_swa_ckv, L.attn.w_uk_t_full_mx, nullptr, nullptr,
                    ws_->d_dp_swa_k_nope, kv_rows, H_loc * kQkNopeDim, kKvLoraRank, ws_->mx_ws, cublas_, stream_, true);
                kernels::launch_mxfp8_linear(
                    ws_->d_dp_swa_ckv, L.attn.w_uv_full_mx, nullptr, nullptr,
                    ws_->d_dp_swa_v, kv_rows, H_loc * kVHeadDim, kKvLoraRank, ws_->mx_ws, cublas_, stream_, true);
                kernels::launch_swa_unabsorbed_fa_bf16(
                    ws_->d_q_b, ws_->d_dp_swa_k_nope, ws_->d_dp_swa_kpe, ws_->d_dp_swa_v,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks), ws_->d_gate, ws_->d_attn_out,
                    n, H_loc, win_pre, kv_rows, kSlidingWindow, kMlaSoftmaxScale, stream_);
            } else if (use_mla_fp8) {
                const int win_pre = std::min(prev_len, kSlidingWindow);
                kernels::launch_quant_kv_bf16_to_fp8(
                    swa.d_c_kv, swa.d_k_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                    win_pre + n, prev_len - win_pre, SwaLayerState::kRingCap, stream_);
                kernels::launch_absorbed_flash_mla_fp8(
                    ws_->d_q_abs, ws_->d_q_pe, ws_->d_kv_f8, ws_->d_kv_sc,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                    nullptr, ws_->d_out_lat,
                    n, H_loc, win_pre, win_pre + n, 0, kSlidingWindow, kMlaSoftmaxScale, stream_);
            } else {
                kernels::launch_absorbed_flash_mla(
                    ws_->d_q_abs, ws_->d_q_pe, swa.d_c_kv, swa.d_k_pe,
                    reinterpret_cast<const __nv_bfloat16*>(L.attn.sinks),
                    nullptr, ws_->d_out_lat, ws_->d_mla_split,
                    n, H_loc, prev_len, 0, kSlidingWindow, SwaLayerState::kRingCap, kMlaSoftmaxScale, stream_);
            }
        }

        if (!do_swa_unab) {
            kernels::launch_mla_v_unembed_gate_mxfp8(
                ws_->d_out_lat, L.attn.w_uv_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.w_uv), ws_->d_gate,
                ws_->d_attn_out, n, H_loc, cublas_, ws_->d_mla_tmp1, ws_->d_mla_tmp2, stream_);
        }
        kernels::launch_mxfp8_linear(
            ws_->d_attn_out, L.attn.o_proj_mx, reinterpret_cast<const __nv_bfloat16*>(L.attn.o_proj_w), nullptr,
            ws_->d_branch_local, n, kHidden, H_loc * kVHeadDim, ws_->mx_ws, cublas_, stream_);
        mark_add(prof_.attn_ms);

        // ALLREDUCE #1 + post_proj_norm
        mark_start();
        comm_.allreduce_post_norm_bf16(
            ws_->d_branch_local, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(L.attn.post_proj_norm),
            ws_->d_branch, n, kHidden, kRmsNormEps, stream_);
        mark_add(prof_.comm_ms);

        // 2d. Fused Super-iHC: Attn post-expand -> MLP pre-reduce -> post_attn_norm
        mark_start();
        kernels::launch_super_ihc_post_pre_norm(
            hc_in, ws_->d_branch, ws_->d_post_gates,
            L.hc_mlp.fn, L.hc_mlp.base, L.hc_mlp.scale,
            reinterpret_cast<const __nv_bfloat16*>(L.post_attn_norm),
            hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
            n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
            reinterpret_cast<const __nv_bfloat16*>(L.hc_mlp.fn_bf16), ws_->d_ihc_done);
        use_a = !use_a;
        hc_in  = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        hc_out = use_a ? ws_->d_hc_b : ws_->d_hc_a;
        mark_add(prof_.ihc_ms);

        // 2e. FFN (Dense L0 or NVFP4 LatentMoE L1..41)
        mark_start();
        if (!L.is_moe) {
            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.dense.gu_mx, reinterpret_cast<const __nv_bfloat16*>(L.dense.gu_w), nullptr,
                ws_->d_dense_gu, n, 2 * L.dense.inter_loc, kHidden, ws_->mx_ws, cublas_, stream_);
            kernels::launch_swiglu_fused(ws_->d_dense_gu, ws_->d_dense_mid, n, L.dense.inter_loc, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_dense_mid, L.dense.dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.dense.dn_w), nullptr,
                ws_->d_branch_local, n, kHidden, L.dense.inter_loc, ws_->mx_ws, cublas_, stream_);
            mark_add(prof_.moe_ms);

            mark_start();
            comm_.allreduce_post_norm_bf16(
                ws_->d_branch_local, nullptr,
                reinterpret_cast<const __nv_bfloat16*>(L.dense.post_fc2_norm),
                ws_->d_branch, n, kHidden, kRmsNormEps, stream_);
            mark_add(prof_.comm_ms);
        } else {
            // Quantize d_normed ONCE for router + lat_dn + sh_gu when M > 16!
            const bool reuse_normed_moe = (n > 16) && L.moe.router_mx.valid() && L.moe.lat_dn_mx.valid() && L.moe.sh_gu_mx.valid() &&
                                          (static_cast<size_t>((n + 15) & ~15) * kHidden <= ws_->mx_ws.act_fp8_bytes);
            if (reuse_normed_moe) {
                kernels::launch_mxfp8_quantize_act(ws_->d_normed, ws_->mx_ws, n, kHidden, stream_);
            }
            if (L.moe.router_mx.valid()) {
                kernels::launch_mxfp8_linear_f32_out(
                    ws_->d_normed, L.moe.router_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.router_w),
                    ws_->d_router_logits, n, kNumRoutedExperts, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);
                kernels::launch_moe_router_topk16_from_logits(
                    ws_->d_router_logits, L.moe.router_bias, ws_->d_route_ids, ws_->d_route_w,
                    n, kRoutedScale, stream_);
            } else {
                kernels::launch_moe_router_topk16(
                    ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(L.moe.router_w),
                    L.moe.router_bias, ws_->d_route_ids, ws_->d_route_w,
                    n, kRoutedScale, cublas_, ws_->d_router_logits, stream_);
            }
            // Shared expert gate+up (reuses quantized d_normed BEFORE MoE overwrites act buffer!)
            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.moe.sh_gu_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.sh_gu_w), nullptr,
                ws_->d_sh_gu, n, 2 * L.moe.inter_loc, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);
            // Latent down (also reuses quantized d_normed!) -> NVFP4 routed experts -> Latent up
            kernels::launch_mxfp8_linear(
                ws_->d_normed, L.moe.lat_dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_dn_w), nullptr,
                ws_->d_latent_in, n, kLatentDim, kHidden, ws_->mx_ws, cublas_, stream_, reuse_normed_moe);
            kernels::launch_nvfp4_latent_moe(
                ws_->d_latent_in, ws_->d_route_ids, ws_->d_route_w,
                L.moe.exp_gu_w, L.moe.exp_gu_s, L.moe.exp_g_s2, L.moe.exp_u_s2,
                L.moe.exp_dn_w, L.moe.exp_dn_s, L.moe.exp_dn_s2,
                ws_->d_latent_out, ws_->moe_sc, n, L.moe.inter_loc, kSwigluLimit, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_latent_out, L.moe.lat_up_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.lat_up_w), nullptr,
                ws_->d_branch_local, n, kHidden, kLatentDim, ws_->mx_ws, cublas_, stream_);
            // Shared expert SwiGLU + down
            kernels::launch_swiglu_fused(ws_->d_sh_gu, ws_->d_sh_mid, n, L.moe.inter_loc, stream_);
            kernels::launch_mxfp8_linear(
                ws_->d_sh_mid, L.moe.sh_dn_mx, reinterpret_cast<const __nv_bfloat16*>(L.moe.sh_dn_w), nullptr,
                ws_->d_sh_out, n, kHidden, L.moe.inter_loc, ws_->mx_ws, cublas_, stream_);
            mark_add(prof_.moe_ms);

            // FUSED ALLREDUCE #2 (routed_out_partial + shared_out_partial) + combine_output_norm!
            mark_start();
            comm_.allreduce_post_norm_bf16(
                ws_->d_branch_local, ws_->d_sh_out,
                reinterpret_cast<const __nv_bfloat16*>(L.moe.combine_norm),
                ws_->d_branch, n, kHidden, kRmsNormEps, stream_);
            mark_add(prof_.comm_ms);
        }

        // 2f. Post-FFN Super-iHC fused into next layer's attention pre-reduce (or hc_head on L41!)
        mark_start();
        const bool next_has_eng = (i + 1 < kNumLayers) && has_engram &&
                                  (engram_index_of_layer(i + 1) >= 0) &&
                                  (ws_->eng_owner[engram_index_of_layer(i + 1)] != -2);
        if (i + 1 < kNumLayers && !next_has_eng) {
            const LayerWeights& NL = weights_.layers[i + 1];
            kernels::launch_super_ihc_post_pre_norm(
                hc_in, ws_->d_branch, ws_->d_post_gates,
                NL.hc_attn.fn, NL.hc_attn.base, NL.hc_attn.scale,
                reinterpret_cast<const __nv_bfloat16*>(NL.input_norm),
                hc_out, ws_->d_normed, ws_->d_post_gates, ws_->d_ihc_scratch,
                n, kHidden, 8, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(NL.hc_attn.fn_bf16), ws_->d_ihc_done);
            use_a = !use_a;
            attn_ready = true;
        } else if (i + 1 == kNumLayers) {
            kernels::launch_super_ihc_post_pre_norm(
                hc_in, ws_->d_branch, ws_->d_post_gates,
                weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
                reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
                hc_out, ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
                n, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
                reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
            use_a = !use_a;
            head_ready = true;
        } else {
            kernels::launch_ihc_post(hc_in, ws_->d_branch, ws_->d_post_gates, hc_out, n, kHidden, stream_);
            use_a = !use_a;
            attn_ready = false;
        }
        mark_add(prof_.ihc_ms);
    }

    if (!head_ready) {
        __nv_bfloat16* hc_final = use_a ? ws_->d_hc_a : ws_->d_hc_b;
        kernels::launch_ihc_pre_norm(
            hc_final, weights_.hc_head.fn, weights_.hc_head.base, weights_.hc_head.scale,
            reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w),
            ws_->d_post_norm_hidden, nullptr, ws_->d_ihc_scratch,
            n, kHidden, 4, kRmsNormEps, kHcEps, kHcMagnitude, kRmsNormEps, stream_,
            reinterpret_cast<const __nv_bfloat16*>(weights_.hc_head.fn_bf16), ws_->d_ihc_done);
    }

    // Save last token's post-norm hidden for DFly2.1 anchor!
    HY41_CUDA_CHECK(cudaMemcpyAsync(
        d_last_post_norm_, ws_->d_post_norm_hidden + static_cast<size_t>(n - 1) * kHidden,
        kHidden * 2, cudaMemcpyDeviceToDevice, stream_));

    // 3. Vocab-sharded LM Head (only trailing `logit_rows`)
    if (logit_rows > 0) {
        mark_start();
        const int first = n - logit_rows;
        const __nv_bfloat16* h_tail = ws_->d_post_norm_hidden + static_cast<size_t>(first) * kHidden;

        if (!need_full_logits && weights_.cert_lm_head.valid() && logit_rows <= 16) {
            kernels::launch_cert_i8_lm_head_argmax(
                h_tail, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                weights_.cert_lm_head, ws_->d_logits_loc, ws_->d_argmax_loc,
                ws_->cert_sc, logit_rows, weights_.vocab_loc(), weights_.vocab_off(), stream_);
            const size_t pbytes = static_cast<size_t>(logit_rows) * sizeof(kernels::ArgmaxPair);
            if (cfg_.world_size > 1) {
                comm_.ring_allgather_raw(ws_->d_argmax_loc, ws_->d_argmax_all, pbytes, stream_);
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_all, pbytes * cfg_.world_size, cudaMemcpyDeviceToHost, stream_));
            } else {
                HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_loc, pbytes, cudaMemcpyDeviceToHost, stream_));
            }
        } else {
            kernels::launch_bf16_linear_f32_out(
                h_tail, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                ws_->d_logits_loc, logit_rows, weights_.vocab_loc(), kHidden, cublas_, stream_);

            if (need_full_logits) {
                if (cfg_.world_size > 1) {
                    for (int r = 0; r < logit_rows; ++r) {
                        comm_.ring_allgather_raw(
                            ws_->d_logits_loc + static_cast<size_t>(r) * weights_.vocab_loc(),
                            ws_->d_logits_all + static_cast<size_t>(r) * kVocab,
                            static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
                    }
                }
                const float* src = (cfg_.world_size > 1) ? ws_->d_logits_all : ws_->d_logits_loc;
                if (h_full_logits_out && cfg_.rank == 0) {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        h_full_logits_out, src, static_cast<size_t>(logit_rows) * kVocab * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_));
                }
            }
            if (h_greedy_out || !need_full_logits) {
                kernels::launch_local_argmax_f32(
                    ws_->d_logits_loc, ws_->d_argmax_loc, logit_rows,
                    weights_.vocab_loc(), weights_.vocab_off(), stream_);
                const size_t pbytes = static_cast<size_t>(logit_rows) * sizeof(kernels::ArgmaxPair);
                if (cfg_.world_size > 1) {
                    comm_.ring_allgather_raw(ws_->d_argmax_loc, ws_->d_argmax_all, pbytes, stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_all, pbytes * cfg_.world_size, cudaMemcpyDeviceToHost, stream_));
                } else {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(ws_->h_argmax_all, ws_->d_argmax_loc, pbytes, cudaMemcpyDeviceToHost, stream_));
                }
            }
        }
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_greedy_out && cfg_.rank == 0) {
            for (int r = 0; r < logit_rows; ++r) {
                float bv = -INFINITY;
                int32_t bi = 0;
                for (int rk = 0; rk < cfg_.world_size; ++rk) {
                    const auto& p = ws_->h_argmax_all[rk * logit_rows + r];
                    if (p.val > bv || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
                }
                h_greedy_out[r] = bi;
            }
        }
        mark_add(prof_.lm_ms);
    } else {
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // 4. Commit logical lengths & Engram tail
    state_.seq_len = prev_len + n;
    for (int t = 0; t < n; ++t) state_.token_history.push_back(tokens[t]);
    if (has_engram) state_.engram_tail = last_engram_span_.tail_after(n);
    if (do_prof) prof_.steps++;
    return true;
}

bool Hy41Engine::forward_tokens(
    const int32_t* tokens, int n, int logit_rows,
    float* out_logits_f32_host, bool record_rollback, int32_t* out_greedy_toks,
    bool gather_all_hidden)
{
    const bool need_full = (out_logits_f32_host != nullptr);
    const bool allow_graph = cfg_.enable_graphs && !cfg_.profile_layers;
    if (cfg_.world_size > 1 && cfg_.rank == 0) {
        if (!comm_.send_step(kOpForward)) return false;
        ForwardHeader fh{n, logit_rows, static_cast<uint8_t>(record_rollback), static_cast<uint8_t>(need_full), static_cast<uint8_t>(allow_graph), static_cast<uint8_t>(gather_all_hidden)};
        if (!comm_.bcast_step(&fh, sizeof(fh))) return false;
        if (!comm_.bcast_step(const_cast<int32_t*>(tokens), static_cast<size_t>(n) * 4)) return false;
    }
    return execute_forward_impl(tokens, n, logit_rows, record_rollback, need_full, out_logits_f32_host, out_greedy_toks, allow_graph, gather_all_hidden);
}

bool Hy41Engine::rollback_verify(int retained, int verify_n) {
    if (cfg_.world_size > 1 && cfg_.rank == 0) {
        if (!comm_.send_step(kOpRollback)) return false;
        RollbackHeader rh{retained, verify_n};
        if (!comm_.bcast_step(&rh, sizeof(rh))) return false;
    }
    if (retained < 1 || retained > verify_n) return false;
    const int base_len = state_.seq_len - verify_n;
    const int new_len  = base_len + retained;

    // Copy the exact accepted token's post-norm hidden into d_last_post_norm_ for the NEXT DFly2.1 step!
    HY41_CUDA_CHECK(cudaMemcpyAsync(
        d_last_post_norm_, ws_->d_post_norm_hidden + static_cast<size_t>(retained - 1) * kHidden,
        kHidden * 2, cudaMemcpyDeviceToDevice, stream_));

    if (retained == verify_n) {
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return true;
    }

    state_.seq_len = new_len;
    state_.token_history.resize(new_len);
    for (auto& s : state_.swa) s.len = new_len;

    // O(1) DSA Indexer rollback (recomputes at most 1..2 groups from saved_tok_keys!)
    int dsa_idx = 0;
    for (int i = 0; i < kNumLayers; ++i) {
        if (!is_dsa_layer(i)) continue;
        DsaLayerState& dsa = state_.dsa[dsa_idx++];
        const IndexerWeights& ix = weights_.layers[i].attn.indexer;
        dsa.len = new_len;
        const int tot_kept = dsa.saved_tail_len + retained;
        const int n_new = tot_kept / kIdxCompressRatio;
        const int usable = n_new * kIdxCompressRatio;
        const int rem = tot_kept - usable;
        if (n_new > 0) {
            kernels::launch_index_pool_r4(
                dsa.d_saved_tok_keys, ix.key_val_w, ix.key_gate_w, ix.intra_ape, ix.key_norm_w,
                d_inv_freq_dsa_, dsa.d_grp_keys + static_cast<size_t>(dsa.saved_grp_count) * kIdxHeadDim,
                n_new, dsa.saved_tail_base, kRmsNormEps, stream_);
        }
        dsa.group_count = dsa.saved_grp_count + n_new;
        dsa.tail_len = rem;
        dsa.tail_base_pos = dsa.saved_tail_base + usable;
        if (rem > 0) {
            HY41_CUDA_CHECK(cudaMemcpyAsync(
                dsa.d_tail_keys, dsa.d_saved_tok_keys + usable * kIdxHeadDim,
                rem * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_));
        }
        if (dsa.saved_topk_k > 0) {
            dsa.last_topk_k = dsa.saved_topk_k;
            HY41_CUDA_CHECK(cudaMemcpyAsync(
                dsa.d_last_topk_row, dsa.d_saved_topk_rows + static_cast<size_t>(retained - 1) * dsa.saved_topk_k,
                dsa.saved_topk_k * 4, cudaMemcpyDeviceToDevice, stream_));
        } else {
            dsa.last_topk_k = dsa.prev_topk_k;
            if (dsa.prev_topk_k > 0) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dsa.d_last_topk_row, dsa.d_prev_topk_row, dsa.prev_topk_k * 4, cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }

    if (engram_.active()) state_.engram_tail = last_engram_span_.tail_after(retained);
    HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return true;
}

bool Hy41Engine::sample_token_from_logits(
    const float* logits, int vocab, const SamplingParams& params, uint64_t& rng_state,
    int32_t& out_tok, float* out_probs)
{
    if (params.temperature <= 1e-6f) {
        out_tok = static_cast<int32_t>(std::max_element(logits, logits + vocab) - logits);
        return true;
    }
    std::vector<float> own(out_probs ? 0 : vocab);
    float* probs = out_probs ? out_probs : own.data();
    sampling_probs(logits, vocab, params.temperature, params.top_k, params.top_p, probs);
    out_tok = draw_token(probs, vocab, rng_state);
    return true;
}

bool Hy41Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_ids,
    StepTiming* timing,
    std::function<bool(int32_t)> on_token)
{
    out_ids.clear();
    if (prompt_ids.empty() || prompt_ids.size() > static_cast<size_t>(cfg_.max_seq_len)) return false; // the KV cache ends there
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Automatic prefix cache reuse!
    if (cfg_.chat_cache_mb > 0 && !switch_chat(prompt_ids)) return false;
    last_prompt_len_ = static_cast<int>(prompt_ids.size());
    int matched = prefix_match_len(prompt_ids);
    if (matched > 0) {
        if (matched < state_.seq_len) {
            if (cfg_.world_size > 1 && cfg_.rank == 0) {
                if (!comm_.send_step(kOpTruncate)) return false;
                if (!comm_.bcast_step(&matched, sizeof(matched))) return false;
            }
            truncate_sequence_to(matched);
        }
    } else {
        if (cfg_.world_size > 1 && cfg_.rank == 0 && !comm_.send_step(kOpReset)) return false;
        reset_sequence();
    }

    const int n_total = static_cast<int>(prompt_ids.size());
    const int n_prefill = n_total - matched;
    const bool greedy = (params.temperature <= 1e-6f);
    const bool has_mask = static_cast<bool>(params.logit_mask_fn);
    const bool has_pen = params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f;
    const bool need_logits = !greedy || has_mask || has_pen;
    uint64_t rng = params.seed;

    // Under a logit mask the drafter stays on too: drafts are proposed as usual and each verified row is masked before it is judged
    const char* mask_env = std::getenv("HY41_SCHEMA_DRAFT");
    const bool use_dfly = params.use_dfly2 && has_dfly2() && cfg_.dfly_draft_k > 0 &&
                          (!has_mask || mask_env == nullptr || std::atoi(mask_env) != 0);
    const char* sam_env = std::getenv("HY41_SAM");
    const bool use_sam  = use_dfly && greedy && (sam_env == nullptr || std::atoi(sam_env) != 0);

    const int logits_rows = !need_logits ? 0 : (!use_dfly ? 1 : ((use_sam && cfg_.world_size > 1) ? 16 : kDflyBlockSize));
    std::vector<float> logits_host(static_cast<size_t>(logits_rows) * kVocab);
    std::vector<uint64_t> allowed_bitset;
    if (has_mask) allowed_bitset.resize((kVocab + 63) / 64, 0ULL);

    auto apply_logit_mask = [&](float* logits) {
        if (!has_mask || cfg_.rank != 0) return;
        std::fill(allowed_bitset.begin(), allowed_bitset.end(), 0ULL);
        params.logit_mask_fn(out_ids, allowed_bitset);
        const size_t n_words = allowed_bitset.size();
        const size_t full_words = static_cast<size_t>(kVocab) >> 6;
        bool any_allowed = false;
        for (size_t w = 0; w < std::min(n_words, full_words); ++w) {
            if (allowed_bitset[w] != 0ULL) { any_allowed = true; break; }
        }
        if (!any_allowed && n_words > full_words && (kVocab & 63) != 0) {
            const uint64_t tail_mask = (1ULL << (kVocab & 63)) - 1ULL;
            if ((allowed_bitset[full_words] & tail_mask) != 0ULL) any_allowed = true;
        }
        if (!any_allowed) return; // Always keep at least 1 valid token
        for (int v = 0; v < kVocab; ++v) {
            const size_t w = static_cast<size_t>(v) >> 6;
            const bool ok = (w < n_words) && (((allowed_bitset[w] >> (v & 63)) & 1ULL) != 0ULL);
            if (!ok) logits[v] = -1e30f;
        }
    };
    TokenPenalties penalties(params.repetition_penalty, params.presence_penalty, params.frequency_penalty, prompt_ids);
    int32_t next_tok = 0;

    // 2. Chunked Prefill
    const auto t_pf0 = std::chrono::steady_clock::now();
    for (int off = matched; off < n_total; off += cfg_.prefill_chunk) {
        int cur = std::min(cfg_.prefill_chunk, n_total - off);
        bool is_last = (off + cur == n_total);
        int lrows = is_last ? 1 : 0;
        if (!forward_tokens(prompt_ids.data() + off, cur, lrows,
                            (is_last && need_logits) ? logits_host.data() : nullptr,
                            false,
                            (is_last && !need_logits) ? &next_tok : nullptr)) {
            return false;
        }
    }
    if (need_logits) {
        if (has_pen) penalties.apply(logits_host.data(), kVocab);
        if (has_mask) apply_logit_mask(logits_host.data());
        sample_token_from_logits(logits_host.data(), kVocab, params, rng, next_tok);
        if (has_pen) penalties.note(next_tok);
    }
    const auto t_pf1 = std::chrono::steady_clock::now();

    auto is_stop = [&](int32_t tok) {
        if (tok == kEosTokId) return true;
        for (int32_t s : params.stop_tokens) if (s == tok) return true;
        return false;
    };

    out_ids.push_back(next_tok);
    bool keep_going = (!on_token || on_token(next_tok)) && !is_stop(next_tok);

    // 3. Decode loop (Adaptive DFly2.1 Speculative + Long-Match SAM OR Pure AR!)
    const auto t_dec0 = std::chrono::steady_clock::now();
    FastSuffixDrafter sam;
    int sam_min_match = 10; // High-precision threshold so neural DFly2.1 handles edits & SAM handles long verbatim echoes!
    int cur_draft_k   = std::min(cfg_.dfly_draft_k, 4);
    int full_acc_streak = 0;
    int dfly_steps = 0, dfly_acc = 0, dfly_drafted = 0;
    std::vector<int32_t> draft_toks;
    std::vector<float> draft_probs;
    std::vector<float> p_tgt;
    if (use_dfly && !greedy) {
        draft_probs.reserve(static_cast<size_t>(kDflyMaxDraft) * kVocab);
        p_tgt.resize(kVocab);
    }

    while (keep_going && static_cast<int>(out_ids.size()) < params.max_tokens && state_.seq_len + 16 < cfg_.max_seq_len) {
        if (!use_dfly) {
            // Pure single-stream AR decode (M = 1)
            int32_t cur_tok = next_tok;
            if (!forward_tokens(&cur_tok, 1, 1, need_logits ? logits_host.data() : nullptr, false, !need_logits ? &next_tok : nullptr)) {
                return false;
            }
            if (need_logits) {
                if (has_pen) penalties.apply(logits_host.data(), kVocab);
                if (has_mask) apply_logit_mask(logits_host.data());
                sample_token_from_logits(logits_host.data(), kVocab, params, rng, next_tok);
                if (has_pen) penalties.note(next_tok);
            }
            out_ids.push_back(next_tok);
            if ((on_token && !on_token(next_tok)) || is_stop(next_tok)) break;
        } else {
            // 1. Try Zero-Cost Skeleton-SAM on long verbatim copies (>= 10 matching tokens, K <= 15 in <1 us, 0-ULP!)
            draft_toks.clear();
            draft_probs.clear();
            bool used_sam = false;
            const int rem_toks = params.max_tokens - static_cast<int>(out_ids.size());
            if (use_sam && rem_toks >= 5) {
                sam.sync(state_.token_history);
                const int sam_k = std::min((cfg_.world_size == 1) ? 7 : 15, rem_toks);
                if (sam.propose(state_.token_history, next_tok, sam_min_match, sam_k, draft_toks) >= 5) {
                    used_sam = true;
                }
            }

            // 2. Adaptive Ultra-Fast INT4-g32 + CUDA-Graphed DFly2.1 (auto-scales K in [3..dfly_draft_k]!)
            if (!used_sam) {
                const int K = std::min(cur_draft_k, std::min(kDflyMaxDraft, rem_toks));
                if (K <= 0) break;
                if (cfg_.world_size > 1 && cfg_.rank == 0) {
                    if (!comm_.send_step(kOpDfly)) return false;
                    DflyHeader dh{next_tok, K, -1, params.temperature, params.top_p, cfg_.dfly_conf_stop,
                                  static_cast<uint8_t>(cfg_.dfly_fuse012 ? 1 : 0), {0, 0, 0}, rng};
                    if (!comm_.bcast_step(&dh, sizeof(dh))) return false;
                }
                if (!dfly2_propose(next_tok, d_last_post_norm_, K, params.temperature, params.top_p, rng, draft_toks, greedy ? nullptr : &draft_probs)) {
                    return false;
                }
            }
            const int actual_k = static_cast<int>(draft_toks.size());
            std::vector<int32_t> verify_ids(1 + actual_k);
            verify_ids[0] = next_tok;
            for (int j = 0; j < actual_k; ++j) verify_ids[1 + j] = draft_toks[j];

            // Target verifies [anchor, d_1, ..., d_K] in ONE parallel forward!
            std::vector<int32_t> tgt_greedy(1 + actual_k, 0);
            if (!forward_tokens(verify_ids.data(), 1 + actual_k, 1 + actual_k,
                                need_logits ? logits_host.data() : nullptr,
                                true,
                                need_logits ? nullptr : tgt_greedy.data())) {
                return false;
            }

            // Lossless verification (exact 0-ULP greedy OR exact rejection sampling!)
            int accepted = 0;
            int32_t bonus_tok = 0;
            if (!need_logits) {
                while (accepted < actual_k && tgt_greedy[accepted] == draft_toks[accepted]) {
                    ++accepted;
                }
                bonus_tok = tgt_greedy[accepted];
            } else {
                // Accept / redraw against the distribution plain sampling uses (hy41_sampling.h).
                // Row j is penalized and masked for the text up to d_j, so only once d_1..d_j stand: neither ever counts a refused draft.
                for (;; ++accepted) {
                    float* row = logits_host.data() + static_cast<size_t>(accepted) * kVocab;
                    if (has_pen) penalties.apply(row, kVocab);
                    if (has_mask) apply_logit_mask(row);
                    if (greedy || accepted == actual_k) {
                        sample_token_from_logits(row, kVocab, params, rng, bonus_tok);
                        if (accepted == actual_k || bonus_tok != draft_toks[accepted]) break;
                    } else {
                        sampling_probs(row, kVocab, params.temperature, params.top_k, params.top_p, p_tgt.data());
                        if (!accept_draft(p_tgt.data(), draft_probs.data() + static_cast<size_t>(accepted) * kVocab, kVocab,
                                          draft_toks[accepted], rng, bonus_tok)) break;
                    }
                    if (has_pen) penalties.note(draft_toks[accepted]);
                    if (has_mask) out_ids.push_back(draft_toks[accepted]);
                }
                if (has_pen) penalties.note(bonus_tok);
                if (has_mask) out_ids.resize(out_ids.size() - accepted); // emitted below
            }

            if (used_sam) {
                if (accepted < 4) sam_min_match = std::min(14, sam_min_match + 2);
                else if (accepted >= 8) sam_min_match = 10;
            } else {
                const int max_k_cfg = std::min(cfg_.dfly_draft_k, kDflyMaxDraft);
                const int base_k    = std::min(max_k_cfg, 4);
                if (accepted == actual_k && actual_k >= cur_draft_k) {
                    if (++full_acc_streak >= 2 && cur_draft_k < max_k_cfg) {
                        cur_draft_k = max_k_cfg; // Jump straight 4 -> 7 (only 2 CUDA graphs total!)
                    }
                } else {
                    full_acc_streak = 0;
                    if (cur_draft_k > base_k && accepted <= 2) {
                        cur_draft_k = base_k;
                    }
                }
            }

            // Roll back KV / Indexer / Engram tail to `1 + accepted` retained tokens!
            if (!rollback_verify(1 + accepted, 1 + actual_k)) return false;

            ++dfly_steps;
            dfly_acc += accepted;
            dfly_drafted += actual_k;

            // Emit accepted draft tokens + bonus token
            for (int j = 0; j < accepted; ++j) {
                out_ids.push_back(draft_toks[j]);
                if ((on_token && !on_token(draft_toks[j])) || is_stop(draft_toks[j]) || static_cast<int>(out_ids.size()) >= params.max_tokens) {
                    keep_going = false;
                    break;
                }
            }
            if (keep_going && static_cast<int>(out_ids.size()) < params.max_tokens) {
                next_tok = bonus_tok;
                out_ids.push_back(bonus_tok);
                if ((on_token && !on_token(bonus_tok)) || is_stop(bonus_tok)) keep_going = false;
            }
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->prompt_tokens    = n_total;
        timing->cached_tokens    = matched;
        timing->generated_tokens = static_cast<int>(out_ids.size());
        timing->prefill_ms       = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        timing->ttft_ms          = std::chrono::duration<double, std::milli>(t_pf1 - t_start).count();
        timing->decode_ms        = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        timing->dfly_steps       = dfly_steps;
        timing->dfly_accepted    = dfly_acc;
        timing->dfly_drafted     = dfly_drafted;
        timing->avg_accept_len   = (dfly_steps > 0) ? (static_cast<double>(dfly_acc + dfly_steps) / dfly_steps) : 1.0;
        timing->prefill_tps      = (n_prefill > 0 && timing->prefill_ms > 0.0) ? (n_prefill * 1000.0 / timing->prefill_ms) : 0.0;
        int dec_toks             = std::max(0, timing->generated_tokens - 1);
        timing->decode_tps       = (dec_toks > 0 && timing->decode_ms > 0.0) ? (dec_toks * 1000.0 / timing->decode_ms) : 0.0;
    }
    return true;
}

bool Hy41Engine::compute_prompt_nll(const std::vector<int32_t>& tokens, double& out_nll, bool step_by_step_m1) {
    out_nll = 0.0;
    const int n = static_cast<int>(tokens.size());
    if (n < 2 || n > cfg_.prefill_chunk) return false;

    if (cfg_.world_size > 1 && cfg_.rank == 0 && !comm_.send_step(kOpReset)) return false;
    reset_sequence();

    auto row_nll = [](const float* lg, int32_t tgt) -> double {
        double mx = lg[0];
        for (int v = 1; v < kVocab; ++v) if (lg[v] > mx) mx = lg[v];
        double sum = 0.0;
        for (int v = 0; v < kVocab; ++v) sum += std::exp(static_cast<double>(lg[v]) - mx);
        return (mx + std::log(sum)) - static_cast<double>(lg[tgt]);
    };

    double tot_nll = 0.0;
    if (step_by_step_m1) {
        std::vector<float> lg(kVocab);
        for (int t = 0; t < n - 1; ++t) {
            if (!forward_tokens(&tokens[t], 1, 1, lg.data(), false, nullptr)) return false;
            tot_nll += row_nll(lg.data(), tokens[t + 1]);
        }
        out_nll = tot_nll / static_cast<double>(n - 1);
        return true;
    }

    // Single-pass prefill forward leaves all [n, 3072] in ws_->d_post_norm_hidden on all ranks!
    if (!forward_tokens(tokens.data(), n, 0, nullptr, false, nullptr, true)) return false;

    std::vector<float> chunk_lg(16ULL * kVocab);
    for (int off = 0; off < n - 1; off += 16) {
        int cnt = std::min(16, (n - 1) - off);
        if (cfg_.world_size > 1 && cfg_.rank == 0) {
            if (!comm_.send_step(kOpNllScore)) return false;
            NllScoreHeader nh{off, cnt};
            if (!comm_.bcast_step(&nh, sizeof(nh))) return false;
        }
        const __nv_bfloat16* h_sub = ws_->d_post_norm_hidden + static_cast<size_t>(off) * kHidden;
        kernels::launch_bf16_linear_f32_out(
            h_sub, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
            ws_->d_logits_loc, cnt, weights_.vocab_loc(), kHidden, cublas_, stream_);
        if (cfg_.world_size > 1) {
            for (int r = 0; r < cnt; ++r) {
                comm_.ring_allgather_raw(
                    ws_->d_logits_loc + static_cast<size_t>(r) * weights_.vocab_loc(),
                    ws_->d_logits_all + static_cast<size_t>(r) * kVocab,
                    static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
            }
        }
        const float* src = (cfg_.world_size > 1) ? ws_->d_logits_all : ws_->d_logits_loc;
        HY41_CUDA_CHECK(cudaMemcpyAsync(chunk_lg.data(), src, static_cast<size_t>(cnt) * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int r = 0; r < cnt; ++r) {
            tot_nll += row_nll(chunk_lg.data() + static_cast<size_t>(r) * kVocab, tokens[off + r + 1]);
        }
    }
    out_nll = tot_nll / static_cast<double>(n - 1);
    return true;
}

int Hy41Engine::run_worker_loop() {
    std::vector<int32_t> tok_buf(ws_->max_m);
    std::vector<int32_t> dummy_draft;
    for (;;) {
        uint32_t op = 0;
        if (!comm_.recv_op(&op) || op == kOpShutdown) { comm_.expect_close(); return 0; }
        if (op == kOpReset) {
            reset_sequence();
        } else if (op == kOpTruncate) {
            int keep = 0;
            if (!comm_.bcast_step(&keep, sizeof(keep))) return 1;
            truncate_sequence_to(keep);
        } else if (op == kOpChat) {
            ChatHeader ch{};
            if (!comm_.bcast_step(&ch, sizeof(ch))) return 1;
            if (!run_chat_step(ch.op, ch.arg)) return 1;
        } else if (op == kOpForward) {
            ForwardHeader fh{};
            if (!comm_.bcast_step(&fh, sizeof(fh))) return 1;
            if (fh.n > static_cast<int>(tok_buf.size())) tok_buf.resize(fh.n);
            if (!comm_.bcast_step(tok_buf.data(), static_cast<size_t>(fh.n) * 4)) return 1;
            if (!execute_forward_impl(tok_buf.data(), fh.n, fh.logit_rows, fh.record_rollback != 0, fh.need_full_logits != 0, nullptr, nullptr, fh.allow_graph != 0, fh.gather_all_hidden != 0))
                return 1;
        } else if (op == kOpRollback) {
            RollbackHeader rh{};
            if (!comm_.bcast_step(&rh, sizeof(rh))) return 1;
            if (!rollback_verify(rh.retained, rh.verify_n)) return 1;
        } else if (op == kOpDfly) {
            DflyHeader dh{};
            if (!comm_.bcast_step(&dh, sizeof(dh))) return 1;
            cfg_.dfly_conf_stop = dh.conf_stop;
            cfg_.dfly_fuse012   = (dh.fuse012 != 0);
            uint64_t rng = dh.rng_state;
            if (!dfly2_propose(dh.anchor_tok, d_last_post_norm_, dh.draft_k, dh.temperature, dh.top_p, rng, dummy_draft, nullptr))
                return 1;
        } else if (op == kOpNllScore) {
            NllScoreHeader nh{};
            if (!comm_.bcast_step(&nh, sizeof(nh))) return 1;
            const __nv_bfloat16* h_sub = ws_->d_post_norm_hidden + static_cast<size_t>(nh.row_off) * kHidden;
            kernels::launch_bf16_linear_f32_out(
                h_sub, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                ws_->d_logits_loc, nh.row_cnt, weights_.vocab_loc(), kHidden, cublas_, stream_);
            if (cfg_.world_size > 1) {
                for (int r = 0; r < nh.row_cnt; ++r) {
                    comm_.ring_allgather_raw(
                        ws_->d_logits_loc + static_cast<size_t>(r) * weights_.vocab_loc(),
                        ws_->d_logits_all + static_cast<size_t>(r) * kVocab,
                        static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
                }
            }
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }
}

void Hy41Engine::stop_workers() {
    if (cfg_.world_size > 1 && cfg_.rank == 0) {
        comm_.expect_close();
        comm_.send_step(kOpShutdown);
    }
}

void Hy41Engine::reset_profile() { prof_ = LayerProfile{}; }
LayerProfile Hy41Engine::get_profile() const { return prof_; }

} // namespace hy41
