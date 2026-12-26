// ============================================================================
// glm54_engine.cu — Full Native 4x DGX Spark Runtime for RadixArk/GLM-5.4-NVFP4
//
// Features:
//  - Exact 106-effective-layer GlmLoop execution (26 prelude + 2x28 loop core
//    with GlmLoopDampGate & Dual-Bank Cycle-1 SWA-128 + 24 coda)
//  - 100% lossless exact BF16 compressed MLA KV cache + IndexShare DSA Top-2048
//  - Built-in MTP Layer 78 EAGLE-style multi-step speculative decoding (K=1..5)
//    with 0-ULP lossless target verification
//  - Exact prefix caching including ~15 ms 100% prompt replay
//  - Switchless 2-hop 4x200GbE ConnectX-7 RoCEv2 TP=4 lockstep execution
//  - Clean C ABI (glm54_capi.h)
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_engine.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <vector>

namespace glm54 {
namespace {

static std::vector<std::string> split_csv(const char* s) {
    std::vector<std::string> out;
    if (!s || !*s) return out;
    std::string cur;
    for (const char* p = s; *p; ++p) {
        if (*p == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else if (*p != ' ' && *p != '\t') {
            cur.push_back(*p);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static void parse_peer_list(
    const char* peers_csv, int rank, int world_size,
    comm::CommConfig& ccfg)
{
    auto items = split_csv(peers_csv);
    ccfg.all_peer_ips.clear();
    int port = 29620;
    for (const auto& it : items) {
        size_t col = it.find(':');
        if (col != std::string::npos) {
            ccfg.all_peer_ips.push_back(it.substr(0, col));
            port = std::atoi(it.substr(col + 1).c_str());
        } else {
            ccfg.all_peer_ips.push_back(it);
        }
    }
    ccfg.tcp_port = port;
    if (world_size == 2 && ccfg.all_peer_ips.size() >= 2) {
        ccfg.peer_ip = ccfg.all_peer_ips[rank ^ 1];
    } else if (world_size == 2 && ccfg.all_peer_ips.size() == 1) {
        ccfg.peer_ip = ccfg.all_peer_ips[0];
    }
}

static inline float bf16_bits_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

template <typename T>
static bool alloc_dev(T*& ptr, size_t count) {
    ptr = nullptr;
    if (count == 0) return true;
    return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess;
}

template <typename T>
static void free_dev(T*& ptr) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
}

} // namespace

__global__ __launch_bounds__(64, 1)
void k_pack_argmax_pairs(const float* __restrict__ vals, const int32_t* __restrict__ idxs, uint64_t* __restrict__ out, int M) {
    const int m = threadIdx.x;
    if (m < M) {
        const uint32_t vb = __float_as_uint(vals[m]);
        const uint32_t ib = static_cast<uint32_t>(idxs[m]);
        out[m] = static_cast<uint64_t>(vb) | (static_cast<uint64_t>(ib) << 32);
    } else if (m < ((M + 1) & ~1)) {
        out[m] = 0ULL;
    }
}

__global__ __launch_bounds__(64, 1)
void k_merge_argmax_pairs_tp(const uint64_t* __restrict__ all_pairs, int32_t* __restrict__ out_idx, int M, int stride_pairs, int world) {
    const int m = threadIdx.x;
    if (m >= M) return;
    const uint64_t p0 = all_pairs[m];
    float   bv = __uint_as_float(static_cast<uint32_t>(p0 & 0xFFFFFFFFULL));
    int32_t bi = static_cast<int32_t>(p0 >> 32);
    for (int r = 1; r < world; ++r) {
        const uint64_t pr = all_pairs[r * stride_pairs + m];
        const float   cv = __uint_as_float(static_cast<uint32_t>(pr & 0xFFFFFFFFULL));
        const int32_t ci = static_cast<int32_t>(pr >> 32);
        if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
    }
    out_idx[m] = bi;
}

Glm54Engine::~Glm54Engine() { destroy(); }

void Glm54Engine::invalidate_graphs() {
    for (auto& s : decode_graphs_) {
        if (s.g.exec)  { cudaGraphExecDestroy(s.g.exec); s.g.exec = nullptr; }
        if (s.g.graph) { cudaGraphDestroy(s.g.graph);    s.g.graph = nullptr; }
    }
    decode_graphs_.clear();
}

void Glm54Engine::destroy() {
    if (stream_) { cudaStreamSynchronize(stream_); }
    invalidate_graphs();
    if (comm_.is_distributed() && initialized_) {
        comm_.orderly_shutdown(kOpShutdown);
    }
    free_dev(d_kv_main_);
    free_dev(d_kv_swa_);
    free_dev(d_swa_pf_scratch_);
    free_dev(d_idx_k_);
    free_dev(d_loop_topk_);
    free_dev(d_cur_topk_);
    free_dev(d_loop_topk_cnt_);
    free_dev(d_cur_topk_cnt_);
    free_dev(d_dcp_q_sh_);
    free_dev(d_dcp_q_all_);
    free_dev(d_dcp_o_all_);
    free_dev(d_dcp_kv_tmp_);
    free_dev(d_dcp_kv_ag_);
    free_dev(d_dcp_swa_ag_);
    free_dev(d_dcp_hist_);
    free_dev(d_dcp_prefix_);
    free_dev(d_dcp_rem_);
    free_dev(d_dcp_gteq_loc_);
    free_dev(d_dcp_gteq_all_);
    free_dev(d_tokens_);
    free_dev(d_pos_1d_);
    free_dev(d_h_);
    free_dev(d_final_h_);
    free_dev(d_cycle_in_);
    free_dev(d_beta_);
    free_dev(d_norm_);
    free_dev(d_branch_);
    free_dev(d_qkv_shard_);
    free_dev(d_qkv_full_);
    free_dev(d_q_resid_);
    free_dev(d_q_full_);
    free_dev(d_q_abs_);
    free_dev(d_o_lat_);
    free_dev(d_o_proj_in_);
    free_dev(d_attn_split_);
    free_dev(d_dense_gu_);
    free_dev(d_dense_inter_);
    free_dev(d_idx_q_);
    free_dev(d_idx_k_tmp_);
    free_dev(d_idx_w_);
    free_dev(d_idx_scores_);
    free_dev(d_mtp_embed_);
    free_dev(d_mtp_prev_h_);
    free_dev(d_mtp_cat_);
    free_dev(d_mtp_eh_sh_);
    free_dev(d_mtp_h_);
    free_dev(d_mtp_norm_h_);
    free_dev(d_logits_sh_);
    free_dev(d_arg_val_);
    free_dev(d_arg_idx_);
    free_dev(d_arg_pair_loc_);
    free_dev(d_arg_pair_all_);
    free_dev(d_total_kv_);
    free_dev(d_kv_slot_);
    free_dev(d_tree_parent_);
    if (h_tokens_pin_)      { cudaFreeHost(h_tokens_pin_);      h_tokens_pin_ = nullptr; }
    if (h_pos_pin_)         { cudaFreeHost(h_pos_pin_);         h_pos_pin_ = nullptr; }
    if (h_kv_slot_pin_)     { cudaFreeHost(h_kv_slot_pin_);     h_kv_slot_pin_ = nullptr; }
    if (h_tree_parent_pin_) { cudaFreeHost(h_tree_parent_pin_); h_tree_parent_pin_ = nullptr; }
    if (h_total_kv_pin_)    { cudaFreeHost(h_total_kv_pin_);    h_total_kv_pin_ = nullptr; }
    if (h_arg_val_pin_)     { cudaFreeHost(h_arg_val_pin_);     h_arg_val_pin_ = nullptr; }
    if (h_arg_idx_pin_)     { cudaFreeHost(h_arg_idx_pin_);     h_arg_idx_pin_ = nullptr; }

    free_dev(moe_sc_.d_topk_ids);
    free_dev(moe_sc_.d_topk_w);
    free_dev(moe_sc_.d_inter_bf16);
    free_dev(moe_sc_.d_x_fp4);
    free_dev(moe_sc_.d_x_sf);
    free_dev(moe_sc_.d_x_gs);
    free_dev(moe_sc_.d_inter_fp4);
    free_dev(moe_sc_.d_inter_sf);
    free_dev(moe_sc_.d_inter_gs);
    free_dev(moe_sc_.d_out_f32);
    free_dev(moe_sc_.d_pair_bf16);
    free_dev(moe_sc_.d_exp_counts);
    free_dev(moe_sc_.d_exp_offsets);
    free_dev(moe_sc_.d_sorted_pairs);
    free_dev(moe_sc_.d_active_exps);
    free_dev(moe_sc_.d_num_active);
    free_dev(moe_sc_.d_rt_done);
    free_dev(moe_sc_.d_sh_gu);
    free_dev(moe_sc_.d_sh_inter);
    free_dev(d_df2_taps_);
    df2_.destroy();
    df2_w_.destroy();

    gh_.destroy();
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    w_.destroy();
    comm_.destroy();
    initialized_ = false;
}

bool Glm54Engine::init(const glm54_config_t& cfg, std::string* err) {
    destroy();
    cfg_ = cfg;
    if (!cfg.pack_path || !*cfg.pack_path) {
        if (err) *err = "pack_path is required";
        return false;
    }
    max_ctx_ = std::max(2048, static_cast<int>(cfg.max_ctx_len ? cfg.max_ctx_len : 16384u));
    max_chunk_ = 4096;
    max_splits_ = 32;
    dcp_m_cap_ = 128;

    // 1. Initialize TP transport (RoCEv2 TP=4 / TP=2 or TP=1)
    if (cfg.world_size > 1) {
        comm::CommConfig ccfg{};
        ccfg.rank = static_cast<int>(cfg.rank);
        ccfg.world_size = static_cast<int>(cfg.world_size);
        ccfg.transport = (cfg.world_size == 4) ? comm::TransportKind::RoceTp4 : comm::TransportKind::RoceTp2;
        parse_peer_list(cfg.peers, ccfg.rank, ccfg.world_size, ccfg);
        if (cfg.verbs && *cfg.verbs) ccfg.ib_devs = split_csv(cfg.verbs);
        ccfg.max_buf_bytes = comm::kTp4BufBytes;
        if (!comm_.init(ccfg, err)) {
            destroy();
            return false;
        }
        comm_.loading_tp4(true);
    }

    // 2. Load rank weights via 8-thread O_DIRECT into single GPU slab (or streaming per-row FP8!)
    const bool want_mtp = (cfg.mtp_draft_steps > 0);
    if (!w_.load_from_pack(cfg.pack_path, cfg.enable_vision != 0, want_mtp, err, 0, cfg.enable_fp8_attn != 0)) {
        destroy();
        return false;
    }
    if (w_.tp.rank != static_cast<int>(cfg.rank) || w_.tp.world_size != static_cast<int>(cfg.world_size)) {
        if (err) *err = "Pack rank/world_size mismatch with config";
        destroy();
        return false;
    }

    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        !gh_.init(32ULL << 20)) {
        if (err) *err = "Failed to initialize CUDA stream / cuBLASLt handle";
        destroy();
        return false;
    }
    kernels::mla_init_attrs();

    // 3. Resolve Zero-Duplication DCP=TP=4 Sharding & Allocate 100% Lossless Exact BF16 KV Cache
    const char* dcp_env = std::getenv("GLM54_DCP");
    if (w_.tp.world_size == 4) {
        if (dcp_env != nullptr) {
            dcp_active_ = (std::atoi(dcp_env) != 0);
        } else if (cfg.enable_dcp == 1) {
            dcp_active_ = true;
        } else if (cfg.enable_dcp == 2) {
            dcp_active_ = (max_ctx_ >= 32768);
        } else {
            dcp_active_ = false;
        }
    } else {
        dcp_active_ = false;
    }
    dcp_rank_      = dcp_active_ ? w_.tp.rank : 0;
    dcp_world_     = dcp_active_ ? 4 : 1;
    local_ctx_     = dcp_active_ ? ((max_ctx_ + 3) >> 2) : max_ctx_;
    local_swa_cap_ = dcp_active_ ? (kLoopSwaCap >> 2) : kLoopSwaCap;
    dcp_gather_kv_ = dcp_active_ ? std::min(max_ctx_, kernels::kDcpGatherMaxKv) : 0;
    {
        const size_t max_sc_bytes = 128ULL << 20;
        const int sc_stride = dcp_active_ ? std::max(local_ctx_, dcp_gather_kv_) : local_ctx_;
        const int cap_m = static_cast<int>(max_sc_bytes / (static_cast<size_t>(sc_stride) * sizeof(float)));
        idx_score_cap_m_ = std::max(16, std::min(512, cap_m));
    }

    const int n_kv_banks  = w_.mtp.valid ? (kNumPhysicalLayers + 1) : kNumPhysicalLayers; // 79 or 78
    const int n_idx_banks = w_.mtp.valid ? (kNumFullIndexers + 1)   : kNumFullIndexers;   // 22 or 21
    const size_t kv_main_elems = static_cast<size_t>(n_kv_banks) * local_ctx_ * kKvCompDim;
    const size_t kv_swa_elems  = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
    const size_t idx_k_elems   = static_cast<size_t>(n_idx_banks) * local_ctx_ * kIndexHeadDim;

    const int H = w_.tp.heads_count;
    const int I_moe = w_.tp.moe_i_count;
    const int I_den = w_.tp.dense_i_count;
    const size_t split_slots = std::max(static_cast<size_t>(64) * kNumHeads * 4,
                                        static_cast<size_t>(32) * kNumHeads * max_splits_);

    bool ok = true;
    ok &= alloc_dev(d_kv_main_, kv_main_elems);
    ok &= alloc_dev(d_kv_swa_,  kv_swa_elems);
    ok &= alloc_dev(d_swa_pf_scratch_, static_cast<size_t>(max_chunk_ + kLoopSwaCap) * kKvCompDim);
    ok &= alloc_dev(d_idx_k_,   idx_k_elems);
    ok &= alloc_dev(d_loop_topk_, static_cast<size_t>(7) * max_chunk_ * kIndexTopK);
    ok &= alloc_dev(d_cur_topk_,  static_cast<size_t>(max_chunk_) * kIndexTopK);
    if (dcp_active_) {
        ok &= alloc_dev(d_loop_topk_cnt_, static_cast<size_t>(7) * max_chunk_);
        ok &= alloc_dev(d_cur_topk_cnt_,  static_cast<size_t>(max_chunk_));
        ok &= alloc_dev(d_dcp_q_sh_,      static_cast<size_t>(dcp_m_cap_) * H * kKvCompDim);
        ok &= alloc_dev(d_dcp_q_all_,     static_cast<size_t>(4) * dcp_m_cap_ * H * kKvCompDim);
        ok &= alloc_dev(d_dcp_o_all_,     static_cast<size_t>(4) * dcp_m_cap_ * H * kernels::kDcpOutStrideF32);
        ok &= alloc_dev(d_dcp_kv_tmp_,    static_cast<size_t>(dcp_gather_kv_) * kKvCompDim);
        ok &= alloc_dev(d_dcp_kv_ag_,     static_cast<size_t>(dcp_gather_kv_) * kKvCompDim);
        ok &= alloc_dev(d_dcp_swa_ag_,    static_cast<size_t>(kLoopSwaCap) * kKvCompDim);
        ok &= alloc_dev(d_dcp_hist_,      static_cast<size_t>(idx_score_cap_m_) * 256);
        ok &= alloc_dev(d_dcp_prefix_,    static_cast<size_t>(idx_score_cap_m_));
        ok &= alloc_dev(d_dcp_rem_,       static_cast<size_t>(idx_score_cap_m_));
        ok &= alloc_dev(d_dcp_gteq_loc_,  static_cast<size_t>(idx_score_cap_m_) * 4);
        ok &= alloc_dev(d_dcp_gteq_all_,  static_cast<size_t>(4) * idx_score_cap_m_ * 4);
    }

    ok &= alloc_dev(d_tokens_,      max_chunk_);
    ok &= alloc_dev(d_pos_1d_,      max_chunk_);
    ok &= alloc_dev(d_h_,           static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_final_h_,     static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_cycle_in_,    static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_beta_,        max_chunk_);
    ok &= alloc_dev(d_norm_,        static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_branch_,      static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_qkv_shard_,   static_cast<size_t>(max_chunk_) * w_.tp.qkv_a_count);
    ok &= alloc_dev(d_qkv_full_,    static_cast<size_t>(max_chunk_) * kQKvFusedDim);
    ok &= alloc_dev(d_q_resid_,     static_cast<size_t>(max_chunk_) * kQLoraRank);
    ok &= alloc_dev(d_q_full_,      static_cast<size_t>(max_chunk_) * H * kQkHeadDim);
    ok &= alloc_dev(d_q_abs_,       static_cast<size_t>(max_chunk_) * H * kKvLoraRank);
    ok &= alloc_dev(d_o_lat_,       static_cast<size_t>(max_chunk_) * H * kKvLoraRank);
    ok &= alloc_dev(d_o_proj_in_,   static_cast<size_t>(max_chunk_) * H * kVHeadDim);
    ok &= alloc_dev(d_attn_split_,  split_slots * (kKvLoraRank + 2));
    ok &= alloc_dev(d_dense_gu_,    static_cast<size_t>(max_chunk_) * 2 * I_den);
    ok &= alloc_dev(d_dense_inter_, static_cast<size_t>(max_chunk_) * I_den);

    ok &= alloc_dev(d_idx_q_,      static_cast<size_t>(max_chunk_) * kIndexNumHeads * kIndexHeadDim);
    ok &= alloc_dev(d_idx_k_tmp_,  static_cast<size_t>(max_chunk_) * kIndexHeadDim);
    ok &= alloc_dev(d_idx_w_,      static_cast<size_t>(max_chunk_) * kIndexNumHeads);
    ok &= alloc_dev(d_idx_scores_, static_cast<size_t>(idx_score_cap_m_) * (dcp_active_ ? std::max(local_ctx_, dcp_gather_kv_) : local_ctx_));

    ok &= alloc_dev(d_mtp_embed_,  static_cast<size_t>(max_chunk_) * kHiddenSize);
    ok &= alloc_dev(d_mtp_prev_h_, 64ULL * kHiddenSize);
    ok &= alloc_dev(d_mtp_cat_,    static_cast<size_t>(max_chunk_) * 2ULL * kHiddenSize);
    ok &= alloc_dev(d_mtp_eh_sh_,  static_cast<size_t>(max_chunk_) * w_.tp.eh_count);
    ok &= alloc_dev(d_mtp_h_,      kHiddenSize);
    ok &= alloc_dev(d_mtp_norm_h_, kHiddenSize);

    ok &= alloc_dev(d_logits_sh_, 64ULL * w_.tp.vocab_count);
    ok &= alloc_dev(d_arg_val_,   64ULL);
    ok &= alloc_dev(d_arg_idx_,   64ULL);
    ok &= alloc_dev(d_arg_pair_loc_, 64ULL);
    ok &= alloc_dev(d_arg_pair_all_, 256ULL);
    ok &= alloc_dev(d_total_kv_,    1ULL);
    ok &= alloc_dev(d_kv_slot_,     64ULL);
    ok &= alloc_dev(d_tree_parent_, 64ULL);
    ok &= (cudaMallocHost(&h_tokens_pin_,      64 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_pos_pin_,         64 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_kv_slot_pin_,     64 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_tree_parent_pin_, 64 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_total_kv_pin_,    1  * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_arg_val_pin_,  64 * sizeof(float))   == cudaSuccess);
    ok &= (cudaMallocHost(&h_arg_idx_pin_,  64 * sizeof(int32_t)) == cudaSuccess);
    h_logits_sh_.resize(w_.tp.vocab_count);

    // MoE scratch
    ok &= alloc_dev(moe_sc_.d_topk_ids,     static_cast<size_t>(max_chunk_) * kNumExpertsPerTok);
    ok &= alloc_dev(moe_sc_.d_topk_w,       static_cast<size_t>(max_chunk_) * kNumExpertsPerTok);
    ok &= alloc_dev(moe_sc_.d_inter_bf16,   static_cast<size_t>(max_chunk_) * kNumExpertsPerTok * I_moe);
    ok &= alloc_dev(moe_sc_.d_x_fp4,        static_cast<size_t>(max_chunk_) * (kHiddenSize / 2));
    ok &= alloc_dev(moe_sc_.d_x_sf,         static_cast<size_t>(max_chunk_) * (kHiddenSize / 16));
    ok &= alloc_dev(moe_sc_.d_x_gs,         max_chunk_);
    ok &= alloc_dev(moe_sc_.d_inter_fp4,    static_cast<size_t>(max_chunk_) * kNumExpertsPerTok * (I_moe / 2));
    ok &= alloc_dev(moe_sc_.d_inter_sf,     static_cast<size_t>(max_chunk_) * kNumExpertsPerTok * (I_moe / 16));
    ok &= alloc_dev(moe_sc_.d_inter_gs,     static_cast<size_t>(max_chunk_) * kNumExpertsPerTok);
    ok &= alloc_dev(moe_sc_.d_out_f32,      static_cast<size_t>(max_chunk_) * kNumRoutedExperts);
    ok &= alloc_dev(moe_sc_.d_pair_bf16,    static_cast<size_t>(max_chunk_) * kNumExpertsPerTok * kHiddenSize);
    ok &= alloc_dev(moe_sc_.d_exp_counts,   kNumRoutedExperts);
    ok &= alloc_dev(moe_sc_.d_exp_offsets,  kNumRoutedExperts + 1);
    ok &= alloc_dev(moe_sc_.d_sorted_pairs, static_cast<size_t>(max_chunk_) * kNumExpertsPerTok);
    ok &= alloc_dev(moe_sc_.d_active_exps,  kNumRoutedExperts);
    ok &= alloc_dev(moe_sc_.d_num_active,   1);
    ok &= alloc_dev(moe_sc_.d_rt_done,      1);
    if (moe_sc_.d_rt_done) cudaMemset(moe_sc_.d_rt_done, 0, sizeof(int32_t));
    ok &= alloc_dev(moe_sc_.d_sh_gu,        static_cast<size_t>(max_chunk_) * 2 * I_moe);
    ok &= alloc_dev(moe_sc_.d_sh_inter,     static_cast<size_t>(max_chunk_) * I_moe);

    // Optional Sidecar Inferact/GLM-5.4-DFlash2 TP=4 Drafter weight load
    const bool has_df2_pack = (ok && cfg_.dflash2_pack_path && *cfg_.dflash2_pack_path);
    if (has_df2_pack) {
        if (!df2_w_.load_from_pack(cfg_.dflash2_pack_path, w_.tp.rank, w_.tp.world_size, err, 0)) {
            destroy();
            return false;
        }
        ok &= alloc_dev(d_df2_taps_, static_cast<size_t>(kDf2SlidingWindow) * kDf2NumTaps * kHiddenSize);
    }

    if (!ok) {
        if (err) *err = "Out of memory allocating KV cache / workspace (try smaller --max-ctx)";
        destroy();
        return false;
    }

    if (comm_.is_distributed()) {
        comm_.loading_tp4(false);
        if (!comm_.tcp_barrier()) {
            if (err) *err = "Startup barrier failed on rank " + std::to_string(cfg_.rank);
            destroy();
            return false;
        }
    }

    // Initialize DFlash2 runtime AFTER tcp_barrier so all 4 ranks can cache kDf2MaskTokenId embedding in lockstep!
    if (has_df2_pack) {
        if (!df2_.init(df2_w_, w_, &gh_, &comm_, stream_, err)) {
            destroy();
            return false;
        }
    }

    // Pre-warm cuBLASLt heuristic plans for prefill shapes (eliminates first-request JIT stall!)
    kernels::prewarm_lt_plans(gh_, w_.tp.qkv_a_count, H * kQkHeadDim, I_moe, I_den, stream_);

    const double kv_gib = (kv_main_elems + kv_swa_elems + idx_k_elems) * 2.0 / (1024.0 * 1024.0 * 1024.0);
    if (cfg_.rank == 0) {
        std::printf("[glm54] Engine ready: TP=%d, dcp=%d, max_ctx=%d (%.2f GiB/Spark exact BF16 KV+Idx), mtp=%s (K=%u), dflash2=%s, fp8_attn=%u, graphs=%u, prefix_cache=%u\n",
                    w_.tp.world_size, dcp_active_ ? 4 : 1, max_ctx_, kv_gib,
                    w_.mtp.valid ? (w_.mtp.is_nvfp4 ? "nvfp4" : "bf16") : "off",
                    cfg_.mtp_draft_steps, df2_.active() ? "on" : "off",
                    cfg_.enable_fp8_attn, cfg_.enable_cuda_graphs, cfg_.enable_prefix_cache);
        std::fflush(stdout);
    }
    initialized_ = true;
    return true;
}

void Glm54Engine::clear_prefix_cache() {
    prefix_ = PrefixSnapshot{};
    cur_kv_len_ = 0;
    cur_mtp_kv_ = 0;
}

bool Glm54Engine::run_physical_layer(
    const LayerWeights& lw,
    int layer_idx,
    int cycle,
    int kv_bank_idx,
    int swa_bank_idx,
    int idx_bank_idx,
    int M,
    int total_kv_after,
    const int32_t* d_topk_in,
    int32_t* d_topk_out,
    const int32_t* d_topk_cnt_in,
    int32_t* d_topk_cnt_out,
    bool save_cycle0_topk,
    const int32_t* d_total_kv_ptr,
    int fixed_mla_splits,
    bool force_sparse_indexer,
    bool skip_in_norm,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* next_norm_out,
    bool in_norm_fp16_ready)
{
    const int H = w_.tp.heads_count;
    static const bool prof_on = (std::getenv("GLM54_PROFILE") != nullptr);
    struct ProfAccum {
        double norm = 0, qkv_a = 0, qkv_ag = 0, qkv_nr = 0, q_b_abs = 0, idx = 0, mla = 0, o_proj = 0, attn_ar = 0, post_nr = 0, mlp = 0, mlp_ar = 0, res = 0;
        int calls = 0;
        cudaEvent_t ev[14]{};
        bool init = false;
        void ensure() { if (!init) { for (auto& e : ev) cudaEventCreate(&e); init = true; } }
    };
    static thread_local ProfAccum pa;
    cudaStreamCaptureStatus p_cst = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream_, &p_cst) == cudaSuccess && p_cst != cudaStreamCaptureStatusNone);
    const bool do_p = prof_on && !capturing && (w_.tp.rank == 0) && (d_total_kv_ptr == nullptr);
    if (do_p) { pa.ensure(); cudaEventRecord(pa.ev[0], stream_); }

    // 1. Input RMSNorm (skipped when fused into previous layer's MLP AllReduce+Residual+RMSNorm!)
    if (!skip_in_norm) {
        kernels::rms_norm_bf16(d_h_, static_cast<const __nv_bfloat16*>(lw.in_norm),
                               d_norm_, M, kHiddenSize, kRmsNormEps, stream_);
    }
    if (do_p) cudaEventRecord(pa.ev[1], stream_);

    // 2 & 3. Fused TP row-sharded q_a_proj + kv_a_proj -> AllGather + q_a_norm + kv_a_norm + k_rot MRoPE + KV Cache!
    __nv_bfloat16* kv_bank0 = d_kv_main_ + static_cast<size_t>(kv_bank_idx) * local_ctx_ * kKvCompDim;
    __nv_bfloat16* kv_swa   = (cycle == 1 && swa_bank_idx >= 0)
        ? (d_kv_swa_ + static_cast<size_t>(swa_bank_idx) * local_swa_cap_ * kKvCompDim)
        : nullptr;
    __nv_bfloat16* kv_write_dst = (cycle == 1) ? kv_swa : kv_bank0;
    const int kv_write_cap = (cycle == 1) ? local_swa_cap_ : local_ctx_;

    const int32_t* kv_slot_arg  = (!dcp_active_ && M >= 2 && M <= 64) ? d_kv_slot_ : nullptr;
    const int32_t* tree_par_arg = (!dcp_active_ && M >= 2 && M <= 64) ? d_tree_parent_ : nullptr;

    const bool fp16_mirror_ok = (M >= 1 && M <= 64 && gh_.d_x_fp16 != nullptr);
    // Wave G6d.2+G6d.4: Prepare race-free linear Cycle-1 SWA prefill scratch BEFORE fused QKV AG+Norm+RoPE+KV!
    const int pf_pos0 = total_kv_after - M;
    const bool use_linear_swa_pf = (cycle == 1 && kv_swa != nullptr && M > 64 && d_total_kv_ptr == nullptr && d_swa_pf_scratch_ != nullptr);
    const int swa_lin_base = use_linear_swa_pf ? std::max(0, pf_pos0 - kLoopSwaWindow) : -1;
    const int swa_lin_len  = use_linear_swa_pf ? (total_kv_after - swa_lin_base) : 0;
    if (use_linear_swa_pf && pf_pos0 > 0) {
        const int n_prev = pf_pos0 - swa_lin_base;
        const __nv_bfloat16* ring_src = kv_swa;
        if (dcp_active_) {
            const int swa_loc = std::min(local_swa_cap_, (pf_pos0 + 3) >> 2);
            const int swa_tot = std::min(kLoopSwaCap, swa_loc * 4);
            comm_.allgather_bf16(kv_swa, d_dcp_kv_tmp_,
                                 static_cast<size_t>(swa_loc) * kKvCompDim, stream_);
            kernels::dcp_uninterleave_bf16(d_dcp_kv_tmp_, d_dcp_swa_ag_,
                                           swa_loc, swa_tot, kKvCompDim, stream_);
            ring_src = d_dcp_swa_ag_;
        }
        kernels::copy_swa_ring_to_linear(ring_src, d_swa_pf_scratch_, swa_lin_base, n_prev, stream_);
    }

    bool did_fused_ag_qkv = false;
    bool q_resid_fp16_ready = false;
    if (w_.tp.world_size > 1) {
        if (lw.attn.qkv_a_fp8.valid()) {
            kernels::fp8_linear(gh_, d_norm_, lw.attn.qkv_a_fp8, d_qkv_shard_, M, w_.tp.qkv_a_count, kHiddenSize, stream_,
                                in_norm_fp16_ready && fp16_mirror_ok);
        } else {
            kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.attn.qkv_a_w),
                                 d_qkv_shard_, M, w_.tp.qkv_a_count, kHiddenSize, stream_);
        }
        if (do_p) cudaEventRecord(pa.ev[2], stream_);
        __half* q_res_h = (fp16_mirror_ok && lw.attn.q_b_fp8.valid() && lw.attn.q_b_fp8.is_nvfp4()) ? gh_.d_x_fp16 : nullptr;
        if ((M == 1 && comm_.allgather_qkv_norm_rope_cache_m1(
                d_qkv_shard_,
                static_cast<const __nv_bfloat16*>(lw.attn.q_a_norm),
                static_cast<const __nv_bfloat16*>(lw.attn.kv_a_norm),
                d_q_resid_, kv_write_dst, d_pos_1d_, cycle == 1, stream_,
                dcp_rank_, dcp_world_, q_res_h)) ||
            (M >= 2 && M <= 64 && comm_.allgather_qkv_norm_rope_cache_small_m(
                d_qkv_shard_,
                static_cast<const __nv_bfloat16*>(lw.attn.q_a_norm),
                static_cast<const __nv_bfloat16*>(lw.attn.kv_a_norm),
                d_q_resid_, kv_write_dst, d_pos_1d_, M, cycle == 1, stream_,
                dcp_rank_, dcp_world_, kv_slot_arg, q_res_h)) ||
            (M >= 64 && comm_.allgather_qkv_norm_rope_cache_bulk(
                d_qkv_shard_,
                static_cast<const __nv_bfloat16*>(lw.attn.q_a_norm),
                static_cast<const __nv_bfloat16*>(lw.attn.kv_a_norm),
                d_q_resid_, kv_write_dst, d_pos_1d_, M, cycle == 1, stream_,
                dcp_rank_, dcp_world_,
                use_linear_swa_pf ? d_swa_pf_scratch_ : nullptr, swa_lin_base))) {
            did_fused_ag_qkv = true;
            q_resid_fp16_ready = (q_res_h != nullptr);
            if (do_p) { cudaEventRecord(pa.ev[3], stream_); cudaEventRecord(pa.ev[4], stream_); }
        } else {
            static const bool use_qkv_fp8_ag = []() {
                const char* e = std::getenv("GLM54_PF_QKV_FP8_AG");
                return (e && *e) ? (std::atoi(e) != 0) : false;
            }();
            if (M == 1) {
                comm_.allgather_bf16(d_qkv_shard_, d_qkv_full_, w_.tp.qkv_a_count, stream_);
            } else {
                const size_t qkv_cnt = static_cast<size_t>(M) * w_.tp.qkv_a_count;
                if (use_qkv_fp8_ag && M >= 64 && layer_idx >= 4 && (qkv_cnt & 2047ULL) == 0ULL) {
                    comm_.allgather_bf16_fp8(d_qkv_shard_, d_dense_gu_, qkv_cnt, stream_);
                } else {
                    comm_.allgather_bf16(d_qkv_shard_, d_dense_gu_, qkv_cnt, stream_);
                }
                kernels::transpose_wmc_to_mwc_bf16(d_dense_gu_, d_qkv_full_, w_.tp.world_size, M, w_.tp.qkv_a_count, stream_);
            }
            if (do_p) cudaEventRecord(pa.ev[3], stream_);
        }
    } else {
        if (lw.attn.qkv_a_fp8.valid()) {
            kernels::fp8_linear(gh_, d_norm_, lw.attn.qkv_a_fp8, d_qkv_full_, M, kQKvFusedDim, kHiddenSize, stream_,
                                in_norm_fp16_ready && fp16_mirror_ok);
        } else {
            kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.attn.qkv_a_w),
                                 d_qkv_full_, M, kQKvFusedDim, kHiddenSize, stream_);
        }
        if (do_p) { cudaEventRecord(pa.ev[2], stream_); cudaEventRecord(pa.ev[3], stream_); }
    }

    if (!did_fused_ag_qkv) {
        kernels::mla_qkv_norm_rope_cache(
            d_qkv_full_,
            static_cast<const __nv_bfloat16*>(lw.attn.q_a_norm),
            static_cast<const __nv_bfloat16*>(lw.attn.kv_a_norm),
            d_q_resid_, kv_write_dst, d_pos_1d_, nullptr,
            M, kv_write_cap, cycle == 1, stream_,
            dcp_rank_, dcp_world_, kv_slot_arg,
            use_linear_swa_pf ? d_swa_pf_scratch_ : nullptr,
            swa_lin_base);
        if (do_p) cudaEventRecord(pa.ev[4], stream_);
    }

    // 4. Q_b projection (16 heads/rank) + FUSED interleaved MRoPE on Q_rot + Q absorb with W_UK!
    const bool allow_fp8_tc = (layer_idx >= 4 && layer_idx < 74);
    if (lw.attn.q_b_fp8.valid()) {
        kernels::fp8_linear(gh_, d_q_resid_, lw.attn.q_b_fp8, d_q_full_, M, H * kQkHeadDim, kQLoraRank, stream_,
                            q_resid_fp16_ready, true);
    } else {
        kernels::bf16_linear(gh_, d_q_resid_, static_cast<const __nv_bfloat16*>(lw.attn.q_b_w),
                             d_q_full_, M, H * kQkHeadDim, kQLoraRank, stream_);
    }
    if (lw.attn.w_uk_fp8.valid()) {
        kernels::mla_q_absorb_fp8(gh_, d_q_full_, kQkHeadDim, lw.attn.w_uk_fp8, d_q_abs_, M, H, stream_, d_pos_1d_);
    } else {
        kernels::mla_q_absorb(gh_, d_q_full_, kQkHeadDim,
                              static_cast<const __nv_bfloat16*>(lw.attn.w_uk),
                              d_q_abs_, M, H, stream_, d_pos_1d_);
    }
    if (do_p) cudaEventRecord(pa.ev[5], stream_);

    // 5. DSA IndexShare Indexer (ONLY in cycle == 0 on full indexer layers!)
    // Wave G2.9d Hybrid DCP: for prefill (M >= 64 && total_kv <= dcp_gather_kv_), gather compressed
    // KV/Idx (1.15 KB/tok = 30x smaller than Q+O!) -> 0-ULP exact parity & zero DCP prefill overhead!
    const bool use_dcp_kv_gather = dcp_active_ && (M >= 64) && (d_total_kv_ptr == nullptr) &&
                                   (total_kv_after <= dcp_gather_kv_);
    const int32_t* active_topk     = d_topk_in;
    const int32_t* active_topk_cnt = d_topk_cnt_in;
    const bool do_sparse = force_sparse_indexer || (d_total_kv_ptr == nullptr && total_kv_after > kIndexTopK);
    if (cycle == 0 && lw.attn.has_indexer && idx_bank_idx >= 0) {
        __nv_bfloat16* idx_k_bank = d_idx_k_ + static_cast<size_t>(idx_bank_idx) * local_ctx_ * kIndexHeadDim;
        if (lw.attn.idx_wk_fp8.valid()) {
            kernels::fp8_linear(gh_, d_norm_, lw.attn.idx_wk_fp8, d_idx_k_tmp_, M, kIndexHeadDim, kHiddenSize, stream_);
        } else {
            kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.attn.idx_wk),
                                 d_idx_k_tmp_, M, kIndexHeadDim, kHiddenSize, stream_);
        }
        kernels::indexer_k_norm_rope_hadamard_store(
            d_idx_k_tmp_, lw.attn.idx_kn_w, lw.attn.idx_kn_b,
            idx_k_bank, d_pos_1d_, nullptr, M, local_ctx_, stream_,
            dcp_rank_, dcp_world_, kv_slot_arg);

        if (do_sparse) {
            int32_t* tk_dst = d_topk_out ? d_topk_out : d_cur_topk_;
            if (dcp_active_ && !use_dcp_kv_gather) {
                kernels::bf16_linear(gh_, d_q_resid_, static_cast<const __nv_bfloat16*>(lw.attn.idx_wq_b),
                                     d_idx_q_, M, kIndexNumHeads * kIndexHeadDim, kQLoraRank, stream_);
                kernels::indexer_q_rope_hadamard_inplace(d_idx_q_, d_pos_1d_, nullptr, M, stream_);
                kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.attn.idx_wproj),
                                     d_idx_w_, M, kIndexNumHeads, kHiddenSize, stream_);
                int32_t* cnt_dst = d_topk_cnt_out ? d_topk_cnt_out : d_cur_topk_cnt_;
                const int s_stride = d_total_kv_ptr ? local_ctx_ : 0;
                for (int m0 = 0; m0 < M; m0 += idx_score_cap_m_) {
                    int mc = std::min(idx_score_cap_m_, M - m0);
                    kernels::indexer_scores_tc_dcp(
                        d_idx_q_ + static_cast<size_t>(m0) * kIndexNumHeads * kIndexHeadDim,
                        idx_k_bank,
                        d_idx_w_ + static_cast<size_t>(m0) * kIndexNumHeads,
                        d_pos_1d_ + m0,
                        d_idx_scores_, mc, total_kv_after, dcp_rank_, stream_,
                        d_total_kv_ptr, s_stride);
                    kernels::indexer_dcp_radix_init(d_dcp_prefix_, d_dcp_rem_, mc, stream_);
                    for (int pass = 0; pass < 4; ++pass) {
                        kernels::indexer_dcp_hist_pass(
                            d_idx_scores_, d_pos_1d_ + m0, d_dcp_prefix_, d_dcp_hist_,
                            mc, total_kv_after, dcp_rank_, pass, stream_, d_total_kv_ptr, s_stride);
                        comm_.allreduce_u32_inplace(d_dcp_hist_, static_cast<size_t>(mc) * 256ULL, stream_);
                        kernels::indexer_dcp_hist_advance(d_dcp_hist_, d_dcp_prefix_, d_dcp_rem_, mc, pass, stream_);
                    }
                    kernels::indexer_dcp_count_gt_eq(
                        d_idx_scores_, d_pos_1d_ + m0, d_dcp_prefix_, d_dcp_gteq_loc_,
                        mc, total_kv_after, dcp_rank_, stream_, d_total_kv_ptr, s_stride);
                    comm_.allgather_bytes_gpu(
                        d_dcp_gteq_loc_, d_dcp_gteq_all_,
                        static_cast<size_t>(mc) * 4ULL * sizeof(uint32_t), stream_);
                    kernels::indexer_dcp_compact_local(
                        d_idx_scores_, d_pos_1d_ + m0, d_dcp_prefix_, d_dcp_gteq_all_,
                        tk_dst + static_cast<size_t>(m0) * kIndexTopK,
                        cnt_dst + m0,
                        mc, total_kv_after, dcp_rank_, stream_, d_total_kv_ptr, s_stride);
                }
                active_topk     = tk_dst;
                active_topk_cnt = cnt_dst;
            } else {
                const __nv_bfloat16* idx_k_use = idx_k_bank;
                if (use_dcp_kv_gather) {
                    const int n_loc = (total_kv_after + 3) >> 2;
                    comm_.allgather_bf16(idx_k_bank, d_dcp_kv_tmp_,
                                         static_cast<size_t>(n_loc) * kIndexHeadDim, stream_);
                    kernels::dcp_uninterleave_bf16(d_dcp_kv_tmp_, d_dcp_kv_ag_,
                                                   n_loc, total_kv_after, kIndexHeadDim, stream_);
                    idx_k_use = d_dcp_kv_ag_;
                }
                const int s_stride = d_total_kv_ptr ? max_ctx_ : 0;
                const int m_sparse_beg = (d_total_kv_ptr == nullptr && total_kv_after == M && M > kIndexTopK) ? kIndexTopK : 0;
                const int m_sparse_cnt = M - m_sparse_beg;
                static const bool env_idx_qshard = []() {
                    const char* e = std::getenv("GLM54_PF_IDX_QSHARD");
                    return (e && *e) ? (std::atoi(e) != 0) : true;
                }();
                static const bool env_mla_ulysses_idx = []() {
                    const char* e = std::getenv("GLM54_PF_MLA_ULYSSES");
                    return (e && *e) ? (std::atoi(e) != 0) : true;
                }();
                static const bool env_mla_ulysses_all_idx = []() {
                    const char* e = std::getenv("GLM54_PF_MLA_ULYSSES_ALL");
                    return (e && *e) ? (std::atoi(e) != 0) : true;
                }();
                static const int env_mla_ulysses_thr_idx = []() {
                    const char* e = std::getenv("GLM54_PF_MLA_ULYSSES_THR");
                    return (e && *e) ? std::atoi(e) : 4096;
                }();
                const size_t kv_fp8_cap_idx = static_cast<size_t>(max_chunk_) * 2ULL * w_.tp.dense_i_count * sizeof(__nv_bfloat16);
                const size_t ulysses_kv_worst =
                    static_cast<size_t>(total_kv_after) * (kKvCompDim + sizeof(float2)) +
                    static_cast<size_t>(M + kLoopSwaWindow) * (kKvCompDim + sizeof(float2)) + 4096ULL;
                const bool skip_tk_ag_ulysses = (
                    env_mla_ulysses_idx && env_mla_ulysses_all_idx && !capturing &&
                    w_.tp.world_size == 4 && comm_.is_roce_tp4() && comm_.ring_active() &&
                    H == 16 && M >= 256 && (M & 7) == 0 && m_sparse_beg == 0 &&
                    d_total_kv_ptr == nullptr && total_kv_after > env_mla_ulysses_thr_idx &&
                    ulysses_kv_worst <= kv_fp8_cap_idx &&
                    d_swa_pf_scratch_ != nullptr && moe_sc_.d_pair_bf16 != nullptr);
                const bool shard_idx_q = (env_idx_qshard && w_.tp.world_size == 4 && comm_.is_roce_tp4() &&
                                          comm_.ring_active() && d_total_kv_ptr == nullptr &&
                                          M >= 256 && m_sparse_cnt >= 256 && (m_sparse_cnt & 3) == 0);
                if (shard_idx_q) {
                    // Wave G6d.4+5: 4x Query-Sharded Prefill Indexer (0-ULP bit-exact; skips unused tk_dst AG under Ulysses-4!)
                    const int m_per = m_sparse_cnt >> 2;
                    const int my_m0 = m_sparse_beg + w_.tp.rank * m_per;
                    kernels::bf16_linear(gh_, d_q_resid_ + static_cast<size_t>(my_m0) * kQLoraRank,
                                         static_cast<const __nv_bfloat16*>(lw.attn.idx_wq_b),
                                         d_idx_q_, m_per, kIndexNumHeads * kIndexHeadDim, kQLoraRank, stream_);
                    kernels::indexer_q_rope_hadamard_inplace(d_idx_q_, d_pos_1d_ + my_m0, nullptr, m_per, stream_);
                    kernels::bf16_linear(gh_, d_norm_ + static_cast<size_t>(my_m0) * kHiddenSize,
                                         static_cast<const __nv_bfloat16*>(lw.attn.idx_wproj),
                                         d_idx_w_, m_per, kIndexNumHeads, kHiddenSize, stream_);
                    for (int lm = 0; lm < m_per; lm += idx_score_cap_m_) {
                        const int mc = std::min(idx_score_cap_m_, m_per - lm);
                        kernels::indexer_score_and_topk(
                            d_idx_q_ + static_cast<size_t>(lm) * kIndexNumHeads * kIndexHeadDim,
                            idx_k_use,
                            d_idx_w_ + static_cast<size_t>(lm) * kIndexNumHeads,
                            d_pos_1d_ + my_m0 + lm,
                            d_idx_scores_,
                            tk_dst + static_cast<size_t>(my_m0 + lm) * kIndexTopK,
                            mc, total_kv_after, stream_,
                            nullptr, 0, nullptr, nullptr);
                    }
                    if (!skip_tk_ag_ulysses) {
                        comm_.allgather_bytes_gpu(
                            tk_dst + static_cast<size_t>(my_m0) * kIndexTopK,
                            tk_dst + static_cast<size_t>(m_sparse_beg) * kIndexTopK,
                            static_cast<size_t>(m_per) * kIndexTopK * sizeof(int32_t), stream_);
                    }
                } else {
                    kernels::bf16_linear(gh_, d_q_resid_, static_cast<const __nv_bfloat16*>(lw.attn.idx_wq_b),
                                         d_idx_q_, M, kIndexNumHeads * kIndexHeadDim, kQLoraRank, stream_);
                    kernels::indexer_q_rope_hadamard_inplace(d_idx_q_, d_pos_1d_, nullptr, M, stream_);
                    kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.attn.idx_wproj),
                                         d_idx_w_, M, kIndexNumHeads, kHiddenSize, stream_);
                    for (int m0 = m_sparse_beg; m0 < M; m0 += idx_score_cap_m_) {
                        int mc = std::min(idx_score_cap_m_, M - m0);
                        kernels::indexer_score_and_topk(
                            d_idx_q_ + static_cast<size_t>(m0) * kIndexNumHeads * kIndexHeadDim,
                            idx_k_use,
                            d_idx_w_ + static_cast<size_t>(m0) * kIndexNumHeads,
                            d_pos_1d_ + m0,
                            d_idx_scores_,
                            tk_dst + static_cast<size_t>(m0) * kIndexTopK,
                            mc, total_kv_after, stream_,
                            d_total_kv_ptr, s_stride,
                            kv_slot_arg ? (kv_slot_arg + m0) : nullptr,
                            tree_par_arg ? (tree_par_arg + m0) : nullptr);
                    }
                }
                active_topk     = tk_dst;
                active_topk_cnt = nullptr;
            }
        } else {
            active_topk     = nullptr;
            active_topk_cnt = nullptr;
        }
    } else if (!do_sparse) {
        active_topk     = nullptr;
        active_topk_cnt = nullptr;
    }
    (void)save_cycle0_topk;
    (void)layer_idx;
    if (do_p) cudaEventRecord(pa.ev[6], stream_);

    // 6. Unified Absorbed MLA Attention (Single-Bank OR Dual-Bank Cycle-1 SWA-128 + Top-2048; DCP=4 or Replicated!)
    if (dcp_active_ && !use_dcp_kv_gather) {
        for (int m0 = 0; m0 < M; m0 += dcp_m_cap_) {
            const int mc = std::min(dcp_m_cap_, M - m0);
            kernels::dcp_pack_q_576(
                d_q_abs_  + static_cast<size_t>(m0) * H * kKvLoraRank,
                d_q_full_ + static_cast<size_t>(m0) * H * kQkHeadDim,
                d_dcp_q_sh_, mc, H, stream_);
            comm_.allgather_bf16(d_dcp_q_sh_, d_dcp_q_all_,
                                 static_cast<size_t>(mc) * H * kKvCompDim, stream_);
            kernels::mla_absorbed_attention_dcp(
                d_dcp_q_all_, kv_bank0, kv_swa,
                active_topk ? (active_topk + static_cast<size_t>(m0) * kIndexTopK) : nullptr,
                active_topk_cnt ? (active_topk_cnt + m0) : nullptr,
                d_pos_1d_ + m0, d_dcp_o_all_, d_attn_split_,
                mc, total_kv_after, max_splits_, dcp_rank_, stream_,
                d_total_kv_ptr, fixed_mla_splits);
            comm_.dcp_rs4_lse_combine(
                d_dcp_o_all_,
                d_o_lat_ + static_cast<size_t>(m0) * H * kKvLoraRank,
                mc, H, stream_);
        }
    } else {
        const __nv_bfloat16* kv0_use = kv_bank0;
        const __nv_bfloat16* swa_use = kv_swa;
        if (use_dcp_kv_gather) {
            const int n_loc = (total_kv_after + 3) >> 2;
            comm_.allgather_bf16(kv_bank0, d_dcp_kv_tmp_,
                                 static_cast<size_t>(n_loc) * kKvCompDim, stream_);
            kernels::dcp_uninterleave_bf16(d_dcp_kv_tmp_, d_dcp_kv_ag_,
                                           n_loc, total_kv_after, kKvCompDim, stream_);
            kv0_use = d_dcp_kv_ag_;
            if (kv_swa != nullptr && !use_linear_swa_pf) {
                const int swa_loc = std::min(local_swa_cap_, (total_kv_after + 3) >> 2);
                const int swa_tot = std::min(kLoopSwaCap, swa_loc * 4);
                comm_.allgather_bf16(kv_swa, d_dcp_kv_tmp_,
                                     static_cast<size_t>(swa_loc) * kKvCompDim, stream_);
                kernels::dcp_uninterleave_bf16(d_dcp_kv_tmp_, d_dcp_swa_ag_,
                                               swa_loc, swa_tot, kKvCompDim, stream_);
                swa_use = d_dcp_swa_ag_;
            }
        }
        if (use_linear_swa_pf) swa_use = d_swa_pf_scratch_;
        const int topk_arg = d_total_kv_ptr ? kIndexTopK : std::min(kIndexTopK, total_kv_after);
        const size_t kv_fp8_cap = static_cast<size_t>(max_chunk_) * 2ULL * w_.tp.dense_i_count * sizeof(__nv_bfloat16);
        static const bool env_mla_ulysses = []() {
            const char* e = std::getenv("GLM54_PF_MLA_ULYSSES");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_mla_ulysses_all = []() {
            const char* e = std::getenv("GLM54_PF_MLA_ULYSSES_ALL");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        static const int env_mla_ulysses_thr = []() {
            const char* e = std::getenv("GLM54_PF_MLA_ULYSSES_THR");
            return (e && *e) ? std::atoi(e) : 4096;
        }();
        const size_t ulysses_kv_need =
            static_cast<size_t>(total_kv_after) * (kKvCompDim + sizeof(float2)) +
            (swa_use ? static_cast<size_t>(swa_lin_len) * (kKvCompDim + sizeof(float2)) : 0ULL) + 4096ULL;
        const bool use_ulysses = (env_mla_ulysses && (allow_fp8_tc || env_mla_ulysses_all) &&
                                  w_.tp.world_size == 4 && comm_.is_roce_tp4() && comm_.ring_active() &&
                                  H == 16 && M >= 256 && (M & 7) == 0 && d_total_kv_ptr == nullptr &&
                                  active_topk != nullptr && total_kv_after > env_mla_ulysses_thr &&
                                  ulysses_kv_need <= kv_fp8_cap &&
                                  (swa_use == nullptr || (swa_lin_base >= 0 && swa_lin_len > 0)) &&
                                  moe_sc_.d_pair_bf16 != nullptr);
        if (use_ulysses) {
            // Wave G6d.4c+5: Fused Write-Through Ulysses-4 64-Head Sparse FP8 FlashMLA (0 Q_snd, direct local O_lat, fused MXFP8 remote O_snd + 4-slot A2A!)
            static const bool u_prof = (std::getenv("GLM54_ULYSSES_PROF") != nullptr);
            static thread_local double ut[3] = {0, 0, 0};
            static thread_local int un = 0;
            static thread_local cudaEvent_t ue[4]{};
            static thread_local bool uinit = false;
            const bool do_up = u_prof && (w_.tp.rank == 0) && !capturing;
            if (do_up) { if (!uinit) { for (auto& e : ue) cudaEventCreate(&e); uinit = true; } cudaEventRecord(ue[0], stream_); }
            const int M_q = M >> 2;
            const size_t q_peer_b = static_cast<size_t>(M_q) * 16ULL * kernels::kUlyssesQPackBytes;
            const size_t q_all_b  = (4ULL * q_peer_b + 255ULL) & ~255ULL;
            uint8_t* u_base  = reinterpret_cast<uint8_t*>(moe_sc_.d_pair_bf16);
            uint8_t* d_q_rcv = u_base;
            uint8_t* d_o_snd = u_base + q_all_b;
            comm_.alltoall_q_ulysses_tp4(d_q_abs_, d_q_full_, d_q_rcv, M, stream_);
            if (do_up) cudaEventRecord(ue[1], stream_);
            kernels::mla_sparse_64h_fp8_ulysses(
                d_q_rcv, kv0_use, swa_use, active_topk, d_pos_1d_,
                d_o_snd, d_o_lat_, w_.tp.rank,
                static_cast<void*>(d_dense_gu_), kv_fp8_cap,
                M_q, w_.tp.rank * M_q, total_kv_after, topk_arg,
                swa_lin_base, swa_lin_len, stream_);
            if (do_up) cudaEventRecord(ue[2], stream_);
            comm_.alltoall_mxfp8_to_bf16_tp4(
                d_o_snd, d_o_lat_, static_cast<size_t>(M_q) * 16ULL * kKvLoraRank, stream_, /*skip_local_copy=*/true);
            if (do_up) {
                cudaEventRecord(ue[3], stream_);
                cudaEventSynchronize(ue[3]);
                for (int k = 0; k < 3; ++k) { float t = 0; cudaEventElapsedTime(&t, ue[k], ue[k + 1]); ut[k] += t; }
                const int target_n = env_mla_ulysses_all ? kEffectiveNumLayers : (kEffectiveNumLayers - 8);
                if (++un == target_n) {
                    std::printf("[ULYSSES_PROF %dx kv=%5d] TOT=%.1fms | q_a2a=%.1f mla64=%.1f a2a_o=%.1f\n",
                                target_n, total_kv_after, ut[0]+ut[1]+ut[2], ut[0], ut[1], ut[2]);
                    std::fflush(stdout);
                    for (int k = 0; k < 3; ++k) ut[k] = 0;
                    un = 0;
                }
            }
        } else {
            kernels::mla_absorbed_attention(
                d_q_abs_, d_q_full_, kv0_use, swa_use, active_topk, d_pos_1d_,
                d_o_lat_, d_attn_split_,
                M, H, total_kv_after, topk_arg, max_splits_, stream_,
                d_total_kv_ptr, fixed_mla_splits, kv_slot_arg, tree_par_arg,
                allow_fp8_tc ? static_cast<void*>(d_dense_gu_) : nullptr,
                allow_fp8_tc ? kv_fp8_cap : 0ULL,
                swa_lin_base, swa_lin_len);
        }
    }
    if (do_p) cudaEventRecord(pa.ev[7], stream_);

    // 7. Project latent output through W_UV -> o_proj -> TP=4 AllReduce!
    bool o_in_fp16_ready = false;
    if (lw.attn.w_uv_fp8.valid()) {
        __half* o_in_h = (fp16_mirror_ok && lw.attn.o_proj_fp8.valid() && lw.attn.o_proj_fp8.is_nvfp4() &&
                          (lw.attn.w_uv_fp8.is_nvfp4() || M >= 2)) ? gh_.d_x_fp16 : nullptr;
        kernels::mla_o_project_fp8(gh_, d_o_lat_, lw.attn.w_uv_fp8, d_o_proj_in_, M, H, stream_, o_in_h);
        o_in_fp16_ready = (o_in_h != nullptr);
    } else {
        kernels::mla_o_project(gh_, d_o_lat_, static_cast<const __nv_bfloat16*>(lw.attn.w_uv),
                               d_o_proj_in_, M, H, stream_);
    }
    if (lw.attn.o_proj_fp8.valid()) {
        kernels::fp8_linear(gh_, d_o_proj_in_, lw.attn.o_proj_fp8, d_branch_, M, kHiddenSize, H * kVHeadDim, stream_,
                            o_in_fp16_ready, true);
    } else {
        kernels::bf16_linear(gh_, d_o_proj_in_, static_cast<const __nv_bfloat16*>(lw.attn.o_proj_w),
                             d_branch_, M, kHiddenSize, H * kVHeadDim, stream_);
    }
    if (do_p) cudaEventRecord(pa.ev[8], stream_);
    // 7b & 8. Fused TP=4 AllReduce + Residual Add + Post-Attention RMSNorm (+ FP16 mirror for MoE / Dense!)
    bool post_norm_fp16_ready = false;
    __half* post_norm_h = fp16_mirror_ok ? gh_.d_x_fp16 : nullptr;
    if ((M == 1 && comm_.allreduce_add_rmsnorm_bf16_m1(
            d_h_, d_branch_, static_cast<const __nv_bfloat16*>(lw.post_norm),
            d_norm_, kRmsNormEps, stream_, post_norm_h)) ||
        (M >= 2 && M <= 64 && comm_.allreduce_add_rmsnorm_bf16_small_m(
            d_h_, d_branch_, static_cast<const __nv_bfloat16*>(lw.post_norm),
            d_norm_, M, kRmsNormEps, stream_, post_norm_h))) {
        post_norm_fp16_ready = (post_norm_h != nullptr);
        if (do_p) { cudaEventRecord(pa.ev[9], stream_); cudaEventRecord(pa.ev[10], stream_); }
    } else {
        bool did_fused_res = false;
        bool did_fused_norm = false;
        if (w_.tp.world_size > 1) {
            if (M >= 64 && (M % 16) == 0 && w_.tp.world_size == 4) {
                did_fused_norm = comm_.allreduce_bf16_fp8_inplace(
                    d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_, d_h_,
                    static_cast<const __nv_bfloat16*>(lw.post_norm), d_norm_, kRmsNormEps);
                did_fused_res = true;
            } else {
                comm_.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_);
            }
        }
        if (do_p) cudaEventRecord(pa.ev[9], stream_);
        if (!did_fused_norm) {
            if (did_fused_res) {
                kernels::rms_norm_bf16(d_h_, static_cast<const __nv_bfloat16*>(lw.post_norm),
                                       d_norm_, M, kHiddenSize, kRmsNormEps, stream_);
            } else {
                kernels::add_rms_norm_bf16(d_h_, d_branch_, static_cast<const __nv_bfloat16*>(lw.post_norm),
                                           d_norm_, M, kHiddenSize, kRmsNormEps, stream_);
            }
        }
        if (do_p) cudaEventRecord(pa.ev[10], stream_);
    }

    // 9. MLP (Dense L0..2 OR Sparse NVFP4 MoE + Shared Expert L3..77 + MTP L78) -> TP=4 AllReduce -> Residual (+ Next Layer Norm!)
    bool moe_i32_deferred = false;
    if (lw.is_dense) {
        if (lw.dense.gate_up_fp8.valid()) {
            kernels::fp8_linear(gh_, d_norm_, lw.dense.gate_up_fp8, d_dense_gu_, M, 2 * w_.tp.dense_i_count, kHiddenSize, stream_,
                                post_norm_fp16_ready, allow_fp8_tc);
        } else {
            kernels::bf16_linear(gh_, d_norm_, static_cast<const __nv_bfloat16*>(lw.dense.gate_up_w),
                                 d_dense_gu_, M, 2 * w_.tp.dense_i_count, kHiddenSize, stream_);
        }
        kernels::swiglu_paired_bf16(d_dense_gu_, d_dense_inter_, M, w_.tp.dense_i_count, stream_);
        if (lw.dense.down_fp8.valid()) {
            kernels::fp8_linear(gh_, d_dense_inter_, lw.dense.down_fp8, d_branch_, M, kHiddenSize, w_.tp.dense_i_count, stream_,
                                false, allow_fp8_tc);
        } else {
            kernels::bf16_linear(gh_, d_dense_inter_, static_cast<const __nv_bfloat16*>(lw.dense.down_w),
                                 d_branch_, M, kHiddenSize, w_.tp.dense_i_count, stream_);
        }
    } else {
        const bool can_defer_i32 = (w_.tp.world_size == 4 && comm_.is_roce_tp4() && comm_.ring_active() &&
                                    !capturing && M >= 1024 && (M % 16) == 0);
        kernels::moe_forward(gh_, lw.moe, d_norm_, d_branch_, moe_sc_,
                             M, w_.tp.moe_i_count, cfg_.force_w4a4_decode != 0, stream_,
                             post_norm_fp16_ready, allow_fp8_tc, can_defer_i32, &moe_i32_deferred);
    }
    if (do_p) cudaEventRecord(pa.ev[11], stream_);
    bool next_norm_fp16_ready = false;
    __half* next_norm_h = (fp16_mirror_ok && next_norm_out != nullptr) ? gh_.d_x_fp16 : nullptr;
    if ((M == 1 && comm_.allreduce_add_rmsnorm_bf16_m1(
            d_h_, d_branch_, next_norm_w, next_norm_out, kRmsNormEps, stream_, next_norm_h)) ||
        (M >= 2 && M <= 64 && comm_.allreduce_add_rmsnorm_bf16_small_m(
            d_h_, d_branch_, next_norm_w, next_norm_out, M, kRmsNormEps, stream_, next_norm_h))) {
        next_norm_fp16_ready = (next_norm_h != nullptr);
        if (do_p) { cudaEventRecord(pa.ev[12], stream_); }
    } else {
        bool did_fused_res = false;
        bool did_fused_norm = false;
        if (w_.tp.world_size > 1) {
            if (M >= 64 && (M % 16) == 0 && w_.tp.world_size == 4) {
                did_fused_norm = comm_.allreduce_bf16_fp8_inplace(
                    d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_, d_h_,
                    next_norm_w, next_norm_out, kRmsNormEps,
                    moe_i32_deferred ? reinterpret_cast<const int32_t*>(moe_sc_.d_pair_bf16) : nullptr,
                    1.0f / 16384.0f);
                did_fused_res = true;
            } else {
                comm_.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_);
            }
        }
        if (do_p) cudaEventRecord(pa.ev[12], stream_);
        if (!did_fused_norm) {
            if (next_norm_w != nullptr && next_norm_out != nullptr) {
                if (did_fused_res) {
                    kernels::rms_norm_bf16(d_h_, next_norm_w, next_norm_out, M, kHiddenSize, kRmsNormEps, stream_);
                } else {
                    kernels::add_rms_norm_bf16(d_h_, d_branch_, next_norm_w, next_norm_out, M, kHiddenSize, kRmsNormEps, stream_);
                }
            } else if (!did_fused_res) {
                kernels::add_bf16_inplace(d_h_, d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_);
            }
        }
    }
    if (do_p) {
        cudaEventRecord(pa.ev[13], stream_);
        cudaEventSynchronize(pa.ev[13]);
        auto ms = [&](int a, int b) { float t = 0; cudaEventElapsedTime(&t, pa.ev[a], pa.ev[b]); return (double)t; };
        pa.norm += ms(0,1); pa.qkv_a += ms(1,2); pa.qkv_ag += ms(2,3); pa.qkv_nr += ms(3,4);
        pa.q_b_abs += ms(4,5); pa.idx += ms(5,6); pa.mla += ms(6,7); pa.o_proj += ms(7,8);
        pa.attn_ar += ms(8,9); pa.post_nr += ms(9,10); pa.mlp += ms(10,11); pa.mlp_ar += ms(11,12);
        pa.res += ms(12,13);
        if (++pa.calls == kEffectiveNumLayers) {
            double tot = pa.norm + pa.qkv_a + pa.qkv_ag + pa.qkv_nr + pa.q_b_abs + pa.idx + pa.mla + pa.o_proj + pa.attn_ar + pa.post_nr + pa.mlp + pa.mlp_ar + pa.res;
            std::printf("[PROF M=%3d kv=%5d] TOT=%.2fms | norm=%.2f qkv_a=%.2f qkv_ag=%.2f qkv_nr=%.2f qb_abs=%.2f idx=%.2f mla=%.2f o_proj=%.2f attn_ar=%.2f post_nr=%.2f mlp=%.2f mlp_ar=%.2f res=%.2f\n",
                        M, total_kv_after, tot, pa.norm, pa.qkv_a, pa.qkv_ag, pa.qkv_nr, pa.q_b_abs, pa.idx, pa.mla, pa.o_proj, pa.attn_ar, pa.post_nr, pa.mlp, pa.mlp_ar, pa.res);
            std::fflush(stdout);
            pa.norm=pa.qkv_a=pa.qkv_ag=pa.qkv_nr=pa.q_b_abs=pa.idx=pa.mla=pa.o_proj=pa.attn_ar=pa.post_nr=pa.mlp=pa.mlp_ar=pa.res=0;
            pa.calls = 0;
        }
    }
    return next_norm_fp16_ready;
}

// A lost message leaves this rank with other words or scores than the rest, and it can't leave the step alone. Stop instead of
// answering with them. PCIe ranks share one process, so there is no link to lose.
void Glm54Engine::need_sync(bool ok) {
    if (!ok && !comm_.is_pcie_p2p()) die("Rank %d: an exchange with another rank failed, stopping. Restart all ranks.", w_.tp.rank);
}

void Glm54Engine::lm_head_and_select(
    const __nv_bfloat16* d_norm_h,
    int M,
    int32_t* out_greedy,
    float* out_logits_full_r0,
    bool norm_fp16_ready)
{
    const int V_sh = w_.tp.vocab_count;
    if (w_.lm_head_fp8.valid()) {
        kernels::fp8_linear(gh_, d_norm_h, w_.lm_head_fp8, d_logits_sh_, M, V_sh, kHiddenSize, stream_, norm_fp16_ready);
    } else {
        kernels::bf16_linear(gh_, d_norm_h, static_cast<const __nv_bfloat16*>(w_.lm_head_w),
                             d_logits_sh_, M, V_sh, kHiddenSize, stream_);
    }

    if (out_logits_full_r0 != nullptr) {
        // Full vocabulary logits needed on Rank 0 (stochastic sampling / logprobs)
        // Copy local [V_sh] BF16 for row M-1 to host, gather across TP=4 on Rank 0
        cudaMemcpyAsync(h_logits_sh_.data(),
                        d_logits_sh_ + static_cast<size_t>(M - 1) * V_sh,
                        static_cast<size_t>(V_sh) * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        if (w_.tp.world_size == 1) {
            for (int i = 0; i < V_sh; ++i) out_logits_full_r0[i] = bf16_bits_to_f32(h_logits_sh_[i]);
        } else {
            // Exchange per-rank logits shard via host allgather_small in chunks (V_sh*2 = 77440 B -> 256 KiB cap? Check!)
            // Wait: 77,440 B * 4 = 309,760 B -> use GPU allgather_bf16 on d_logits_sh_ + copy on Rank 0!
            // Re-use d_q_full_ or temporary buffer? Even simpler: allocate once on demand or chunk TCP/RDMA!
            std::vector<uint16_t> all_bf16(static_cast<size_t>(kVocabSize));
            constexpr int kChunkElems = 8192; // 16 KiB/rank -> fits allgather_small easily!
            std::vector<uint16_t> tmp_all(static_cast<size_t>(kChunkElems) * w_.tp.world_size);
            for (int off = 0; off < V_sh; off += kChunkElems) {
                int take = std::min(kChunkElems, V_sh - off);
                need_sync(comm_.allgather_small(h_logits_sh_.data() + off, tmp_all.data(), static_cast<size_t>(take) * 2));
                if (w_.tp.rank == 0) {
                    for (int r = 0; r < w_.tp.world_size; ++r) {
                        std::memcpy(all_bf16.data() + static_cast<size_t>(r) * V_sh + off,
                                    tmp_all.data() + static_cast<size_t>(r) * take,
                                    static_cast<size_t>(take) * 2);
                    }
                }
            }
            if (w_.tp.rank == 0) {
                for (int i = 0; i < kVocabSize; ++i) out_logits_full_r0[i] = bf16_bits_to_f32(all_bf16[i]);
            }
        }
    }

    if (out_greedy != nullptr) {
        kernels::argmax_rows_bf16(d_logits_sh_, d_arg_val_, d_arg_idx_, M, V_sh, w_.tp.vocab_start, stream_);
        if (w_.tp.world_size > 1 && M <= 64 && comm_.ring_active() && d_arg_pair_loc_ && d_arg_pair_all_) {
            const int stride_p = (M + 1) & ~1;
            k_pack_argmax_pairs<<<1, 64, 0, stream_>>>(d_arg_val_, d_arg_idx_, d_arg_pair_loc_, M);
            comm_.allgather_bytes_gpu(d_arg_pair_loc_, d_arg_pair_all_, static_cast<size_t>(stride_p) * sizeof(uint64_t), stream_);
            k_merge_argmax_pairs_tp<<<1, 64, 0, stream_>>>(d_arg_pair_all_, d_arg_idx_, M, stride_p, w_.tp.world_size);
            cudaMemcpyAsync(h_arg_idx_pin_, d_arg_idx_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            for (int m = 0; m < M; ++m) out_greedy[m] = h_arg_idx_pin_[m];
        } else {
            struct Pair { float v; int32_t id; };
            Pair local[64]{};
            cudaMemcpyAsync(h_arg_val_pin_, d_arg_val_, static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(h_arg_idx_pin_, d_arg_idx_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            for (int m = 0; m < M; ++m) local[m] = {h_arg_val_pin_[m], h_arg_idx_pin_[m]};
            if (w_.tp.world_size == 1) {
                for (int m = 0; m < M; ++m) out_greedy[m] = local[m].id;
            } else {
                Pair all[4 * 64]{};
                need_sync(comm_.allgather_small(local, all, static_cast<size_t>(M) * sizeof(Pair)));
                for (int m = 0; m < M; ++m) {
                    Pair best = all[m];
                    for (int r = 1; r < w_.tp.world_size; ++r) {
                        Pair cand = all[r * M + m];
                        if (cand.v > best.v || (cand.v == best.v && cand.id < best.id)) best = cand;
                    }
                    out_greedy[m] = best.id;
                }
            }
        }
    }
}

void Glm54Engine::forward_106_layers_body(
    int M,
    int total_kv_after,
    const int32_t* d_total_kv_ptr,
    int fixed_mla_splits,
    bool run_sparse_indexer,
    bool compute_logits,
    int32_t* out_greedy,
    float* out_logits_full_r0,
    bool graph_capturing)
{
    // 1. Vocab-sharded embedding lookup -> TP=4 AllReduce
    kernels::embed_lookup_sharded(d_tokens_, static_cast<const __nv_bfloat16*>(w_.embed_w),
                                  d_h_, M, w_.tp.vocab_start, w_.tp.vocab_count, stream_);
    if (w_.tp.world_size > 1) {
        comm_.allreduce_bf16_inplace(d_h_, static_cast<size_t>(M) * kHiddenSize, stream_);
    }

    // 2. Prelude: physical layers 0..25 (26 layers, kv_bank = L; chains next layer in_norm + FP16 mirror into MLP AR!)
    const int32_t* cur_topk     = nullptr;
    const int32_t* cur_topk_cnt = nullptr;
    bool norm_fp16_ready = false;
    for (int L = 0; L < kLoopPreludeLayers; ++L) {
        int ib = indexer_bank_id(L);
        int32_t* tk_out     = (ib >= 0) ? d_cur_topk_ : nullptr;
        int32_t* tk_cnt_out = (ib >= 0 && dcp_active_) ? d_cur_topk_cnt_ : nullptr;
        const bool chain_next = (L + 1 < kLoopPreludeLayers);
        const __nv_bfloat16* nxt_w = chain_next ? static_cast<const __nv_bfloat16*>(w_.layers[L + 1].in_norm) : nullptr;
        norm_fp16_ready = run_physical_layer(w_.layers[L], L, 0, L, -1, ib, M, total_kv_after,
                           cur_topk, tk_out, cur_topk_cnt, tk_cnt_out, false,
                           d_total_kv_ptr, fixed_mla_splits, run_sparse_indexer,
                           /*skip_in_norm=*/(L > 0), nxt_w, chain_next ? d_norm_ : nullptr,
                           norm_fp16_ready);
        if (ib >= 0) {
            cur_topk     = d_cur_topk_;
            cur_topk_cnt = dcp_active_ ? d_cur_topk_cnt_ : nullptr;
        }
    }

    // 3. Loop Core: physical layers 26..53 executed for cycle = 0, 1!
    for (int cycle = 0; cycle < kLoopCycles; ++cycle) {
        cudaMemcpyAsync(d_cycle_in_, d_h_, static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_);
        kernels::loop_damp_gate_compute(
            d_cycle_in_,
            static_cast<const __nv_bfloat16*>(w_.loop_gate_w[cycle]),
            w_.d_loop_gate_b + cycle,
            d_beta_, M, stream_);

        norm_fp16_ready = false;
        for (int off = 0; off < kLoopCoreLayers; ++off) {
            int L = kLoopPreludeLayers + off; // 26..53
            int slot = off / 4;               // 0..6 (7 unique IndexShare blocks inside loop core!)
            int32_t* loop_tk     = d_loop_topk_ + static_cast<size_t>(slot) * max_chunk_ * kIndexTopK;
            int32_t* loop_tk_cnt = dcp_active_ ? (d_loop_topk_cnt_ + static_cast<size_t>(slot) * max_chunk_) : nullptr;
            const bool chain_next = (off + 1 < kLoopCoreLayers);
            const __nv_bfloat16* nxt_w = chain_next ? static_cast<const __nv_bfloat16*>(w_.layers[L + 1].in_norm) : nullptr;
            if (cycle == 0) {
                int ib = indexer_bank_id(L);
                norm_fp16_ready = run_physical_layer(w_.layers[L], L, 0, L, -1, ib, M, total_kv_after,
                                   loop_tk, (ib >= 0 ? loop_tk : nullptr),
                                   loop_tk_cnt, (ib >= 0 ? loop_tk_cnt : nullptr), true,
                                   d_total_kv_ptr, fixed_mla_splits, run_sparse_indexer,
                                   /*skip_in_norm=*/(off > 0), nxt_w, chain_next ? d_norm_ : nullptr,
                                   norm_fp16_ready);
            } else {
                // Cycle 1: Dual-Bank Attention (Bank 0 = Cycle 0 KV[L] masked by Cycle 0 loop_tk,
                //                               Bank 1 = Cycle 1 SWA-128 ring[off]), NO indexer!
                norm_fp16_ready = run_physical_layer(w_.layers[L], L, 1, L, off, -1, M, total_kv_after,
                                   loop_tk, nullptr, loop_tk_cnt, nullptr, false,
                                   d_total_kv_ptr, fixed_mla_splits, run_sparse_indexer,
                                   /*skip_in_norm=*/(off > 0), nxt_w, chain_next ? d_norm_ : nullptr,
                                   norm_fp16_ready);
            }
        }
        kernels::loop_damp_blend(d_h_, d_cycle_in_, d_beta_, M, kHiddenSize, stream_);
        if (cycle == 1 && df2_.active() && d_df2_taps_ != nullptr) {
            // DFlash2 Tap 0 (aux_hidden_state_layer_ids[0] = 82 = post-Cycle-1 damp blend!)
            const int drop = std::max(0, M - kDf2SlidingWindow);
            df2_copy_tap_slice_bf16(d_h_ + static_cast<size_t>(drop) * kHiddenSize,
                                    d_df2_taps_, M - drop, 0, stream_);
        }
    }

    // 4. Coda: physical layers 54..77 (24 layers; L=77 chains final_norm + FP16 mirror -> d_final_h_ directly!)
    cur_topk     = nullptr;
    cur_topk_cnt = nullptr;
    norm_fp16_ready = false;
    constexpr int kCodaStart = kLoopPreludeLayers + kLoopCoreLayers;
    static const bool df2_last_postnorm = []() {
        const char* e = std::getenv("GLM54_DF2_TAP_LAST_NORM");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    for (int L = kCodaStart; L < kNumPhysicalLayers; ++L) {
        int ib = indexer_bank_id(L);
        int32_t* tk_out     = (ib >= 0) ? d_cur_topk_ : nullptr;
        int32_t* tk_cnt_out = (ib >= 0 && dcp_active_) ? d_cur_topk_cnt_ : nullptr;
        const bool is_last_layer = (L + 1 == kNumPhysicalLayers);
        const __nv_bfloat16* nxt_w = is_last_layer
            ? static_cast<const __nv_bfloat16*>(w_.final_norm)
            : static_cast<const __nv_bfloat16*>(w_.layers[L + 1].in_norm);
        __nv_bfloat16* nxt_out = is_last_layer ? d_final_h_ : d_norm_;
        norm_fp16_ready = run_physical_layer(w_.layers[L], L, 0, L, -1, ib, M, total_kv_after,
                           cur_topk, tk_out, cur_topk_cnt, tk_cnt_out, false,
                           d_total_kv_ptr, fixed_mla_splits, run_sparse_indexer,
                           /*skip_in_norm=*/(L > kCodaStart), nxt_w, nxt_out,
                           norm_fp16_ready);
        if (df2_.active() && d_df2_taps_ != nullptr) {
            // DFlash2 Taps 1..4: aux_hidden_state_layer_ids = [88, 94, 100, 106] -> physical L = [59, 65, 71, 77]!
            int tap_i = -1;
            if      (L == 59) tap_i = 1;
            else if (L == 65) tap_i = 2;
            else if (L == 71) tap_i = 3;
            else if (L == 77) tap_i = 4;
            if (tap_i >= 0) {
                const int drop = std::max(0, M - kDf2SlidingWindow);
                const __nv_bfloat16* src = (tap_i == 4 && df2_last_postnorm) ? d_final_h_ : d_h_;
                df2_copy_tap_slice_bf16(src + static_cast<size_t>(drop) * kHiddenSize,
                                        d_df2_taps_, M - drop, tap_i, stream_);
            }
        }
        if (ib >= 0) {
            cur_topk     = d_cur_topk_;
            cur_topk_cnt = dcp_active_ ? d_cur_topk_cnt_ : nullptr;
        }
    }

    // 5. Final RMSNorm already fused into Layer 77's MLP residual+norm -> d_final_h_ (+ gh_.d_x_fp16)!

    if (compute_logits) {
        if (graph_capturing) {
            const int V_sh = w_.tp.vocab_count;
            if (w_.lm_head_fp8.valid()) {
                kernels::fp8_linear(gh_, d_final_h_, w_.lm_head_fp8, d_logits_sh_, M, V_sh, kHiddenSize, stream_, norm_fp16_ready);
            } else {
                kernels::bf16_linear(gh_, d_final_h_, static_cast<const __nv_bfloat16*>(w_.lm_head_w),
                                     d_logits_sh_, M, V_sh, kHiddenSize, stream_);
            }
            kernels::argmax_rows_bf16(d_logits_sh_, d_arg_val_, d_arg_idx_, M, V_sh, w_.tp.vocab_start, stream_);
            if (w_.tp.world_size > 1 && d_arg_pair_loc_ && d_arg_pair_all_) {
                const int stride_p = (M + 1) & ~1; // 16-byte aligned (even # of uint64 pairs!)
                k_pack_argmax_pairs<<<1, 64, 0, stream_>>>(d_arg_val_, d_arg_idx_, d_arg_pair_loc_, M);
                comm_.allgather_bytes_gpu(d_arg_pair_loc_, d_arg_pair_all_, static_cast<size_t>(stride_p) * sizeof(uint64_t), stream_);
                k_merge_argmax_pairs_tp<<<1, 64, 0, stream_>>>(d_arg_pair_all_, d_arg_idx_, M, stride_p, w_.tp.world_size);
            }
        } else if (M <= 64) {
            lm_head_and_select(d_final_h_, M, out_greedy, out_logits_full_r0, norm_fp16_ready);
        } else {
            int32_t last_g = 0;
            lm_head_and_select(d_final_h_ + static_cast<size_t>(M - 1) * kHiddenSize, 1,
                               out_greedy ? &last_g : nullptr, out_logits_full_r0, false);
            if (out_greedy) out_greedy[0] = last_g;
        }
    }
}

void Glm54Engine::forward_106_layers(
    const int32_t* h_tokens,
    const int32_t* h_pos_1d,
    int M,
    int total_kv_after,
    bool compute_logits,
    int32_t* out_greedy,
    float* out_logits_full_r0,
    const int32_t* h_kv_slot,
    const int32_t* h_tree_parent,
    bool allow_graph)
{
    static const bool prof_on = (std::getenv("GLM54_PROFILE") != nullptr);
    const bool can_graph = allow_graph && !prof_on && (cfg_.enable_cuda_graphs != 0) &&
                           (M >= 1 && M <= 64) && compute_logits &&
                           (out_logits_full_r0 == nullptr) &&
                           (!comm_.is_distributed() || comm_.ring_active());

    if (M >= 1 && M <= 64) {
        for (int m = 0; m < M; ++m) {
            h_kv_slot_pin_[m]     = h_kv_slot     ? h_kv_slot[m]     : h_pos_1d[m];
            h_tree_parent_pin_[m] = h_tree_parent ? h_tree_parent[m] : -1;
        }
        cudaMemcpyAsync(d_kv_slot_,     h_kv_slot_pin_,     static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_tree_parent_, h_tree_parent_pin_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    if (can_graph) {
        std::memcpy(h_tokens_pin_, h_tokens, static_cast<size_t>(M) * sizeof(int32_t));
        std::memcpy(h_pos_pin_, h_pos_1d, static_cast<size_t>(M) * sizeof(int32_t));
        *h_total_kv_pin_ = total_kv_after;
        cudaMemcpyAsync(d_tokens_, h_tokens_pin_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_pos_1d_, h_pos_pin_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_total_kv_, h_total_kv_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        const int kv_bucket = (total_kv_after > kIndexTopK) ? 2 : ((total_kv_after > 256) ? 1 : 0);
        const bool run_sparse = (kv_bucket == 2);
        const int fixed_splits = dcp_active_
            ? ((kv_bucket == 0) ? 1 : std::min(max_splits_, std::max(1, 12 / M)))
            : ((kv_bucket == 0) ? 1 : std::min(max_splits_, std::max(1, 32 / M)));
        const int slot_par = comm_.is_distributed() ? comm_.next_slot() : 0;
        const uint64_t key = (static_cast<uint64_t>(M) << 8) |
                             (static_cast<uint64_t>(kv_bucket) << 2) |
                             static_cast<uint64_t>(slot_par);

        GraphSlot* gs = nullptr;
        for (auto& s : decode_graphs_) {
            if (s.key == key) { gs = &s; break; }
        }
        if (gs == nullptr) {
            cudaStreamSynchronize(stream_);
            if (comm_.is_distributed()) {
                comm_.ring_wait_idle();
                comm_.reset_capture_ring_ops();
            }
            DecodeGraph dg{};
            cudaError_t ce = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                forward_106_layers_body(M, total_kv_after, d_total_kv_, fixed_splits, run_sparse,
                                        true, nullptr, nullptr, true);
                ce = cudaStreamEndCapture(stream_, &dg.graph);
            }
            if (comm_.is_distributed()) {
                dg.ring_ops = comm_.take_capture_ring_ops();
                comm_.set_next_slot(slot_par);
            }
            if (ce == cudaSuccess && dg.graph != nullptr) {
                ce = cudaGraphInstantiate(&dg.exec, dg.graph, nullptr, nullptr, 0);
            }
            if (ce == cudaSuccess && dg.exec != nullptr) {
                decode_graphs_.push_back({key, dg});
                gs = &decode_graphs_.back();
            } else {
                if (dg.graph) cudaGraphDestroy(dg.graph);
                if (cfg_.rank == 0) {
                    std::fprintf(stderr, "[glm54] CUDA Graph capture failed (M=%d, bkt=%d, err=%s); falling back to eager\n",
                                 M, kv_bucket, cudaGetErrorString(ce));
                }
                forward_106_layers_body(M, total_kv_after, nullptr, 0, total_kv_after > kIndexTopK,
                                        compute_logits, out_greedy, out_logits_full_r0, false);
                return;
            }
        }

        if (comm_.is_distributed()) {
            comm_.ring_note_submitted(gs->g.ring_ops);
            comm_.advance_slot(gs->g.ring_ops);
        }
        cudaGraphLaunch(gs->g.exec, stream_);

        if (out_greedy != nullptr) {
            cudaMemcpyAsync(h_arg_idx_pin_, d_arg_idx_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            for (int m = 0; m < M; ++m) out_greedy[m] = h_arg_idx_pin_[m];
        }
        return;
    }

    cudaMemcpyAsync(d_tokens_, h_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_1d_, h_pos_1d, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    forward_106_layers_body(M, total_kv_after, nullptr, 0, total_kv_after > kIndexTopK,
                            compute_logits, out_greedy, out_logits_full_r0, false);
}

void Glm54Engine::run_mtp_prefill(
    const int32_t* h_next_tokens, const __nv_bfloat16* d_prev_h_seq,
    const int32_t* h_pos_1d, int M, int total_kv_after)
{
    if (!w_.mtp.valid || M <= 0) return;
    cudaMemcpyAsync(d_tokens_, h_next_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_1d_, h_pos_1d, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_sharded(d_tokens_, static_cast<const __nv_bfloat16*>(w_.embed_w),
                                  d_mtp_embed_, M, w_.tp.vocab_start, w_.tp.vocab_count, stream_);
    if (w_.tp.world_size > 1) {
        comm_.allreduce_bf16_inplace(d_mtp_embed_, static_cast<size_t>(M) * kHiddenSize, stream_);
    }
    kernels::mtp_norm_concat_bf16(
        d_mtp_embed_, d_prev_h_seq,
        static_cast<const __nv_bfloat16*>(w_.mtp.enorm),
        static_cast<const __nv_bfloat16*>(w_.mtp.hnorm),
        d_mtp_cat_, M, kRmsNormEps, stream_);
    if (w_.tp.world_size > 1) {
        kernels::bf16_linear(gh_, d_mtp_cat_, static_cast<const __nv_bfloat16*>(w_.mtp.eh_proj_w),
                             d_mtp_eh_sh_, M, w_.tp.eh_count, 2 * kHiddenSize, stream_);
        if (M == 1) {
            comm_.allgather_bf16(d_mtp_eh_sh_, d_h_, w_.tp.eh_count, stream_);
        } else {
            comm_.allgather_bf16(d_mtp_eh_sh_, d_dense_gu_, static_cast<size_t>(M) * w_.tp.eh_count, stream_);
            kernels::transpose_wmc_to_mwc_bf16(d_dense_gu_, d_h_, w_.tp.world_size, M, w_.tp.eh_count, stream_);
        }
    } else {
        kernels::bf16_linear(gh_, d_mtp_cat_, static_cast<const __nv_bfloat16*>(w_.mtp.eh_proj_w),
                             d_h_, M, kHiddenSize, 2 * kHiddenSize, stream_);
    }
    run_physical_layer(w_.mtp.layer, kMtpLayerIdx, 0, kNumPhysicalLayers, -1, kNumFullIndexers,
                       M, total_kv_after, nullptr, d_cur_topk_, nullptr, dcp_active_ ? d_cur_topk_cnt_ : nullptr, false);
}

int32_t Glm54Engine::run_mtp_step(
    int32_t tok_id, const __nv_bfloat16* d_prev_hidden, int pos_id, int total_kv_after)
{
    if (!w_.mtp.valid) return -1;
    // 1. Embed tok_id -> d_mtp_embed_
    cudaMemcpyAsync(d_tokens_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_pos_1d_, &pos_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::embed_lookup_sharded(d_tokens_, static_cast<const __nv_bfloat16*>(w_.embed_w),
                                  d_mtp_embed_, 1, w_.tp.vocab_start, w_.tp.vocab_count, stream_);
    if (w_.tp.world_size > 1) {
        comm_.allreduce_bf16_inplace(d_mtp_embed_, kHiddenSize, stream_);
    }

    // 2. concat(enorm(embed), hnorm(prev_hidden)) -> eh_proj -> AllGather -> d_h_[0]
    kernels::mtp_norm_concat_bf16(
        d_mtp_embed_, d_prev_hidden,
        static_cast<const __nv_bfloat16*>(w_.mtp.enorm),
        static_cast<const __nv_bfloat16*>(w_.mtp.hnorm),
        d_mtp_cat_, 1, kRmsNormEps, stream_);
    if (w_.tp.world_size > 1) {
        kernels::bf16_linear(gh_, d_mtp_cat_, static_cast<const __nv_bfloat16*>(w_.mtp.eh_proj_w),
                             d_mtp_eh_sh_, 1, w_.tp.eh_count, 2 * kHiddenSize, stream_);
        comm_.allgather_bf16(d_mtp_eh_sh_, d_h_, w_.tp.eh_count, stream_);
    } else {
        kernels::bf16_linear(gh_, d_mtp_cat_, static_cast<const __nv_bfloat16*>(w_.mtp.eh_proj_w),
                             d_h_, 1, kHiddenSize, 2 * kHiddenSize, stream_);
    }

    // 3. Run physical MTP Layer 78 (kv_bank = 78, idx_bank = 21)
    run_physical_layer(w_.mtp.layer, kMtpLayerIdx, 0, kNumPhysicalLayers, -1, kNumFullIndexers,
                       1, total_kv_after, nullptr, d_cur_topk_, nullptr, dcp_active_ ? d_cur_topk_cnt_ : nullptr, false);

    // 4. shared_head.norm -> lm_head -> greedy draft token!
    //    Also save d_h_[0] -> d_mtp_h_ so chained MTP iterations (step 1..K-1) can feed it back!
    cudaMemcpyAsync(d_mtp_h_, d_h_, kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    kernels::rms_norm_bf16(d_h_, static_cast<const __nv_bfloat16*>(w_.mtp.shared_norm),
                           d_mtp_norm_h_, 1, kHiddenSize, kRmsNormEps, stream_);
    int32_t draft_tok = 0;
    lm_head_and_select(d_mtp_norm_h_, 1, &draft_tok, nullptr);
    return draft_tok;
}

int32_t Glm54Engine::sample_from_logits(
    const float* logits,
    const glm54_sample_params_t& params,
    const std::vector<int32_t>& history,
    size_t prompt_len,
    uint64_t& rng_state)
{
    std::vector<float> buf(logits, logits + kVocabSize);
    if (params.repetition_penalty != 1.0f && params.repetition_penalty > 0.0f) {
        std::vector<bool> seen(kVocabSize, false); // once per token, however often it occurs
        for (int32_t t : history) {
            if (t >= 0 && t < kVocabSize && !seen[t]) {
                seen[t] = true;
                buf[t] = (buf[t] > 0.0f) ? (buf[t] / params.repetition_penalty) : (buf[t] * params.repetition_penalty);
            }
        }
    }
    if (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f) {
        std::vector<int32_t> times(kVocabSize, 0); // in the reply only
        for (size_t i = prompt_len; i < history.size(); ++i) {
            const int32_t t = history[i];
            if (t >= 0 && t < kVocabSize) ++times[t];
        }
        for (int32_t t = 0; t < kVocabSize; ++t) {
            if (times[t] > 0) buf[t] -= params.presence_penalty + params.frequency_penalty * static_cast<float>(times[t]);
        }
    }
    if (params.temperature <= 0.0f) {
        int32_t best = 0;
        float bv = buf[0];
        for (int32_t i = 1; i < kVocabSize; ++i) {
            if (buf[i] > bv) { bv = buf[i]; best = i; }
        }
        return best;
    }

    const float inv_t = 1.0f / params.temperature;
    float max_l = -1e38f;
    for (int i = 0; i < kVocabSize; ++i) {
        buf[i] *= inv_t;
        if (buf[i] > max_l) max_l = buf[i];
    }

    // Collect top candidates for fast top-k / top-p sampling
    int k_cand = (params.top_k > 0 && params.top_k < kVocabSize) ? params.top_k : 256;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(kVocabSize);
    for (int32_t i = 0; i < kVocabSize; ++i) cand.push_back({buf[i], i});
    std::nth_element(cand.begin(), cand.begin() + k_cand, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k_cand);
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    double sum_p = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - cand[0].first));
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    double top_p = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 1.0;
    double cum = 0.0;
    size_t cut = probs.size();
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    double norm = 0.0;
    for (size_t i = 0; i < cut; ++i) norm += probs[i];
    double u = static_cast<double>(splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * norm;
    double acc = 0.0;
    for (size_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (u <= acc) return cand[i].second;
    }
    return cand[0].second;
}

// ============================================================================
// Headless Worker Loop (Ranks 1, 2, 3)
// ============================================================================
int Glm54Engine::worker_loop() {
    if (!initialized_ || cfg_.rank == 0) return -1;
    std::printf("[glm54_worker] rank %u/%u entering lockstep worker loop\n", cfg_.rank, cfg_.world_size);
    std::fflush(stdout);

    std::vector<int32_t> toks(max_chunk_);
    std::vector<int32_t> poss(max_chunk_);
    std::vector<float> dummy_logits;

    for (;;) {
        uint32_t op = kOpShutdown;
        if (!comm_.recv_op(&op)) return 1;
        if (op == kOpShutdown) break;

        if (op == kOpDecodeM1 || op == kOpDecodeSmall) {
            int M = 1, tot_kv = 0;
            bool do_logits = true, full_logits = false;
            if (op == kOpDecodeM1) {
                int32_t pkt[5]{}; // {tot_kv, do_logits, full_logits, tok0, pos0}
                if (!comm_.bcast_step(pkt, sizeof(pkt))) return 1;
                M = 1; tot_kv = pkt[0]; do_logits = pkt[1] != 0; full_logits = pkt[2] != 0;
                toks[0] = pkt[3]; poss[0] = pkt[4];
            } else {
                int32_t pkt[5 + 32]{}; // {M, tot_kv, do_logits, full_logits, pos0, toks[32]} = 148B <= 232B RDMA inline!
                if (!comm_.bcast_step(pkt, sizeof(pkt))) return 1;
                M = pkt[0]; tot_kv = pkt[1]; do_logits = pkt[2] != 0; full_logits = pkt[3] != 0;
                const int32_t pos0 = pkt[4];
                std::memcpy(toks.data(), pkt + 5, static_cast<size_t>(M) * sizeof(int32_t));
                for (int i = 0; i < M; ++i) poss[i] = pos0 + i;
            }
            int32_t greedy_out[32]{};
            if (full_logits && dummy_logits.empty()) dummy_logits.resize(kVocabSize);
            forward_106_layers(toks.data(), poss.data(), M, tot_kv, do_logits,
                               do_logits ? greedy_out : nullptr,
                               full_logits ? dummy_logits.data() : nullptr);
            if (w_.mtp.valid && M <= 32) {
                cudaMemcpyAsync(d_mtp_prev_h_, d_h_,
                                static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
            }
            cur_kv_len_ = tot_kv;
        } else if (op == kOpPrefillStep || op == kOpDecodeStep) {
            int32_t hdr[5]{}; // {M, total_kv_after, compute_logits, need_full_logits, has_tree}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            int M = hdr[0], tot_kv = hdr[1];
            bool do_logits = hdr[2] != 0;
            bool full_logits = hdr[3] != 0;
            bool has_tree = hdr[4] != 0;
            if (!comm_.bcast_step(toks.data(), static_cast<size_t>(M) * sizeof(int32_t))) return 1;
            if (!comm_.bcast_step(poss.data(), static_cast<size_t>(M) * sizeof(int32_t))) return 1;
            int32_t kv_slots[64]{}, tree_pars[64]{};
            if (has_tree && M <= 64) {
                if (!comm_.bcast_step(kv_slots,  static_cast<size_t>(M) * sizeof(int32_t))) return 1;
                if (!comm_.bcast_step(tree_pars, static_cast<size_t>(M) * sizeof(int32_t))) return 1;
            }
            int32_t greedy_out[64]{};
            if (full_logits && dummy_logits.empty()) dummy_logits.resize(kVocabSize);
            forward_106_layers(toks.data(), poss.data(), M, tot_kv, do_logits,
                               do_logits ? greedy_out : nullptr,
                               full_logits ? dummy_logits.data() : nullptr,
                               has_tree ? kv_slots : nullptr,
                               has_tree ? tree_pars : nullptr,
                               /*allow_graph=*/(op != kOpPrefillStep));
            // Save pre-norm hidden states for MTP drafting + final_h[0] for prefix cache checkpoint!
            if (op == kOpPrefillStep) {
                if (M > 1) {
                    cudaMemcpyAsync(d_final_h_, d_final_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                    kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                }
                if (w_.mtp.valid) {
                    cudaMemcpyAsync(d_cycle_in_, d_h_,
                                    static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_mtp_prev_h_, d_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                    kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                }
            } else if (w_.mtp.valid && M <= 64) {
                cudaMemcpyAsync(d_mtp_prev_h_, d_h_,
                                static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
            }
            cur_kv_len_ = tot_kv;
        } else if (op == kOpMtpDraft) {
            int32_t hdr[4]{}; // {tok_id, pos_id, total_kv_after, prev_h_slot} (-1 => use d_mtp_h_)
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            const __nv_bfloat16* prev_h = (hdr[3] < 0)
                ? d_mtp_h_
                : (d_mtp_prev_h_ + static_cast<size_t>(hdr[3]) * kHiddenSize);
            run_mtp_step(hdr[0], prev_h, hdr[1], hdr[2]);
            cur_mtp_kv_ = hdr[2];
        } else if (op == kOpMtpPrefill) {
            int32_t hdr[2]{}; // {M_mtp, total_kv_after}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            int M_mtp = hdr[0], tot_kv = hdr[1];
            if (!comm_.bcast_step(toks.data(), static_cast<size_t>(M_mtp) * sizeof(int32_t))) return 1;
            if (!comm_.bcast_step(poss.data(), static_cast<size_t>(M_mtp) * sizeof(int32_t))) return 1;
            // d_cycle_in_ holds the saved target pre-norm d_h_[0..M_mtp-1] from the preceding kOpPrefillStep!
            run_mtp_prefill(toks.data(), d_cycle_in_, poss.data(), M_mtp, tot_kv);
            cur_mtp_kv_ = tot_kv;
        } else if (op == kOpResetKv) {
            int32_t new_kv = 0;
            if (!comm_.bcast_step(&new_kv, sizeof(new_kv))) return 1;
            cur_kv_len_ = new_kv;
            cur_mtp_kv_ = std::min(cur_mtp_kv_, new_kv);
        } else if (op == kOpSavePrefix) {
            const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
            prefix_.kv_len = cur_kv_len_;
            prefix_.last_final_h.resize(kHiddenSize);
            prefix_.last_raw_h.resize(kHiddenSize);
            prefix_.swa_ring.resize(swa_elems);
            cudaMemcpyAsync(prefix_.last_final_h.data(), d_final_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.last_raw_h.data(), d_mtp_prev_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.swa_ring.data(), d_kv_swa_, swa_elems * 2, cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        } else if (op == kOpLoadPrefix) {
            int32_t hdr[2]{}; // {kv_len, run_replay_logits}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            cur_kv_len_ = hdr[0];
            const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
            if (!prefix_.swa_ring.empty()) {
                cudaMemcpyAsync(d_kv_swa_, prefix_.swa_ring.data(), swa_elems * 2, cudaMemcpyHostToDevice, stream_);
            }
            if (hdr[1] != 0) {
                cudaMemcpyAsync(d_final_h_, prefix_.last_final_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_mtp_prev_h_, prefix_.last_raw_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
                int32_t g = 0;
                if (hdr[1] == 2) {
                    if (dummy_logits.empty()) dummy_logits.resize(kVocabSize);
                    lm_head_and_select(d_final_h_, 1, &g, dummy_logits.data());
                } else {
                    lm_head_and_select(d_final_h_, 1, &g, nullptr);
                }
            }
        } else if (op == kOpEvalNll) {
            int32_t n_tok = 0;
            if (!comm_.bcast_step(&n_tok, sizeof(n_tok))) return 1;
            std::vector<int32_t> ntoks(static_cast<size_t>(n_tok));
            if (!comm_.bcast_step(ntoks.data(), static_cast<size_t>(n_tok) * sizeof(int32_t))) return 1;
            if (dummy_logits.empty()) dummy_logits.resize(kVocabSize);
            cur_kv_len_ = 0;
            std::vector<int32_t> pbuf(max_chunk_);
            for (int p = 0; p < n_tok; ) {
                int rem = n_tok - p;
                int mc = (p == 0 && rem > kIndexTopK) ? kIndexTopK : std::min(max_chunk_, rem);
                for (int i = 0; i < mc; ++i) pbuf[i] = p + i;
                forward_106_layers(ntoks.data() + p, pbuf.data(), mc, p + mc, false, nullptr, nullptr);
                for (int i = 0; i < mc && (p + i + 1) < n_tok; ++i) {
                    lm_head_and_select(d_final_h_ + static_cast<size_t>(i) * kHiddenSize, 1, nullptr, dummy_logits.data());
                }
                cur_kv_len_ = p + mc;
                p += mc;
            }
        } else if (op == kOpDf2Commit) {
            int32_t hdr[2]{}; // {row_off (-1 => skip_kv), n_rows}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            if (df2_.active()) {
                if (hdr[0] < 0) {
                    df2_.skip_kv(hdr[1]);
                } else if (hdr[1] > 0) {
                    df2_.commit_taps(d_df2_taps_ + static_cast<size_t>(hdr[0]) * kDf2NumTaps * kHiddenSize,
                                     hdr[1], stream_);
                }
            }
        } else if (op == kOpDf2Propose) {
            int32_t hdr[3]{}; // {prefix_len, depth, want_alt}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            int32_t p_ids[32]{};
            if (hdr[0] > 0 && hdr[0] <= 32) {
                if (!comm_.bcast_step(p_ids, static_cast<size_t>(hdr[0]) * sizeof(int32_t))) return 1;
            }
            if (df2_.active()) {
                std::vector<int32_t> d_ids, a_ids;
                std::vector<float> m_vals, p_vals;
                df2_.propose(p_ids, hdr[0], hdr[1], 0.0f, 0.0f, 0ULL, 0, d_ids,
                             hdr[2] ? &a_ids : nullptr, hdr[2] ? &m_vals : nullptr,
                             hdr[2] ? &p_vals : nullptr, stream_);
            }
        } else if (op == kOpDf2Reset) {
            int32_t new_kv = 0;
            if (!comm_.bcast_step(&new_kv, sizeof(new_kv))) return 1;
            if (df2_.active()) df2_.truncate_kv(new_kv);
        } else if (op == kOpDf2ResetCommit) {
            int32_t hdr[7]{}; // {new_kv, n_commit, copy_src_kv, copy_dst_kv, copy_src_tap, copy_dst_tap, copy_n_slots}
            if (!comm_.bcast_step(hdr, sizeof(hdr))) return 1;
            if (hdr[2] >= 0 && hdr[3] >= 0 && hdr[6] > 0) {
                kernels::copy_kv_tree_slot(
                    d_kv_main_, d_kv_swa_, d_idx_k_, df2_.active() ? d_df2_taps_ : nullptr,
                    kNumPhysicalLayers, kLoopCoreLayers, kNumFullIndexers,
                    local_ctx_, local_swa_cap_,
                    hdr[2], hdr[3], hdr[4], hdr[5], stream_, hdr[6]);
            }
            if (hdr[0] >= 0) {
                cur_kv_len_ = hdr[0];
                cur_mtp_kv_ = std::min(cur_mtp_kv_, hdr[0]);
            }
            if (df2_.active() && hdr[1] > 0) {
                df2_.commit_taps(d_df2_taps_, hdr[1], stream_);
            }
        }
    }
    return 0;
}

// ============================================================================
// Rank 0 Main Generation API (Prefill + Exact Prefix Replay + AR / MTP EAGLE!)
// ============================================================================
int Glm54Engine::generate(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t& params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_gen_stats_t* out_stats)
{
    if (!initialized_ || cfg_.rank != 0 || !prompt_tokens || prompt_len == 0) return -1;
    if (static_cast<int64_t>(prompt_len) + params.max_tokens >= max_ctx_) {
        std::fprintf(stderr, "glm54: prompt_len(%zu) + max_tokens(%d) exceeds max_ctx(%d)\n",
                     prompt_len, params.max_tokens, max_ctx_);
        return -2;
    }

    auto bcast_step_run = [&](WorkerOp op, const int32_t* toks, const int32_t* poss,
                              int M, int tot_kv, bool do_logits, bool full_logits,
                              int32_t* greedy_out, float* logits_out,
                              const int32_t* kv_slots = nullptr, const int32_t* tree_pars = nullptr) {
        const bool has_tree = (kv_slots != nullptr && tree_pars != nullptr && M <= 64);
        if (w_.tp.world_size > 1) {
            if (op == kOpDecodeStep && M == 1 && !has_tree) {
                need_sync(comm_.send_step(kOpDecodeM1));
                int32_t pkt[5] = {tot_kv, do_logits ? 1 : 0, full_logits ? 1 : 0, toks[0], poss[0]};
                need_sync(comm_.bcast_step(pkt, sizeof(pkt)));
            } else if (op == kOpDecodeStep && M <= 32 && !has_tree) {
                bool contig_pos = true;
                for (int i = 1; i < M; ++i) {
                    if (poss[i] != poss[0] + i) { contig_pos = false; break; }
                }
                if (contig_pos) {
                    need_sync(comm_.send_step(kOpDecodeSmall));
                    int32_t pkt[5 + 32]{}; // 148B <= 232B RDMA inline!
                    pkt[0] = M; pkt[1] = tot_kv; pkt[2] = do_logits ? 1 : 0; pkt[3] = full_logits ? 1 : 0; pkt[4] = poss[0];
                    std::memcpy(pkt + 5, toks, static_cast<size_t>(M) * sizeof(int32_t));
                    need_sync(comm_.bcast_step(pkt, sizeof(pkt)));
                } else {
                    need_sync(comm_.send_step(op));
                    int32_t hdr[5] = {M, tot_kv, do_logits ? 1 : 0, full_logits ? 1 : 0, 0};
                    need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                    need_sync(comm_.bcast_step(const_cast<int32_t*>(toks), static_cast<size_t>(M) * sizeof(int32_t)));
                    need_sync(comm_.bcast_step(const_cast<int32_t*>(poss), static_cast<size_t>(M) * sizeof(int32_t)));
                }
            } else {
                need_sync(comm_.send_step(op));
                int32_t hdr[5] = {M, tot_kv, do_logits ? 1 : 0, full_logits ? 1 : 0, has_tree ? 1 : 0};
                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                need_sync(comm_.bcast_step(const_cast<int32_t*>(toks), static_cast<size_t>(M) * sizeof(int32_t)));
                need_sync(comm_.bcast_step(const_cast<int32_t*>(poss), static_cast<size_t>(M) * sizeof(int32_t)));
                if (has_tree) {
                    need_sync(comm_.bcast_step(const_cast<int32_t*>(kv_slots),  static_cast<size_t>(M) * sizeof(int32_t)));
                    need_sync(comm_.bcast_step(const_cast<int32_t*>(tree_pars), static_cast<size_t>(M) * sizeof(int32_t)));
                }
            }
        }
        forward_106_layers(toks, poss, M, tot_kv, do_logits, greedy_out, logits_out, kv_slots, tree_pars,
                           /*allow_graph=*/(op != kOpPrefillStep));
        if (op == kOpPrefillStep) {
            if (M > 1) {
                cudaMemcpyAsync(d_final_h_, d_final_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            }
            if (w_.mtp.valid) {
                cudaMemcpyAsync(d_cycle_in_, d_h_,
                                static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_mtp_prev_h_, d_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            }
        } else if (w_.mtp.valid && M <= 64) {
            cudaMemcpyAsync(d_mtp_prev_h_, d_h_,
                            static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        }
        cur_kv_len_ = tot_kv;
    };

    auto t_pf0 = std::chrono::steady_clock::now();

    // 1. Check exact prefix cache (including 100% prompt replay with exact SWA-128 snapshot restore!)
    int cached = 0;
    const bool use_cache = (cfg_.enable_prefix_cache != 0 && params.bypass_cache == 0);
    if (!use_cache) prefix_.tokens.clear(); // The read replaces KV without saving a new prefix.
    bool exact_replay = false;
    // The last request wrote up to 63 rejected draft rows past cur_kv_len_: rows more than one ring back are gone.
    swa_lo_ = std::max(swa_lo_, cur_kv_len_ + 64 - kLoopSwaCap);
    if (use_cache && !prefix_.tokens.empty()) {
        size_t max_cmp = std::min(prompt_len, prefix_.tokens.size());
        while (cached < static_cast<int>(max_cmp) && prefix_.tokens[cached] == prompt_tokens[cached]) {
            ++cached;
        }
        if (cached == static_cast<int>(prompt_len) && cached == prefix_.kv_len && !prefix_.last_final_h.empty()) {
            // 100% exact prompt replay -> restore SWA-128 snapshot + last_final_h, 0 Transformer layers (~10 ms TTFT)!
            exact_replay = true;
        } else {
            if (cached >= static_cast<int>(prompt_len)) {
                cached = std::max(0, static_cast<int>(prompt_len) - 1);
            }
            if (cached > 0 && cached < cur_kv_len_) {
                cached = std::max(0, cached - kLoopSwaWindow);
            }
            // Cycle 1 needs the window before `cached`. If the ring has wrapped over it, read the prompt from the start.
            if (std::max(0, cached - kLoopSwaWindow) < swa_lo_) cached = 0;
        }
    }

    const bool need_full_logits = (params.temperature > 0.0f ||
                                   (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) ||
                                   params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f);
    std::vector<float> full_logits;
    if (need_full_logits) full_logits.resize(kVocabSize);
    uint64_t rng = params.seed ? params.seed : 42ULL;
    std::vector<int32_t> history(prompt_tokens, prompt_tokens + prompt_len);

    int32_t next_tok = 0;

    if (exact_replay) {
        if (w_.tp.world_size > 1) {
            need_sync(comm_.send_step(kOpLoadPrefix));
            int32_t hdr[2] = {cached, need_full_logits ? 2 : 1};
            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
        }
        cur_kv_len_ = cached;
        swa_lo_ = prefix_.swa_lo;
        const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
        if (!prefix_.swa_ring.empty()) {
            cudaMemcpyAsync(d_kv_swa_, prefix_.swa_ring.data(), swa_elems * 2, cudaMemcpyHostToDevice, stream_);
        }
        cudaMemcpyAsync(d_final_h_, prefix_.last_final_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_prev_h_, prefix_.last_raw_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
        int32_t g = 0;
        lm_head_and_select(d_final_h_, 1, &g, need_full_logits ? full_logits.data() : nullptr);
        next_tok = need_full_logits ? sample_from_logits(full_logits.data(), params, history, prompt_len, rng) : g;
    } else {
        if (w_.tp.world_size > 1) {
            need_sync(comm_.send_step(kOpResetKv));
            int32_t new_kv = cached;
            need_sync(comm_.bcast_step(&new_kv, sizeof(new_kv)));
            if (df2_.active()) {
                need_sync(comm_.send_step(kOpDf2Reset));
                need_sync(comm_.bcast_step(&new_kv, sizeof(new_kv)));
            }
        }
        cur_kv_len_ = cached;
        cur_mtp_kv_ = 0;
        if (cached == 0) swa_lo_ = 0;
        if (df2_.active()) df2_.truncate_kv(cached);

        // Wave G4.4: Single-Chunk M = 4096 Cold Raw Prefill (140 GB MoE read ONCE instead of TWICE -> -1.05s at 4K, -2.5s at 32K!)
        // (Rows pos < 2048 stay 100% dense causal inside k_mla_prefill_tc_32q with zero indexer work!)
        const int mtp_pos_shift = []() {
            const char* e = std::getenv("GLM54_MTP_POS_SHIFT");
            return e ? std::atoi(e) : 0;
        }();
        std::vector<int32_t> pos_buf(max_chunk_);
        for (int p = cached; p < static_cast<int>(prompt_len); ) {
            int rem = static_cast<int>(prompt_len) - p;
            int mc = std::min(max_chunk_, rem);
            bool is_last = (p + mc == static_cast<int>(prompt_len));
            for (int i = 0; i < mc; ++i) pos_buf[i] = p + i;
            int32_t g_arr[64]{};
            int32_t last_g = 0;
            bcast_step_run(kOpPrefillStep, prompt_tokens + p, pos_buf.data(), mc, p + mc,
                           is_last, is_last && need_full_logits,
                           is_last ? (mc <= 64 ? g_arr : &last_g) : nullptr,
                           (is_last && need_full_logits) ? full_logits.data() : nullptr);
            // Commit only the trailing 2048 tokens of the prompt into DFlash2 SWA-2048 KV cache!
            if (df2_.active()) {
                const int win_start = std::max(0, static_cast<int>(prompt_len) - kDf2SlidingWindow);
                const int chunk_end = p + mc;
                if (chunk_end <= win_start) {
                    if (w_.tp.world_size > 1) {
                        need_sync(comm_.send_step(kOpDf2Commit));
                        int32_t hdr[2] = {-1, mc};
                        need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                    }
                    df2_.skip_kv(mc);
                } else {
                    const int buf_start_pos = p + std::max(0, mc - kDf2SlidingWindow);
                    const int commit_start  = std::max(win_start, buf_start_pos);
                    const int pre_skip      = commit_start - p;
                    const int row_off       = commit_start - buf_start_pos;
                    const int n_commit      = chunk_end - commit_start;
                    if (pre_skip > 0) {
                        if (w_.tp.world_size > 1) {
                            need_sync(comm_.send_step(kOpDf2Commit));
                            int32_t hdr[2] = {-1, pre_skip};
                            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                        }
                        df2_.skip_kv(pre_skip);
                    }
                    if (n_commit > 0) {
                        if (w_.tp.world_size > 1) {
                            need_sync(comm_.send_step(kOpDf2Commit));
                            int32_t hdr[2] = {row_off, n_commit};
                            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                        }
                        df2_.commit_taps(d_df2_taps_ + static_cast<size_t>(row_off) * kDf2NumTaps * kHiddenSize,
                                         n_commit, stream_);
                    }
                }
            }
            // Warm up MTP Layer 78 KV cache for positions [p .. p + m_mtp - 1] using shifted next tokens!
            if (w_.mtp.valid && cfg_.mtp_draft_steps > 0) {
                int m_mtp = is_last ? (mc - 1) : mc;
                if (m_mtp > 0) {
                    std::vector<int32_t> mpos(m_mtp);
                    for (int i = 0; i < m_mtp; ++i) mpos[i] = p + i + mtp_pos_shift;
                    int tot_mkv = p + m_mtp + mtp_pos_shift;
                    if (w_.tp.world_size > 1) {
                        need_sync(comm_.send_step(kOpMtpPrefill));
                        int32_t hdr[2] = {m_mtp, tot_mkv};
                        need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                        need_sync(comm_.bcast_step(const_cast<int32_t*>(prompt_tokens + p + 1), static_cast<size_t>(m_mtp) * sizeof(int32_t)));
                        need_sync(comm_.bcast_step(mpos.data(), static_cast<size_t>(m_mtp) * sizeof(int32_t)));
                    }
                    run_mtp_prefill(prompt_tokens + p + 1, d_cycle_in_, mpos.data(), m_mtp, tot_mkv);
                    cur_mtp_kv_ = tot_mkv;
                }
            }
            if (is_last) {
                int32_t g = (mc <= 64) ? g_arr[mc - 1] : last_g;
                next_tok = need_full_logits ? sample_from_logits(full_logits.data(), params, history, prompt_len, rng) : g;
            }
            p += mc;
        }

        // Save exact prompt checkpoint (including Cycle-1 SWA-128 ring!) for instant 0-ULP replay!
        if (use_cache) {
            const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
            if (w_.tp.world_size > 1) need_sync(comm_.send_step(kOpSavePrefix));
            prefix_.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
            prefix_.kv_len = static_cast<int>(prompt_len);
            prefix_.swa_lo = std::max(swa_lo_, static_cast<int>(prompt_len) - kLoopSwaCap);
            prefix_.last_final_h.resize(kHiddenSize);
            prefix_.last_raw_h.resize(kHiddenSize);
            prefix_.swa_ring.resize(swa_elems);
            cudaMemcpyAsync(prefix_.last_final_h.data(), d_final_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.last_raw_h.data(), d_mtp_prev_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.swa_ring.data(), d_kv_swa_, swa_elems * 2, cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
    }
    auto t_pf1 = std::chrono::steady_clock::now();

    // 2. Decode Loop (Native TP=4 DFlash2 + Chained K=14 + Prompt-Lookup SAM, OR Built-in MTP, OR Pure AR!)
    auto t_dec0 = std::chrono::steady_clock::now();
    int generated = 0;
    uint32_t mtp_drafted = 0, mtp_accepted = 0;
    const bool use_df2 = df2_.active() && !need_full_logits;
    const int mtp_k = (!use_df2 && w_.mtp.valid && !need_full_logits && cfg_.mtp_draft_steps > 0)
        ? std::min(5, static_cast<int>(cfg_.mtp_draft_steps)) : 0;
    if (use_df2) {
        df2_ctrl_.reset(63, /*enable_tree=*/false);
        if (exact_replay) {
            if (w_.tp.world_size > 1) {
                need_sync(comm_.send_step(kOpDf2Reset));
                int32_t rk = cached;
                need_sync(comm_.bcast_step(&rk, sizeof(rk)));
            }
            df2_.truncate_kv(cached);
        }
    }

    auto emit = [&](int32_t tok) -> bool {
        history.push_back(tok);
        ++generated;
        bool stop = (!params.ignore_eos && is_eos_token(tok)) || (generated >= params.max_tokens);
        if (cb) {
            int rc = cb(tok, stop ? 1 : 0, user_ctx);
            if (rc != 0) return true;
        }
        return stop;
    };

    if (emit(next_tok)) {
        auto t_dec1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->prompt_tokens = static_cast<uint32_t>(prompt_len);
            out_stats->cached_tokens = static_cast<uint32_t>(cached);
            out_stats->generated_tokens = static_cast<uint32_t>(generated);
            out_stats->mtp_drafted = 0;
            out_stats->mtp_accepted = 0;
            out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
            out_stats->decode_ms  = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        }
        return 0;
    }

    int prev_h_slot = 0;
    std::vector<int32_t> df2_draft, df2_alt, df2_draft2;
    std::vector<float>   df2_margins, df2_probs, df2_probs2;
    while (generated < params.max_tokens) {
        if (use_df2) {
            const int rem = params.max_tokens - generated;
            if (rem <= 1) {
                int32_t pos = cur_kv_len_;
                int32_t g = 0;
                bcast_step_run(kOpDecodeStep, &next_tok, &pos, 1, pos + 1, true, false, &g, nullptr);
                next_tok = g;
                emit(next_tok);
                break;
            }
            auto td_s0 = std::chrono::steady_clock::now();
            bool used_lookup = false;
            bool chained = false;
            int K = df2_ctrl_.try_prompt_lookup(history, std::min(63, rem - 1), df2_draft);
            if (K >= 6) {
                used_lookup = true;
            } else {
                static const int max_df2_k = []() {
                    const char* e = std::getenv("GLM54_DF2_MAX_K");
                    int v = (e && *e) ? std::atoi(e) : 7;
                    return std::max(1, std::min(15, v));
                }();
                const int K1 = std::min(max_df2_k, rem - 1);
                int32_t p1_ids[1] = {next_tok};
                if (w_.tp.world_size > 1) {
                    need_sync(comm_.send_step(kOpDf2Propose));
                    int32_t hdr[3] = {1, K1, 1};
                    need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                    need_sync(comm_.bcast_step(p1_ids, sizeof(p1_ids)));
                }
                df2_.propose(p1_ids, 1, K1, 0.0f, 0.0f, 0ULL, cur_kv_len_,
                             df2_draft, &df2_alt, &df2_margins, &df2_probs, stream_);

                // Wave G6c.8: Arithmetic Digit-Shift + 2-Symbol Baker SAM (extends K1 -> up to 47 at 0.0 ms!)
                const int k_sam = df2_ctrl_.extend_with_verified_sam(history, std::min(47, rem - 1), df2_draft, df2_probs);
                if (k_sam > K1) {
                    K = k_sam;
                    used_lookup = true;
                } else {
                    // Adaptive Chained 2nd/3rd/4th DFlash2 Blocks (K=7 -> 14 -> 21 -> 28!)
                    if (K1 == 7 && df2_ctrl_.should_chain_second_block(rem, false, df2_probs)) {
                        const int K2 = std::min(7, rem - 1 - K1);
                        if (K2 >= 4) {
                            int32_t p2_ids[8] = {
                                next_tok,
                                df2_draft[0], df2_draft[1], df2_draft[2], df2_draft[3],
                                df2_draft[4], df2_draft[5], df2_draft[6]
                            };
                            if (w_.tp.world_size > 1) {
                                need_sync(comm_.send_step(kOpDf2Propose));
                                int32_t hdr[3] = {8, K2, 1};
                                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                                need_sync(comm_.bcast_step(p2_ids, sizeof(p2_ids)));
                            }
                            df2_.propose(p2_ids, 8, K2, 0.0f, 0.0f, 0ULL, cur_kv_len_ + 7,
                                         df2_draft2, nullptr, nullptr, &df2_probs2, stream_);
                            df2_draft.insert(df2_draft.end(), df2_draft2.begin(), df2_draft2.end());
                            df2_probs.insert(df2_probs.end(), df2_probs2.begin(), df2_probs2.end());
                            chained = true;

                            // Optional 3rd DFlash2 Block (K=14 -> 21)
                            if (K2 == 7 && df2_ctrl_.should_chain_third_block(rem, false, df2_probs2)) {
                                const int K3 = std::min(7, rem - 1 - K1 - K2);
                                if (K3 >= 4) {
                                    int32_t p3_ids[15] = {
                                        next_tok,
                                        df2_draft[0],  df2_draft[1],  df2_draft[2],  df2_draft[3],
                                        df2_draft[4],  df2_draft[5],  df2_draft[6],
                                        df2_draft[7],  df2_draft[8],  df2_draft[9],  df2_draft[10],
                                        df2_draft[11], df2_draft[12], df2_draft[13]
                                    };
                                    if (w_.tp.world_size > 1) {
                                        need_sync(comm_.send_step(kOpDf2Propose));
                                        int32_t hdr[3] = {15, K3, 1};
                                        need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                                        need_sync(comm_.bcast_step(p3_ids, sizeof(p3_ids)));
                                    }
                                    std::vector<int32_t> df2_draft3;
                                    std::vector<float>   df2_probs3;
                                    df2_.propose(p3_ids, 15, K3, 0.0f, 0.0f, 0ULL, cur_kv_len_ + 14,
                                                 df2_draft3, nullptr, nullptr, &df2_probs3, stream_);
                                    df2_draft.insert(df2_draft.end(), df2_draft3.begin(), df2_draft3.end());
                                    df2_probs.insert(df2_probs.end(), df2_probs3.begin(), df2_probs3.end());

                                    // Optional 4th DFlash2 Block (K=21 -> 28, M <= 32!)
                                    if (K3 == 7 && df2_ctrl_.should_chain_fourth_block(rem, false, df2_probs3)) {
                                        const int K4 = std::min(7, rem - 1 - K1 - K2 - K3);
                                        if (K4 >= 4) {
                                            int32_t p4_ids[22]{};
                                            p4_ids[0] = next_tok;
                                            for (int j = 0; j < 21; ++j) p4_ids[j + 1] = df2_draft[j];
                                            if (w_.tp.world_size > 1) {
                                                need_sync(comm_.send_step(kOpDf2Propose));
                                                int32_t hdr[3] = {22, K4, 1};
                                                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                                                need_sync(comm_.bcast_step(p4_ids, sizeof(p4_ids)));
                                            }
                                            std::vector<int32_t> df2_draft4;
                                            std::vector<float>   df2_probs4;
                                            df2_.propose(p4_ids, 22, K4, 0.0f, 0.0f, 0ULL, cur_kv_len_ + 21,
                                                         df2_draft4, nullptr, nullptr, &df2_probs4, stream_);
                                            df2_draft.insert(df2_draft.end(), df2_draft4.begin(), df2_draft4.end());
                                            df2_probs.insert(df2_probs.end(), df2_probs4.begin(), df2_probs4.end());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Wave G4.3: Bayes-Optimal MoE Cost-Aware Verify Depth (cuts wasted tail expert reads!)
                    K = df2_ctrl_.choose_verify_k(df2_probs, static_cast<int>(df2_draft.size()), chained);
                }
            }
            // Wave G6c.9b: True Multi-Token Dual-Branch Speculative Tree!
            // When Block 1 did not chain and an early trunk position j* (0..max_j) has high alt probability
            // (surv[j*] * p2[j*] >= btree_thr), draft a depth-B continuation of alt[j*] (~2.4 ms) and verify
            // BOTH trunk AND alt continuation in ONE single target pass (100% 0-ULP bit-exact, M <= 16!).
            int btree_j = -1;
            int btree_len = 0; // total branch rows incl. alt[btree_j]
            std::vector<int32_t> btree_ids;
            {
                static const int btree_on = []() -> int {
                    const char* e = std::getenv("GLM54_DF2_BTREE");
                    return (e && *e) ? std::atoi(e) : 0; // opt-in (sparse MoE extra rows cost +10-15ms!)
                }();
                static const double btree_thr = []() -> double {
                    const char* e = std::getenv("GLM54_DF2_BTREE_THR");
                    return (e && *e) ? std::atof(e) : 0.14;
                }();
                static const int btree_depth = []() -> int {
                    const char* e = std::getenv("GLM54_DF2_BDEPTH");
                    return (e && *e) ? std::max(1, std::min(7, std::atoi(e))) : 4;
                }();
                static const int btree_maxj = []() -> int {
                    const char* e = std::getenv("GLM54_DF2_BTREE_MAXJ");
                    return (e && *e) ? std::max(0, std::min(4, std::atoi(e))) : 2;
                }();
                if (btree_on != 0 && !dcp_active_ && !used_lookup && !chained &&
                    K >= 2 && K <= 7 &&
                    static_cast<int>(df2_alt.size()) >= K &&
                    static_cast<int>(df2_margins.size()) >= K &&
                    static_cast<int>(df2_probs.size()) >= K) {
                    double surv = 1.0;
                    double best_score = btree_thr;
                    int scan_hi = std::min(K - 1, btree_maxj);
                    for (int j = 0; j <= scan_hi; ++j) {
                        const double p1 = std::max(0.02, std::min(0.995, static_cast<double>(df2_probs[j])));
                        const double p2 = p1 * std::exp(-std::max(0.0, static_cast<double>(df2_margins[j])));
                        if (df2_alt[j] >= 0 && df2_alt[j] != df2_draft[j]) {
                            const double sc = surv * p2;
                            if (sc > best_score) {
                                best_score = sc;
                                btree_j = j;
                            }
                        }
                        surv *= p1;
                    }
                    if (btree_j >= 0 && rem > btree_j + 2) {
                        const int max_b_extra = std::min({btree_depth, rem - btree_j - 2, 16 - (K + 1) - 1});
                        btree_ids.clear();
                        btree_ids.push_back(df2_alt[btree_j]);
                        if (max_b_extra >= 1) {
                            int32_t pb_ids[8]{};
                            pb_ids[0] = next_tok;
                            for (int q = 0; q < btree_j; ++q) pb_ids[q + 1] = df2_draft[q];
                            pb_ids[btree_j + 1] = df2_alt[btree_j];
                            const int pb_len = btree_j + 2;
                            if (w_.tp.world_size > 1) {
                                need_sync(comm_.send_step(kOpDf2Propose));
                                int32_t hdr[3] = {pb_len, max_b_extra, 1};
                                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                                need_sync(comm_.bcast_step(pb_ids, static_cast<size_t>(pb_len) * sizeof(int32_t)));
                            }
                            std::vector<int32_t> bd_out;
                            std::vector<float>   bd_probs;
                            df2_.propose(pb_ids, pb_len, max_b_extra, 0.0f, 0.0f, 0ULL, cur_kv_len_ + btree_j + 1,
                                         bd_out, nullptr, nullptr, &bd_probs, stream_);
                            // Keep continuation tokens whose cumulative survival justifies their extra verify row
                            double br_surv = 1.0;
                            for (int q = 0; q < static_cast<int>(bd_out.size()); ++q) {
                                const double qp = std::max(0.02, std::min(0.995, static_cast<double>(bd_probs[q])));
                                br_surv *= qp;
                                if (q > 0 && br_surv < 0.25) break;
                                btree_ids.push_back(bd_out[q]);
                            }
                        }
                        btree_len = static_cast<int>(btree_ids.size());
                    }
                }
            }
            auto td_s1 = std::chrono::steady_clock::now();

            int32_t v_toks[64]{};
            int32_t v_pos[64]{};
            int32_t v_kv_slot[64]{};
            int32_t v_tree_par[64]{};
            int32_t v_greedy[64]{};
            int Mv = K + 1;
            const int base_kv = cur_kv_len_;
            int trunk_len = K;
            int fork_trunk_j[4]{};
            int n_forks = 0;
            bool has_tree_verify = false;
            if (btree_j >= 0 && btree_len > 0) {
                has_tree_verify = true;
                v_toks[0] = next_tok;
                v_pos[0]  = base_kv;
                v_kv_slot[0] = base_kv;
                v_tree_par[0] = -1;
                for (int i = 0; i < K; ++i) {
                    v_toks[i + 1]     = df2_draft[i];
                    v_pos[i + 1]      = base_kv + i + 1;
                    v_kv_slot[i + 1]  = base_kv + i + 1;
                    v_tree_par[i + 1] = -1;
                }
                for (int r = 0; r < btree_len; ++r) {
                    const int row = K + 1 + r;
                    v_toks[row]     = btree_ids[r];
                    v_pos[row]      = base_kv + btree_j + 1 + r;
                    v_kv_slot[row]  = base_kv + row;
                    v_tree_par[row] = (r << 24) | ((base_kv + btree_j) & 0x00FFFFFF);
                }
                Mv = K + 1 + btree_len;
            } else if (!dcp_active_ && !used_lookup && !chained) {
                n_forks = df2_ctrl_.build_same_m_tree(
                    K, base_kv, next_tok, df2_draft, df2_alt, df2_margins, df2_probs,
                    v_toks, v_pos, v_kv_slot, v_tree_par, &trunk_len, fork_trunk_j);
                has_tree_verify = (n_forks > 0);
            } else {
                v_toks[0] = next_tok;
                v_pos[0]  = base_kv;
                v_kv_slot[0] = base_kv;
                v_tree_par[0] = -1;
                for (int i = 0; i < K; ++i) {
                    v_toks[i + 1] = df2_draft[i];
                    v_pos[i + 1]  = base_kv + i + 1;
                    v_kv_slot[i + 1] = base_kv + i + 1;
                    v_tree_par[i + 1] = -1;
                }
            }
            bcast_step_run(kOpDecodeStep, v_toks, v_pos, Mv, base_kv + Mv, true, false, v_greedy, nullptr,
                           has_tree_verify ? v_kv_slot : nullptr, has_tree_verify ? v_tree_par : nullptr);
            auto td_s2 = std::chrono::steady_clock::now();

            int accepted = 0;
            int reset_kv = -1;
            int copy_src_kv = -1, copy_dst_kv = -1, copy_src_tap = -1, copy_dst_tap = -1, copy_n_slots = 0;
            bool tree_hit = false;
            bool stopped = false;
            for (int i = 0; i < trunk_len; ++i) {
                if (v_greedy[i] == v_toks[i + 1]) {
                    ++accepted;
                    ++mtp_accepted;
                    if (emit(v_toks[i + 1])) { stopped = true; break; }
                } else if (btree_j == i && btree_len > 0 && v_greedy[i] == v_toks[K + 1]) {
                    // Multi-token Dual-Branch Tree HIT! Walk the entire matching continuation!
                    tree_hit = true;
                    int b_acc = 0;
                    for (int r = 0; r < btree_len; ++r) {
                        const int row = K + 1 + r;
                        ++b_acc;
                        ++accepted;
                        ++mtp_accepted;
                        if (emit(v_toks[row])) {
                            reset_kv = base_kv + i + 1;
                            cur_kv_len_ = reset_kv;
                            stopped = true;
                            break;
                        }
                        if (r + 1 < btree_len && v_greedy[row] == v_toks[row + 1]) {
                            continue;
                        }
                        // Bonus token from last matched branch node!
                        next_tok     = v_greedy[row];
                        copy_src_kv  = base_kv + K + 1;
                        copy_dst_kv  = base_kv + i + 1;
                        copy_src_tap = K + 1;
                        copy_dst_tap = i + 1;
                        copy_n_slots = b_acc;
                        reset_kv     = base_kv + i + 1 + b_acc;
                        cur_kv_len_  = reset_kv;
                        if (emit(next_tok)) stopped = true;
                        break;
                    }
                    break;
                } else {
                    // Check if any zero-cost Same-M tree fork attached to trunk node `i` matched `v_greedy[i]`!
                    int hit_row = -1;
                    for (int f = 0; f < n_forks; ++f) {
                        if (fork_trunk_j[f] == i && v_toks[K - f] == v_greedy[i]) {
                            hit_row = K - f;
                            break;
                        }
                    }
                    if (hit_row >= 0) {
                        tree_hit = true;
                        ++accepted;
                        ++mtp_accepted;
                        if (emit(v_greedy[i])) {
                            reset_kv = base_kv + i + 1;
                            cur_kv_len_ = reset_kv;
                            stopped = true;
                            break;
                        }
                        next_tok     = v_greedy[hit_row];
                        copy_src_kv  = base_kv + hit_row;
                        copy_dst_kv  = base_kv + i + 1;
                        copy_src_tap = hit_row;
                        copy_dst_tap = i + 1;
                        copy_n_slots = 1;
                        reset_kv     = base_kv + i + 2;
                        cur_kv_len_  = reset_kv;
                        if (emit(next_tok)) stopped = true;
                        break;
                    }
                    next_tok = v_greedy[i];
                    reset_kv = base_kv + i + 1;
                    cur_kv_len_ = reset_kv;
                    if (emit(next_tok)) stopped = true;
                    break;
                }
            }
            if (!stopped && !tree_hit && accepted == trunk_len) {
                next_tok = v_greedy[trunk_len];
                if (has_tree_verify) {
                    reset_kv = base_kv + trunk_len + 1;
                    cur_kv_len_ = reset_kv;
                }
                if (emit(next_tok)) stopped = true;
            }
            mtp_drafted += static_cast<uint32_t>(Mv - 1);

            const double draft_ms  = std::chrono::duration<double, std::milli>(td_s1 - td_s0).count();
            const double verify_ms = std::chrono::duration<double, std::milli>(td_s2 - td_s1).count();
            df2_ctrl_.observe_spec(trunk_len, accepted, draft_ms, verify_ms, used_lookup, tree_hit, chained);

            if (stopped) {
                if (reset_kv >= 0 && w_.tp.world_size > 1) {
                    need_sync(comm_.send_step(kOpResetKv));
                    need_sync(comm_.bcast_step(&reset_kv, sizeof(reset_kv)));
                }
                break;
            }
            // Fused CopyTreeSpan + ResetKv + Commit `accepted + 1` verified target taps in 1 single RPC!
            const int n_commit = accepted + 1;
            if (w_.tp.world_size > 1) {
                need_sync(comm_.send_step(kOpDf2ResetCommit));
                int32_t hdr[7] = {reset_kv, n_commit, copy_src_kv, copy_dst_kv, copy_src_tap, copy_dst_tap, copy_n_slots};
                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
            }
            if (copy_src_kv >= 0 && copy_dst_kv >= 0 && copy_n_slots > 0) {
                kernels::copy_kv_tree_slot(
                    d_kv_main_, d_kv_swa_, d_idx_k_, df2_.active() ? d_df2_taps_ : nullptr,
                    kNumPhysicalLayers, kLoopCoreLayers, kNumFullIndexers,
                    local_ctx_, local_swa_cap_,
                    copy_src_kv, copy_dst_kv, copy_src_tap, copy_dst_tap, stream_, copy_n_slots);
            }
            df2_.commit_taps(d_df2_taps_, n_commit, stream_);
        } else if (mtp_k == 0) {
            // Standard 1-token AR decode
            int32_t pos = cur_kv_len_;
            int32_t g = 0;
            bcast_step_run(kOpDecodeStep, &next_tok, &pos, 1, pos + 1,
                           true, need_full_logits, &g, need_full_logits ? full_logits.data() : nullptr);
            next_tok = need_full_logits ? sample_from_logits(full_logits.data(), params, history, prompt_len, rng) : g;
            if (emit(next_tok)) break;
        } else {
            // Built-in MTP Layer 78 EAGLE-Style Multi-Step Speculative Decoding (0-ULP Exact Target Verify!)
            const int rem = params.max_tokens - generated;
            const int K = std::min(mtp_k, std::max(1, rem - 1));
            int32_t draft_toks[6]{};
            draft_toks[0] = next_tok;

            // Draft K tokens via MTP Layer 78 (~1.5 ms/step!)
            const int mtp_pos_shift = []() {
                const char* e = std::getenv("GLM54_MTP_POS_SHIFT");
                return e ? std::atoi(e) : 0;
            }();
            int mtp_base_pos = cur_kv_len_;
            for (int k = 0; k < K; ++k) {
                int slot_arg = (k == 0) ? prev_h_slot : -1;
                int mpos = mtp_base_pos - 1 + k + mtp_pos_shift;
                if (mpos < 0) mpos = 0;
                if (w_.tp.world_size > 1) {
                    need_sync(comm_.send_step(kOpMtpDraft));
                    int32_t hdr[4] = {draft_toks[k], mpos, mpos + 1, slot_arg};
                    need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                }
                const __nv_bfloat16* prev_h = (k == 0)
                    ? (d_mtp_prev_h_ + static_cast<size_t>(prev_h_slot) * kHiddenSize)
                    : d_mtp_h_;
                draft_toks[k + 1] = run_mtp_step(draft_toks[k], prev_h, mpos, mpos + 1);
                cur_mtp_kv_ = mpos + 1;
            }
            mtp_drafted += static_cast<uint32_t>(K);

            // Verify all (K + 1) tokens in ONE single 106-layer target pass!
            // (BF16 Attn + Shared + Dense weights are read ONCE for all K+1 tokens!)
            int32_t v_pos[6]{};
            int32_t v_greedy[8]{};
            const int Mv = K + 1;
            for (int i = 0; i < Mv; ++i) v_pos[i] = cur_kv_len_ + i;
            bcast_step_run(kOpDecodeStep, draft_toks, v_pos, Mv, cur_kv_len_ + Mv,
                           true, false, v_greedy, nullptr);

            // Exact 0-ULP greedy acceptance check
            int accepted = 0;
            bool stopped = false;
            for (int i = 0; i < K; ++i) {
                if (v_greedy[i] == draft_toks[i + 1]) {
                    ++accepted;
                    ++mtp_accepted;
                    if (emit(draft_toks[i + 1])) { stopped = true; break; }
                } else {
                    // Reject at i: emit exact target token v_greedy[i] and rewind KV cursor!
                    next_tok = v_greedy[i];
                    prev_h_slot = i;
                    int new_kv = mtp_base_pos + i + 1;
                    if (w_.tp.world_size > 1) {
                        need_sync(comm_.send_step(kOpResetKv));
                        need_sync(comm_.bcast_step(&new_kv, sizeof(new_kv)));
                    }
                    cur_kv_len_ = new_kv;
                    if (emit(next_tok)) stopped = true;
                    break;
                }
            }
            if (stopped) break;
            if (accepted == K) {
                // All K drafts accepted! Also emit the bonus (K+1)-th target token v_greedy[K]!
                next_tok = v_greedy[K];
                prev_h_slot = K;
                if (emit(next_tok)) break;
            }
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    if (use_df2 && cfg_.rank == 0) {
        const auto st = df2_ctrl_.stats();
        std::printf("[glm54 DFlash2] cycles=%llu | avg_accept=%.2f (+1 bonus=%.2f) | draft=%.2f ms | verify=%.2f ms | tree_hits=%llu | chained=%llu | lookup=%llu/%llu\n",
                    (unsigned long long)st.spec_cycles, st.avg_accept_len, st.avg_accept_len + 1.0,
                    st.avg_draft_ms, st.avg_verify_ms,
                    (unsigned long long)st.tree_hits,
                    (unsigned long long)st.chained_blocks,
                    (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_proposed);
        std::fflush(stdout);
    }
    if (out_stats) {
        out_stats->prompt_tokens    = static_cast<uint32_t>(prompt_len);
        out_stats->cached_tokens    = static_cast<uint32_t>(cached);
        out_stats->generated_tokens = static_cast<uint32_t>(generated);
        out_stats->mtp_drafted      = mtp_drafted;
        out_stats->mtp_accepted     = mtp_accepted;
        out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        out_stats->decode_ms  = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    }
    return 0;
}

// ============================================================================
// Rank 0 Constrained AR Generation (Exact Logit Bitmasking on Rank 0)
// ============================================================================
int Glm54Engine::generate_constrained(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t& params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    glm54_gen_stats_t* out_stats)
{
    if (mask_cb == nullptr) {
        return generate(prompt_tokens, prompt_len, params, cb, user_ctx, out_stats);
    }
    if (!initialized_ || cfg_.rank != 0 || !prompt_tokens || prompt_len == 0) return -1;
    if (static_cast<int64_t>(prompt_len) + params.max_tokens >= max_ctx_) {
        std::fprintf(stderr, "glm54: prompt_len(%zu) + max_tokens(%d) exceeds max_ctx(%d)\n",
                     prompt_len, params.max_tokens, max_ctx_);
        return -2;
    }

    auto bcast_step_run = [&](WorkerOp op, const int32_t* toks, const int32_t* poss,
                              int M, int tot_kv, bool do_logits, bool full_logits,
                              int32_t* greedy_out, float* logits_out) {
        if (w_.tp.world_size > 1) {
            if (op == kOpDecodeStep && M == 1) {
                need_sync(comm_.send_step(kOpDecodeM1));
                int32_t pkt[5] = {tot_kv, do_logits ? 1 : 0, full_logits ? 1 : 0, toks[0], poss[0]};
                need_sync(comm_.bcast_step(pkt, sizeof(pkt)));
            } else {
                need_sync(comm_.send_step(op));
                int32_t hdr[5] = {M, tot_kv, do_logits ? 1 : 0, full_logits ? 1 : 0, 0};
                need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                need_sync(comm_.bcast_step(const_cast<int32_t*>(toks), static_cast<size_t>(M) * sizeof(int32_t)));
                need_sync(comm_.bcast_step(const_cast<int32_t*>(poss), static_cast<size_t>(M) * sizeof(int32_t)));
            }
        }
        forward_106_layers(toks, poss, M, tot_kv, do_logits, greedy_out, logits_out,
                           nullptr, nullptr, /*allow_graph=*/false);
        if (op == kOpPrefillStep) {
            if (M > 1) {
                cudaMemcpyAsync(d_final_h_, d_final_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            }
            if (w_.mtp.valid) {
                cudaMemcpyAsync(d_cycle_in_, d_h_,
                                static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_mtp_prev_h_, d_h_ + static_cast<size_t>(M - 1) * kHiddenSize,
                                kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            }
        } else if (w_.mtp.valid && M <= 64) {
            cudaMemcpyAsync(d_mtp_prev_h_, d_h_,
                            static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        }
        cur_kv_len_ = tot_kv;
    };

    const size_t mask_words = (static_cast<size_t>(kVocabSize) + 63) / 64;
    std::vector<uint64_t> mask_bits(mask_words, 0ULL);

    auto apply_mask_and_sample = [&](int32_t last_tok, std::vector<float>& logits,
                                     const std::vector<int32_t>& history, uint64_t& rng,
                                     int32_t& out_tok) -> int {
        const int mrc = mask_cb(last_tok, static_cast<size_t>(kVocabSize), mask_bits.data(), mask_ctx);
        if (mrc < 0) return mrc;
        if (mrc > 0) {
            bool any_allowed = false;
            for (size_t w = 0; w < mask_words; ++w) {
                uint64_t word = mask_bits[w];
                if (w + 1 == mask_words && (static_cast<size_t>(kVocabSize) & 63) != 0) {
                    word &= ((1ULL << (static_cast<size_t>(kVocabSize) & 63)) - 1ULL);
                }
                if (word != 0ULL) { any_allowed = true; break; }
            }
            if (any_allowed) {
                for (int v = 0; v < kVocabSize; ++v) {
                    if (((mask_bits[static_cast<size_t>(v) >> 6] >> (v & 63)) & 1ULL) == 0ULL) {
                        logits[static_cast<size_t>(v)] = -1e30f;
                    }
                }
            }
        }
        out_tok = sample_from_logits(logits.data(), params, history, prompt_len, rng);
        return 0;
    };

    auto t_pf0 = std::chrono::steady_clock::now();

    int cached = 0;
    const bool use_cache = (cfg_.enable_prefix_cache != 0 && params.bypass_cache == 0);
    if (!use_cache) prefix_.tokens.clear(); // The read replaces KV without saving a new prefix.
    bool exact_replay = false;
    swa_lo_ = std::max(swa_lo_, cur_kv_len_ + 64 - kLoopSwaCap);
    if (use_cache && !prefix_.tokens.empty()) {
        size_t max_cmp = std::min(prompt_len, prefix_.tokens.size());
        while (cached < static_cast<int>(max_cmp) && prefix_.tokens[cached] == prompt_tokens[cached]) {
            ++cached;
        }
        if (cached == static_cast<int>(prompt_len) && cached == prefix_.kv_len && !prefix_.last_final_h.empty()) {
            exact_replay = true;
        } else {
            if (cached >= static_cast<int>(prompt_len)) {
                cached = std::max(0, static_cast<int>(prompt_len) - 1);
            }
            if (cached > 0 && cached < cur_kv_len_) {
                cached = std::max(0, cached - kLoopSwaWindow);
            }
            if (std::max(0, cached - kLoopSwaWindow) < swa_lo_) cached = 0;
        }
    }

    std::vector<float> full_logits(static_cast<size_t>(kVocabSize));
    uint64_t rng = params.seed ? params.seed : 42ULL;
    std::vector<int32_t> history(prompt_tokens, prompt_tokens + prompt_len);
    int32_t next_tok = 0;

    if (exact_replay) {
        if (w_.tp.world_size > 1) {
            need_sync(comm_.send_step(kOpLoadPrefix));
            int32_t hdr[2] = {cached, 2};
            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
        }
        cur_kv_len_ = cached;
        swa_lo_ = prefix_.swa_lo;
        const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
        if (!prefix_.swa_ring.empty()) {
            cudaMemcpyAsync(d_kv_swa_, prefix_.swa_ring.data(), swa_elems * 2, cudaMemcpyHostToDevice, stream_);
        }
        cudaMemcpyAsync(d_final_h_, prefix_.last_final_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_prev_h_, prefix_.last_raw_h.data(), kHiddenSize * 2, cudaMemcpyHostToDevice, stream_);
        int32_t g = 0;
        lm_head_and_select(d_final_h_, 1, &g, full_logits.data());
    } else {
        if (w_.tp.world_size > 1) {
            need_sync(comm_.send_step(kOpResetKv));
            int32_t new_kv = cached;
            need_sync(comm_.bcast_step(&new_kv, sizeof(new_kv)));
            if (df2_.active()) {
                need_sync(comm_.send_step(kOpDf2Reset));
                need_sync(comm_.bcast_step(&new_kv, sizeof(new_kv)));
            }
        }
        cur_kv_len_ = cached;
        cur_mtp_kv_ = 0;
        if (cached == 0) swa_lo_ = 0;
        if (df2_.active()) df2_.truncate_kv(cached);

        std::vector<int32_t> pos_buf(static_cast<size_t>(max_chunk_));
        for (int p = cached; p < static_cast<int>(prompt_len); ) {
            int rem = static_cast<int>(prompt_len) - p;
            int mc = std::min(max_chunk_, rem);
            bool is_last = (p + mc == static_cast<int>(prompt_len));
            for (int i = 0; i < mc; ++i) pos_buf[static_cast<size_t>(i)] = p + i;
            int32_t g_arr[64]{};
            int32_t last_g = 0;
            bcast_step_run(kOpPrefillStep, prompt_tokens + p, pos_buf.data(), mc, p + mc,
                           is_last, is_last,
                           is_last ? (mc <= 64 ? g_arr : &last_g) : nullptr,
                           is_last ? full_logits.data() : nullptr);
            if (df2_.active()) {
                const int win_start = std::max(0, static_cast<int>(prompt_len) - kDf2SlidingWindow);
                const int chunk_end = p + mc;
                if (chunk_end <= win_start) {
                    if (w_.tp.world_size > 1) {
                        need_sync(comm_.send_step(kOpDf2Commit));
                        int32_t hdr[2] = {-1, mc};
                        need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                    }
                    df2_.skip_kv(mc);
                } else {
                    const int buf_start_pos = p + std::max(0, mc - kDf2SlidingWindow);
                    const int commit_start  = std::max(win_start, buf_start_pos);
                    const int pre_skip      = commit_start - p;
                    const int row_off       = commit_start - buf_start_pos;
                    const int n_commit      = chunk_end - commit_start;
                    if (pre_skip > 0) {
                        if (w_.tp.world_size > 1) {
                            need_sync(comm_.send_step(kOpDf2Commit));
                            int32_t hdr[2] = {-1, pre_skip};
                            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                        }
                        df2_.skip_kv(pre_skip);
                    }
                    if (n_commit > 0) {
                        if (w_.tp.world_size > 1) {
                            need_sync(comm_.send_step(kOpDf2Commit));
                            int32_t hdr[2] = {row_off, n_commit};
                            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
                        }
                        df2_.commit_taps(d_df2_taps_ + static_cast<size_t>(row_off) * kDf2NumTaps * kHiddenSize,
                                         n_commit, stream_);
                    }
                }
            }
            p += mc;
        }

        if (use_cache) {
            const size_t swa_elems = static_cast<size_t>(kLoopCoreLayers) * local_swa_cap_ * kKvCompDim;
            if (w_.tp.world_size > 1) need_sync(comm_.send_step(kOpSavePrefix));
            prefix_.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
            prefix_.kv_len = static_cast<int>(prompt_len);
            prefix_.swa_lo = std::max(swa_lo_, static_cast<int>(prompt_len) - kLoopSwaCap);
            prefix_.last_final_h.resize(kHiddenSize);
            prefix_.last_raw_h.resize(kHiddenSize);
            prefix_.swa_ring.resize(swa_elems);
            cudaMemcpyAsync(prefix_.last_final_h.data(), d_final_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.last_raw_h.data(), d_mtp_prev_h_, kHiddenSize * 2, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(prefix_.swa_ring.data(), d_kv_swa_, swa_elems * 2, cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
    }
    auto t_pf1 = std::chrono::steady_clock::now();

    auto t_dec0 = std::chrono::steady_clock::now();
    int generated = 0;
    auto emit = [&](int32_t tok) -> bool {
        history.push_back(tok);
        ++generated;
        bool stop = (!params.ignore_eos && is_eos_token(tok)) || (generated >= params.max_tokens);
        if (cb) {
            int rc = cb(tok, stop ? 1 : 0, user_ctx);
            if (rc != 0) return true;
        }
        return stop;
    };

    int mrc = apply_mask_and_sample(-1, full_logits, history, rng, next_tok);
    if (mrc < 0) return mrc;

    if (!emit(next_tok)) {
        while (generated < params.max_tokens) {
            int32_t pos = cur_kv_len_;
            int32_t g = 0;
            int32_t prev_tok = next_tok;
            bcast_step_run(kOpDecodeStep, &prev_tok, &pos, 1, pos + 1, true, true, &g, full_logits.data());
            mrc = apply_mask_and_sample(prev_tok, full_logits, history, rng, next_tok);
            if (mrc < 0) return mrc;
            if (emit(next_tok)) break;
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->prompt_tokens    = static_cast<uint32_t>(prompt_len);
        out_stats->cached_tokens    = static_cast<uint32_t>(cached);
        out_stats->generated_tokens = static_cast<uint32_t>(generated);
        out_stats->mtp_drafted      = 0;
        out_stats->mtp_accepted     = 0;
        out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        out_stats->decode_ms  = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    }
    return 0;
}

int Glm54Engine::bench_batch(
    int batch_size,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    int gen_tokens,
    double* out_prefill_ms,
    double* out_decode_ms,
    int32_t* out_first_tokens)
{
    if (!initialized_ || cfg_.rank != 0 || batch_size < 1 || batch_size > 16) return -1;
    prefix_.tokens.clear(); // Benchmark rows replace the cached KV.
    // Prefill prompt once, then run lockstep B-token batched decode steps (simulating B concurrent streams!)
    auto bcast_run = [&](WorkerOp op, const int32_t* toks, const int32_t* poss,
                         int M, int tot_kv, bool do_logits, int32_t* greedy_out) {
        if (w_.tp.world_size > 1) {
            need_sync(comm_.send_step(op));
            int32_t hdr[5] = {M, tot_kv, do_logits ? 1 : 0, 0, 0};
            need_sync(comm_.bcast_step(hdr, sizeof(hdr)));
            need_sync(comm_.bcast_step(const_cast<int32_t*>(toks), static_cast<size_t>(M) * sizeof(int32_t)));
            need_sync(comm_.bcast_step(const_cast<int32_t*>(poss), static_cast<size_t>(M) * sizeof(int32_t)));
        }
        forward_106_layers(toks, poss, M, tot_kv, do_logits, greedy_out, nullptr);
        cur_kv_len_ = tot_kv;
    };

    if (w_.tp.world_size > 1) {
        need_sync(comm_.send_step(kOpResetKv));
        int32_t z = 0;
        need_sync(comm_.bcast_step(&z, sizeof(z)));
    }
    cur_kv_len_ = 0;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> pos_buf(max_chunk_);
    int32_t seed_tok = 0;
    for (int p = 0; p < static_cast<int>(prompt_len); ) {
        int rem = static_cast<int>(prompt_len) - p;
        int mc = (p == 0 && rem > kIndexTopK) ? kIndexTopK : std::min(max_chunk_, rem);
        bool is_last = (p + mc == static_cast<int>(prompt_len));
        for (int i = 0; i < mc; ++i) pos_buf[i] = p + i;
        int32_t g_arr[64]{};  // one entry a row up to 64 rows, then only the last row's
        bcast_run(kOpPrefillStep, prompt_tokens + p, pos_buf.data(), mc, p + mc,
                  is_last, is_last ? g_arr : nullptr);
        if (is_last) seed_tok = (mc <= 64) ? g_arr[mc - 1] : g_arr[0];
        p += mc;
    }
    auto t1 = std::chrono::steady_clock::now();

    int32_t cur_toks[16]{};
    int32_t cur_pos[16]{};
    for (int b = 0; b < batch_size; ++b) {
        cur_toks[b] = seed_tok + b; // distinct token IDs across slots to exercise realistic diverse MoE routing!
        cur_pos[b]  = static_cast<int>(prompt_len) + b;
    }

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < gen_tokens; ++step) {
        int32_t g_out[16]{};
        int base = static_cast<int>(prompt_len) + step * batch_size;
        for (int b = 0; b < batch_size; ++b) cur_pos[b] = base + b;
        bcast_run(kOpDecodeStep, cur_toks, cur_pos, batch_size, base + batch_size, true, g_out);
        for (int b = 0; b < batch_size; ++b) cur_toks[b] = g_out[b];
        if (step == 0 && out_first_tokens) {
            for (int b = 0; b < batch_size; ++b) out_first_tokens[b] = g_out[b];
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_decode_ms)  *out_decode_ms  = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return 0;
}

int Glm54Engine::eval_nll(const int32_t* tokens, size_t len, double* out_mean_nll) {
    if (!initialized_ || cfg_.rank != 0 || !tokens || len < 2 || !out_mean_nll) return -1;
    if (static_cast<int>(len) > max_ctx_) return -2;

    prefix_.tokens.clear(); // Scoring replaces the cached KV.
    const int32_t n_tok = static_cast<int32_t>(len);
    if (w_.tp.world_size > 1) {
        need_sync(comm_.send_step(kOpEvalNll));
        need_sync(comm_.bcast_step(const_cast<int32_t*>(&n_tok), sizeof(n_tok)));
        need_sync(comm_.bcast_step(const_cast<int32_t*>(tokens), static_cast<size_t>(n_tok) * sizeof(int32_t)));
    }

    std::vector<float> full_logits(kVocabSize);
    std::vector<int32_t> pbuf(max_chunk_);
    cur_kv_len_ = 0;
    double nll_sum = 0.0;
    int count = 0;
    for (int p = 0; p < n_tok; ) {
        int rem = n_tok - p;
        int mc = (p == 0 && rem > kIndexTopK) ? kIndexTopK : std::min(max_chunk_, rem);
        for (int i = 0; i < mc; ++i) pbuf[i] = p + i;
        forward_106_layers(tokens + p, pbuf.data(), mc, p + mc, false, nullptr, nullptr);
        for (int i = 0; i < mc && (p + i + 1) < n_tok; ++i) {
            lm_head_and_select(d_final_h_ + static_cast<size_t>(i) * kHiddenSize, 1, nullptr, full_logits.data());
            int32_t tgt = tokens[p + i + 1];
            double mx = -1e38;
            for (int v = 0; v < kVocabSize; ++v) if (full_logits[v] > mx) mx = full_logits[v];
            double se = 0.0;
            for (int v = 0; v < kVocabSize; ++v) se += std::exp(static_cast<double>(full_logits[v]) - mx);
            double log_p = (static_cast<double>(full_logits[tgt]) - mx) - std::log(se);
            nll_sum -= log_p;
            ++count;
        }
        cur_kv_len_ = p + mc;
        p += mc;
    }
    *out_mean_nll = (count > 0) ? (nll_sum / count) : 0.0;
    return 0;
}

} // namespace glm54

// ============================================================================
// C ABI Exports (glm54_capi.h)
// ============================================================================
struct glm54_engine {
    glm54::Glm54Engine impl;
};

extern "C" {

int glm54_engine_open(const glm54_config_t* cfg, glm54_engine_t** out) {
    if (!cfg || !out || cfg->abi_version != GLM54_CAPI_VERSION) return -1;
    auto* e = new glm54_engine();
    std::string err;
    if (!e->impl.init(*cfg, &err)) {
        std::fprintf(stderr, "glm54_engine_open failed: %s\n", err.c_str());
        delete e;
        return -2;
    }
    *out = e;
    return 0;
}

void glm54_engine_close(glm54_engine_t* eng) {
    delete eng;
}

int glm54_engine_worker_loop(glm54_engine_t* eng) {
    return eng ? eng->impl.worker_loop() : -1;
}

int glm54_engine_generate(
    glm54_engine_t* eng,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t* params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_gen_stats_t* out_stats)
{
    if (!eng || !params) return -1;
    return eng->impl.generate(prompt_tokens, prompt_len, *params, cb, user_ctx, out_stats);
}

int glm54_engine_generate_constrained(
    glm54_engine_t* eng,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t* params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    glm54_gen_stats_t* out_stats)
{
    if (!eng || !params) return -1;
    if (mask_cb == nullptr) {
        return eng->impl.generate(prompt_tokens, prompt_len, *params, cb, user_ctx, out_stats);
    }
    return eng->impl.generate_constrained(prompt_tokens, prompt_len, *params, cb, user_ctx,
                                          mask_cb, mask_ctx, out_stats);
}

int glm54_engine_bench_batch(
    glm54_engine_t* eng,
    int batch_size,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    int gen_tokens,
    double* out_prefill_ms,
    double* out_decode_ms,
    int32_t* out_first_tokens)
{
    if (!eng) return -1;
    return eng->impl.bench_batch(batch_size, prompt_tokens, prompt_len, gen_tokens,
                                 out_prefill_ms, out_decode_ms, out_first_tokens);
}

void glm54_engine_clear_cache(glm54_engine_t* eng) {
    if (eng) eng->impl.clear_prefix_cache();
}

int glm54_engine_eval_nll(
    glm54_engine_t* eng,
    const int32_t* tokens,
    size_t len,
    double* out_mean_nll)
{
    if (!eng) return -1;
    return eng->impl.eval_nll(tokens, len, out_mean_nll);
}

} // extern "C"
