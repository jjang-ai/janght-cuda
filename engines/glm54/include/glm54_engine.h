#pragma once

#include "glm54_capi.h"
#include "glm54_comm.h"
#include "glm54_config.h"
#include "glm54_dflash2.h"
#include "glm54_kernels.h"
#include "glm54_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace glm54 {

// Lockstep RPC opcodes broadcast from Rank 0 -> Ranks 1..W-1
enum WorkerOp : uint32_t {
    kOpShutdown    = 0u,
    kOpPrefillStep = 1u, // process M tokens starting at kv_pos
    kOpDecodeStep  = 2u, // process M tokens (1..8: B=1 AR, B=1 MTP verify, or batched B)
    kOpMtpDraft    = 3u, // run MTP Layer 78 draft step (M=1)
    kOpMtpPrefill  = 4u, // populate MTP Layer 78 KV cache from target prefill hidden states!
    kOpResetKv     = 5u, // reset KV length to specified prefix position
    kOpSavePrefix  = 6u, // save exact prefix checkpoint (last hidden + token list)
    kOpLoadPrefix  = 7u, // restore exact prefix checkpoint
    kOpEvalNll     = 8u, // teacher-forced prompt NLL evaluation
    kOpDf2Commit   = 9u, // commit verified target taps into DFlash2 SWA-2048 KV cache
    kOpDf2Propose  = 10u,// run TP=4 CUDA-Graphed DFlash2 masked-block draft proposal
    kOpDf2Reset    = 11u,// reset/truncate DFlash2 KV length
    kOpDf2ResetCommit = 12u, // fused ResetKv + Df2Commit in 1 control RPC!
    kOpDecodeM1       = 13u, // packed M=1 decode (1 inline RDMA write: {tot_kv, do_logits, full_logits, tok, pos})
    kOpDecodeSmall    = 14u, // packed M<=32 no-tree decode (1 inline RDMA write: {hdr[5], toks[32], pos[32]})
};

struct PrefixSnapshot {
    std::vector<int32_t>  tokens;
    int                   kv_len = 0;
    std::vector<uint16_t> last_final_h; // [6144] BF16 (enables ~10 ms 100% exact prompt replay!)
    std::vector<uint16_t> last_raw_h;   // [6144] BF16 (pre-final-norm hidden for MTP!)
    std::vector<uint16_t> swa_ring;     // [28 * 128 * 576] BF16 = 4.13 MiB (exact Cycle-1 SWA state!)
    int32_t               next_greedy_tok = -1;
    int                   swa_lo = 0;   // first position whose Cycle-1 row is still in swa_ring
};

class Glm54Engine {
public:
    Glm54Engine() = default;
    ~Glm54Engine();
    Glm54Engine(const Glm54Engine&) = delete;
    Glm54Engine& operator=(const Glm54Engine&) = delete;

    bool init(const glm54_config_t& cfg, std::string* err = nullptr);
    void destroy();

    // Ranks 1..W-1 headless worker loop
    int worker_loop();

    // Rank 0 main generation API (supports AR, built-in MTP Layer 78 EAGLE drafting, and exact prefix cache!)
    int generate(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const glm54_sample_params_t& params,
        glm54_token_cb_t cb,
        void* user_ctx,
        glm54_gen_stats_t* out_stats);

    // Rank 0 constrained AR generation API (0 overhead delegation to generate() when mask_cb == nullptr)
    int generate_constrained(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const glm54_sample_params_t& params,
        glm54_token_cb_t cb,
        void* user_ctx,
        glm54_logit_mask_cb_t mask_cb,
        void* mask_ctx,
        glm54_gen_stats_t* out_stats);

    // Batched decode benchmark (B concurrent independent sequences in lockstep!)
    int bench_batch(
        int batch_size,
        const int32_t* prompt_tokens,
        size_t prompt_len,
        int gen_tokens,
        double* out_prefill_ms,
        double* out_decode_ms,
        int32_t* out_first_tokens);

    void clear_prefix_cache();

    int eval_nll(const int32_t* tokens, size_t len, double* out_mean_nll);

    const LoadedRankWeights& weights() const noexcept { return w_; }
    const comm::DirectComm&  comm()    const noexcept { return comm_; }

private:
    void need_sync(bool ok);  // ends the process if an exchange between ranks failed
    void forward_106_layers_body(
        int M,
        int total_kv_after,
        const int32_t* d_total_kv_ptr,
        int fixed_mla_splits,
        bool run_sparse_indexer,
        bool compute_logits,
        int32_t* out_greedy,
        float* out_logits_full_r0,
        bool graph_capturing);

    void invalidate_graphs();
    // Inputs: `h_tokens[0..M-1]`, `total_kv_after` (total valid KV positions after writing this chunk).
    // Outputs: `d_final_h_ [M, 6144]` (post-norm), `d_h_ [M, 6144]` (pre-norm for MTP), and optional
    //          global greedy token IDs `out_greedy[0..M-1]` via TP=4 vocab-sharded lm_head!
    void forward_106_layers(
        const int32_t* h_tokens,
        const int32_t* h_pos_1d,
        int M,
        int total_kv_after,
        bool compute_logits,
        int32_t* out_greedy,
        float* out_logits_full_r0 = nullptr,
        const int32_t* h_kv_slot = nullptr,
        const int32_t* h_tree_parent = nullptr,
        bool allow_graph = true);

    // Run a single physical layer (either prelude, loop cycle 0, loop cycle 1 dual-bank, coda, or MTP L78!)
    // Returns true if `next_norm_out` also wrote its FP16 mirror into `gh_.d_x_fp16`.
    bool run_physical_layer(
        const LayerWeights& lw,
        int layer_idx,
        int cycle,               // 0 for prelude/cycle0/coda/mtp; 1 for loop cycle 1 dual-bank!
        int kv_bank_idx,         // 0..77 for main layers, 78 for MTP
        int swa_bank_idx,        // 0..27 for cycle 1, -1 otherwise
        int idx_bank_idx,        // 0..20 for main full indexers, 21 for MTP, -1 if shared
        int M,
        int total_kv_after,
        const int32_t* d_topk_in,
        int32_t* d_topk_out,
        const int32_t* d_topk_cnt_in,
        int32_t* d_topk_cnt_out,
        bool save_cycle0_topk,
        const int32_t* d_total_kv_ptr = nullptr,
        int fixed_mla_splits = 0,
        bool force_sparse_indexer = false,
        bool skip_in_norm = false,
        const __nv_bfloat16* next_norm_w = nullptr,
        __nv_bfloat16* next_norm_out = nullptr,
        bool in_norm_fp16_ready = false);

    // Run MTP Layer 78 draft step for 1 token (tok_id, prev_hidden_bf16, pos_id) -> returns drafted next token!
    int32_t run_mtp_step(int32_t tok_id, const __nv_bfloat16* d_prev_hidden, int pos_id, int total_kv_after);
    // Warm up MTP Layer 78 KV cache over a prefill chunk's target hidden states (d_h_seq[0..M-1], next_toks[0..M-1])!
    void run_mtp_prefill(const int32_t* h_next_tokens, const __nv_bfloat16* d_prev_h_seq,
                         const int32_t* h_pos_1d, int M, int total_kv_after);

    // Compute TP=4 vocab-sharded lm_head + global argmax (or full logits AllGather to Rank 0 for sampling)
    void lm_head_and_select(
        const __nv_bfloat16* d_norm_h,
        int M,
        int32_t* out_greedy,
        float* out_logits_full_r0,
        bool norm_fp16_ready = false);

    int32_t sample_from_logits(
        const float* logits_full,
        const glm54_sample_params_t& params,
        const std::vector<int32_t>& history,   // the prompt, then the reply so far
        size_t prompt_len,
        uint64_t& rng_state);

    glm54_config_t     cfg_{};
    LoadedRankWeights  w_{};
    comm::DirectComm   comm_{};
    kernels::GemmHandle gh_{};
    cudaStream_t       stream_ = nullptr;

    // Limits & Zero-Duplication DCP=TP=4 state
    int  max_ctx_       = 32768;
    int  local_ctx_     = 32768; // == max_ctx_ when !dcp_active_; == (max_ctx_ + 3) >> 2 when DCP=4!
    int  local_swa_cap_ = kLoopSwaCap;
    bool dcp_active_    = false;
    int  dcp_rank_      = 0;
    int  dcp_world_     = 1;
    int  dcp_m_cap_     = 128;   // sub-chunk for Exact FP32 DCP Q-AG + O-RS4 (decode/verify & >32K prefill!)
    int  dcp_gather_kv_ = 0;     // Ring-KV gather buffer capacity (min(max_ctx_, 32768) when dcp_active_)
    int  max_chunk_     = 4096;
    int  max_splits_    = 16;

    // 100% Lossless Exact BF16 KV Cache:
    //   - Main 78 full banks (prelude 0..25, loop cycle 0 26..53, coda 54..77) + 1 MTP bank (78) = 79 banks
    //     Each bank: [max_ctx_, 576] BF16 -> 79 * 1152 B = 91,008 B/tok (~2.8 GiB @ 32K ctx!)
    //   - Cycle-1 SWA-128 ring banks (28 layers x 128 tokens x 576 BF16 = 4.13 MiB total!!)
    //   - Full Indexer K cache: 22 banks (21 main + 1 MTP) x [max_ctx_, 128] BF16 (~180 MiB @ 32K ctx!)
    __nv_bfloat16* d_kv_main_  = nullptr; // [79, max_ctx_, 576]
    __nv_bfloat16* d_kv_swa_   = nullptr; // [28, 128, 576]
    __nv_bfloat16* d_swa_pf_scratch_ = nullptr; // [max_chunk_ + 128, 576] exact race-free linear Cycle-1 SWA prefill!
    __nv_bfloat16* d_idx_k_    = nullptr; // [22, max_ctx_, 128]

    // Saved Cycle-0 top-k indices for all 28 loop layers (reused verbatim in Cycle 1!)
    //   [28, max_chunk_, 2048] int32? Wait: only 7 full indexers inside layers 26..53 (26,30,34,38,42,46,50)!
    //   So we only need 7 unique banks -> 7 * 512 * 2048 * 4 B = 28 MiB!! (NOT 28 * 512 * 2048 = 112 MiB!)
    int32_t* d_loop_topk_      = nullptr; // [7, max_chunk_, 2048] int32
    int32_t* d_cur_topk_       = nullptr; // [max_chunk_, 2048] int32 (rolling IndexShare buffer)
    int32_t* d_loop_topk_cnt_  = nullptr; // [7, max_chunk_] int32 (DCP=4 local topk counts)
    int32_t* d_cur_topk_cnt_   = nullptr; // [max_chunk_] int32 (DCP=4 rolling local topk counts)

    // DCP=TP=4 zero-duplication scratch (nullptr when !dcp_active_)
    __nv_bfloat16* d_dcp_q_sh_    = nullptr; // [dcp_m_cap_, 16, 576]
    __nv_bfloat16* d_dcp_q_all_   = nullptr; // [4, dcp_m_cap_, 16, 576]
    float*         d_dcp_o_all_   = nullptr; // [4, dcp_m_cap_, 16, 516] FP32 (0-ULP exact!)
    __nv_bfloat16* d_dcp_kv_tmp_  = nullptr; // [dcp_gather_kv_, 576] Ring-KV AllGather raw scratch
    __nv_bfloat16* d_dcp_kv_ag_   = nullptr; // [dcp_gather_kv_, 576] uninterleaved KV/Idx scratch
    __nv_bfloat16* d_dcp_swa_ag_  = nullptr; // [kLoopSwaCap, 576] uninterleaved Cycle-1 SWA scratch
    uint32_t*      d_dcp_hist_    = nullptr; // [idx_score_cap_m_, 256]
    uint32_t*      d_dcp_prefix_  = nullptr; // [idx_score_cap_m_]
    int32_t*       d_dcp_rem_     = nullptr; // [idx_score_cap_m_]
    uint32_t*      d_dcp_gteq_loc_= nullptr; // [idx_score_cap_m_, 4]
    uint32_t*      d_dcp_gteq_all_= nullptr; // [4, idx_score_cap_m_, 4]

    // Core activation workspace (< 220 MiB total!)
    int32_t*       d_tokens_      = nullptr; // [max_chunk_]
    int32_t*       d_pos_1d_      = nullptr; // [max_chunk_]
    __nv_bfloat16* d_h_           = nullptr; // [max_chunk_, 6144]
    __nv_bfloat16* d_final_h_     = nullptr; // [max_chunk_, 6144]
    __nv_bfloat16* d_cycle_in_    = nullptr; // [max_chunk_, 6144]
    float*         d_beta_        = nullptr; // [max_chunk_]
    __nv_bfloat16* d_norm_        = nullptr; // [max_chunk_, 6144]
    __nv_bfloat16* d_branch_      = nullptr; // [max_chunk_, 6144]
    __nv_bfloat16* d_qkv_shard_   = nullptr; // [max_chunk_, qkv_a_count]
    __nv_bfloat16* d_qkv_full_    = nullptr; // [max_chunk_, 2624]
    __nv_bfloat16* d_q_resid_     = nullptr; // [max_chunk_, 2048]
    __nv_bfloat16* d_q_full_      = nullptr; // [max_chunk_, heads_count * 256]
    __nv_bfloat16* d_q_abs_       = nullptr; // [max_chunk_, heads_count * 512]
    __nv_bfloat16* d_o_lat_       = nullptr; // [max_chunk_, heads_count * 512]
    __nv_bfloat16* d_o_proj_in_   = nullptr; // [max_chunk_, heads_count * 256]
    float*         d_attn_split_  = nullptr; // [max_chunk_ * heads_count * max_splits_ * 514]
    __nv_bfloat16* d_dense_gu_    = nullptr; // [max_chunk_, 2 * dense_i_count]
    __nv_bfloat16* d_dense_inter_ = nullptr; // [max_chunk_, dense_i_count]

    // Indexer scratch
    __nv_bfloat16* d_idx_q_       = nullptr; // [max_chunk_, 32 * 128]
    __nv_bfloat16* d_idx_k_tmp_   = nullptr; // [max_chunk_, 128]
    __nv_bfloat16* d_idx_w_       = nullptr; // [max_chunk_, 32]
    float*         d_idx_scores_  = nullptr; // [max_chunk_, max_ctx_] (chunked to max 64 queries/pass to cap RAM!)
    int            idx_score_cap_m_ = 64;

    // MTP scratch
    __nv_bfloat16* d_mtp_embed_   = nullptr; // [1, 6144]
    __nv_bfloat16* d_mtp_prev_h_  = nullptr; // [8, 6144] (stores pre-norm hidden of last verify block!)
    __nv_bfloat16* d_mtp_cat_     = nullptr; // [1, 12288]
    __nv_bfloat16* d_mtp_eh_sh_   = nullptr; // [1, eh_count]
    __nv_bfloat16* d_mtp_h_       = nullptr; // [1, 6144]
    __nv_bfloat16* d_mtp_norm_h_  = nullptr; // [1, 6144]

    // LM head & argmax scratch
    __nv_bfloat16* d_logits_sh_   = nullptr; // [16, vocab_count]
    float*         d_arg_val_     = nullptr; // [64]
    int32_t*       d_arg_idx_     = nullptr; // [64]
    uint64_t*      d_arg_pair_loc_= nullptr; // [64] packed (float v, int32 id) for in-graph GPU AllGather!
    uint64_t*      d_arg_pair_all_= nullptr; // [256] [4, 64] gathered across TP=4!
    int32_t*       d_total_kv_       = nullptr; // [1] dynamic total_kv_after for CUDA Graphs!
    int32_t*       d_kv_slot_        = nullptr; // [32] physical KV slot for Same-M Tree Forking
    int32_t*       d_tree_parent_    = nullptr; // [32] -1 for trunk, base_kv+j for fork leaf
    int32_t*       h_tokens_pin_     = nullptr; // [32] pinned
    int32_t*       h_pos_pin_        = nullptr; // [32] pinned
    int32_t*       h_kv_slot_pin_    = nullptr; // [32] pinned
    int32_t*       h_tree_parent_pin_= nullptr; // [32] pinned
    int32_t*       h_total_kv_pin_   = nullptr; // [1] pinned
    float*         h_arg_val_pin_    = nullptr; // [32] pinned
    int32_t*       h_arg_idx_pin_    = nullptr; // [32] pinned
    std::vector<uint16_t> h_logits_sh_;

    struct DecodeGraph {
        cudaGraph_t     graph    = nullptr;
        cudaGraphExec_t exec     = nullptr;
        uint64_t        ring_ops = 0;
    };
    struct GraphSlot { uint64_t key = 0; DecodeGraph g{}; };
    std::vector<GraphSlot> decode_graphs_;

    // MoE workspace
    kernels::MoeScratch moe_sc_{};

    // Native TP=1/2/4 DFlash2 Speculative Drafter (Inferact/GLM-5.4-DFlash2)
    DFlash2RankWeights      df2_w_{};
    DFlash2Runtime          df2_{};
    AdaptiveDraftController df2_ctrl_{};
    __nv_bfloat16*          d_df2_taps_ = nullptr; // [2048, 5 * 6144] BF16 (120 MiB)

    // Exact prefix cache (single hot checkpoint for multi-turn / 32K prompt replay!)
    PrefixSnapshot prefix_{};
    int            cur_kv_len_  = 0;
    int            cur_mtp_kv_  = 0;
    int            swa_lo_      = 0;     // rank 0: first position whose Cycle-1 row is still in the SWA ring
    bool           initialized_ = false;
};

} // namespace glm54
