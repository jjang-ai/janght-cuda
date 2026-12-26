#pragma once

#include "hy41_comm.h"
#include "hy41_config.h"
#include "hy41_engram.h"
#include "hy41_kernels.h"
#include "hy41_weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hy41 {

struct EngineConfig {
    std::string pack_dir;
    std::string engram_dir;         // defaults to pack_dir if empty
    int         rank           = 0;
    int         world_size     = 1; // 1, 2, or 4
    int         max_seq_len    = 65536;
    int         prefill_chunk  = 8192;
    bool        enable_dfly2   = true;
    int         dfly_draft_k   = 7;    // Max adaptive draft K (1..7; auto-scales 3..K from acceptance + conf_stop!)
    bool        dfly_fuse012   = true;
    float       dfly_conf_stop = 0.55f; // trained DFly2.1 confidence_head adaptive early exit (0=off)
    bool        enable_graphs  = true;
    bool        enable_engram  = true;
    bool        enable_mxfp8   = true;  // Block-32 OCP MXFP8 (UE8M0) linear shadows (override: HY41_EXACT_BF16=1)
    bool        enable_cert_lm = true;  // 100% 0-ULP Certified INT8-g32 Target LM head (override: HY41_CERT_HEAD=0)
    size_t      engram_lru_mb  = 512;
    int         chat_cache_mb  = 0;    // memory per rank for the KV of earlier chats, so a chat that comes back is not read again (0 = off)
    bool        profile_layers = false;
    comm::CommConfig comm_cfg;
};

struct SamplingParams {
    float    temperature = 0.0f; // 0 = greedy argmax (0-ULP deterministic)
    float    top_p       = 1.0f;
    int      top_k       = -1;
    uint64_t seed        = 42;
    int      max_tokens  = 256;
    bool     use_dfly2   = true;
    std::vector<int32_t> stop_tokens;
    // Optional token-level logit mask (e.g., JSON Schema FSM).
    // Called on Rank 0, once per token, with the tokens before it. DFly2.1 stays on: drafts count only where the masked target agrees.
    std::function<void(const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset)> logit_mask_fn;
    float    repetition_penalty = 1.0f; // 0.01 to 100; 1 = off
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
};

struct StepTiming {
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    int    prompt_tokens     = 0;
    int    cached_tokens     = 0;
    int    generated_tokens  = 0;
    int    dfly_steps        = 0;
    int    dfly_accepted     = 0;
    int    dfly_drafted      = 0;
    double ttft_ms           = 0.0;
    double avg_accept_len    = 0.0;
    double prefill_tps       = 0.0;
    double decode_tps        = 0.0;
};

struct LayerProfile {
    double engram_ms = 0.0;
    double ihc_ms    = 0.0;
    double attn_ms   = 0.0;
    double comm_ms   = 0.0;
    double moe_ms    = 0.0;
    double lm_ms     = 0.0;
    double dfly_ms   = 0.0;
    int    steps     = 0;
};

// ============================================================================
// Sequence KV + Compressed Indexer + Engram Tail State (with O(1) rollback!)
// ============================================================================
struct DsaLayerState {
    __nv_bfloat16* d_c_kv          = nullptr; // [max_seq_len, 512]
    __nv_bfloat16* d_k_pe          = nullptr; // [max_seq_len, 64]
    __nv_bfloat16* d_grp_keys      = nullptr; // [max_seq_len / 4 + 16, 128]
    __nv_bfloat16* d_tail_keys     = nullptr; // [4, 128]
    int32_t*       d_last_topk_row = nullptr; // [2048] sparse token IDs for DFly2.1 KV share!
    int            len             = 0;
    int            group_count     = 0;
    int            tail_len        = 0;
    int            tail_base_pos   = 0;
    int            last_topk_k     = 0;

    // O(1) DFly2.1 verify rollback snapshot
    __nv_bfloat16* d_saved_tok_keys = nullptr; // [16, 128]
    int32_t*       d_saved_topk_rows= nullptr; // [8, 2048]
    int32_t*       d_prev_topk_row  = nullptr; // [2048]
    int            saved_len        = 0;
    int            saved_grp_count  = 0;
    int            saved_tail_len   = 0;
    int            saved_tail_base  = 0;
    int            saved_topk_k     = 0;
    int            prev_topk_k      = 0;
};

struct SwaLayerState {
    static constexpr int kRingCap = 16384; // >= 512 + max_chunk(8192) + 64 (zero overwrite!)
    __nv_bfloat16* d_c_kv = nullptr;       // [kRingCap, 512]
    __nv_bfloat16* d_k_pe = nullptr;       // [kRingCap, 64]
    int            len    = 0;
};

struct SeqState {
    int seq_len = 0;
    int swa_valid_from = 0; // Earliest SWA ring position guaranteed populated across all ranks
    int written_len = 0; // longest seq_len since the last reset: the SWA rings are overwritten up to here
    std::vector<int32_t> token_history;
    engram::EngramTail engram_tail{};
    std::array<DsaLayerState, 12> dsa;
    std::array<SwaLayerState, 30> swa;
};

// A copy of SeqState for a chat that is not the current one: only the rows in use, in one block of device memory.
struct SavedChat {
    std::vector<int32_t> tokens;
    int swa_from = 0;             // SWA rows [swa_from, tokens.size()) are in the copy
    int group_count = 0, tail_len = 0, tail_base_pos = 0;
    engram::EngramTail engram_tail{};
    uint8_t* d_rows = nullptr;
    size_t   bytes  = 0;
};

// ============================================================================
// Hy4.1-flash Native Blackwell Engine (TP=1 / TP=2 / TP=4 + DFly2.1 + Prefix Cache)
// ============================================================================
class Hy41Engine {
public:
    Hy41Engine();
    ~Hy41Engine();
    Hy41Engine(const Hy41Engine&) = delete;
    Hy41Engine& operator=(const Hy41Engine&) = delete;

    bool init(const EngineConfig& cfg, std::string* err = nullptr);
    void destroy();

    int  rank() const noexcept { return cfg_.rank; }
    int  world_size() const noexcept { return cfg_.world_size; }
    int  max_seq_len() const noexcept { return cfg_.max_seq_len; } // longest prompt generate() takes
    bool has_dfly2() const noexcept { return weights_.dfly.present && cfg_.enable_dfly2; }
    const ModelWeights& weights() const noexcept { return weights_; }
    const comm::DirectComm& comm() const noexcept { return comm_; }
    const engram::EngramProvider& engram() const noexcept { return engram_; }

    // Reset active sequence state (chats kept by chat_cache_mb stay)
    void reset_sequence();

    // Forward `n` tokens, updating KV/Indexer/Engram state, writing FP32 logits for the last
    // `logit_rows` tokens (`1..n`) into `out_logits_f32` (on rank 0 if non-null, full vocab [logit_rows, 120832]).
    // When `record_rollback` is true, records O(1) DFly2.1 verify journal so caller can call `commit_verify(accepted)`.
    bool forward_tokens(
        const int32_t* tokens, int n, int logit_rows,
        float* out_logits_f32_host,
        bool record_rollback = false,
        int32_t* out_greedy_toks = nullptr,
        bool gather_all_hidden = false);

    // Commit `retained` tokens (`1..verify_n`) from the last `record_rollback=true` forward,
    // rolling back KV/Indexer/Engram tail in O(1) GPU time!
    bool rollback_verify(int retained, int verify_n);

    // High-level generation (Rank 0 drives; ranks 1..TP-1 run `run_worker_loop()`).
    // Supports automatic prefix-cache reuse (exact Replay TTFT!) + DFly2.1 speculative decoding!
    bool generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_ids,
        StepTiming* timing = nullptr,
        std::function<bool(int32_t)> on_token = nullptr);

    // Exact FP64 NLL measurement (both Prefill single-pass & M=1 Decode step-by-step) for lossless verification!
    bool compute_prompt_nll(const std::vector<int32_t>& tokens, double& out_nll, bool step_by_step_m1 = false);

    // Worker main loop for ranks 1..TP-1 (blocks until shutdown signal from Rank 0)
    int run_worker_loop();
    // Rank 0 sends shutdown to workers
    void stop_workers();

    // Profiling
    void reset_profile();
    LayerProfile get_profile() const;

    // Internal DFly2.1 accessors (implemented in hy41_dfly2.cu)
    bool dfly2_init(std::string* err);
    void dfly2_destroy();
    bool dfly2_propose(
        int32_t anchor_tok,
        const __nv_bfloat16* d_target_post_norm_hidden, // [3072]
        int draft_k,
        float temperature, float top_p, uint64_t& rng_state,
        std::vector<int32_t>& out_draft_toks,
        std::vector<float>* out_draft_probs = nullptr); // [drafts, kVocab], what each draft was drawn from

private:
    EngineConfig           cfg_;
    ModelWeights           weights_;
    comm::DirectComm       comm_;
    engram::EngramProvider engram_;
    SeqState               state_;
    LayerProfile           prof_{};

    cudaStream_t   stream_          = nullptr;
    cudaStream_t   comm_stream_     = nullptr;
    cudaEvent_t    ev_comp_to_comm_ = nullptr;
    cudaEvent_t    ev_comm_to_comp_ = nullptr;
    cublasHandle_t cublas_          = nullptr;

    // Pre-computed RoPE inverse frequencies on GPU
    float* d_inv_freq_dsa_ = nullptr; // [32]
    float* d_inv_freq_swa_ = nullptr; // [32]

    // Target workspace buffers (sized for max_chunk = cfg_.prefill_chunk)
    struct Workspace;
    std::unique_ptr<Workspace> ws_;

    // DFly2.1 workspace buffers (defined in hy41_dfly2.cu)
    struct DflyWorkspace;
    DflyWorkspace* dfly_ws_ = nullptr;

    // Last post-norm hidden state [3072] for DFly2.1 anchor!
    __nv_bfloat16* d_last_post_norm_ = nullptr;

    // Last Engram span for rollback
    engram::EngramHashSpan last_engram_span_;

    // Prefix cache snapshot (reuses exact prefix if new prompt extends/shares existing state)
    int prefix_match_len(const std::vector<int32_t>& prompt_ids) const;
    bool truncate_sequence_to(int keep_len);

    // Earlier chats (chat_cache_mb), oldest first. Rank 0 decides, every rank keeps the same list.
    std::vector<SavedChat> saved_chats_;
    int last_prompt_len_ = 0;
    // These return false if the ranks no longer reach each other
    bool switch_chat(const std::vector<int32_t>& prompt_ids); // rank 0: put the current chat aside, bring back the one this prompt continues
    bool chat_step(int op, int arg, bool* room = nullptr);    // rank 0: tell the workers, then run_chat_step()
    bool run_chat_step(int op, int arg, bool* room = nullptr); // every rank
    int  first_swa_row_to_save() const;                       // -1 if the current chat could not be continued from a copy
    void copy_chat(SavedChat& c, bool save);

    // Internal step execution (all ranks execute identically!)
    bool execute_forward_impl(
        const int32_t* tokens, int n, int logit_rows,
        bool record_rollback, bool need_full_logits,
        float* h_full_logits_out, int32_t* h_greedy_out,
        bool allow_graph = true, bool gather_all_hidden = false);

    // Wave 6C: Sequence-Parallel DP-Prefill + Blackwell FP8 FlashMLA + NVFP4 MoE AG + MXFP8 RS!
    bool execute_dp_prefill_impl(
        const int32_t* tokens, int n, int logit_rows,
        bool gather_all_hidden, bool need_full_logits,
        float* h_full_logits_out, int32_t* h_greedy_out);

    bool sample_token_from_logits(
        const float* logits, int vocab,
        const SamplingParams& params, uint64_t& rng_state,
        int32_t& out_tok, float* out_probs = nullptr); // [vocab], the distribution drawn from (temperature > 0)
};

} // namespace hy41
