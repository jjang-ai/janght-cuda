#pragma once

#include "muse_comm.h"
#include "muse_config.h"
#include "muse_dflash2.h"
#include "muse_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace muse {

struct EngineOptions {
    std::string model_dir;
    std::string drafter_dir;            // optional explicit dflash2 dir (auto-discovered if empty)
    int   rank            = 0;
    int   world_size      = 1;          // 1, 2, or 4
    std::string peer_ip;                // for world_size == 2 or rank 0 IP
    std::vector<std::string> all_peer_ips; // rank-ordered IPs for world_size == 4
    int   tcp_port        = 29720;
    std::vector<std::string> ib_devs;
    int   max_ctx         = 65536;      // full-attention KV capacity (scales cleanly up to 262K+ on 128GB UMA!)
    int   prefill_chunk   = 0;          // 0 = auto (2048 on 1x, 4096 on 2x, 8192 on 4x Spark)
    bool  enable_dflash2  = true;       // enable DFlash2 adaptive speculative decoding
    bool  enable_tree     = true;       // enable DFlash2 top-2 tree branching when confidence dips
    bool  enable_lookup   = true;       // enable zero-cost verbatim prompt-lookup/SAM drafting
    bool  enable_graphs   = true;       // enable CUDA Graph capture for decode/verify
    bool  enable_prefix   = true;       // enable exact prefix KV reuse across turns
    int   fixed_draft_k   = 0;          // 0 = adaptive; >0 = force fixed draft depth K (for ablation!)
    std::function<void()> on_prefill_chunk;
};

struct SamplingParams {
    int      max_tokens   = 256;
    float    temperature  = 0.0f;       // 0.0 = greedy; >0 = deterministic seeded Philox4x32 Gumbel-Max!
    int      top_k        = 64;
    float    top_p        = 0.95f;
    float    min_p        = 0.0f;
    uint64_t seed         = 42;
    bool     ignore_eos   = false;
    float    draw_scale   = 0.7f;       // DFlash2 T>0 Gumbel draft steering weight
    // Optional constrained-decoding logit mask callback: given tokens generated so far,
    // fills `allowed_bitset` with `(vocab_size + 63) / 64` 64-bit words (bit `id == 1` => allowed;
    // empty bitset => skip masking for this step). Disables DFlash2 drafting when set; zero overhead when empty.
    std::function<void(const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset)> logit_mask_fn;
    float    repetition_penalty = 1.0f; // 0.01 to 100; 1 = off. Words of the prompt and the answer
    float    presence_penalty   = 0.0f; // words of the answer only
    float    frequency_penalty  = 0.0f;
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    int      prompt_tokens  = 0;
    int      cached_tokens  = 0;
    int      max_tokens     = 0;        // requested max_tokens, lowered to what still fits in the KV cache
    double   ttft_ms        = 0.0;
    double   decode_ms      = 0.0;
    double   total_ms       = 0.0;
    double   prefill_tps    = 0.0;
    double   decode_tps     = 0.0;
    AdaptiveSpecStats spec;
};

using TokenCallback = std::function<bool(int32_t token_id, bool finished)>;

// Control operations sent from Rank 0 -> Rank 1 over RDMA mailbox / TCP
enum class CtrlOp : uint32_t {
    PrefillChunk = 1,
    ForwardStep  = 2,
    ResetKv      = 3,
    DFlashCommit = 4,
    DFlashPropose= 5,
    Sample       = 6,
    TreePromote  = 7,
    TruncateKv   = 8,
    ApplyLogitMask = 9,
    Penalize     = 10,
    Shutdown     = 99,
};

class MuseEngine {
public:
    MuseEngine() = default;
    ~MuseEngine();
    MuseEngine(const MuseEngine&) = delete;
    MuseEngine& operator=(const MuseEngine&) = delete;

    bool init(const EngineOptions& opts, std::string* err = nullptr);
    void destroy();

    const MuseModelConfig& config() const { return weights_.cfg; }
    const MuseWeights&     weights() const { return weights_; }
    bool                   has_dflash2() const { return dflash2_.active(); }
    void                   set_dflash2_enabled(bool en) { opts_.enable_dflash2 = en; }
    void                   set_tree_enabled(bool en) { opts_.enable_tree = en; }
    void                   set_lookup_enabled(bool en) { opts_.enable_lookup = en; }
    void                   set_fixed_draft_k(int k) { opts_.fixed_draft_k = k; }
    int                    rank() const { return opts_.rank; }
    int                    world_size() const { return opts_.world_size; }
    bool                   healthy() const { return initialized_ && comm_.alive(); }  // false: it answers no more requests

    // Rank 0 main entry point: prefill (with automatic prefix KV reuse) + adaptive DFlash2/AR decode!
    bool generate(
        const std::vector<int32_t>& prompt_tokens,
        const SamplingParams& params,
        GenerateResult& res,
        TokenCallback on_token = nullptr,
        std::string* err = nullptr);

    // Rank 1 lockstep worker loop (blocks until CtrlOp::Shutdown received from Rank 0).
    bool run_worker_loop(std::string* err = nullptr);

    // Explicitly flush cached KV state (e.g., for cold-prefill benchmarking).
    void clear_kv_cache();

private:
    // Forward `M` tokens starting at `start_pos`.
    // When `need_logits > 0`, computes LM-head logits for the last `need_logits` rows (1 for prefill/AR, M for verify!).
    // When `capture_taps == true`, saves target layer taps for DFlash2.
    void forward_rows(
        const int32_t* h_tokens,
        const int32_t* h_positions,  // nullptr => contiguous start_pos + r
        int M,
        int start_pos,
        int need_logits,
        bool capture_taps,
        const uint32_t* h_tree_mask = nullptr);

    // Sample `M` logit rows (`d_logits_ + logit_row_off * vocab_loc`) with TP=2 exchange if needed -> `h_out_tokens[M]`.
    // False when another Spark is gone: the tokens are then meaningless.
    bool sample_rows(
        int M,
        const SamplingParams& params,
        int start_step_pos,
        std::vector<int32_t>& h_out_tokens,
        int logit_row_off = 0);

    // Apply optional constrained-decoding allowed bitset to `d_logits_` (row 0) before `sample_rows`.
    bool apply_logit_mask(const std::vector<int32_t>& generated, const SamplingParams& params);
    void apply_logit_mask_words(const uint64_t* h_words, size_t n_words);

    // Repetition / presence / frequency penalties on the first `n_rows` rows of `d_logits_`. Every rank counts the words itself, so only new ones are sent.
    struct PenaltyCmd {
        float   repetition, presence, frequency;
        int32_t n_prompt;   // -1 = same answer as last time; else a new answer starts and this many prompt words follow
        int32_t n_said;     // then the words added to the answer since last time
        int32_t n_rows;     // then, for each row, the row it continues (-1 = the answer itself) and the drafted word it adds
    };
    // False when a message to the other ranks is lost.
    bool penalize(const SamplingParams& params, const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer,
                  const std::vector<int32_t>& rows);
    void penalize_rows(const PenaltyCmd& cmd, const int32_t* words);

    // On Tree Verify hit: promote fork KV slot & tap row (`src_row -> dst_row`) cleanly across all layers.
    void promote_tree_fork(int pos, int src_row, int dst_row, bool has_taps);

    void forward_rows_body(
        int M,
        int start_pos,
        int need_logits,
        bool capture_taps,
        bool has_positions,
        bool has_tree_mask,
        const int32_t* d_start_pos_ptr,
        int swa_splits,
        int full_splits);

    void invalidate_graphs();

    struct ForwardGraph {
        cudaGraph_t     graph    = nullptr;
        cudaGraphExec_t exec     = nullptr;
        uint64_t        ring_ops = 0;
    };

    EngineOptions   opts_;
    MuseWeights     weights_;
    DFlash2Weights  dflash_weights_;
    comm::DirectComm comm_;
    DFlash2Runtime  dflash2_;
    AdaptiveDraftController controller_;

    cudaStream_t stream_ = nullptr;
    std::atomic<bool> initialized_{false}; // also read by health probes

    // KV Cache:
    //   - Sliding window layers (39/52): circular buffer of size `swa_cap_` (2048 + 64) -> ~78 MiB total!
    //   - Full NoPE layers (13/52): linear buffer of size `full_cap_` (`max_ctx`) -> ~13 MiB / 1K tok!
    int swa_cap_  = 2112;
    int full_cap_ = 65536;
    std::vector<__nv_bfloat16*> d_k_cache_;
    std::vector<__nv_bfloat16*> d_v_cache_;

    // Prefix cache tracking (exact token sequence currently resident in KV cache)
    std::vector<int32_t> cached_seq_;

    // Activation & scratch buffers (sized for `max_chunk_ = max(prefill_chunk, 64)`)
    int max_chunk_ = 2048;
    int32_t*       d_tokens_     = nullptr;
    int32_t*       d_positions_  = nullptr;
    uint32_t*      d_tree_mask_  = nullptr;
    __nv_bfloat16* d_x_          = nullptr; // [max_chunk, hidden]
    __nv_bfloat16* d_norm_       = nullptr; // [max_chunk, hidden]
    __nv_bfloat16* d_q_          = nullptr; // [max_chunk, q_out_loc]
    __nv_bfloat16* d_k_          = nullptr; // [max_chunk, kv_out_loc]
    __nv_bfloat16* d_v_          = nullptr; // [max_chunk, kv_out_loc]
    __nv_bfloat16* d_agate_      = nullptr; // [max_chunk, q_out_loc]
    __nv_bfloat16* d_attn_       = nullptr; // [max_chunk, q_out_loc]
    __nv_bfloat16* d_o_          = nullptr; // [max_chunk, hidden]
    __nv_bfloat16* d_act_        = nullptr; // [max_chunk, inter_loc]
    __nv_bfloat16* d_taps_       = nullptr; // [max_chunk, num_taps * hidden]
    float*         d_logits_     = nullptr; // [max_verify, vocab_loc]
    float*         d_split_buf_  = nullptr; // Split-KV attention scratch
    // INT8 pre-quantization scratch (shared across layers!)
    int8_t*        d_xq_         = nullptr; // [max_chunk, max(hidden, inter_loc)]
    float*         d_dx_         = nullptr; // [max_chunk, max(hidden, inter_loc)/32]
    float*         d_sx_         = nullptr; // [max_chunk, max(hidden, inter_loc)/32]
    // Sampling scratch
    void*          d_best_       = nullptr; // TopKCand [32]
    void*          d_pkt_        = nullptr; // RowFilterPacket [32]
    void*          h_best_       = nullptr; // pinned TopKCand [32]
    void*          h_pkt_        = nullptr; // pinned RowFilterPacket [32]
    // Graph-safe device scalar start_pos + pinned staging & CUDA Graph cache (1x & 2x Spark!)
    int32_t*       d_start_pos_  = nullptr;
    int32_t*       h_start_pos_  = nullptr;
    int32_t*       h_tokens_pin_ = nullptr; // [32]
    int32_t*       h_pos_pin_    = nullptr; // [32]
    uint32_t*      h_mask_pin_   = nullptr; // [32]
    std::unordered_map<uint64_t, ForwardGraph> fwd_graphs_;
    bool           has_any_jangh_= false;
    // Lazy-allocated constrained-decoding bitmask scratch (0 B / 0 ns when unused!)
    uint64_t*             d_logit_mask_       = nullptr;
    size_t                d_logit_mask_words_ = 0;
    std::vector<uint64_t> h_logit_mask_;
    // Penalties: how often each word is in the answer (0 = prompt only), how much of the answer is counted, and the GPU list
    std::unordered_map<int32_t, int32_t> said_;
    size_t                 said_n_          = 0;
    kernels::TokenPenalty* d_penalties_     = nullptr;
    size_t                 d_penalties_cap_ = 0;
    std::vector<kernels::TokenPenalty> h_penalties_;
};

} // namespace muse
