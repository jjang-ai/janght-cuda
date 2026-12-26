#pragma once

#include "janght_capi.h"
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_comm.h"
#include "ds41j_engram.h"
#include "ds41j_kernels.h"
#include "ds41j_attn.h"
#include "ds41j_dspark.h"
#include "ds41j_loop.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41j {

namespace vision {
bool encode_image_1214(
    const VisionWeights& vw,
    cublasLtHandle_t lt,
    const float* h_patches_f32,
    int n_vit_h, int n_vit_w,
    __nv_bfloat16* d_out_span,
    cudaStream_t s
);
} // namespace vision

// Internal request/sampling/cache descriptors used by ds41j::Engine
struct EngineReqParams {
    uint64_t request_id = 0;
    uint64_t seed = 0;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    int32_t  top_k = 0;
    int32_t  max_tokens = 0;
    int32_t  reasoning_effort = 0;
    uint8_t  thinking_mode = 0;
};

struct EngineSubmitOpts {
    uint64_t cache_salt_hash = 0;
    uint8_t  ignore_eos = 0;
    uint8_t  bypass_cache = 0;
    uint8_t  reserved[2] = {0, 0};
    uint32_t cache_breakpoint = 0;
};

struct EngineSamplingExt {
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

// Internal C++ engine backing `janght_engine_t`
class Engine {
public:
    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    janght_rc_t init(const janght_config_t& cfg, int device_id = 0,
                     comm::PcieCommGroup* pcie_group = nullptr);
    void destroy();

    janght_rc_t info(janght_engine_caps_t* out_info) const;
    janght_rc_t submit(const janght_request_t& req, uint32_t* out_cached_tokens);
    janght_rc_t submit_constrained(
        const janght_request_t& req,
        janght_logit_mask_cb_t mask_cb,
        void* mask_ctx,
        uint32_t* out_cached_tokens
    );
    janght_rc_t submit_ex(
        const EngineReqParams& params,
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const EngineSubmitOpts* opts,
        const janght_image_t* images,
        size_t num_images,
        uint32_t* out_cached_tokens,
        const EngineSamplingExt* sampling_ext = nullptr
    );
    janght_rc_t prompt_logprobs(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        float* out_logprobs,
        int32_t* out_next_token_id,
        float* out_next_logprob
    );
    janght_rc_t cancel(uint64_t request_id);
    janght_rc_t abort_all();
    janght_rc_t step(janght_token_event_t* out_tokens, size_t max_out, size_t* out_count);
    janght_rc_t health_generate(uint32_t timeout_ms);
    janght_rc_t metrics(janght_telemetry_t* out_metrics) const;
    uint64_t saved_chat_bytes() const;

    // Lockstep worker step (for janght-serve --worker) & blocking worker loop (for ds41j_worker / PCIe threads)
    janght_rc_t run_worker_once();
    int run_worker_loop();

private:
    enum class SlotState : uint8_t {
        Free = 0,
        Prefill = 1,
        Decode = 2,
        Parked = 3,
    };

    struct VlSpanMeta {
        uint32_t span_start = 0;
        uint32_t span_len = 0;
        uint64_t content_hash = 0;
        __nv_bfloat16* d_embeds = nullptr;  // [span_len, 5120] GPU buffer (freed when prefill finishes!)
    };

    struct Slot {
        SlotState state = SlotState::Free;
        uint64_t request_id = 0;
        uint64_t cache_salt_hash = 0;
        uint64_t last_used_tick = 0;
        uint64_t admitted_tick = 0; // cache hits can advance last_used_tick while reading
        EngineReqParams params{};
        EngineSamplingExt samp_ext{};
        bool ignore_eos = false;
        bool bypass_cache = false;
        bool short_read = false;            // prompt short enough for the writing path's expert kernels (whole length, so caching cannot change it)
        bool mixed = false;                 // started from a saved point that holds written words
        int read_by(int seq_len) const { return (mixed || seq_len > prompt_len) ? 2 : (short_read ? 1 : 0); }
        bool cut = false;                   // cancelled while its prompt was being read
        int  cache_breakpoint = 0;          // optional explicit prompt checkpoint offset (Anthropic cache_control!)
        int  last_ckpt_gen = 0;             // generated count at last periodic decode checkpoint
        std::unordered_map<int32_t, int32_t> all_tok_cnt; // populated ONLY when repetition_penalty != 1.0
        std::unordered_map<int32_t, int32_t> gen_tok_cnt; // populated ONLY when presence/frequency_penalty != 0

        // Full token history (prompt + emitted tokens) for Engram prev3, SAM, and Prefix Cache matching!
        std::vector<int32_t> tokens;
        int prompt_len = 0;
        int prefill_done = 0;               // How many prompt tokens have been prefilled into KV
        int generated = 0;                  // Tokens emitted so far
        int32_t pending_tok = -1;           // Last emitted token waiting to be fed into next decode/verify step!

        // Vision spans (hashes kept while parked so VL never clashes in Prefix Cache!)
        std::vector<VlSpanMeta> vl_spans;

        // Exact 0-ULP Prefix Cache checkpoints (SWA ring + odd carry)
        std::vector<attn::KvCheckpoint> checkpoints;
        std::vector<uint16_t> exact_replay_h; // non-empty => 100% prompt replay (run lm_head only -> ~2ms TTFT!)

        // Speculative decoding state
        dspark::SkeletonSam sam;
        dspark::AdaptiveDepthController adapt;
        ThinkLoopGuard think_loop;
        bool think_off = false;      // the prompt ends with thinking closed (the chat template's way to switch it off)
        bool has_logit_mask = false; // structured output constraint active on this slot
        int (*mask_cb)(uint64_t, const int32_t*, size_t, uint64_t*, size_t, void*) = nullptr;
        void* mask_ctx = nullptr;

        void free_vl_gpu() {
            for (auto& sp : vl_spans) {
                if (sp.d_embeds) { cudaFree(sp.d_embeds); sp.d_embeds = nullptr; }
            }
        }
    };

    // Wave 5D: Decoupled ParkedPrefixPool entry (holds GPU FP4 KV pages OR Host RAM L2 spilled pages
    // independently of `max_slots` GPU SWA rings -> 128 cached conversations with zero GPU slot waste!)
    static constexpr size_t kMaxParkedPoolEntries = 128;
    uint64_t pool_protect_id_ = 0;   // pool entry that eviction must skip while a request is being admitted from it
    struct ParkedPrefixEntry {
        uint64_t entry_id = 0;
        uint64_t cache_salt_hash = 0;
        uint64_t last_used_tick = 0;
        int      seq_len = 0;
        int      comp_len[4] = {0, 0, 0, 0};
        std::vector<int32_t> tokens;
        std::vector<VlSpanMeta> vl_spans;
        std::vector<attn::KvCheckpoint> checkpoints;
        std::vector<int32_t> pages[4];          // GPU-resident global page IDs (when !in_host_ram)
        bool   in_host_ram = false;
        size_t cluster_ram_bytes = 0;
        attn::HostSpilledPages host_spill;      // Rank-local Host RAM L2 blob (when in_host_ram)
    };

    // Control plane opcodes broadcast from Rank 0 -> peer ranks
    enum class CtrlOp : uint32_t {
        Submit = 1,
        Cancel = 2,
        AbortAll = 3,
        Step = 4,
        PromptLogprobs = 5,
        Health = 6,
        Shutdown = 7,
        StepAnswer = 8, // PR #54 (credit @Blackwellboy): decode step interleaved while prompts wait
        SetLogitMask = 9, // Activate structured-output logit mask on a submitted request ID
    };

    enum class LogitsMode : uint8_t {
        None = 0,
        LastOnly = 1,
        AllRows = 2,
    };

    struct BatchSegment {
        int slot_idx = 0;
        int start_pos = 0;
        int row_off = 0;
        int row_len = 0;
        int fork_prefix_len = 0; // >0 on Zero-Duplicate Y-Tree Fork segments!
        int fork_parent_seg = 0; // parent main segment index in [0..n_main-1] when fork_prefix_len > 0
        int32_t prev3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
    };

    static constexpr int kNumGraphSegs = 11;
    struct GraphPlan {
        int  hits = 0;
        bool captured = false;
        uint64_t ring_ops[kNumGraphSegs]{};
        cudaGraphExec_t execs[kNumGraphSegs]{};
    };
    struct RoceGraphPlan {
        int  hits = 0;
        bool captured = false;
        cudaGraphExec_t pre_idx[kNumLayers]{};
        cudaGraphExec_t post_idx[kNumLayers]{};
        cudaGraphExec_t ffn[kNumLayers]{};
        cudaGraphExec_t tail = nullptr;
    };

    // Internal rank-lockstep implementations
    janght_rc_t submit_impl(
        const EngineReqParams& params,
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const EngineSubmitOpts& opts,
        const EngineSamplingExt& samp_ext,
        const std::vector<VlSpanMeta>& vl_metas,
        uint32_t* out_cached_tokens
    );
    janght_rc_t cancel_impl(uint64_t request_id);
    janght_rc_t abort_all_impl();
    janght_rc_t step_impl(janght_token_event_t* out_tokens, size_t max_out, size_t* out_count, bool answer = false);
    bool answer_next();
    void need_sync(bool ok);
    void sync_ctrl(void* buf, size_t nbytes);  // bcast_ctrl and bcast_step that end the process on failure
    void sync_step(void* buf, size_t nbytes);
    bool reading_settings_agree();
    janght_rc_t prompt_logprobs_impl(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        float* out_logprobs,
        int32_t* out_next_token_id,
        float* out_next_logprob
    );

    // Core 40-layer forward pass for `M` contiguous tokens at `start_pos` on `slot_idx` (prefill & VL).
    void forward_chunk(
        int slot_idx,
        const int32_t* h_tokens,
        const int32_t* h_prev3,
        int start_pos,
        int M,
        const std::vector<VlSpanMeta>* vl_spans,
        bool capture_taps,
        LogitsMode logits_mode,
        const int32_t* next_tokens = nullptr,
        const int32_t* next_prev3 = nullptr,
        int next_start_pos = 0,
        int next_M = 0,
        int prompt_total_len = 0
    );

    // 11-segment CUDA-Graph-accelerated 40-layer forward pass for decode, speculative verify,
    // and multi-slot continuous batching (1 <= M <= kMaxVerifyRows, zero VL spans).
    void forward_batch_meta(
        const BatchSegment* segs,
        int n_segs,
        int M,
        const int32_t* h_tokens,
        bool engram_l1_prefetched = false,
        bool capture_taps = true,
        bool greedy_exact_head = false
    );

    // Sample `n_rows` rows from `d_logits_` using exact FP64 Philox4x32 Gumbel-Max (+ exact distributed top_k/top_p/min_p/penalties!)
    void sample_rows(
        int n_rows,
        uint64_t seed,
        const uint64_t* steps,
        float temp,
        float top_p,
        int32_t top_k,
        int32_t* h_out_tokens,
        float min_p = 0.0f,
        const std::vector<kernels::PenaltyEntry>* penalties = nullptr
    );

    void sample_rows_batch(
        int n_rows,
        const uint64_t* seeds,
        const uint64_t* steps,
        const float* temps,
        const float* top_ps,
        const int32_t* top_ks,
        int32_t* h_out_tokens,
        const float* min_ps = nullptr,
        const std::vector<kernels::PenaltyEntry>* penalties = nullptr
    );
    void ensure_filter_sample_scratch();
    void apply_logit_mask_for_slot(int row_idx, int slot_idx);

    // Slot management & 0-ULP Branching Prefix Cache + Decoupled ParkedPrefixPool + Host RAM L2
    int allocate_slot(int protect_slot = -1);
    bool demote_parked_slot_to_pool(int slot_idx, bool capture_tip = true);
    bool evict_one_gpu_prefix_entry(int protect_slot = -1, uint64_t protect_entry_id = 0);
    bool evict_one_host_prefix_entry(uint64_t protect_entry_id = 0);
    void free_pool_entry(size_t idx);
    bool ensure_kv_capacity(int slot_idx, int target_seq_len);
    bool kv_pool_fits(int extra_tokens = 0, int turns = 0) const;
    void stop_if_pool_full(const int* slot_ids, int n, janght_token_event_t* out, size_t n_out);
    void park_or_free_slot(int s, bool allow_park);
    void maybe_capture_checkpoint(int s, bool force);
    void trim_checkpoints();
    void count_checkpoints();

    janght_config_t cfg_{};
    int device_id_ = 0;
    bool initialized_ = false;
    bool disable_spec_ = false;
    bool disable_graphs_ = false;
    int max_prefill_chunk_ = 2048;
    int prefill_piece(int start_pos, int end) const;
    int heads_local_ = 64;
    int o_groups_local_ = 8;
    int i_rank_ = 2304;
    int v_local_ = kVocabSize;
    int vocab_offset_ = 0;
    janght_rc_t table_status_ = JANGHT_OK;
    janght_rc_t finish_tables(janght_rc_t rc, size_t* count = nullptr);
    int engram_mode_ = 0; // 0=none, 1=local_nvme, 2=r0_bcast
    // Cross-chunk Layer-1 Engram prefetch pipeline state (0.000 ms wait on chunks 1..N!)
    bool next_l1_prefetched_ = false;
    int  next_l1_slot_       = -1;
    int  next_l1_pos_        = -1;
    int  next_l1_len_        = 0;
    uint64_t tick_counter_ = 0;
    uint64_t startup_digest_ = 0;
    uint64_t last_prefill_tick_ = 0;
    int next_decode_rr_ = 0;
    int answers_since_read_ = 0; // rank 0 only (PR #54, credit @Blackwellboy)

    cudaStream_t stream_ = nullptr;
    cudaStream_t stream_aux_ = nullptr;
    cudaStream_t stream_comm_ = nullptr;
    cudaEvent_t  ev_mhc_go_   = nullptr;
    cudaEvent_t  ev_mhc_done_ = nullptr;
    cudaEvent_t  ev_shr_done_ = nullptr;
    // Wave 5A-4 Phase 2: 2-Half Copy-Engine overlap events (zero timing overhead)
    cudaEvent_t  ev_qkv_[2]      = {nullptr, nullptr};
    cudaEvent_t  ev_ag_att_[2]   = {nullptr, nullptr};
    cudaEvent_t  ev_att_[2]      = {nullptr, nullptr};
    cudaEvent_t  ev_att_rs_[2]   = {nullptr, nullptr};
    cudaEvent_t  ev_ffn_prep_[2] = {nullptr, nullptr};
    cudaEvent_t  ev_ffn_ag_[2]   = {nullptr, nullptr};
    cudaEvent_t  ev_moe_comb_[2] = {nullptr, nullptr};
    cudaEvent_t  ev_ffn_rs_[2]   = {nullptr, nullptr};
    LoadedRankWeights weights_;
    uint8_t*     d_embed_full_slab_ = nullptr; // Startup-replicated full embed on 2x/4x Spark RoCEv2 (0 B on 1x/RTX PRO)
    // Wave 2B (credit @Blackwellboy PRs #48/#50/#51 + NVFP4): Data-Parallel all-64-head encoder attention
    // + whole shared expert on each Spark's own M/4 rows + 128-row boundary SWA KV tail!
    struct FullAttn {
        MxFp8Linear wq_b, wo_a, wo_b;
        const float* attn_sink = nullptr;
        MxFp8Linear shared_w1, shared_w3, shared_w2;
    };
    std::vector<FullAttn> full_attn_;
    bool           kv_tail_          = false;
    bool           own_shared_       = false;
    __nv_bfloat16* d_kv_tail_        = nullptr; // [kMaxWorld][kSwaWindow][kHeadDim]
    uint8_t*       d_full_attn_slab_ = nullptr;
    uint8_t*       d_full_attn_parts_= nullptr; // startup gather scratch (freed after gather)
    size_t         full_attn_bytes_  = 0;
    bool alloc_full_attn(bool with_shared, bool with_nvfp4);
    void drop_full_attn();
    template <typename G> void gather_full_attn(bool with_shared, bool with_nvfp4, G&& gather);
    AffineLinear embed_active_{};
    int          embed_vocab_off_ = 0;
    dspark::C1StepTimeModel step_tm_{};
    bool         captured_graph_in_step_ = false;
    bool         loop_guard_enabled_ = true;
    comm::DirectComm comm_;
    engram::EngramStore engram_;
    kernels::MxFp8Workspace mws_;
    kernels::MoeWorkspace moe_ws_;
    attn::KvPool kv_pool_;
    attn::AttnWorkspace aws_;
    dspark::DsparkDrafter dspark_;

    std::vector<Slot> slots_;
    std::vector<ParkedPrefixEntry> parked_pool_;
    uint64_t pool_id_counter_ = 0;
    size_t ram_prefix_budget_bytes_ = 0;
    size_t ram_prefix_used_bytes_   = 0;
    mutable std::mutex api_mu_;

    // Metrics
    std::atomic<uint64_t> steps_total_{0};
    std::atomic<uint64_t> draft_tokens_total_{0};
    std::atomic<uint64_t> accepted_tokens_total_{0};
    std::atomic<uint64_t> sam_accepted_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_misses_{0};
    std::atomic<uint64_t> emitted_tokens_total_{0};
    std::atomic<uint64_t> spec_slot_steps_total_{0};
    std::atomic<uint64_t> saved_points_{0}; // chat checkpoints in host memory across all slots + pool (PR #38)

    // Compact 512-byte RoPE inv_freq arrays [32] F64 (saves 537 MiB/GPU vs lookup tables!)
    double* d_ord_inv_freq_  = nullptr;
    double* d_yarn_inv_freq_ = nullptr;

    // Main 40-layer forward activation buffers (sized for max_prefill_chunk_ = 2048!)
    int32_t*       d_tokens_     = nullptr; // [max_M]
    uint8_t*       d_img_mask_   = nullptr; // [max_M]
    __nv_bfloat16* d_emb_        = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_h4_a_       = nullptr; // [max_M, 4, 5120]
    __nv_bfloat16* d_h4_b_       = nullptr; // [max_M, 4, 5120]
    float*         d_pre_a_      = nullptr; // [max_M, 4]
    float*         d_pre_b_      = nullptr; // [max_M, 4]
    float*         d_post_       = nullptr; // [max_M, 4]
    float*         d_comb_       = nullptr; // [max_M, 16]
    __nv_bfloat16* d_x_norm_     = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_qr_         = nullptr; // [max_M, 1280]
    __nv_bfloat16* d_q_          = nullptr; // [max_M, heads_local * 512]
    __nv_bfloat16* d_kv_win_     = nullptr; // [max_M, 512]
    __nv_bfloat16* d_attn_out_   = nullptr; // [max_M, heads_local * 512]
    __nv_bfloat16* d_o_mid_      = nullptr; // [max_M, o_groups_local * 1024]
    __nv_bfloat16* d_branch_     = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_engram_in_  = nullptr; // aliased onto d_q_ (mutually exclusive!)
    __nv_bfloat16* d_engram_kv_  = nullptr; // aliased onto d_attn_out_ on TP=1, dedicated on TP>=2
    bool           engram_kv_aliased_ = false;
    __nv_bfloat16* d_taps_       = nullptr; // [128, 3, 5120] (captures trailing <=128 rows for DSpark!)
    float*         d_logits_     = nullptr; // [max_logits_rows, V_local]
    int            max_logits_rows_ = 64;

    // Pinned host staging for Engram async prefetch (Wave 5A-1: raw packed FP8+UE8M0, 6336 B/tok!) & sampling
    uint8_t* h_engram_l1_  = nullptr;       // [max_M * kEngramPackedTokBytes]
    uint8_t* h_engram_l14_ = nullptr;       // [max_M * kEngramPackedTokBytes]
    std::vector<uint8_t> h_engram_warm_l1_; // End-of-step async next-anchor Engram LRU warm-up buffer
    std::vector<uint8_t> h_engram_warm_l14_;
    cudaEvent_t ev_engram_h2d_[2] = {nullptr, nullptr};
    cudaEvent_t ev_engram_sc_     = nullptr;
    bool engram_h2d_pending_[2]   = {false, false};
    bool next_l1_hint_ready_      = false;
    int  next_l1_hint_slot_       = -1;
    int  next_l1_hint_pos_        = -1;
    int  next_l1_hint_len_        = 0;
    std::vector<int64_t> h_rows_l1_;
    std::vector<int64_t> h_rows_l14_;
    uint64_t* d_seeds_ = nullptr;
    uint64_t* d_steps_ = nullptr;
    float*    d_temps_ = nullptr;
    float*    d_topps_ = nullptr;
    int32_t*  d_topks_ = nullptr;
    kernels::ShardSampleCand* d_cands_ = nullptr;
    // Lazy-allocated device buffers for exact distributed top_k/top_p/min_p & penalties (0 B when unused!)
    uint8_t*                 d_samp_active_  = nullptr;
    uint32_t*                d_samp_min_ord_ = nullptr;
    uint32_t*                d_samp_prefix_  = nullptr;
    float*                   d_samp_gmax_    = nullptr;
    kernels::RadixBin*       d_samp_bins_    = nullptr;
    kernels::FilterProbStat* d_samp_pstat_   = nullptr;
    uint32_t*                d_samp_tau_     = nullptr;
    int32_t*                 d_samp_max_tie_ = nullptr;
    int32_t*                 d_samp_nth_     = nullptr;
    kernels::PenaltyEntry*   d_pen_entries_  = nullptr;
    size_t                   pen_entries_cap_ = 0;
    uint64_t*                d_logit_mask_   = nullptr;

    // 11-segment CUDA Graph cache + fixed-address batch metadata ([capture_taps][M = 1..kMaxVerifyRows])
    attn::BatchRowMeta* d_row_meta_   = nullptr;
    attn::BatchRowMeta* h_row_meta_   = nullptr;
    int32_t*            h_tokens_pin_ = nullptr;
    GraphPlan           graph_plans_[4][kMaxVerifyRows + 1]{};
    RoceGraphPlan       roce_plans_[4][kMaxVerifyRows + 1]{};
};

} // namespace ds41j

extern "C" {
// Helper entry point for `ds41j_worker` binary
int ds41j_run_worker(const janght_config_t* cfg);
}
