// ============================================================================
// muse_engine.cpp — Native Muse-Glimmer-1.5-30B (+ v1) Inference Engine
//                   1x & 2x DGX Spark (GB10 sm_121a), All JANG Quants,
//                   INT8 Tensor Cores, DFlash2 + Adaptive + Tree + T>0 Spec
// ============================================================================

#define MUSE_WITH_CUDA 1
#include "muse_engine.h"
#include "muse_kernels.h"
#include "muse_safetensors.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace muse {

namespace {

using Clock = std::chrono::steady_clock;
static inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct ForwardCmd {
    int32_t M;
    int32_t start_pos;
    int32_t need_logits;
    int32_t capture_taps;
    int32_t has_positions;
    int32_t has_tree_mask;
};

struct SampleCmd {
    int32_t  M;
    int32_t  logit_row_off;
    int32_t  start_step_pos;
    int32_t  top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    uint64_t seed;
};

struct TreePromoteCmd {
    int32_t pos;
    int32_t src_row;
    int32_t dst_row;
    int32_t has_taps;
};

struct ProposeCmd {
    int32_t  anchor_id;
    int32_t  depth;
    int32_t  draft_start_pos;
    float    temperature;
    float    draw_scale;
    uint64_t seed;
};

static bool is_eos_tok(const MuseModelConfig& cfg, int32_t tok) {
    for (int e : cfg.eos_token_ids) if (tok == e) return true;
    return false;
}

} // namespace

MuseEngine::~MuseEngine() { destroy(); }

bool MuseEngine::init(const EngineOptions& opts, std::string* err) {
    destroy();
    opts_ = opts;
    if (const char* e = std::getenv("MUSE_NO_GRAPHS")) {
        if (std::strcmp(e, "1") == 0) opts_.enable_graphs = false;
    }
    if (opts_.world_size != 1 && opts_.world_size != 2 && opts_.world_size != 4) {
        if (err) *err = "MuseEngine supports world_size in {1, 2, 4}";
        return false;
    }

    MUSE_CUDA_CHECK(cudaSetDevice(0));
    MUSE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    // 1. Initialize 1x, 2x, or 4x Spark ConnectX-7 RoCEv2 transport FIRST
    if (opts_.world_size > 1) {
        comm::CommConfig ccfg;
        ccfg.rank         = opts_.rank;
        ccfg.world_size   = opts_.world_size;
        ccfg.peer_ip      = opts_.peer_ip;
        ccfg.all_peer_ips = opts_.all_peer_ips;
        ccfg.tcp_port     = opts_.tcp_port;
        ccfg.ib_devs      = opts_.ib_devs;
        ccfg.max_buf_bytes = (opts_.world_size == 4) ? comm::kTp4BufBytes : comm::kDefaultBufBytes;
        if (!comm_.init(ccfg, err)) {
            destroy();
            return false;
        }
    }

    // 2. Load Muse-Glimmer weights directly from SafeTensors (ALL JANG profiles!)
    if (!load_muse_weights(opts_.model_dir, opts_.rank, opts_.world_size, weights_, err)) {
        destroy();
        return false;
    }

    // Check if any layer uses JANGH2 (for optimal pre-quantization routing)
    has_any_jangh_ = false;
    for (const auto& l : weights_.layers) {
        if (l.gate_proj.kind == QuantKind::Jangh || l.down_proj.kind == QuantKind::Jangh) {
            has_any_jangh_ = true;
            break;
        }
    }

    kernels::reserve_scratch_q8();

    // 3. Load bundled DFlash2 drafter if enabled & present
    if (opts_.enable_dflash2) {
        if (!load_dflash2_weights(opts_.model_dir, opts_.drafter_dir, weights_.cfg, opts_.rank, opts_.world_size, dflash_weights_, err)) {
            destroy();
            return false;
        }
        if (dflash_weights_.cfg.present) {
            if (!dflash2_.init(dflash_weights_, weights_, &comm_, stream_, err)) {
                destroy();
                return false;
            }
            dflash2_.set_graphs_enabled(opts_.enable_graphs);
        }
    }

    // 4. Determine prefill chunk size BEFORE allocating KV caches so SWA ring capacity
    //    strictly exceeds `sliding_window + max_chunk_` (zero intra-chunk ring overwrite!).
    if (opts_.prefill_chunk <= 0) {
        opts_.prefill_chunk = (opts_.world_size == 4) ? 8192 : ((opts_.world_size == 2) ? 4096 : 2048);
    }
    max_chunk_ = std::max(64, opts_.prefill_chunk);

    // 5. Allocate KV cache:
    //    - 39 SWA layers: circular ring [kv_heads_loc, swa_cap_, 128]
    //      Capacity = `sliding_window + max_chunk_ + 64` so a single prefill chunk NEVER
    //      overwrites its own earlier tokens before FlashAttention reads them!
    //    - 13 Full NoPE layers: linear [kv_heads_loc, full_cap_, 128] (~3.3 MiB per 1K tok/rank on TP=4!)
    const auto& c = weights_.cfg;
    swa_cap_  = c.sliding_window + max_chunk_ + 64;
    full_cap_ = std::max(4096, opts_.max_ctx);
    d_k_cache_.resize(c.num_layers, nullptr);
    d_v_cache_.resize(c.num_layers, nullptr);
    size_t kv_bytes = 0;
    for (int i = 0; i < c.num_layers; ++i) {
        const int cap = weights_.layers[i].is_sliding ? swa_cap_ : full_cap_;
        const size_t nb = static_cast<size_t>(weights_.kv_heads_loc) * cap * c.head_dim * sizeof(__nv_bfloat16);
        MUSE_CUDA_CHECK(cudaMalloc(&d_k_cache_[i], nb));
        MUSE_CUDA_CHECK(cudaMalloc(&d_v_cache_[i], nb));
        kv_bytes += 2 * nb;
    }

    // 6. Allocate activation & INT8 pre-quantization scratch
    const int h = c.hidden_size;
    const int max_k = std::max(h, weights_.inter_loc);
    const int max_verify = 32;
    const int tap_w_loc = dflash2_.active() ? dflash2_.tap_k_loc() : h;

    MUSE_CUDA_CHECK(cudaMalloc(&d_tokens_,    max_chunk_ * sizeof(int32_t)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_positions_, max_chunk_ * sizeof(int32_t)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_tree_mask_, max_verify * sizeof(uint32_t)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_x_,         static_cast<size_t>(max_chunk_) * h * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_norm_,      static_cast<size_t>(max_chunk_) * h * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_q_,         static_cast<size_t>(max_chunk_) * weights_.q_out_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_k_,         static_cast<size_t>(max_chunk_) * weights_.kv_out_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_v_,         static_cast<size_t>(max_chunk_) * weights_.kv_out_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_agate_,     static_cast<size_t>(max_chunk_) * weights_.q_out_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_attn_,      static_cast<size_t>(max_chunk_) * weights_.q_out_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_o_,         static_cast<size_t>(max_chunk_) * h * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_act_,       static_cast<size_t>(max_chunk_) * weights_.inter_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_taps_,      static_cast<size_t>(max_chunk_) * tap_w_loc * 2));
    MUSE_CUDA_CHECK(cudaMalloc(&d_logits_,    static_cast<size_t>(max_verify) * weights_.vocab_loc * sizeof(float)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_split_buf_, static_cast<size_t>(max_verify) * weights_.q_heads_loc * 32 * 130 * sizeof(float)));

    MUSE_CUDA_CHECK(cudaMalloc(&d_xq_, static_cast<size_t>(max_chunk_) * max_k));
    MUSE_CUDA_CHECK(cudaMalloc(&d_dx_, static_cast<size_t>(max_chunk_) * (max_k / 32 + 1) * sizeof(float)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_sx_, static_cast<size_t>(max_chunk_) * (max_k / 32 + 1) * sizeof(float)));

    MUSE_CUDA_CHECK(cudaMalloc(&d_best_, max_verify * sizeof(kernels::TopKCand)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_pkt_,  max_verify * sizeof(kernels::RowFilterPacket)));
    MUSE_CUDA_CHECK(cudaMalloc(&d_start_pos_, sizeof(int32_t)));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_best_,       max_verify * sizeof(kernels::TopKCand), cudaHostAllocDefault));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_pkt_,        max_verify * sizeof(kernels::RowFilterPacket), cudaHostAllocDefault));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_start_pos_,  sizeof(int32_t), cudaHostAllocDefault));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_tokens_pin_, max_verify * sizeof(int32_t), cudaHostAllocDefault));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_pos_pin_,    max_verify * sizeof(int32_t), cudaHostAllocDefault));
    MUSE_CUDA_CHECK(cudaHostAlloc(&h_mask_pin_,   max_verify * sizeof(uint32_t), cudaHostAllocDefault));

    if (comm_.is_distributed()) {
        // A worker with different layer counts or no drafter will not enter
        // the same collectives. Compare global dimensions in the existing
        // barrier word before the first exchange of model data.
        uint32_t tag = 2166136261u;
        auto add = [&](int v) { tag = (tag ^ static_cast<uint32_t>(v)) * 16777619u; };
        auto shape = [&](const auto& cfg) {
            add(cfg.num_layers); add(cfg.hidden_size); add(cfg.intermediate_size);
            add(cfg.num_attention_heads); add(cfg.num_key_value_heads);
            add(cfg.head_dim); add(cfg.vocab_size);
        };
        shape(c);
        add(dflash2_.active());
        if (dflash2_.active()) {
            shape(dflash_weights_.cfg);
            for (int layer : dflash_weights_.cfg.target_layer_ids) add(layer);
        }
        if (!comm_.tcp_barrier(tag)) {
            if (err) *err = "Startup barrier failed on rank " + std::to_string(opts_.rank) +
                            ". Check the peer connection, config.json and DFlash2 files on all ranks.";
            destroy();
            return false;
        }
    }

    // 7. Sync full-row FP8 scales for row-parallel o_proj/down_proj (eliminates TP1-vs-TP2 weight scale
    //    drift & skips Pass-1 amax scan in dequant!) + Rank-0 deterministic cuBLASLt autotune consensus!
    if (kernels::fp8_prefill_enabled() && !weights_.layers.empty()) {
        std::vector<LinearWeight*> rp_weights;
        rp_weights.reserve(weights_.layers.size() * 2);
        for (auto& l : weights_.layers) {
            if (l.o_proj.kind == QuantKind::Affine)    rp_weights.push_back(&l.o_proj);
            if (l.down_proj.kind == QuantKind::Affine) rp_weights.push_back(&l.down_proj);
        }
        if (!rp_weights.empty()) {
            const size_t n_w = rp_weights.size();
            const size_t tot_floats = n_w * static_cast<size_t>(h);
            float* d_tmp_am = nullptr;
            MUSE_CUDA_CHECK(cudaMalloc(&d_tmp_am, tot_floats * sizeof(float)));
            for (size_t i = 0; i < n_w; ++i) {
                kernels::fp8_prefill_compute_affine_row_amax(*rp_weights[i], d_tmp_am + i * h, stream_);
            }
            std::vector<float> h_loc(tot_floats);
            MUSE_CUDA_CHECK(cudaMemcpyAsync(h_loc.data(), d_tmp_am, tot_floats * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            MUSE_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaFree(d_tmp_am);

            std::vector<float> h_sw(tot_floats);
            if (comm_.is_distributed()) {
                const int ws = opts_.world_size;
                std::vector<float> h_all_one(static_cast<size_t>(ws) * h);
                for (size_t i = 0; i < n_w; ++i) {
                    const float* src_i = h_loc.data() + i * h;
                    float* dst_i       = h_sw.data()  + i * h;
                    if (comm_.allgather_small(src_i, h_all_one.data(), static_cast<size_t>(h) * sizeof(float))) {
                        for (int j = 0; j < h; ++j) {
                            float mx = h_all_one[j];
                            for (int r = 1; r < ws; ++r) mx = std::max(mx, h_all_one[static_cast<size_t>(r) * h + j]);
                            dst_i[j] = (mx > 1e-12f) ? (mx * (1.0f / 448.0f)) : 1.0f;
                        }
                    } else {
                        for (int j = 0; j < h; ++j) dst_i[j] = (src_i[j] > 1e-12f) ? (src_i[j] * (1.0f / 448.0f)) : 1.0f;
                    }
                }
            } else {
                for (size_t j = 0; j < tot_floats; ++j) h_sw[j] = (h_loc[j] > 1e-12f) ? (h_loc[j] * (1.0f / 448.0f)) : 1.0f;
            }
            for (size_t i = 0; i < n_w; ++i) {
                MUSE_CUDA_CHECK(cudaMalloc(&rp_weights[i]->d_fp8_row_sw, static_cast<size_t>(h) * sizeof(float)));
                MUSE_CUDA_CHECK(cudaMemcpyAsync(rp_weights[i]->d_fp8_row_sw, h_sw.data() + i * h,
                                                static_cast<size_t>(h) * sizeof(float), cudaMemcpyHostToDevice, stream_));
            }
            MUSE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        // Autotune unique (N, K) FP8 shapes once on Rank 0 and broadcast winning algo indices!
        const auto& l0 = weights_.layers[0];
        std::vector<std::pair<int, int>> shapes;
        auto add_sh = [&](const LinearWeight& w) {
            if (w.N <= 0 || w.K <= 0 || (w.N & 15) != 0 || (w.K & 15) != 0) return;
            for (const auto& s : shapes) if (s.first == w.N && s.second == w.K) return;
            shapes.emplace_back(w.N, w.K);
        };
        add_sh(l0.q_proj); add_sh(l0.agate_proj); add_sh(l0.k_proj); add_sh(l0.v_proj);
        add_sh(l0.o_proj); add_sh(l0.gate_proj);  add_sh(l0.down_proj);
        if (!shapes.empty()) {
            const int cnt = static_cast<int>(shapes.size());
            const int tune_m = std::min(2048, max_chunk_);
            std::vector<int32_t> my_idx(cnt, 0), chosen(cnt, 0);
            if (!comm_.is_distributed() || opts_.rank == 0) {
                for (int i = 0; i < cnt; ++i) {
                    my_idx[i] = kernels::fp8_prefill_autotune_shape_idx(shapes[i].first, shapes[i].second, tune_m, stream_);
                }
            }
            if (comm_.is_distributed()) {
                std::vector<int32_t> all_idx(static_cast<size_t>(opts_.world_size) * cnt, 0);
                if (comm_.allgather_small(my_idx.data(), all_idx.data(), static_cast<size_t>(cnt) * sizeof(int32_t))) {
                    std::copy(all_idx.begin(), all_idx.begin() + cnt, chosen.begin());
                }
            } else {
                chosen = my_idx;
            }
            for (int i = 0; i < cnt; ++i) {
                kernels::fp8_prefill_install_shape_algo(shapes[i].first, shapes[i].second, chosen[i]);
            }
        }
    }

    initialized_ = true;
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::printf("[muse_engine] READY! rank=%d/%d | profile=%s | layers=%d (39 SWA w=%d + 13 NoPE) | chunk=%d | kv=%.2f GiB (max_ctx=%d) | dflash2=%d | free=%.2f GiB\n",
                opts_.rank, opts_.world_size, c.quant_profile.c_str(), c.num_layers, c.sliding_window,
                max_chunk_, kv_bytes / (1024.0 * 1024.0 * 1024.0), full_cap_,
                static_cast<int>(dflash2_.active()), free_b / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

void MuseEngine::invalidate_graphs() {
    for (auto& kv : fwd_graphs_) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    fwd_graphs_.clear();
}

void MuseEngine::destroy() {
    invalidate_graphs();
    if (comm_.is_distributed()) {
        comm_.expect_close();
        if (opts_.rank == 0 && initialized_) {
            uint32_t op = static_cast<uint32_t>(CtrlOp::Shutdown);
            comm_.send_step(op);
        }
        comm_.ring_wait_idle();
    }
    if (stream_) { cudaStreamSynchronize(stream_); cudaStreamDestroy(stream_); stream_ = nullptr; }
    for (auto* p : d_k_cache_) if (p) cudaFree(p);
    for (auto* p : d_v_cache_) if (p) cudaFree(p);
    d_k_cache_.clear(); d_v_cache_.clear();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_tokens_); cf(d_positions_); cf(d_tree_mask_); cf(d_start_pos_);
    cf(d_x_); cf(d_norm_); cf(d_q_); cf(d_k_); cf(d_v_); cf(d_agate_); cf(d_attn_);
    cf(d_o_); cf(d_act_); cf(d_taps_); cf(d_logits_); cf(d_split_buf_);
    cf(d_xq_); cf(d_dx_); cf(d_sx_); cf(d_best_); cf(d_pkt_); cf(d_logit_mask_); cf(d_penalties_);
    d_penalties_cap_ = 0;
    h_penalties_.clear();
    d_logit_mask_words_ = 0;
    h_logit_mask_.clear();
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cfh(h_best_); cfh(h_pkt_); cfh(h_start_pos_); cfh(h_tokens_pin_); cfh(h_pos_pin_); cfh(h_mask_pin_);
    dflash2_.destroy();
    dflash_weights_.destroy();
    weights_.destroy();
    comm_.destroy();
    cached_seq_.clear();
    initialized_ = false;
}

void MuseEngine::clear_kv_cache() {
    cached_seq_.clear();
    dflash2_.reset_kv();
    if (comm_.is_distributed() && opts_.rank == 0 && healthy()) {
        // A worker that missed it still has the old rows: this group can't be used again.
        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::ResetKv))) initialized_ = false;
    }
}

// ============================================================================
// Core Muse-Glimmer Forward Pass (1x & 2x Spark, ALL JANG Quants!)
// ============================================================================

void MuseEngine::forward_rows_body(
    int M, int start_pos, int need_logits, bool capture_taps,
    bool has_positions, bool has_tree_mask,
    const int32_t* d_start_pos_ptr, int swa_splits, int full_splits)
{
    const auto& c = weights_.cfg;
    const int h = c.hidden_size;
    const float attn_scale = c.qk_scale_factor / std::sqrt(static_cast<float>(c.head_dim));
    const int n_taps = dflash2_.active() ? dflash2_.num_taps() : 0;

    static const bool do_prof = []() {
        const char* e = std::getenv("MUSE_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    const bool prof = do_prof && (d_start_pos_ptr == nullptr) && (opts_.rank == 0);
    double t_emb = 0, t_qkva = 0, t_rope = 0, t_attn = 0, t_oproj = 0, t_ar1 = 0, t_mlp = 0, t_down = 0, t_ar2 = 0, t_taps = 0, t_head = 0;
    auto mark = [&](double& acc, Clock::time_point& tp) {
        if (!prof) return;
        cudaStreamSynchronize(stream_);
        auto now = Clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    Clock::time_point tp = prof ? Clock::now() : Clock::time_point{};

    const bool use_fp8_prefill = (M >= 64) && kernels::fp8_prefill_enabled();
    if (use_fp8_prefill) kernels::fp8_prefill_invalidate_x_cache();

    // 1. Fused Quantized/BF16 Embedding + Weightless RMSNorm (`eps=1e-5`)
    kernels::embed_and_rms_norm(weights_.embed_tokens, d_tokens_, d_x_, M, c.rms_norm_eps, stream_);

    // First layer input RMSNorm (+ Q8 pre-quant when not using FP8 prefill!)
    kernels::rms_norm_bf16(
        d_x_, static_cast<const __nv_bfloat16*>(weights_.layers[0].d_in_norm),
        d_norm_, M, h, c.rms_norm_eps, stream_,
        use_fp8_prefill ? nullptr : d_xq_,
        use_fp8_prefill ? nullptr : d_dx_,
        use_fp8_prefill ? nullptr : d_sx_, 64, false);
    mark(t_emb, tp);

    // 2. 52 Muse-Glimmer Transformer Layers
    for (int i = 0; i < c.num_layers; ++i) {
        const auto& l = weights_.layers[i];
        const LinearWeight* next_q = (i + 1 < c.num_layers) ? &weights_.layers[i + 1].q_proj : nullptr;

        // 2a. Fused Q + K + V + AGate (Wave M3c: overlaps o_proj dequant behind Attention on FP8 prefill!)
        if (use_fp8_prefill && kernels::fp8_prefill_qkva_overlapped(
                l.q_proj, l.agate_proj, l.k_proj, l.v_proj,
                d_norm_, d_q_, d_agate_, d_k_, d_v_, M, stream_, &l.o_proj)) {
            // handled via overlapped FP8 cuBLASLt!
        } else {
            kernels::fused_qkva_forward(
                l.q_proj, l.k_proj, l.v_proj, l.agate_proj,
                d_norm_, d_q_, d_k_, d_v_, d_agate_,
                M, stream_,
                use_fp8_prefill ? nullptr : d_xq_,
                use_fp8_prefill ? nullptr : d_dx_,
                use_fp8_prefill ? nullptr : d_sx_, 64);
        }
        mark(t_qkva, tp);

        // 2b. Fused Per-Head QK-Norm + Half-Split RoPE (or NoPE) + Circular/Linear KV Store!
        const int kv_cap = l.is_sliding ? swa_cap_ : full_cap_;
        kernels::qk_norm_rope_kv_store(
            d_q_, d_k_, d_v_,
            static_cast<const __nv_bfloat16*>(l.d_q_norm),
            static_cast<const __nv_bfloat16*>(l.d_k_norm),
            l.d_inv_freq,
            has_positions ? d_positions_ : nullptr, start_pos,
            d_k_cache_[i], d_v_cache_[i],
            M, weights_.q_heads_loc, weights_.kv_heads_loc, c.head_dim,
            kv_cap, l.is_sliding, c.rms_norm_eps, stream_, d_start_pos_ptr);
        mark(t_rope, tp);

        // 2c. Fused GQA Attention (Blackwell TC Flash Prefill / Split-KV Decode / Exact 0-ULP Tree Verify) + Sigmoid Gate!
        kernels::gated_gqa_attention(
            d_q_, d_k_cache_[i], d_v_cache_[i], d_agate_, d_attn_, d_split_buf_,
            M, weights_.q_heads_loc, weights_.kv_heads_loc, c.head_dim,
            kv_cap, start_pos, l.is_sliding ? c.sliding_window : 0,
            l.is_sliding, /*is_causal=*/true, attn_scale, stream_,
            has_tree_mask ? d_tree_mask_ : nullptr, /*block_ctx_len=*/-1,
            d_start_pos_ptr, l.is_sliding ? swa_splits : full_splits,
            has_positions ? d_positions_ : nullptr);
        mark(t_attn, tp);

        // 2d + 2e. O projection + Dual-Eps Sandwich Residual Norm #1 + Pre-FF Norm
        const bool mlp_is_jangh = (l.gate_proj.kind == QuantKind::Jangh);
        const bool mlp_need_q8  = !use_fp8_prefill;
        if (use_fp8_prefill && !comm_.is_distributed() &&
            kernels::fp8_prefill_linear_sandwich(
                l.o_proj, d_attn_, d_x_,
                static_cast<const __nv_bfloat16*>(l.d_post_attn_norm),
                static_cast<const __nv_bfloat16*>(l.d_pre_ff_norm),
                d_norm_, M, c.post_norm_eps, c.rms_norm_eps,
                /*in_is_h32=*/false, /*next_is_h32=*/mlp_is_jangh,
                /*write_fp8=*/true, stream_, &l.gate_proj)) {
            mark(t_oproj, tp);
        } else if (use_fp8_prefill && comm_.is_distributed() && comm_.ring_bulk_ok()) {
            kernels::Fp8PrefillRaw raw{};
            if (kernels::fp8_prefill_linear_raw(l.o_proj, d_attn_, M, false, raw, stream_, &l.gate_proj)) {
                mark(t_oproj, tp);
                const bool ar_ok = comm_.allreduce_sandwich_norm_to_fp8(
                    raw.d_c0, d_x_,
                    static_cast<const __nv_bfloat16*>(l.d_post_attn_norm),
                    static_cast<const __nv_bfloat16*>(l.d_pre_ff_norm),
                    d_norm_, raw.d_x_fp8, raw.d_sx_alt, M, raw.M_pad, h,
                    c.post_norm_eps, c.rms_norm_eps, mlp_is_jangh, /*write_fp8=*/true, stream_,
                    raw.d_sx, raw.d_sw);
                kernels::fp8_prefill_finish_raw(raw, d_norm_, M, h, mlp_is_jangh, ar_ok, stream_);
            } else {
                const size_t nbytes = static_cast<size_t>(M) * h * sizeof(__nv_bfloat16);
                __nv_bfloat16* o_dst = comm_.ring_send_bf16(nbytes);
                if (!o_dst) o_dst = d_o_;
                kernels::fp8_prefill_linear(l.o_proj, d_attn_, o_dst, nullptr, M, 1.0f, 0.0f, false, false, stream_, &l.gate_proj);
                mark(t_oproj, tp);
                comm_.allreduce_sandwich_norm_bf16(
                    o_dst, d_x_,
                    static_cast<const __nv_bfloat16*>(l.d_post_attn_norm),
                    static_cast<const __nv_bfloat16*>(l.d_pre_ff_norm),
                    d_norm_, M, h, c.post_norm_eps, c.rms_norm_eps, stream_,
                    nullptr, nullptr, nullptr, 64, false);
            }
            mark(t_ar1, tp);
        } else {
            if (!use_fp8_prefill) {
                kernels::quantize_bf16_to_q8(d_attn_, d_xq_, d_dx_, d_sx_, M, weights_.q_out_loc, 64, stream_);
            }
            if (!(use_fp8_prefill && kernels::fp8_prefill_linear(
                      l.o_proj, d_attn_, d_o_, nullptr, M, 1.0f, 0.0f, false, false, stream_, &l.gate_proj))) {
                kernels::linear_forward(
                    l.o_proj, d_attn_, d_o_, M, stream_,
                    use_fp8_prefill ? nullptr : d_xq_,
                    use_fp8_prefill ? nullptr : d_dx_,
                    use_fp8_prefill ? nullptr : d_sx_, 64, false);
            }
            mark(t_oproj, tp);
            comm_.allreduce_sandwich_norm_bf16(
                d_o_, d_x_,
                static_cast<const __nv_bfloat16*>(l.d_post_attn_norm),
                static_cast<const __nv_bfloat16*>(l.d_pre_ff_norm),
                d_norm_, M, h, c.post_norm_eps, c.rms_norm_eps, stream_,
                mlp_need_q8 ? d_xq_ : nullptr, mlp_need_q8 ? d_dx_ : nullptr, mlp_need_q8 ? d_sx_ : nullptr,
                64, /*next_h32=*/(!use_fp8_prefill) && mlp_is_jangh);
            mark(t_ar1, tp);
        }

        // 2f. Fused Gate + Up + SwiGLU (Wave M3c: overlaps down_proj dequant behind up_proj GEMM + SwiGLU!)
        const bool down_is_jangh = (l.down_proj.kind == QuantKind::Jangh);
        const bool down_need_q8  = !use_fp8_prefill;
        if (use_fp8_prefill && kernels::fp8_prefill_fused_gate_up_swiglu(
                l.gate_proj, l.up_proj, d_norm_, d_act_, M,
                /*x_is_h32=*/mlp_is_jangh, /*next_down_is_jangh=*/down_is_jangh,
                stream_, &l.down_proj)) {
            // Handled via overlapped FP8 Gate+Up + Vectorized SwiGLU->FP8 + prefetched down_proj!
        } else {
            kernels::fused_gate_up_swiglu_forward(
                l.gate_proj, l.up_proj, d_norm_, d_act_, M, stream_,
                mlp_need_q8 ? d_xq_ : nullptr, mlp_need_q8 ? d_dx_ : nullptr, mlp_need_q8 ? d_sx_ : nullptr,
                64, /*x_is_h32=*/(!use_fp8_prefill) && mlp_is_jangh,
                /*fuse_out_h32=*/down_is_jangh,
                down_need_q8 ? d_xq_ : nullptr, down_need_q8 ? d_dx_ : nullptr, down_need_q8 ? d_sx_ : nullptr, 64);
        }
        mark(t_mlp, tp);

        // 2g + 2h. Down projection + Dual-Eps Sandwich Residual Norm #2 + Next in_norm (or final_norm!)
        const __nv_bfloat16* next_nw = nullptr;
        __nv_bfloat16*       next_no = nullptr;
        int8_t* n_q8 = nullptr; float* n_dx = nullptr; float* n_sx = nullptr;
        const bool has_next_layer = (i + 1 < c.num_layers);
        if (has_next_layer) {
            next_nw = static_cast<const __nv_bfloat16*>(weights_.layers[i + 1].d_in_norm);
            next_no = d_norm_;
            if (!use_fp8_prefill) { n_q8 = d_xq_; n_dx = d_dx_; n_sx = d_sx_; }
        } else if (need_logits > 0) {
            next_nw = static_cast<const __nv_bfloat16*>(weights_.d_final_norm);
            next_no = d_norm_;
        }

        if (use_fp8_prefill && !comm_.is_distributed() &&
            kernels::fp8_prefill_linear_sandwich(
                l.down_proj, d_act_, d_x_,
                static_cast<const __nv_bfloat16*>(l.d_post_ff_norm),
                next_nw, next_no, M, c.post_norm_eps, c.rms_norm_eps,
                /*in_is_h32=*/down_is_jangh, /*next_is_h32=*/false,
                /*write_fp8=*/has_next_layer, stream_, next_q)) {
            mark(t_down, tp);
        } else if (use_fp8_prefill && comm_.is_distributed() && comm_.ring_bulk_ok()) {
            kernels::Fp8PrefillRaw raw{};
            if (kernels::fp8_prefill_linear_raw(l.down_proj, d_act_, M, down_is_jangh, raw, stream_, next_q)) {
                mark(t_down, tp);
                const bool ar_ok = comm_.allreduce_sandwich_norm_to_fp8(
                    raw.d_c0, d_x_,
                    static_cast<const __nv_bfloat16*>(l.d_post_ff_norm),
                    next_nw, next_no, raw.d_x_fp8, raw.d_sx_alt, M, raw.M_pad, h,
                    c.post_norm_eps, c.rms_norm_eps, /*next_h32=*/false, /*write_fp8=*/has_next_layer, stream_,
                    raw.d_sx, raw.d_sw);
                kernels::fp8_prefill_finish_raw(raw, has_next_layer ? d_norm_ : nullptr, M, h, false, ar_ok && has_next_layer, stream_);
            } else {
                const size_t nbytes = static_cast<size_t>(M) * h * sizeof(__nv_bfloat16);
                __nv_bfloat16* o_dst = comm_.ring_send_bf16(nbytes);
                if (!o_dst) o_dst = d_o_;
                kernels::fp8_prefill_linear(l.down_proj, d_act_, o_dst, nullptr, M, 1.0f, 0.0f, down_is_jangh, false, stream_, next_q);
                mark(t_down, tp);
                comm_.allreduce_sandwich_norm_bf16(
                    o_dst, d_x_,
                    static_cast<const __nv_bfloat16*>(l.d_post_ff_norm),
                    next_nw, next_no, M, h, c.post_norm_eps, c.rms_norm_eps, stream_,
                    nullptr, nullptr, nullptr, 64, false);
            }
            mark(t_ar2, tp);
        } else {
            if (!(use_fp8_prefill && kernels::fp8_prefill_linear(
                      l.down_proj, d_act_, d_o_, nullptr, M, 1.0f, 0.0f, down_is_jangh, false, stream_, next_q))) {
                kernels::linear_forward(
                    l.down_proj, d_act_, d_o_, M, stream_,
                    down_need_q8 ? d_xq_ : nullptr, down_need_q8 ? d_dx_ : nullptr, down_need_q8 ? d_sx_ : nullptr,
                    64, /*x_is_h32=*/(!use_fp8_prefill) && down_is_jangh);
            }
            mark(t_down, tp);
            comm_.allreduce_sandwich_norm_bf16(
                d_o_, d_x_,
                static_cast<const __nv_bfloat16*>(l.d_post_ff_norm),
                next_nw, next_no, M, h, c.post_norm_eps, c.rms_norm_eps, stream_,
                n_q8, n_dx, n_sx, 64, false);
            mark(t_ar2, tp);
        }

        // 2i. Capture DFlash2 target tap if layer `i` is in `target_layer_ids`!
        if (capture_taps && n_taps > 0) {
            const auto& tids = dflash_weights_.cfg.target_layer_ids;
            for (int ti = 0; ti < n_taps; ++ti) {
                if (tids[ti] == i) {
                    kernels::copy_tap_slice_bf16(
                        d_x_, d_taps_, M, h, ti, n_taps, stream_,
                        dflash2_.tap_k_off(), dflash2_.tap_k_loc());
                    break;
                }
            }
        }
        mark(t_taps, tp);
    }
    if (use_fp8_prefill) kernels::fp8_prefill_invalidate_x_cache();

    // 3. LM-Head on last `need_logits` rows (sharded vocab + fused output_multiplier + softcap!)
    if (need_logits > 0) {
        const int row_off = M - need_logits;
        const __nv_bfloat16* h_head = d_norm_ + static_cast<size_t>(row_off) * h;
        kernels::quantize_bf16_to_q8(h_head, d_xq_, d_dx_, d_sx_, need_logits, h, 64, stream_);
        kernels::lm_head_forward_f32(
            weights_.lm_head, h_head, d_logits_, need_logits,
            c.output_multiplier, c.final_logit_softcapping, stream_,
            d_xq_, d_dx_, d_sx_, 64);
    }
    mark(t_head, tp);
    if (prof) {
        double tot = t_emb + t_qkva + t_rope + t_attn + t_oproj + t_ar1 + t_mlp + t_down + t_ar2 + t_taps + t_head;
        std::printf("  [PROF M=%4d pos=%5d] tot=%6.1fms | emb=%.1f qkva=%.1f rope=%.1f attn=%.1f o=%.1f ar1=%.1f mlp=%.1f dn=%.1f ar2=%.1f tap=%.1f head=%.1f\n",
                    M, start_pos, tot, t_emb, t_qkva, t_rope, t_attn, t_oproj, t_ar1, t_mlp, t_down, t_ar2, t_taps, t_head);
        std::fflush(stdout);
    }
}

void MuseEngine::forward_rows(
    const int32_t* h_tokens,
    const int32_t* h_positions,
    int M, int start_pos, int need_logits, bool capture_taps,
    const uint32_t* h_tree_mask)
{
    const bool use_graph = opts_.enable_graphs && (M >= 1 && M <= 16) &&
                           (!comm_.is_distributed() || comm_.ring_bulk_ok());

    // Same split budget for one word, a cached suffix and a verification batch.
    const int kv_len = start_pos + M;
    const int bucket = (kv_len < 512) ? 0 : ((kv_len < 2048) ? 1 : ((kv_len < 8192) ? 2 : 3));
    const int swa_splits  = (bucket == 0) ? 4 : 8;
    const int full_splits = 4 << bucket;

    if (use_graph) {
        std::memcpy(h_tokens_pin_, h_tokens, M * sizeof(int32_t));
        *h_start_pos_ = start_pos;
        MUSE_CUDA_CHECK(cudaMemcpyAsync(d_tokens_,    h_tokens_pin_, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        MUSE_CUDA_CHECK(cudaMemcpyAsync(d_start_pos_, h_start_pos_,  sizeof(int32_t),     cudaMemcpyHostToDevice, stream_));
        if (h_positions) {
            std::memcpy(h_pos_pin_, h_positions, M * sizeof(int32_t));
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_positions_, h_pos_pin_, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }
        if (h_tree_mask) {
            std::memcpy(h_mask_pin_, h_tree_mask, M * sizeof(uint32_t));
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_, h_mask_pin_, M * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
        }

        const int slot_par = comm_.is_distributed() ? comm_.next_slot() : 0;
        const uint64_t gkey = (static_cast<uint64_t>(M) << 24)
                            | (static_cast<uint64_t>(need_logits) << 16)
                            | (static_cast<uint64_t>(capture_taps ? 1 : 0) << 15)
                            | (static_cast<uint64_t>(h_positions ? 1 : 0) << 14)
                            | (static_cast<uint64_t>(h_tree_mask ? 1 : 0) << 13)
                            | (static_cast<uint64_t>(slot_par & 3) << 8)
                            | static_cast<uint64_t>(bucket);

        auto it = fwd_graphs_.find(gkey);
        if (it == fwd_graphs_.end()) {
            ForwardGraph fg;
            if (comm_.is_distributed()) comm_.reset_capture_ring_ops();
            MUSE_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_rows_body(M, start_pos, need_logits, capture_taps,
                              h_positions != nullptr, h_tree_mask != nullptr,
                              d_start_pos_, swa_splits, full_splits);
            MUSE_CUDA_CHECK(cudaStreamEndCapture(stream_, &fg.graph));
            MUSE_CUDA_CHECK(cudaGraphInstantiate(&fg.exec, fg.graph, nullptr, nullptr, 0));
            if (comm_.is_distributed()) {
                fg.ring_ops = comm_.take_capture_ring_ops();
                comm_.set_next_slot(slot_par); // capture does not execute ops; restore exact parity!
            }
            it = fwd_graphs_.emplace(gkey, fg).first;
        }
        if (comm_.is_distributed() && it->second.ring_ops > 0) {
            comm_.ring_note_submitted(it->second.ring_ops);
            comm_.advance_slot(it->second.ring_ops);
        }
        MUSE_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream_));
        return;
    }

    MUSE_CUDA_CHECK(cudaMemcpyAsync(d_tokens_, h_tokens, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (h_positions) {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(d_positions_, h_positions, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    if (h_tree_mask) {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_, h_tree_mask, M * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
    }
    forward_rows_body(M, start_pos, need_logits, capture_taps,
                      h_positions != nullptr, h_tree_mask != nullptr,
                      nullptr, swa_splits, full_splits);
}

void MuseEngine::apply_logit_mask_words(const uint64_t* h_words, size_t n_words) {
    if (!h_words || n_words == 0) return;
    if (d_logit_mask_words_ < n_words) {
        if (d_logit_mask_) { cudaFree(d_logit_mask_); d_logit_mask_ = nullptr; }
        MUSE_CUDA_CHECK(cudaMalloc(&d_logit_mask_, n_words * sizeof(uint64_t)));
        d_logit_mask_words_ = n_words;
    }
    MUSE_CUDA_CHECK(cudaMemcpyAsync(
        d_logit_mask_, h_words, n_words * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
    const int b16_ws   = weights_.vocab_block16 ? weights_.world_size : 1;
    const int b16_rank = weights_.vocab_block16 ? weights_.rank       : 0;
    kernels::apply_logit_mask_f32(
        d_logits_, d_logit_mask_, weights_.vocab_loc, weights_.vocab_off,
        weights_.cfg.vocab_size, stream_, b16_ws, b16_rank);
}

bool MuseEngine::apply_logit_mask(const std::vector<int32_t>& generated, const SamplingParams& params) {
    if (!params.logit_mask_fn) return true;
    const int vocab = weights_.cfg.vocab_size;
    if (vocab <= 0) return true;
    const size_t req_words = static_cast<size_t>((vocab + 63) / 64);
    h_logit_mask_.clear();
    params.logit_mask_fn(generated, h_logit_mask_);
    if (h_logit_mask_.empty()) return true;
    if (h_logit_mask_.size() < req_words) h_logit_mask_.resize(req_words, 0ULL);

    // Clear padding bits beyond vocab_size and verify at least 1 valid token remains.
    const int rem_bits = vocab & 63;
    if (rem_bits != 0) {
        h_logit_mask_[req_words - 1] &= (1ULL << static_cast<unsigned>(rem_bits)) - 1ULL;
    }
    bool any_valid = false;
    for (size_t i = 0; i < req_words; ++i) {
        if (h_logit_mask_[i] != 0ULL) { any_valid = true; break; }
    }
    if (!any_valid) return true;

    if (comm_.is_distributed()) {
        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::ApplyLogitMask))) return false;
        uint32_t nw = static_cast<uint32_t>(req_words);
        if (!comm_.bcast_step(&nw, sizeof(nw))) return false;
        if (!comm_.bcast_ctrl(h_logit_mask_.data(), req_words * sizeof(uint64_t))) return false;
    }
    apply_logit_mask_words(h_logit_mask_.data(), req_words);
    return true;
}

bool MuseEngine::sample_rows(
    int M, const SamplingParams& params, int start_step_pos, std::vector<int32_t>& h_out_tokens, int logit_row_off)
{
    const bool filtered = (params.temperature > 1e-6f) &&
                          (params.top_k > 0 || params.top_p < 0.9999f || params.min_p > 0.0f);
    auto* d_best = static_cast<kernels::TopKCand*>(d_best_);
    auto* d_pkt  = static_cast<kernels::RowFilterPacket*>(d_pkt_);
    auto* h_best = static_cast<kernels::TopKCand*>(h_best_);
    auto* h_pkt  = static_cast<kernels::RowFilterPacket*>(h_pkt_);
    const int b16_ws   = weights_.vocab_block16 ? weights_.world_size : 1;
    const int b16_rank = weights_.vocab_block16 ? weights_.rank       : 0;

    kernels::sample_shard_rows(
        d_logits_ + static_cast<size_t>(logit_row_off) * weights_.vocab_loc,
        M, weights_.vocab_loc, weights_.vocab_off,
        params.temperature, params.seed, start_step_pos,
        params.top_k, params.top_p, params.min_p,
        d_best, filtered ? d_pkt : nullptr, stream_, b16_ws, b16_rank);

    const int ws = comm_.world_size();
    if (!filtered) {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(h_best, d_best, M * sizeof(kernels::TopKCand), cudaMemcpyDeviceToHost, stream_));
        MUSE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        h_out_tokens.resize(M);
        if (comm_.is_distributed()) {
            std::vector<kernels::TopKCand> all_best(static_cast<size_t>(ws) * M);
            if (!comm_.allgather_small(h_best, all_best.data(), static_cast<size_t>(M) * sizeof(kernels::TopKCand))) return false;
            for (int r = 0; r < M; ++r) {
                kernels::TopKCand best = all_best[r];
                for (int rk = 1; rk < ws; ++rk) {
                    const auto& c = all_best[static_cast<size_t>(rk) * M + r];
                    if (c.val > best.val || (c.val == best.val && c.id < best.id)) best = c;
                }
                h_out_tokens[r] = best.id;
            }
        } else {
            for (int r = 0; r < M; ++r) h_out_tokens[r] = h_best[r].id;
        }
    } else {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(h_pkt, d_pkt, M * sizeof(kernels::RowFilterPacket), cudaMemcpyDeviceToHost, stream_));
        MUSE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        h_out_tokens.resize(M);
        if (comm_.is_distributed()) {
            std::vector<kernels::RowFilterPacket> all_pkts(static_cast<size_t>(ws) * M);
            if (!comm_.allgather_small(h_pkt, all_pkts.data(), static_cast<size_t>(M) * sizeof(kernels::RowFilterPacket))) return false;
            kernels::RowFilterPacket row_pkts[comm::kMaxWorld];
            for (int r = 0; r < M; ++r) {
                for (int rk = 0; rk < ws; ++rk) row_pkts[rk] = all_pkts[static_cast<size_t>(rk) * M + r];
                h_out_tokens[r] = kernels::merge_filter_packets_host(
                    row_pkts, ws, params.temperature, params.top_k, params.top_p, params.min_p, params.seed, start_step_pos + r);
            }
        } else {
            for (int r = 0; r < M; ++r) {
                h_out_tokens[r] = kernels::merge_filter_packets_host(
                    &h_pkt[r], 1, params.temperature, params.top_k, params.top_p, params.min_p, params.seed, start_step_pos + r);
            }
        }
    }
    return !comm_.is_distributed() || comm_.alive();
}

void MuseEngine::promote_tree_fork(int pos, int src_row, int dst_row, bool has_taps) {
    const auto& c = weights_.cfg;
    for (int i = 0; i < c.num_layers; ++i) {
        const int cap = weights_.layers[i].is_sliding ? swa_cap_ : full_cap_;
        kernels::copy_kv_slot_bf16(
            d_k_cache_[i], d_v_cache_[i],
            weights_.kv_heads_loc, cap, c.head_dim,
            pos + src_row, pos + dst_row, weights_.layers[i].is_sliding, stream_);
    }
    if (has_taps && dflash2_.active()) {
        const size_t row_bytes = static_cast<size_t>(dflash2_.tap_k_loc()) * sizeof(__nv_bfloat16);
        MUSE_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(d_taps_) + static_cast<size_t>(dst_row) * row_bytes,
            reinterpret_cast<const uint8_t*>(d_taps_) + static_cast<size_t>(src_row) * row_bytes,
            row_bytes, cudaMemcpyDeviceToDevice, stream_));
    }
}

bool MuseEngine::penalize(
    const SamplingParams& params, const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer, const std::vector<int32_t>& rows)
{
    const bool first = answer.empty();
    if (first) said_n_ = 0;
    PenaltyCmd cmd{params.repetition_penalty, params.presence_penalty, params.frequency_penalty, -1,
                   static_cast<int32_t>(answer.size() - said_n_), static_cast<int32_t>(rows.size() / 2)};
    std::vector<int32_t> words;
    if (first) {
        if (params.repetition_penalty != 1.0f) words = prompt;
        cmd.n_prompt = static_cast<int32_t>(words.size());
    }
    words.insert(words.end(), answer.begin() + said_n_, answer.end());
    words.insert(words.end(), rows.begin(), rows.end());
    said_n_ = answer.size();
    if (comm_.is_distributed()) {
        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::Penalize))) return false;
        if (!comm_.bcast_step(&cmd, sizeof(cmd))) return false;
        if (!comm_.bcast_step(words.data(), words.size() * sizeof(int32_t))) return false;
    }
    penalize_rows(cmd, words.data());
    return true;
}

void MuseEngine::penalize_rows(const PenaltyCmd& cmd, const int32_t* words) {
    if (cmd.n_prompt >= 0) said_.clear();
    for (int i = 0; i < cmd.n_prompt; ++i) said_[*words++]; // 0 times in the answer
    for (int i = 0; i < cmd.n_said; ++i) ++said_[*words++];

    std::vector<kernels::TokenPenalty>& list = h_penalties_;
    list.clear();
    auto add = [&](int row, int32_t tok, int times) {
        int loc = tok - weights_.vocab_off;
        if (weights_.vocab_block16 && weights_.world_size > 1) {
            const int block = tok >> 4;
            loc = block % weights_.world_size == weights_.rank ? (block / weights_.world_size) * 16 + (tok & 15) : -1;
        }
        if (loc < 0 || loc >= weights_.vocab_loc) return; // another rank's
        const float sub = times > 0 ? cmd.presence + cmd.frequency * static_cast<float>(times) : 0.0f;
        if (cmd.repetition != 1.0f || sub != 0.0f) list.push_back({row, loc, cmd.repetition, sub});
    };
    // Row r stands for the answer plus the drafted words that lead to it. Words that are drafted nowhere count the same in every row.
    std::vector<int32_t> drafted;
    for (int r = 0; r < cmd.n_rows; ++r) if (words[2 * r] >= 0) drafted.push_back(words[2 * r + 1]);
    std::sort(drafted.begin(), drafted.end());
    drafted.erase(std::unique(drafted.begin(), drafted.end()), drafted.end());
    for (const auto& [tok, times] : said_) if (!std::binary_search(drafted.begin(), drafted.end(), tok)) add(0, tok, times);
    const int n_all = static_cast<int>(list.size());
    for (int r = 0; r < cmd.n_rows; ++r) {
        for (int32_t tok : drafted) {
            const auto it = said_.find(tok);
            int times = it != said_.end() ? it->second : 0;
            for (int up = r; words[2 * up] >= 0; up = words[2 * up]) times += words[2 * up + 1] == tok;
            if (times > 0 || it != said_.end()) add(r, tok, times);
        }
    }
    if (list.empty()) return;

    if (d_penalties_cap_ < list.size()) {
        if (d_penalties_) { cudaFree(d_penalties_); d_penalties_ = nullptr; }
        d_penalties_cap_ = list.size() * 2;
        MUSE_CUDA_CHECK(cudaMalloc(&d_penalties_, d_penalties_cap_ * sizeof(kernels::TokenPenalty)));
    }
    MUSE_CUDA_CHECK(cudaMemcpyAsync(d_penalties_, list.data(), list.size() * sizeof(kernels::TokenPenalty), cudaMemcpyHostToDevice, stream_));
    kernels::apply_token_penalties(d_logits_, d_penalties_, n_all, static_cast<int>(list.size()) - n_all, cmd.n_rows, weights_.vocab_loc, stream_);
}

// ============================================================================
// Rank 0 Main Generate Loop: Prefix Cache + Chunked Prefill + Adaptive DFlash2
// ============================================================================

bool MuseEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    const SamplingParams& req_params,
    GenerateResult& res,
    TokenCallback on_token,
    std::string* err)
{
    if (!initialized_ || prompt_tokens.empty()) {
        if (err) *err = initialized_ ? "Empty prompt" : "The engine is not running, restart the cluster";
        return false;
    }
    for (int32_t t : prompt_tokens) {
        if (t < 0 || t >= weights_.cfg.vocab_size) {
            if (err) *err = "Prompt token " + std::to_string(t) + " is outside the vocabulary";
            return false;
        }
    }
    // The NoPE layers hold `full_cap_` KV rows and do not wrap: stop before a prompt or an answer runs past them.
    // Verify rows never go beyond `prompt + max_tokens` (AR/draft rows end 2 earlier, plus up to 2 tree forks).
    if (prompt_tokens.size() + 2 > static_cast<size_t>(full_cap_)) {
        if (err) *err = "Prompt has " + std::to_string(prompt_tokens.size()) + " tokens, the maximum context length is "
                      + std::to_string(full_cap_) + " (--max-ctx)";
        return false;
    }
    auto control_error = [&]() {
        // Some workers may already have advanced. Never reuse this group.
        initialized_ = false;
        if (err) *err = "Failed to send a generation command. Restart the group.";
        return false;
    };
    SamplingParams params = req_params;
    params.max_tokens = std::min(params.max_tokens, full_cap_ - static_cast<int>(prompt_tokens.size()) - 1);
    res = GenerateResult{};
    res.max_tokens = params.max_tokens;
    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    const auto t_start = Clock::now();

    auto lost_peer = [&]() {
        initialized_ = false;  // also when the other Spark still answers: the two are no longer in step
        if (err) *err = "Lost the connection to another Spark, restart the cluster";
        return false;
    };
    if (comm_.is_distributed() && !comm_.alive()) return lost_peer();

    const bool has_logit_mask = static_cast<bool>(params.logit_mask_fn);
    const bool use_df = dflash2_.active() && opts_.enable_dflash2 && !has_logit_mask;

    // 1. Exact Prefix Cache Match (both target KV and DFlash2 KV!)
    int reuse = 0;
    if (opts_.enable_prefix && !cached_seq_.empty()) {
        int lim = static_cast<int>(std::min(cached_seq_.size(), prompt_tokens.size()));
        if (lim == static_cast<int>(prompt_tokens.size())) lim = std::max(0, lim - 1); // always run >= 1 token to get logits!
        while (reuse < lim && cached_seq_[reuse] == prompt_tokens[reuse]) ++reuse;
        // If sliding window would have evicted needed prefix tokens, only reuse if within exact continuity
        if (reuse > 0 && static_cast<int>(cached_seq_.size()) - reuse > 0) {
            // Sliding window ring buffer was overwritten beyond `reuse` if `cached_seq_.size() > reuse + swa_cap_ - window`!
            // Safe rule: exact prefix reuse when cached_seq_.size() - reuse == 0 OR cached_seq_.size() <= swa_cap_!
            if (static_cast<int>(cached_seq_.size()) > weights_.cfg.sliding_window) {
                reuse = 0;
            }
        }
    }
    if (reuse == 0) {
        dflash2_.reset_kv();
        dflash2_.reset_active_vocab();
        cached_seq_.clear();
        if (comm_.is_distributed() && !comm_.send_step(static_cast<uint32_t>(CtrlOp::ResetKv))) return control_error();
    } else {
        // Trim DFlash2 kv_len if needed (exact when reuse == kv_len, OR safely rewind when un-wrapped inside SWA)
        // Consecutive masked requests write only target KV. An exact append
        // needs no draft state. Rebuild as usual when drafting resumes.
        const bool target_only = !use_df && dflash2_.kv_len() == 0 &&
                                 reuse == static_cast<int>(cached_seq_.size());
        if (!target_only && dflash2_.active() && dflash2_.kv_len() != reuse) {
            if (reuse < dflash2_.kv_len() && dflash2_.kv_len() <= dflash_weights_.cfg.sliding_window) {
                dflash2_.truncate_kv(reuse);
                if (comm_.is_distributed()) {
                    if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::TruncateKv))) return control_error();
                    int32_t new_len = reuse;
                    if (!comm_.bcast_step(&new_len, sizeof(new_len))) return control_error();
                }
                cached_seq_.resize(reuse);
            } else {
                reuse = 0;
                dflash2_.reset_kv();
                dflash2_.reset_active_vocab();
                cached_seq_.clear();
                if (comm_.is_distributed() && !comm_.send_step(static_cast<uint32_t>(CtrlOp::ResetKv))) return control_error();
            }
        } else {
            cached_seq_.resize(reuse);
        }
    }
    if (dflash2_.active()) dflash2_.note_tokens(prompt_tokens.data(), static_cast<int>(prompt_tokens.size()));
    res.cached_tokens = reuse;

    // 2. Chunked Cold/Delta Prefill (with INT8 Tensor Cores + DFlash2 context tap commit!)
    const int p_len = static_cast<int>(prompt_tokens.size());
    int pos = reuse;
    const bool has_penalty = params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f;

    const int df_win = use_df ? dflash_weights_.cfg.sliding_window : 0;
    while (pos < p_len) {
        const int chunk = std::min(max_chunk_, p_len - pos);
        const bool is_last = (pos + chunk == p_len);
        const int need_logits = is_last ? 1 : 0;
        // DFlash2 only attends to its trailing `sliding_window` (2048) tokens!
        // Skip capturing & projecting taps for prompt chunks strictly before `p_len - df_win`!
        const bool need_df_chunk = use_df && (pos + chunk > p_len - df_win);

        if (comm_.is_distributed()) {
            if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::PrefillChunk))) return control_error();
            ForwardCmd fcmd{chunk, pos, need_logits, need_df_chunk ? 1 : 0, 0, 0};
            if (!comm_.bcast_step(&fcmd, sizeof(fcmd))) return control_error();
            if (!comm_.bcast_ctrl(const_cast<int32_t*>(prompt_tokens.data() + pos), chunk * sizeof(int32_t))) return control_error();
        }
        forward_rows(prompt_tokens.data() + pos, nullptr, chunk, pos, need_logits, need_df_chunk);

        if (use_df) {
            if (need_df_chunk) {
                if (comm_.is_distributed()) {
                    if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::DFlashCommit))) return control_error();
                    int32_t n_new = chunk;
                    if (!comm_.bcast_step(&n_new, sizeof(n_new))) return control_error();
                }
                dflash2_.commit_taps(d_taps_, chunk, stream_);
            } else {
                if (comm_.is_distributed()) {
                    if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::DFlashCommit))) return control_error();
                    int32_t n_skip = -chunk; // negative => advance logical kv_len only!
                    if (!comm_.bcast_step(&n_skip, sizeof(n_skip))) return control_error();
                }
                dflash2_.skip_kv(chunk);
            }
        }
        pos += chunk;
        if (opts_.on_prefill_chunk) opts_.on_prefill_chunk();
    }

    // Sample first generated token!
    std::vector<int32_t> sampled;
    if (has_penalty && !penalize(params, prompt_tokens, res.tokens, {-1, 0})) return control_error();
    if (has_logit_mask && !apply_logit_mask(res.tokens, params)) return control_error();
    if (comm_.is_distributed()) {
        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::Sample))) return control_error();
        SampleCmd scmd{1, 0, p_len, params.top_k, params.temperature, params.top_p, params.min_p, params.seed};
        if (!comm_.bcast_step(&scmd, sizeof(scmd))) return control_error();
    }
    if (!sample_rows(1, params, p_len, sampled, 0)) return lost_peer();
    int32_t cur_tok = sampled[0];
    if (dflash2_.active()) dflash2_.note_token(cur_tok);

    res.ttft_ms = ms_since(t_start);
    const int new_prompt_toks = std::max(1, p_len - reuse);
    res.prefill_tps = static_cast<double>(new_prompt_toks) / std::max(res.ttft_ms / 1000.0, 1e-6);

    cached_seq_.assign(prompt_tokens.begin(), prompt_tokens.end());
    res.tokens.push_back(cur_tok);
    if (on_token && !on_token(cur_tok, (!params.ignore_eos && is_eos_tok(weights_.cfg, cur_tok)) || params.max_tokens <= 1)) {
        res.total_ms = ms_since(t_start);
        return true;
    }
    if ((!params.ignore_eos && is_eos_tok(weights_.cfg, cur_tok)) || params.max_tokens <= 1) {
        res.total_ms = ms_since(t_start);
        return true;
    }

    // 3. Adaptive Speculative Decode Loop (DFlash2 + Prompt-Lookup + Top-2 Tree + T>0 Seeded Lossless!)
    controller_.reset(dflash2_.active() ? dflash2_.block_size() : 0, opts_.enable_tree);
    std::vector<int32_t> history = prompt_tokens;
    history.push_back(cur_tok);
    const auto t_dec0 = Clock::now();

    std::vector<int32_t> draft_ids, alt_ids;
    std::vector<float>   margins;

    while (static_cast<int>(res.tokens.size()) < params.max_tokens) {
        const int rem = params.max_tokens - static_cast<int>(res.tokens.size());
        const bool stochastic = (params.temperature > 1e-6f);

        // Determine draft depth K
        int depth = 0;
        bool used_lookup = false;
        draft_ids.clear(); alt_ids.clear(); margins.clear();

        if (use_df && rem >= 2) {
            if (opts_.fixed_draft_k > 0) {
                depth = std::min(opts_.fixed_draft_k, std::min(dflash2_.block_size(), rem - 1));
            } else {
                depth = controller_.choose_depth(rem, stochastic);
            }
        }

        // Try zero-cost verbatim Prompt-Lookup/SAM first when drafting is enabled!
        double draft_ms = 0.0;
        if (depth > 0 && opts_.enable_lookup && opts_.fixed_draft_k == 0) {
            int lk = controller_.try_prompt_lookup(history, depth, draft_ids);
            if (lk >= 3) {
                depth = lk;
                used_lookup = true;
            }
        }

        // Otherwise run GPU DFlash2 masked-block drafter (TP=1 or TP=2 sharded!)
        if (depth > 0 && !used_lookup) {
            auto td0 = Clock::now();
            if (comm_.is_distributed()) {
                if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::DFlashPropose))) return control_error();
                ProposeCmd pcmd{cur_tok, depth, pos + 1, params.temperature, params.draw_scale, params.seed};
                if (!comm_.bcast_step(&pcmd, sizeof(pcmd))) return control_error();
            }
            dflash2_.propose(
                cur_tok, depth, params.temperature, params.draw_scale, params.seed, pos + 1,
                draft_ids, opts_.enable_tree ? &alt_ids : nullptr, opts_.enable_tree ? &margins : nullptr, stream_);
            draft_ms = ms_since(td0);
        }

        // Pure AR step (depth == 0)
        if (depth <= 0) {
            auto ta0 = Clock::now();
            if (comm_.is_distributed()) {
                if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::ForwardStep))) return control_error();
                ForwardCmd fcmd{1, pos, 1, use_df ? 1 : 0, 0, 0};
                if (!comm_.bcast_step(&fcmd, sizeof(fcmd))) return control_error();
                if (!comm_.bcast_step(&cur_tok, sizeof(cur_tok))) return control_error();
            }
            forward_rows(&cur_tok, nullptr, 1, pos, 1, use_df);
            if (use_df) {
                if (comm_.is_distributed()) {
                    if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::DFlashCommit))) return control_error();
                    int32_t n_new = 1;
                    if (!comm_.bcast_step(&n_new, sizeof(n_new))) return control_error();
                }
                dflash2_.commit_taps(d_taps_, 1, stream_);
            }
            if (has_penalty && !penalize(params, prompt_tokens, res.tokens, {-1, 0})) return control_error();
            if (has_logit_mask && !apply_logit_mask(res.tokens, params)) return control_error();
            if (comm_.is_distributed()) {
                if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::Sample))) return control_error();
                SampleCmd scmd{1, 0, pos + 1, params.top_k, params.temperature, params.top_p, params.min_p, params.seed};
                if (!comm_.bcast_step(&scmd, sizeof(scmd))) return control_error();
            }
            if (!sample_rows(1, params, pos + 1, sampled, 0)) return lost_peer();
            controller_.observe_ar(ms_since(ta0));

            cached_seq_.push_back(cur_tok);
            ++pos;
            cur_tok = sampled[0];
            history.push_back(cur_tok);
            res.tokens.push_back(cur_tok);
            bool eos = (!params.ignore_eos && is_eos_tok(weights_.cfg, cur_tok));
            bool fin = eos || (static_cast<int>(res.tokens.size()) >= params.max_tokens);
            if (on_token && !on_token(cur_tok, fin)) break;
            if (eos) break;
            continue;
        }

        // Speculative Verification Pass (M <= 16 rows: main chain + up to 2 early top-2 tree forks!)
        auto tv0 = Clock::now();
        std::vector<int32_t> ver_tokens;
        std::vector<int32_t> ver_pos;
        std::vector<uint32_t> tree_mask;
        int fork_at[2]   = {-1, -1};
        int fork_node[2] = {-1, -1};
        int num_forks    = 0;

        // Trade up to 2 low-reach tail draft slots for early-position top-2 forks inside M<=16!
        int main_depth = depth;
        if (!used_lookup && opts_.enable_tree && !margins.empty()) {
            num_forks = controller_.select_tree_forks(depth, stochastic, draft_ids, alt_ids, margins, fork_at);
            if (num_forks > 0) {
                if (1 + main_depth + num_forks > 16) {
                    main_depth = std::max(6, 15 - num_forks);
                }
                // Keep only forks strictly inside main_depth
                int kept = 0;
                for (int f = 0; f < num_forks; ++f) {
                    if (fork_at[f] < main_depth) fork_at[kept++] = fork_at[f];
                }
                num_forks = kept;
            }
        }

        ver_tokens.reserve(16);
        ver_tokens.push_back(cur_tok);
        for (int j = 0; j < main_depth; ++j) ver_tokens.push_back(draft_ids[j]);

        if (num_forks > 0) {
            for (int f = 0; f < num_forks; ++f) {
                fork_node[f] = static_cast<int>(ver_tokens.size());
                ver_tokens.push_back(alt_ids[fork_at[f]]);
            }
            ver_pos.resize(ver_tokens.size());
            tree_mask.resize(ver_tokens.size(), 0u);
            for (int r = 0; r <= main_depth; ++r) {
                ver_pos[r] = pos + r;
                tree_mask[r] = (1u << (r + 1)) - 1u;
            }
            for (int f = 0; f < num_forks; ++f) {
                ver_pos[fork_node[f]] = pos + fork_at[f] + 1;
                tree_mask[fork_node[f]] = ((1u << (fork_at[f] + 1)) - 1u) | (1u << fork_node[f]);
            }
        }

        const int M = static_cast<int>(ver_tokens.size());
        const bool use_tree_now = (num_forks > 0);

        if (comm_.is_distributed()) {
            if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::ForwardStep))) return control_error();
            ForwardCmd fcmd{M, pos, M, use_df ? 1 : 0, use_tree_now ? 1 : 0, use_tree_now ? 1 : 0};
            if (!comm_.bcast_step(&fcmd, sizeof(fcmd))) return control_error();
            if (!comm_.bcast_step(ver_tokens.data(), M * sizeof(int32_t))) return control_error();
            if (use_tree_now) {
                if (!comm_.bcast_step(ver_pos.data(), M * sizeof(int32_t))) return control_error();
                if (!comm_.bcast_step(tree_mask.data(), M * sizeof(uint32_t))) return control_error();
            }
        }
        forward_rows(
            ver_tokens.data(),
            use_tree_now ? ver_pos.data() : nullptr,
            M, pos, M, use_df,
            use_tree_now ? tree_mask.data() : nullptr);

        if (has_penalty) {
            std::vector<int32_t> rows{-1, 0}; // row 0 follows cur_tok, which is in the answer already
            for (int j = 1; j <= main_depth; ++j) { rows.push_back(j - 1); rows.push_back(ver_tokens[j]); }
            for (int f = 0; f < num_forks; ++f)   { rows.push_back(fork_at[f]); rows.push_back(ver_tokens[fork_node[f]]); }
            if (!penalize(params, prompt_tokens, res.tokens, rows)) return control_error();
        }

        // Sample target predictions for main-chain rows `0 .. main_depth`!
        if (comm_.is_distributed()) {
            if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::Sample))) return control_error();
            SampleCmd scmd{main_depth + 1, 0, pos + 1, params.top_k, params.temperature, params.top_p, params.min_p, params.seed};
            if (!comm_.bcast_step(&scmd, sizeof(scmd))) return control_error();
        }
        if (!sample_rows(main_depth + 1, params, pos + 1, sampled, 0)) return lost_peer();

        // Exact Lossless Acceptance Verification (0-ULP identical to Pure AR for both T=0 AND seeded T>0!)
        int accepted = 0;
        bool tree_hit = false;
        while (accepted < main_depth && sampled[accepted] == draft_ids[accepted]) {
            ++accepted;
        }
        int32_t bonus_tok = sampled[accepted];
        int32_t tree_extra_tok = -1;

        // Check if ANY of our top-2 tree forks matched the rejection token!
        if (use_tree_now && static_cast<int>(res.tokens.size()) + accepted + 2 <= params.max_tokens) {
            for (int f = 0; f < num_forks; ++f) {
                if (accepted == fork_at[f] && bonus_tok == alt_ids[fork_at[f]]) {
                    tree_hit = true;
                    if (comm_.is_distributed()) {
                        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::TreePromote))) return control_error();
                        TreePromoteCmd tcmd{pos, fork_node[f], fork_at[f] + 1, use_df ? 1 : 0};
                        if (!comm_.bcast_step(&tcmd, sizeof(tcmd))) return control_error();
                    }
                    promote_tree_fork(pos, fork_node[f], fork_at[f] + 1, use_df);

                    std::vector<int32_t> fork_sampled;
                    if (comm_.is_distributed()) {
                        if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::Sample))) return control_error();
                        SampleCmd scmd{1, fork_node[f], pos + fork_at[f] + 2, params.top_k, params.temperature, params.top_p, params.min_p, params.seed};
                        if (!comm_.bcast_step(&scmd, sizeof(scmd))) return control_error();
                    }
                    if (!sample_rows(1, params, pos + fork_at[f] + 2, fork_sampled, fork_node[f])) return lost_peer();
                    tree_extra_tok = fork_sampled[0];
                    break;
                }
            }
        }
        double verify_ms = ms_since(tv0);

        const int committed = accepted + (tree_hit ? 2 : 1);
        if (use_df) {
            if (comm_.is_distributed()) {
                if (!comm_.send_step(static_cast<uint32_t>(CtrlOp::DFlashCommit))) return control_error();
                int32_t n_new = committed;
                if (!comm_.bcast_step(&n_new, sizeof(n_new))) return control_error();
            }
            dflash2_.commit_taps(d_taps_, committed, stream_);
        }

        controller_.observe_spec(main_depth, accepted + (tree_hit ? 1 : 0), draft_ms, verify_ms, used_lookup, tree_hit);

        // Advance logical KV cache position by `committed`
        cached_seq_.push_back(cur_tok);
        for (int j = 0; j < accepted; ++j) {
            cached_seq_.push_back(draft_ids[j]);
            if (dflash2_.active()) dflash2_.note_token(draft_ids[j]);
        }
        if (tree_hit) {
            cached_seq_.push_back(bonus_tok); // bonus_tok == alt_ids[fork_at]!
            if (dflash2_.active()) dflash2_.note_token(bonus_tok);
        }
        if (dflash2_.active()) dflash2_.note_token(tree_hit ? tree_extra_tok : bonus_tok);
        pos += committed;

        // Emit accepted draft tokens + bonus token (+ free tree bonus token on tree_hit!)
        bool stop_now = false;
        for (int j = 0; j < accepted; ++j) {
            int32_t t = draft_ids[j];
            history.push_back(t);
            res.tokens.push_back(t);
            bool eos = (!params.ignore_eos && is_eos_tok(weights_.cfg, t));
            bool fin = eos || (static_cast<int>(res.tokens.size()) >= params.max_tokens);
            if (on_token && !on_token(t, fin)) { stop_now = true; break; }
            if (fin) { stop_now = true; break; }
        }
        if (stop_now) break;

        if (tree_hit) {
            // Emit bonus_tok (= alt_ids[fork_at]) first, then cur_tok = tree_extra_tok!
            history.push_back(bonus_tok);
            res.tokens.push_back(bonus_tok);
            bool eos = (!params.ignore_eos && is_eos_tok(weights_.cfg, bonus_tok));
            bool fin = eos || (static_cast<int>(res.tokens.size()) >= params.max_tokens);
            if (on_token && !on_token(bonus_tok, fin)) break;
            if (fin) break;
            cur_tok = tree_extra_tok;
        } else {
            cur_tok = bonus_tok;
        }
        history.push_back(cur_tok);
        res.tokens.push_back(cur_tok);
        bool eos = (!params.ignore_eos && is_eos_tok(weights_.cfg, cur_tok));
        bool fin = eos || (static_cast<int>(res.tokens.size()) >= params.max_tokens);
        if (on_token && !on_token(cur_tok, fin)) break;
        if (fin) break;
    }

    const auto t_end = Clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec0).count();
    res.total_ms  = ms_since(t_start);
    const int gen_n = static_cast<int>(res.tokens.size());
    res.decode_tps = (gen_n > 1) ? (static_cast<double>(gen_n - 1) / std::max(res.decode_ms / 1000.0, 1e-6)) : 0.0;
    res.spec = controller_.stats();
    return true;
}

// ============================================================================
// Rank 1 Lockstep Worker Loop (2x DGX Spark TP=2)
// ============================================================================

bool MuseEngine::run_worker_loop(std::string* err) {
    if (!initialized_ || opts_.rank == 0) {
        if (err) *err = "run_worker_loop is for Rank 1 only";
        return false;
    }
    std::printf("[muse_worker] Rank %d entering lockstep loop...\n", opts_.rank);
    std::fflush(stdout);

    std::vector<int32_t> tok_buf, pos_buf;
    std::vector<uint32_t> mask_buf;
    std::vector<int32_t> sampled, draft_ids;

    for (;;) {
        uint32_t op_raw = 0;
        if (!comm_.recv_op(&op_raw)) {
            if (err) *err = "Rank 1 lost control connection";
            return false;
        }
        CtrlOp op = static_cast<CtrlOp>(op_raw);
        if (op == CtrlOp::Shutdown) {
            std::printf("[muse_worker] Shutdown received; exiting cleanly.\n");
            std::fflush(stdout);
            return true;
        }
        if (op == CtrlOp::ResetKv) {
            dflash2_.reset_kv();
            dflash2_.reset_active_vocab();
            continue;
        }
        if (op == CtrlOp::TruncateKv) {
            int32_t new_len = 0;
            if (!comm_.bcast_step(&new_len, sizeof(new_len))) return false;
            dflash2_.truncate_kv(new_len);
            continue;
        }
        if (op == CtrlOp::PrefillChunk) {
            ForwardCmd fcmd{};
            if (!comm_.bcast_step(&fcmd, sizeof(fcmd))) return false;
            tok_buf.resize(fcmd.M);
            if (!comm_.bcast_ctrl(tok_buf.data(), fcmd.M * sizeof(int32_t))) return false;
            if (dflash2_.active()) dflash2_.note_tokens(tok_buf.data(), fcmd.M);
            forward_rows(tok_buf.data(), nullptr, fcmd.M, fcmd.start_pos, fcmd.need_logits, fcmd.capture_taps != 0);
            continue;
        }
        if (op == CtrlOp::ForwardStep) {
            ForwardCmd fcmd{};
            if (!comm_.bcast_step(&fcmd, sizeof(fcmd))) return false;
            tok_buf.resize(fcmd.M);
            if (!comm_.bcast_step(tok_buf.data(), fcmd.M * sizeof(int32_t))) return false;
            if (fcmd.has_positions) {
                pos_buf.resize(fcmd.M);
                if (!comm_.bcast_step(pos_buf.data(), fcmd.M * sizeof(int32_t))) return false;
            }
            if (fcmd.has_tree_mask) {
                mask_buf.resize(fcmd.M);
                if (!comm_.bcast_step(mask_buf.data(), fcmd.M * sizeof(uint32_t))) return false;
            }
            forward_rows(
                tok_buf.data(),
                fcmd.has_positions ? pos_buf.data() : nullptr,
                fcmd.M, fcmd.start_pos, fcmd.need_logits, fcmd.capture_taps != 0,
                fcmd.has_tree_mask ? mask_buf.data() : nullptr);
            continue;
        }
        if (op == CtrlOp::ApplyLogitMask) {
            uint32_t nw = 0;
            if (!comm_.bcast_step(&nw, sizeof(nw))) return false;
            h_logit_mask_.resize(nw);
            if (nw > 0 && !comm_.bcast_ctrl(h_logit_mask_.data(), static_cast<size_t>(nw) * sizeof(uint64_t))) return false;
            apply_logit_mask_words(h_logit_mask_.data(), nw);
            continue;
        }
        if (op == CtrlOp::Penalize) {
            PenaltyCmd cmd{};
            if (!comm_.bcast_step(&cmd, sizeof(cmd))) return false;
            tok_buf.resize(static_cast<size_t>(std::max(cmd.n_prompt, 0)) + cmd.n_said + 2 * static_cast<size_t>(cmd.n_rows));
            if (!comm_.bcast_step(tok_buf.data(), tok_buf.size() * sizeof(int32_t))) return false;
            penalize_rows(cmd, tok_buf.data());
            continue;
        }
        if (op == CtrlOp::Sample) {
            SampleCmd scmd{};
            if (!comm_.bcast_step(&scmd, sizeof(scmd))) return false;
            SamplingParams sp{};
            sp.temperature = scmd.temperature;
            sp.top_k = scmd.top_k; sp.top_p = scmd.top_p; sp.min_p = scmd.min_p; sp.seed = scmd.seed;
            if (!sample_rows(scmd.M, sp, scmd.start_step_pos, sampled, scmd.logit_row_off)) {
                if (err) *err = "lost the connection to another Spark";
                return false;
            }
            continue;
        }
        if (op == CtrlOp::TreePromote) {
            TreePromoteCmd tcmd{};
            if (!comm_.bcast_step(&tcmd, sizeof(tcmd))) return false;
            promote_tree_fork(tcmd.pos, tcmd.src_row, tcmd.dst_row, tcmd.has_taps != 0);
            continue;
        }
        if (op == CtrlOp::DFlashCommit) {
            int32_t n_new = 0;
            if (!comm_.bcast_step(&n_new, sizeof(n_new))) return false;
            if (n_new > 0)      dflash2_.commit_taps(d_taps_, n_new, stream_);
            else if (n_new < 0) dflash2_.skip_kv(-n_new);
            continue;
        }
        if (op == CtrlOp::DFlashPropose) {
            ProposeCmd pcmd{};
            if (!comm_.bcast_step(&pcmd, sizeof(pcmd))) return false;
            if (dflash2_.active()) dflash2_.note_token(pcmd.anchor_id);
            dflash2_.propose(pcmd.anchor_id, pcmd.depth, pcmd.temperature, pcmd.draw_scale, pcmd.seed, pcmd.draft_start_pos, draft_ids, nullptr, nullptr, stream_);
            continue;
        }
    }
}

} // namespace muse
