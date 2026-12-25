#pragma once

#include "hy41_config.h"
#include "hy41_janght.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
#include <cuda_bf16.h>
#endif

namespace hy41 {

namespace comm { class DirectComm; }

struct MxFp8Weight {
    const uint8_t* w_fp8  = nullptr; // [N, K] E4M3 row-major
    const uint8_t* sc_raw = nullptr; // [N, K/32] UE8M0 row-major (M=1..16 GEMV/GEMM)
    const uint8_t* sc_swz = nullptr; // [N_pad, K_blk_pad] 128x4 swizzled UE8M0 (M>16 cuBLASLt)
    int N = 0;
    int K = 0;
    bool valid() const noexcept { return w_fp8 != nullptr && sc_raw != nullptr && N > 0 && K > 0; }
};

struct Int4G32Weight {
    const uint8_t* w_i4 = nullptr; // [N, K/2] packed biased-8 symmetric INT4 (planar 4+4 per uint32)
    const void*    s_i4 = nullptr; // __half [N, K/32] group-32 scales
    int N = 0;
    int K = 0;
    bool valid() const noexcept { return w_i4 != nullptr && s_i4 != nullptr && N > 0 && K > 0; }
};

struct CertI8LmHead {
    const int8_t* w_i8   = nullptr; // [vocab_loc, 3072] signed INT8
    const void*   s_i8   = nullptr; // __half [vocab_loc, 96] group-32 scales
    const void*   err_l2 = nullptr; // __half [vocab_loc, 8] 8-chunk Cauchy-Schwarz ||w-w_hat||_2 (rounded UP)
    const void*   w_l2   = nullptr; // __half [vocab_loc, 8] 8-chunk ||w_hat||_2 (rounded UP)
    int N = 0;
    int K = 0;
    bool valid() const noexcept { return w_i8 != nullptr && s_i8 != nullptr && err_l2 != nullptr && w_l2 != nullptr; }
};

struct IhcWeights {
    const float*    fn      = nullptr; // F32 [8, 4*3072] (or [4, 4*3072] for hc_head)
    const uint16_t* fn_bf16 = nullptr; // Optional exact BF16 shadow (2x less DRAM!)
    const float*    base    = nullptr; // F32 [8] (or [4])
    const float*    scale   = nullptr; // F32 [2] (or [1])
};

struct EngramLayerWeights {
    const uint16_t* head_norms    = nullptr; // BF16 [16, 96]
    const uint16_t* val_w         = nullptr; // BF16 [3072, 1536]
    const uint16_t* val_b         = nullptr; // BF16 [3072]
    const uint16_t* key_w         = nullptr; // BF16 [4, 3072, 1536] stacked!
    const uint16_t* key_b         = nullptr; // BF16 [4, 3072] stacked!
    const uint16_t* norm_key_w    = nullptr; // BF16 [4, 3072] stacked!
    const uint16_t* norm_query_w  = nullptr; // BF16 [4, 3072] stacked!
    const uint16_t* pre_gamma     = nullptr; // BF16 [3072]
    const uint16_t* per_hc_scales = nullptr; // BF16 [4, 3072] stacked!
    MxFp8Weight     val_mx;
    MxFp8Weight     key_mx;
    MxFp8Weight     vk_shard_mx; // K-sharded [5*3072, 1536/TP] for ultra-fast M<=16 decode!
};

struct IndexerWeights {
    const uint16_t* q_proj_w       = nullptr; // BF16 [16*128=2048, 1024]
    const uint16_t* head_w_proj_w  = nullptr; // BF16 [16, 3072]
    const uint16_t* tok_k_proj_w   = nullptr; // BF16 [128, 3072]
    const uint16_t* tok_k_norm_w   = nullptr; // BF16 [128]
    const float*    key_val_w      = nullptr; // F32 [128, 128]
    const float*    key_gate_w     = nullptr; // F32 [128, 128]
    const float*    key_norm_w     = nullptr; // F32 [128]
    const float*    intra_ape      = nullptr; // F32 [4, 128]
    MxFp8Weight     q_proj_mx;
    MxFp8Weight     tok_k_mx;
};

struct AttnWeights {
    bool is_dsa     = false;
    int  heads_loc  = 0; // H / TP

    // Fused input projection sharing `normed [M, 3072]`:
    // rows [0 .. 1024)                    = q_a_proj        [1024, 3072]
    // rows [1024 .. 1600)                 = kv_a_proj       [576,  3072]
    // rows [1600 .. 1600 + H_loc*256)     = linear_gate_loc [H_loc*256, 3072]
    const uint16_t* qkvl_w         = nullptr; // BF16 [1600 + H_loc*256, 3072]
    const uint16_t* q_a_norm_w     = nullptr; // BF16 [1024]
    const uint16_t* q_b_w          = nullptr; // BF16 [H_loc*256, 1024]
    const uint16_t* kv_a_norm_w    = nullptr; // BF16 [512]
    const uint16_t* w_uk           = nullptr; // BF16 [H_loc, 512, 192]
    const uint16_t* w_uv           = nullptr; // BF16 [H_loc, 256, 512]
    const uint16_t* sinks          = nullptr; // BF16 [H_loc]
    const uint16_t* o_proj_w       = nullptr; // BF16 [3072, H_loc*256]
    const uint16_t* post_proj_norm = nullptr; // BF16 [3072]

    MxFp8Weight     qkvl_mx;
    MxFp8Weight     q_b_mx;
    MxFp8Weight     w_uk_mx;
    MxFp8Weight     w_uv_mx;
    MxFp8Weight     o_proj_mx;

    // Wave 6C DP-Prefill full-head weights (gathered once at startup over RoCEv2!)
    int             heads_full     = 0;
    MxFp8Weight     qkvl_full_mx;      // [1600 + H_full*256, 3072]
    MxFp8Weight     q_b_full_mx;       // [H_full*256, 1024]
    MxFp8Weight     o_proj_full_mx;    // [3072, H_full*256]
    MxFp8Weight     w_uk_t_full_mx;    // SWA unabsorbed [H_full*192, 512] (K_nope = c_kv @ W_uk_T^T!)
    MxFp8Weight     w_uv_full_mx;      // SWA unabsorbed [H_full*256, 512] (V = c_kv @ W_uv^T!)
    const uint16_t* w_uk_full      = nullptr; // BF16 [H_full, 512, 192] (DSA + fallback)
    const uint16_t* w_uv_full      = nullptr; // BF16 [H_full, 256, 512] (DSA + fallback)
    const uint16_t* sinks_full     = nullptr; // BF16 [H_full]

    IndexerWeights  indexer;
};

struct DenseMlpWeights {
    int inter_loc = 0;                       // 13824 / TP
    const uint16_t* gu_w          = nullptr; // BF16 [2*inter_loc, 3072] (gate then up)
    const uint16_t* dn_w          = nullptr; // BF16 [3072, inter_loc]
    const uint16_t* post_fc2_norm = nullptr; // BF16 [3072]
    MxFp8Weight     gu_mx;
    MxFp8Weight     dn_mx;
    // Wave 6C DP-Prefill full-width L0 dense weights
    int             inter_full    = 0;
    MxFp8Weight     gu_full_mx;
    MxFp8Weight     dn_full_mx;
};

enum class ExpertScheme : int { Nvfp4 = 0, Jangt = 1, Jangh = 2 };

// One JANGHT expert projection on this rank (E = 512 experts stacked; see hy41_janght.h)
struct ExpertProjWeights {
    ExpertScheme scheme = ExpertScheme::Nvfp4;
    int E = 0, N = 0, K = 0;                // experts, rows, columns on this rank
    // JANGT
    int bits_x2 = 0;                        // 2, 3, 4, 5, 6
    int W = 0;                              // u32 words per row
    int n_out = 0;                          // outlier columns per expert
    const uint32_t* jt_packed = nullptr;    // [E, N, W]
    const float*    jt_scale  = nullptr;    // [E, N]
    const float*    jt_su     = nullptr;    // [K]
    const int32_t*  jt_ocol   = nullptr;    // optional [E, O]
    const void*     jt_wout   = nullptr;    // F16 [E, N, O]
    const float*    jt_cs     = nullptr;    // optional [E, K]
    // JANGH (down only)
    int jh_bits = 0;                        // 2, 3, 4
    const uint32_t* tq2_packed = nullptr;   // [E, N, K*bits/32]
    const void*     tq2_scales = nullptr;   // F16 [E, N]
};

struct LatentMoeWeights {
    int inter_loc = 0;                       // 1536 / TP (768 on TP=2, 384 on TP=4)
    const uint16_t* router_w      = nullptr; // BF16 [512, 3072]
    const float*    router_bias   = nullptr; // F32  [512]
    const uint16_t* lat_dn_w      = nullptr; // BF16 [1536, 3072]
    const uint16_t* lat_up_w      = nullptr; // BF16 [3072, 1536]
    const uint16_t* sh_gu_w       = nullptr; // BF16 [2*inter_loc, 3072]
    const uint16_t* sh_dn_w       = nullptr; // BF16 [3072, inter_loc]
    const uint16_t* combine_norm  = nullptr; // BF16 [3072]

    MxFp8Weight     router_mx;
    MxFp8Weight     lat_dn_mx;
    MxFp8Weight     lat_up_mx;
    MxFp8Weight     sh_gu_mx;
    MxFp8Weight     sh_dn_mx;
    // Wave 6C DP-Prefill full-width shared expert weights
    int             inter_full    = 0;
    MxFp8Weight     sh_gu_full_mx;
    MxFp8Weight     sh_dn_full_mx;

    // NVFP4 Routed Experts (E=512, inter_loc = 1536/TP, latent = 1536):
    // Gate+Up fused per expert: [512, 2*inter_loc, 768] U8 + [512, 2*inter_loc, 96] FP8
    const uint8_t*  exp_gu_w      = nullptr;
    const uint8_t*  exp_gu_s      = nullptr;
    const float*    exp_g_s2      = nullptr; // F32 [512] = 1.0f / gate.weight_global_scale
    const float*    exp_u_s2      = nullptr; // F32 [512] = 1.0f / up.weight_global_scale
    const float*    exp_gu_in_gs  = nullptr; // F32 [512] = gate.input_global_scale

    // Down per expert: [512, 1536, inter_loc/2] U8 + [512, 1536, inter_loc/16] FP8
    const uint8_t*  exp_dn_w      = nullptr;
    const uint8_t*  exp_dn_s      = nullptr;
    const float*    exp_dn_s2     = nullptr; // F32 [512] = 1.0f / down.weight_global_scale
    const float*    exp_dn_in_gs  = nullptr; // F32 [512] = down.input_global_scale

    // JANGHT routed experts: set instead of the exp_* tensors above when is_janght
    bool is_janght = false;
    ExpertProjWeights jt_gate, jt_up, jt_down;
};

struct LayerWeights {
    bool is_moe     = false;
    bool has_engram = false;

    IhcWeights         hc_attn;
    IhcWeights         hc_mlp;
    const uint16_t*    input_norm     = nullptr; // BF16 [3072]
    const uint16_t*    post_attn_norm = nullptr; // BF16 [3072]

    EngramLayerWeights engram;
    AttnWeights        attn;
    DenseMlpWeights    dense;
    LatentMoeWeights   moe;
};

struct DflyLayerWeights {
    int heads_loc = 0; // 32 / TP
    int inter_loc = 0; // 9216 / TP
    const uint16_t* input_norm     = nullptr; // BF16 [3072]
    const uint16_t* post_attn_norm = nullptr; // BF16 [3072]
    const uint16_t* qkvl_w         = nullptr; // BF16 [1600 + heads_loc*256, 3072]
    const uint16_t* q_a_norm_w     = nullptr; // BF16 [1024]
    const uint16_t* q_b_w          = nullptr; // BF16 [heads_loc*256, 1024]
    const uint16_t* kv_a_norm_w    = nullptr; // BF16 [512]
    const uint16_t* w_uk           = nullptr; // BF16 [heads_loc, 512, 192]
    const uint16_t* w_uv           = nullptr; // BF16 [heads_loc, 256, 512]
    const uint16_t* sinks          = nullptr; // BF16 [heads_loc]
    const uint16_t* o_proj_w       = nullptr; // BF16 [3072, heads_loc*256]
    const uint16_t* post_proj_norm = nullptr; // BF16 [3072]
    const uint16_t* mlp_gu_w       = nullptr; // BF16 [2*inter_loc, 3072]
    const uint16_t* mlp_dn_w       = nullptr; // BF16 [3072, inter_loc]
    // Wave 6B INT4-g32 + MXFP8 drafter shadows (3.56x less DRAM -> ~1.2ms draft, 0-ULP target verified!)
    Int4G32Weight   qkvl_i4;
    Int4G32Weight   q_b_i4;
    MxFp8Weight     w_uk_mx;
    MxFp8Weight     w_uv_mx;
    Int4G32Weight   o_proj_i4;
    Int4G32Weight   mlp_gu_i4;
    Int4G32Weight   mlp_dn_i4;
};

struct DflyWeights {
    bool present = false;
    // mtp_fusion (fuse012)
    const uint16_t* enorm      = nullptr; // BF16 [3072]
    const uint16_t* hnorm      = nullptr; // BF16 [3072]
    const uint16_t* eh_proj_w  = nullptr; // BF16 [3072, 6144]
    Int4G32Weight   eh_proj_i4;
    const uint16_t* gate       = nullptr; // BF16 [3072]
    const uint16_t* gate1      = nullptr; // BF16 [3072]
    const uint16_t* gate2      = nullptr; // BF16 [3072]
    // 5 dense MLA layers
    std::array<DflyLayerWeights, kDflyNumLayers> layers;
    const uint16_t* final_norm = nullptr; // BF16 [3072]
    Int4G32Weight   lm_head_i4;           // Dedicated INT4-g32 draft LM head [vocab_loc, 3072] (52 MB on TP=4!)
    // logit_correction (DFly2.1)
    const uint16_t* lc_hidden_norm = nullptr; // BF16 [3072]
    const uint16_t* lc_embed_norm  = nullptr; // BF16 [3072]
    const uint16_t* lc_gu_w        = nullptr; // BF16 [2*3072, 6144] (replicated; 75 MB -> fast!)
    const uint16_t* lc_dn_w        = nullptr; // BF16 [128, 3072]
    const uint16_t* lc_out_w       = nullptr; // BF16 [vocab_loc, 128] vocab-sharded!
    const uint16_t* lc_slot_scale  = nullptr; // BF16 [7]
    // Wave 6B Split & TP-Sharded INT4-g32 Logit Correction (23x less DRAM on lc_gu!)
    int             lc_inter_loc   = 0;       // 3072 / TP
    Int4G32Weight   lc_gu_h_i4;               // [2*lc_inter_loc, 3072] precomputed ONCE for all W slots!
    Int4G32Weight   lc_gu_e_i4;               // [2*lc_inter_loc, 3072] 2.65 MB per step on TP=4!
    Int4G32Weight   lc_dn_i4;                 // [128, lc_inter_loc]    0.06 MB per step!
    Int4G32Weight   lc_out_i4;                // [vocab_loc, 128]       2.17 MB per step!
    MxFp8Weight     lc_out_mx;                // [vocab_loc, 128]       4.0 MB MXFP8 (exact BF16 draft acceptance!)
    // confidence_head
    const uint16_t* conf_w         = nullptr; // BF16 [1, 3200]
    const uint16_t* conf_b         = nullptr; // BF16 [1]
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    // Fast O_DIRECT parallel loader for `rank{r}.hy41` pack into single GPU allocation.
    bool load(const std::string& pack_path, int expected_rank, int expected_world, std::string* err = nullptr);
    // Build GPU-resident Block-32 MXFP8 linear weights + 100% 0-ULP Certified INT8-g32 LM head + BF16 iHC shadows (~0.04s)
    bool build_runtime_shadows(bool enable_mxfp8, bool enable_cert_head, std::string* err = nullptr);
    // Wave 6C: Gather full-head Attention + full L0 Dense + full Shared Expert MXFP8 weights (~5.9 GiB in ~0.16s) for DP-Prefill!
    bool build_dp_prefill_weights(comm::DirectComm& comm, std::string* err = nullptr);
    bool has_dp_weights() const noexcept { return d_dp_arena_ != nullptr; }
    void destroy();

    int tp_rank()  const noexcept { return tp_rank_; }
    int tp_world() const noexcept { return tp_world_; }
    int vocab_loc() const noexcept { return vocab_loc_; }
    int vocab_off() const noexcept { return vocab_off_; }
    size_t gpu_bytes() const noexcept { return arena_bytes_ + shadow_bytes_ + dp_bytes_; }
    double load_seconds() const noexcept { return load_secs_; }
    int janght_layers() const noexcept { return janght_layers_; }

    // Global trunk
    const uint16_t* embed_tokens = nullptr; // BF16 [120832, 3072]
    const uint16_t* lm_head_w    = nullptr; // BF16 [vocab_loc, 3072] (vocab-sharded!)
    CertI8LmHead    cert_lm_head;           // Optional 100% 0-ULP Certified INT8-g32 LM Head shadow
    const uint16_t* final_norm_w = nullptr; // BF16 [3072]
    IhcWeights      hc_head;

    std::array<LayerWeights, kNumLayers> layers;
    DflyWeights dfly;

    // CPU-side Engram metadata loaded from pack
    std::vector<int32_t> engram_lookup_table;
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers> engram_head_primes{};

private:
    void*  d_arena_      = nullptr;
    size_t arena_bytes_  = 0;
    void*  d_shadow_     = nullptr;
    size_t shadow_bytes_ = 0;
    void*  d_dp_arena_   = nullptr;
    size_t dp_bytes_     = 0;
    int    tp_rank_      = 0;
    int    tp_world_     = 1;
    int    vocab_loc_    = kVocab;
    int    vocab_off_    = 0;
    double load_secs_    = 0.0;
    int    janght_layers_ = 0;
};

} // namespace hy41
