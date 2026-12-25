#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace ds41j {

// ============================================================================
// .ds41j 4 KiB O_DIRECT-aligned binary rank pack format (TP in {1, 2, 4})
// ============================================================================

inline constexpr char     kPackMagic[8]   = {'D','S','4','1','J','H','T','1'};
inline constexpr uint32_t kPackVersion    = 1u;
inline constexpr uint64_t kPackPageAlign  = 4096ULL;
inline constexpr uint64_t kPackTensorAlign = 256ULL;

enum class TensorDType : uint32_t {
    F32     = 0,
    BF16    = 1,
    F16     = 2,
    U8      = 3,   // FP8 E4M3 or UE8M0
    I32     = 4,
    U32     = 5,
    I64     = 6,
};

enum class ExpertScheme : uint8_t {
    None   = 0,
    Jangt  = 1,    // JANGT v1 trellis + H128
    Jangh  = 2,    // JANGH v2 OddCubicV2 + H32
    Mxfp4  = 3,    // Native OCP MXFP4 (E2M1 x2 + 1x32 UE8M0)
};

// PackHeader::pad0 flag bits (backward-compatible: 0 on all existing JANGHT packs)
inline constexpr uint32_t kPackFlagBalancedInter = 1u << 0; // I_rank = 2304 / world_size (576 on TP=4!)

enum class PackSection : uint32_t {
    EmbedHead   = 0,
    DenseAttn   = 1,
    SharedFfn   = 2,
    MoeExperts  = 3,
    MhcNorms    = 4,
    DsparkMtp   = 5,
    VisionVit   = 6,
    EngramProj  = 7,
    EngramMeta  = 8,
};

struct PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;      // 1 or 2
    uint32_t num_entries;
    uint32_t embed_bits;      // 6 or 8
    uint32_t head_bits;       // 6 or 8
    uint32_t has_dspark;      // 0 or 1
    uint32_t has_vision;      // 0 or 1
    uint32_t dspark_noise_id;
    uint32_t pad0;
    uint64_t toc_offset;      // byte offset to PackEntry[num_entries]
    uint64_t data_offset;     // 4096-aligned start of raw tensor payload
    uint64_t data_bytes;      // total payload bytes (multiple of 4096)
    uint64_t total_file_bytes;
    uint8_t  model_hash[32];  // SHA-256 of index + config identity
    uint8_t  reserved[32];
};
static_assert(sizeof(PackHeader) == 144, "PackHeader layout mismatch");

struct PackEntry {
    char     name[128];       // canonical tensor name
    uint32_t dtype;           // TensorDType
    uint32_t section;         // PackSection
    uint32_t ndim;
    uint32_t flags;           // bit 0: pre-swizzled 128x4 MXFP8 scales; bit 1: JANGT TP2 halo
    uint64_t shape[4];
    uint64_t offset;          // offset relative to data_offset (256-aligned)
    uint64_t nbytes;          // exact byte length
};
static_assert(sizeof(PackEntry) == 192, "PackEntry layout mismatch");

// Loaded resident rank weights residing in single 256B-aligned cudaMalloc slab
struct MxFp8Linear {
    const uint8_t* weight = nullptr;        // [N, K] FP8 E4M3 (raw bytes)
    const uint8_t* scales_raw = nullptr;    // [N, K/32] row-major UE8M0 (for GEMV decode)
    const uint8_t* scales_swz = nullptr;    // [N_pad, K/32_pad] 128x4 swizzled UE8M0 (for cuBLASLt MXFP8 prefill)
    int N = 0;
    int K = 0;
    // Optional DGX Spark UMA (273 GB/s LPDDR5X) INT4-g32 decode shadow (nullptr / 0 B on RTX PRO!)
    const uint32_t* w_i4 = nullptr;         // [N, K/8] biased-unsigned 4-bit nibbles
    const void*     s_i4 = nullptr;         // [N, K/32] uint8_t relative group-32 scales (0..255)
    const float*    r_i4 = nullptr;         // [N] FP32 per-row scale multiplier (applied once at epilogue!)
    // Optional DGX Spark UMA Blackwell 345-TFLOPS NVFP4 (VEC16_UE4M3) prefill shadow (nullptr / 0 B on RTX PRO!)
    const uint8_t*  w_nvfp4 = nullptr;      // [N, K/2] packed E2M1 nibbles (lo=even k, hi=odd k)
    const uint8_t*  s_nvfp4 = nullptr;      // [N_pad, K/16_pad] 128x4 swizzled E4M3 scales
    float           nvfp4_gscale = 0.0f;    // Global FP32 scale factor for cuBLASLt NVFP4
    bool valid() const noexcept { return weight != nullptr && scales_raw != nullptr && N > 0 && K > 0; }
};

struct AffineLinear {
    const uint32_t* weight = nullptr;       // [N, K*bits/32] (when bits in {6, 8})
    const void*     scales = nullptr;       // BF16 [N, K/64]
    const void*     biases = nullptr;       // BF16 [N, K/64]
    const void*     bf16_weight = nullptr;  // BF16 [N, K] (when bits == 16, native unquantized checkpoint)
    const void*     add_bias = nullptr;     // optional BF16 [N] (vision/aligner)
    int N = 0;
    int K = 0;
    int bits = 0;                           // 6, 8, or 16 (native BF16)
    int group_size = 64;
    // Optional DGX Spark UMA INT4-g32 DSpark proposal LM head shadow (nullptr on RTX PRO!)
    const uint32_t* w_i4 = nullptr;         // [N, K/8]
    const void*     s_i4 = nullptr;         // [N, K/32] FP16 group-32 scales (tight Cauchy-Schwarz bounds!)
    const void*     row_err_l2 = nullptr;   // optional [N, 8] FP16 (8-chunk Cauchy-Schwarz err norms, rounded UP!)
    const void*     row_w_l2   = nullptr;   // optional [N, 8] FP16 (8-chunk Cauchy-Schwarz w_hat norms, rounded UP!)
    // Optional DGX Spark UMA Certified INT8-g32 Target LM head shadow for BF16 head (bits == 16; 18x tighter bounds -> ~0.68 ms!)
    const int8_t*   w_i8          = nullptr; // [N/8, K/64, 32, 16] pre-swizzled even/odd signed INT8
    const void*     s_i8          = nullptr; // [N/8, K/64, 16] FP16 group-32 scales (pre-swizzled for m16n8k32)
    const void*     row_err_l2_i8 = nullptr; // [N, 8] FP16 (8-chunk Cauchy-Schwarz err norms, rounded UP!)
    const void*     row_w_l2_i8   = nullptr; // [N, 8] FP16 (8-chunk Cauchy-Schwarz w_hat norms, rounded UP!)
    bool valid() const noexcept {
        if (bits == 16) return bf16_weight != nullptr && N > 0 && K > 0;
        return weight != nullptr && scales != nullptr && biases != nullptr;
    }
};

struct ExpertProjWeights {
    ExpertScheme scheme = ExpertScheme::None;
    int E = 0;
    int N = 0;
    int K = 0;
    // JANGT fields
    int bits_x2 = 0;                        // 2, 3, 4, 5, 6
    int W = 0;                              // u32 words per row (stored in rank)
    int n_out = 0;                          // outlier slots O
    const uint32_t* jt_packed = nullptr;    // [E, N, W]
    const float*    jt_scale  = nullptr;    // [E, N]
    const float*    jt_su     = nullptr;    // [K]
    const int32_t*  jt_ocol   = nullptr;    // [E, O]
    const void*     jt_wout   = nullptr;    // F16 [E, N, O]
    const float*    jt_cs     = nullptr;    // optional [E, K]
    // JANGH fields
    int jh_bits = 0;                        // 2, 3, 4
    const uint32_t* tq2_packed = nullptr;   // [E, N, K*bits/32]
    const void*     tq2_scales = nullptr;   // F16 [E, N]
    // Native MXFP4 (OCP E2M1 x2 + 1x32 UE8M0) fields
    const uint8_t*  mxfp4_weight = nullptr; // [E, N, K/2] packed e2m1x2 (lo nibble = even k, hi nibble = odd k)
    const uint8_t*  mxfp4_scales = nullptr; // [E, N, K/32] row-major UE8M0 scales
    bool is_host_mapped = false;            // true if packed weights live in pinned zero-copy HostMapped RAM
};

struct HcWeights {
    const float*  fn       = nullptr;       // [24, 20480] F32
    const void*   fn_bf16  = nullptr;       // Optional prefill BF16 [24, 20480] shadow (exact __floats2bfloat162_rn of fn, 0-ULP!)
    const int8_t* fn_i8    = nullptr;       // Optional Spark UMA per-row INT8 [24, 20480] decode shadow
    const float*  fn_i8_sc = nullptr;       // [24] F32 per-row scales
    const float*  scale    = nullptr;       // [3] F32
    const float*  base     = nullptr;       // [24] F32
};

struct LayerWeights {
    // Attention (TP-sharded: wq_b [N_q/TP, 1280], wo_a [8/TP, 1024, 4096], wo_b [5120, 8192/TP])
    MxFp8Linear wq_a;                       // [1280, 5120] rep
    MxFp8Linear wq_b;                       // [32768/TP, 1280]
    MxFp8Linear wkv;                        // [512, 5120] rep
    MxFp8Linear wo_a;                       // [8192/TP, 4096] (8/TP groups of [1024, 4096])
    MxFp8Linear wo_b;                       // [5120, 8192/TP]
    const void* q_norm  = nullptr;          // BF16 [1280]
    const void* kv_norm = nullptr;          // BF16 [512]
    const float* attn_sink = nullptr;       // F32 [64/TP]
    const void* attn_norm = nullptr;        // BF16 [5120]
    const void* ffn_norm  = nullptr;        // BF16 [5120]

    // mHC
    HcWeights hc_attn;
    HcWeights hc_ffn;

    // CSA2 Compressor (only on kv_source layers 2, 8, 14, 20)
    const void* comp_norm  = nullptr;       // BF16 [512]
    const void* comp_wkv   = nullptr;       // BF16 [512, 5120]
    const void* comp_wgate = nullptr;       // BF16 [512, 5120] (only ratio==2 layers 2,8,14)

    // CSA2 Indexer (only on index_source layers 2,8,14,20,24,28,32,36)
    MxFp8Linear idx_wq_b;                   // [4096, 1280] rep
    const void* idx_weights_proj = nullptr; // BF16 [32, 5120]
    const void* idx_wk           = nullptr; // BF16 [128, 512] (only kv_source layers)
    const void* idx_k_norm       = nullptr; // BF16 [128]      (only kv_source layers)

    // Engram small projections (only on layers 1, 14)
    MxFp8Linear engram_wkv;                 // [25600, 6144]
    const void* engram_q_weight = nullptr;  // BF16 [4, 5120]
    const void* engram_k_weight = nullptr;  // BF16 [4, 5120]

    // Router & Shared Expert
    const void*   gate_weight  = nullptr;   // BF16 [384, 5120]
    const int8_t* gate_w_i8    = nullptr;   // Optional Spark UMA INT8 [384, 5120] TC shadow
    const float*  gate_s_i8    = nullptr;   // [384] F32 per-row scales
    const float*  gate_bias    = nullptr;   // F32 [384]
    const float*  gate_bias_first = nullptr; // F32 [384] untouched bias for position 0 (DS41J_GREETING_GUARD, guarded layers only)
    const float* gate_bias_vl = nullptr;    // F32 [384]
    MxFp8Linear shared_w1;                  // [2304/TP, 5120]
    MxFp8Linear shared_w3;                  // [2304/TP, 5120]
    MxFp8Linear shared_w2;                  // [5120, 2304/TP]

    // Routed Experts (384 experts, I/TP = 2304 or 1152)
    ExpertProjWeights exp_gate;
    ExpertProjWeights exp_up;
    ExpertProjWeights exp_down;
};

struct DsparkLayerWeights {
    MxFp8Linear wq_a, wq_b, wkv, wo_a, wo_b;
    const void*  q_norm = nullptr;
    const void*  kv_norm = nullptr;
    const float* attn_sink = nullptr;
    const void*  attn_norm = nullptr;
    const void*  ffn_norm = nullptr;
    HcWeights hc_attn, hc_ffn;
    const void*   gate_weight = nullptr;    // BF16 [128, 5120]
    const int8_t* gate_w_i8   = nullptr;    // Optional Spark UMA INT8 [128, 5120] TC shadow
    const float*  gate_s_i8   = nullptr;    // [128] F32 per-row scales
    const float*  gate_bias   = nullptr;    // F32 [128]
    const float* gate_bias_vl = nullptr;    // F32 [128]
    MxFp8Linear shared_w1, shared_w3, shared_w2;
    ExpertProjWeights exp_gate, exp_up, exp_down;
};

struct DsparkWeights {
    bool valid = false;
    int noise_token_id = 128805;
    MxFp8Linear main_proj;                  // [5120, 15360]
    const void* main_norm = nullptr;        // BF16 [5120]
    const void* final_norm = nullptr;       // BF16 [5120]
    const void* markov_embed = nullptr;     // BF16 [V/TP, 256]
    const void* markov_head  = nullptr;     // BF16 [V/TP, 256]
    const void* conf_proj    = nullptr;     // BF16 [1, 5376]
    DsparkLayerWeights layers[3];
};

struct VisionBlockWeights {
    const void* norm1 = nullptr;            // BF16 [1024]
    const void* norm2 = nullptr;            // BF16 [1024]
    AffineLinear wqkv;                      // [3072, 1024] affine6 + bias
    AffineLinear wo;                        // [1024, 1024] affine6 + bias
    AffineLinear w1;                        // [5632, 1024] affine6
    AffineLinear w2;                        // [1024, 2816] affine6
};

struct VisionWeights {
    bool valid = false;
    const void* patch_w    = nullptr;       // BF16 [1024, 588]
    const void* patch_bias = nullptr;       // BF16 [1024]
    const void* norm       = nullptr;       // BF16 [1024]
    VisionBlockWeights blocks[32];
    AffineLinear aligner_w1;                // [5120, 9216] affine6 + bias
    AffineLinear aligner_w2;                // [5120, 5120] affine6 + bias
    const void* image_start   = nullptr;    // BF16 [5120]
    const void* image_newline = nullptr;    // BF16 [5120]
    const void* image_end     = nullptr;    // BF16 [5120]
};

struct EngramHashMeta {
    bool valid = false;
    int64_t pad_id = 0;
    int64_t multipliers[2][4]{};
    int64_t primes[2][24]{};
    int64_t offsets[2][24]{};
    std::vector<int32_t> token_map;         // [129280]
};

struct LoadedRankWeights {
    int rank = 0;
    int world_size = 1;
    int device_id = 0;
    int i_start = 0;                        // Rank's intermediate dim offset (0 / 1152 / {0,640,1280,1792})
    int i_rank = 2304;                      // Rank's intermediate dim length (2304 / 1152 / {640,640,512,512})
    uint8_t* d_slab = nullptr;              // Primary GPU weight slab (GDDR7 on RTX PRO / L2-cached UMA on Spark)
    size_t   d_slab_bytes = 0;
    uint8_t* h_slab = nullptr;              // Optional zero-copy pinned HostMapped overflow slab (PCIe Gen5 ~54 GB/s)
    size_t   h_slab_bytes = 0;
    uint8_t* d_swz_scales = nullptr;        // Pre-swizzled 128x4 Blackwell MXFP8 scales slab
    size_t   d_swz_bytes = 0;
    uint8_t* d_int4_slab = nullptr;         // Optional Spark UMA INT4/INT8 decode shadow slab (nullptr on RTX PRO)
    size_t   d_int4_bytes = 0;
    float*   d_guard_bias = nullptr;        // Router biases of DS41J_GREETING_GUARD (nullptr when off)
    uint8_t* d_nvfp4_slab = nullptr;        // Optional Spark UMA NVFP4 prefill dense shadow slab (nullptr on RTX PRO)
    size_t   d_nvfp4_bytes = 0;
    bool     is_uma = false;                // true on unified-memory GPUs (DGX Spark GB10)
    int      offloaded_moe_layers = 0;

    AffineLinear embed;                     // [V/TP, 5120]
    AffineLinear head;                      // [V/TP, 5120]
    const void*  final_norm = nullptr;      // BF16 [5120]

    LayerWeights  layers[40];
    DsparkWeights dspark;
    VisionWeights vision;
    EngramHashMeta engram_meta;

    uint8_t model_hash[32]{};
    double  load_seconds = 0.0;

    LoadedRankWeights() = default;
    ~LoadedRankWeights();
    LoadedRankWeights(const LoadedRankWeights&) = delete;
    LoadedRankWeights& operator=(const LoadedRankWeights&) = delete;

    bool load_from_pack(const std::string& pack_path, bool load_vision, std::string* err = nullptr,
                        int dev_id = 0, size_t vram_reserve_bytes = 0);
    void destroy();
};

} // namespace ds41j
