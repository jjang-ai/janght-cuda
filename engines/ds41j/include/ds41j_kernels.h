#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace ds41j::comm { class DirectComm; struct RsFp8DirectSlot; }

namespace ds41j::kernels {

#ifdef __CUDACC__
// Zero-stack exact FP64 Cody-Waite + degree-13/12 minimax sincos (0-ULP FP32 exact across |x| <= 1M,
// avoids __internal_trig_reduction_slowpathd 40B stack frame & local spills on Blackwell sm_120a/121a).
__device__ __forceinline__ void sincos_exact_nostack(double x, double* __restrict__ s_out, double* __restrict__ c_out) {
    constexpr double kInvPio2 =  0x1.45f306dc9c883p-1;
    constexpr double kPio2Hi  =  0x1.921fb54400000p+0;
    constexpr double kPio2Mid =  0x1.0b4611a600000p-34;
    constexpr double kPio2Lo  =  0x1.3198a2e037073p-69;
    const double kd = rint(x * kInvPio2);
    double r = fma(-kd, kPio2Hi, x);
    r = fma(-kd, kPio2Mid, r);
    r = fma(-kd, kPio2Lo, r);
    const double r2 = r * r;
    const double sp = fma(
        r * r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, 1.0 / 6227020800.0, -1.0 / 39916800.0), 1.0 / 362880.0), -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0),
        r);
    const double cp = fma(
        r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, 1.0 / 479001600.0, -1.0 / 3628800.0), 1.0 / 40320.0), -1.0 / 720.0), 1.0 / 24.0), -0.5),
        1.0);
    const int q = static_cast<int>(kd) & 3;
    const double sv = (q & 1) ? cp : sp;
    const double cv = (q & 1) ? sp : cp;
    *s_out = (q & 2) ? -sv : sv;
    *c_out = ((q == 1) || (q == 2)) ? -cv : cv;
}
#endif

// Thread-local exact-batch flag: when active (forward_batch_meta / DSpark draft_block_batch),
// M in [1..kMaxVerifyRows] uses 16-row-tiled exact 0-ULP kernels (100% B=1 == B=2..16 bit-exact!)
// while prefill (forward_chunk) retains its fast M > 16 cuBLASLt/FP8 TC path!
bool exact_batch_mode() noexcept;
void set_exact_batch_mode(bool on) noexcept;
struct ExactBatchGuard {
    bool prev;
    explicit ExactBatchGuard(bool on) noexcept : prev(exact_batch_mode()) { set_exact_batch_mode(on); }
    ~ExactBatchGuard() noexcept { set_exact_batch_mode(prev); }
};

// ============================================================================
// 1. Blackwell MXFP8 Dense Linear (cuBLASLt VEC32_UE8M0 prefill + LDG.256 verify)
// ============================================================================
struct MxFp8Workspace {
    cublasLtHandle_t lt_handle = nullptr;
    void*    d_cublas_ws = nullptr;
    size_t   cublas_ws_bytes = 64ULL * 1024ULL * 1024ULL;
    uint8_t* d_x_fp8 = nullptr;             // [max_M, max_K] FP8 E4M3
    uint8_t* d_x_sc_swz = nullptr;          // [max_M_pad, max_K/32_pad] 128x4 swizzled UE8M0
    uint8_t* d_x_sc_lin = nullptr;          // [max_lin_M, max_K/32] linear UE8M0 for M<=max_lin_M MMA TC!
    uint8_t* d_x_nvfp4 = nullptr;           // Optional Spark UMA [max_M, max_K/2] packed E2M1 for cuBLASLt NVFP4 prefill
    uint8_t* d_x_nvfp4_sc = nullptr;        // Optional Spark UMA [max_M_pad, max_K/16_pad] 128x4 swizzled UE4M3 scales
    int8_t*  d_x_i8 = nullptr;              // [32, max_K] Spark UMA INT8-g32 decode scratch (~1 MiB)
    float*   d_x_i8_sc = nullptr;           // [32, max_K/32] F32 group scales
    int32_t* d_x_i8_sum8 = nullptr;         // [32, max_K/32] 8*sum(x_i8) bias correction
    int8_t*  d_x_i8_2 = nullptr;            // [32, 8192] secondary ping-pong buffer for zero-race fused wo_a -> wo_b
    float*   d_x_i8_sc_2 = nullptr;         // [32, 256]
    int32_t* d_x_i8_sum8_2 = nullptr;       // [32, 256]
    bool     last_x_is_i8 = false;
    bool     i8_in_buf2 = false;
    float*   d_splitk = nullptr;            // [16 * max_lin_M * 8192] F32 deterministic Split-K scratch
    float*   d_splitk_b = nullptr;          // [16 * max_lin_M * 4096] F32 second Split-K scratch for fused dual_swiglu
    size_t   splitk_cap_elems = 0;
    size_t   max_M = 0;
    size_t   max_K = 0;
    int      max_lin_M = 16;                // 48 on 2x/4x (single-weight-read BM=32/48!), 16 on tight 1x

    bool init(size_t max_m, size_t max_k, int max_lin_m = 16);
    void destroy();
};

// Swizzle row-major [N, K/32] UE8M0 scales into Blackwell cuBLASLt 128x4 block-scale layout
size_t mxfp8_swizzled_scale_bytes(int N, int K);
void   mxfp8_swizzle_scales_gpu(const uint8_t* d_raw, uint8_t* d_swz, int N, int K, cudaStream_t s);

// Optional DGX Spark UMA Blackwell 345-TFLOPS NVFP4 (VEC16_UE4M3) dense prefill shadow API (0 B on RTX PRO)
size_t mxfp8_nvfp4_w_bytes(int N, int K);
size_t mxfp8_nvfp4_s_bytes(int N, int K);
float  mxfp8_build_nvfp4_shadow_gpu(const uint8_t* w_fp8, const uint8_t* sc_raw,
                                    uint8_t* d_w_nvfp4, uint8_t* d_s_nvfp4, int N, int K, cudaStream_t s);
void   mxfp4_quant_linear_raw(const __nv_bfloat16* x, uint8_t* out_fp4, uint8_t* out_sc_lin,
                              int M, int K, cudaStream_t s);
void   mxfp4_to_nvfp4_128x4_gpu(const uint8_t* in_fp4, const uint8_t* in_sc_ue8m0,
                                uint8_t* out_nvfp4, uint8_t* out_sc_swz,
                                int M, int K, float gscale_x, cudaStream_t s);
bool   pf_mxfp4_k64_active() noexcept;
bool   pf_janght_fp4_active() noexcept;
void   jangt_pf_prep_x_fp4(const __nv_bfloat16* x, const float* su,
                           uint8_t* out_fp4, uint8_t* out_sc,
                           int M, int K, cudaStream_t s);

// Optional DGX Spark UMA (273 GB/s LPDDR5X) INT4/INT8 Decode Shadow API (0 B / untouched on RTX PRO)
bool   spark_i4_decode_active(int M) noexcept;
size_t mxfp8_int4_shadow_w_bytes(int N, int K);
size_t mxfp8_int4_shadow_s_bytes(int N, int K);
size_t mxfp8_int4_shadow_r_bytes(int N);
size_t affine_head_int4_shadow_s_bytes(int N, int K);
size_t affine_head_int8_shadow_w_bytes(int N, int K);
size_t affine_head_int8_shadow_s_bytes(int N, int K);
void   mxfp8_build_int4_shadow_gpu(const uint8_t* w_fp8, const uint8_t* sc_raw,
                                   uint32_t* d_w_i4, void* d_s_i4, float* d_r_i4, int N, int K, cudaStream_t s);
void   affine_head_build_i4_shadow_gpu(const AffineLinear& head, uint32_t* d_w_i4, void* d_s_i4, cudaStream_t s,
                                       void* d_row_err_l2_8 = nullptr, void* d_row_w_l2_8 = nullptr);
void   affine_head_build_i8_shadow_gpu(const AffineLinear& head, int8_t* d_w_i8, void* d_s_i8, cudaStream_t s,
                                       void* d_row_err_l2_8 = nullptr, void* d_row_w_l2_8 = nullptr);
void   hc_build_i8_shadow_gpu(const float* fn_f32, int8_t* d_fn_i8, float* d_fn_sc, cudaStream_t s);
void   hc_build_bf16_shadow_gpu(const float* fn_f32, void* d_fn_bf16, cudaStream_t s);
void   router_build_i8_shadow_gpu(const void* gate_bf16, int8_t* d_w_i8, float* d_s_i8, int E, int K, cudaStream_t s);
void   spark_mhc_fn_gemv_i8(const __nv_bfloat16* h4, const int8_t* fn_i8, const float* fn_sc,
                            float* out_part, int cur, cudaStream_t s);
void   spark_mhc_fn_gemv_i8_sinkhorn(const __nv_bfloat16* h4, const int8_t* fn_i8, const float* fn_sc,
                                     float* out_part, uint32_t* d_done_cnt,
                                     const float* rsqrt_h, const float* hc_scale, const float* hc_base,
                                     float* out_pre, float* out_post, float* out_comb,
                                     int cur, cudaStream_t s);
bool   spark_router_logits_i8(const __nv_bfloat16* x, const int8_t* gate_w_i8, const float* gate_s_i8,
                              float* d_logits, int M, int E, cudaStream_t s, int* out_sk = nullptr,
                              const float** out_xs = nullptr,
                              const float* gate_bias = nullptr, const float* gate_bias_vl = nullptr,
                              const uint8_t* row_image_mask = nullptr,
                              int32_t* out_ids = nullptr, float* out_wts = nullptr,
                              int topk = 0, float routed_scale = 0.0f,
                              uint32_t* d_done_cnt = nullptr, bool* out_fused_topk = nullptr);
void   affine_head_i4_dp4a(MxFp8Workspace& ws, const AffineLinear& head, const __nv_bfloat16* x,
                           float* out_logits, int M, cudaStream_t s);
bool   affine_lm_head_certified_i4(MxFp8Workspace& ws, const AffineLinear& head, const __nv_bfloat16* x,
                                   float* out_logits, int M, cudaStream_t s,
                                   ds41j::comm::DirectComm* comm = nullptr);
bool   spark_i4_linear(MxFp8Workspace& ws, const __nv_bfloat16* x, const MxFp8Linear& w,
                       __nv_bfloat16* y, int M, cudaStream_t s, bool x_already_quantized = false);
bool   spark_i4_dual_linear(MxFp8Workspace& ws, const __nv_bfloat16* x,
                            const MxFp8Linear& w0, __nv_bfloat16* y0,
                            const MxFp8Linear& w1, __nv_bfloat16* y1,
                            int M, cudaStream_t s, bool x_already_quantized = false);
bool   spark_i4_qkv_fused_decode(MxFp8Workspace& ws, const __nv_bfloat16* x_norm,
                                 const MxFp8Linear& wq_a, const __nv_bfloat16* q_norm_w,
                                 const MxFp8Linear& wq_b, const MxFp8Linear& wkv,
                                 const __nv_bfloat16* kv_norm_w, const double* d_inv_freq,
                                 const int32_t* d_pos, int start_pos,
                                 __nv_bfloat16* d_qr_out, __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_kv_win_out, int M, cudaStream_t s,
                                 bool x_already_quantized, bool skip_kv_qdq);
bool   spark_i4_dual_swiglu(MxFp8Workspace& ws, const __nv_bfloat16* x,
                            const MxFp8Linear& w_gate, const MxFp8Linear& w_up,
                            __nv_bfloat16* y_out, int M, float limit,
                            cudaStream_t s, bool x_already_quantized = false);
bool   spark_i4_grouped_woa(MxFp8Workspace& ws, const __nv_bfloat16* attn_out,
                            const MxFp8Linear& wo_a, __nv_bfloat16* o_mid,
                            int M, int G, cudaStream_t s, bool x_already_quantized = false,
                            bool quant_out_for_next = false);

// Quantize BF16 [M, K] -> FP8 E4M3 + 128x4 swizzled UE8M0 (exact IEEE pow2 ceil(amax/448))
void mxfp8_quantize_act(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swz,
                        int M, int K, cudaStream_t s);

// Unified MXFP8 linear: Y [M, N] BF16 = X [M, K] BF16 * W^T (W in MxFp8Linear).
// Automatically selects:
//  - M <= 16: Blackwell sm_120a/121a cvt.rn.f16x2.e4m3x2 + LDG.128.L1::no_allocate streaming GEMV
//             with dynamic 188-SM occupancy scaling (BN=2/4/8)
//  - M >  16: Blackwell cuBLASLt VEC32_UE8M0 Tensor Core GEMM
void mxfp8_linear(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s,
    bool x_already_quantized = false
);

// Fused dual MXFP8 linear sharing the SAME input X [M, K] (e.g. wq_a [1280,5120] + wkv [512,5120]!)
// Eliminates small-N SM underutilization (448-896 CTAs across 188 SMs!) & cuts 40 launches/step!
void mxfp8_dual_linear(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w0, __nv_bfloat16* y0,
    const MxFp8Linear& w1, __nv_bfloat16* y1,
    int M,
    cudaStream_t s,
    bool x_already_quantized = false
);

// Wave 5A-1: Zero-BF16-roundtrip exact 0-ULP Engram raw packed [M, 6336] (6144B FP8 + 192B UE8M0) -> MXFP8 linear!
void mxfp8_engram_linear(
    MxFp8Workspace& ws,
    const uint8_t* x_packed_fp8,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s
);

// Fused M<=16 QKV Blackwell Megakernel Pipeline (3 launches replacing 11!):
//  1. Single dual Split-K MMA for wq_a + wkv (reads pre-quantized X from mHC epilogue!)
//  2. Single k_qkv_post_norm_rope_quant (reduces wq_a+wkv, RMSNorms both, quantizes d_qr_ -> FP8,
//     applies RoPE + FP8-QDQ to d_kv_win_!)
//  3. Direct ks=1 NW=2 wq_b MMA with fused trailing-64 RoPE epilogue -> d_q_!
void mxfp8_qkv_fused_decode(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x_norm,
    const MxFp8Linear& wq_a,
    const __nv_bfloat16* q_norm_w,
    const MxFp8Linear& wq_b,
    const MxFp8Linear& wkv,
    const __nv_bfloat16* kv_norm_w,
    const double* d_inv_freq,
    const int32_t* d_pos,                   // nullable: if null, uses start_pos + m
    int start_pos,
    __nv_bfloat16* d_qr_out,
    __nv_bfloat16* d_q_out,
    __nv_bfloat16* d_kv_win_out,
    int M,
    cudaStream_t s,
    bool x_already_quantized = false,
    bool skip_kv_qdq = false
);

void mxfp8_quant_linear_raw(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_sc_lin,
    int M, int K,
    cudaStream_t s
);

void mxfp8_swizzle_scales_128x4_gpu(
    const uint8_t* raw,
    uint8_t* swz,
    int N, int K_blk,
    cudaStream_t s
);

// Fused Shared Expert MXFP8 Gate + Up + SwiGLU(limit=10.0) megakernel!
// Reads X [M, K] ONCE, computes silu(min(x@w1^T, limit)) * clamp(x@w3^T, -limit, limit) in registers!
// When `quant_out_for_next` is true (M<=16), emits (ws.d_x_fp8, ws.d_x_sc_lin) directly for shared_w2!
void mxfp8_dual_swiglu(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w_gate,
    const MxFp8Linear& w_up,
    __nv_bfloat16* y_out,
    __nv_bfloat16* scratch_u,               // used only on M > 16 cuBLASLt prefill path
    int M, float limit,
    cudaStream_t s,
    bool x_already_quantized = false,
    bool quant_out_for_next = false,
    const uint8_t* ext_x_fp8 = nullptr      // optional pre-quantized FP8 buffer (avoids D2D copy into ws.d_x_fp8!)
);

// Grouped MXFP8 linear for wo_a: [G, M, 4096] -> [G, M, 1024] (G = 8/TP)
// When `x_already_quantized` is true (M<=16), skips re-quantizing attn_out (emitted by Split-KV merge!).
// When `quant_out_for_next` is true (M<=16), emits (ws.d_x_fp8, ws.d_x_sc_lin) directly for wo_b!
void mxfp8_grouped_woa(
    MxFp8Workspace& ws,
    const __nv_bfloat16* attn_out,          // [M, G * 4096]
    const MxFp8Linear& wo_a,                // [G * 1024, 4096]
    __nv_bfloat16* o_mid,                   // [M, G * 1024]
    int M, int G,
    cudaStream_t s,
    bool x_already_quantized = false,
    bool quant_out_for_next = false
);

// ============================================================================
// 2. Fused Blackwell sm_121a JANGHT MoE Kernels & Megakernels
//    (JANGT jt1/1.5/2/2.5/3 + JANGH jh2/3/4, TP=1 I=2304 & TP=2 I=1152)
// ============================================================================
struct MoeWorkspace {
    int max_M = 0;
    int I_rank = 0;                         // 2304 (TP=1) or 1152 (TP=2)
    int E_max = 384;
    int topk_max = 6;

    // Router outputs
    int32_t* d_topk_ids = nullptr;          // [max_M, 6]
    float*   d_topk_wts = nullptr;          // [max_M, 6]

    // Decode/Verify expert grouping (M <= 48, routes <= 288)
    int32_t* d_grp_exp   = nullptr;         // [dec_routes] (cnt >= 2, or all when host-mapped)
    int32_t* d_grp_cnt   = nullptr;         // [dec_routes]
    int32_t* d_grp_slots = nullptr;         // [dec_routes * 16]
    int32_t* d_grp1_exp  = nullptr;         // [dec_routes] (cnt == 1 fast path!)
    int32_t* d_grp1_slot = nullptr;         // [dec_routes]
    int32_t* d_num_grps  = nullptr;         // [2]: [0]=multi-hit groups, [1]=single-hit experts

    // Rotated activations for decode/verify
    __half2* d_x_rot_h2  = nullptr;         // [max_M, 5120/2] (shared su for gate+up)
    float*   d_x_rot_sc  = nullptr;         // [max_M]
    float*   d_x_rot_sum = nullptr;         // [max_M] (for factored trellis mean!)
    __half2* d_mid_rot_h2 = nullptr;        // [max_M * 6, I_rank/2] (fused SwiGLU + H128/H32 output!)
    float*   d_mid_rot_sc = nullptr;        // [max_M * 6]
    float*   d_mid_rot_sum = nullptr;       // [max_M * 6]
    __nv_bfloat16* d_mid_raw = nullptr;     // [max_M * 6, I_rank] (only needed if down has outliers or prefill)
    __nv_bfloat16* d_down_slot = nullptr;   // [max_M * 6, 5120] (for deterministic ascending-ID combine)

    // Prefill FP8 activation & sorted-route tile staging (M > 16) + Native MXFP4 1x32 UE8M0 scales
    uint8_t* d_pf_x_fp8  = nullptr;         // [max_M, 5120]
    float*   d_pf_x_sc   = nullptr;         // [max_M]
    uint8_t* d_pf_mid_fp8 = nullptr;        // [max_M * 6, I_rank]
    float*   d_pf_mid_sc  = nullptr;        // [max_M * 6]
    uint8_t* d_mxfp4_x_sc   = nullptr;      // [max_M, 5120 / 32] UE8M0
    uint8_t* d_mxfp4_mid_sc = nullptr;      // [max_M * 6, I_rank / 32] UE8M0
    int32_t* d_exp_counts = nullptr;        // [384]
    int32_t* d_exp_offs   = nullptr;        // [385]
    int32_t* d_sorted_slots = nullptr;      // [max_M * 6] (token * topk + k)
    int32_t* d_inv_sorted_pos = nullptr;    // [max_M * 6] (route -> sorted_pos, for contiguous sorted epilogue!)
    int32_t* d_tile_meta  = nullptr;        // [max_tiles * 4] (e, start, count, n_block)
    int32_t* d_num_tiles  = nullptr;        // [1]
    int32_t* d_tile_ctr   = nullptr;        // [4]
    float*   d_pf_xout_g  = nullptr;        // [dec_routes, 4] pre-gathered L2-hot Gate outliers (Spark decode)
    float*   d_pf_xout_u  = nullptr;        // [dec_routes, 4] pre-gathered L2-hot Up outliers (Spark decode)
    float*   d_pf_xout_dn = nullptr;        // [dec_routes, 4] pre-gathered L2-hot Down outliers (Spark decode)

    // Shared expert scratch
    __nv_bfloat16* d_sh_g = nullptr;        // [max_M, I_rank]
    __nv_bfloat16* d_sh_u = nullptr;        // [max_M, I_rank]
    __nv_bfloat16* d_sh_out = nullptr;      // [max_M, 5120]

    // Lazy GDDR7 coalesced uint4 staging buffers for is_host_mapped MoE projections (0 B on 4x!)
    uint32_t* d_stage_a = nullptr;
    uint32_t* d_stage_b = nullptr;
    size_t    stage_cap_bytes = 0;          // per-buffer capacity in bytes
    bool      stage_probed = false;

    bool init(int max_m, int i_rank);
    void destroy();
    void ensure_host_stage(size_t bytes_per_buf);
};

// Exact DeepSeek-V4.1-Flash-1214 router: BF16 gate GEMV/GEMM + sqrtsoftplus + bias/bias_vl + canonical ascending-index top-k + norm * 1.5
void moe_router_1214(
    const __nv_bfloat16* x,                 // [M, 5120]
    const __nv_bfloat16* gate_w,            // [E, 5120]
    const float* gate_bias,                 // [E]
    const float* gate_bias_vl,              // [E] (nullable)
    const uint8_t* row_image_mask,          // [M] (nullable)
    int32_t* out_ids,                       // [M, topk]
    float*   out_wts,                       // [M, topk]
    int M, int E, int topk, float routed_scale,
    cudaStream_t s,
    cublasLtHandle_t lt = nullptr,
    const int8_t* gate_w_i8 = nullptr,
    const float*  gate_s_i8 = nullptr,
    const float*  bias_first = nullptr,      // [E] bias of the row at position 0 (DS41J_GREETING_GUARD; null: gate_bias for all)
    const int32_t* row_pos = nullptr         // [M] row positions; null: bias_first, if given, belongs to row 0
);

// Rotates the expert input on a side stream while the router runs (DS41J_PREP_AHEAD=0: off; shared-sign packs only).
// The next janght_moe_routed_forward on the same workspace and input picks it up; otherwise it rotates as usual.
void janght_moe_prep_ahead(MoeWorkspace& ws, const __nv_bfloat16* x, const ExpertProjWeights& gate,
                           const ExpertProjWeights& up, int M, cudaStream_t main);

// True when the M > 16 prefill below writes Down as MXFP8. Only then does its combine fill rs_h0/rs_h1; BF16 Down leaves them untouched.
bool pf_down_writes_fp8(const ExpertProjWeights& gate, const ExpertProjWeights& down) noexcept;

// Full routed JANGHT MoE forward (auto-dispatches M=1 lean megakernel, M=2..16 grouped TC megakernel,
// or M>16 Blackwell FP8 m16n8k32.e4m3 TC prefill!).
// Adds routed expert output into `y_out [M, 5120]` (or writes if add_to_y == false).
void janght_moe_routed_forward(
    MoeWorkspace& ws,
    const __nv_bfloat16* x,                 // [M, 5120]
    const int32_t* topk_ids,                // [M, topk]
    const float*   topk_wts,                // [M, topk]
    const ExpertProjWeights& gate,          // JANGT [E, I_rank, K=5120]
    const ExpertProjWeights& up,            // JANGT [E, I_rank, K=5120]
    const ExpertProjWeights& down,          // JANGT or JANGH [E, N=5120, K=I_rank]
    __nv_bfloat16* y_out,                   // [M, 5120]
    int M, int topk, float swiglu_limit,
    bool add_to_y,
    cudaStream_t s,
    cudaEvent_t wait_before_combine = nullptr,
    cudaEvent_t half0_done_ev = nullptr,
    const float* row_cap = nullptr,         // [M] own-row expert trim (writing steps on a Spark only); dropped ids become -1
    bool x_mxfp4_prequant = false,          // true when (ws.d_pf_x_fp8, ws.d_mxfp4_x_sc) are already populated!
    const comm::RsFp8DirectSlot* rs_h0 = nullptr, // optional direct-staged MXFP8 RS slot for Half 0!
    const comm::RsFp8DirectSlot* rs_h1 = nullptr  // optional direct-staged MXFP8 RS slot for Half 1!
);

// Standalone fused SwiGLU (limit=10.0) for shared expert: out = silu(min(g, lim)) * clamp(u, -lim, lim)
void swiglu_limit_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out,
                       int M, int I, float limit, cudaStream_t s);

// ============================================================================
// 3. mHC, RMSNorm, YaRN RoPE, CSA2 890B/tok KV Cache, Indexer, FlashAttn
// ============================================================================
void mhc_expand_embed(const __nv_bfloat16* emb, __nv_bfloat16* h4, float* pre_mix, int M, cudaStream_t s);

// Compute mHC (pre, post, comb) from h4 [M, 4, 5120] + hc_fn [24, 20480] + scale [3] + base [24],
// and collapse `x_in = rms_norm(sum_s prev_pre[s] * h4[s], norm_w)`.
void mhc_pre_and_norm(
    const __nv_bfloat16* h4,
    const float* prev_pre,
    const HcWeights& hc,
    const __nv_bfloat16* norm_w,
    float* out_pre,                         // [M, 4]
    float* out_post,                        // [M, 4]
    float* out_comb,                        // [M, 16]
    __nv_bfloat16* out_x,                   // [M, 5120]
    int M,
    cudaStream_t s,
    uint8_t* out_x_fp8 = nullptr,           // optional fused MXFP8 quant (linear for M<=16, or 128x4 swz for prefill!)
    uint8_t* out_x_sc_lin = nullptr,
    cudaStream_t aux_stream = nullptr,      // optional concurrent stream for hc_fn+Sinkhorn overlap!
    cudaEvent_t ev_go = nullptr,
    cudaEvent_t ev_done = nullptr,
    int8_t*  out_x_i8 = nullptr,            // optional fused Spark UMA INT8-g32 quant!
    float*   out_x_i8_sc = nullptr,
    int32_t* out_x_i8_sum8 = nullptr,
    bool out_x_fp8_swz128x4 = false,
    bool out_x_nvfp4_swz128x4 = false
);

// Update 4-stream residual: h4_out[s] = post[s] * branch + sum_j comb[s, j] * h4_in[j]
void mhc_post_combine(
    const __nv_bfloat16* h4_in,
    const __nv_bfloat16* branch,
    const float* post,
    const float* comb,
    __nv_bfloat16* h4_out,
    int M,
    cudaStream_t s,
    const __nv_bfloat16* branch_add = nullptr
);

// Fused Blackwell megakernel: mhc_post_combine + next mhc_pre_and_norm in ONE DRAM pass!
// Computes h4_out = post*branch + comb@h4_in AND simultaneously collapses + norms h4_out
// into out_x & out_rsqrt_h (and optional linear MXFP8) without re-reading h4_out from DRAM!
void mhc_post_and_next_pre(
    const __nv_bfloat16* h4_in,
    const __nv_bfloat16* branch,
    const float* prev_post,
    const float* prev_comb,
    __nv_bfloat16* h4_out,
    const float* next_prev_pre,
    const HcWeights& next_hc,
    const __nv_bfloat16* next_norm_w,
    float* out_pre,
    float* out_post,
    float* out_comb,
    __nv_bfloat16* out_x,
    int M,
    cudaStream_t s,
    uint8_t* out_x_fp8 = nullptr,           // optional fused MXFP8 quant (linear for M<=16, or 128x4 swz for prefill!)
    uint8_t* out_x_sc_lin = nullptr,
    cudaStream_t aux_stream = nullptr,      // optional concurrent stream for hc_fn+Sinkhorn overlap!
    cudaEvent_t ev_go = nullptr,
    cudaEvent_t ev_done = nullptr,
    int8_t*  out_x_i8 = nullptr,            // optional fused Spark UMA INT8-g32 quant!
    float*   out_x_i8_sc = nullptr,
    int32_t* out_x_i8_sum8 = nullptr,
    bool out_x_fp8_swz128x4 = false,
    bool out_x_nvfp4_swz128x4 = false,
    bool keep_bf16_out = true,
    const __nv_bfloat16* branch_add = nullptr
);

// Fused RoCEv2 Reduce(branch + peer[s]) + mHC Post-Combine + Next Collapse + Norm + Rsqrt + Optional FP8/INT8!
// Supports both TP=2 (branch_peer only) and TP=4 (branch_peer=CW, branch_peer_ccw=CCW, branch_peer_opp=OPP) in exact rank order!
void mhc_post_collapse_roce(
    const __nv_bfloat16* branch,
    const __nv_bfloat16* branch_peer,
    int rank,
    const __nv_bfloat16* h4_in,
    const float* prev_post,
    const float* prev_comb,
    __nv_bfloat16* h4_out,
    const float* next_prev_pre,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* out_x,
    float* out_rsqrt_h,
    uint8_t* out_x_fp8,
    uint8_t* out_x_sc_lin,
    int8_t*  out_x_i8,
    float*   out_x_i8_sc,
    int32_t* out_x_i8_sum8,
    int M,
    cudaStream_t s,
    void* ring_send = nullptr,   // not null: the launch also does the Spark-to-Spark exchange
    void* ring_ctrl = nullptr,
    uint32_t ring_slot = 0,
    uint32_t ring_nbytes = 0,
    const __nv_bfloat16* branch_peer_ccw = nullptr,
    const __nv_bfloat16* branch_peer_opp = nullptr
);
bool mhc_can_exchange(int M);

// Helpers paired with fused comm::allreduce_bf16_mhc_post_collapse (writes d_rsqrt, then launches hc_fn+Sinkhorn!)
float* mhc_ensure_rsqrt_ptr(int M);
void mhc_launch_fn_and_sinkhorn(
    const __nv_bfloat16* h4,
    const HcWeights& hc,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int M,
    cudaStream_t s,
    cudaStream_t aux_stream = nullptr,
    cudaEvent_t ev_go = nullptr,
    cudaEvent_t ev_done = nullptr
);

void mhc_collapse_norm(
    const __nv_bfloat16* h4,
    const float* pre_mix,
    const __nv_bfloat16* final_norm_w,
    __nv_bfloat16* out_x,
    int M,
    cudaStream_t s,
    __nv_bfloat16* out_x_pre = nullptr
);

void rms_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   int M, int D, float eps, cudaStream_t s,
                   uint8_t* out_fp8 = nullptr, uint8_t* out_sc_swz = nullptr,
                   bool out_nvfp4_swz128x4 = false);

// Precompute compact 32-double ordinary (theta=10000) & YaRN (theta=160000, factor=16) inv_freq arrays (512 bytes total! Saves 537 MiB/GPU!)
void rope_build_inv_freqs(double* d_ord_inv_freq, double* d_yarn_inv_freq, cudaStream_t s);

// Legacy full-table builder (retained for any standalone callers)
void rope_build_tables(float* d_ord_cos, float* d_ord_sin, float* d_yarn_cos, float* d_yarn_sin,
                       int max_pos, cudaStream_t s);

// Zero-VRAM-table on-the-fly trailing-64 RoPE on [M, n_heads, head_dim] BF16 at positions `start_pos..start_pos+M-1`
// (or per-row positions `d_pos[M]` when non-null -> 100% CUDA-Graph & multi-slot batch safe!)
void rope_apply_pos(__nv_bfloat16* x, int start_pos, const double* d_inv_freq,
                    int M, int n_heads, int head_dim, cudaStream_t s,
                    bool inverse = false, const int32_t* d_pos = nullptr);

// In-place trailing-64 RoPE using precomputed tables (retained for standalone callers)
void rope_apply_inplace(__nv_bfloat16* x, const int32_t* d_pos,
                        const float* cos_tab, const float* sin_tab,
                        int M, int n_heads, int head_dim, cudaStream_t s,
                        bool inverse = false);

// In-place FP8 E4M3 block-32 activation quant-dequant (for kv_win matching official 1214!)
void act_quant_dequant_fp8_inplace(__nv_bfloat16* x, int M, int D, cudaStream_t s);

// Engram gate + residual add on h4 [M, 4, 5120] (matches golden_teacher_1214.py bit-for-bit!)
void engram_gate_add_h4(
    __nv_bfloat16* h4,
    const __nv_bfloat16* kv_25600,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    const uint8_t* row_image_mask,          // nullable: 1 => skip Engram on image token
    int M,
    cudaStream_t s,
    const __nv_bfloat16* kv_hi_12800 = nullptr,
    bool quarter_split = false
);

// ============================================================================
// 4. Affine6 / Affine8 (g64) Embed, Multi-Row LM Head, Philox4x32 Gumbel-Max
// ============================================================================
void affine_embed_lookup(
    const AffineLinear& emb,                // [V_local, 5120]
    const int32_t* d_token_ids,             // [M]
    __nv_bfloat16* d_out,                   // [M, 5120]
    int M, int vocab_offset,
    cudaStream_t s
);

void affine_dequant_rows_to_bf16(
    const AffineLinear& w,
    int row_off, int n_rows,
    __nv_bfloat16* out_bf16,
    cudaStream_t s
);

// Multi-row cpb4 Blackwell affine6/8 GEMV/GEMM: out_logits [M, N] F32
void affine_lm_head(
    const AffineLinear& head,               // [V_local, 5120]
    const __nv_bfloat16* x,                 // [M, 5120]
    float* out_logits,                      // [M, V_local] F32
    int M,
    cudaStream_t s
);

// Exact FP64 Philox4x32 Gumbel-Max / greedy local shard reduction:
// Produces per-row best (local_score_or_gumbel, global_token_id, logsumexp) so TP=2/4 merges in 16 bytes!
struct ShardSampleCand {
    double score;                           // Gumbel-perturbed logit (or raw logit at T==0)
    int32_t token_id;
    float   max_logit;
};

// The likeliest words of one row on this rank, in order (logit down, then id up), each with its sampling score. Enough for top_k up
// to kFilterList, and for top_p / min_p whenever the words they keep fit in the list, so both ranks can sample after one exchange.
constexpr int kFilterList = 64;
struct FilterRow {
    double  sum;                            // sum of exp((logit - max_logit) / T) over this rank's words; 0 when top_k makes it unneeded
    float   max_logit;
    int32_t n;                              // words listed; fewer than kFilterList: all others are 32 T or more below the best; -1: no list
    ShardSampleCand c[kFilterList];         // max_logit holds the word's own logit here
};
void sample_filter_rows(
    const float* d_logits, int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds, const uint64_t* d_steps, const float* d_temps, const int32_t* d_top_ks,
    FilterRow* d_out, cudaStream_t s
);

struct PenaltyEntry {
    int32_t row;                            // row index in [0..M-1]
    int32_t local_id;                       // local vocab index in [0..V_local-1]
    float   rep_pen;                        // >0 (1.0 = no-op)
    float   add_pen;                        // subtracted from logit (pres_pen + freq_pen * gen_cnt)
};

// Apply exact HF repetition_penalty + OpenAI presence/frequency penalties in-place on local logit shard!
void apply_penalties_shard(
    float* d_logits,                        // [M, V_local]
    int V_local,
    const PenaltyEntry* d_entries,
    int n_entries,
    cudaStream_t s
);

// Apply vocabulary allowed bitset mask in-place on row `row_idx` of local logit shard (`-1e30f` if disallowed).
void apply_logit_mask_shard(
    float* d_logits,                        // [M, V_local]
    int row_idx,
    int V_local,
    int vocab_offset,
    const uint64_t* d_allowed_bits,         // [(V_total + 63) / 64]
    cudaStream_t s
);

void sample_local_shard(
    const float* d_logits,                  // [M, V_local]
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,                // [M]
    const uint64_t* d_steps,                // [M]
    const float* d_temps,                   // [M]
    const float* d_top_ps,                  // [M]
    const int32_t* d_top_ks,                // [M]
    ShardSampleCand* d_out,                 // [M]
    cudaStream_t s
);

// Exact Distributed GPU top_k / top_p / min_p primitives (4-pass 256-bin IEEE-float radix, TP=1/2/4 invariant!)
struct RadixBin {
    uint32_t count;
    uint32_t pad;
    double   prob_sum;
};

struct FilterProbStat {
    double   sum_gt;                        // sum of exp((l - gmax)/T) for ord > tau_ord
    double   prob_eq;                       // exp((tau - gmax)/T) * cnt_eq (if cnt_eq > 0)
    uint32_t cnt_gt;
    uint32_t cnt_eq;
};

void sample_local_minmax(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    ShardSampleCand* d_out,                 // [M]: max_logit + argmax token_id
    cudaStream_t s
);

void sample_local_radix_hist(
    const float* d_logits,
    int M, int V_local,
    const uint8_t*  d_active,               // [M] 1 if row active this pass
    const uint32_t* d_min_ord,              // [M] lower bound inclusive (from min_p / prior stage)
    const uint32_t* d_prefix,               // [M] matched upper bits
    int shift,                              // 24, 16, 8, or 0
    const float* d_gmax,                    // [M]
    const float* d_temps,                   // [M]
    RadixBin* d_bins,                       // [M, 256]
    cudaStream_t s
);

void sample_local_prob_stat(
    const float* d_logits,
    int M, int V_local,
    const uint32_t* d_tau_ord,              // [M]
    const float* d_gmax,                    // [M]
    const float* d_temps,                   // [M]
    FilterProbStat* d_out,                  // [M]
    cudaStream_t s
);

void sample_find_nth_tie_gid(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint32_t* d_tau_ord,              // [M]
    const int32_t*  d_nth,                  // [M]: 1-based rank needed in this shard (<=0 => skip)
    int32_t* d_out_gid,                     // [M]
    cudaStream_t s
);

void sample_local_shard_masked(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,
    const uint64_t* d_steps,
    const float* d_temps,
    const uint32_t* d_tau_ord,              // [M]: ordered IEEE float threshold (0 => unfiltered)
    const int32_t*  d_max_tie_gid,          // [M]: max allowed global token_id when ord == tau_ord
    ShardSampleCand* d_out,
    cudaStream_t s
);

// Generic BF16 linear (for small control projections: compressor wkv/wgate, indexer wk/weights_proj, vision patch)
void bf16_linear(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,                 // [M, K]
    const __nv_bfloat16* w,                 // [N, K]
    __nv_bfloat16* y,                       // [M, N]
    int M, int N, int K,
    cudaStream_t s,
    const __nv_bfloat16* bias = nullptr
);

// Cached-heuristic cuBLASLt BF16 -> FP32 Tensor Core GEMM (for M > 16 MoE router!)
void bf16_linear_f32(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,                 // [M, K]
    const __nv_bfloat16* w,                 // [N, K]
    float* y,                               // [M, N] FP32
    int M, int N, int K,
    cudaStream_t s
);

// Generic affine6/8 dequantize to BF16 (used for vision blocks / aligner on demand)
void affine_dequant_to_bf16(
    const AffineLinear& w,
    __nv_bfloat16* out_bf16,
    cudaStream_t s
);

} // namespace ds41j::kernels
