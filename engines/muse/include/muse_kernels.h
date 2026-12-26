#pragma once

#include "muse_config.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace muse::kernels {

// ============================================================================
// 1. Pre-Quantization & Hadamard Helpers
// ============================================================================

// Quantize BF16 activations `x [M, K]` -> symmetric INT8 `xq [M, K]` + per-group
// float scale `dx [M, K/gs]` (amax / 127) and exact float group sum `sx [M, K/gs]`.
// Supports gs in {32, 64}. One warp per group of 32/64 -> ultra-fast, zero spills.
void quantize_bf16_to_q8(
    const __nv_bfloat16* d_x,
    int8_t*              d_xq,
    float*               d_dx,
    float*               d_sx,
    int M, int K, int gs,
    cudaStream_t stream);

// In-place or out-of-place Sylvester Walsh-Hadamard-32 transform on BF16 `[M, K]`.
void hadamard32_bf16(
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_out,
    int M, int K,
    cudaStream_t stream);

// Fused Hadamard-32 + INT8 g64/g32 quantization on BF16 `[M, K]` -> `(d_xq, d_dx, d_sx)`.
// Eliminates intermediate global DRAM round-trip before JANGH2 INT8 Tensor Core prefill/verify!
void hadamard32_to_q8(
    const __nv_bfloat16* d_x,
    int8_t*              d_xq,
    float*               d_dx,
    float*               d_sx,
    int M, int K, int gs,
    cudaStream_t stream);

// ============================================================================
// 2. Blackwell INT8 Tensor Core (mma.sync m16n8k32 s32.s8.s8.s32, 2x BF16 TOPS)
//    & Streaming DP4A / Pure-ALU Decode Kernels for ALL JANG Quants
// ============================================================================

// General quantized or dense projection: `d_out [M, N] = d_x [M, K] @ W[N, K]^T`.
// Automatically dispatches:
//   - Affine (2/3/4/5/6/8-bit, gs=32/64/128):
//       * M <= 8:  Streaming L1::no_allocate INT8 DP4A multi-row GEMV (uses pre-quantized q8 if provided!)
//       * M >= 9:  Blackwell Zero-Centered INT8 Tensor Core GEMM (`mma.sync m16n8k32 s32.s8.s8.s32`, BK=64,
//                  XOR-swizzled SMEM, 0 bank conflicts, BM={16,32,64,128}!)
//   - JANGH v2 (2/3/4/6/8-bit Odd-Cubic H32):
//       * M <= 8:  Pure-ALU zero-LUT streaming decode GEMV (exact float32 codebook, 0-ULP!)
//       * M >= 9:  Blackwell INT8 Tensor Core GEMM (`mma.sync m16n8k32 s32.s8.s8.s32` using PRMT `{-127,-38,+38,+127}`
//                  2-bit unpacker or general INT8 codebook!)
//   - Dense BF16:
//       * M <= 8:  Streaming BF16 GEMV
//       * M >= 9:  BF16 Tensor Core GEMM
void linear_forward(
    const LinearWeight&  w,
    const __nv_bfloat16* d_x,       // [M, K] (for JANGH decode: already H32-rotated if `x_is_h32=true`)
    __nv_bfloat16*       d_out,     // [M, N]
    int M,
    cudaStream_t stream,
    const int8_t*        d_xq     = nullptr, // optional pre-quantized INT8 [M, K]
    const float*         d_dx     = nullptr, // optional [M, K/gs]
    const float*         d_sx     = nullptr, // optional [M, K/gs]
    int                  q8_gs    = 64,
    bool                 x_is_h32 = false);

// Fused Q + K + V + AGate projection reading `d_x` (and pre-quantized `d_xq`) ONCE!
// Dispatches 1 single fused grid across Q+K+V+AGate on decode/verify (or INT8 TC on prefill).
void fused_qkva_forward(
    const LinearWeight&  wq,
    const LinearWeight&  wk,
    const LinearWeight&  wv,
    const LinearWeight&  wagate,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_q,
    __nv_bfloat16*       d_k,
    __nv_bfloat16*       d_v,
    __nv_bfloat16*       d_agate,
    int M,
    cudaStream_t stream,
    const int8_t*        d_xq  = nullptr,
    const float*         d_dx  = nullptr,
    const float*         d_sx  = nullptr,
    int                  q8_gs = 64);

// Fused Q + K + V projection (single launch for DFlash2 drafter!).
void fused_qkv_forward(
    const LinearWeight&  wq,
    const LinearWeight&  wk,
    const LinearWeight&  wv,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_q,
    __nv_bfloat16*       d_k,
    __nv_bfloat16*       d_v,
    int M,
    cudaStream_t stream,
    const int8_t*        d_xq  = nullptr,
    const float*         d_dx  = nullptr,
    const float*         d_sx  = nullptr,
    int                  q8_gs = 64);

// Fused K + V projection (single launch for DFlash2 commit_taps!).
void fused_kv_forward(
    const LinearWeight&  wk,
    const LinearWeight&  wv,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_k,
    __nv_bfloat16*       d_v,
    int M,
    cudaStream_t stream,
    const int8_t*        d_xq  = nullptr,
    const float*         d_dx  = nullptr,
    const float*         d_sx  = nullptr,
    int                  q8_gs = 64);

// Fused Gate + Up + SwiGLU (+ optional fused H32 rotation or INT8 quant of `d_act`!).
// Zero intermediate `[M, inter]` gate/up global DRAM traffic on BOTH Affine AND JANGH2!!
void fused_gate_up_swiglu_forward(
    const LinearWeight&  w_gate,
    const LinearWeight&  w_up,
    const __nv_bfloat16* d_x,       // [M, K] (H32-rotated if JANGH2 and `x_is_h32=true`)
    __nv_bfloat16*       d_act,     // [M, inter_loc] (H32-rotated if `fuse_out_h32=true`!)
    int M,
    cudaStream_t stream,
    const int8_t*        d_xq          = nullptr,
    const float*         d_dx          = nullptr,
    const float*         d_sx          = nullptr,
    int                  q8_gs         = 64,
    bool                 x_is_h32      = false,
    bool                 fuse_out_h32  = false,
    int8_t*              d_act_xq      = nullptr,
    float*               d_act_dx      = nullptr,
    float*               d_act_sx      = nullptr,
    int                  act_q8_gs     = 64);

// Allocates the scratch memory that captured graphs use. Call it before the first capture: cudaMalloc fails during one.
void reserve_scratch_q8();

// Quantized/BF16 LM-Head projection -> F32 logits `[M, vocab_loc]` with fused
// `output_multiplier` and `final_logit_softcapping` (`cap * tanh(logit * mult / cap)`).
void lm_head_forward_f32(
    const LinearWeight&  w_head,
    const __nv_bfloat16* d_x,        // [M, hidden]
    float*               d_logits,   // [M, vocab_loc] F32
    int M,
    float output_multiplier,
    float logit_softcap,             // <= 0 disables softcap
    cudaStream_t stream,
    const int8_t*        d_xq  = nullptr,
    const float*         d_dx  = nullptr,
    const float*         d_sx  = nullptr,
    int                  q8_gs = 64);

inline bool lm_head_has_row_index(const LinearWeight& w) {
    return w.kind == QuantKind::Affine && w.group_size >= 64 && (w.K & 63) == 0;
}

// Dynamic Row-Indexed LM-Head projection for DFlash2 Active Draft Vocab (0 B weight copy!):
// Computes `d_logits [M, num_rows]` ONLY for weight rows `d_row_ids[0..num_rows-1]`!
// Only for a head with lm_head_has_row_index(); score any other one with lm_head_forward_f32.
void lm_head_forward_indexed_f32(
    const LinearWeight&  w_head,
    const int32_t*       d_row_ids,  // [num_rows] local shard row indices in [0, w_head.N)
    int                  num_rows,
    const __nv_bfloat16* d_x,        // [M, hidden]
    float*               d_logits,   // [M, num_rows] F32
    int M,
    float output_multiplier,
    float logit_softcap,
    cudaStream_t stream,
    const int8_t*        d_xq  = nullptr,
    const float*         d_dx  = nullptr,
    const float*         d_sx  = nullptr,
    int                  q8_gs = 64);

// ============================================================================
// 2b. Blackwell 200+ TFLOPS Row-Scaled FP8 E4M3 cuBLASLt Prefill (M >= 64)
//     Full async deq_stream overlap (415/416 matrices hidden!) + Fused
//     Rescale+Sandwich+FP8 + Vectorized SwiGLU->FP8!
// ============================================================================
bool fp8_prefill_enabled();
void fp8_prefill_invalidate_x_cache();
void fp8_prefill_prefetch_weight(const LinearWeight& w, cudaStream_t main_stream);
void fp8_prefill_get_x_buf(int M, int K, void** out_x_fp8, float** out_sx, int* out_M_pad);
void fp8_prefill_mark_x_ready(const __nv_bfloat16* tag_ptr, int M, int K, bool is_h32);

// Raw unscaled FP8 cuBLASLt output descriptor for zero-d_o fused distributed AllReduce!
struct Fp8PrefillRaw {
    const __nv_bfloat16* d_c0     = nullptr;
    const float*         d_sx     = nullptr;
    const float*         d_sw     = nullptr;
    void*                d_x_fp8  = nullptr;
    float*               d_sx_alt = nullptr;
    int                  M_pad    = 0;
    int                  sw_slot  = 0;
};

bool fp8_prefill_linear_raw(
    const LinearWeight&  w,
    const __nv_bfloat16* d_in,
    int M, bool in_is_h32,
    Fp8PrefillRaw& out,
    cudaStream_t stream,
    const LinearWeight*  next_prefetch_w = nullptr);

void fp8_prefill_finish_raw(
    const Fp8PrefillRaw& raw,
    const __nv_bfloat16* next_tag_ptr,
    int M, int K, bool next_is_h32, bool wrote_fp8,
    cudaStream_t stream);

bool fp8_prefill_linear(
    const LinearWeight&  w,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_out_bf16,
    float*               d_out_f32,
    int M, float out_mult, float softcap,
    bool x_is_h32, bool reuse_cached_x,
    cudaStream_t stream,
    const LinearWeight*  next_prefetch_w = nullptr);

// Fused FP8 Linear + Dual-Eps Sandwich Residual Norm -> Direct Row-FP8 (+ optional H32)!
// Eliminates d_o & d_norm DRAM round-trips & k_bf16_to_row_fp8_pad on 1x Spark FP8 prefill!
bool fp8_prefill_linear_sandwich(
    const LinearWeight&  w,
    const __nv_bfloat16* d_in,
    __nv_bfloat16*       d_x_res,
    const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16*       d_next_out_bf16, // used when write_fp8 == false (e.g. final_norm)
    int M, float post_eps, float next_eps,
    bool in_is_h32, bool next_is_h32, bool write_fp8,
    cudaStream_t stream,
    const LinearWeight*  next_prefetch_w = nullptr);

bool fp8_prefill_qkva_overlapped(
    const LinearWeight&  wq,
    const LinearWeight&  wag,
    const LinearWeight&  wk,
    const LinearWeight&  wv,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_q,
    __nv_bfloat16*       d_ag,
    __nv_bfloat16*       d_k,
    __nv_bfloat16*       d_v,
    int M, cudaStream_t stream,
    const LinearWeight*  next_prefetch_w = nullptr);

bool fp8_prefill_fused_gate_up_swiglu(
    const LinearWeight&  wg,
    const LinearWeight&  wu,
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_out_act,
    int M, bool x_is_h32, bool next_down_is_jangh,
    cudaStream_t stream,
    const LinearWeight*  next_prefetch_w = nullptr);

// ============================================================================
// 3. Fused Muse-Glimmer Embedding, Sandwich Norms, Attention & Sampling Ops
// ============================================================================

// Fused quantized/BF16 embedding lookup + weightless RMSNorm (`eps=1e-5`)!
void embed_and_rms_norm(
    const LinearWeight& w_embed,
    const int32_t*      d_tokens,
    __nv_bfloat16*      d_out,      // [M, hidden]
    int M,
    float eps,
    cudaStream_t stream);

// Standalone RMSNorm (`d_w == nullptr` => weightless RMSNorm) with optional fused INT8 quant or H32.
void rms_norm_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,       // nullable => weightless
    __nv_bfloat16*       d_out,
    int M, int D, float eps,
    cudaStream_t stream,
    int8_t*              d_xq     = nullptr,
    float*               d_dx     = nullptr,
    float*               d_sx     = nullptr,
    int                  q8_gs    = 64,
    bool                 fuse_h32 = false);

// Fused Muse-Glimmer Dual-Eps Sandwich Residual Norm (TP=1 local version):
//   x = x + rms_norm(o, post_norm_w, post_eps)
//   if (next_norm_w): next_out = rms_norm(x, next_norm_w, next_eps) [+ optional Q8 / H32!]
void sandwich_residual_norm_bf16(
    const __nv_bfloat16* d_o,
    __nv_bfloat16*       d_x,
    const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w, // nullable
    __nv_bfloat16*       d_next_out,    // nullable
    int M, int hidden,
    float post_eps, float next_eps,
    cudaStream_t stream,
    int8_t*              d_next_q8 = nullptr,
    float*               d_next_dx = nullptr,
    float*               d_next_sx = nullptr,
    int                  q8_gs     = 64,
    bool                 next_h32  = false);

// Fused Per-Head QK-Norm (optional weights, else weightless) + Half-Split RoPE (or NoPE if `d_inv_freq == nullptr`)
// + Ring/Linear KV Cache Scatter! Eliminates 5 launches/layer.
// KV layout: `[kv_heads, kv_cap, head_dim]` BF16 (circular modulo `kv_cap` for sliding window layers!).
// When `d_start_pos != nullptr`, reads `start_pos` from GPU memory -> 100% CUDA-Graph safe!
void qk_norm_rope_kv_store(
    __nv_bfloat16*       d_q,        // [M, q_heads, head_dim] in-place Q-norm + RoPE
    const __nv_bfloat16* d_k,        // [M, kv_heads, head_dim]
    const __nv_bfloat16* d_v,        // [M, kv_heads, head_dim]
    const __nv_bfloat16* d_q_norm,   // nullable [head_dim]
    const __nv_bfloat16* d_k_norm,   // nullable [head_dim]
    const float*         d_inv_freq, // nullable [head_dim/2] (nullptr => NoPE!)
    const int32_t*       d_pos,      // [M] logical positions (or nullptr => start_pos + r)
    int                  start_pos,
    __nv_bfloat16*       d_k_cache,  // [kv_heads, kv_cap, head_dim]
    __nv_bfloat16*       d_v_cache,  // [kv_heads, kv_cap, head_dim]
    int M, int q_heads, int kv_heads, int head_dim,
    int kv_cap, bool is_sliding,
    float eps,
    cudaStream_t stream,
    const int32_t*       d_start_pos = nullptr);

// Fused Muse-Glimmer GQA Attention + Sigmoid Output Gate (`out = attn(q,K,V) * sigmoid(agate)`)!
// - Handles M=1 decode, M=2..32 DFlash2 verify (causal chain OR arbitrary tree parent mask!),
//   AND M=33..8192 long cold prefill (warp-tiled FlashAttention with SWA 2048 & Global NoPE)!
// - Split-KV decode/verify automatically engages for long KV lengths so all 48 GB10 SMs stay saturated!
// - When `d_start_pos != nullptr`, reads `start_pos` (and `block_ctx_len` if == -2) from GPU memory -> CUDA-Graph safe!
void gated_gqa_attention(
    const __nv_bfloat16* d_q,         // [M, q_heads, head_dim]
    const __nv_bfloat16* d_k_cache,   // [kv_heads, kv_cap, head_dim]
    const __nv_bfloat16* d_v_cache,   // [kv_heads, kv_cap, head_dim]
    const __nv_bfloat16* d_agate,     // [M, q_heads, head_dim] (nullable => ungated, e.g. DFlash2!)
    __nv_bfloat16*       d_out,       // [M, q_heads, head_dim]
    float*               d_split_buf, // scratch for Split-KV decode/verify
    int M, int q_heads, int kv_heads, int head_dim,
    int kv_cap, int start_pos, int window, // window <= 0 => full causal
    bool is_sliding, bool is_causal,
    float scale,
    cudaStream_t stream,
    const uint32_t*      d_tree_mask      = nullptr, // optional [M] bitmask of visible block rows (for Tree Verify!)
    int                  block_ctx_len    = -1,      // for non-causal DFlash2 block attn: context len before block (-2 => *d_start_pos)
    const int32_t*       d_start_pos      = nullptr, // optional GPU scalar start_pos (CUDA-Graph safe!)
    int                  force_num_splits = 0,       // >0 overrides split count for graph-stable grid!
    const int32_t*       d_pos            = nullptr);// optional [M] logical positions (enables exact 0-ULP Tree Fork CTAs!)

// ============================================================================
// 4. Deterministic Seeded Philox4x32 Gumbel-Max & Single-Exchange TP=2 Sampler
// ============================================================================

struct TopKCand {
    float val;
    int32_t id;
};

struct RowFilterPacket {
    float   max_logit;
    float   sum_exp;
    float   top_vals[64];
    int32_t top_ids[64];
};

// Apply a global allowed-token bitset `[(vocab_size+63)/64]` to row 0 of local F32 logits `[vocab_loc]`.
// Disallowed tokens are masked to `-1e30f`. Supports contiguous and Block-16 sharded vocabularies.
void apply_logit_mask_f32(
    float*          d_logits,      // [vocab_loc] F32 (single row)
    const uint64_t* d_allowed_bits,// [(vocab_size+63)/64]
    int vocab_loc, int vocab_off, int vocab_size,
    cudaStream_t stream,
    int vocab_b16_ws = 1,
    int vocab_b16_rank = 0);

struct TokenPenalty {
    int32_t row;    // logit row; unused for an entry that goes to every row
    int32_t loc;    // column of this rank's logits
    float   rep;    // repetition penalty; 1 = none
    float   sub;    // subtracted after it
};

// Work item `i` of apply_token_penalties: the first `n_all` entries go to each of the `M` rows, the others to their own row.
__host__ __device__ inline void apply_token_penalty(float* logits, const TokenPenalty* p, int i, int n_all, int M, int vocab_loc) {
    const bool all = i < n_all * M;
    const TokenPenalty e = p[all ? i / M : n_all + (i - n_all * M)];
    float& l = logits[static_cast<size_t>(all ? i % M : e.row) * vocab_loc + e.loc];
    if (e.rep != 1.0f) l = l > 0.0f ? l / e.rep : l * e.rep;
    l -= e.sub;
}

// Repetition, presence and frequency penalties on `[M, vocab_loc]` F32 logits. No (row, column) pair may be named twice.
void apply_token_penalties(float* d_logits, const TokenPenalty* d_entries, int n_all, int n_rows, int M, int vocab_loc, cudaStream_t stream);

// Greedy argmax or seeded Philox4x32 Gumbel-Max (T > 0) per row on local vocab shard `[M, vocab_loc]`.
// Produces `d_best [M]` (TopKCand with global token ID = vocab_off + local_id) AND optional
// `d_top64 [M]` (`RowFilterPacket`) for single-exchange 2x Spark `top_k/top_p/min_p`!
void sample_shard_rows(
    const float*     d_logits,     // [M, vocab_loc]
    int M, int vocab_loc, int vocab_off,
    float temperature,
    uint64_t seed,
    int start_step_pos,            // global token position for deterministic Philox draw!
    int top_k, float top_p, float min_p,
    TopKCand*        d_best_out,   // [M] local best (greedy or Gumbel-Max)
    RowFilterPacket* d_pkt_out,    // optional [M] when filtered sampling (top_k/top_p/min_p) active
    cudaStream_t stream,
    int vocab_b16_ws = 1,          // >1 => Block-16 cyclic global_id = ((loc>>4)*ws + rank)*16 + (loc&15)
    int vocab_b16_rank = 0);

// Merge 1, 2, or 4 rank RowFilterPackets on host to produce exact sampled token ID!
int32_t merge_filter_packets_host(
    const RowFilterPacket* pkts,
    int num_pkts,
    float temperature,
    int top_k, float top_p, float min_p,
    uint64_t seed, int step_pos);

// ============================================================================
// 5. DFlash2 Specialized Kernels (Grouped Dynamic Conv & Markov Candidate Selector)
// ============================================================================

// DFlash2 block-local grouped dynamic convolution (`side=0` prepare, `side=1` finish).
void dflash2_grouped_conv_bf16(
    const __nv_bfloat16* d_x,     // [rows, hidden]
    const __nv_bfloat16* d_delta, // [rows, 2, taps, hidden/group]
    const __nv_bfloat16* d_base,  // [2, taps, hidden]
    __nv_bfloat16*       d_out,   // [rows, hidden]
    int rows, int hidden, int taps, int group_size, int side,
    cudaStream_t stream);

// Fused DFlash2 conv(side=0) + inline INT8 Q8 g64 quantization (eliminates Q8 launch & d_prep DRAM read!)
void dflash2_grouped_conv0_q8(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_delta,
    const __nv_bfloat16* d_base,
    __nv_bfloat16*       d_out,
    int8_t*              d_xq,
    float*               d_dx,
    float*               d_sx,
    int rows, int hidden, int taps, int group_size,
    cudaStream_t stream);

// Fused DFlash2 conv(side=1) + residual add (`h += conv(y)`) + next RMSNorm + inline INT8 Q8 g64!
// When `skip_row0_norm == true` (final layer), normalizes rows `1..rows-1` into `d_next_x[0..rows-2]`!
void dflash2_grouped_conv1_add_rms_q8(
    __nv_bfloat16*       d_h,
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* d_delta,       // nullable if d_base == nullptr
    const __nv_bfloat16* d_base,        // nullable => plain residual add
    const __nv_bfloat16* d_next_norm_w, // [hidden]
    __nv_bfloat16*       d_next_x,      // [out_rows, hidden]
    int8_t*              d_next_xq,     // [out_rows, hidden]
    float*               d_next_dx,     // [out_rows, hidden/64]
    float*               d_next_sx,     // [out_rows, hidden/64]
    int rows, int hidden, int taps, int group_size, float eps,
    bool skip_row0_norm,
    cudaStream_t stream);

// DFlash2 GPU top-K candidate extraction per row from local vocab shard `[depth, vocab_loc]`:
// extracts top-16 `(logit, global_id)` pairs per row into `d_top16 [depth, 16]`.
// When `d_row_ids != nullptr`, maps column `i` to `vocab_off + d_row_ids[i]`!
void dflash2_extract_top16_shard(
    const float*   d_logits, // [depth, vocab_loc]
    int depth, int vocab_loc, int vocab_off,
    TopKCand*      d_top16,  // [depth, 16]
    cudaStream_t stream,
    const int32_t* d_row_ids = nullptr,
    int vocab_b16_ws = 1,
    int vocab_b16_rank = 0);

struct DFlash2StepMeta {
    int32_t  anchor_id;
    int32_t  draft_start_pos;
    float    temperature;
    float    draw_scale;
    uint64_t seed;
};

// DFlash2 GPU 256-rank Markov chain + optional seeded Gumbel-Max T>0 steering + top-2 tree lattice!
// When `d_meta != nullptr`, reads dynamic per-step fields from GPU memory -> 100% CUDA-Graph safe!
void dflash2_markov_select(
    const TopKCand*        d_top16,     // [depth, 16]
    const __nv_bfloat16*   d_sel_h,     // [depth, rank]
    const __nv_bfloat16*   d_pred_cb,   // [vocab, rank]
    const __nv_bfloat16*   d_succ_cb,   // [vocab, rank]
    int32_t                anchor_id,
    int depth, int rank, int top_k,
    float softcap, bool softcap_after,
    float temperature, float draw_scale,
    uint64_t seed, int draft_start_pos,
    int32_t*               d_out_ids,   // [depth]
    int32_t*               d_alt_ids,   // [depth] (optional, for Y/tree branching!)
    float*                 d_margins,   // [depth] (optional, top1 - top2 logit margin!)
    cudaStream_t stream,
    const DFlash2StepMeta* d_meta = nullptr);

// Capture hidden taps `[M, hidden]` into rank-local RowParallel slice `[tap_k_off .. tap_k_off + tap_k_loc)`!
void copy_tap_slice_bf16(
    const __nv_bfloat16* d_x,
    __nv_bfloat16*       d_taps_all,
    int M, int hidden, int tap_idx, int num_taps,
    cudaStream_t stream,
    int tap_k_off = 0,
    int tap_k_loc = 0);

// Copy one KV slot `(src_pos -> dst_pos)` for a layer (used only on Tree Verify hit!).
void copy_kv_slot_bf16(
    __nv_bfloat16* d_k_cache,
    __nv_bfloat16* d_v_cache,
    int kv_heads, int kv_cap, int head_dim,
    int src_pos, int dst_pos, bool is_sliding,
    cudaStream_t stream);

} // namespace muse::kernels
