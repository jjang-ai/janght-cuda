#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// glm54_capi.h — Clean C11/C++17 Engine ABI for RadixArk/GLM-5.4-NVFP4
//                on 4x NVIDIA DGX Spark (TP=4 RoCEv2, Looped MLA+DSA+MTP+VL)
// ============================================================================

#define GLM54_CAPI_VERSION 1u

typedef struct glm54_engine glm54_engine_t;

typedef struct glm54_config_t {
    uint32_t    abi_version;        // GLM54_CAPI_VERSION
    uint32_t    rank;               // 0..world_size-1
    uint32_t    world_size;         // 1, 2, or 4
    uint32_t    max_ctx_len;        // KV cache capacity (e.g. 32768..131072)
    uint32_t    mtp_draft_steps;    // 0 = pure AR; 1..5 = built-in MTP Layer 78 EAGLE drafting
    uint8_t     enable_prefix_cache;// 1 = exact 0-ULP prefix caching + 100% prompt replay
    uint8_t     enable_vision;      // 1 = load native GlmLoopVisionModel on Rank 0
    uint8_t     enable_cuda_graphs; // 1 = capture full 106-layer decode/verify CUDA graphs
    uint8_t     force_w4a4_decode;  // 0 = exact-activation W4A16 decode, 1 = W4A4 TC decode
    uint8_t     enable_fp8_attn;    // 1 = stream-quantize BF16 Attn+Shared+Dense to NVFP4+INT6-G32+FP8 (non-lossy, dNLL=+0.0020)
    uint8_t     enable_dcp;         // 0 = replicated KV, 1 = zero-dup DCP=TP=4 KV sharding (24.16 KB/tok/Spark), 2 = auto (>=32K ctx)
    const char* pack_path;          // path to rank{r}.glm54
    const char* dflash2_pack_path;  // optional sidecar dflash2_rank{r}.glm54 (Inferact/GLM-5.4-DFlash2)
    const char* peers;              // CSV "ip0:port,ip1:port,ip2:port,ip3:port"
    const char* verbs;              // optional ConnectX-7 HCA CSV
} glm54_config_t;

typedef struct glm54_sample_params_t {
    float    temperature;           // 0.0 = exact greedy
    float    top_p;                 // (0, 1]
    int32_t  top_k;                 // 0 = disabled
    float    repetition_penalty;    // 1.0 = disabled
    uint64_t seed;
    int32_t  max_tokens;
    uint8_t  ignore_eos;
    uint8_t  bypass_cache;
    uint8_t  pad[2];
    float    presence_penalty;      // 0.0 = disabled; subtracted once from every token already in the reply
    float    frequency_penalty;     // 0.0 = disabled; subtracted once per time the token is in the reply
} glm54_sample_params_t;

typedef struct glm54_gen_stats_t {
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    uint32_t generated_tokens;
    uint32_t mtp_drafted;
    uint32_t mtp_accepted;
    double   prefill_ms;
    double   decode_ms;
} glm54_gen_stats_t;

// Streaming token callback: return 0 to continue, non-zero to cancel generation
typedef int (*glm54_token_cb_t)(int32_t token_id, int is_finished, void* user_ctx);

// Optional constrained-decoding vocab bitset callback (Rank 0, invoked before each sampled token).
// `last_token`: previously emitted token ID, or -1 before the very first generated token.
// `vocab_size`: model vocabulary size (kVocabSize).
// `out_allowed_bits`: caller-allocated bitset of `(vocab_size + 63) / 64` uint64_t words;
//                     bit `t & 63` of `out_allowed_bits[t >> 6]` is 1 iff token `t` is allowed.
// Return: 1 = apply mask in `out_allowed_bits`, 0 = unconstrained step (0 overhead), <0 = cancel/error.
typedef int (*glm54_logit_mask_cb_t)(
    int32_t last_token,
    size_t vocab_size,
    uint64_t* out_allowed_bits,
    void* mask_ctx);

int  glm54_engine_open(const glm54_config_t* cfg, glm54_engine_t** out);
void glm54_engine_close(glm54_engine_t* eng);

// Worker event loop for Ranks 1..W-1 (blocks until Rank 0 shuts down)
int  glm54_engine_worker_loop(glm54_engine_t* eng);

// Synchronous / streaming single-request generation (Rank 0; broadcasts lockstep ops to Ranks 1..W-1)
int  glm54_engine_generate(
    glm54_engine_t* eng,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t* params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_gen_stats_t* out_stats);

// Optional constrained single-request generation (Rank 0).
// When `mask_cb == NULL`, delegates directly to `glm54_engine_generate` with zero overhead.
// When `mask_cb != NULL`, runs exact AR step-by-step on Rank 0 and masks disallowed logits to -1e30f
// before sampling while guaranteeing at least 1 valid token remains selectable.
int  glm54_engine_generate_constrained(
    glm54_engine_t* eng,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const glm54_sample_params_t* params,
    glm54_token_cb_t cb,
    void* user_ctx,
    glm54_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    glm54_gen_stats_t* out_stats);

// Batched lockstep decode throughput benchmark / multi-slot generation
int  glm54_engine_bench_batch(
    glm54_engine_t* eng,
    int batch_size,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    int gen_tokens,
    double* out_prefill_ms,
    double* out_decode_ms,
    int32_t* out_first_tokens);

// Reset prefix cache
void glm54_engine_clear_cache(glm54_engine_t* eng);

// Exact teacher-forced mean NLL over `tokens[0..len-1]` (for non-lossy quality verification!)
int glm54_engine_eval_nll(
    glm54_engine_t* eng,
    const int32_t* tokens,
    size_t len,
    double* out_mean_nll);

#ifdef __cplusplus
}
#endif
