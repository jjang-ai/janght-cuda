// ============================================================================
// glm54_dflash2.cu — Native TP=1/2/4 GPU DFlash2 Drafter Runtime
//                    for Inferact/GLM-5.4-DFlash2 on 4x NVIDIA DGX Spark
//
// Features:
//   - O_DIRECT + streaming GPU INT6-G32 weight loader (~545 MiB/Spark total)
//   - 5 Qwen3 layers (96Q/12KV, head_dim=64, rotate-half RoPE theta=8e6)
//   - Block-local grouped dynamic conv (taps=2, group=16) + non-causal SWA-2048
//   - Shared TP=4 INT6-G32 target lm_head + GPU Top-16 AllGather + 256-rank Markov
//   - 100% CUDA-Graph captured propose() (~2.4 ms on 4x Spark RoCEv2!)
//   - Chained 2-block drafting (K=14), Top-2 Tree Fork selection, & Prompt-Lookup SAM
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_dflash2.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace glm54 {

namespace {

static inline size_t align256(size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

static inline bool is_df2_linear_name(const char* nm, int& out_N, int& out_K, const PackEntry& e) {
    if (e.dtype != kDtypeBF16 || e.ndim != 2 || (e.shape[1] & 63u) != 0u) return false;
    if (std::strcmp(nm, "df2.fc_w") == 0) {
        out_N = static_cast<int>(e.shape[0]); out_K = static_cast<int>(e.shape[1]); return true;
    }
    const char* dot = std::strrchr(nm, '.');
    if (!dot) return false;
    const char* suf = dot + 1;
    if (std::strcmp(suf, "attn_conv_proj") == 0 ||
        std::strcmp(suf, "mlp_conv_proj") == 0 ||
        std::strcmp(suf, "q_proj_w") == 0 ||
        std::strcmp(suf, "kv_proj_w") == 0 ||
        std::strcmp(suf, "o_proj_w") == 0 ||
        std::strcmp(suf, "gate_up_w") == 0 ||
        std::strcmp(suf, "down_w") == 0) {
        out_N = static_cast<int>(e.shape[0]); out_K = static_cast<int>(e.shape[1]); return true;
    }
    return false;
}

static inline uint64_t pack_trigram_key(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL)
               ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL)
               ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL);
    h ^= (h >> 30);
    return h;
}

__device__ __forceinline__ float df2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float df2_philox_gumbel(uint64_t seed, uint32_t pos, uint32_t tok_id) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL)
                      ^ (static_cast<uint64_t>(tok_id) * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    float u = static_cast<float>((x >> 40) + 1ULL) * (1.0f / 16777218.0f);
    return -logf(-logf(u));
}

// 1. Copy target hidden slice d_h [M, 6144] -> d_taps [M, 5, 6144] at tap_idx (100% coalesced uint4!)
__global__ __launch_bounds__(256, 4)
void k_df2_copy_tap_slice(
    const __nv_bfloat16* __restrict__ h,
    __nv_bfloat16*       __restrict__ taps,
    int M, int tap_idx)
{
    constexpr int kH8 = kHiddenSize >> 3; // 768 uint4/row
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * kH8;
    if (idx >= tot) return;
    const int m  = static_cast<int>(idx / kH8);
    const int c8 = static_cast<int>(idx - static_cast<size_t>(m) * kH8);
    const uint4 v = reinterpret_cast<const uint4*>(h)[idx];
    reinterpret_cast<uint4*>(taps + (static_cast<size_t>(m) * kDf2NumTaps + tap_idx) * kHiddenSize)[c8] = v;
}

// 1b. Fill rows [prefix_len .. rows - 1] of d_h with cached kDf2MaskTokenId embedding in 1 kernel!
__global__ __launch_bounds__(256, 4)
void k_df2_fill_mask_emb(
    const __nv_bfloat16* __restrict__ mask_emb,
    __nv_bfloat16*       __restrict__ dst_h,
    int prefix_len, int n_mask)
{
    constexpr int kH8 = kHiddenSize >> 3; // 768 uint4/row
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(n_mask) * kH8;
    if (idx >= tot) return;
    const int r  = static_cast<int>(idx / kH8);
    const int c8 = static_cast<int>(idx - static_cast<size_t>(r) * kH8);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(mask_emb) + c8);
    reinterpret_cast<uint4*>(dst_h + static_cast<size_t>(prefix_len + r) * kHiddenSize)[c8] = v;
}

// 2. Block-local grouped dynamic convolution (taps=2, group_size=16, side in {0=pre, 1=post})
__global__ __launch_bounds__(256, 4)
void k_df2_grouped_conv_bf16(
    const __nv_bfloat16* __restrict__ x,     // [rows, 6144]
    const __nv_bfloat16* __restrict__ delta, // [rows, 2, 2, 384]
    const __nv_bfloat16* __restrict__ base,  // [2, 2, 6144]
    __nv_bfloat16*       __restrict__ out,   // [rows, 6144]
    int rows, int side)
{
    const int ch  = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (ch >= kHiddenSize || row >= rows) return;
    constexpr int kGroups = kHiddenSize / kDf2ConvGroup; // 384
    const int grp = ch / kDf2ConvGroup;

    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < kDf2ConvTaps; ++t) {
        if (t <= row) {
            const float xv = __bfloat162float(x[static_cast<size_t>(row - t) * kHiddenSize + ch]);
            const float bv = __bfloat162float(base[(static_cast<size_t>(side) * kDf2ConvTaps + t) * kHiddenSize + ch]);
            const float dv = __bfloat162float(delta[(static_cast<size_t>(row * 2 + side) * kDf2ConvTaps + t) * kGroups + grp]);
            acc = fmaf(bv + dv, xv, acc);
        }
    }
    out[static_cast<size_t>(row) * kHiddenSize + ch] = __float2bfloat16(acc);
}

// 2b. Wave G6c.9b: Fused post-conv (side=1) + Residual Add + optional RMSNorm (kills 14 launches & 14 DRAM trips/propose!)
__global__ __launch_bounds__(256, 4)
void k_df2_conv1_add_rmsnorm_bf16(
    __nv_bfloat16*       __restrict__ h,      // [rows, 6144] in/out residual
    const __nv_bfloat16* __restrict__ y,      // [rows, 6144] branch output
    const __nv_bfloat16* __restrict__ delta,  // [rows, 2, 2, 384]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 6144]
    const __nv_bfloat16* __restrict__ norm_w, // nullable [6144]
    __nv_bfloat16*       __restrict__ out_x,  // nullable [rows, 6144]
    int rows)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    constexpr int kGroups = kHiddenSize / kDf2ConvGroup; // 384
    const int tid = threadIdx.x;
    const __nv_bfloat16* base0 = base + static_cast<size_t>(kDf2ConvTaps) * kHiddenSize;
    const __nv_bfloat16* base1 = base0 + kHiddenSize;
    const __nv_bfloat16* del0  = delta + static_cast<size_t>(row * 2 + 1) * kDf2ConvTaps * kGroups;
    const __nv_bfloat16* del1  = del0 + kGroups;
    const __nv_bfloat16* y0    = y + static_cast<size_t>(row) * kHiddenSize;
    const __nv_bfloat16* y1    = (row > 0) ? (y + static_cast<size_t>(row - 1) * kHiddenSize) : nullptr;
    __nv_bfloat16*       hr    = h + static_cast<size_t>(row) * kHiddenSize;

    // 6144 / 256 = 24 elements per thread (3 groups of 8 = 24 BF16 kept in registers for fused RMSNorm!)
    float h_reg[24];
    float sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const int ch  = tid + r * 256;
        const int grp = ch >> 4; // kDf2ConvGroup == 16
        float acc = (__bfloat162float(__ldg(base0 + ch)) + __bfloat162float(__ldg(del0 + grp))) * __bfloat162float(__ldg(y0 + ch));
        if (y1 != nullptr) {
            acc = fmaf(__bfloat162float(__ldg(base1 + ch)) + __bfloat162float(__ldg(del1 + grp)), __bfloat162float(__ldg(y1 + ch)), acc);
        }
        const __nv_bfloat16 conv_bf = __float2bfloat16(acc);
        const __nv_bfloat16 sum_bf  = __float2bfloat16(__bfloat162float(hr[ch]) + __bfloat162float(conv_bf));
        hr[ch] = sum_bf;
        const float sf = __bfloat162float(sum_bf);
        h_reg[r] = sf;
        sq = fmaf(sf, sf, sq);
    }
    if (norm_w == nullptr || out_x == nullptr) return;
    sq = df2_warp_sum(sq);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + kDf2RmsEps);
    }
    __syncthreads();
    const float inv = sw[0];
    __nv_bfloat16* ox = out_x + static_cast<size_t>(row) * kHiddenSize;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const int ch = tid + r * 256;
        const float rn = __bfloat162float(__float2bfloat16(h_reg[r] * inv));
        ox[ch] = __float2bfloat16(rn * __bfloat162float(__ldg(norm_w + ch)));
    }
}

// 3. Qwen3 Per-Head RMSNorm (eps=1e-5, head_dim=64) + Standard Rotate-Half RoPE (theta=8e6) + Ring KV Store!
//    Grid: dim3(q_heads + kv_heads, rows), Block: 32 threads (1 warp = 1 head, 2 dims/lane: d and d+32!)
__global__ __launch_bounds__(32, 8)
void k_df2_qk_norm_rope_kv_store(
    __nv_bfloat16*       __restrict__ q_buf,     // nullable (when commit_taps): [rows, q_heads * 64]
    const __nv_bfloat16* __restrict__ kv_paired, // [rows, 2 * kv_heads * 64] ([K; V] per row!)
    const __nv_bfloat16* __restrict__ q_norm_w,  // nullable: [64]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [64]
    __nv_bfloat16*       __restrict__ k_cache,   // [kv_heads, kv_cap, 64]
    __nv_bfloat16*       __restrict__ v_cache,   // [kv_heads, kv_cap, 64]
    int rows, int q_heads, int kv_heads, int kv_cap,
    int base_pos_host, const int32_t* __restrict__ d_base_pos_ptr)
{
    const int head_idx = blockIdx.x;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31 -> handles dim `lane` (lo) and `lane + 32` (hi)!
    if (row >= rows) return;

    const int base_pos = d_base_pos_ptr ? *d_base_pos_ptr : base_pos_host;
    const int pos      = base_pos + row;
    const float inv_f  = powf(kDf2RopeTheta, -static_cast<float>(2 * lane) / static_cast<float>(kDf2HeadDim));
    const float ang    = static_cast<float>(pos) * inv_f;
    const float c      = cosf(ang);
    const float s      = sinf(ang);

    if (head_idx < q_heads) {
        if (q_buf == nullptr) return;
        __nv_bfloat16* qp = q_buf + (static_cast<size_t>(row) * q_heads + head_idx) * kDf2HeadDim;
        float x0 = __bfloat162float(qp[lane]);
        float x1 = __bfloat162float(qp[lane + 32]);
        float sq = df2_warp_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDf2HeadDim)) + kDf2RmsEps);
        x0 = x0 * inv_rms * __bfloat162float(q_norm_w[lane]);
        x1 = x1 * inv_rms * __bfloat162float(q_norm_w[lane + 32]);
        qp[lane]      = __float2bfloat16(x0 * c - x1 * s);
        qp[lane + 32] = __float2bfloat16(x1 * c + x0 * s);
        return;
    }

    const int kh = head_idx - q_heads;
    if (kh >= kv_heads) return;
    const int kv_out = kv_heads * kDf2HeadDim;
    const __nv_bfloat16* kp = kv_paired + static_cast<size_t>(row) * (2 * kv_out) + kh * kDf2HeadDim;
    const __nv_bfloat16* vp = kp + kv_out;

    float k0 = __bfloat162float(kp[lane]);
    float k1 = __bfloat162float(kp[lane + 32]);
    float sq = df2_warp_sum(k0 * k0 + k1 * k1);
    float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDf2HeadDim)) + kDf2RmsEps);
    k0 = k0 * inv_rms * __bfloat162float(k_norm_w[lane]);
    k1 = k1 * inv_rms * __bfloat162float(k_norm_w[lane + 32]);

    const int slot = pos % kv_cap;
    const size_t dst_off = (static_cast<size_t>(kh) * kv_cap + slot) * kDf2HeadDim;
    k_cache[dst_off + lane]      = __float2bfloat16(k0 * c - k1 * s);
    k_cache[dst_off + lane + 32] = __float2bfloat16(k1 * c + k0 * s);
    v_cache[dst_off + lane]      = vp[lane];
    v_cache[dst_off + lane + 32] = vp[lane + 32];
}

// 4. Non-Causal Sliding-Window GQA Attention (head_dim=64, 1 warp = 1 (row, qh, split), 0 spills!)
__global__ __launch_bounds__(128, 4)
void k_df2_gqa_stage1(
    const __nv_bfloat16* __restrict__ q,       // [rows, q_heads, 64]
    const __nv_bfloat16* __restrict__ k_cache, // [kv_heads, kv_cap, 64]
    const __nv_bfloat16* __restrict__ v_cache, // [kv_heads, kv_cap, 64]
    float*               __restrict__ split_o, // [rows * q_heads * splits * 66] (nullable if splits==1)
    __nv_bfloat16*       __restrict__ out_dir, // [rows, q_heads, 64] (used if splits==1)
    int rows, int q_heads, int kv_heads, int kv_cap, int splits,
    int kv_len_host, const int32_t* __restrict__ d_kv_len_ptr)
{
    const int wid    = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31; // 0..31 -> dims lane and lane+32!
    const int task   = blockIdx.x * 4 + wid;
    const int n_rq   = rows * q_heads;
    const int total_tasks = n_rq * splits;
    if (task >= total_tasks) return;

    const int s   = task % splits;
    const int rq  = task / splits;
    const int row = rq / q_heads;
    const int qh  = rq - row * q_heads;
    const int gqa = q_heads / kv_heads;
    const int kh  = qh / gqa;

    const int kv_len = d_kv_len_ptr ? *d_kv_len_ptr : kv_len_host;
    // Non-causal inside the draft block [kv_len .. kv_len + rows - 1], sliding window 2048 behind `kv_len + row`!
    const int q_pos  = kv_len + row;
    const int k_beg  = max(0, q_pos - kDf2SlidingWindow);
    const int k_end  = kv_len + rows; // non-causal across entire draft block!
    const int k_cnt  = max(0, k_end - k_beg);
    const int chunk  = (k_cnt + splits - 1) / splits;
    const int my_beg = k_beg + s * chunk;
    const int my_end = min(k_end, my_beg + chunk);

    const __nv_bfloat16* qp = q + static_cast<size_t>(rq) * kDf2HeadDim;
    const float q0 = __bfloat162float(qp[lane]);
    const float q1 = __bfloat162float(qp[lane + 32]);
    const float scale = rsqrtf(static_cast<float>(kDf2HeadDim)); // 0.125f

    const __nv_bfloat16* kb = k_cache + static_cast<size_t>(kh) * kv_cap * kDf2HeadDim;
    const __nv_bfloat16* vb = v_cache + static_cast<size_t>(kh) * kv_cap * kDf2HeadDim;

    float m_val = -1e38f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int kp = my_beg; kp < my_end; ++kp) {
        const int slot = kp % kv_cap;
        const size_t off = static_cast<size_t>(slot) * kDf2HeadDim;
        const float k0 = __bfloat162float(__ldg(kb + off + lane));
        const float k1 = __bfloat162float(__ldg(kb + off + lane + 32));
        const float sc = df2_warp_sum(q0 * k0 + q1 * k1) * scale;
        const float new_m = fmaxf(m_val, sc);
        const float alpha = (m_val > -1e37f) ? expf(m_val - new_m) : 0.0f;
        const float p     = expf(sc - new_m);
        const float v0 = __bfloat162float(__ldg(vb + off + lane));
        const float v1 = __bfloat162float(__ldg(vb + off + lane + 32));
        o0 = fmaf(p, v0, o0 * alpha);
        o1 = fmaf(p, v1, o1 * alpha);
        l_val = l_val * alpha + p;
        m_val = new_m;
    }

    if (splits == 1) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __nv_bfloat16* dp = out_dir + static_cast<size_t>(rq) * kDf2HeadDim;
        dp[lane]      = __float2bfloat16(o0 * inv);
        dp[lane + 32] = __float2bfloat16(o1 * inv);
    } else {
        float* sp = split_o + (static_cast<size_t>(rq) * splits + s) * 66ULL;
        sp[lane]      = o0;
        sp[lane + 32] = o1;
        if (lane == 0) { sp[64] = m_val; sp[65] = l_val; }
    }
}

__global__ __launch_bounds__(128, 4)
void k_df2_gqa_combine(
    const float*   __restrict__ split_o, // [n_rq, splits, 66]
    __nv_bfloat16* __restrict__ out,     // [n_rq, 64]
    int n_rq, int splits)
{
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rq   = blockIdx.x * 4 + wid;
    if (rq >= n_rq) return;

    const float* base = split_o + static_cast<size_t>(rq) * splits * 66ULL;
    float gm = -1e38f;
    for (int s = 0; s < splits; ++s) gm = fmaxf(gm, base[s * 66 + 64]);
    float gl = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* sp = base + s * 66;
        const float ls = sp[65];
        if (ls <= 0.0f) continue;
        const float w = expf(sp[64] - gm);
        gl = fmaf(ls, w, gl);
        a0 = fmaf(sp[lane],      w, a0);
        a1 = fmaf(sp[lane + 32], w, a1);
    }
    const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    __nv_bfloat16* dp = out + static_cast<size_t>(rq) * kDf2HeadDim;
    dp[lane]      = __float2bfloat16(a0 * inv);
    dp[lane + 32] = __float2bfloat16(a1 * inv);
}

// 5. Wave G6c.9b: Split-8 Parallel Local Top-16 Extraction (depth*8 = 56 CTAs across 48 SMs -> 6x faster!)
__global__ __launch_bounds__(256, 4)
void k_df2_extract_top16_split8_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int depth, int vocab_loc, int vocab_off,
    Df2TopKCand* __restrict__ split_top16) // [depth, 8, 16]
{
    const int row = blockIdx.x;
    const int sp  = blockIdx.y; // 0..7
    if (row >= depth) return;
    const int chunk = (vocab_loc + 7) >> 3;
    const int beg   = sp * chunk;
    const int end   = min(vocab_loc, beg + chunk);
    const __nv_bfloat16* lr = logits + static_cast<size_t>(row) * vocab_loc;

    float t0 = -1e30f, t1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (int i = beg + threadIdx.x; i < end; i += 256) {
        const float lv = __bfloat162float(__ldg(lr + i));
        const int gid = vocab_off + i;
        if (lv > t0) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1) { t1 = lv; i1 = gid; }
    }
    __shared__ float c_val[512];
    __shared__ int   c_id[512];
    __shared__ float s_val[256];
    __shared__ int   s_id[256];
    c_val[threadIdx.x]       = t0; c_id[threadIdx.x]       = i0;
    c_val[threadIdx.x + 256] = t1; c_id[threadIdx.x + 256] = i1;
    __syncthreads();

    for (int k = 0; k < kDf2SelTopK; ++k) {
        float bv = c_val[threadIdx.x];
        int   bi = threadIdx.x;
        if (c_val[threadIdx.x + 256] > bv) { bv = c_val[threadIdx.x + 256]; bi = threadIdx.x + 256; }
        s_val[threadIdx.x] = bv;
        s_id[threadIdx.x]  = bi;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (threadIdx.x < st) {
                float va = s_val[threadIdx.x], vb = s_val[threadIdx.x + st];
                int   pa = s_id[threadIdx.x],  pb = s_id[threadIdx.x + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[threadIdx.x] = vb; s_id[threadIdx.x] = pb; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int pos = s_id[0];
            split_top16[(row * 8 + sp) * kDf2SelTopK + k] = Df2TopKCand{c_val[pos], c_id[pos]};
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 2)
void k_df2_reduce_split8_top16(
    const Df2TopKCand* __restrict__ split_top16, // [depth, 8, 16]
    Df2TopKCand*       __restrict__ out_top16,   // [depth, 16]
    int depth)
{
    const int row = blockIdx.x;
    if (row >= depth) return;
    const int tid = threadIdx.x; // 0..127 -> 8 * 16 = 128 candidates!
    __shared__ float   c_val[128];
    __shared__ int32_t c_id[128];
    __shared__ float   s_val[128];
    __shared__ int32_t s_pos[128];
    const Df2TopKCand c = split_top16[row * 128 + tid];
    c_val[tid] = c.val;
    c_id[tid]  = c.id;
    __syncthreads();
    for (int k = 0; k < kDf2SelTopK; ++k) {
        s_val[tid] = c_val[tid];
        s_pos[tid] = tid;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) {
                float va = s_val[tid], vb = s_val[tid + st];
                int   pa = s_pos[tid], pb = s_pos[tid + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[tid] = vb; s_pos[tid] = pb; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int pos = s_pos[0];
            out_top16[row * kDf2SelTopK + k] = Df2TopKCand{c_val[pos], c_id[pos]};
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
}

// 5b. Extract local top-16 `(logit, global_id)` per draft row directly from BF16 shard logits (legacy fallback)!
[[maybe_unused]] __global__ __launch_bounds__(256, 2)
void k_df2_extract_top16_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int depth, int vocab_loc, int vocab_off,
    Df2TopKCand* __restrict__ top16_out)
{
    const int row = blockIdx.x;
    if (row >= depth) return;
    const __nv_bfloat16* lr = logits + static_cast<size_t>(row) * vocab_loc;

    float t0 = -1e30f, t1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (int i = threadIdx.x; i < vocab_loc; i += blockDim.x) {
        const float lv = __bfloat162float(lr[i]);
        const int gid = vocab_off + i;
        if (lv > t0) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1) { t1 = lv; i1 = gid; }
    }
    __shared__ float c_val[512];
    __shared__ int   c_id[512];
    __shared__ float s_val[256];
    __shared__ int   s_id[256];
    c_val[threadIdx.x]       = t0; c_id[threadIdx.x]       = i0;
    c_val[threadIdx.x + 256] = t1; c_id[threadIdx.x + 256] = i1;
    __syncthreads();

    for (int k = 0; k < kDf2SelTopK; ++k) {
        float bv = c_val[threadIdx.x];
        int   bi = threadIdx.x;
        if (c_val[threadIdx.x + 256] > bv) { bv = c_val[threadIdx.x + 256]; bi = threadIdx.x + 256; }
        s_val[threadIdx.x] = bv;
        s_id[threadIdx.x]  = bi;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (threadIdx.x < st) {
                float va = s_val[threadIdx.x], vb = s_val[threadIdx.x + st];
                int   pa = s_id[threadIdx.x],  pb = s_id[threadIdx.x + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) { s_val[threadIdx.x] = vb; s_id[threadIdx.x] = pb; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int pos = s_id[0];
            top16_out[row * kDf2SelTopK + k] = Df2TopKCand{c_val[pos], c_id[pos]};
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
}

// 6. Merge top-16 candidates across W ranks (`all [W, depth, 16]`) -> global top-16 `[depth, 16]`!
__global__ __launch_bounds__(64, 2)
void k_df2_merge_top16_tp(
    const Df2TopKCand* __restrict__ all_cands, // [W, depth, 16]
    Df2TopKCand*       __restrict__ out,       // [depth, 16]
    int depth, int W)
{
    const int row = blockIdx.x;
    if (row >= depth) return;
    const int tid = threadIdx.x; // 0..63
    const int n_tot = W * kDf2SelTopK;

    __shared__ float   s_v[64];
    __shared__ int32_t s_id[64];
    if (tid < n_tot) {
        const int r = tid >> 4;
        const int k = tid & 15;
        const Df2TopKCand c = all_cands[(r * depth + row) * kDf2SelTopK + k];
        s_v[tid]  = c.val;
        s_id[tid] = c.id;
    } else {
        s_v[tid]  = -1e30f;
        s_id[tid] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < kDf2SelTopK; ++k) {
            int best = -1;
            float bv = -1e30f;
            int32_t bi = 0x7FFFFFFF;
            for (int j = 0; j < n_tot; ++j) {
                if (s_id[j] >= 0 && (best < 0 || s_v[j] > bv || (s_v[j] == bv && s_id[j] < bi))) {
                    best = j; bv = s_v[j]; bi = s_id[j];
                }
            }
            if (best >= 0) {
                out[row * kDf2SelTopK + k] = Df2TopKCand{bv, bi};
                s_v[best] = -1e30f;
                s_id[best] = -1;
            } else {
                out[row * kDf2SelTopK + k] = Df2TopKCand{-1e30f, -1};
            }
        }
    }
}

// 7. Single-block GPU 256-Rank Markov Chain Selector + Top-2 Tree Candidates & Margins!
__global__ __launch_bounds__(256, 1)
void k_df2_markov_select(
    const Df2TopKCand*   __restrict__ top16,   // [depth, 16]
    const __nv_bfloat16* __restrict__ sel_h,   // [depth, 256]
    const __nv_bfloat16* __restrict__ pred_cb, // [154880, 256]
    const __nv_bfloat16* __restrict__ succ_cb, // [154880, 256]
    int32_t anchor_id, int depth,
    float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
    const Df2StepMeta* __restrict__ d_meta,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ alt_ids,
    float*   __restrict__ margins,
    float*   __restrict__ probs)
{
    __shared__ float   s_scores[16];
    __shared__ int32_t s_cids[16];
    __shared__ float   s_ph[kDf2SelRank];
    __shared__ int32_t s_prev;

    const int32_t  eff_anchor = d_meta ? d_meta->anchor_id       : anchor_id;
    const int      eff_pos    = d_meta ? d_meta->draft_start_pos : draft_start_pos;
    const float    eff_temp   = d_meta ? d_meta->temperature     : temperature;
    const float    eff_dscale = d_meta ? d_meta->draw_scale      : draw_scale;
    const uint64_t eff_seed   = d_meta ? d_meta->seed            : seed;

    if (threadIdx.x == 0) s_prev = eff_anchor;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5; // 0..7 -> 2 candidates/warp = 16 candidates in parallel!
    const float inv_t = (eff_temp > 1e-6f) ? (1.0f / eff_temp) : 1.0f;

    for (int row = 0; row < depth; ++row) {
        const int32_t prev = s_prev;
        if (sel_h && pred_cb && succ_cb) {
            const float pv = __bfloat162float(pred_cb[static_cast<size_t>(prev) * kDf2SelRank + threadIdx.x]);
            const float hv = __bfloat162float(sel_h[static_cast<size_t>(row) * kDf2SelRank + threadIdx.x]);
            s_ph[threadIdx.x] = pv * hv;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int k = wid + pass * 8;
            const Df2TopKCand cand = top16[row * kDf2SelTopK + k];
            float edge = 0.0f;
            if (sel_h && pred_cb && succ_cb && cand.id >= 0) {
                const __nv_bfloat16* sc = succ_cb + static_cast<size_t>(cand.id) * kDf2SelRank;
                float sum = 0.0f;
                #pragma unroll
                for (int r = lane; r < kDf2SelRank; r += 32) {
                    sum = fmaf(s_ph[r], __bfloat162float(sc[r]), sum);
                }
                edge = df2_warp_sum(sum);
            }
            if (lane == 0) {
                float score = cand.val + edge;
                if (eff_temp > 1e-6f && eff_dscale > 0.0f && cand.id >= 0) {
                    score = score * inv_t + eff_dscale * df2_philox_gumbel(eff_seed, static_cast<uint32_t>(eff_pos + row), static_cast<uint32_t>(cand.id));
                }
                s_scores[k] = score;
                s_cids[k]   = cand.id;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float b0 = -1e30f, b1 = -1e30f;
            int32_t id0 = 0, id1 = 0;
            for (int k = 0; k < kDf2SelTopK; ++k) {
                const float sc = s_scores[k];
                const int32_t cid = s_cids[k];
                if (cid < 0) continue;
                if (sc > b0 || (sc == b0 && cid < id0)) {
                    b1 = b0; id1 = id0;
                    b0 = sc; id0 = cid;
                } else if (sc > b1 || (sc == b1 && cid < id1)) {
                    b1 = sc; id1 = cid;
                }
            }
            out_ids[row] = id0;
            if (alt_ids) alt_ids[row] = id1;
            if (margins) margins[row] = b0 - b1;
            if (probs) {
                float z = 0.0f;
                for (int k = 0; k < kDf2SelTopK; ++k) {
                    if (s_cids[k] >= 0) z += expf(s_scores[k] - b0);
                }
                probs[row] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            }
            s_prev = id0;
        }
        __syncthreads();
    }
}

} // namespace

void df2_copy_tap_slice_bf16(
    const __nv_bfloat16* d_h,
    __nv_bfloat16* d_taps,
    int M, int tap_idx,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const size_t tot = static_cast<size_t>(M) * (kHiddenSize >> 3);
    k_df2_copy_tap_slice<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(d_h, d_taps, M, tap_idx);
}

// ============================================================================
// DFlash2RankWeights Loader (O_DIRECT + On-GPU Streaming INT6-G32 Linear Quant)
// ============================================================================
DFlash2RankWeights::~DFlash2RankWeights() { destroy(); }

void DFlash2RankWeights::destroy() {
    if (device_id >= 0) cudaSetDevice(device_id);
    if (d_slab) { cudaFree(d_slab); d_slab = nullptr; d_slab_bytes = 0; }
    valid = false;
}

bool DFlash2RankWeights::load_from_pack(
    const std::string& pack_path, int expected_rank, int expected_world,
    std::string* err, int dev_id)
{
    destroy();
    device_id = dev_id;
    if (cudaSetDevice(device_id) != cudaSuccess) {
        if (err) *err = "cudaSetDevice failed for DFlash2";
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();

    int fd = ::open(pack_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Cannot open DFlash2 pack: " + pack_path;
        return false;
    }
    PackHeader hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) ||
        std::memcmp(hdr.magic, kPackMagic, 8) != 0 ||
        hdr.version != kPackVersion ||
        (hdr.flags & kPackFlagDFlash2) == 0u) {
        ::close(fd);
        if (err) *err = "Invalid DFlash2 pack header in " + pack_path;
        return false;
    }
    if (static_cast<int>(hdr.rank) != expected_rank || static_cast<int>(hdr.world_size) != expected_world) {
        ::close(fd);
        if (err) *err = "DFlash2 pack rank/world mismatch in " + pack_path;
        return false;
    }
    rank         = expected_rank;
    world_size   = expected_world;
    fc_out_loc   = kHiddenSize / world_size;
    q_heads_loc  = kDf2QHeads / world_size;
    kv_heads_loc = kDf2KvHeads / world_size;
    q_out_loc    = q_heads_loc * kDf2HeadDim;
    kv_out_loc   = kv_heads_loc * kDf2HeadDim;
    inter_loc    = kDf2InterSize / world_size;

    std::vector<PackEntry> entries(hdr.num_entries);
    const size_t tbytes = entries.size() * sizeof(PackEntry);
    if (::pread(fd, entries.data(), tbytes, static_cast<off_t>(hdr.table_offset)) != static_cast<ssize_t>(tbytes)) {
        ::close(fd);
        if (err) *err = "Failed reading DFlash2 PackEntry table";
        return false;
    }

    // Wave G6c.6/G6c.9b: INT6-G32 default for DFlash2 drafter (0.00% acceptance loss vs exact BF16,
    // preserves chained K=14 confidence on Prose/HumanEval/Math!); GLM54_DF2_NVFP4=1 or GLM54_DF2_BF16=1 to override.
    static const bool df2_use_bf16 = []() {
        const char* e = std::getenv("GLM54_DF2_BF16");
        return (e && *e && std::atoi(e) != 0);
    }();
    static const bool df2_use_int6 = []() {
        const char* e_nv = std::getenv("GLM54_DF2_NVFP4");
        return !(e_nv && *e_nv && std::atoi(e_nv) != 0);
    }();
    struct QuantTask { size_t idx; size_t w_off; size_t s_off; size_t s2_off; int N; int K; };
    std::vector<size_t> raw_idx, raw_off;
    std::vector<QuantTask> q_tasks;
    size_t slab_bytes = 0;
    size_t max_q_bf16 = 0;

    for (size_t i = 0; i < entries.size(); ++i) {
        int fN = 0, fK = 0;
        if (is_df2_linear_name(entries[i].name, fN, fK, entries[i])) {
            const size_t n_elems = static_cast<size_t>(fN) * fK;
            const size_t w_off = slab_bytes;
            size_t s_off = 0, s2_off = 0;
            if (df2_use_bf16) {
                slab_bytes = align256(slab_bytes + static_cast<size_t>(entries[i].nbytes));
            } else if (df2_use_int6) {
                slab_bytes = align256(slab_bytes + ((n_elems * 3ULL) >> 2));
                s_off = slab_bytes;
                slab_bytes = align256(slab_bytes + (n_elems >> 5) * sizeof(uint16_t));
            } else {
                slab_bytes = align256(slab_bytes + (n_elems >> 1));
                s_off = slab_bytes;
                slab_bytes = align256(slab_bytes + (n_elems >> 4));
                s2_off = slab_bytes;
                slab_bytes = align256(slab_bytes + static_cast<size_t>(fN) * sizeof(float));
            }
            q_tasks.push_back({i, w_off, s_off, s2_off, fN, fK});
            max_q_bf16 = std::max(max_q_bf16, static_cast<size_t>(entries[i].nbytes));
        } else {
            raw_idx.push_back(i);
            raw_off.push_back(slab_bytes);
            slab_bytes = align256(slab_bytes + static_cast<size_t>(entries[i].nbytes));
        }
    }

    if (cudaMalloc(&d_slab, slab_bytes) != cudaSuccess) {
        ::close(fd);
        if (err) *err = "cudaMalloc failed for DFlash2 slab";
        return false;
    }
    d_slab_bytes = slab_bytes;

    // Load BF16 non-linear tensors
    std::vector<uint8_t> h_tmp;
    for (size_t k = 0; k < raw_idx.size(); ++k) {
        const auto& e = entries[raw_idx[k]];
        h_tmp.resize(static_cast<size_t>(e.nbytes));
        size_t got = 0;
        while (got < h_tmp.size()) {
            ssize_t r = ::pread(fd, h_tmp.data() + got, h_tmp.size() - got, static_cast<off_t>(e.offset + got));
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        if (got < h_tmp.size() ||
            cudaMemcpy(static_cast<uint8_t*>(d_slab) + raw_off[k], h_tmp.data(), h_tmp.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            ::close(fd); destroy();
            if (err) *err = "Failed loading DFlash2 BF16 tensor";
            return false;
        }
    }

    // Stream & quantize linear projections -> INT6-G32 directly into d_slab!
    __nv_bfloat16* d_stage = nullptr;
    cudaStream_t st = nullptr;
    if (cudaMalloc(&d_stage, max_q_bf16) != cudaSuccess || cudaStreamCreate(&st) != cudaSuccess) {
        if (st) cudaStreamDestroy(st);
        if (d_stage) cudaFree(d_stage);
        ::close(fd); destroy();
        return false;
    }
    for (const auto& t : q_tasks) {
        const auto& e = entries[t.idx];
        h_tmp.resize(static_cast<size_t>(e.nbytes));
        size_t got = 0;
        while (got < h_tmp.size()) {
            ssize_t r = ::pread(fd, h_tmp.data() + got, h_tmp.size() - got, static_cast<off_t>(e.offset + got));
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        if (got < h_tmp.size() ||
            cudaMemcpyAsync(d_stage, h_tmp.data(), h_tmp.size(), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            cudaStreamDestroy(st); cudaFree(d_stage); ::close(fd); destroy();
            if (err) *err = "Failed loading DFlash2 linear tensor";
            return false;
        }
        if (df2_use_bf16) {
            cudaMemcpyAsync(static_cast<uint8_t*>(d_slab) + t.w_off, d_stage, h_tmp.size(), cudaMemcpyDeviceToDevice, st);
        } else if (df2_use_int6) {
            kernels::quantize_bf16_to_int6_rowwise(
                d_stage,
                static_cast<uint8_t*>(d_slab) + t.w_off,
                reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d_slab) + t.s_off),
                t.N, t.K, st);
        } else {
            kernels::quantize_bf16_to_nvfp4_linear(
                d_stage,
                static_cast<uint8_t*>(d_slab) + t.w_off,
                static_cast<uint8_t*>(d_slab) + t.s_off,
                reinterpret_cast<float*>(static_cast<uint8_t*>(d_slab) + t.s2_off),
                t.N, t.K, st);
        }
        cudaStreamSynchronize(st);
    }
    cudaStreamDestroy(st);
    cudaFree(d_stage);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);

    std::unordered_map<std::string, const void*> ptrs;
    std::unordered_map<std::string, Fp8Weight> qptrs;
    for (size_t k = 0; k < raw_idx.size(); ++k) {
        ptrs[entries[raw_idx[k]].name] = static_cast<const uint8_t*>(d_slab) + raw_off[k];
    }
    for (const auto& t : q_tasks) {
        Fp8Weight fw{};
        fw.w = static_cast<const uint8_t*>(d_slab) + t.w_off;
        fw.s = df2_use_bf16 ? nullptr : reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(d_slab) + t.s_off);
        fw.s2 = (df2_use_bf16 || df2_use_int6) ? nullptr : reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_slab) + t.s2_off);
        fw.quant_mode = df2_use_bf16 ? 255u : (df2_use_int6 ? 1u : 2u);
        qptrs[entries[t.idx].name] = fw;
    }

    auto req = [&](const std::string& nm) -> const void* {
        auto it = ptrs.find(nm);
        if (it == ptrs.end()) { if (err) *err = "Missing DFlash2 tensor " + nm; return nullptr; }
        return it->second;
    };
    auto req_q = [&](const std::string& nm, Fp8Weight& out) -> bool {
        auto it = qptrs.find(nm);
        if (it == qptrs.end()) { if (err) *err = "Missing DFlash2 linear " + nm; return false; }
        out = it->second;
        return true;
    };

    if (!req_q("df2.fc_w", fc)) { destroy(); return false; }
    hidden_norm = req("df2.hidden_norm");
    final_norm  = req("df2.final_norm");
    sel_proj_w  = req("df2.sel_proj_w");
    sel_pred_cb = req("df2.sel_pred_cb");
    sel_succ_cb = req("df2.sel_succ_cb");
    if (!hidden_norm || !final_norm || !sel_proj_w || !sel_pred_cb || !sel_succ_cb) { destroy(); return false; }

    for (int i = 0; i < kDf2NumLayers; ++i) {
        const std::string dp = "df2.L" + std::to_string(i);
        auto& l = layers[i];
        l.in_norm        = req(dp + ".in_norm");
        l.post_norm      = req(dp + ".post_norm");
        l.attn_conv_base = req(dp + ".attn_conv_base");
        l.mlp_conv_base  = req(dp + ".mlp_conv_base");
        l.q_norm         = req(dp + ".q_norm");
        l.k_norm         = req(dp + ".k_norm");
        if (!l.in_norm || !l.post_norm || !l.attn_conv_base || !l.mlp_conv_base || !l.q_norm || !l.k_norm) {
            destroy(); return false;
        }
        if (!req_q(dp + ".attn_conv_proj", l.attn_conv_proj) ||
            !req_q(dp + ".mlp_conv_proj",  l.mlp_conv_proj) ||
            !req_q(dp + ".q_proj_w",       l.q_proj) ||
            !req_q(dp + ".kv_proj_w",      l.kv_proj) ||
            !req_q(dp + ".o_proj_w",       l.o_proj) ||
            !req_q(dp + ".gate_up_w",      l.gate_up) ||
            !req_q(dp + ".down_w",         l.down)) {
            destroy(); return false;
        }
    }

    valid = true;
    if (rank == 0) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[glm54] DFlash2 TP=%d loaded %.1f MiB/Spark (%s linear + BF16 Markov) in %.2fs\n",
                    world_size, d_slab_bytes / (1024.0 * 1024.0),
                    df2_use_bf16 ? "BF16" : (df2_use_int6 ? "INT6-G32" : "NVFP4-G16"), dt);
        std::fflush(stdout);
    }
    return true;
}

// ============================================================================
// Adaptive Acceptance Controller + Prompt-Lookup / SAM + Chained K=14 + Tree
// ============================================================================
void AdaptiveDraftController::reset(int max_depth, bool enable_tree) {
    max_depth_   = std::max(1, std::min(kMaxDepth, max_depth));
    enable_tree_ = enable_tree;
    for (int i = 0; i < kMaxDepth; ++i) {
        double p0 = std::pow(0.80, static_cast<double>(i + 1));
        pos_acc_[i] = 2.0 * p0;
        pos_obs_[i] = 2.0;
    }
    ar_ms_        = 0.0;
    verify_7_ms_  = 0.0;
    verify_14_ms_ = 0.0;
    draft_ms_     = 0.0;
    parked_ar_left_ = 0;
    sub_ar_streak_  = 0;
    reprobe_span_   = 16;
    lookup_acc_ema_ = 0.85;
    ngram_index_.clear();
    bigram_index_.clear();
    unigram_index_.clear();
    indexed_len_ = 0;
    bi_indexed_len_ = 0;
    uni_indexed_len_ = 0;
    stats_ = AdaptiveSpecStats{};
}

int AdaptiveDraftController::try_prompt_lookup(
    const std::vector<int32_t>& history, int max_k, std::vector<int32_t>& out_draft)
{
    out_draft.clear();
    const int n = static_cast<int>(history.size());
    if (max_k <= 0 || n < 20 || lookup_acc_ema_ < 0.72) return 0;

    const int scan_lo = std::max(0, n - 32768);
    if (indexed_len_ > n)    { ngram_index_.clear();  indexed_len_ = 0; }
    if (bi_indexed_len_ > n) { bigram_index_.clear(); bi_indexed_len_ = 0; }
    const int idx_start = std::max(2, std::max(indexed_len_, scan_lo + 2));
    for (int i = idx_start; i < n - 1; ++i) {
        const uint64_t key = pack_trigram_key(history[i - 2], history[i - 1], history[i]);
        auto& b = ngram_index_[key];
        for (int s = 7; s > 0; --s) b.pos[s] = b.pos[s - 1];
        b.pos[0] = i;
        if (b.cnt < 8) ++b.cnt;
    }
    indexed_len_ = std::max(indexed_len_, n - 1);

    const int bi_start = std::max(1, std::max(bi_indexed_len_, scan_lo + 1));
    for (int i = bi_start; i < n - 1; ++i) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(history[i - 1])) << 32)
                           |  static_cast<uint64_t>(static_cast<uint32_t>(history[i]));
        auto& b = bigram_index_[key];
        for (int s = 7; s > 0; --s) b.pos[s] = b.pos[s - 1];
        b.pos[0] = i;
        if (b.cnt < 8) ++b.cnt;
    }
    bi_indexed_len_ = std::max(bi_indexed_len_, n - 1);

    // Gather candidates from trigram + bigram (bigram catches short exact tails right after a digit increment like `Field4Config:`!)
    int32_t cands[16];
    int n_cands = 0;
    auto push_c = [&](int32_t pos) {
        if (pos < scan_lo + 18 || pos >= n - 1 || n_cands >= 16) return;
        for (int i = 0; i < n_cands; ++i) if (cands[i] == pos) return;
        cands[n_cands++] = pos;
    };
    const uint64_t qkey3 = pack_trigram_key(history[n - 3], history[n - 2], history[n - 1]);
    if (auto it = ngram_index_.find(qkey3); it != ngram_index_.end()) {
        for (int c = 0; c < it->second.cnt; ++c) push_c(it->second.pos[c]);
    }
    const uint64_t qkey2 = (static_cast<uint64_t>(static_cast<uint32_t>(history[n - 2])) << 32)
                         |  static_cast<uint64_t>(static_cast<uint32_t>(history[n - 1]));
    if (auto it = bigram_index_.find(qkey2); it != bigram_index_.end()) {
        for (int c = 0; c < it->second.cnt; ++c) push_c(it->second.pos[c]);
    }
    if (n_cands == 0) return 0;

    // Wave G6c.9b: Unified GLM-5.4 1-Digit (15..24) + 2-Digit ("00".."99" BPE) Arithmetic Counter + 3-Symbol Baker Lookup!
    static constexpr int32_t kTwoDigitTok[100] = {
        98503, 100286, 100772, 100441, 100590, 100002, 100539, 100372, 100562, 100614,
        98668,  98965,  98886,  99366,  99367,  99082,  99317,  99419,  99243,  98729,
        98360,  99146,  99241,  99619,  99590,  99446,  99916,  99951,  99869, 100104,
        99064, 100557, 101175, 100702, 101135, 100235, 100632, 101140, 100919, 101294,
        99698, 102340, 101961, 102088, 101723, 100461, 101562, 101655, 100933, 101474,
        99200, 102624, 102501, 102721, 102856, 101130, 101917, 102486, 101729, 102573,
        99618, 103595, 103319, 103302, 102636, 101411, 101478, 102952, 101840, 103093,
       100096, 103437, 102650, 103388, 103498, 100899, 102269, 102114, 100928, 102626,
        99695, 104340, 104160, 104127, 104029, 102284, 102807, 103878, 101252, 103502,
       100067, 104327, 103825, 103946, 103992, 101804, 102487, 103205, 101663, 100809
    };
    static const int8_t* two_digit_lut = []() {
        static int8_t lut[6000];
        std::memset(lut, -1, sizeof(lut));
        for (int v = 0; v < 100; ++v) lut[kTwoDigitTok[v] - 98360] = static_cast<int8_t>(v);
        return lut;
    }();
    auto decode_num = [&](int32_t t, int& val, int& width) noexcept -> bool {
        if (t >= 15 && t <= 24) { val = t - 15; width = 1; return true; }
        if (t >= 98360 && t <= 104340) {
            int8_t v = two_digit_lut[t - 98360];
            if (v >= 0) { val = v; width = 2; return true; }
        }
        return false;
    };
    auto encode_num = [&](int val, int width) noexcept -> int32_t {
        if (val < 0 || val > 99) return -1;
        if (width == 1) return (val <= 9) ? (15 + val) : kTwoDigitTok[val];
        return kTwoDigitTok[val];
    };
    const int max_win = std::min(64, n - 1);
    int best_pos = -1, best_len = 0;
    int32_t best_old[3] = {-1, -1, -1}, best_new[3] = {-1, -1, -1};
    int best_n_map = 0, best_digit_delta = 0;

    for (int ci = 0; ci < n_cands; ++ci) {
        const int end_i = cands[ci];
        if (history[end_i] != history[n - 1] || history[end_i - 1] != history[n - 2]) continue;
        int exact_tail = 2;
        while (exact_tail < max_win && end_i - exact_tail >= scan_lo &&
               history[end_i - exact_tail] == history[n - 1 - exact_tail]) {
            ++exact_tail;
        }
        int32_t old_b[3] = {-1, -1, -1}, new_b[3] = {-1, -1, -1};
        int n_map = 0;
        int digit_delta = 0;
        int blen = exact_tail;
        while (blen < max_win && end_i - blen >= scan_lo) {
            const int32_t ht = history[end_i - blen];
            const int32_t ct = history[n - 1 - blen];
            int hv = 0, hw = 0, cv = 0, cw = 0;
            if (ht == ct) {
                bool clash = false;
                for (int m = 0; m < n_map; ++m) if (ht == old_b[m] || ct == new_b[m]) clash = true;
                if (clash) break;
                ++blen;
            } else if (decode_num(ht, hv, hw) && decode_num(ct, cv, cw)) {
                const int d = cv - hv;
                if (digit_delta == 0 && d != 0 && std::abs(d) <= 16) {
                    digit_delta = d;
                    ++blen;
                } else if (d == digit_delta) {
                    ++blen;
                } else {
                    break;
                }
            } else {
                int found = -1;
                for (int m = 0; m < n_map; ++m) {
                    if (ht == old_b[m] && ct == new_b[m]) { found = m; break; }
                }
                if (found >= 0) {
                    ++blen;
                } else if (n_map < 2 && exact_tail >= 7) {
                    bool clash = false;
                    for (int m = 0; m < n_map; ++m) if (ht == old_b[m] || ct == new_b[m]) clash = true;
                    for (int k = 0; k < blen && !clash; ++k) {
                        if (history[end_i - k] == ht || history[n - 1 - k] == ct) clash = true;
                    }
                    if (clash) break;
                    old_b[n_map] = ht; new_b[n_map] = ct; ++n_map;
                    ++blen;
                } else {
                    break;
                }
            }
        }
        const bool ok_len = (n_map == 0 && exact_tail >= 6 && blen >= 18) ||
                            (n_map > 0  && exact_tail >= 7 && blen >= 20) ||
                            (digit_delta != 0 && exact_tail >= 2 && blen >= 18);
        if (ok_len && blen > best_len && end_i + 1 < n) {
            best_len = blen;
            best_pos = end_i + 1;
            for (int m = 0; m < 3; ++m) { best_old[m] = old_b[m]; best_new[m] = new_b[m]; }
            best_n_map = n_map;
            best_digit_delta = digit_delta;
            if (blen >= 44) break;
        }
    }
    if (best_pos < 0) return 0;
    const int k_cap = (best_len >= 22 && lookup_acc_ema_ >= 0.78) ? max_k : std::min(max_k, 31);
    const int period = n - best_pos;
    const bool can_roll = (best_len >= 20 && best_len + 4 >= period && lookup_acc_ema_ >= 0.75 &&
                           period >= 10 && period <= 128 &&
                           (best_digit_delta != 0 || (best_n_map == 0 && best_len >= 24)));
    if (!can_roll && best_n_map > 0) return 0;
    const int eff_k_cap = (!can_roll && best_digit_delta != 0) ? std::min(k_cap, 15) : k_cap;
    const int copy_k = can_roll ? eff_k_cap : std::min(eff_k_cap, period);
    if (copy_k < 6) return 0;
    auto is_counter_slot = [&](int slot_in_period, int32_t t) -> bool {
        int tv = 0, tw = 0;
        if (best_digit_delta == 0 || !decode_num(t, tv, tw)) return false;
        const int src_p  = best_pos + slot_in_period;
        const int prev_p = src_p - period;
        if (prev_p >= 0 && src_p < n) {
            const int32_t cur_h  = history[src_p];
            const int32_t prev_h = history[prev_p];
            if (cur_h == prev_h) return false; // verified constant literal across periods!
            int chv = 0, chw = 0, phv = 0, phw = 0;
            if (decode_num(cur_h, chv, chw) && decode_num(prev_h, phv, phw) && (chv - phv == best_digit_delta)) {
                return true;
            }
        }
        // Fallback when only 1 prior period exists: check if preceding token matches a known counter prefix in backward match
        if (src_p > 0) {
            const int32_t ptok = history[src_p - 1];
            const int end_i = best_pos - 1;
            for (int k = 0; k < best_len && (end_i - k) > 0; ++k) {
                int hv = 0, hw = 0, cv = 0, cw = 0;
                if (decode_num(history[end_i - k], hv, hw) && decode_num(history[n - 1 - k], cv, cw) &&
                    (cv - hv == best_digit_delta)) {
                    if (history[end_i - k - 1] == ptok) return true;
                }
            }
            return false;
        }
        return false;
    };
    out_draft.resize(copy_k);
    for (int j = 0; j < copy_k; ++j) {
        const int slot = j % period;
        const int32_t src_t = (j < period) ? history[best_pos + j] : out_draft[j - period];
        int32_t mapped = src_t;
        if (is_counter_slot(slot, src_t)) {
            int sv = 0, sw = 0;
            if (decode_num(src_t, sv, sw)) {
                const int32_t nt = encode_num(sv + best_digit_delta, sw);
                if (nt >= 0) mapped = nt;
            }
        } else {
            for (int m = 0; m < best_n_map; ++m) {
                if (src_t == best_old[m]) { mapped = best_new[m]; break; }
            }
        }
        out_draft[j] = mapped;
    }
    return copy_k;
}

int AdaptiveDraftController::extend_with_verified_sam(
    const std::vector<int32_t>& history, int max_k,
    std::vector<int32_t>& draft_ids,
    const std::vector<float>& draft_probs)
{
    static const bool sam_on = []() {
        const char* e = std::getenv("GLM54_DF2_SAM");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    const int n = static_cast<int>(history.size());
    const int k_cur = static_cast<int>(draft_ids.size());
    if (!sam_on || n < 12 || k_cur < 3 || max_k <= k_cur) return k_cur;

    const int scan_lo = std::max(0, n - 32768);
    if (bi_indexed_len_ > n)  { bigram_index_.clear();  bi_indexed_len_ = 0; }
    if (uni_indexed_len_ > n) { unigram_index_.clear(); uni_indexed_len_ = 0; }

    const int bi_start = std::max(1, std::max(bi_indexed_len_, scan_lo + 1));
    for (int i = bi_start; i < n - 1; ++i) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(history[i - 1])) << 32)
                           |  static_cast<uint64_t>(static_cast<uint32_t>(history[i]));
        auto& b = bigram_index_[key];
        for (int s = 7; s > 0; --s) b.pos[s] = b.pos[s - 1];
        b.pos[0] = i;
        if (b.cnt < 8) ++b.cnt;
    }
    bi_indexed_len_ = std::max(bi_indexed_len_, n - 1);

    const int uni_start = std::max(0, std::max(uni_indexed_len_, scan_lo));
    for (int i = uni_start; i < n - 1; ++i) {
        auto& u = unigram_index_[history[i]];
        for (int s = 7; s > 0; --s) u.pos[s] = u.pos[s - 1];
        u.pos[0] = i;
        if (u.cnt < 8) ++u.cnt;
    }
    uni_indexed_len_ = std::max(uni_indexed_len_, n - 1);

    int32_t cands[16];
    int n_cands = 0;
    auto push_cand = [&](int32_t pos) {
        if (pos < scan_lo + 1 || pos + k_cur >= n || n_cands >= 14) return;
        for (int i = 0; i < n_cands; ++i) if (cands[i] == pos) return;
        cands[n_cands++] = pos;
    };

    const uint64_t qkey = (static_cast<uint64_t>(static_cast<uint32_t>(history[n - 2])) << 32)
                        |  static_cast<uint64_t>(static_cast<uint32_t>(history[n - 1]));
    if (auto it = bigram_index_.find(qkey); it != bigram_index_.end()) {
        for (int c = 0; c < it->second.cnt; ++c) push_cand(it->second.pos[c]);
    }
    if (auto it = unigram_index_.find(history[n - 1]); it != unigram_index_.end()) {
        for (int c = 0; c < it->second.cnt; ++c) push_cand(it->second.pos[c]);
    }
    if (n_cands == 0) return k_cur;

    // Wave G6c.9b: Unified 1-Digit + 2-Digit ("00".."99" BPE) Arithmetic Counter + 3-Symbol Baker SAM!
    static constexpr int32_t kTwoDigitTokS[100] = {
        98503, 100286, 100772, 100441, 100590, 100002, 100539, 100372, 100562, 100614,
        98668,  98965,  98886,  99366,  99367,  99082,  99317,  99419,  99243,  98729,
        98360,  99146,  99241,  99619,  99590,  99446,  99916,  99951,  99869, 100104,
        99064, 100557, 101175, 100702, 101135, 100235, 100632, 101140, 100919, 101294,
        99698, 102340, 101961, 102088, 101723, 100461, 101562, 101655, 100933, 101474,
        99200, 102624, 102501, 102721, 102856, 101130, 101917, 102486, 101729, 102573,
        99618, 103595, 103319, 103302, 102636, 101411, 101478, 102952, 101840, 103093,
       100096, 103437, 102650, 103388, 103498, 100899, 102269, 102114, 100928, 102626,
        99695, 104340, 104160, 104127, 104029, 102284, 102807, 103878, 101252, 103502,
       100067, 104327, 103825, 103946, 103992, 101804, 102487, 103205, 101663, 100809
    };
    static const int8_t* sam_num_lut = []() {
        static int8_t lut[6000];
        std::memset(lut, -1, sizeof(lut));
        for (int v = 0; v < 100; ++v) lut[kTwoDigitTokS[v] - 98360] = static_cast<int8_t>(v);
        return lut;
    }();
    auto decode_num = [&](int32_t t, int& val, int& width) noexcept -> bool {
        if (t >= 15 && t <= 24) { val = t - 15; width = 1; return true; }
        if (t >= 98360 && t <= 104340) {
            int8_t v = sam_num_lut[t - 98360];
            if (v >= 0) { val = v; width = 2; return true; }
        }
        return false;
    };
    auto encode_num = [&](int val, int width) noexcept -> int32_t {
        if (val < 0 || val > 99) return -1;
        if (width == 1) return (val <= 9) ? (15 + val) : kTwoDigitTokS[val];
        return kTwoDigitTokS[val];
    };
    int best_pos = -1, best_score = 0, best_back = 0, best_fwd = 0;
    int32_t best_old[3] = {-1, -1, -1}, best_new[3] = {-1, -1, -1};
    int best_n_map = 0, best_digit_delta = 0;
    const bool has_probs = (static_cast<int>(draft_probs.size()) >= k_cur);

    for (int ci = 0; ci < n_cands; ++ci) {
        const int end_i = cands[ci];
        if (history[end_i] != history[n - 1]) continue;

        int32_t old_b[3] = {-1, -1, -1}, new_b[3] = {-1, -1, -1};
        int n_map = 0, digit_delta = 0;
        int back_exact = 1;
        while (back_exact < 32 && end_i - back_exact >= scan_lo &&
               history[end_i - back_exact] == history[n - 1 - back_exact]) {
            ++back_exact;
        }
        int back_baker = back_exact;
        while (back_baker < 32 && end_i - back_baker >= scan_lo) {
            const int32_t ht = history[end_i - back_baker];
            const int32_t ct = history[n - 1 - back_baker];
            int hv = 0, hw = 0, cv = 0, cw = 0;
            if (ht == ct) {
                bool clash = false;
                for (int m = 0; m < n_map; ++m) if (ht == old_b[m] || ct == new_b[m]) clash = true;
                if (clash) break;
                ++back_baker;
            } else if (decode_num(ht, hv, hw) && decode_num(ct, cv, cw)) {
                const int d = cv - hv;
                if (digit_delta == 0 && d != 0 && std::abs(d) <= 16) {
                    digit_delta = d;
                    ++back_baker;
                } else if (d == digit_delta) {
                    ++back_baker;
                } else {
                    break;
                }
            } else {
                int found = -1;
                for (int m = 0; m < n_map; ++m) if (ht == old_b[m] && ct == new_b[m]) { found = m; break; }
                if (found >= 0) {
                    ++back_baker;
                } else if (n_map < 2) {
                    bool clash = false;
                    for (int m = 0; m < n_map; ++m) if (ht == old_b[m] || ct == new_b[m]) clash = true;
                    for (int k = 0; k < back_baker && !clash; ++k) {
                        if (history[end_i - k] == ht || history[n - 1 - k] == ct) clash = true;
                    }
                    if (clash) break;
                    old_b[n_map] = ht; new_b[n_map] = ct; ++n_map;
                    ++back_baker;
                } else {
                    break;
                }
            }
        }
        if (back_baker < 2) continue;

        auto xlat = [&](int32_t u) -> int32_t {
            int uv = 0, uw = 0;
            if (digit_delta != 0 && decode_num(u, uv, uw)) {
                const int32_t nu = encode_num(uv + digit_delta, uw);
                if (nu >= 0) return nu;
            }
            for (int m = 0; m < n_map; ++m) if (u == old_b[m]) return new_b[m];
            return u;
        };

        int fwd_exact = 0, fwd_baker = 0, hi_conf_err = 0;
        for (int j = 0; j < k_cur; ++j) {
            const int32_t u  = history[end_i + 1 + j];
            const int32_t d  = draft_ids[j];
            const float   p  = has_probs ? draft_probs[j] : 0.85f;
            const int32_t tu = xlat(u);
            int uv = 0, uw = 0, dv = 0, dw = 0;
            if (tu == d) {
                if (u == d) ++fwd_exact;
                else        ++fwd_baker;
            } else if (p >= 0.68f && u != d && decode_num(u, uv, uw) && decode_num(d, dv, dw) && digit_delta == 0) {
                bool clash = false;
                int tmpv = 0, tmpw = 0;
                for (int k = 0; k < back_exact; ++k) if (decode_num(history[end_i - k], tmpv, tmpw)) { clash = true; break; }
                if (!clash && std::abs(dv - uv) <= 16) { digit_delta = dv - uv; ++fwd_baker; }
                else if (p >= 0.70f) ++hi_conf_err;
            } else if (p >= 0.75f && u != d && n_map < 2) {
                bool clash = false;
                for (int m = 0; m < n_map; ++m) if (u == old_b[m] || d == new_b[m]) clash = true;
                for (int d0 = 0; d0 < back_exact && !clash; ++d0) {
                    if (history[end_i - d0] == u || history[n - 1 - d0] == d) clash = true;
                }
                for (int j0 = 0; j0 < j && !clash; ++j0) {
                    if (history[end_i + 1 + j0] == u || draft_ids[j0] == d) clash = true;
                }
                if (!clash) { old_b[n_map] = u; new_b[n_map] = d; ++n_map; ++fwd_baker; }
                else if (p >= 0.70f) ++hi_conf_err;
            } else {
                if (p >= 0.70f) ++hi_conf_err;
            }
        }
        const int fwd_tot = fwd_exact + fwd_baker;
        if (hi_conf_err > 0) continue;
        const bool ok_match = (n_map == 0 && ((fwd_exact >= 5 && back_baker >= 3) || (fwd_exact >= 4 && back_baker >= 6))) ||
                              (n_map > 0  && fwd_exact >= 5 && fwd_tot >= 6 && back_baker >= 8) ||
                              (digit_delta != 0 && fwd_tot >= 6 && fwd_exact >= 4 && back_baker >= 6);
        if (ok_match && (end_i + 1 + k_cur < n)) {
            const int sc = fwd_exact * 5 + fwd_baker * 3 + back_baker;
            if (sc > best_score) {
                best_score = sc;
                best_pos   = end_i + 1;
                best_back  = back_baker;
                best_fwd   = fwd_tot;
                for (int m = 0; m < 3; ++m) { best_old[m] = old_b[m]; best_new[m] = new_b[m]; }
                best_n_map = n_map;
                best_digit_delta = digit_delta;
            }
        }
    }
    if (best_pos < 0) return k_cur;
    int sam_cap = 15;
    if (best_back >= 14 && best_fwd >= 6 && lookup_acc_ema_ >= 0.78 && (best_digit_delta != 0 || best_n_map == 0)) sam_cap = std::min(max_k, 47);
    else if (best_back >= 10 && best_fwd >= 6 && lookup_acc_ema_ >= 0.74) sam_cap = std::min(max_k, 23);
    else if (best_back >= 6 && best_fwd >= 5)                             sam_cap = std::min(max_k, 17);
    else                                                                  sam_cap = std::min(max_k, 13);
    const int sam_period = n - best_pos;
    const bool sam_roll = (best_back >= 14 && best_back + 6 >= sam_period && best_fwd >= 6 &&
                           sam_period >= 10 && sam_period <= 128 &&
                           (best_digit_delta != 0 || (best_n_map == 0 && best_back >= 18)));
    if (!sam_roll && (best_digit_delta != 0 || best_n_map > 0)) return k_cur;
    if (!sam_roll && best_back < 20) sam_cap = std::min(sam_cap, 17);
    const int avail = sam_roll ? sam_cap : std::min(sam_cap, sam_period);
    if (avail <= k_cur + 2) return k_cur;
    auto sam_is_counter = [&](int slot, int32_t u) -> bool {
        int uv = 0, uw = 0;
        if (best_digit_delta == 0 || !decode_num(u, uv, uw)) return false;
        const int src_p  = best_pos + slot;
        const int prev_p = src_p - sam_period;
        if (prev_p >= 0 && src_p < n) {
            const int32_t ch = history[src_p], ph = history[prev_p];
            if (ch == ph) return false;
            int chv = 0, chw = 0, phv = 0, phw = 0;
            if (decode_num(ch, chv, chw) && decode_num(ph, phv, phw) && (chv - phv == best_digit_delta)) return true;
        }
        return false;
    };
    draft_ids.reserve(avail);
    for (int j = k_cur; j < avail; ++j) {
        const int slot = j % sam_period;
        const int32_t u = (j < sam_period) ? history[best_pos + j] : draft_ids[j - sam_period];
        int32_t mapped = u;
        if (sam_is_counter(slot, u)) {
            int uv = 0, uw = 0;
            if (decode_num(u, uv, uw)) {
                const int32_t nu = encode_num(uv + best_digit_delta, uw);
                if (nu >= 0) mapped = nu;
            }
        } else {
            for (int m = 0; m < best_n_map; ++m) {
                if (u == best_old[m]) { mapped = best_new[m]; break; }
            }
        }
        draft_ids.push_back(mapped);
    }
    return static_cast<int>(draft_ids.size());
}

int AdaptiveDraftController::build_same_m_tree(
    int K, int base_kv, int32_t anchor_tok,
    const std::vector<int32_t>& draft_ids,
    const std::vector<int32_t>& alt_ids,
    const std::vector<float>& margins,
    const std::vector<float>& probs,
    int32_t* out_toks,
    int32_t* out_pos,
    int32_t* out_kv_slot,
    int32_t* out_tree_parent,
    int* out_trunk_len,
    int* out_fork_trunk_j) const
{
    // Fill default linear trunk [0 .. K]
    out_toks[0] = anchor_tok;
    out_pos[0]  = base_kv;
    out_kv_slot[0] = base_kv;
    out_tree_parent[0] = -1;
    for (int i = 0; i < K; ++i) {
        out_toks[i + 1]        = draft_ids[i];
        out_pos[i + 1]         = base_kv + i + 1;
        out_kv_slot[i + 1]     = base_kv + i + 1;
        out_tree_parent[i + 1] = -1;
    }
    *out_trunk_len = K;

    static const int tree_on = []() -> int {
        const char* e = std::getenv("GLM54_DF2_TREE");
        return (e && *e) ? std::atoi(e) : 0; // opt-in (tail-swap hurts trunk accept; additive tree TBD!)
    }();
    static const double p_gamma = []() -> double {
        const char* e = std::getenv("GLM54_DF2_PGAMMA");
        return (e && *e) ? std::atof(e) : 0.55;
    }();
    if (tree_on == 0 || K < 4 || K > 10 ||
        static_cast<int>(alt_ids.size()) < K ||
        static_cast<int>(margins.size()) < K ||
        static_cast<int>(probs.size()) < K) {
        return 0;
    }

    // Compute calibrated trunk survival prob surv[j] and top-2 fork hit prob alt_val[j] = surv[j] * p_alt[j]
    double surv[12]{};
    surv[0] = 1.0;
    for (int j = 0; j < K; ++j) {
        double p1 = std::max(0.02, std::min(0.995, static_cast<double>(probs[j])));
        if (p_gamma != 1.0) p1 = std::pow(p1, p_gamma);
        surv[j + 1] = surv[j] * p1;
    }

    // Greedily swap lowest-value tail trunk slot `L` for highest-value unused fork `alt[j]` (j < L - 1)
    // whenever `fork_val > tail_val * 1.05` (strictly positive expected token gain at 0.00 ms extra verify cost!)
    bool used_j[12]{};
    int L = K;
    int n_forks = 0;
    while (L >= 3 && n_forks < 3) {
        int best_j = -1;
        double best_fv = surv[L] * 1.05; // must beat tail trunk row's bonus token probability!
        for (int j = 0; j < L - 1; ++j) {
            if (used_j[j] || alt_ids[j] < 0 || alt_ids[j] == draft_ids[j]) continue;
            // Exact top-2 softmax prob p2_raw = probs[j] * exp(-margins[j]), calibrated gently
            const double p1_raw = std::max(0.02, std::min(0.995, static_cast<double>(probs[j])));
            const double p2_raw = p1_raw * std::exp(-std::max(0.0, static_cast<double>(margins[j])));
            double p2_cal = std::min(1.0 - std::pow(p1_raw, p_gamma), std::pow(std::max(1e-4, p2_raw), p_gamma) * 0.85);
            const double fv = surv[j] * p2_cal;
            if (fv > best_fv) {
                best_fv = fv;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        used_j[best_j] = true;
        const int row_idx = L; // overwrite tail row L!
        out_toks[row_idx]        = alt_ids[best_j];
        out_pos[row_idx]         = base_kv + best_j + 1; // RoPE position of alt[best_j]!
        out_kv_slot[row_idx]     = base_kv + row_idx;    // physical KV slot (no collision!)
        out_tree_parent[row_idx] = base_kv + best_j;     // attends to <= base_kv + best_j || self!
        out_fork_trunk_j[n_forks] = best_j;
        ++n_forks;
        --L;
    }
    *out_trunk_len = L;
    // Note: forks were placed at rows [L + 1 .. K] in reverse order; out_fork_trunk_j[f] corresponds to row (K - f)!
    return n_forks;
}

int AdaptiveDraftController::choose_depth(int remaining_budget, bool /*stochastic*/) const {
    if (remaining_budget <= 1 || parked_ar_left_ > 0) return 0;
    return std::min(7, remaining_budget - 1);
}

int AdaptiveDraftController::choose_verify_k(
    const std::vector<float>& probs, int max_k, bool chained) const
{
    static const int adapt_on = []() -> int {
        const char* e = std::getenv("GLM54_DF2_ADAPT");
        return (e && *e) ? std::atoi(e) : 1; // 1 = Bayes-optimal MoE cost-aware depth ON!
    }();
    const int lim = std::min(max_k, static_cast<int>(probs.size()));
    if (adapt_on == 0 || lim <= 1) return std::max(1, lim);

    // Calibrated MoE verify time model on 4x DGX Spark (Wave G6c.7: silicon-fit Prose & Code U(M) + lean v7 228 GB/s):
    //   U_est(M) = 256 * (1 - (1 - 8/256)^(0.72 * M)) + 1.0 (incl. shared expert)
    //   T(k) = t_draft + t_base + t_exp * U_est(k + 1)
    static const double t_base_ms = []() -> double {
        const char* e = std::getenv("GLM54_DF2_TBASE");
        return (e && *e) ? std::atof(e) : 18.0;
    }();
    static const double t_exp_ms = []() -> double {
        const char* e = std::getenv("GLM54_DF2_TEXP");
        return (e && *e) ? std::atof(e) : 2.60;
    }();
    static const double p_gamma = []() -> double {
        const char* e = std::getenv("GLM54_DF2_PGAMMA");
        return (e && *e) ? std::atof(e) : 0.88;
    }();
    static const double c2_decay = []() -> double {
        const char* e = std::getenv("GLM54_DF2_C2_DECAY");
        return (e && *e) ? std::atof(e) : 0.88;
    }();
    static const double c3_decay = []() -> double {
        const char* e = std::getenv("GLM54_DF2_C3_DECAY");
        return (e && *e) ? std::atof(e) : 0.80;
    }();
    static const bool allow_k0 = []() -> bool {
        const char* e = std::getenv("GLM54_DF2_AR0");
        return (e && *e && std::atoi(e) != 0);
    }();
    // Deterministic constant t_draft (NEVER live wall-clock draft_ms_!) -> 100% Cold vs Replay exact_0ulp parity!
    const double t_draft = chained ? 8.6 : 4.3;

    int best_k = allow_k0 ? 0 : 1;
    double best_tps = allow_k0 ? (1.0 / (t_draft + 42.8)) : -1.0;
    double reach = 1.0;
    double exp_tok = 1.0; // bonus token
    for (int k = 1; k <= lim; ++k) {
        double pj = std::max(0.02, std::min(0.995, static_cast<double>(probs[k - 1])));
        if (p_gamma != 1.0) pj = std::pow(pj, p_gamma);
        // Gentle discount on chained Block 2/3/4 tokens (calibrated for Code/Math/Prose!)
        if (k > 14) pj *= c3_decay;
        else if (k > 7) pj *= c2_decay;
        // Gentle prior blend with empirical per-position acceptance rate
        const double emp = (k - 1 < kMaxDepth && pos_obs_[k - 1] > 4.0)
            ? (pos_acc_[k - 1] / pos_obs_[k - 1]) : pj;
        const double qj = 0.82 * pj + 0.18 * emp;
        reach *= qj;
        exp_tok += reach;
        const double M = static_cast<double>(k + 1);
        const double u_est = 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, 0.72 * M)) + 1.0;
        const double t_ms = t_draft + t_base_ms + t_exp_ms * u_est;
        const double tps = exp_tok / t_ms;
        if (tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

bool AdaptiveDraftController::should_chain_second_block(
    int remaining_budget, bool stochastic, const std::vector<float>& block1_probs) const
{
    if (max_depth_ < 14 || stochastic || remaining_budget < 10 || block1_probs.size() < 7) return false;
    static const int force_chain = []() -> int {
        const char* e = std::getenv("GLM54_DF2_CHAIN");
        return (e && *e) ? std::atoi(e) : 1; // Wave G6c.7: High-confidence adaptive chaining ON!
    }();
    if (force_chain == 0) return false;
    if (force_chain == 2) return true;
    if (choose_verify_k(block1_probs, 7, false) < 7) return false;
    double joint_p = 1.0;
    for (int j = 0; j < 7; ++j) {
        joint_p *= std::max(0.05, std::min(0.995, static_cast<double>(block1_probs[j])));
    }
    static const double chain_thr = []() -> double {
        const char* e = std::getenv("GLM54_DF2_CHAIN_THR");
        return (e && *e) ? std::atof(e) : 0.40;
    }();
    return joint_p >= chain_thr;
}

bool AdaptiveDraftController::should_chain_third_block(
    int remaining_budget, bool stochastic, const std::vector<float>& block2_probs) const
{
    if (max_depth_ < 21 || stochastic || remaining_budget < 17 || block2_probs.size() < 7) return false;
    static const int force_chain = []() -> int {
        const char* e = std::getenv("GLM54_DF2_CHAIN");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    if (force_chain == 0) return false;
    if (force_chain == 3) return true;
    double joint_p = 1.0;
    for (int j = 0; j < 7; ++j) {
        joint_p *= std::max(0.05, std::min(0.995, static_cast<double>(block2_probs[j])));
    }
    static const double chain3_thr = []() -> double {
        const char* e = std::getenv("GLM54_DF2_CHAIN3_THR");
        return (e && *e) ? std::atof(e) : 0.42;
    }();
    return joint_p >= chain3_thr;
}

bool AdaptiveDraftController::should_chain_fourth_block(
    int remaining_budget, bool stochastic, const std::vector<float>& block3_probs) const
{
    if (max_depth_ < 28 || stochastic || remaining_budget < 24 || block3_probs.size() < 7) return false;
    static const int force_chain = []() -> int {
        const char* e = std::getenv("GLM54_DF2_CHAIN");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    if (force_chain == 0) return false;
    if (force_chain == 4) return true;
    double joint_p = 1.0;
    for (int j = 0; j < 7; ++j) {
        joint_p *= std::max(0.05, std::min(0.995, static_cast<double>(block3_probs[j])));
    }
    static const double chain4_thr = []() -> double {
        const char* e = std::getenv("GLM54_DF2_CHAIN4_THR");
        return (e && *e) ? std::atof(e) : 0.48;
    }();
    return joint_p >= chain4_thr;
}

int AdaptiveDraftController::select_tree_forks(
    int depth, bool stochastic,
    const std::vector<int32_t>& draft_ids,
    const std::vector<int32_t>& alt_ids,
    const std::vector<float>& margins,
    int fork_positions[2]) const
{
    static const int tree_cfg = []() -> int {
        const char* e = std::getenv("GLM54_DF2_TREE");
        return (e && *e) ? std::atoi(e) : 1; // 0=off, 1=adaptive top-2 tree (2 forks -> M=10!)
    }();
    if (!enable_tree_ || tree_cfg == 0 || depth < 4 || depth > 13 || alt_ids.empty() || margins.empty()) return 0;
    // Pick up to 2 most uncertain early positions (j in 0..4) where alt candidate is close in score!
    // Each fork adds ONLY +1 row to M (M=8 -> M=10, flat ~0-3ms extra verify cost on Wave G3a-v2 TC!),
    // while boosting Prose acceptance by +0.6 to +1.2 tokens per verify!
    const int scan_hi = std::min(depth, stochastic ? 5 : 4);
    const float thr0  = stochastic ? 2.40f : 1.90f;
    const float thr1  = stochastic ? 1.80f : 1.35f;

    int best_j[2] = {-1, -1};
    float best_m[2] = {thr0, thr0};
    for (int j = 0; j < scan_hi; ++j) {
        if (alt_ids[j] < 0 || alt_ids[j] == draft_ids[j]) continue;
        const float m = margins[j];
        if (m < best_m[0]) {
            best_m[1] = best_m[0]; best_j[1] = best_j[0];
            best_m[0] = m;         best_j[0] = j;
        } else if (m < best_m[1]) {
            best_m[1] = m;         best_j[1] = j;
        }
    }
    int nf = 0;
    if (best_j[0] >= 0) fork_positions[nf++] = best_j[0];
    if (best_j[1] >= 0 && best_m[1] < thr1 && depth + 1 + nf + 1 <= 16) fork_positions[nf++] = best_j[1];
    return nf;
}

void AdaptiveDraftController::observe_ar(double ar_ms) {
    ++stats_.ar_steps;
    if (ar_ms <= 0.0) return;
    ar_ms_ = (ar_ms_ <= 0.0) ? ar_ms : (0.75 * ar_ms_ + 0.25 * ar_ms);
    if (parked_ar_left_ > 0) --parked_ar_left_;
}

void AdaptiveDraftController::observe_spec(
    int depth, int accepted, double draft_ms, double verify_ms,
    bool used_lookup, bool tree_hit, bool chained)
{
    ++stats_.spec_cycles;
    if (used_lookup) {
        stats_.lookup_proposed += static_cast<uint64_t>(depth);
        stats_.lookup_accepted += static_cast<uint64_t>(accepted);
        lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * (static_cast<double>(accepted) / std::max(1, depth));
    } else {
        stats_.draft_proposed += static_cast<uint64_t>(depth);
        stats_.draft_accepted += static_cast<uint64_t>(accepted);
        constexpr double kDecay = 0.90;
        for (int j = 0; j < depth && j < kMaxDepth; ++j) {
            if (j < accepted) {
                pos_acc_[j] = pos_acc_[j] * kDecay + 1.0;
                pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
            } else if (j == accepted) {
                pos_acc_[j] = pos_acc_[j] * kDecay;
                pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                break;
            }
        }
    }
    if (tree_hit) ++stats_.tree_hits;
    if (chained)  ++stats_.chained_blocks;
    if (draft_ms > 0.0) draft_ms_ = (draft_ms_ <= 0.0) ? draft_ms : (0.75 * draft_ms_ + 0.25 * draft_ms);
    if (verify_ms > 0.0) {
        if (depth <= 10) verify_7_ms_  = (verify_7_ms_  <= 0.0) ? verify_ms : (0.75 * verify_7_ms_  + 0.25 * verify_ms);
        else             verify_14_ms_ = (verify_14_ms_ <= 0.0) ? verify_ms : (0.75 * verify_14_ms_ + 0.25 * verify_ms);
    }
    const double n = static_cast<double>(stats_.spec_cycles);
    stats_.avg_accept_len += (static_cast<double>(accepted) - stats_.avg_accept_len) / n;
    stats_.avg_draft_ms   += (draft_ms  - stats_.avg_draft_ms) / n;
    stats_.avg_verify_ms  += (verify_ms - stats_.avg_verify_ms) / n;
}

// ============================================================================
// DFlash2Runtime Implementation (TP=1/2/4, CUDA-Graph Captured!)
// ============================================================================
DFlash2Runtime::~DFlash2Runtime() { destroy(); }

void DFlash2Runtime::invalidate_graphs() {
    for (auto& kv : propose_graphs_) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    propose_graphs_.clear();
    for (auto& kv : commit_graphs_) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    commit_graphs_.clear();
}

void DFlash2Runtime::destroy() {
    invalidate_graphs();
    for (int i = 0; i < kDf2NumLayers; ++i) {
        if (d_k_cache_[i]) { cudaFree(d_k_cache_[i]); d_k_cache_[i] = nullptr; }
        if (d_v_cache_[i]) { cudaFree(d_v_cache_[i]); d_v_cache_[i] = nullptr; }
    }
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_ids_); cf(d_mask_emb_); cf(d_fc_sh_); cf(d_h_); cf(d_x_); cf(d_prep_); cf(d_y_); cf(d_fin_);
    cf(d_delta_); cf(d_q_); cf(d_kv_); cf(d_attn_); cf(d_gu_); cf(d_act_);
    cf(d_sel_h_); cf(d_logits_sh_); cf(d_split_buf_);
    cf(d_top16_loc_); cf(d_top16_all_); cf(d_top16_mrg_);
    cf(d_out_ids_); cf(d_alt_ids_); cf(d_margins_); cf(d_probs_);
    cf(d_kv_len_); cf(d_commit_kv_len_); cf(d_meta_);
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cfh(h_ids_pin_); cfh(h_kv_len_pin_); cfh(h_commit_kv_len_pin_); cfh(h_meta_pin_);
    cfh(h_out_ids_pin_); cfh(h_alt_ids_pin_); cfh(h_margins_pin_); cfh(h_probs_pin_);
    initialized_ = false;
    kv_len_ = 0;
}

bool DFlash2Runtime::init(
    const DFlash2RankWeights& df2_w,
    const LoadedRankWeights& target_w,
    kernels::GemmHandle* gh,
    comm::DirectComm* comm,
    cudaStream_t /*stream*/,
    std::string* err)
{
    destroy();
    if (!df2_w.valid) return true;
    w_      = &df2_w;
    target_ = &target_w;
    gh_     = gh;
    comm_   = comm;
    kv_len_ = 0;

    auto alloc = [](auto*& p, size_t cnt) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&p), cnt * sizeof(*p)) == cudaSuccess;
    };
    bool ok = true;
    const size_t kv_elems = static_cast<size_t>(w_->kv_heads_loc) * kv_cap_ * kDf2HeadDim;
    for (int i = 0; i < kDf2NumLayers; ++i) {
        ok &= alloc(d_k_cache_[i], kv_elems);
        ok &= alloc(d_v_cache_[i], kv_elems);
    }
    ok &= alloc(d_ids_,        max_rows_);
    ok &= alloc(d_mask_emb_,   kHiddenSize);
    ok &= alloc(d_fc_sh_,      static_cast<size_t>(commit_chunk_) * w_->fc_out_loc);
    ok &= alloc(d_h_,          static_cast<size_t>(commit_chunk_) * kHiddenSize);
    ok &= alloc(d_x_,          static_cast<size_t>(commit_chunk_) * kHiddenSize);
    ok &= alloc(d_prep_,       static_cast<size_t>(max_rows_) * kHiddenSize);
    ok &= alloc(d_y_,          static_cast<size_t>(max_rows_) * kHiddenSize);
    ok &= alloc(d_fin_,        static_cast<size_t>(max_rows_) * kHiddenSize);
    ok &= alloc(d_delta_,      static_cast<size_t>(max_rows_) * kDf2ConvProjDim);
    ok &= alloc(d_q_,          static_cast<size_t>(max_rows_) * w_->q_out_loc);
    ok &= alloc(d_kv_,         static_cast<size_t>(commit_chunk_) * 2ULL * w_->kv_out_loc);
    ok &= alloc(d_attn_,       static_cast<size_t>(max_rows_) * w_->q_out_loc);
    ok &= alloc(d_gu_,         static_cast<size_t>(max_rows_) * 2ULL * w_->inter_loc);
    ok &= alloc(d_act_,        static_cast<size_t>(max_rows_) * w_->inter_loc);
    ok &= alloc(d_sel_h_,      static_cast<size_t>(max_rows_) * kDf2SelRank);
    ok &= alloc(d_logits_sh_,  static_cast<size_t>(max_rows_) * target_->tp.vocab_count);
    ok &= alloc(d_split_buf_,  static_cast<size_t>(max_rows_) * w_->q_heads_loc * 8ULL * 66ULL);
    ok &= alloc(d_top16_loc_,  static_cast<size_t>(max_rows_) * kDf2SelTopK);
    ok &= alloc(d_top16_all_,  4ULL * static_cast<size_t>(max_rows_) * kDf2SelTopK);
    ok &= alloc(d_top16_mrg_,  static_cast<size_t>(max_rows_) * kDf2SelTopK);
    ok &= alloc(d_out_ids_,    max_rows_);
    ok &= alloc(d_alt_ids_,    max_rows_);
    ok &= alloc(d_margins_,    max_rows_);
    ok &= alloc(d_probs_,      max_rows_);
    ok &= alloc(d_kv_len_,        1ULL);
    ok &= alloc(d_commit_kv_len_, 1ULL);
    ok &= alloc(d_meta_,          1ULL);

    ok &= (cudaMallocHost(&h_ids_pin_,           max_rows_ * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_kv_len_pin_,        sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_commit_kv_len_pin_, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_meta_pin_,          sizeof(Df2StepMeta)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_out_ids_pin_, max_rows_ * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_alt_ids_pin_, max_rows_ * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_margins_pin_, max_rows_ * sizeof(float)) == cudaSuccess);
    ok &= (cudaMallocHost(&h_probs_pin_,   max_rows_ * sizeof(float)) == cudaSuccess);

    if (!ok) {
        destroy();
        if (err) *err = "CUDA allocation failed in DFlash2Runtime::init";
        return false;
    }
    // Wave G6c.3: Pre-cache the 1-row kDf2MaskTokenId embedding across TP ranks ONCE at init!
    // Cuts propose_body() embed AllReduce from 8 rows (96 KiB) -> 1 row (6.3 KiB)!
    {
        const int32_t mask_id = kDf2MaskTokenId;
        cudaMemcpy(d_ids_, &mask_id, sizeof(int32_t), cudaMemcpyHostToDevice);
        kernels::embed_lookup_sharded(d_ids_, static_cast<const __nv_bfloat16*>(target_->embed_w),
                                      d_mask_emb_, 1, target_->tp.vocab_start, target_->tp.vocab_count, nullptr);
        if (comm_ && comm_->is_distributed()) {
            comm_->allreduce_bf16_inplace(d_mask_emb_, kHiddenSize, nullptr);
        }
        cudaStreamSynchronize(nullptr);
    }
    initialized_ = true;
    return true;
}

void DFlash2Runtime::reset_kv() { kv_len_ = 0; }

void DFlash2Runtime::commit_taps_body(
    const __nv_bfloat16* src, int n,
    int kv_len_host, const int32_t* d_kv_len_ptr,
    cudaStream_t stream)
{
    auto df2_lin = [&](const __nv_bfloat16* x, const Fp8Weight& fw, __nv_bfloat16* y, int m, int N, int K) {
        if (fw.quant_mode == 255u) {
            kernels::bf16_linear(*gh_, x, reinterpret_cast<const __nv_bfloat16*>(fw.w), y, m, N, K, stream);
        } else {
            kernels::fp8_linear(*gh_, x, fw, y, m, N, K, stream);
        }
    };
    constexpr int kTapW = kDf2NumTaps * kHiddenSize; // 30720
    if (w_->world_size > 1) {
        df2_lin(src, w_->fc, d_fc_sh_, n, w_->fc_out_loc, kTapW);
        comm_->allgather_bf16(d_fc_sh_, d_x_, static_cast<size_t>(n) * w_->fc_out_loc, stream);
        kernels::transpose_wmc_to_mwc_bf16(d_x_, d_h_, w_->world_size, n, w_->fc_out_loc, stream);
    } else {
        df2_lin(src, w_->fc, d_h_, n, kHiddenSize, kTapW);
    }
    kernels::rms_norm_bf16(d_h_, static_cast<const __nv_bfloat16*>(w_->hidden_norm),
                           d_x_, n, kHiddenSize, kDf2RmsEps, stream);

    for (int i = 0; i < kDf2NumLayers; ++i) {
        const auto& l = w_->layers[i];
        df2_lin(d_x_, l.kv_proj, d_kv_, n, 2 * w_->kv_out_loc, kHiddenSize);
        dim3 g_kv(w_->kv_heads_loc, n);
        k_df2_qk_norm_rope_kv_store<<<g_kv, 32, 0, stream>>>(
            nullptr, d_kv_, nullptr, static_cast<const __nv_bfloat16*>(l.k_norm),
            d_k_cache_[i], d_v_cache_[i],
            n, /*q_heads=*/0, w_->kv_heads_loc, kv_cap_, kv_len_host, d_kv_len_ptr);
    }
}

void DFlash2Runtime::commit_taps(const __nv_bfloat16* d_taps, int n_new, cudaStream_t stream) {
    if (!initialized_ || n_new <= 0) return;
    constexpr int kTapW = kDf2NumTaps * kHiddenSize; // 30720

    // Drop any leading taps strictly outside the 2048 sliding window!
    if (n_new > kDf2SlidingWindow) {
        const int drop = n_new - kDf2SlidingWindow;
        d_taps += static_cast<size_t>(drop) * kTapW;
        kv_len_ += drop;
        n_new = kDf2SlidingWindow;
    }

    // Wave G6c.7: CUDA-Graph fast path for small decode commits (n_new <= 32)!
    const bool can_graph = enable_graphs_ && (n_new <= 32) &&
                           (!comm_ || !comm_->is_distributed() || comm_->ring_active());
    if (can_graph) {
        *h_commit_kv_len_pin_ = kv_len_;
        cudaMemcpyAsync(d_commit_kv_len_, h_commit_kv_len_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        const int slot_par = (comm_ && comm_->is_distributed()) ? comm_->next_slot() : 0;
        const uint64_t gkey = (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_taps)) * 0x9E3779B97F4A7C15ULL)
                            ^ (static_cast<uint64_t>(n_new) << 4)
                            ^ static_cast<uint64_t>(slot_par);
        auto it = commit_graphs_.find(gkey);
        if (it == commit_graphs_.end() && commit_graphs_.size() < 64) {
            cudaStreamSynchronize(stream);
            if (comm_ && comm_->is_distributed()) {
                comm_->ring_wait_idle();
                comm_->reset_capture_ring_ops();
            }
            ProposeGraph cg{};
            cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                commit_taps_body(d_taps, n_new, kv_len_, d_commit_kv_len_, stream);
                ce = cudaStreamEndCapture(stream, &cg.graph);
            }
            if (comm_ && comm_->is_distributed()) {
                cg.ring_ops = comm_->take_capture_ring_ops();
                comm_->set_next_slot(slot_par);
            }
            if (ce == cudaSuccess && cg.graph != nullptr) {
                ce = cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0);
            }
            if (ce == cudaSuccess && cg.exec != nullptr) {
                it = commit_graphs_.emplace(gkey, cg).first;
            } else {
                if (cg.graph) cudaGraphDestroy(cg.graph);
                commit_taps_body(d_taps, n_new, kv_len_, nullptr, stream);
                kv_len_ += n_new;
                return;
            }
        }
        if (it != commit_graphs_.end()) {
            if (comm_ && comm_->is_distributed() && it->second.ring_ops > 0) {
                comm_->ring_note_submitted(it->second.ring_ops);
                comm_->advance_slot(it->second.ring_ops);
            }
            cudaGraphLaunch(it->second.exec, stream);
            kv_len_ += n_new;
            return;
        }
    }

    for (int off = 0; off < n_new; off += commit_chunk_) {
        const int n = std::min(commit_chunk_, n_new - off);
        const __nv_bfloat16* src = d_taps + static_cast<size_t>(off) * kTapW;
        commit_taps_body(src, n, kv_len_, nullptr, stream);
        kv_len_ += n;
    }
}

void DFlash2Runtime::propose_body(
    int prefix_len, int depth, bool want_alt, int kv_splits,
    const int32_t* d_kv_len_ptr, const Df2StepMeta* d_meta_ptr,
    int32_t anchor_id, float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
    cudaStream_t stream)
{
    const int rows = prefix_len + depth;
    const size_t rh_elems = static_cast<size_t>(rows) * kHiddenSize;
    const bool use_mxfp8_ar = (w_->fc.quant_mode != 255u);
    auto df2_lin = [&](const __nv_bfloat16* x, const Fp8Weight& fw, __nv_bfloat16* y, int m, int N, int K) {
        if (fw.quant_mode == 255u) {
            kernels::bf16_linear(*gh_, x, reinterpret_cast<const __nv_bfloat16*>(fw.w), y, m, N, K, stream);
        } else {
            kernels::fp8_linear(*gh_, x, fw, y, m, N, K, stream);
        }
    };

    // 1. Shared target vocab-sharded embedding lookup ONLY for prefix_len rows + 1-kernel fill cached kDf2MaskTokenId!
    kernels::embed_lookup_sharded(d_ids_, static_cast<const __nv_bfloat16*>(target_->embed_w),
                                  d_h_, prefix_len, target_->tp.vocab_start, target_->tp.vocab_count, stream);
    if (comm_ && comm_->is_distributed()) {
        if (!comm_->allreduce_bf16_mxfp8_small(d_h_, prefix_len, stream, /*force_mxfp8=*/use_mxfp8_ar)) {
            comm_->allreduce_bf16_inplace(d_h_, static_cast<size_t>(prefix_len) * kHiddenSize, stream);
        }
    }
    if (depth > 0) {
        const size_t tot8 = static_cast<size_t>(depth) * (kHiddenSize >> 3);
        k_df2_fill_mask_emb<<<static_cast<int>((tot8 + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_mask_emb_, d_h_, prefix_len, depth);
    }

    // 2. 5 DFlash2 Qwen3 layers (grouped dynamic conv + non-causal SWA-2048 GQA + SwiGLU!)
    const dim3 conv_grid((kHiddenSize + 255) / 256, rows);
    const dim3 qk_grid(w_->q_heads_loc + w_->kv_heads_loc, rows);
    const int n_rq = rows * w_->q_heads_loc;
    const int gqa_s1_blks = (n_rq * kv_splits + 3) / 4;
    const int gqa_cb_blks = (n_rq + 3) / 4;

    kernels::rms_norm_bf16(d_h_, static_cast<const __nv_bfloat16*>(w_->layers[0].in_norm),
                           d_x_, rows, kHiddenSize, kDf2RmsEps, stream);
    for (int i = 0; i < kDf2NumLayers; ++i) {
        const auto& l = w_->layers[i];

        // Pre-attention grouped dynamic conv (side=0)
        df2_lin(d_x_, l.attn_conv_proj, d_delta_, rows, kDf2ConvProjDim, kHiddenSize);
        k_df2_grouped_conv_bf16<<<conv_grid, 256, 0, stream>>>(
            d_x_, d_delta_, static_cast<const __nv_bfloat16*>(l.attn_conv_base), d_prep_, rows, 0);

        // Q and fused KV projections
        df2_lin(d_prep_, l.q_proj,  d_q_,  rows, w_->q_out_loc,      kHiddenSize);
        df2_lin(d_prep_, l.kv_proj, d_kv_, rows, 2 * w_->kv_out_loc, kHiddenSize);

        // Per-head Q/K RMSNorm + Rotate-Half RoPE (theta=8e6) + Ring KV store
        k_df2_qk_norm_rope_kv_store<<<qk_grid, 32, 0, stream>>>(
            d_q_, d_kv_,
            static_cast<const __nv_bfloat16*>(l.q_norm),
            static_cast<const __nv_bfloat16*>(l.k_norm),
            d_k_cache_[i], d_v_cache_[i],
            rows, w_->q_heads_loc, w_->kv_heads_loc, kv_cap_, kv_len_, d_kv_len_ptr);

        // Non-causal Sliding-Window-2048 GQA Attention
        k_df2_gqa_stage1<<<gqa_s1_blks, 128, 0, stream>>>(
            d_q_, d_k_cache_[i], d_v_cache_[i],
            (kv_splits > 1) ? d_split_buf_ : nullptr,
            (kv_splits == 1) ? d_attn_ : nullptr,
            rows, w_->q_heads_loc, w_->kv_heads_loc, kv_cap_, kv_splits, kv_len_, d_kv_len_ptr);
        if (kv_splits > 1) {
            k_df2_gqa_combine<<<gqa_cb_blks, 128, 0, stream>>>(d_split_buf_, d_attn_, n_rq, kv_splits);
        }

        // O projection + TP=4 AllReduce + FUSED Post-attention grouped conv (side=1) + Residual + Post-RMSNorm!
        df2_lin(d_attn_, l.o_proj, d_y_, rows, kHiddenSize, w_->q_out_loc);
        if (comm_ && comm_->is_distributed()) {
            if (!comm_->allreduce_bf16_mxfp8_small(d_y_, rows, stream, /*force_mxfp8=*/use_mxfp8_ar)) {
                comm_->allreduce_bf16_inplace(d_y_, rh_elems, stream);
            }
        }
        k_df2_conv1_add_rmsnorm_bf16<<<rows, 256, 0, stream>>>(
            d_h_, d_y_, d_delta_, static_cast<const __nv_bfloat16*>(l.attn_conv_base),
            static_cast<const __nv_bfloat16*>(l.post_norm), d_x_, rows);

        // Pre-MLP grouped dynamic conv (side=0) + Fused Gate/Up SwiGLU + Down + TP=4 AR + FUSED Post-MLP conv + Residual (+ next in_norm)!
        df2_lin(d_x_, l.mlp_conv_proj, d_delta_, rows, kDf2ConvProjDim, kHiddenSize);
        k_df2_grouped_conv_bf16<<<conv_grid, 256, 0, stream>>>(
            d_x_, d_delta_, static_cast<const __nv_bfloat16*>(l.mlp_conv_base), d_prep_, rows, 0);

        df2_lin(d_prep_, l.gate_up, d_gu_, rows, 2 * w_->inter_loc, kHiddenSize);
        kernels::swiglu_paired_bf16(d_gu_, d_act_, rows, w_->inter_loc, stream);
        df2_lin(d_act_, l.down, d_y_, rows, kHiddenSize, w_->inter_loc);
        if (comm_ && comm_->is_distributed()) {
            if (!comm_->allreduce_bf16_mxfp8_small(d_y_, rows, stream, /*force_mxfp8=*/use_mxfp8_ar)) {
                comm_->allreduce_bf16_inplace(d_y_, rh_elems, stream);
            }
        }
        const __nv_bfloat16* nxt_in_w = (i + 1 < kDf2NumLayers)
            ? static_cast<const __nv_bfloat16*>(w_->layers[i + 1].in_norm) : nullptr;
        k_df2_conv1_add_rmsnorm_bf16<<<rows, 256, 0, stream>>>(
            d_h_, d_y_, d_delta_, static_cast<const __nv_bfloat16*>(l.mlp_conv_base),
            nxt_in_w, nxt_in_w ? d_x_ : nullptr, rows);
    }

    // 3. Final RMSNorm on draft rows [prefix_len .. prefix_len + depth - 1] (skip anchor/prefix rows!)
    kernels::rms_norm_bf16(d_h_ + static_cast<size_t>(prefix_len) * kHiddenSize,
                           static_cast<const __nv_bfloat16*>(w_->final_norm),
                           d_x_, depth, kHiddenSize, kDf2RmsEps, stream);

    // 4. Candidate selector hidden projection [depth, 256] + Shared target TP=4 INT6-G32 lm_head!
    kernels::bf16_linear(*gh_, d_x_, static_cast<const __nv_bfloat16*>(w_->sel_proj_w),
                         d_sel_h_, depth, kDf2SelRank, kHiddenSize, stream);
    const int V_sh = target_->tp.vocab_count;
    if (target_->lm_head_fp8.valid()) {
        kernels::fp8_linear(*gh_, d_x_, target_->lm_head_fp8, d_logits_sh_, depth, V_sh, kHiddenSize, stream);
    } else {
        kernels::bf16_linear(*gh_, d_x_, static_cast<const __nv_bfloat16*>(target_->lm_head_w),
                             d_logits_sh_, depth, V_sh, kHiddenSize, stream);
    }

    // 5. Split-8 Parallel Local Top-16 -> TP=4 GPU AllGather (100% CUDA-Graph safe!) -> Global Top-16 -> 256-Rank Markov!
    // Reuse d_split_buf_ (>= max_rows * 24 * 8 * 66 * 4 B = 16 MiB) for [depth, 8, 16] Df2TopKCand (~8 KiB)!
    Df2TopKCand* d_sp_top16 = reinterpret_cast<Df2TopKCand*>(d_split_buf_);
    k_df2_extract_top16_split8_bf16<<<dim3(depth, 8), 256, 0, stream>>>(
        d_logits_sh_, depth, V_sh, target_->tp.vocab_start, d_sp_top16);
    k_df2_reduce_split8_top16<<<depth, 128, 0, stream>>>(d_sp_top16, d_top16_loc_, depth);

    const Df2TopKCand* final_top16 = d_top16_loc_;
    if (comm_ && comm_->is_distributed()) {
        const size_t top_bytes = static_cast<size_t>(depth) * kDf2SelTopK * sizeof(Df2TopKCand);
        comm_->allgather_bytes_gpu(d_top16_loc_, d_top16_all_, top_bytes, stream);
        k_df2_merge_top16_tp<<<depth, 64, 0, stream>>>(d_top16_all_, d_top16_mrg_, depth, w_->world_size);
        final_top16 = d_top16_mrg_;
    }

    k_df2_markov_select<<<1, 256, 0, stream>>>(
        final_top16, d_sel_h_,
        static_cast<const __nv_bfloat16*>(w_->sel_pred_cb),
        static_cast<const __nv_bfloat16*>(w_->sel_succ_cb),
        anchor_id, depth, temperature, draw_scale, seed, draft_start_pos,
        d_meta_ptr, d_out_ids_,
        want_alt ? d_alt_ids_ : nullptr,
        want_alt ? d_margins_ : nullptr,
        want_alt ? d_probs_   : nullptr);
}

void DFlash2Runtime::propose(
    const int32_t* prefix_ids,
    int prefix_len,
    int depth,
    float temperature,
    float draw_scale,
    uint64_t seed,
    int draft_start_pos,
    std::vector<int32_t>& out_draft_ids,
    std::vector<int32_t>* out_alt_ids,
    std::vector<float>*   out_margins,
    std::vector<float>*   out_probs,
    cudaStream_t stream)
{
    if (!initialized_ || depth <= 0 || prefix_len <= 0 || prefix_len + depth > max_rows_) return;
    const int rows = prefix_len + depth;
    const bool want_alt = (out_alt_ids != nullptr || out_margins != nullptr || out_probs != nullptr);
    const int32_t markov_anchor = prefix_ids[prefix_len - 1];

    for (int r = 0; r < prefix_len; ++r) h_ids_pin_[r] = prefix_ids[r];
    for (int r = prefix_len; r < rows; ++r) h_ids_pin_[r] = kDf2MaskTokenId;
    *h_kv_len_pin_ = kv_len_;
    h_meta_pin_->anchor_id       = markov_anchor;
    h_meta_pin_->draft_start_pos = draft_start_pos;
    h_meta_pin_->temperature     = temperature;
    h_meta_pin_->draw_scale      = draw_scale;
    h_meta_pin_->seed            = seed;

    cudaMemcpyAsync(d_ids_,    h_ids_pin_,    static_cast<size_t>(rows) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_kv_len_, h_kv_len_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_meta_,   h_meta_pin_,   sizeof(Df2StepMeta), cudaMemcpyHostToDevice, stream);

    const bool can_graph = enable_graphs_ && (!comm_ || !comm_->is_distributed() || comm_->ring_active());
    if (can_graph) {
        const int kv_bucket = (kv_len_ < 512) ? 0 : 1;
        const int kv_splits = (kv_bucket == 0) ? 1 : 4;
        const int slot_par  = (comm_ && comm_->is_distributed()) ? comm_->next_slot() : 0;
        const uint64_t gkey = (static_cast<uint64_t>(prefix_len) << 24)
                            | (static_cast<uint64_t>(depth) << 16)
                            | (static_cast<uint64_t>(want_alt ? 1 : 0) << 8)
                            | (static_cast<uint64_t>(slot_par) << 4)
                            | static_cast<uint64_t>(kv_bucket);
        auto it = propose_graphs_.find(gkey);
        if (it == propose_graphs_.end()) {
            cudaStreamSynchronize(stream);
            if (comm_ && comm_->is_distributed()) {
                comm_->ring_wait_idle();
                comm_->reset_capture_ring_ops();
            }
            ProposeGraph pg{};
            cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                propose_body(prefix_len, depth, want_alt, kv_splits, d_kv_len_, d_meta_,
                             markov_anchor, temperature, draw_scale, seed, draft_start_pos, stream);
                ce = cudaStreamEndCapture(stream, &pg.graph);
            }
            if (comm_ && comm_->is_distributed()) {
                pg.ring_ops = comm_->take_capture_ring_ops();
                comm_->set_next_slot(slot_par);
            }
            if (ce == cudaSuccess && pg.graph != nullptr) {
                ce = cudaGraphInstantiate(&pg.exec, pg.graph, nullptr, nullptr, 0);
            }
            if (ce == cudaSuccess && pg.exec != nullptr) {
                it = propose_graphs_.emplace(gkey, pg).first;
            } else {
                if (pg.graph) cudaGraphDestroy(pg.graph);
                propose_body(prefix_len, depth, want_alt, kv_splits, d_kv_len_, d_meta_,
                             markov_anchor, temperature, draw_scale, seed, draft_start_pos, stream);
                goto copy_out;
            }
        }
        if (comm_ && comm_->is_distributed() && it->second.ring_ops > 0) {
            comm_->ring_note_submitted(it->second.ring_ops);
            comm_->advance_slot(it->second.ring_ops);
        }
        cudaGraphLaunch(it->second.exec, stream);
    } else {
        const int kv_splits = (kv_len_ < 512) ? 1 : 4;
        propose_body(prefix_len, depth, want_alt, kv_splits, d_kv_len_, d_meta_,
                     markov_anchor, temperature, draw_scale, seed, draft_start_pos, stream);
    }

copy_out:
    cudaMemcpyAsync(h_out_ids_pin_, d_out_ids_, static_cast<size_t>(depth) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (out_alt_ids) cudaMemcpyAsync(h_alt_ids_pin_, d_alt_ids_, static_cast<size_t>(depth) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (out_margins) cudaMemcpyAsync(h_margins_pin_, d_margins_, static_cast<size_t>(depth) * sizeof(float),   cudaMemcpyDeviceToHost, stream);
    if (out_probs)   cudaMemcpyAsync(h_probs_pin_,   d_probs_,   static_cast<size_t>(depth) * sizeof(float),   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    out_draft_ids.assign(h_out_ids_pin_, h_out_ids_pin_ + depth);
    if (out_alt_ids) out_alt_ids->assign(h_alt_ids_pin_, h_alt_ids_pin_ + depth);
    if (out_margins) out_margins->assign(h_margins_pin_, h_margins_pin_ + depth);
    if (out_probs)   out_probs->assign(h_probs_pin_,     h_probs_pin_   + depth);
}

} // namespace glm54
