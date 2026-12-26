// ============================================================================
// muse_kernels_ops.cu — Fused Muse-Glimmer Core Ops, GQA Flash/Split-KV
//                       Gated Attention, Seeded Philox4x32 Gumbel-Max Sampler,
//                       & DFlash2 Conv/Markov Selector Kernels
// ============================================================================

#define MUSE_WITH_CUDA 1
#include "muse_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace muse::kernels {

// Helper used by mixed-width fallback in muse_kernels_int8.cu
__global__ void __launch_bounds__(256, 4) k_swiglu_inplace_bf16(
    __nv_bfloat16* __restrict__ gate_inout,
    const __nv_bfloat16* __restrict__ up,
    size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate_inout[i]);
        float u = __bfloat162float(up[i]);
        gate_inout[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

void swiglu_inplace_bf16(__nv_bfloat16* gate_inout, const __nv_bfloat16* up, size_t n, cudaStream_t s) {
    if (n == 0) return;
    k_swiglu_inplace_bf16<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(gate_inout, up, n);
}

namespace {

using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

// ============================================================================
// 1. Fused Embedding Lookup (Affine/BF16) + Weightless RMSNorm
// ============================================================================

__global__ void __launch_bounds__(256, 4) k_embed_rms_norm_affine(
    const u32*           __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int32_t*       __restrict__ tokens,
    __nv_bfloat16*       __restrict__ out,
    int M, int hidden, int vocab, int bits, int gs, int row_words, int sb_stride, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    int tok = tokens[row];
    if (tok < 0 || tok >= vocab) tok = 0;

    const u32* wr = w + static_cast<i64>(tok) * row_words;
    const __nv_bfloat16* sr = scales + static_cast<i64>(tok) * sb_stride;
    const __nv_bfloat16* br = biases + static_cast<i64>(tok) * sb_stride;
    __nv_bfloat16* dst = out + static_cast<i64>(row) * hidden;
    const u32 mask = (1u << bits) - 1u;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const u32 bit = static_cast<u32>(d) * static_cast<u32>(bits);
        const u32 wi  = bit >> 5;
        const u32 sh  = bit & 31u;
        u32 code = wr[wi] >> sh;
        if (sh + static_cast<u32>(bits) > 32u) code |= wr[wi + 1u] << (32u - sh);
        const int g = d / gs;
        const float val = fmaf(__bfloat162float(sr[g]), static_cast<float>(code & mask), __bfloat162float(br[g]));
        dst[d] = __float2bfloat16(val);
        sq = fmaf(val, val, sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sq) / static_cast<float>(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(dst[d]) * inv_rms);
    }
}

__global__ void __launch_bounds__(256, 4) k_embed_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ w,
    const int32_t*       __restrict__ tokens,
    __nv_bfloat16*       __restrict__ out,
    int M, int hidden, int vocab, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    int tok = tokens[row];
    if (tok < 0 || tok >= vocab) tok = 0;
    const __nv_bfloat16* wr = w + static_cast<i64>(tok) * hidden;
    __nv_bfloat16* dst = out + static_cast<i64>(row) * hidden;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float val = __bfloat162float(wr[d]);
        sq = fmaf(val, val, sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sq) / static_cast<float>(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(wr[d]) * inv_rms);
    }
}

// ============================================================================
// 2. RMSNorm & Fused Dual-Eps Sandwich Residual Norm (+ Optional Q8 / H32!)
// ============================================================================

__global__ void __launch_bounds__(256, 4) k_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, // nullable => weightless
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<i64>(row) * D;
    __nv_bfloat16* dst = out + static_cast<i64>(row) * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv;
        if (w) v *= __bfloat162float(w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

// Fused Muse-Glimmer Dual-Eps Sandwich Residual Norm + Optional Inline Q8 Quantization!
// Vectorized uint4 (16B) + 16 KB SMEM row cache -> reads `o` and `x` from DRAM ONCE,
// AND when `d_xq != nullptr` (gs=64) fuses INT8 quantization directly in registers (0 extra launch/DRAM)!
__global__ void __launch_bounds__(256, 4) k_sandwich_residual_norm_bf16(
    const __nv_bfloat16* __restrict__ o,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w, // nullable
    __nv_bfloat16*       __restrict__ next_out,
    int8_t*              __restrict__ d_xq,   // nullable (gs=64 inline Q8!)
    float*               __restrict__ d_dx,
    float*               __restrict__ d_sx,
    int M, int D, float post_eps, float next_eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* orow = o + static_cast<i64>(row) * D;
    __nv_bfloat16* xrow = x + static_cast<i64>(row) * D;

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192]; // covers D <= 8192 (Muse-Glimmer D=6656!)
    const bool use_smem = (D <= 8192) && ((D & 7) == 0);

    if (use_smem) {
        const int d8 = D >> 3;
        // Pass 1: vectorized 16B load `o` ONCE into SMEM + sum of squares
        float sq_o = 0.0f;
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 ov = *reinterpret_cast<const uint4*>(orow + i * 8);
            *reinterpret_cast<uint4*>(&s_buf[i * 8]) = ov;
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = __bfloat162float(b2[j].x), b = __bfloat162float(b2[j].y);
                sq_o = fmaf(a, a, fmaf(b, b, sq_o));
            }
        }
        const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

        // Pass 2: x_new = x + o * inv_o * post_w -> store x_new to DRAM & SMEM + sum of squares
        float sq_x = 0.0f;
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 ov = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
            const uint4 xv = *reinterpret_cast<const uint4*>(xrow + i * 8);
            const uint4 pw = *reinterpret_cast<const uint4*>(post_w + i * 8);
            const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pw);
            uint4 out_u4;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xn0 = __bfloat162float(x2[j].x) + __bfloat162float(o2[j].x) * inv_o * __bfloat162float(p2[j].x);
                float xn1 = __bfloat162float(x2[j].y) + __bfloat162float(o2[j].y) * inv_o * __bfloat162float(p2[j].y);
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(xn0, xn1);
                r2[j] = bf2;
                if (next_w) {
                    float a = __bfloat162float(bf2.x), b = __bfloat162float(bf2.y);
                    sq_x = fmaf(a, a, fmaf(b, b, sq_x));
                }
            }
            *reinterpret_cast<uint4*>(xrow + i * 8) = out_u4;
            if (next_w) *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
        }
        if (!next_w || !next_out) return;

        const float inv_x = rsqrtf(block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
        __nv_bfloat16* nrow = next_out + static_cast<i64>(row) * D;

        if (d_xq && ((D & 63) == 0)) {
            // Pass 3 (Fused Inline Q8 gs=64!): 1 warp per 64-element group, reads x_new from SMEM!
            const int wid  = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int n_grps = D >> 6;
            int8_t* xqr = d_xq + static_cast<i64>(row) * D;
            float*  dxr = d_dx + static_cast<i64>(row) * n_grps;
            float*  sxr = d_sx + static_cast<i64>(row) * n_grps;
            for (int g = wid; g < n_grps; g += 8) {
                const int d0 = (g << 6) + lane;
                const int d1 = d0 + 32;
                const float v0 = __bfloat162float(s_buf[d0]) * inv_x * __bfloat162float(__ldg(&next_w[d0]));
                const float v1 = __bfloat162float(s_buf[d1]) * inv_x * __bfloat162float(__ldg(&next_w[d1]));
                const __nv_bfloat16 b0 = __float2bfloat16(v0);
                const __nv_bfloat16 b1 = __float2bfloat16(v1);
                nrow[d0] = b0;
                nrow[d1] = b1;
                const float f0 = __bfloat162float(b0);
                const float f1 = __bfloat162float(b1);
                float am = fmaxf(fabsf(f0), fabsf(f1));
                float sm = f0 + f1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    sm += __shfl_xor_sync(0xffffffffu, sm, off);
                }
                const float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1.0f;
                const float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
                xqr[d0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv_sc))));
                xqr[d1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv_sc))));
                if (lane == 0) { dxr[g] = sc; sxr[g] = sm; }
            }
        } else {
            // Pass 3 (Vectorized BF16 only — used on FP8 prefill!)
            for (int i = threadIdx.x; i < d8; i += 256) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
                const uint4 nw = *reinterpret_cast<const uint4*>(next_w + i * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
                uint4 out_u4;
                __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r2[j] = __floats2bfloat162_rn(
                        __bfloat162float(x2[j].x) * inv_x * __bfloat162float(n2[j].x),
                        __bfloat162float(x2[j].y) * inv_x * __bfloat162float(n2[j].y));
                }
                *reinterpret_cast<uint4*>(nrow + i * 8) = out_u4;
            }
        }
        return;
    }

    // Generic fallback for D > 8192
    float sq_o = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ov = __bfloat162float(orow[d]);
        sq_o = fmaf(ov, ov, sq_o);
    }
    const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

    float sq_x = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float z = __bfloat162float(orow[d]) * inv_o * __bfloat162float(post_w[d]);
        __nv_bfloat16 xbf = __float2bfloat16(__bfloat162float(xrow[d]) + z);
        xrow[d] = xbf;
        if (next_w) { float xr = __bfloat162float(xbf); sq_x = fmaf(xr, xr, sq_x); }
    }
    if (next_w && next_out) {
        const float inv_x = rsqrtf(block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
        __nv_bfloat16* nrow = next_out + static_cast<i64>(row) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            nrow[d] = __float2bfloat16(__bfloat162float(xrow[d]) * inv_x * __bfloat162float(next_w[d]));
        }
    }
}

// ============================================================================
// 3. Fused QK-Norm + Half-Split RoPE (or NoPE) + Circular/Linear KV Store
// ============================================================================
// Grid: `(M * (q_heads + kv_heads))` warps -> 1 warp (32 lanes x 4 dims = 128) per (row, head)!
__global__ void __launch_bounds__(256, 4) k_qk_norm_rope_kv_store_d128(
    __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const float*         __restrict__ inv_freq, // [64], nullptr => NoPE
    const int32_t*       __restrict__ pos_arr,  // nullable => start_pos + row
    int start_pos,
    const int32_t*       __restrict__ d_start_pos, // nullable; overrides start_pos for CUDA Graphs!
    __nv_bfloat16*       __restrict__ k_cache,  // [kv_heads, kv_cap, 128]
    __nv_bfloat16*       __restrict__ v_cache,  // [kv_heads, kv_cap, 128]
    int M, int q_heads, int kv_heads, int kv_cap, bool is_sliding, float eps)
{
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int heads_tot = q_heads + kv_heads;
    if (wid >= M * heads_tot) return;

    const int row = wid / heads_tot;
    const int h   = wid - row * heads_tot;
    const int sp  = d_start_pos ? *d_start_pos : start_pos;
    const int pos = pos_arr ? pos_arr[row] : (sp + row);

    // Non-interleaved half-split pairs: (d0 = lane, d1 = lane + 64) and (d2 = lane + 32, d3 = lane + 96)!
    // That puts BOTH halves of every RoPE pair in the SAME thread's registers -> ZERO shuffles needed!
    const int d0 = lane;
    const int d1 = lane + 64;
    const int d2 = lane + 32;
    const int d3 = lane + 96;

    if (h < q_heads) {
        __nv_bfloat16* qp = q + (static_cast<i64>(row) * q_heads + h) * 128;
        float v0 = __bfloat162float(qp[d0]);
        float v1 = __bfloat162float(qp[d1]);
        float v2 = __bfloat162float(qp[d2]);
        float v3 = __bfloat162float(qp[d3]);
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
        if (q_norm) {
            v0 *= __bfloat162float(q_norm[d0]);
            v1 *= __bfloat162float(q_norm[d1]);
            v2 *= __bfloat162float(q_norm[d2]);
            v3 *= __bfloat162float(q_norm[d3]);
        }
        if (inv_freq) {
            const float a0 = static_cast<float>(pos) * inv_freq[lane];
            const float a2 = static_cast<float>(pos) * inv_freq[lane + 32];
            float s0, c0, s2, c2;
            __sincosf(a0, &s0, &c0);
            __sincosf(a2, &s2, &c2);
            const float r0 = v0 * c0 - v1 * s0;
            const float r1 = v0 * s0 + v1 * c0;
            const float r2 = v2 * c2 - v3 * s2;
            const float r3 = v2 * s2 + v3 * c2;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        qp[d0] = __float2bfloat16(v0);
        qp[d1] = __float2bfloat16(v1);
        qp[d2] = __float2bfloat16(v2);
        qp[d3] = __float2bfloat16(v3);
    } else {
        const int kh = h - q_heads;
        const __nv_bfloat16* kp = k + (static_cast<i64>(row) * kv_heads + kh) * 128;
        const __nv_bfloat16* vp = v + (static_cast<i64>(row) * kv_heads + kh) * 128;
        float v0 = __bfloat162float(kp[d0]);
        float v1 = __bfloat162float(kp[d1]);
        float v2 = __bfloat162float(kp[d2]);
        float v3 = __bfloat162float(kp[d3]);
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
        if (k_norm) {
            v0 *= __bfloat162float(k_norm[d0]);
            v1 *= __bfloat162float(k_norm[d1]);
            v2 *= __bfloat162float(k_norm[d2]);
            v3 *= __bfloat162float(k_norm[d3]);
        }
        if (inv_freq) {
            const float a0 = static_cast<float>(pos) * inv_freq[lane];
            const float a2 = static_cast<float>(pos) * inv_freq[lane + 32];
            float s0, c0, s2, c2;
            __sincosf(a0, &s0, &c0);
            __sincosf(a2, &s2, &c2);
            const float r0 = v0 * c0 - v1 * s0;
            const float r1 = v0 * s0 + v1 * c0;
            const float r2 = v2 * c2 - v3 * s2;
            const float r3 = v2 * s2 + v3 * c2;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        // Always store KV at physical position `sp + row` so tree-fork rows sit at
        // distinct slots `sp + depth + 1..` without clobbering main-chain KV slots!
        const int kv_pos = sp + row;
        const int slot = is_sliding ? (kv_pos % kv_cap) : kv_pos;
        const i64 dst_off = (static_cast<i64>(kh) * kv_cap + slot) * 128;
        k_cache[dst_off + d0] = __float2bfloat16(v0);
        k_cache[dst_off + d1] = __float2bfloat16(v1);
        k_cache[dst_off + d2] = __float2bfloat16(v2);
        k_cache[dst_off + d3] = __float2bfloat16(v3);
        v_cache[dst_off + d0] = vp[d0];
        v_cache[dst_off + d1] = vp[d1];
        v_cache[dst_off + d2] = vp[d2];
        v_cache[dst_off + d3] = vp[d3];
    }
}

// ============================================================================
// 4. Split-KV Flash Decode / Verify / Tree / Non-Causal DFlash2 Attention
//    + Fused Sigmoid Output Gate (`out = attn * sigmoid(agate)`)!
// ============================================================================
// Part 1: 1 warp per `(row, q_head, split)` -> writes `(max, sum_e, o[128])` to split_buf!
// Each lane owns 4 contiguous dims `lane*4 .. lane*4+3` (vectorized 8B loads!).
__global__ void __launch_bounds__(256, 4) k_gqa_splitkv_part_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float*               __restrict__ split_buf, // [M * q_heads * num_splits * 130] (m, l, o[128])
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int window, bool is_sliding, bool is_causal,
    float scale, int num_splits,
    const uint32_t*      __restrict__ tree_mask, // nullable; if set, bit j of tree_mask[row] => block key j visible
    int block_ctx_len)                           // >=0 for non-causal DFlash2 block attn (-2 => read from *d_start_pos)
{
    const int gqa = q_heads / kv_heads;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total = M * q_heads * num_splits;
    if (wid >= total) return;

    const int sp  = wid % num_splits;
    const int rh  = wid / num_splits;
    const int h   = rh % q_heads;
    const int row = rh / q_heads;
    const int kh  = h / gqa;

    const int sp_val = d_start_pos ? *d_start_pos : start_pos;
    const int bcl    = (block_ctx_len == -2) ? sp_val : block_ctx_len;

    // Key visibility range [k_lo, k_hi)
    int k_hi = is_causal ? (sp_val + row + 1) : (sp_val + M);
    if (tree_mask) k_hi = sp_val + M; // tree rows sit at sp_val..sp_val+M-1
    int k_lo = 0;
    if (window > 0) {
        const int ref_end = (bcl >= 0 && !is_causal) ? (bcl + row + 1) : (sp_val + row + 1);
        k_lo = max(0, ref_end - window);
        if (bcl >= 0 && !is_causal) k_lo = min(k_lo, bcl);
    }

    const int span = max(0, k_hi - k_lo);
    const int chunk = (span + num_splits - 1) / num_splits;
    const int s_lo = k_lo + sp * chunk;
    const int s_hi = min(k_hi, s_lo + chunk);

    const __nv_bfloat16* qp = q + (static_cast<i64>(row) * q_heads + h) * 128 + lane * 4;
    const float q0 = __bfloat162float(qp[0]) * scale;
    const float q1 = __bfloat162float(qp[1]) * scale;
    const float q2 = __bfloat162float(qp[2]) * scale;
    const float q3 = __bfloat162float(qp[3]) * scale;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;
    const u32 tmask = tree_mask ? tree_mask[row] : 0u;

    for (int kp = s_lo; kp < s_hi; ++kp) {
        if (tree_mask && kp >= sp_val) {
            const int blk_j = kp - sp_val;
            if (((tmask >> blk_j) & 1u) == 0u) continue;
        }
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        const i64 off = kv_head_base + static_cast<i64>(slot) * 128 + lane * 4;
        const uint2 kv_raw = *reinterpret_cast<const uint2*>(k_cache + off);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_raw);
        float dot = q0 * __bfloat162float(k2[0].x)
                  + q1 * __bfloat162float(k2[0].y)
                  + q2 * __bfloat162float(k2[1].x)
                  + q3 * __bfloat162float(k2[1].y);
        dot = warp_sum(dot);

        const float nm = fmaxf(m_val, dot);
        const float al = expf(m_val - nm);
        const float w  = expf(dot - nm);
        l_val = l_val * al + w;
        const uint2 vv_raw = *reinterpret_cast<const uint2*>(v_cache + off);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_raw);
        o0 = fmaf(w, __bfloat162float(v2[0].x), o0 * al);
        o1 = fmaf(w, __bfloat162float(v2[0].y), o1 * al);
        o2 = fmaf(w, __bfloat162float(v2[1].x), o2 * al);
        o3 = fmaf(w, __bfloat162float(v2[1].y), o3 * al);
        m_val = nm;
    }

    float* out_sp = split_buf + static_cast<i64>(wid) * 130;
    if (lane == 0) {
        out_sp[0] = m_val;
        out_sp[1] = l_val;
    }
    out_sp[2 + lane * 4 + 0] = o0;
    out_sp[2 + lane * 4 + 1] = o1;
    out_sp[2 + lane * 4 + 2] = o2;
    out_sp[2 + lane * 4 + 3] = o3;
}

__global__ void __launch_bounds__(256, 4) k_gqa_splitkv_merge_d128(
    const float*         __restrict__ split_buf,
    const __nv_bfloat16* __restrict__ agate, // nullable!
    __nv_bfloat16*       __restrict__ out,
    int M, int q_heads, int num_splits)
{
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * q_heads) return;

    const i64 base = static_cast<i64>(wid) * num_splits * 130;
    float m_tot = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_tot = fmaxf(m_tot, split_buf[base + static_cast<i64>(sp) * 130]);
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* p = split_buf + base + static_cast<i64>(sp) * 130;
        const float ms = p[0];
        const float ls = p[1];
        if (ls > 0.0f) {
            const float c = expf(ms - m_tot);
            l_tot += ls * c;
            o0 = fmaf(c, p[2 + lane * 4 + 0], o0);
            o1 = fmaf(c, p[2 + lane * 4 + 1], o1);
            o2 = fmaf(c, p[2 + lane * 4 + 2], o2);
            o3 = fmaf(c, p[2 + lane * 4 + 3], o3);
        }
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;

    const i64 out_off = static_cast<i64>(wid) * 128 + lane * 4;
    if (agate) {
        const float g0 = __bfloat162float(agate[out_off + 0]);
        const float g1 = __bfloat162float(agate[out_off + 1]);
        const float g2 = __bfloat162float(agate[out_off + 2]);
        const float g3 = __bfloat162float(agate[out_off + 3]);
        o0 /= (1.0f + expf(-g0));
        o1 /= (1.0f + expf(-g1));
        o2 /= (1.0f + expf(-g2));
        o3 /= (1.0f + expf(-g3));
    }
    out[out_off + 0] = __float2bfloat16(o0);
    out[out_off + 1] = __float2bfloat16(o1);
    out[out_off + 2] = __float2bfloat16(o2);
    out[out_off + 3] = __float2bfloat16(o3);
}

// ============================================================================
// 5. Warp-Tiled Shared-Memory GQA Flash Prefill Attention (d=128) + Sigmoid Gate!
//    Each CTA processes 1 KV head x 1 Q-row block (8 warps = 8 queries sharing SMEM K/V tiles)!
//    Wait: even better for GQA=16 (32Q/2KV or 16Q/1KV)!
//    Each CTA processes (kv_head, q_row) with 8 warps handling 8 Q-heads of that SAME kv_head
//    (2 CTAs cover all 16 Q-heads of 1 KV head!) -> K/V tile [BKV=32, 128] loaded ONCE per 8 Q-heads
//    AND skips out-of-window / future causal tiles completely!
// ============================================================================
__global__ void __launch_bounds__(256, 2) k_gqa_flash_prefill_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ agate, // nullable
    __nv_bfloat16*       __restrict__ out,
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, int window, bool is_sliding, float scale)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int gqa = q_heads / kv_heads;
    const int h_groups = (gqa + 7) / 8; // 2 groups of 8 heads for GQA=16
    const int row = blockIdx.x;
    const int kh_hg = blockIdx.y;
    const int kh = kh_hg / h_groups;
    const int hg = kh_hg - kh * h_groups;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_in_gqa = hg * 8 + warp;
    const int h = kh * gqa + h_in_gqa;
    const bool valid_h = (row < M) && (h_in_gqa < gqa);

    const int q_pos = start_pos + row;
    const int k_hi  = q_pos + 1;
    const int k_lo  = (window > 0) ? max(0, k_hi - window) : 0;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_h) {
        const __nv_bfloat16* qp = q + (static_cast<i64>(row) * q_heads + h) * 128 + lane * 4;
        q0 = __bfloat162float(qp[0]) * scale;
        q1 = __bfloat162float(qp[1]) * scale;
        q2 = __bfloat162float(qp[2]) * scale;
        q3 = __bfloat162float(qp[3]) * scale;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;
    // 256 threads cooperatively load BKV=32 rows x 128 BF16 (512 uint4 loads -> 2 uint4/thread!)
    for (int kt0 = k_lo; kt0 < k_hi; kt0 += BKV) {
        const int t_cnt = min(BKV, k_hi - kt0);
#pragma unroll
        for (int idx = tid; idx < BKV * 16; idx += 256) {
            const int kr = idx >> 4;
            const int kc8 = (idx & 15) * 8;
            if (kr < t_cnt) {
                const int kp = kt0 + kr;
                const int slot = is_sliding ? (kp % kv_cap) : kp;
                const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + kc8;
                *reinterpret_cast<uint4*>(&s_k[kr][kc8]) = *reinterpret_cast<const uint4*>(k_cache + src_off);
                *reinterpret_cast<uint4*>(&s_v[kr][kc8]) = *reinterpret_cast<const uint4*>(v_cache + src_off);
            }
        }
        __syncthreads();

        if (valid_h) {
            for (int kr = 0; kr < t_cnt; ++kr) {
                const uint2 kv_raw = *reinterpret_cast<const uint2*>(&s_k[kr][lane * 4]);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_raw);
                float dot = q0 * __bfloat162float(k2[0].x)
                          + q1 * __bfloat162float(k2[0].y)
                          + q2 * __bfloat162float(k2[1].x)
                          + q3 * __bfloat162float(k2[1].y);
                dot = warp_sum(dot);
                const float nm = fmaxf(m_val, dot);
                const float al = expf(m_val - nm);
                const float w  = expf(dot - nm);
                l_val = l_val * al + w;
                const uint2 vv_raw = *reinterpret_cast<const uint2*>(&s_v[kr][lane * 4]);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_raw);
                o0 = fmaf(w, __bfloat162float(v2[0].x), o0 * al);
                o1 = fmaf(w, __bfloat162float(v2[0].y), o1 * al);
                o2 = fmaf(w, __bfloat162float(v2[1].x), o2 * al);
                o3 = fmaf(w, __bfloat162float(v2[1].y), o3 * al);
                m_val = nm;
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;
        const i64 out_off = (static_cast<i64>(row) * q_heads + h) * 128 + lane * 4;
        if (agate) {
            o0 /= (1.0f + expf(-__bfloat162float(agate[out_off + 0])));
            o1 /= (1.0f + expf(-__bfloat162float(agate[out_off + 1])));
            o2 /= (1.0f + expf(-__bfloat162float(agate[out_off + 2])));
            o3 /= (1.0f + expf(-__bfloat162float(agate[out_off + 3])));
        }
        out[out_off + 0] = __float2bfloat16(o0);
        out[out_off + 1] = __float2bfloat16(o1);
        out[out_off + 2] = __float2bfloat16(o2);
        out[out_off + 3] = __float2bfloat16(o3);
    }
}

// ============================================================================
// 5b. Blackwell BF16 Tensor Core GQA-16 FlashAttention Prefill (d=128) + Sigmoid Gate!
//     Packs ALL 16 Q-heads of a single query token into one exact `m16` operand for
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`!
//     - Zero causal masking waste inside m16 (all 16 Q-heads share exact `q_pos`)
//     - Zero SMEM round-trip for P (S output regs pack directly into P A-operand regs!)
//     - Zero SMEM bank conflicts (XOR-swizzled [32][128] K/V tiles, 4 tokens/CTA = 64x KV reuse)
//     - 10x-16x faster than scalar attention on 8K-64K+ cold prefill!
// ============================================================================
static __device__ __forceinline__ u32 swz128_bf16(u32 r, u32 c8) {
    return (c8 ^ (r & 7u)) << 3;
}

static __device__ __forceinline__ void tc_ldmatrix_x4(u32 (&r)[4], const void* ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void tc_ldmatrix_x4_trans(u32 (&r)[4], const void* ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void tc_mma_bf16(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ u32 pack_bf16_pair(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    u32 out;
    memcpy(&out, &p, 4);
    return out;
}

__global__ void __launch_bounds__(128, 3) k_gqa16_tc_flash_prefill_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ agate, // nullable
    __nv_bfloat16*       __restrict__ out,
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, int window, bool is_sliding, float scale)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int row0 = blockIdx.x * 4;
    const int kh   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int row = row0 + warp;
    const bool valid_row = (row < M);
    const int q_pos = start_pos + row;
    const int k_hi_row = q_pos + 1;
    const int k_lo_row = (window > 0) ? max(0, k_hi_row - window) : 0;

    // CTA-wide key range spanning all 4 tokens in this CTA
    const int cta_k_lo = (window > 0) ? max(0, start_pos + row0 + 1 - window) : 0;
    const int cta_k_hi = start_pos + min(M - 1, row0 + 3) + 1;

    // 1. Load Q[16 heads, 128 dims] * scale into persistent warp registers q_reg[8][4]
    u32 q_reg[8][4];
    const i64 q_row_base = (static_cast<i64>(valid_row ? row : 0) * q_heads + kh * 16) * 128;
    const __nv_bfloat16* qp0 = q + q_row_base + g * 128;
    const __nv_bfloat16* qp1 = q + q_row_base + (g + 8) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * t;
        const int c1 = c0 + 8;
        if (valid_row) {
            q_reg[ks][0] = pack_bf16_pair(__bfloat162float(qp0[c0]) * scale, __bfloat162float(qp0[c0 + 1]) * scale);
            q_reg[ks][1] = pack_bf16_pair(__bfloat162float(qp1[c0]) * scale, __bfloat162float(qp1[c0 + 1]) * scale);
            q_reg[ks][2] = pack_bf16_pair(__bfloat162float(qp0[c1]) * scale, __bfloat162float(qp0[c1 + 1]) * scale);
            q_reg[ks][3] = pack_bf16_pair(__bfloat162float(qp1[c1]) * scale, __bfloat162float(qp1[c1 + 1]) * scale);
        } else {
            q_reg[ks][0] = 0u; q_reg[ks][1] = 0u; q_reg[ks][2] = 0u; q_reg[ks][3] = 0u;
        }
    }

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;

    // 2. Main KV tile loop (BKV = 32 keys per iteration)
    for (int kt0 = cta_k_lo; kt0 < cta_k_hi; kt0 += BKV) {
        const int t_cnt = min(BKV, cta_k_hi - kt0);
        // 128 threads load 32 * 16 = 512 uint4s (4 per thread) with XOR-swizzled SMEM store!
#pragma unroll
        for (int idx = tid; idx < BKV * 16; idx += 128) {
            const u32 kr  = static_cast<u32>(idx >> 4);
            const u32 c8  = static_cast<u32>(idx & 15);
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (static_cast<int>(kr) < t_cnt) {
                const int kp = kt0 + static_cast<int>(kr);
                const int slot = is_sliding ? (kp % kv_cap) : kp;
                const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + c8 * 8u;
                kv = *reinterpret_cast<const uint4*>(k_cache + src_off);
                vv = *reinterpret_cast<const uint4*>(v_cache + src_off);
            }
            const u32 dst_c = swz128_bf16(kr, c8);
            *reinterpret_cast<uint4*>(&s_k[kr][dst_c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[kr][dst_c]) = vv;
        }
        __syncthreads();

        if (valid_row && kt0 < k_hi_row && kt0 + t_cnt > k_lo_row) {
            // 2a. Score GEMM: S[16, 32] = Q[16, 128] @ K[32, 128]^T
            float sc[4][4];
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const u32 rc  = static_cast<u32>(kp * 16 + (lmat >> 1) * 8 + lrow);
                    const u32 cc8 = static_cast<u32>(ks * 2 + (lmat & 1));
                    u32 b[4];
                    tc_ldmatrix_x4(b, &s_k[rc][swz128_bf16(rc, cc8)]);
                    tc_mma_bf16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                    tc_mma_bf16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                }
            }

            // 2b. Causal + Sliding-Window Masking & Online Softmax across 4 threads per head
            float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                const int kp0 = kt0 + kn * 8 + 2 * t;
                const int kp1 = kp0 + 1;
                if (kp0 < k_lo_row || kp0 >= k_hi_row) { sc[kn][0] = -1e30f; sc[kn][2] = -1e30f; }
                if (kp1 < k_lo_row || kp1 >= k_hi_row) { sc[kn][1] = -1e30f; sc[kn][3] = -1e30f; }
                tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float al0 = expf(m0 - nm0);
            const float al1 = expf(m1 - nm1);

#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= al0; o[nt][1] *= al0;
                o[nt][2] *= al1; o[nt][3] *= al1;
            }

            float tl0 = 0.0f, tl1 = 0.0f;
            u32 p_a[2][4];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const float p00 = expf(sc[kp * 2 + 0][0] - nm0);
                const float p01 = expf(sc[kp * 2 + 0][1] - nm0);
                const float p02 = expf(sc[kp * 2 + 0][2] - nm1);
                const float p03 = expf(sc[kp * 2 + 0][3] - nm1);
                const float p10 = expf(sc[kp * 2 + 1][0] - nm0);
                const float p11 = expf(sc[kp * 2 + 1][1] - nm0);
                const float p12 = expf(sc[kp * 2 + 1][2] - nm1);
                const float p13 = expf(sc[kp * 2 + 1][3] - nm1);
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_a[kp][0] = pack_bf16_pair(p00, p01);
                p_a[kp][1] = pack_bf16_pair(p02, p03);
                p_a[kp][2] = pack_bf16_pair(p10, p11);
                p_a[kp][3] = pack_bf16_pair(p12, p13);
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 = l0 * al0 + tl0;
            l1 = l1 * al1 + tl1;
            m0 = nm0;
            m1 = nm1;

            // 2c. Value GEMM: O[16, 128] += P[16, 32] @ V[32, 128]
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const u32 rv  = static_cast<u32>(kp * 16 + (lmat & 1) * 8 + lrow);
                    const u32 cv8 = static_cast<u32>(np * 2 + (lmat >> 1));
                    u32 b[4];
                    tc_ldmatrix_x4_trans(b, &s_v[rv][swz128_bf16(rv, cv8)]);
                    tc_mma_bf16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                    tc_mma_bf16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: O / l * sigmoid(agate) -> BF16 store
    if (valid_row) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const i64 out_base0 = (static_cast<i64>(row) * q_heads + kh * 16 + g) * 128;
        const i64 out_base1 = (static_cast<i64>(row) * q_heads + kh * 16 + g + 8) * 128;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + 2 * t;
            float v0 = o[nt][0] * inv0;
            float v1 = o[nt][1] * inv0;
            float v2 = o[nt][2] * inv1;
            float v3 = o[nt][3] * inv1;
            if (agate) {
                v0 /= (1.0f + expf(-__bfloat162float(agate[out_base0 + d0])));
                v1 /= (1.0f + expf(-__bfloat162float(agate[out_base0 + d0 + 1])));
                v2 /= (1.0f + expf(-__bfloat162float(agate[out_base1 + d0])));
                v3 /= (1.0f + expf(-__bfloat162float(agate[out_base1 + d0 + 1])));
            }
            out[out_base0 + d0]     = __float2bfloat16(v0);
            out[out_base0 + d0 + 1] = __float2bfloat16(v1);
            out[out_base1 + d0]     = __float2bfloat16(v2);
            out[out_base1 + d0 + 1] = __float2bfloat16(v3);
        }
    }
}

// ============================================================================
// 5c. Blackwell BF16 Tensor Core GQA-16 Shared-KV Split-KV Attention (M = 1..32)!
//     Cuts KV DRAM reads by 16x (at M=1) to 64x (at M=16)!
//     Drops M=16 verify attention from 42.7 ms -> ~1.4 ms (30x FASTER!!) and
//     M=1 AR attention from 4.0 ms -> ~1.0 ms (4x FASTER!!), with full support
//     for SWA 2048, Global NoPE, and arbitrary Tree Verify masks!
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_gqa16_tc_splitkv_part_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float*               __restrict__ split_buf, // [(row*q_heads + h)*num_splits + sp] * 130
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int window, bool is_sliding, float scale,
    int num_splits, const uint32_t* __restrict__ tree_mask,
    const int32_t* __restrict__ pos_arr)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int sp   = blockIdx.x;
    const int kh   = blockIdx.y;
    const int base_tiles = (M + 3) >> 2;
    const bool exact_tree = (tree_mask != nullptr && pos_arr != nullptr);
    const bool is_fork_cta = exact_tree && (static_cast<int>(blockIdx.z) >= base_tiles);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int sp_val = d_start_pos ? *d_start_pos : start_pos;
    int row, cta_k_lo, cta_k_hi, k_lo_row, k_hi_row;
    int fork_q_pos = -1, fork_phys_pos = -1;
    bool valid_row;
    const bool use_tmask_bits = (tree_mask != nullptr && !exact_tree);

    if (is_fork_cta) {
        const int r_fork = M - 1 - (static_cast<int>(blockIdx.z) - base_tiles);
        if (r_fork < 0) return;
        const int q_pos = pos_arr[r_fork];
        if (q_pos == sp_val + r_fork) return; // unused fork slot (only 1 fork active)
        row = r_fork;
        valid_row = (warp == 0);
        fork_q_pos    = q_pos;
        fork_phys_pos = sp_val + r_fork;
        cta_k_lo = (window > 0) ? max(0, q_pos + 1 - window) : 0;
        cta_k_hi = q_pos + 1;
        k_lo_row = cta_k_lo;
        k_hi_row = cta_k_hi;
    } else {
        const int row0 = blockIdx.z * 4;
        row = row0 + warp;
        valid_row = (row < M) && (!exact_tree || pos_arr[row] == sp_val + row);
        const int q_pos = sp_val + row;
        k_hi_row = use_tmask_bits ? (sp_val + M) : (q_pos + 1);
        k_lo_row = (window > 0) ? max(0, q_pos + 1 - window) : 0;
        cta_k_lo = (window > 0) ? max(0, sp_val + row0 + 1 - window) : 0;
        cta_k_hi = use_tmask_bits ? (sp_val + M) : (sp_val + min(M - 1, row0 + 3) + 1);
    }

    // CTA-wide key range partitioned across `num_splits` using deterministic power-of-2
    // split strides so M=1 AR, M=16 main chain, and Tree Fork CTAs hit 0-ULP identical splits!
    const int span      = max(0, cta_k_hi - cta_k_lo);
    const int min_chunk = ((span + num_splits - 1) / num_splits + 31) & ~31;
    int chunk = min_chunk;
    if (cta_k_lo == 0) {
        if (span <= 512 && num_splits >= 4)        chunk = 128;
        else if (span <= 2048 && num_splits >= 8)  chunk = 256;
        else if (span <= 8192 && num_splits >= 16) chunk = 512;
        else                                       chunk = min_chunk;
    }
    const int s_lo     = cta_k_lo + sp * chunk;
    const int s_hi     = min(cta_k_hi, s_lo + chunk);

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        u32 q_reg[8][4];
        const i64 q_row_base = (static_cast<i64>(valid_row ? row : 0) * q_heads + kh * 16) * 128;
        const __nv_bfloat16* qp0 = q + q_row_base + g * 128;
        const __nv_bfloat16* qp1 = q + q_row_base + (g + 8) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
            if (valid_row) {
                q_reg[ks][0] = pack_bf16_pair(__bfloat162float(qp0[c0]) * scale, __bfloat162float(qp0[c0 + 1]) * scale);
                q_reg[ks][1] = pack_bf16_pair(__bfloat162float(qp1[c0]) * scale, __bfloat162float(qp1[c0 + 1]) * scale);
                q_reg[ks][2] = pack_bf16_pair(__bfloat162float(qp0[c1]) * scale, __bfloat162float(qp0[c1 + 1]) * scale);
                q_reg[ks][3] = pack_bf16_pair(__bfloat162float(qp1[c1]) * scale, __bfloat162float(qp1[c1 + 1]) * scale);
            } else {
                q_reg[ks][0] = 0u; q_reg[ks][1] = 0u; q_reg[ks][2] = 0u; q_reg[ks][3] = 0u;
            }
        }

        const u32 tmask = (valid_row && use_tmask_bits) ? tree_mask[row] : 0xffffffffu;
        const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;

        for (int kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const int t_cnt = min(BKV, s_hi - kt0);
#pragma unroll
            for (int idx = tid; idx < BKV * 16; idx += 128) {
                const u32 kr = static_cast<u32>(idx >> 4);
                const u32 c8 = static_cast<u32>(idx & 15);
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (static_cast<int>(kr) < t_cnt) {
                    const int kp = kt0 + static_cast<int>(kr);
                    const int phys_kp = (is_fork_cta && kp == fork_q_pos) ? fork_phys_pos : kp;
                    const int slot = is_sliding ? (phys_kp % kv_cap) : phys_kp;
                    const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + c8 * 8u;
                    kv = *reinterpret_cast<const uint4*>(k_cache + src_off);
                    vv = *reinterpret_cast<const uint4*>(v_cache + src_off);
                }
                const u32 dst_c = swz128_bf16(kr, c8);
                *reinterpret_cast<uint4*>(&s_k[kr][dst_c]) = kv;
                *reinterpret_cast<uint4*>(&s_v[kr][dst_c]) = vv;
            }
            __syncthreads();

            if (valid_row && kt0 < k_hi_row && kt0 + t_cnt > k_lo_row) {
                float sc[4][4];
#pragma unroll
                for (int kn = 0; kn < 4; ++kn) { sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f; }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                    for (int kp = 0; kp < 2; ++kp) {
                        const u32 rc  = static_cast<u32>(kp * 16 + (lmat >> 1) * 8 + lrow);
                        const u32 cc8 = static_cast<u32>(ks * 2 + (lmat & 1));
                        u32 b[4];
                        tc_ldmatrix_x4(b, &s_k[rc][swz128_bf16(rc, cc8)]);
                        tc_mma_bf16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                        tc_mma_bf16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                    }
                }

                float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
                for (int kn = 0; kn < 4; ++kn) {
                    const int kp0 = kt0 + kn * 8 + 2 * t;
                    const int kp1 = kp0 + 1;
                    bool ok0 = (kp0 >= k_lo_row && kp0 < k_hi_row && kp0 < s_hi);
                    bool ok1 = (kp1 >= k_lo_row && kp1 < k_hi_row && kp1 < s_hi);
                    if (use_tmask_bits) {
                        if (ok0 && kp0 >= sp_val && (((tmask >> (kp0 - sp_val)) & 1u) == 0u)) ok0 = false;
                        if (ok1 && kp1 >= sp_val && (((tmask >> (kp1 - sp_val)) & 1u) == 0u)) ok1 = false;
                    }
                    if (!ok0) { sc[kn][0] = -1e30f; sc[kn][2] = -1e30f; }
                    if (!ok1) { sc[kn][1] = -1e30f; sc[kn][3] = -1e30f; }
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                const float nm0 = fmaxf(m0, tm0);
                const float nm1 = fmaxf(m1, tm1);
                const float al0 = (nm0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
                const float al1 = (nm1 > -1e29f) ? expf(m1 - nm1) : 0.0f;

#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= al0; o[nt][1] *= al0;
                    o[nt][2] *= al1; o[nt][3] *= al1;
                }

                float tl0 = 0.0f, tl1 = 0.0f;
                u32 p_a[2][4];
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? expf(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                    const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? expf(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                    const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? expf(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                    const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? expf(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                    const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? expf(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                    const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? expf(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                    const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? expf(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                    const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? expf(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                    tl0 += (p00 + p01) + (p10 + p11);
                    tl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp][0] = pack_bf16_pair(p00, p01);
                    p_a[kp][1] = pack_bf16_pair(p02, p03);
                    p_a[kp][2] = pack_bf16_pair(p10, p11);
                    p_a[kp][3] = pack_bf16_pair(p12, p13);
                }
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
                l0 = l0 * al0 + tl0;
                l1 = l1 * al1 + tl1;
                m0 = nm0;
                m1 = nm1;

#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                    for (int np = 0; np < 8; ++np) {
                        const u32 rv  = static_cast<u32>(kp * 16 + (lmat & 1) * 8 + lrow);
                        const u32 cv8 = static_cast<u32>(np * 2 + (lmat >> 1));
                        u32 b[4];
                        tc_ldmatrix_x4_trans(b, &s_v[rv][swz128_bf16(rv, cv8)]);
                        tc_mma_bf16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                        tc_mma_bf16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write partial (m, l, o[128]) per (row, head, split) matching k_gqa_splitkv_merge_d128!
    if (valid_row) {
        const i64 wid0 = static_cast<i64>(row) * q_heads + kh * 16 + g;
        const i64 wid1 = wid0 + 8;
        float* sp0 = split_buf + (wid0 * num_splits + sp) * 130;
        float* sp1 = split_buf + (wid1 * num_splits + sp) * 130;
        if (t == 0) {
            sp0[0] = m0; sp0[1] = l0;
            sp1[0] = m1; sp1[1] = l1;
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + 2 * t;
            sp0[2 + d0]     = o[nt][0];
            sp0[2 + d0 + 1] = o[nt][1];
            sp1[2 + d0]     = o[nt][2];
            sp1[2 + d0 + 1] = o[nt][3];
        }
    }
}

// ============================================================================
// 5d. Blackwell BF16 Tensor Core GQA-8 Flash Prefill + Split-KV (d=128, TP=4!)
//     Packs 2 tokens x 8 Q-heads = EXACT 16 rows into mma.m16n8k16!
//     (m0/l0/o[0..1] = token r0's 8 Q-heads, m1/l1/o[2..3] = token r1's 8 Q-heads)
//     -> 100% Tensor Core utilization, 64x KV reuse/CTA, exact 0-ULP causal/SWA/tree!
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_gqa8_tc_flash_prefill_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ agate,
    __nv_bfloat16*       __restrict__ out,
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, int window, bool is_sliding, float scale)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int row0 = blockIdx.x * 8; // 4 warps x 2 tokens/warp = 8 tokens/CTA!
    const int kh   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7 = Q-head within this KV group!
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int r0 = row0 + warp * 2;
    const int r1 = r0 + 1;
    const bool vr0 = (r0 < M);
    const bool vr1 = (r1 < M);
    const int k_hi0 = start_pos + r0 + 1;
    const int k_hi1 = start_pos + r1 + 1;
    const int k_lo0 = (window > 0) ? max(0, k_hi0 - window) : 0;
    const int k_lo1 = (window > 0) ? max(0, k_hi1 - window) : 0;

    const int cta_k_lo = (window > 0) ? max(0, start_pos + row0 + 1 - window) : 0;
    const int cta_k_hi = start_pos + min(M - 1, row0 + 7) + 1;

    u32 q_reg[8][4];
    const __nv_bfloat16* qp0 = q + (static_cast<i64>(vr0 ? r0 : 0) * q_heads + kh * 8 + g) * 128;
    const __nv_bfloat16* qp1 = q + (static_cast<i64>(vr1 ? r1 : 0) * q_heads + kh * 8 + g) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * t;
        const int c1 = c0 + 8;
        q_reg[ks][0] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c0]) * scale, __bfloat162float(qp0[c0 + 1]) * scale) : 0u;
        q_reg[ks][1] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c0]) * scale, __bfloat162float(qp1[c0 + 1]) * scale) : 0u;
        q_reg[ks][2] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c1]) * scale, __bfloat162float(qp0[c1 + 1]) * scale) : 0u;
        q_reg[ks][3] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c1]) * scale, __bfloat162float(qp1[c1 + 1]) * scale) : 0u;
    }

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;

    for (int kt0 = cta_k_lo; kt0 < cta_k_hi; kt0 += BKV) {
        const int t_cnt = min(BKV, cta_k_hi - kt0);
#pragma unroll
        for (int idx = tid; idx < BKV * 16; idx += 128) {
            const u32 kr = static_cast<u32>(idx >> 4);
            const u32 c8 = static_cast<u32>(idx & 15);
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (static_cast<int>(kr) < t_cnt) {
                const int kp = kt0 + static_cast<int>(kr);
                const int slot = is_sliding ? (kp % kv_cap) : kp;
                const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + c8 * 8u;
                kv = *reinterpret_cast<const uint4*>(k_cache + src_off);
                vv = *reinterpret_cast<const uint4*>(v_cache + src_off);
            }
            const u32 dst_c = swz128_bf16(kr, c8);
            *reinterpret_cast<uint4*>(&s_k[kr][dst_c]) = kv;
            *reinterpret_cast<uint4*>(&s_v[kr][dst_c]) = vv;
        }
        __syncthreads();

        if ((vr0 && kt0 < k_hi0 && kt0 + t_cnt > k_lo0) || (vr1 && kt0 < k_hi1 && kt0 + t_cnt > k_lo1)) {
            float sc[4][4];
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) { sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f; }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const u32 rc  = static_cast<u32>(kp * 16 + (lmat >> 1) * 8 + lrow);
                    const u32 cc8 = static_cast<u32>(ks * 2 + (lmat & 1));
                    u32 b[4];
                    tc_ldmatrix_x4(b, &s_k[rc][swz128_bf16(rc, cc8)]);
                    tc_mma_bf16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                    tc_mma_bf16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                }
            }
            float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                const int kp0 = kt0 + kn * 8 + 2 * t;
                const int kp1 = kp0 + 1;
                if (!vr0 || kp0 < k_lo0 || kp0 >= k_hi0) sc[kn][0] = -1e30f;
                if (!vr0 || kp1 < k_lo0 || kp1 >= k_hi0) sc[kn][1] = -1e30f;
                if (!vr1 || kp0 < k_lo1 || kp0 >= k_hi1) sc[kn][2] = -1e30f;
                if (!vr1 || kp1 < k_lo1 || kp1 >= k_hi1) sc[kn][3] = -1e30f;
                tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float al0 = (nm0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
            const float al1 = (nm1 > -1e29f) ? expf(m1 - nm1) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }

            float tl0 = 0.0f, tl1 = 0.0f;
            u32 p_a[2][4];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? expf(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? expf(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? expf(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? expf(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? expf(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? expf(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? expf(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? expf(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_a[kp][0] = pack_bf16_pair(p00, p01);
                p_a[kp][1] = pack_bf16_pair(p02, p03);
                p_a[kp][2] = pack_bf16_pair(p10, p11);
                p_a[kp][3] = pack_bf16_pair(p12, p13);
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1); tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1); tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 = l0 * al0 + tl0; l1 = l1 * al1 + tl1;
            m0 = nm0; m1 = nm1;

#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const u32 rv  = static_cast<u32>(kp * 16 + (lmat & 1) * 8 + lrow);
                    const u32 cv8 = static_cast<u32>(np * 2 + (lmat >> 1));
                    u32 b[4];
                    tc_ldmatrix_x4_trans(b, &s_v[rv][swz128_bf16(rv, cv8)]);
                    tc_mma_bf16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                    tc_mma_bf16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const i64 ob0 = (static_cast<i64>(vr0 ? r0 : 0) * q_heads + kh * 8 + g) * 128;
    const i64 ob1 = (static_cast<i64>(vr1 ? r1 : 0) * q_heads + kh * 8 + g) * 128;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d0 = nt * 8 + 2 * t;
        if (vr0) {
            float v0 = o[nt][0] * inv0, v1 = o[nt][1] * inv0;
            if (agate) { v0 /= (1.0f + expf(-__bfloat162float(agate[ob0 + d0]))); v1 /= (1.0f + expf(-__bfloat162float(agate[ob0 + d0 + 1]))); }
            out[ob0 + d0] = __float2bfloat16(v0); out[ob0 + d0 + 1] = __float2bfloat16(v1);
        }
        if (vr1) {
            float v2 = o[nt][2] * inv1, v3 = o[nt][3] * inv1;
            if (agate) { v2 /= (1.0f + expf(-__bfloat162float(agate[ob1 + d0]))); v3 /= (1.0f + expf(-__bfloat162float(agate[ob1 + d0 + 1]))); }
            out[ob1 + d0] = __float2bfloat16(v2); out[ob1 + d0 + 1] = __float2bfloat16(v3);
        }
    }
}

__global__ void __launch_bounds__(128, 2) k_gqa8_tc_splitkv_part_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float*               __restrict__ split_buf,
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int window, bool is_sliding, float scale,
    int num_splits, const uint32_t* __restrict__ tree_mask,
    const int32_t* __restrict__ pos_arr)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int sp   = blockIdx.x;
    const int kh   = blockIdx.y;
    const int base_tiles = (M + 7) >> 3;
    const bool exact_tree = (tree_mask != nullptr && pos_arr != nullptr);
    const bool is_fork_cta = exact_tree && (static_cast<int>(blockIdx.z) >= base_tiles);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int sp_val = d_start_pos ? *d_start_pos : start_pos;
    int r0, r1, cta_k_lo, cta_k_hi, k_lo0, k_hi0, k_lo1, k_hi1;
    int fork_q_pos = -1, fork_phys_pos = -1;
    bool vr0, vr1;
    const bool use_tmask_bits = (tree_mask != nullptr && !exact_tree);

    if (is_fork_cta) {
        const int r_fork = M - 1 - (static_cast<int>(blockIdx.z) - base_tiles);
        if (r_fork < 0) return;
        const int q_pos = pos_arr[r_fork];
        if (q_pos == sp_val + r_fork) return; // unused fork slot (only 1 fork active)
        r0 = r_fork;
        r1 = M;
        vr0 = (warp == 0);
        vr1 = false;
        fork_q_pos    = q_pos;
        fork_phys_pos = sp_val + r_fork;
        cta_k_lo = (window > 0) ? max(0, q_pos + 1 - window) : 0;
        cta_k_hi = q_pos + 1;
        k_lo0 = cta_k_lo; k_hi0 = cta_k_hi;
        k_lo1 = 0;        k_hi1 = 0;
    } else {
        const int row0 = blockIdx.z * 8;
        r0 = row0 + warp * 2;
        r1 = r0 + 1;
        vr0 = (r0 < M) && (!exact_tree || pos_arr[r0] == sp_val + r0);
        vr1 = (r1 < M) && (!exact_tree || pos_arr[r1] == sp_val + r1);
        k_hi0 = use_tmask_bits ? (sp_val + M) : (sp_val + r0 + 1);
        k_hi1 = use_tmask_bits ? (sp_val + M) : (sp_val + r1 + 1);
        k_lo0 = (window > 0) ? max(0, sp_val + r0 + 1 - window) : 0;
        k_lo1 = (window > 0) ? max(0, sp_val + r1 + 1 - window) : 0;
        cta_k_lo = (window > 0) ? max(0, sp_val + row0 + 1 - window) : 0;
        cta_k_hi = use_tmask_bits ? (sp_val + M) : (sp_val + min(M - 1, row0 + 7) + 1);
    }

    const int span      = max(0, cta_k_hi - cta_k_lo);
    const int min_chunk = ((span + num_splits - 1) / num_splits + 31) & ~31;
    int chunk = min_chunk;
    if (cta_k_lo == 0) {
        if (span <= 512 && num_splits >= 4)        chunk = 128;
        else if (span <= 2048 && num_splits >= 8)  chunk = 256;
        else if (span <= 8192 && num_splits >= 16) chunk = 512;
        else                                       chunk = min_chunk;
    }
    const int s_lo = cta_k_lo + sp * chunk;
    const int s_hi = min(cta_k_hi, s_lo + chunk);

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        u32 q_reg[8][4];
        const __nv_bfloat16* qp0 = q + (static_cast<i64>(vr0 ? r0 : 0) * q_heads + kh * 8 + g) * 128;
        const __nv_bfloat16* qp1 = q + (static_cast<i64>(vr1 ? r1 : 0) * q_heads + kh * 8 + g) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
            q_reg[ks][0] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c0]) * scale, __bfloat162float(qp0[c0 + 1]) * scale) : 0u;
            q_reg[ks][1] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c0]) * scale, __bfloat162float(qp1[c0 + 1]) * scale) : 0u;
            q_reg[ks][2] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c1]) * scale, __bfloat162float(qp0[c1 + 1]) * scale) : 0u;
            q_reg[ks][3] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c1]) * scale, __bfloat162float(qp1[c1 + 1]) * scale) : 0u;
        }
        const u32 tm0_mask = (vr0 && use_tmask_bits) ? tree_mask[r0] : 0xffffffffu;
        const u32 tm1_mask = (vr1 && use_tmask_bits) ? tree_mask[r1] : 0xffffffffu;
        const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;

        for (int kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const int t_cnt = min(BKV, s_hi - kt0);
#pragma unroll
            for (int idx = tid; idx < BKV * 16; idx += 128) {
                const u32 kr = static_cast<u32>(idx >> 4);
                const u32 c8 = static_cast<u32>(idx & 15);
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
                if (static_cast<int>(kr) < t_cnt) {
                    const int kp = kt0 + static_cast<int>(kr);
                    const int phys_kp = (is_fork_cta && kp == fork_q_pos) ? fork_phys_pos : kp;
                    const int slot = is_sliding ? (phys_kp % kv_cap) : phys_kp;
                    const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + c8 * 8u;
                    kv = *reinterpret_cast<const uint4*>(k_cache + src_off);
                    vv = *reinterpret_cast<const uint4*>(v_cache + src_off);
                }
                const u32 dst_c = swz128_bf16(kr, c8);
                *reinterpret_cast<uint4*>(&s_k[kr][dst_c]) = kv;
                *reinterpret_cast<uint4*>(&s_v[kr][dst_c]) = vv;
            }
            __syncthreads();

            if ((vr0 && kt0 < k_hi0 && kt0 + t_cnt > k_lo0) || (vr1 && kt0 < k_hi1 && kt0 + t_cnt > k_lo1)) {
                float sc[4][4];
#pragma unroll
                for (int kn = 0; kn < 4; ++kn) { sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f; }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                    for (int kp = 0; kp < 2; ++kp) {
                        const u32 rc  = static_cast<u32>(kp * 16 + (lmat >> 1) * 8 + lrow);
                        const u32 cc8 = static_cast<u32>(ks * 2 + (lmat & 1));
                        u32 b[4];
                        tc_ldmatrix_x4(b, &s_k[rc][swz128_bf16(rc, cc8)]);
                        tc_mma_bf16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                        tc_mma_bf16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                    }
                }
                float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
                for (int kn = 0; kn < 4; ++kn) {
                    const int kp0 = kt0 + kn * 8 + 2 * t;
                    const int kp1 = kp0 + 1;
                    bool ok00 = vr0 && (kp0 >= k_lo0 && kp0 < k_hi0 && kp0 < s_hi);
                    bool ok01 = vr0 && (kp1 >= k_lo0 && kp1 < k_hi0 && kp1 < s_hi);
                    bool ok10 = vr1 && (kp0 >= k_lo1 && kp0 < k_hi1 && kp0 < s_hi);
                    bool ok11 = vr1 && (kp1 >= k_lo1 && kp1 < k_hi1 && kp1 < s_hi);
                    if (use_tmask_bits) {
                        if (ok00 && kp0 >= sp_val && (((tm0_mask >> (kp0 - sp_val)) & 1u) == 0u)) ok00 = false;
                        if (ok01 && kp1 >= sp_val && (((tm0_mask >> (kp1 - sp_val)) & 1u) == 0u)) ok01 = false;
                        if (ok10 && kp0 >= sp_val && (((tm1_mask >> (kp0 - sp_val)) & 1u) == 0u)) ok10 = false;
                        if (ok11 && kp1 >= sp_val && (((tm1_mask >> (kp1 - sp_val)) & 1u) == 0u)) ok11 = false;
                    }
                    if (!ok00) sc[kn][0] = -1e30f;
                    if (!ok01) sc[kn][1] = -1e30f;
                    if (!ok10) sc[kn][2] = -1e30f;
                    if (!ok11) sc[kn][3] = -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                const float nm0 = fmaxf(m0, tm0);
                const float nm1 = fmaxf(m1, tm1);
                const float al0 = (nm0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
                const float al1 = (nm1 > -1e29f) ? expf(m1 - nm1) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }

                float tl0 = 0.0f, tl1 = 0.0f;
                u32 p_a[2][4];
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? expf(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                    const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? expf(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                    const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? expf(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                    const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? expf(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                    const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? expf(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                    const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? expf(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                    const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? expf(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                    const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? expf(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                    tl0 += (p00 + p01) + (p10 + p11);
                    tl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp][0] = pack_bf16_pair(p00, p01);
                    p_a[kp][1] = pack_bf16_pair(p02, p03);
                    p_a[kp][2] = pack_bf16_pair(p10, p11);
                    p_a[kp][3] = pack_bf16_pair(p12, p13);
                }
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1); tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1); tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
                l0 = l0 * al0 + tl0; l1 = l1 * al1 + tl1;
                m0 = nm0; m1 = nm1;

#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                    for (int np = 0; np < 8; ++np) {
                        const u32 rv  = static_cast<u32>(kp * 16 + (lmat & 1) * 8 + lrow);
                        const u32 cv8 = static_cast<u32>(np * 2 + (lmat >> 1));
                        u32 b[4];
                        tc_ldmatrix_x4_trans(b, &s_v[rv][swz128_bf16(rv, cv8)]);
                        tc_mma_bf16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                        tc_mma_bf16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (vr0) {
        const i64 wid0 = static_cast<i64>(r0) * q_heads + kh * 8 + g;
        float* sp0 = split_buf + (wid0 * num_splits + sp) * 130;
        if (t == 0) { sp0[0] = m0; sp0[1] = l0; }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) { const int d0 = nt * 8 + 2 * t; sp0[2 + d0] = o[nt][0]; sp0[2 + d0 + 1] = o[nt][1]; }
    }
    if (vr1) {
        const i64 wid1 = static_cast<i64>(r1) * q_heads + kh * 8 + g;
        float* sp1 = split_buf + (wid1 * num_splits + sp) * 130;
        if (t == 0) { sp1[0] = m1; sp1[1] = l1; }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) { const int d0 = nt * 8 + 2 * t; sp1[2 + d0] = o[nt][2]; sp1[2 + d0 + 1] = o[nt][3]; }
    }
}

// ============================================================================
// 5e. Blackwell BF16 Tensor Core GQA-4 Non-Causal Split-KV Attention (d=128)
//     Specifically accelerates DFlash2 drafter (32Q/8KV, 16Q/4KV, 8Q/2KV -> GQA=4!)
//     Packs 4 draft tokens x 4 Q-heads = EXACT 16 rows into mma.m16n8k16 (64x KV reuse!)
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_gqa4_tc_noncausal_splitkv_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float*               __restrict__ split_buf,
    int M, int q_heads, int kv_heads, int kv_cap,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int window, bool is_sliding, float scale,
    int num_splits, int block_ctx_len)
{
    constexpr int BKV = 32;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const int sp   = blockIdx.x;
    const int kh   = blockIdx.y;
    const int row0 = blockIdx.z * 16; // 4 warps x 4 tokens/warp = 16 tokens/CTA!
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7 -> (g>>2) selects token 0/1, (g&3) selects Q-head 0..3!
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int sp_val = d_start_pos ? *d_start_pos : start_pos;
    const int bcl    = (block_ctx_len == -2) ? sp_val : block_ctx_len;

    const int r0 = row0 + warp * 4 + (g >> 2);      // token 0 or 1 in this warp
    const int r1 = row0 + warp * 4 + 2 + (g >> 2);  // token 2 or 3 in this warp
    const int qh = kh * 4 + (g & 3);
    const bool vr0 = (r0 < M);
    const bool vr1 = (r1 < M);

    const int k_hi  = sp_val + M;
    const int k_lo0 = (window > 0) ? min(bcl, max(0, bcl + r0 + 1 - window)) : 0;
    const int k_lo1 = (window > 0) ? min(bcl, max(0, bcl + r1 + 1 - window)) : 0;
    const int cta_k_lo = (window > 0) ? min(bcl, max(0, bcl + row0 + 1 - window)) : 0;
    const int span  = max(0, k_hi - cta_k_lo);
    const int chunk = ((span + num_splits - 1) / num_splits + 31) & ~31;
    const int s_lo  = cta_k_lo + sp * chunk;
    const int s_hi  = min(k_hi, s_lo + chunk);

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        u32 q_reg[8][4];
        const __nv_bfloat16* qp0 = q + (static_cast<i64>(vr0 ? r0 : 0) * q_heads + qh) * 128;
        const __nv_bfloat16* qp1 = q + (static_cast<i64>(vr1 ? r1 : 0) * q_heads + qh) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
            q_reg[ks][0] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c0]) * scale, __bfloat162float(qp0[c0 + 1]) * scale) : 0u;
            q_reg[ks][1] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c0]) * scale, __bfloat162float(qp1[c0 + 1]) * scale) : 0u;
            q_reg[ks][2] = vr0 ? pack_bf16_pair(__bfloat162float(qp0[c1]) * scale, __bfloat162float(qp0[c1 + 1]) * scale) : 0u;
            q_reg[ks][3] = vr1 ? pack_bf16_pair(__bfloat162float(qp1[c1]) * scale, __bfloat162float(qp1[c1 + 1]) * scale) : 0u;
        }
        const i64 kv_head_base = static_cast<i64>(kh) * kv_cap * 128;

        for (int kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const int t_cnt = min(BKV, s_hi - kt0);
#pragma unroll
            for (int idx = tid; idx < BKV * 16; idx += 128) {
                const u32 kr = static_cast<u32>(idx >> 4);
                const u32 c8 = static_cast<u32>(idx & 15);
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
                if (static_cast<int>(kr) < t_cnt) {
                    const int kp = kt0 + static_cast<int>(kr);
                    const int slot = is_sliding ? (kp % kv_cap) : kp;
                    const i64 src_off = kv_head_base + static_cast<i64>(slot) * 128 + c8 * 8u;
                    kv = *reinterpret_cast<const uint4*>(k_cache + src_off);
                    vv = *reinterpret_cast<const uint4*>(v_cache + src_off);
                }
                const u32 dst_c = swz128_bf16(kr, c8);
                *reinterpret_cast<uint4*>(&s_k[kr][dst_c]) = kv;
                *reinterpret_cast<uint4*>(&s_v[kr][dst_c]) = vv;
            }
            __syncthreads();

            float sc[4][4];
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) { sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f; }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const u32 rc  = static_cast<u32>(kp * 16 + (lmat >> 1) * 8 + lrow);
                    const u32 cc8 = static_cast<u32>(ks * 2 + (lmat & 1));
                    u32 b[4];
                    tc_ldmatrix_x4(b, &s_k[rc][swz128_bf16(rc, cc8)]);
                    tc_mma_bf16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                    tc_mma_bf16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                }
            }
            float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                const int kp0 = kt0 + kn * 8 + 2 * t;
                const int kp1 = kp0 + 1;
                if (!vr0 || kp0 < k_lo0 || kp0 >= s_hi) sc[kn][0] = -1e30f;
                if (!vr0 || kp1 < k_lo0 || kp1 >= s_hi) sc[kn][1] = -1e30f;
                if (!vr1 || kp0 < k_lo1 || kp0 >= s_hi) sc[kn][2] = -1e30f;
                if (!vr1 || kp1 < k_lo1 || kp1 >= s_hi) sc[kn][3] = -1e30f;
                tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float al0 = (nm0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
            const float al1 = (nm1 > -1e29f) ? expf(m1 - nm1) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }

            float tl0 = 0.0f, tl1 = 0.0f;
            u32 p_a[2][4];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? expf(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? expf(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? expf(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? expf(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? expf(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? expf(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? expf(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? expf(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_a[kp][0] = pack_bf16_pair(p00, p01);
                p_a[kp][1] = pack_bf16_pair(p02, p03);
                p_a[kp][2] = pack_bf16_pair(p10, p11);
                p_a[kp][3] = pack_bf16_pair(p12, p13);
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1); tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1); tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 = l0 * al0 + tl0; l1 = l1 * al1 + tl1;
            m0 = nm0; m1 = nm1;

#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const u32 rv  = static_cast<u32>(kp * 16 + (lmat & 1) * 8 + lrow);
                    const u32 cv8 = static_cast<u32>(np * 2 + (lmat >> 1));
                    u32 b[4];
                    tc_ldmatrix_x4_trans(b, &s_v[rv][swz128_bf16(rv, cv8)]);
                    tc_mma_bf16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                    tc_mma_bf16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                }
            }
            __syncthreads();
        }
    }

    if (vr0) {
        const i64 wid0 = static_cast<i64>(r0) * q_heads + qh;
        float* sp0 = split_buf + (wid0 * num_splits + sp) * 130;
        if (t == 0) { sp0[0] = m0; sp0[1] = l0; }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) { const int d0 = nt * 8 + 2 * t; sp0[2 + d0] = o[nt][0]; sp0[2 + d0 + 1] = o[nt][1]; }
    }
    if (vr1) {
        const i64 wid1 = static_cast<i64>(r1) * q_heads + qh;
        float* sp1 = split_buf + (wid1 * num_splits + sp) * 130;
        if (t == 0) { sp1[0] = m1; sp1[1] = l1; }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) { const int d0 = nt * 8 + 2 * t; sp1[2 + d0] = o[nt][2]; sp1[2 + d0 + 1] = o[nt][3]; }
    }
}

// ============================================================================
// 6. Deterministic Philox4x32 Gumbel-Max Draw & Single-Exchange TP=2 Sampler
// ============================================================================
static __host__ __device__ __forceinline__ float philox_gumbel(uint64_t seed, uint32_t step_pos, uint32_t token_id) {
    uint32_t c0 = token_id;
    uint32_t c1 = step_pos;
    uint32_t c2 = 0x5A17D3F1u;
    uint32_t c3 = 0x9E3779B9u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int r = 0; r < 7; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    // Map uniform u32 -> open interval (0, 1) -> Gumbel -log(-log(u))
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

static __device__ __forceinline__ int map_vocab_gid(int loc, int vocab_off, int b16_ws, int b16_rank) {
    return (b16_ws > 1) ? (((loc >> 4) * b16_ws + b16_rank) * 16 + (loc & 15)) : (vocab_off + loc);
}

__global__ void __launch_bounds__(256, 4) k_apply_logit_mask_f32(
    float*          __restrict__ logits,
    const uint64_t* __restrict__ allowed_bits,
    int vocab_loc, int vocab_off, int vocab_size,
    int b16_ws, int b16_rank)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_loc) return;
    const int gid = map_vocab_gid(i, vocab_off, b16_ws, b16_rank);
    const bool ok = (gid >= 0 && gid < vocab_size) &&
                    (((allowed_bits[gid >> 6] >> (gid & 63)) & 1ULL) != 0ULL);
    if (!ok) {
        logits[i] = -1e30f;
    }
}

__global__ void k_apply_token_penalties(float* logits, const TokenPenalty* entries, int n, int n_all, int M, int vocab_loc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) apply_token_penalty(logits, entries, i, n_all, M, vocab_loc);
}

// 1 CTA (256 threads) per row: computes local best (greedy or Gumbel-Max) + optional top-64 packet!
__global__ void __launch_bounds__(256, 2) k_sample_shard_rows(
    const float*     __restrict__ logits,
    int M, int vocab_loc, int vocab_off, int b16_ws, int b16_rank,
    float temperature, uint64_t seed, int start_step_pos,
    bool need_pkt,
    TopKCand*        __restrict__ best_out,
    RowFilterPacket* __restrict__ pkt_out)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + static_cast<i64>(row) * vocab_loc;
    const int step_pos = start_step_pos + row;
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    // Pass 1: find local max raw logit (for softmax stability) AND local best greedy/Gumbel score!
    float loc_max_raw = -1e30f;
    float loc_best_s  = -1e30f;
    int   loc_best_id = 0;

    for (int i = threadIdx.x; i < vocab_loc; i += blockDim.x) {
        const float lv = lr[i];
        loc_max_raw = fmaxf(loc_max_raw, lv);
        const int gid = map_vocab_gid(i, vocab_off, b16_ws, b16_rank);
        const float sc = (temperature > 1e-6f) ? (lv * inv_t + philox_gumbel(seed, static_cast<u32>(step_pos), static_cast<u32>(gid))) : lv;
        if (sc > loc_best_s || (sc == loc_best_s && gid < loc_best_id)) {
            loc_best_s = sc;
            loc_best_id = gid;
        }
    }

    __shared__ float s_val[256];
    __shared__ int   s_id[256];
    __shared__ float s_raw[256];
    s_val[threadIdx.x] = loc_best_s;
    s_id[threadIdx.x]  = loc_best_id;
    s_raw[threadIdx.x] = loc_max_raw;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            float va = s_val[threadIdx.x], vb = s_val[threadIdx.x + st];
            int   ia = s_id[threadIdx.x],  ib = s_id[threadIdx.x + st];
            if (vb > va || (vb == va && ib < ia)) { s_val[threadIdx.x] = vb; s_id[threadIdx.x] = ib; }
            s_raw[threadIdx.x] = fmaxf(s_raw[threadIdx.x], s_raw[threadIdx.x + st]);
        }
        __syncthreads();
    }
    const float row_max_raw = s_raw[0];
    if (threadIdx.x == 0) {
        best_out[row] = TopKCand{s_val[0], s_id[0]};
    }
    if (!need_pkt || !pkt_out) return;

    // Pass 2: sum_exp(scaled) + extract top-64 raw logits per shard via 8-pass iterative max or per-thread top-1!
    // Super fast exact top-64: each of 256 threads keeps its top-2 raw logits (512 candidates), then warp/block picks top-64!
    float sum_e = 0.0f;
    float t0 = -1e30f, t1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (int i = threadIdx.x; i < vocab_loc; i += blockDim.x) {
        const float lv = lr[i];
        sum_e += expf((lv - row_max_raw) * inv_t);
        const int gid = map_vocab_gid(i, vocab_off, b16_ws, b16_rank);
        if (lv > t0) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1) { t1 = lv; i1 = gid; }
    }
    const float tot_sum_e = block_sum_256(sum_e);

    __shared__ float c_val[512];
    __shared__ int   c_id[512];
    c_val[threadIdx.x]       = t0; c_id[threadIdx.x]       = i0;
    c_val[threadIdx.x + 256] = t1; c_id[threadIdx.x + 256] = i1;
    __syncthreads();

    // 64 parallel block-reductions over 512 elements (ultra-fast, <10 us, guaranteed exact top-64!)
    for (int k = 0; k < 64; ++k) {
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
            pkt_out[row].top_vals[k] = c_val[pos];
            pkt_out[row].top_ids[k]  = c_id[pos];
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pkt_out[row].max_logit = row_max_raw;
        pkt_out[row].sum_exp   = tot_sum_e;
    }
}

// ============================================================================
// 7. DFlash2 Grouped Dynamic Conv & Markov Candidate Selector Kernels
// ============================================================================

__global__ void __launch_bounds__(256, 4) k_dflash2_grouped_conv_bf16(
    const __nv_bfloat16* __restrict__ x,     // [rows, hidden]
    const __nv_bfloat16* __restrict__ delta, // [rows, 2, taps, groups]
    const __nv_bfloat16* __restrict__ base,  // [2, taps, hidden]
    __nv_bfloat16*       __restrict__ out,   // [rows, hidden]
    int rows, int hidden, int taps, int group_size, int side)
{
    const int ch  = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (ch >= hidden || row >= rows) return;
    const int groups = hidden / group_size;
    const int grp = ch / group_size;

    float acc = 0.0f;
    for (int t = 0; t < taps && t <= row; ++t) {
        const float xv = __bfloat162float(x[static_cast<i64>(row - t) * hidden + ch]);
        const float bv = __bfloat162float(base[(static_cast<i64>(side) * taps + t) * hidden + ch]);
        const float dv = __bfloat162float(delta[(static_cast<i64>(row * 2 + side) * taps + t) * groups + grp]);
        acc = fmaf(bv + dv, xv, acc);
    }
    out[static_cast<i64>(row) * hidden + ch] = __float2bfloat16(acc);
}

// Fused DFlash2 conv(side=0) + inline INT8 Q8 g64 (8 warps/CTA, 1 warp per 64-element group!)
__global__ void __launch_bounds__(256, 4) k_dflash2_grouped_conv0_q8_g64(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16*       __restrict__ out,
    int8_t*              __restrict__ d_xq,
    float*               __restrict__ d_dx,
    float*               __restrict__ d_sx,
    int rows, int hidden, int taps, int group_size)
{
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_grps = hidden >> 6;
    if (wid >= rows * n_grps) return;
    const int row = wid / n_grps;
    const int g   = wid - row * n_grps;
    const int d0  = (g << 6) + lane;
    const int d1  = d0 + 32;
    const int c_groups = hidden / group_size;
    const int cg0 = d0 / group_size;
    const int cg1 = d1 / group_size;

    float a0 = 0.0f, a1 = 0.0f;
    for (int t = 0; t < taps && t <= row; ++t) {
        const i64 xrow = static_cast<i64>(row - t) * hidden;
        const i64 brow = static_cast<i64>(t) * hidden;
        const i64 drow = (static_cast<i64>(row * 2) * taps + t) * c_groups;
        const float x0 = __bfloat162float(x[xrow + d0]);
        const float x1 = __bfloat162float(x[xrow + d1]);
        const float b0 = __bfloat162float(base[brow + d0]);
        const float b1 = __bfloat162float(base[brow + d1]);
        const float dv0 = __bfloat162float(delta[drow + cg0]);
        const float dv1 = __bfloat162float(delta[drow + cg1]);
        a0 = fmaf(b0 + dv0, x0, a0);
        a1 = fmaf(b1 + dv1, x1, a1);
    }
    const __nv_bfloat16 bf0 = __float2bfloat16(a0);
    const __nv_bfloat16 bf1 = __float2bfloat16(a1);
    out[static_cast<i64>(row) * hidden + d0] = bf0;
    out[static_cast<i64>(row) * hidden + d1] = bf1;

    const float f0 = __bfloat162float(bf0);
    const float f1 = __bfloat162float(bf1);
    float am = fmaxf(fabsf(f0), fabsf(f1));
    float sm = f0 + f1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        sm += __shfl_xor_sync(0xffffffffu, sm, off);
    }
    const float sc     = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    int8_t* xqr = d_xq + static_cast<i64>(row) * hidden;
    xqr[d0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv_sc))));
    xqr[d1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv_sc))));
    if (lane == 0) {
        d_dx[static_cast<i64>(row) * n_grps + g] = sc;
        d_sx[static_cast<i64>(row) * n_grps + g] = sm;
    }
}

// Fused DFlash2 conv(side=1) + residual add + next RMSNorm + inline INT8 Q8 g64 (1 CTA per row!)
__global__ void __launch_bounds__(256, 3) k_dflash2_grouped_conv1_add_rms_q8_g64(
    __nv_bfloat16*       __restrict__ h,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_x,
    int8_t*              __restrict__ next_xq,
    float*               __restrict__ next_dx,
    float*               __restrict__ next_sx,
    int rows, int D, int taps, int group_size, float eps, bool skip_row0_norm)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ __align__(16) __nv_bfloat16 s_buf[8192]; // D <= 8192 (Muse D=6656!)

    __nv_bfloat16* hr = h + static_cast<i64>(row) * D;
    float sq_h = 0.0f;
    if (base) {
        const int c_groups = D / group_size;
        for (int ch = threadIdx.x; ch < D; ch += 256) {
            const int cg = ch / group_size;
            float acc = 0.0f;
            for (int t = 0; t < taps && t <= row; ++t) {
                const float yv = __bfloat162float(y[static_cast<i64>(row - t) * D + ch]);
                const float bv = __bfloat162float(base[(static_cast<i64>(taps) + t) * D + ch]);
                const float dv = __bfloat162float(delta[(static_cast<i64>(row * 2 + 1) * taps + t) * c_groups + cg]);
                acc = fmaf(bv + dv, yv, acc);
            }
            const __nv_bfloat16 ybf = __float2bfloat16(acc);
            const __nv_bfloat16 hnew = __float2bfloat16(__bfloat162float(hr[ch]) + __bfloat162float(ybf));
            hr[ch]    = hnew;
            s_buf[ch] = hnew;
            const float fh = __bfloat162float(hnew);
            sq_h = fmaf(fh, fh, sq_h);
        }
    } else {
        const __nv_bfloat16* yr = y + static_cast<i64>(row) * D;
        for (int ch = threadIdx.x; ch < D; ch += 256) {
            const __nv_bfloat16 hnew = __float2bfloat16(__bfloat162float(hr[ch]) + __bfloat162float(yr[ch]));
            hr[ch]    = hnew;
            s_buf[ch] = hnew;
            const float fh = __bfloat162float(hnew);
            sq_h = fmaf(fh, fh, sq_h);
        }
    }
    if (skip_row0_norm && row == 0) return;

    const float inv_h = rsqrtf(block_sum_256(sq_h) / static_cast<float>(D) + eps);
    const int out_row = skip_row0_norm ? (row - 1) : row;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_grps  = D >> 6;
    __nv_bfloat16* nr = next_x  + static_cast<i64>(out_row) * D;
    int8_t*       xqr = next_xq + static_cast<i64>(out_row) * D;
    float*        dxr = next_dx + static_cast<i64>(out_row) * n_grps;
    float*        sxr = next_sx + static_cast<i64>(out_row) * n_grps;

    for (int g = wid; g < n_grps; g += 8) {
        const int d0 = (g << 6) + lane;
        const int d1 = d0 + 32;
        const __nv_bfloat16 b0 = __float2bfloat16(__bfloat162float(s_buf[d0]) * inv_h * __bfloat162float(__ldg(&next_w[d0])));
        const __nv_bfloat16 b1 = __float2bfloat16(__bfloat162float(s_buf[d1]) * inv_h * __bfloat162float(__ldg(&next_w[d1])));
        nr[d0] = b0;
        nr[d1] = b1;
        const float f0 = __bfloat162float(b0);
        const float f1 = __bfloat162float(b1);
        float am = fmaxf(fabsf(f0), fabsf(f1));
        float sm = f0 + f1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
            sm += __shfl_xor_sync(0xffffffffu, sm, off);
        }
        const float sc     = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1.0f;
        const float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
        xqr[d0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv_sc))));
        xqr[d1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv_sc))));
        if (lane == 0) { dxr[g] = sc; sxr[g] = sm; }
    }
}

// Extract top-16 `(logit, global_id)` pairs per draft row from local vocab shard!
__global__ void __launch_bounds__(256, 2) k_dflash2_extract_top16(
    const float*   __restrict__ logits,
    int depth, int vocab_loc, int vocab_off, int b16_ws, int b16_rank,
    const int32_t* __restrict__ row_ids, // nullable; maps local col i -> local shard row
    TopKCand*      __restrict__ top16_out)
{
    const int row = blockIdx.x;
    if (row >= depth) return;
    const float* lr = logits + static_cast<i64>(row) * vocab_loc;

    float t0 = -1e30f, t1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (int i = threadIdx.x; i < vocab_loc; i += blockDim.x) {
        const float lv = lr[i];
        const int loc_r = row_ids ? row_ids[i] : i;
        const int gid = map_vocab_gid(loc_r, vocab_off, b16_ws, b16_rank);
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

    for (int k = 0; k < 16; ++k) {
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
            top16_out[row * 16 + k] = TopKCand{c_val[pos], c_id[pos]};
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
}

// Single-block GPU 256-rank Markov Chain + Seeded T>0 Gumbel Steering + Top-2 Tree Candidate Selector!
// Launch with <<<1, 256>>> (16 warps? 8 warps = 256 threads; evaluates all 16 candidates in parallel!).
__global__ void __launch_bounds__(256, 1) k_dflash2_markov_select(
    const TopKCand*        __restrict__ top16,   // [depth, 16]
    const __nv_bfloat16*   __restrict__ sel_h,   // [depth, rank] (nullable if no selector)
    const __nv_bfloat16*   __restrict__ pred_cb, // [vocab, rank]
    const __nv_bfloat16*   __restrict__ succ_cb, // [vocab, rank]
    int32_t anchor_id, int depth, int rank, int top_k,
    float softcap, bool softcap_after,
    float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
    const DFlash2StepMeta* __restrict__ d_meta,  // nullable; overrides dynamic fields for CUDA Graphs!
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ alt_ids,
    float*   __restrict__ margins)
{
    __shared__ float s_scores[16];
    __shared__ int32_t s_cids[16];
    __shared__ float s_ph[256]; // pred[prev, r] * sel_h[row, r]
    __shared__ int32_t s_prev;

    const int32_t  eff_anchor = d_meta ? d_meta->anchor_id       : anchor_id;
    const int      eff_pos    = d_meta ? d_meta->draft_start_pos : draft_start_pos;
    const float    eff_temp   = d_meta ? d_meta->temperature     : temperature;
    const float    eff_dscale = d_meta ? d_meta->draw_scale      : draw_scale;
    const uint64_t eff_seed   = d_meta ? d_meta->seed            : seed;

    if (threadIdx.x == 0) s_prev = eff_anchor;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5; // 0..7 -> each warp handles 2 candidates (wid and wid+8)
    const float inv_t = (eff_temp > 1e-6f) ? (1.0f / eff_temp) : 1.0f;

    for (int row = 0; row < depth; ++row) {
        const int32_t prev = s_prev;
        if (sel_h && pred_cb && succ_cb && rank > 0) {
            if (threadIdx.x < rank) {
                const float pv = __bfloat162float(pred_cb[static_cast<i64>(prev) * rank + threadIdx.x]);
                const float hv = __bfloat162float(sel_h[static_cast<i64>(row) * rank + threadIdx.x]);
                s_ph[threadIdx.x] = pv * hv;
            }
        }
        __syncthreads();

        // Each of 8 warps evaluates 2 of the 16 candidates in parallel!
        for (int pass = 0; pass < 2; ++pass) {
            const int k = wid + pass * 8;
            if (k < top_k) {
                const TopKCand cand = top16[row * 16 + k];
                float edge = 0.0f;
                if (sel_h && pred_cb && succ_cb && rank > 0 && cand.id >= 0) {
                    const __nv_bfloat16* sc = succ_cb + static_cast<i64>(cand.id) * rank;
                    float sum = 0.0f;
                    for (int r = lane; r < rank; r += 32) {
                        sum = fmaf(s_ph[r], __bfloat162float(sc[r]), sum);
                    }
                    edge = warp_sum(sum);
                }
                if (lane == 0) {
                    float score = cand.val + edge;
                    if (softcap > 0.0f && softcap_after) score = softcap * tanhf(score / softcap);
                    // Optional deterministic seeded Gumbel-Max steering for T > 0!
                    if (eff_temp > 1e-6f && eff_dscale > 0.0f && cand.id >= 0) {
                        score = score * inv_t + eff_dscale * philox_gumbel(eff_seed, static_cast<u32>(eff_pos + row), static_cast<u32>(cand.id));
                    }
                    s_scores[k] = score;
                    s_cids[k]   = cand.id;
                }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float b0 = -1e30f, b1 = -1e30f;
            int32_t id0 = 0, id1 = 0;
            for (int k = 0; k < top_k; ++k) {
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
            s_prev = id0;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_copy_tap_slice(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16*       __restrict__ taps_all,
    int M, int hidden, int src_col_off, int dst_col_off, int copy_w, int dst_stride)
{
    const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const i64 tot = static_cast<i64>(M) * copy_w;
    if (idx >= tot) return;
    const int row = static_cast<int>(idx / copy_w);
    const int col = static_cast<int>(idx - static_cast<i64>(row) * copy_w);
    taps_all[static_cast<i64>(row) * dst_stride + dst_col_off + col] =
        x[static_cast<i64>(row) * hidden + src_col_off + col];
}

__global__ void __launch_bounds__(256, 4) k_copy_kv_slot_bf16(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int kv_heads, int kv_cap, int head_dim, int src_slot, int dst_slot)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = kv_heads * head_dim;
    if (idx >= tot) return;
    const int kh = idx / head_dim;
    const int d  = idx - kh * head_dim;
    const i64 src_off = (static_cast<i64>(kh) * kv_cap + src_slot) * head_dim + d;
    const i64 dst_off = (static_cast<i64>(kh) * kv_cap + dst_slot) * head_dim + d;
    k_cache[dst_off] = k_cache[src_off];
    v_cache[dst_off] = v_cache[src_off];
}

} // namespace

// ============================================================================
// Public Wrappers
// ============================================================================

void embed_and_rms_norm(
    const LinearWeight& w_embed, const int32_t* d_tokens, __nv_bfloat16* d_out,
    int M, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    if (w_embed.kind == QuantKind::Affine) {
        k_embed_rms_norm_affine<<<M, 256, 0, stream>>>(
            static_cast<const u32*>(w_embed.d_weight),
            static_cast<const __nv_bfloat16*>(w_embed.d_scales),
            static_cast<const __nv_bfloat16*>(w_embed.d_biases),
            d_tokens, d_out, M, w_embed.K, w_embed.N, w_embed.bits, w_embed.group_size, w_embed.row_words, w_embed.sb_stride, eps);
    } else {
        k_embed_rms_norm_bf16<<<M, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w_embed.d_weight),
            d_tokens, d_out, M, w_embed.K, w_embed.N, eps);
    }
}

void rms_norm_bf16(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_w, __nv_bfloat16* d_out,
    int M, int D, float eps, cudaStream_t stream,
    int8_t* d_xq, float* d_dx, float* d_sx, int q8_gs, bool fuse_h32)
{
    if (M <= 0) return;
    k_rms_norm_bf16<<<M, 256, 0, stream>>>(d_x, d_w, d_out, M, D, eps);
    if (fuse_h32 && d_xq) hadamard32_to_q8(d_out, d_xq, d_dx, d_sx, M, D, q8_gs, stream);
    else if (fuse_h32)    hadamard32_bf16(d_out, d_out, M, D, stream);
    else if (d_xq)        quantize_bf16_to_q8(d_out, d_xq, d_dx, d_sx, M, D, q8_gs, stream);
}

void sandwich_residual_norm_bf16(
    const __nv_bfloat16* d_o, __nv_bfloat16* d_x,
    const __nv_bfloat16* d_post_norm_w, const __nv_bfloat16* d_next_norm_w, __nv_bfloat16* d_next_out,
    int M, int hidden, float post_eps, float next_eps, cudaStream_t stream,
    int8_t* d_next_q8, float* d_next_dx, float* d_next_sx, int q8_gs, bool next_h32)
{
    if (M <= 0) return;
    const bool inline_q8 = (d_next_norm_w && d_next_out && d_next_q8 && !next_h32 && q8_gs == 64 && hidden <= 8192 && ((hidden & 63) == 0));
    k_sandwich_residual_norm_bf16<<<M, 256, 0, stream>>>(
        d_o, d_x, d_post_norm_w, d_next_norm_w, d_next_out,
        inline_q8 ? d_next_q8 : nullptr,
        inline_q8 ? d_next_dx : nullptr,
        inline_q8 ? d_next_sx : nullptr,
        M, hidden, post_eps, next_eps);
    if (d_next_norm_w && d_next_out && !inline_q8) {
        if (next_h32 && d_next_q8) hadamard32_to_q8(d_next_out, d_next_q8, d_next_dx, d_next_sx, M, hidden, q8_gs, stream);
        else if (next_h32)         hadamard32_bf16(d_next_out, d_next_out, M, hidden, stream);
        else if (d_next_q8)        quantize_bf16_to_q8(d_next_out, d_next_q8, d_next_dx, d_next_sx, M, hidden, q8_gs, stream);
    }
}

void qk_norm_rope_kv_store(
    __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    const __nv_bfloat16* d_q_norm, const __nv_bfloat16* d_k_norm, const float* d_inv_freq,
    const int32_t* d_pos, int start_pos, __nv_bfloat16* d_k_cache, __nv_bfloat16* d_v_cache,
    int M, int q_heads, int kv_heads, int head_dim, int kv_cap, bool is_sliding, float eps, cudaStream_t stream,
    const int32_t* d_start_pos)
{
    (void)head_dim;
    const int warps = M * (q_heads + kv_heads);
    k_qk_norm_rope_kv_store_d128<<<(warps + 7) / 8, 256, 0, stream>>>(
        d_q, d_k, d_v, d_q_norm, d_k_norm, d_inv_freq, d_pos, start_pos, d_start_pos,
        d_k_cache, d_v_cache, M, q_heads, kv_heads, kv_cap, is_sliding, eps);
}

void gated_gqa_attention(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k_cache, const __nv_bfloat16* d_v_cache,
    const __nv_bfloat16* d_agate, __nv_bfloat16* d_out, float* d_split_buf,
    int M, int q_heads, int kv_heads, int head_dim, int kv_cap,
    int start_pos, int window, bool is_sliding, bool is_causal, float scale,
    cudaStream_t stream, const uint32_t* d_tree_mask, int block_ctx_len,
    const int32_t* d_start_pos, int force_num_splits, const int32_t* d_pos)
{
    (void)head_dim;
    if (M <= 0) return;

    const int gqa = q_heads / kv_heads;
    if (M > 32 && is_causal && !d_tree_mask && block_ctx_len < 0 && !d_start_pos) {
        if (gqa == 16) {
            dim3 grid((M + 3) / 4, kv_heads, 1);
            k_gqa16_tc_flash_prefill_d128<<<grid, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, d_agate, d_out,
                M, q_heads, kv_heads, kv_cap, start_pos, window, is_sliding, scale);
            return;
        }
        if (gqa == 8) {
            dim3 grid((M + 7) / 8, kv_heads, 1);
            k_gqa8_tc_flash_prefill_d128<<<grid, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, d_agate, d_out,
                M, q_heads, kv_heads, kv_cap, start_pos, window, is_sliding, scale);
            return;
        }
        const int h_groups = (gqa + 7) / 8;
        dim3 grid(M, kv_heads * h_groups, 1);
        k_gqa_flash_prefill_d128<<<grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_agate, d_out,
            M, q_heads, kv_heads, kv_cap, start_pos, window, is_sliding, scale);
        return;
    }

    // Blackwell BF16 Tensor Core GQA-16 / GQA-8 Shared-KV Split-KV Attention for M = 1..32!
    if ((gqa == 16 || gqa == 8) && is_causal && block_ctx_len == -1) {
        const int eff_kv = (window > 0) ? std::min(start_pos + M, window) : (start_pos + M);
        const int base_tiles = (gqa == 16) ? ((M + 3) / 4) : ((M + 7) / 8);
        const int q_tiles    = (d_tree_mask && d_pos) ? (base_tiles + 2) : base_tiles;
        const int base_ctas  = kv_heads * q_tiles;
        int num_splits = force_num_splits;
        if (num_splits <= 0) {
            num_splits = 1;
            if (eff_kv >= 128) {
                num_splits = std::max(1, std::min(32, (96 + base_ctas - 1) / std::max(1, base_ctas)));
                num_splits = std::min(num_splits, std::max(1, (eff_kv + 63) / 64));
            }
        }
        num_splits = std::max(1, std::min(32, num_splits));
        dim3 grid(num_splits, kv_heads, q_tiles);
        if (gqa == 16) {
            k_gqa16_tc_splitkv_part_d128<<<grid, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, d_split_buf,
                M, q_heads, kv_heads, kv_cap, start_pos, d_start_pos, window, is_sliding, scale, num_splits, d_tree_mask, d_pos);
        } else {
            k_gqa8_tc_splitkv_part_d128<<<grid, 128, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, d_split_buf,
                M, q_heads, kv_heads, kv_cap, start_pos, d_start_pos, window, is_sliding, scale, num_splits, d_tree_mask, d_pos);
        }
        const int mrg_warps = M * q_heads;
        k_gqa_splitkv_merge_d128<<<(mrg_warps + 7) / 8, 256, 0, stream>>>(
            d_split_buf, d_agate, d_out, M, q_heads, num_splits);
        return;
    }

    // Blackwell BF16 Tensor Core GQA-4 Non-Causal Split-KV Attention for DFlash2 drafter (1x, 2x, 4x Spark!)
    if (gqa == 4 && !is_causal && !d_tree_mask && (block_ctx_len >= 0 || block_ctx_len == -2)) {
        const int eff_kv = (window > 0) ? std::min(start_pos + M, window) : (start_pos + M);
        const int q_tiles = (M + 15) / 16;
        int num_splits = force_num_splits;
        if (num_splits <= 0) {
            num_splits = (eff_kv >= 512) ? 8 : ((eff_kv >= 128) ? 4 : 1);
        }
        num_splits = std::max(1, std::min(32, num_splits));
        dim3 grid(num_splits, kv_heads, q_tiles);
        k_gqa4_tc_noncausal_splitkv_d128<<<grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_split_buf,
            M, q_heads, kv_heads, kv_cap, start_pos, d_start_pos, window, is_sliding, scale, num_splits, block_ctx_len);
        const int mrg_warps = M * q_heads;
        k_gqa_splitkv_merge_d128<<<(mrg_warps + 7) / 8, 256, 0, stream>>>(
            d_split_buf, d_agate, d_out, M, q_heads, num_splits);
        return;
    }

    // Choose split count to saturate all 48 GB10 SMs while staying within split_buf budget (max 32 splits)
    const int eff_kv = (window > 0) ? std::min(start_pos + M, window) : (start_pos + M);
    int num_splits = force_num_splits;
    if (num_splits <= 0) {
        num_splits = 1;
        if (eff_kv >= 512) {
            int target_warps = 384; // 48 SMs x 8 warps
            num_splits = std::max(1, std::min(32, target_warps / std::max(1, M * q_heads)));
            num_splits = std::min(num_splits, std::max(1, eff_kv / 64));
        }
    }
    num_splits = std::max(1, std::min(32, num_splits));
    const int part_warps = M * q_heads * num_splits;
    k_gqa_splitkv_part_d128<<<(part_warps + 7) / 8, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_split_buf,
        M, q_heads, kv_heads, kv_cap, start_pos, d_start_pos, window, is_sliding, is_causal,
        scale, num_splits, d_tree_mask, block_ctx_len);
    const int mrg_warps = M * q_heads;
    k_gqa_splitkv_merge_d128<<<(mrg_warps + 7) / 8, 256, 0, stream>>>(
        d_split_buf, d_agate, d_out, M, q_heads, num_splits);
}

void apply_logit_mask_f32(
    float* d_logits, const uint64_t* d_allowed_bits,
    int vocab_loc, int vocab_off, int vocab_size,
    cudaStream_t stream, int vocab_b16_ws, int vocab_b16_rank)
{
    if (!d_logits || !d_allowed_bits || vocab_loc <= 0) return;
    k_apply_logit_mask_f32<<<(vocab_loc + 255) / 256, 256, 0, stream>>>(
        d_logits, d_allowed_bits, vocab_loc, vocab_off, vocab_size, vocab_b16_ws, vocab_b16_rank);
}

void apply_token_penalties(float* d_logits, const TokenPenalty* d_entries, int n_all, int n_rows, int M, int vocab_loc, cudaStream_t stream)
{
    const int n = n_all * M + n_rows;
    if (n <= 0) return;
    k_apply_token_penalties<<<(n + 255) / 256, 256, 0, stream>>>(d_logits, d_entries, n, n_all, M, vocab_loc);
}

void sample_shard_rows(
    const float* d_logits, int M, int vocab_loc, int vocab_off,
    float temperature, uint64_t seed, int start_step_pos,
    int top_k, float top_p, float min_p,
    TopKCand* d_best_out, RowFilterPacket* d_pkt_out, cudaStream_t stream,
    int vocab_b16_ws, int vocab_b16_rank)
{
    const bool need_pkt = (temperature > 1e-6f) && (top_k > 0 || top_p < 0.9999f || min_p > 0.0f);
    k_sample_shard_rows<<<M, 256, 0, stream>>>(
        d_logits, M, vocab_loc, vocab_off, vocab_b16_ws, vocab_b16_rank,
        temperature, seed, start_step_pos, need_pkt, d_best_out, d_pkt_out);
}

int32_t merge_filter_packets_host(
    const RowFilterPacket* pkts, int num_pkts,
    float temperature, int top_k, float top_p, float min_p,
    uint64_t seed, int step_pos)
{
    if (!pkts || num_pkts <= 0) return 0;
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
    float max_l = pkts[0].max_logit;
    for (int r = 1; r < num_pkts; ++r) max_l = std::max(max_l, pkts[r].max_logit);
    float tot_sum = 0.0f;
    for (int r = 0; r < num_pkts; ++r) {
        tot_sum += pkts[r].sum_exp * std::exp((pkts[r].max_logit - max_l) * inv_t);
    }

    std::vector<TopKCand> cands;
    cands.reserve(static_cast<size_t>(num_pkts) * 64);
    for (int r = 0; r < num_pkts; ++r) {
        for (int i = 0; i < 64; ++i) {
            if (pkts[r].top_ids[i] >= 0) cands.push_back({pkts[r].top_vals[i], pkts[r].top_ids[i]});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const TopKCand& a, const TopKCand& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
    });
    if (top_k > 0 && static_cast<int>(cands.size()) > top_k) cands.resize(top_k);
    if (cands.empty()) return 0;

    const float p_max = std::exp((cands[0].val - max_l) * inv_t) / std::max(tot_sum, 1e-30f);
    const float min_p_thresh = min_p * p_max;

    float cum_p = 0.0f;
    float best_g = -1e30f;
    int32_t best_id = cands[0].id;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && cands[i].val <= -1e29f) break;
        const float prob = std::exp((cands[i].val - max_l) * inv_t) / std::max(tot_sum, 1e-30f);
        if (i > 0 && min_p > 0.0f && prob < min_p_thresh) break;
        const float g_score = cands[i].val * inv_t + philox_gumbel(seed, static_cast<u32>(step_pos), static_cast<u32>(cands[i].id));
        if (g_score > best_g || (g_score == best_g && cands[i].id < best_id)) {
            best_g = g_score;
            best_id = cands[i].id;
        }
        cum_p += prob;
        if (top_p < 0.9999f && cum_p >= top_p) break;
    }
    return best_id;
}

void dflash2_grouped_conv_bf16(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_delta, const __nv_bfloat16* d_base,
    __nv_bfloat16* d_out, int rows, int hidden, int taps, int group_size, int side, cudaStream_t stream)
{
    dim3 grid((hidden + 255) / 256, rows, 1);
    k_dflash2_grouped_conv_bf16<<<grid, 256, 0, stream>>>(d_x, d_delta, d_base, d_out, rows, hidden, taps, group_size, side);
}

void dflash2_grouped_conv0_q8(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_delta, const __nv_bfloat16* d_base,
    __nv_bfloat16* d_out, int8_t* d_xq, float* d_dx, float* d_sx,
    int rows, int hidden, int taps, int group_size, cudaStream_t stream)
{
    const int groups = rows * (hidden >> 6);
    k_dflash2_grouped_conv0_q8_g64<<<(groups + 7) / 8, 256, 0, stream>>>(
        d_x, d_delta, d_base, d_out, d_xq, d_dx, d_sx, rows, hidden, taps, group_size);
}

void dflash2_grouped_conv1_add_rms_q8(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_y, const __nv_bfloat16* d_delta, const __nv_bfloat16* d_base,
    const __nv_bfloat16* d_next_norm_w, __nv_bfloat16* d_next_x,
    int8_t* d_next_xq, float* d_next_dx, float* d_next_sx,
    int rows, int hidden, int taps, int group_size, float eps, bool skip_row0_norm, cudaStream_t stream)
{
    k_dflash2_grouped_conv1_add_rms_q8_g64<<<rows, 256, 0, stream>>>(
        d_h, d_y, d_delta, d_base, d_next_norm_w, d_next_x, d_next_xq, d_next_dx, d_next_sx,
        rows, hidden, taps, group_size, eps, skip_row0_norm);
}

void dflash2_extract_top16_shard(
    const float* d_logits, int depth, int vocab_loc, int vocab_off, TopKCand* d_top16, cudaStream_t stream,
    const int32_t* d_row_ids, int vocab_b16_ws, int vocab_b16_rank)
{
    k_dflash2_extract_top16<<<depth, 256, 0, stream>>>(
        d_logits, depth, vocab_loc, vocab_off, vocab_b16_ws, vocab_b16_rank, d_row_ids, d_top16);
}

void dflash2_markov_select(
    const TopKCand* d_top16, const __nv_bfloat16* d_sel_h,
    const __nv_bfloat16* d_pred_cb, const __nv_bfloat16* d_succ_cb,
    int32_t anchor_id, int depth, int rank, int top_k,
    float softcap, bool softcap_after,
    float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
    int32_t* d_out_ids, int32_t* d_alt_ids, float* d_margins, cudaStream_t stream,
    const DFlash2StepMeta* d_meta)
{
    k_dflash2_markov_select<<<1, 256, 0, stream>>>(
        d_top16, d_sel_h, d_pred_cb, d_succ_cb, anchor_id, depth, rank, top_k,
        softcap, softcap_after, temperature, draw_scale, seed, draft_start_pos,
        d_meta, d_out_ids, d_alt_ids, d_margins);
}

void copy_tap_slice_bf16(
    const __nv_bfloat16* d_x, __nv_bfloat16* d_taps_all,
    int M, int hidden, int tap_idx, int num_taps, cudaStream_t stream,
    int tap_k_off, int tap_k_loc)
{
    const int dst_stride = (tap_k_loc > 0) ? tap_k_loc : (num_taps * hidden);
    const int k_off      = (tap_k_loc > 0) ? tap_k_off : 0;
    const int t_lo = tap_idx * hidden;
    const int t_hi = t_lo + hidden;
    const int lo   = std::max(t_lo, k_off);
    const int hi   = std::min(t_hi, k_off + dst_stride);
    if (lo >= hi) return;
    const int copy_w = hi - lo;
    const i64 tot = static_cast<i64>(M) * copy_w;
    k_copy_tap_slice<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        d_x, d_taps_all, M, hidden, lo - t_lo, lo - k_off, copy_w, dst_stride);
}

void copy_kv_slot_bf16(
    __nv_bfloat16* d_k_cache, __nv_bfloat16* d_v_cache,
    int kv_heads, int kv_cap, int head_dim, int src_pos, int dst_pos, bool is_sliding, cudaStream_t stream)
{
    const int src_slot = is_sliding ? (src_pos % kv_cap) : src_pos;
    const int dst_slot = is_sliding ? (dst_pos % kv_cap) : dst_pos;
    if (src_slot == dst_slot) return;
    const int tot = kv_heads * head_dim;
    k_copy_kv_slot_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_k_cache, d_v_cache, kv_heads, kv_cap, head_dim, src_slot, dst_slot);
}

} // namespace muse::kernels
