// ============================================================================
// hy41_bf16_gemm.cu — Blackwell Coalesced Streaming BF16 GEMV (M=1..16)
//                     + cuBLAS BF16 Tensor Core GEMM (M>16 Prefill)
//                     + Fused QKVL Split/Norm/RoPE + Absorbed MLA Head Matmuls
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace hy41::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void unpack8(uint4 v, float (&o)[8]) {
    o[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    o[1] = __uint_as_float(v.x & 0xFFFF0000u);
    o[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    o[3] = __uint_as_float(v.y & 0xFFFF0000u);
    o[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    o[5] = __uint_as_float(v.z & 0xFFFF0000u);
    o[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    o[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack8(const float (&o)[8]) {
    uint4 r;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0], o[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2], o[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(o[4], o[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(o[6], o[7]);
    r.x = *reinterpret_cast<const uint32_t*>(&p0);
    r.y = *reinterpret_cast<const uint32_t*>(&p1);
    r.z = *reinterpret_cast<const uint32_t*>(&p2);
    r.w = *reinterpret_cast<const uint32_t*>(&p3);
    return r;
}

// Streaming cache-bypassing 128-bit weight load so huge BF16 matrices don't thrash L2!
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// ============================================================================
// 1. M == 1 Ultra-Bandwidth BF16 GEMV (2 rows/warp = 8 rows/CTA, 2x MLP, 0 spills!)
//    Exact same per-lane K-reduction order as small-M GEMM -> 0-ULP bit-exact!
// ============================================================================

template <typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(128, 6)
void k_bf16_gemv_m1(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    OutT* __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k8 = K >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    const uint4* wp0 = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n0) * k8;
    const uint4* wp1 = has_n1 ? (wp0 + k8) : wp0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 x0 = __ldg(&xp[i]);
        uint4 w0 = ld_cs_u4(&wp0[i]);
        uint4 w1 = has_n1 ? ld_cs_u4(&wp1[i]) : make_uint4(0u, 0u, 0u, 0u);
        float xf[8], wf0[8], wf1[8];
        unpack8(x0, xf);
        unpack8(w0, wf0);
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc0 = fmaf(xf[t], wf0[t], acc0);
        if (has_n1) {
            unpack8(w1, wf1);
            #pragma unroll
            for (int t = 0; t < 8; ++t) acc1 = fmaf(xf[t], wf1[t], acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        if constexpr (HAS_BIAS) acc0 += __bfloat162float(bias[n0]);
        if constexpr (std::is_same_v<OutT, float>) y[n0] = acc0;
        else y[n0] = __float2bfloat16_rn(acc0);
        if (has_n1) {
            if constexpr (HAS_BIAS) acc1 += __bfloat162float(bias[n0 + 1]);
            if constexpr (std::is_same_v<OutT, float>) y[n0 + 1] = acc1;
            else y[n0 + 1] = __float2bfloat16_rn(acc1);
        }
    }
}

// ============================================================================
// 2. Small-M (2..8) Weight-Reusing BF16 GEMM (Reads W ONCE for all M rows!)
//    CRITICAL for DFly2.1 M=8 Verify: 8x less attention BF16 weight BW!!
// ============================================================================

template <int MT, typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void k_bf16_gemm_small_m(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    OutT* __restrict__ y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;
    const int k8 = K >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    const uint4* wp = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n) * k8;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 w0 = ld_cs_u4(&wp[i]);
        float wf[8];
        unpack8(w0, wf);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                uint4 x0 = __ldg(&xp[static_cast<size_t>(m0 + m) * k8 + i]);
                float xf[8];
                unpack8(x0, xf);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc[m] = fmaf(xf[t], wf[t], acc[m]);
            }
        }
    }

    float bval = 0.0f;
    if constexpr (HAS_BIAS) bval = __bfloat162float(bias[n]);

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) {
            if constexpr (HAS_BIAS) s += bval;
            if constexpr (std::is_same_v<OutT, float>) y[static_cast<size_t>(m0 + m) * N + n] = s;
            else y[static_cast<size_t>(m0 + m) * N + n] = __float2bfloat16_rn(s);
        }
    }
}

__global__ __launch_bounds__(256)
void k_add_bias_2d(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || col >= N) return;
    size_t idx = static_cast<size_t>(row) * N + col;
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

// ============================================================================
// 3. Scaled BF16 GEMV -> F32 Accumulate (for DFly2.1 rank-128 logit_correction out_proj!)
// ============================================================================

__global__ __launch_bounds__(128, 6)
void k_bf16_gemv_f32_accum(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y_f32,
    const __nv_bfloat16* __restrict__ scale_ptr,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const int k8 = K >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    const uint4* wp = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n) * k8;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float xf[8], wf[8];
        unpack8(__ldg(&xp[i]), xf);
        unpack8(ld_cs_u4(&wp[i]), wf);
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc = fmaf(xf[t], wf[t], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y_f32[n] += __bfloat162float(scale_ptr[0]) * acc;
    }
}

// ============================================================================
// 4. Fused QKVL Split + Q_a/KV_a RMSNorm + K_pe Interleaved RoPE
// ============================================================================

__global__ __launch_bounds__(256)
void k_split_qkvl_norm_rope(
    const __nv_bfloat16* __restrict__ qkvl,
    const __nv_bfloat16* __restrict__ qa_norm_w,
    const __nv_bfloat16* __restrict__ kva_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_c,
    __nv_bfloat16* __restrict__ c_kv,
    __nv_bfloat16* __restrict__ k_pe,
    __nv_bfloat16* __restrict__ gate,
    int M, int H_loc, int pos_offset, float eps,
    const int32_t* __restrict__ d_pos_ptr)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];

    const int gate_dim = H_loc * kVHeadDim;
    const int total_cols = kQLoraRank + kKvLoraRank + kQkRopeDim + gate_dim;
    const __nv_bfloat16* src = qkvl + static_cast<size_t>(row) * total_cols;

    // 1. q_c RMSNorm [1024]
    {
        const uint4* sp = reinterpret_cast<const uint4*>(src);
        const uint4* wp = reinterpret_cast<const uint4*>(qa_norm_w);
        uint4* dp = reinterpret_cast<uint4*>(q_c) + static_cast<size_t>(row) * (kQLoraRank >> 3);
        float sq = 0.0f;
        uint4 tmp;
        bool valid = (tid < (kQLoraRank >> 3)); // 128
        if (valid) {
            tmp = sp[tid];
            float xv[8]; unpack8(tmp, xv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
        }
        sq = warp_sum(sq);
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
            sm[0] = rsqrtf(tot / static_cast<float>(kQLoraRank) + eps);
        }
        __syncthreads();
        if (valid) {
            float xv[8], wv[8], ov[8];
            unpack8(tmp, xv);
            unpack8(__ldg(&wp[tid]), wv);
            const float inv = sm[0];
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(xv[k] * inv)) * wv[k];
            dp[tid] = pack8(ov);
        }
    }
    __syncthreads();

    // 2. c_kv RMSNorm [512]
    {
        const uint4* sp = reinterpret_cast<const uint4*>(src + kQLoraRank);
        const uint4* wp = reinterpret_cast<const uint4*>(kva_norm_w);
        uint4* dp = reinterpret_cast<uint4*>(c_kv) + static_cast<size_t>(row) * (kKvLoraRank >> 3);
        float sq = 0.0f;
        uint4 tmp;
        bool valid = (tid < (kKvLoraRank >> 3)); // 64
        if (valid) {
            tmp = sp[tid];
            float xv[8]; unpack8(tmp, xv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
        }
        sq = warp_sum(sq);
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
            sm[0] = rsqrtf(tot / static_cast<float>(kKvLoraRank) + eps);
        }
        __syncthreads();
        if (valid) {
            float xv[8], wv[8], ov[8];
            unpack8(tmp, xv);
            unpack8(__ldg(&wp[tid]), wv);
            const float inv = sm[0];
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(xv[k] * inv)) * wv[k];
            dp[tid] = pack8(ov);
        }
    }

    // 3. k_pe interleaved RoPE [64] (32 pairs)
    if (tid < (kQkRopeDim >> 1)) {
        const __nv_bfloat16* kp = src + kQLoraRank + kKvLoraRank;
        __nv_bfloat16* dp = k_pe + static_cast<size_t>(row) * kQkRopeDim;
        const int eff_pos = d_pos_ptr ? d_pos_ptr[0] : pos_offset;
        const float pos = static_cast<float>(eff_pos + row);
        const float ang = pos * __ldg(&inv_freq[tid]);
        float s, c;
        sincosf(ang, &s, &c);
        const float xe = __bfloat162float(kp[tid * 2]);
        const float xo = __bfloat162float(kp[tid * 2 + 1]);
        dp[tid * 2]     = __float2bfloat16_rn(xe * c - xo * s);
        dp[tid * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }

    // 4. Copy gate [H_loc * 256]
    {
        const int g8 = gate_dim >> 3;
        const uint4* sp = reinterpret_cast<const uint4*>(src + kQLoraRank + kKvLoraRank + kQkRopeDim);
        uint4* dp = reinterpret_cast<uint4*>(gate) + static_cast<size_t>(row) * g8;
        for (int i = tid; i < g8; i += 256) dp[i] = sp[i];
    }
}

// ============================================================================
// 5. Absorbed MLA Head Matmuls: Q_nope @ W_UK^T (+ Q_pe RoPE) & Out_lat @ W_UV^T (* sigmoid(gate))
// ============================================================================

// Small-M (M <= 16) fused Q_b split + Q_pe RoPE + Q_nope @ W_UK[H, 512, 192]^T -> Q_abs[M, H, 512]
// 2 rank outputs per warp (8 outputs/CTA) -> 2x fewer q_b loads & 2x higher MLP!
__global__ __launch_bounds__(128, 6)
void k_mla_q_absorb_rope_small(
    const __nv_bfloat16* __restrict__ q_b,      // [M, H, 256]
    const __nv_bfloat16* __restrict__ w_uk,     // [H, 512, 192]
    const float* __restrict__ inv_freq,         // [32]
    __nv_bfloat16* __restrict__ q_abs,          // [M, H, 512]
    __nv_bfloat16* __restrict__ q_pe,           // [M, H, 64]
    int M, int H, int pos_offset,
    const int32_t* __restrict__ d_pos_ptr)
{
    // Grid: (512 / 8 = 64, H, M) -> 8 rank outputs per CTA (4 warps x 2 ranks)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 + warp * 2;
    const int h = blockIdx.y;
    const int m = blockIdx.z;
    if (h >= H || m >= M) return;

    const __nv_bfloat16* q_row = q_b + (static_cast<size_t>(m) * H + h) * kQkHeadDim;

    if (blockIdx.x == 0 && threadIdx.x < 32) {
        const int pair = threadIdx.x;
        const int eff_pos = d_pos_ptr ? d_pos_ptr[0] : pos_offset;
        const float pos = static_cast<float>(eff_pos + m);
        float s, c;
        sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
        const float xe = __bfloat162float(q_row[kQkNopeDim + pair * 2]);
        const float xo = __bfloat162float(q_row[kQkNopeDim + pair * 2 + 1]);
        __nv_bfloat16* dst_pe = q_pe + (static_cast<size_t>(m) * H + h) * kQkRopeDim;
        dst_pe[pair * 2]     = __float2bfloat16_rn(xe * c - xo * s);
        dst_pe[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }

    if (r0 >= kKvLoraRank) return;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (lane < 24) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_row) + lane);
        const uint4* wbase = reinterpret_cast<const uint4*>(w_uk) + (static_cast<size_t>(h) * kKvLoraRank + r0) * 24;
        const uint4 wv0 = ld_cs_u4(&wbase[lane]);
        const uint4 wv1 = ld_cs_u4(&wbase[24 + lane]);
        float qf[8], wf0[8], wf1[8];
        unpack8(qv, qf); unpack8(wv0, wf0); unpack8(wv1, wf1);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc0 = fmaf(qf[t], wf0[t], acc0);
            acc1 = fmaf(qf[t], wf1[t], acc1);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        size_t o = (static_cast<size_t>(m) * H + h) * kKvLoraRank + r0;
        q_abs[o]     = __float2bfloat16_rn(acc0);
        q_abs[o + 1] = __float2bfloat16_rn(acc1);
    }
}

// Prefill helper: split q_b [M, H, 256] -> q_nope_hm [H, M, 192] & q_pe_hm [H, M, 64] (RoPE applied!)
// 1 warp/head, 4 warps/CTA -> 100% thread utilization!
__global__ __launch_bounds__(128)
void k_mla_split_q_rope_hm(
    const __nv_bfloat16* __restrict__ q_b,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_nope_hm,
    __nv_bfloat16* __restrict__ q_pe_hm,
    int M, int H, int pos_offset)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return;
    const __nv_bfloat16* src = q_b + (static_cast<size_t>(m) * H + h) * kQkHeadDim;
    if (lane < 24) {
        reinterpret_cast<uint4*>(q_nope_hm)[(static_cast<size_t>(h) * M + m) * 24 + lane] =
            reinterpret_cast<const uint4*>(src)[lane];
    }
    const float pos = static_cast<float>(pos_offset + m);
    float s, c;
    sincosf(pos * __ldg(&inv_freq[lane]), &s, &c);
    const float xe = __bfloat162float(src[kQkNopeDim + lane * 2]);
    const float xo = __bfloat162float(src[kQkNopeDim + lane * 2 + 1]);
    __nv_bfloat16* dst_pe = q_pe_hm + (static_cast<size_t>(h) * M + m) * kQkRopeDim;
    dst_pe[lane * 2]     = __float2bfloat16_rn(xe * c - xo * s);
    dst_pe[lane * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// Transpose [H, M, 256] -> [M, H, 256] fused with * sigmoid(gate[M, H, 256]) (4 warps = 4 heads/CTA!)
__global__ __launch_bounds__(128)
void k_transpose_hm_gate_mh(
    const __nv_bfloat16* __restrict__ src_hm,
    const __nv_bfloat16* __restrict__ gate_mh,
    __nv_bfloat16* __restrict__ dst_mh,
    int M, int H)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return; // 256/8 = 32 lanes exact!
    const uint4 sv = reinterpret_cast<const uint4*>(src_hm)[(static_cast<size_t>(h) * M + m) * 32 + lane];
    const uint4 gv = reinterpret_cast<const uint4*>(gate_mh)[(static_cast<size_t>(m) * H + h) * 32 + lane];
    float sf[8], gf[8], ov[8];
    unpack8(sv, sf); unpack8(gv, gf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = sf[k] * sigmoid_f32(gf[k]);
    reinterpret_cast<uint4*>(dst_mh)[(static_cast<size_t>(m) * H + h) * 32 + lane] = pack8(ov);
}

// Small-M (M <= 16) fused Out_lat[M, H, 512] @ W_UV[H, 256, 512]^T * sigmoid(gate[M, H, 256]) -> Attn_out[M, H, 256]
// 2 output dims per warp (8 dims/CTA) -> 2x fewer out_lat loads & 2x higher MLP!
__global__ __launch_bounds__(128, 6)
void k_mla_v_unembed_gate_small(
    const __nv_bfloat16* __restrict__ out_lat,
    const __nv_bfloat16* __restrict__ w_uv,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_out,
    int M, int H)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = blockIdx.x * 8 + warp * 2;
    const int h = blockIdx.y;
    const int m = blockIdx.z;
    if (d0 >= kVHeadDim || h >= H || m >= M) return;

    const uint4* lp = reinterpret_cast<const uint4*>(out_lat) + (static_cast<size_t>(m) * H + h) * 64;
    const uint4* wp0 = reinterpret_cast<const uint4*>(w_uv) + (static_cast<size_t>(h) * kVHeadDim + d0) * 64;
    const uint4* wp1 = wp0 + 64;

    uint4 l0 = __ldg(&lp[lane]);
    uint4 l1 = __ldg(&lp[lane + 32]);
    uint4 w00 = ld_cs_u4(&wp0[lane]), w01 = ld_cs_u4(&wp0[lane + 32]);
    uint4 w10 = ld_cs_u4(&wp1[lane]), w11 = ld_cs_u4(&wp1[lane + 32]);
    float lf0[8], lf1[8], wf[8];
    unpack8(l0, lf0); unpack8(l1, lf1);

    float acc0 = 0.0f, acc1 = 0.0f;
    unpack8(w00, wf);
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc0 = fmaf(lf0[t], wf[t], acc0);
    unpack8(w01, wf);
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc0 = fmaf(lf1[t], wf[t], acc0);
    unpack8(w10, wf);
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc1 = fmaf(lf0[t], wf[t], acc1);
    unpack8(w11, wf);
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc1 = fmaf(lf1[t], wf[t], acc1);

    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        size_t oidx = (static_cast<size_t>(m) * H + h) * kVHeadDim + d0;
        attn_out[oidx]     = __float2bfloat16_rn(acc0 * sigmoid_f32(__bfloat162float(gate[oidx])));
        attn_out[oidx + 1] = __float2bfloat16_rn(acc1 * sigmoid_f32(__bfloat162float(gate[oidx + 1])));
    }
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_bf16_linear(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_w, const __nv_bfloat16* d_bias,
    __nv_bfloat16* d_y, int M, int N, int K,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (M == 1) {
        int blocks = (N + 7) / 8;
        if (d_bias) k_bf16_gemv_m1<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, N, K);
        else        k_bf16_gemv_m1<__nv_bfloat16, false><<<blocks, 128, 0, stream>>>(d_x, d_w, nullptr, d_y, N, K);
    } else if (M <= 4) {
        constexpr int MT = 4;
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_bf16_gemm_small_m<MT, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K);
        else        k_bf16_gemm_small_m<MT, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, d_w, nullptr, d_y, M, N, K);
    } else if (M == 5) {
        constexpr int MT = 5;
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_bf16_gemm_small_m<MT, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K);
        else        k_bf16_gemm_small_m<MT, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, d_w, nullptr, d_y, M, N, K);
    } else if (M <= 16) {
        constexpr int MT = 8;
        dim3 grid((N + 3) / 4, (M + MT - 1) / MT);
        if (d_bias) k_bf16_gemm_small_m<MT, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K);
        else        k_bf16_gemm_small_m<MT, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, d_w, nullptr, d_y, M, N, K);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     d_w, CUDA_R_16BF, K,
                     d_x, CUDA_R_16BF, K,
                     &beta,
                     d_y, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (d_bias) {
            k_add_bias_2d<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(d_y, d_bias, M, N);
        }
    }
}

void launch_bf16_linear_f32_out(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_w,
    float* d_y_f32, int M, int N, int K,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (M == 1) {
        k_bf16_gemv_m1<float, false><<<(N + 7) / 8, 128, 0, stream>>>(d_x, d_w, nullptr, d_y_f32, N, K);
    } else if (M <= 4) {
        k_bf16_gemm_small_m<4, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, d_w, nullptr, d_y_f32, M, N, K);
    } else if (M == 5) {
        k_bf16_gemm_small_m<5, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, d_w, nullptr, d_y_f32, M, N, K);
    } else if (M <= 16) {
        constexpr int MT = 8;
        dim3 grid((N + 3) / 4, (M + MT - 1) / MT);
        k_bf16_gemm_small_m<MT, float, false><<<grid, 128, 0, stream>>>(d_x, d_w, nullptr, d_y_f32, M, N, K);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     d_w, CUDA_R_16BF, K,
                     d_x, CUDA_R_16BF, K,
                     &beta,
                     d_y_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void launch_bf16_gemv_f32_accum(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_w,
    float* d_y_f32, const __nv_bfloat16* d_scale_ptr,
    int N, int K, cudaStream_t stream)
{
    k_bf16_gemv_f32_accum<<<(N + 3) / 4, 128, 0, stream>>>(d_x, d_w, d_y_f32, d_scale_ptr, N, K);
}

void launch_split_qkvl_norm_rope(
    const __nv_bfloat16* d_qkvl, const __nv_bfloat16* d_qa_norm_w,
    const __nv_bfloat16* d_kva_norm_w, const float* d_inv_freq,
    __nv_bfloat16* d_q_c, __nv_bfloat16* d_c_kv, __nv_bfloat16* d_k_pe, __nv_bfloat16* d_gate,
    int M, int H_loc, int pos_offset, float eps, cudaStream_t stream,
    const int32_t* d_pos_ptr)
{
    k_split_qkvl_norm_rope<<<M, 256, 0, stream>>>(
        d_qkvl, d_qa_norm_w, d_kva_norm_w, d_inv_freq, d_q_c, d_c_kv, d_k_pe, d_gate,
        M, H_loc, pos_offset, eps, d_pos_ptr);
}

void launch_mla_q_absorb_rope(
    const __nv_bfloat16* d_q_b, const __nv_bfloat16* d_w_uk, const float* d_inv_freq,
    __nv_bfloat16* d_q_abs, __nv_bfloat16* d_q_pe,
    int M, int H, int pos_offset,
    cublasHandle_t cublas, __nv_bfloat16* d_q_nope_tmp, __nv_bfloat16* d_q_abs_tmp,
    cudaStream_t stream, const int32_t* d_pos_ptr)
{
    if (M <= 16) {
        k_mla_q_absorb_rope_small<<<dim3(kKvLoraRank / 8, H, M), 128, 0, stream>>>(
            d_q_b, d_w_uk, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset, d_pos_ptr);
    } else {
        // Native [H, M, D] prefill layout — ZERO transposes needed before FlashMLA!
        k_mla_split_q_rope_hm<<<dim3((H + 3) / 4, M), 128, 0, stream>>>(
            d_q_b, d_inv_freq, d_q_nope_tmp, d_q_pe, M, H, pos_offset);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            kKvLoraRank, M, kQkNopeDim,
            &alpha,
            d_w_uk, CUDA_R_16BF, kQkNopeDim, static_cast<long long>(kKvLoraRank) * kQkNopeDim,
            d_q_nope_tmp, CUDA_R_16BF, kQkNopeDim, static_cast<long long>(M) * kQkNopeDim,
            &beta,
            d_q_abs, CUDA_R_16BF, kKvLoraRank, static_cast<long long>(M) * kKvLoraRank,
            H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        (void)d_q_abs_tmp;
    }
}

void launch_mla_v_unembed_gate(
    const __nv_bfloat16* d_out_lat, const __nv_bfloat16* d_w_uv, const __nv_bfloat16* d_gate,
    __nv_bfloat16* d_attn_out, int M, int H,
    cublasHandle_t cublas, __nv_bfloat16* d_lat_tmp, __nv_bfloat16* d_out_tmp,
    cudaStream_t stream)
{
    if (M <= 16) {
        k_mla_v_unembed_gate_small<<<dim3(kVHeadDim / 8, H, M), 128, 0, stream>>>(
            d_out_lat, d_w_uv, d_gate, d_attn_out, M, H);
    } else {
        // Native [H, M, 512] input straight from FlashMLA -> cuBLAS StridedBatched -> fused transpose+gate!
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            kVHeadDim, M, kKvLoraRank,
            &alpha,
            d_w_uv, CUDA_R_16BF, kKvLoraRank, static_cast<long long>(kVHeadDim) * kKvLoraRank,
            d_out_lat, CUDA_R_16BF, kKvLoraRank, static_cast<long long>(M) * kKvLoraRank,
            &beta,
            d_out_tmp, CUDA_R_16BF, kVHeadDim, static_cast<long long>(M) * kVHeadDim,
            H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_transpose_hm_gate_mh<<<dim3((H + 3) / 4, M), 128, 0, stream>>>(d_out_tmp, d_gate, d_attn_out, M, H);
        (void)d_lat_tmp;
    }
}

} // namespace hy41::kernels
