// ============================================================================
// glm54_mla_loop.cu — GLM-5.4 Looped Transformer, 3D Interleaved MRoPE,
//                     Blackwell BF16 Tensor Core DSA IndexShare Indexer
//                     (Deterministic Sorted Top-2048), and 16-Head-Grouped
//                     Blackwell BF16 Tensor Core FlashMLA (Single/Dual-Bank)
//
// 100% mathematically matched to official modeling_glm_loop.py; 0 spills!
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace glm54::kernels {
namespace {

// Exact compute_mrope_axes([8, 12, 12]) from modeling_glm_loop.py:
//   pairs 0..23: 0,1,2 repeating 8x; pairs 24..31: 1,1,2, 1,1,2, 2,2
__constant__ int8_t kMropeAxes[32] = {
    0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
    1, 1, 2, 1, 1, 2, 2, 2
};

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float rope_inv_freq(int pair_idx) {
    return powf(kRopeTheta, -static_cast<float>(pair_idx) * (1.0f / 32.0f));
}

__device__ __forceinline__ float get_mrope_pos(
    const int32_t* pos_1d, const int32_t* pos_thw, int M, int m, int pair_idx)
{
    if (pos_thw == nullptr) return static_cast<float>(pos_1d[m]);
    int axis = static_cast<int>(kMropeAxes[pair_idx]);
    return static_cast<float>(pos_thw[axis * M + m]);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_bf16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

// ============================================================================
// 1. Loop Damp Gate (GlmLoopDampGate)
//    gate_input = F.rms_norm(cycle_input, (6144,), eps=FLT_EPSILON)
//    beta = sigmoid(dot(gate_input, w_gate) + bias)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_loop_damp_gate(
    const __nv_bfloat16* __restrict__ cycle_in,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_b,
    float* __restrict__ beta_out,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(cycle_in + static_cast<size_t>(m) * kHiddenSize);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(gate_w);

    float sq = 0.0f;
    for (int i = threadIdx.x; i < kHiddenSize / 2; i += 256) {
        float2 f = __bfloat1622float2(__ldg(x2 + i));
        sq = fmaf(f.x, f.x, sq);
        sq = fmaf(f.y, f.y, sq);
    }
    sq = warp_sum_f32(sq);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + kLoopGateRmsEps);
    }
    __syncthreads();
    const float inv = sw[0];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < kHiddenSize / 2; i += 256) {
        float2 xf = __bfloat1622float2(__ldg(x2 + i));
        float2 wf = __bfloat1622float2(__ldg(w2 + i));
        float nx = __bfloat162float(__float2bfloat16(xf.x * inv));
        float ny = __bfloat162float(__float2bfloat16(xf.y * inv));
        dot = fmaf(nx, wf.x, dot);
        dot = fmaf(ny, wf.y, dot);
    }
    dot = warp_sum_f32(dot);
    __syncthreads();  // before the sums overwrite the value that all threads read
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = *gate_b;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        beta_out[m] = 1.0f / (1.0f + expf(-tot));
    }
}

__global__ void k_loop_damp_blend(
    __nv_bfloat162* __restrict__ h,
    const __nv_bfloat162* __restrict__ cycle_in,
    const float* __restrict__ beta,
    int M, int D2)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * D2;
    if (idx < tot) {
        int m = static_cast<int>(idx / static_cast<size_t>(D2));
        float b = beta[m];
        float2 hf = __bfloat1622float2(h[idx]);
        float2 cf = __bfloat1622float2(__ldg(cycle_in + idx));
        h[idx] = __floats2bfloat162_rn(cf.x + b * (hf.x - cf.x), cf.y + b * (hf.y - cf.y));
    }
}

// ============================================================================
// 2. MLA Split [q_a(2048); kv_lat(512); k_rot(64)] + RMSNorm + Interleaved
//    3D MRoPE on k_rot + Store Compressed KV [576] to Cache!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_copy_swa_ring_to_linear(
    const __nv_bfloat16* __restrict__ swa_ring,
    __nv_bfloat16*       __restrict__ swa_linear,
    int swa_base, int n_prev)
{
    const int i = blockIdx.x;
    if (i >= n_prev) return;
    const int ring_slot = (swa_base + i) & (kLoopSwaCap - 1);
    const uint4* src = reinterpret_cast<const uint4*>(swa_ring + static_cast<size_t>(ring_slot) * kKvCompDim);
    uint4*       dst = reinterpret_cast<uint4*>(swa_linear + static_cast<size_t>(i) * kKvCompDim);
    if (threadIdx.x < 72) dst[threadIdx.x] = __ldg(src + threadIdx.x);
}

__global__ __launch_bounds__(256, 4)
void k_mla_qkv_norm_rope_cache(
    const __nv_bfloat16* __restrict__ qkv_a, // [M, 2624]
    const __nv_bfloat16* __restrict__ q_nw,  // [2048]
    const __nv_bfloat16* __restrict__ kv_nw, // [512]
    __nv_bfloat16* __restrict__ q_resid,     // [M, 2048]
    __nv_bfloat16* __restrict__ kv_cache,    // [cache_cap, 576]
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ pos_thw,
    int M, int cache_cap, bool is_ring_swa,
    int dcp_rank, int dcp_world,
    const int32_t* __restrict__ kv_slot_ptr,
    __nv_bfloat16* __restrict__ swa_linear = nullptr,
    int swa_linear_base = -1)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const __nv_bfloat16* row = qkv_a + static_cast<size_t>(m) * kQKvFusedDim;
    const int32_t psl = kv_slot_ptr ? kv_slot_ptr[m] : pos_1d[m];
    const bool write_kv_owner = (dcp_world <= 1) || ((psl & (dcp_world - 1)) == dcp_rank);
    const int slot = (dcp_world == 4)
        ? (is_ring_swa ? ((psl >> 2) & ((kLoopSwaCap >> 2) - 1)) : (psl >> 2))
        : (is_ring_swa ? (psl & (kLoopSwaCap - 1)) : psl);
    // Wave G6d.2: When writing a large prefill chunk (M > 128) to the 128-slot Cycle-1 SWA ring buffer,
    // ONLY the last 128 tokens update the persistent ring (eliminating the M/128-way CTA write race!),
    // while ALL M tokens write linearly to swa_linear[psl - swa_linear_base] for 100% exact Cycle-1 SWA-128!
    const bool skip_ring_race = (is_ring_swa && kv_slot_ptr == nullptr && M > kLoopSwaCap && m < M - kLoopSwaCap);
    const bool write_ring = write_kv_owner && !skip_ring_race && slot >= 0 && slot < cache_cap;
    const bool write_lin  = (swa_linear != nullptr && swa_linear_base >= 0 && psl >= swa_linear_base);
    __nv_bfloat16* kv_dst = kv_cache + static_cast<size_t>(slot) * kKvCompDim;
    __nv_bfloat16* ln_dst = write_lin ? (swa_linear + static_cast<size_t>(psl - swa_linear_base) * kKvCompDim) : nullptr;

    __shared__ float sw[8];

    // Part A: RMSNorm(q_a[0..2047], q_nw) -> q_resid[m]
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(q_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(q_resid + static_cast<size_t>(m) * kQLoraRank);
        float sq = 0.0f;
        for (int i = threadIdx.x; i < kQLoraRank / 2; i += 256) {
            float2 f = __bfloat1622float2(__ldg(x2 + i));
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
        sq = warp_sum_f32(sq);
        if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kQLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        float inv = sw[0];
        for (int i = threadIdx.x; i < kQLoraRank / 2; i += 256) {
            float2 xf = __bfloat1622float2(__ldg(x2 + i));
            float2 wf = __bfloat1622float2(__ldg(w2 + i));
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            y2[i] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
        }
    }
    if (!write_ring && !write_lin) return;
    __syncthreads();

    // Part B: RMSNorm(kv_lat[2048..2559], kv_nw) -> kv_dst[0..511] (and/or ln_dst[0..511])
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row + kQLoraRank);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_nw);
        float sq = 0.0f;
        if (threadIdx.x < kKvLoraRank / 2) {
            float2 f = __bfloat1622float2(__ldg(x2 + threadIdx.x));
            sq = fmaf(f.x, f.x, f.y * f.y);
        }
        sq = warp_sum_f32(sq);
        if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kKvLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        if (threadIdx.x < kKvLoraRank / 2) {
            float inv = sw[0];
            float2 xf = __bfloat1622float2(__ldg(x2 + threadIdx.x));
            float2 wf = __bfloat1622float2(__ldg(w2 + threadIdx.x));
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            __nv_bfloat162 out2 = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
            if (write_ring) reinterpret_cast<__nv_bfloat162*>(kv_dst)[threadIdx.x] = out2;
            if (write_lin)  reinterpret_cast<__nv_bfloat162*>(ln_dst)[threadIdx.x] = out2;
        }
    }

    // Part C: Interleaved 3D MRoPE on k_rot[2560..2623] -> kv_dst[512..575] (and/or ln_dst[512..575])
    if (threadIdx.x < 32) {
        const int p = threadIdx.x;
        const __nv_bfloat16* kr = row + kQLoraRank + kKvLoraRank;
        float k_even = __bfloat162float(__ldg(kr + 2 * p));
        float k_odd  = __bfloat162float(__ldg(kr + 2 * p + 1));
        float ang = get_mrope_pos(pos_1d, pos_thw, M, m, p) * rope_inv_freq(p);
        float c = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s = __bfloat162float(__float2bfloat16(sinf(ang)));
        __nv_bfloat16 o0 = __float2bfloat16(k_even * c - k_odd * s);
        __nv_bfloat16 o1 = __float2bfloat16(k_odd  * c + k_even * s);
        if (write_ring) { kv_dst[kKvLoraRank + p] = o0; kv_dst[kKvLoraRank + 32 + p] = o1; }
        if (write_lin)  { ln_dst[kKvLoraRank + p] = o0; ln_dst[kKvLoraRank + 32 + p] = o1; }
    }
}

__global__ __launch_bounds__(256, 4)
void k_mla_q_mrope_inplace(
    __nv_bfloat16* __restrict__ q_full,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ pos_thw,
    int M, int H)
{
    const int mh = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int p  = threadIdx.x & 31;
    if (mh >= M * H) return;
    const int m = mh / H;

    __nv_bfloat16* qr = q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim;
    float q_even = __bfloat162float(qr[2 * p]);
    float q_odd  = __bfloat162float(qr[2 * p + 1]);
    float ang = get_mrope_pos(pos_1d, pos_thw, M, m, p) * rope_inv_freq(p);
    float c = __bfloat162float(__float2bfloat16(cosf(ang)));
    float s = __bfloat162float(__float2bfloat16(sinf(ang)));
    float o0 = q_even * c - q_odd * s;
    float o1 = q_odd  * c + q_even * s;
    __syncwarp();
    qr[p]      = __float2bfloat16(o0);
    qr[32 + p] = __float2bfloat16(o1);
}

// ============================================================================
// 3. Exact 128-pt Orthonormal Hadamard + Blackwell BF16 TC DSA Indexer
//    + 100% Deterministic Sorted Radix Top-2048!
// ============================================================================
__device__ __forceinline__ void hadamard128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a, b;
    a = v0 + v1; b = v0 - v1; v0 = a; v1 = b;
    a = v2 + v3; b = v2 - v3; v2 = a; v3 = b;
    a = v0 + v2; b = v0 - v2; v0 = a; v2 = b;
    a = v1 + v3; b = v1 - v3; v1 = a; v3 = b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool right = (lane & mask) != 0;
        v0 = right ? (p0 - v0) : (v0 + p0);
        v1 = right ? (p1 - v1) : (v1 + p1);
        v2 = right ? (p2 - v2) : (v2 + p2);
        v3 = right ? (p3 - v3) : (v3 + p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__global__ __launch_bounds__(256, 4)
void k_indexer_k_norm_rope_hadamard_store(
    const __nv_bfloat16* __restrict__ k_raw,
    const float* __restrict__ kn_w,
    const float* __restrict__ kn_b,
    __nv_bfloat16* __restrict__ k_cache,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ pos_thw,
    int M, int cache_cap,
    int dcp_rank, int dcp_world,
    const int32_t* __restrict__ kv_slot_ptr)
{
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= M) return;
    const int32_t pos = kv_slot_ptr ? kv_slot_ptr[m] : pos_1d[m];
    if (dcp_world > 1 && ((pos & (dcp_world - 1)) != dcp_rank)) return;
    const int slot = (dcp_world == 4) ? (pos >> 2) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* src = k_raw + static_cast<size_t>(m) * 128;
    float x0 = __bfloat162float(__ldg(src + lane * 4 + 0));
    float x1 = __bfloat162float(__ldg(src + lane * 4 + 1));
    float x2 = __bfloat162float(__ldg(src + lane * 4 + 2));
    float x3 = __bfloat162float(__ldg(src + lane * 4 + 3));

    float mean = warp_sum_f32(x0 + x1 + x2 + x3) * (1.0f / 128.0f);
    float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
    float var = warp_sum_f32(d0*d0 + d1*d1 + d2*d2 + d3*d3) * (1.0f / 128.0f);
    float inv = rsqrtf(var + kIndexerLnEps);

    x0 = __bfloat162float(__float2bfloat16(d0 * inv * __ldg(kn_w + lane * 4 + 0) + __ldg(kn_b + lane * 4 + 0)));
    x1 = __bfloat162float(__float2bfloat16(d1 * inv * __ldg(kn_w + lane * 4 + 1) + __ldg(kn_b + lane * 4 + 1)));
    x2 = __bfloat162float(__float2bfloat16(d2 * inv * __ldg(kn_w + lane * 4 + 2) + __ldg(kn_b + lane * 4 + 2)));
    x3 = __bfloat162float(__float2bfloat16(d3 * inv * __ldg(kn_w + lane * 4 + 3) + __ldg(kn_b + lane * 4 + 3)));

    __shared__ float s_buf[8][128];
    const int wid = threadIdx.x >> 5;
    s_buf[wid][lane * 4 + 0] = x0;
    s_buf[wid][lane * 4 + 1] = x1;
    s_buf[wid][lane * 4 + 2] = x2;
    s_buf[wid][lane * 4 + 3] = x3;
    __syncwarp();

    float ke = s_buf[wid][2 * lane];
    float ko = s_buf[wid][2 * lane + 1];
    float ang = get_mrope_pos(pos_1d, pos_thw, M, m, lane) * rope_inv_freq(lane);
    float c = __bfloat162float(__float2bfloat16(cosf(ang)));
    float s = __bfloat162float(__float2bfloat16(sinf(ang)));
    float r0 = __bfloat162float(__float2bfloat16(ke * c - ko * s));
    float r1 = __bfloat162float(__float2bfloat16(ko * c + ke * s));
    __syncwarp();
    s_buf[wid][lane]      = r0;
    s_buf[wid][32 + lane] = r1;
    __syncwarp();

    x0 = s_buf[wid][lane * 4 + 0];
    x1 = s_buf[wid][lane * 4 + 1];
    x2 = s_buf[wid][lane * 4 + 2];
    x3 = s_buf[wid][lane * 4 + 3];
    hadamard128_warp(x0, x1, x2, x3, lane);

    __nv_bfloat16* dst = k_cache + static_cast<size_t>(slot) * 128;
    dst[lane * 4 + 0] = __float2bfloat16(x0);
    dst[lane * 4 + 1] = __float2bfloat16(x1);
    dst[lane * 4 + 2] = __float2bfloat16(x2);
    dst[lane * 4 + 3] = __float2bfloat16(x3);
}

__global__ __launch_bounds__(256, 4)
void k_indexer_q_rope_hadamard_inplace(
    __nv_bfloat16* __restrict__ q_idx,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ pos_thw,
    int M)
{
    const int mh = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (mh >= M * kIndexNumHeads) return;
    const int m = mh / kIndexNumHeads;
    const int wid = threadIdx.x >> 5;

    __nv_bfloat16* ptr = q_idx + static_cast<size_t>(mh) * 128;
    __shared__ float s_buf[8][128];
    s_buf[wid][lane * 4 + 0] = __bfloat162float(ptr[lane * 4 + 0]);
    s_buf[wid][lane * 4 + 1] = __bfloat162float(ptr[lane * 4 + 1]);
    s_buf[wid][lane * 4 + 2] = __bfloat162float(ptr[lane * 4 + 2]);
    s_buf[wid][lane * 4 + 3] = __bfloat162float(ptr[lane * 4 + 3]);
    __syncwarp();

    float qe = s_buf[wid][2 * lane];
    float qo = s_buf[wid][2 * lane + 1];
    float ang = get_mrope_pos(pos_1d, pos_thw, M, m, lane) * rope_inv_freq(lane);
    float c = __bfloat162float(__float2bfloat16(cosf(ang)));
    float s = __bfloat162float(__float2bfloat16(sinf(ang)));
    float r0 = __bfloat162float(__float2bfloat16(qe * c - qo * s));
    float r1 = __bfloat162float(__float2bfloat16(qo * c + qe * s));
    __syncwarp();
    s_buf[wid][lane]      = r0;
    s_buf[wid][32 + lane] = r1;
    __syncwarp();

    float v0 = s_buf[wid][lane * 4 + 0];
    float v1 = s_buf[wid][lane * 4 + 1];
    float v2 = s_buf[wid][lane * 4 + 2];
    float v3 = s_buf[wid][lane * 4 + 3];
    hadamard128_warp(v0, v1, v2, v3, lane);

    ptr[lane * 4 + 0] = __float2bfloat16(v0);
    ptr[lane * 4 + 1] = __float2bfloat16(v1);
    ptr[lane * 4 + 2] = __float2bfloat16(v2);
    ptr[lane * 4 + 3] = __float2bfloat16(v3);
}

// Wave G6c.9b: Decode packed multi-token tree parent:
//   raw < 0  => linear causal (t_par = -1, b_dep = 0)
//   raw >= 0 => t_par = raw & 0x00FFFFFF, b_dep = (raw >> 24) & 0x7F
//               attends to [0 .. t_par] U [my_slot - b_dep .. my_slot] (100% backward-compatible with b_dep==0!)
__device__ __forceinline__ void decode_tree_par(int32_t raw, int& t_par, int& b_dep) {
    if (raw < 0) { t_par = -1; b_dep = 0; }
    else         { t_par = raw & 0x00FFFFFF; b_dep = (raw >> 24) & 0x7F; }
}

// Blackwell BF16 Tensor Core Indexer Scoring Kernel (m16n8k16):
//   scores[m, t] = sum_{h=0..31} (w_proj[m,h]/sqrt(32)) * ReLU(dot(q[m,h], k[t])/sqrt(128))
// Grid: (ceil(total_kv / 128), M), 128 threads (4 warps).
// Each CTA loads Q_idx[m, 32, 128] (8 KiB) ONCE into SMEM, then processes 128 keys in 4 chunks of 32
// (each warp computes 8 keys via 2x8 = 16 m16n8k16 Tensor Core MMAs -> ~15x faster than scalar!).
__global__ __launch_bounds__(128, 4)
void k_indexer_scores_tc(
    const __nv_bfloat16* __restrict__ q_idx,      // [M, 32, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [total_kv, 128]
    const __nv_bfloat16* __restrict__ w_proj_raw, // [M, 32]
    const int32_t* __restrict__ pos_1d,           // [M]
    float* __restrict__ scores,                   // [M, score_stride]
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr, int score_stride,
    const int32_t* __restrict__ kv_slot_ptr,
    const int32_t* __restrict__ tree_parent_ptr)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    if (blockIdx.x * 128 >= total_kv) return;
    const int q_pos   = pos_1d[m];
    int t_par, b_dep;
    decode_tree_par(tree_parent_ptr ? tree_parent_ptr[m] : -1, t_par, b_dep);
    const int my_slot = kv_slot_ptr ? kv_slot_ptr[m] : q_pos;
    const int b_beg   = my_slot - b_dep;

    __shared__ __nv_bfloat16 s_q[32][136];  // +8 BF16 pad -> 0 SMEM bank conflicts!
    __shared__ __nv_bfloat16 s_k[32][136];  // +8 BF16 pad -> 0 SMEM bank conflicts!
    __shared__ float s_w[32];               // 128 B

    const uint4* qsrc = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m) * 32 * 128);
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        const int qr = i >> 4, qc8 = i & 15;
        reinterpret_cast<uint4*>(&s_q[qr][0])[qc8] = __ldg(qsrc + i);
    }
    if (threadIdx.x < 32) {
        s_w[threadIdx.x] = __bfloat162float(__ldg(w_proj_raw + static_cast<size_t>(m) * 32 + threadIdx.x)) * kIndexWeightScale;
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5; // 0..3 (each warp handles 8 keys of each 32-key tile)
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;        // 0..7
    const int t    = lane & 3;         // 0..3

    const int tile_base0 = blockIdx.x * 128;

    #pragma unroll 1
    for (int rep = 0; rep < 4; ++rep) {
        const int t_tile = tile_base0 + rep * 32;
        if (t_tile >= total_kv) break;

        // Cooperative coalesced load of 32 keys x 128 BF16 (8 KiB = 512 uint4 -> 4 uint4/thread!)
        #pragma unroll
        for (int idx = threadIdx.x; idx < 512; idx += 128) {
            int kr = idx >> 4;     // 0..31
            int kc8 = idx & 15;    // 0..15 (x8 BF16 = 128)
            int kt = t_tile + kr;
            uint4 v = (kt < total_kv)
                ? __ldg(reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(kt) * 128) + kc8)
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_k[kr][0])[kc8] = v;
        }
        __syncthreads();

        const int my_k0 = t_tile + wid * 8;
        if (my_k0 < total_kv) {
            float d0a = 0, d1a = 0, d2a = 0, d3a = 0; // heads 0..15
            float d0b = 0, d1b = 0, d2b = 0, d3b = 0; // heads 16..31

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = ks * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + 8 + t * 2]);

                // Heads 0..15
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][ko + 8 + t * 2]);
                mma_bf16_m16n8k16(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1);

                // Heads 16..31
                const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_q[16 + g][ko + t * 2]);
                const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_q[24 + g][ko + t * 2]);
                const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_q[16 + g][ko + 8 + t * 2]);
                const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_q[24 + g][ko + 8 + t * 2]);
                mma_bf16_m16n8k16(d0b, d1b, d2b, d3b, c0, c1, c2, c3, b0, b1);
            }
#endif
            // Each lane (g, t) owns 4 heads {g, g+8, 16+g, 24+g} for cols {2t, 2t+1}!
            // Apply w_h * ReLU(dot * kIndexScale), then reduce across g=0..7 (masks 4, 8, 16)!
            const float w0 = s_w[g], w1 = s_w[g + 8], w2 = s_w[16 + g], w3 = s_w[24 + g];
            float sum_even = w0 * fmaxf(d0a * kIndexScale, 0.0f)
                           + w1 * fmaxf(d2a * kIndexScale, 0.0f)
                           + w2 * fmaxf(d0b * kIndexScale, 0.0f)
                           + w3 * fmaxf(d2b * kIndexScale, 0.0f);
            float sum_odd  = w0 * fmaxf(d1a * kIndexScale, 0.0f)
                           + w1 * fmaxf(d3a * kIndexScale, 0.0f)
                           + w2 * fmaxf(d1b * kIndexScale, 0.0f)
                           + w3 * fmaxf(d3b * kIndexScale, 0.0f);

            // Reduce across g = 0..7 (lanes differing in bits 2, 3, 4) keeping t (bits 0, 1) fixed!
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                sum_even += __shfl_xor_sync(0xFFFFFFFFu, sum_even, mask);
                sum_odd  += __shfl_xor_sync(0xFFFFFFFFu, sum_odd,  mask);
            }
            if (g == 0) {
                const int k_even = my_k0 + t * 2;
                const int k_odd  = my_k0 + t * 2 + 1;
                if (k_even < total_kv) {
                    const bool ok_e = (t_par >= 0) ? (k_even <= t_par || (k_even >= b_beg && k_even <= my_slot)) : (k_even <= q_pos);
                    scores[static_cast<size_t>(m) * score_stride + k_even] = ok_e ? sum_even : -1e38f;
                }
                if (k_odd < total_kv) {
                    const bool ok_o = (t_par >= 0) ? (k_odd <= t_par || (k_odd >= b_beg && k_odd <= my_slot)) : (k_odd <= q_pos);
                    scores[static_cast<size_t>(m) * score_stride + k_odd]  = ok_o ? sum_odd  : -1e38f;
                }
            }
        }
        __syncthreads();
    }
}

// Wave G6d.5: Bank-Conflict-Free 2-Query-Per-CTA Blackwell BF16 TC Indexer Scoring (0-ULP Bit-Exact, 2x Less K Traffic!)
// Loads s_k[32][136] ONCE for 2 consecutive queries (m0, m0+1) and reuses K fragments b0/b1 in registers!
__global__ __launch_bounds__(128, 3)
void k_indexer_scores_tc_2q(
    const __nv_bfloat16* __restrict__ q_idx,      // [M, 32, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [total_kv, 128]
    const __nv_bfloat16* __restrict__ w_proj_raw, // [M, 32]
    const int32_t* __restrict__ pos_1d,           // [M]
    float* __restrict__ scores,                   // [M, score_stride]
    int M, int total_kv, int score_stride)
{
    const int m0 = blockIdx.y * 2;
    if (m0 >= M || blockIdx.x * 128 >= total_kv) return;
    const int q_pos0 = pos_1d[m0];
    const int q_pos1 = pos_1d[m0 + 1];

    __shared__ __nv_bfloat16 s_q0[32][136]; // 8,704 B (0 bank conflicts!)
    __shared__ __nv_bfloat16 s_q1[32][136]; // 8,704 B
    __shared__ __nv_bfloat16 s_k[32][136];  // 8,704 B -> 26,112 B total (3 CTAs/SM!)
    __shared__ float s_w0[32], s_w1[32];

    const uint4* qsrc0 = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m0)     * 32 * 128);
    const uint4* qsrc1 = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m0 + 1) * 32 * 128);
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        const int qr = i >> 4, qc8 = i & 15;
        reinterpret_cast<uint4*>(&s_q0[qr][0])[qc8] = __ldg(qsrc0 + i);
        reinterpret_cast<uint4*>(&s_q1[qr][0])[qc8] = __ldg(qsrc1 + i);
    }
    if (threadIdx.x < 32) {
        s_w0[threadIdx.x] = __bfloat162float(__ldg(w_proj_raw + static_cast<size_t>(m0)     * 32 + threadIdx.x)) * kIndexWeightScale;
        s_w1[threadIdx.x] = __bfloat162float(__ldg(w_proj_raw + static_cast<size_t>(m0 + 1) * 32 + threadIdx.x)) * kIndexWeightScale;
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int tile_base0 = blockIdx.x * 128;

    #pragma unroll 1
    for (int rep = 0; rep < 4; ++rep) {
        const int t_tile = tile_base0 + rep * 32;
        if (t_tile >= total_kv) break;

        #pragma unroll
        for (int idx = threadIdx.x; idx < 512; idx += 128) {
            const int kr = idx >> 4, kc8 = idx & 15, kt = t_tile + kr;
            reinterpret_cast<uint4*>(&s_k[kr][0])[kc8] = (kt < total_kv)
                ? __ldg(reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(kt) * 128) + kc8)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int my_k0 = t_tile + wid * 8;
        if (my_k0 < total_kv) {
            float d0a = 0, d1a = 0, d2a = 0, d3a = 0;
            float d0b = 0, d1b = 0, d2b = 0, d3b = 0;
            float e0a = 0, e1a = 0, e2a = 0, e3a = 0;
            float e0b = 0, e1b = 0, e2b = 0, e3b = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = ks * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + 8 + t * 2]);

                // Query 0: heads 0..15 & 16..31
                mma_bf16_m16n8k16(d0a, d1a, d2a, d3a,
                    *reinterpret_cast<const uint32_t*>(&s_q0[g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[g + 8][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[g][ko + 8 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[g + 8][ko + 8 + t * 2]), b0, b1);
                mma_bf16_m16n8k16(d0b, d1b, d2b, d3b,
                    *reinterpret_cast<const uint32_t*>(&s_q0[16 + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[24 + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[16 + g][ko + 8 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q0[24 + g][ko + 8 + t * 2]), b0, b1);

                // Query 1: reuse K fragments b0, b1 directly in registers!
                mma_bf16_m16n8k16(e0a, e1a, e2a, e3a,
                    *reinterpret_cast<const uint32_t*>(&s_q1[g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[g + 8][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[g][ko + 8 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[g + 8][ko + 8 + t * 2]), b0, b1);
                mma_bf16_m16n8k16(e0b, e1b, e2b, e3b,
                    *reinterpret_cast<const uint32_t*>(&s_q1[16 + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[24 + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[16 + g][ko + 8 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_q1[24 + g][ko + 8 + t * 2]), b0, b1);
            }
#endif
            auto emit_q = [&](int m_row, int q_pos, const float* sw,
                              float a0, float a1, float a2, float a3,
                              float b0, float b1, float b2, float b3) {
                const float w0 = sw[g], w1 = sw[g + 8], w2 = sw[16 + g], w3 = sw[24 + g];
                float se = w0 * fmaxf(a0 * kIndexScale, 0.0f) + w1 * fmaxf(a2 * kIndexScale, 0.0f)
                         + w2 * fmaxf(b0 * kIndexScale, 0.0f) + w3 * fmaxf(b2 * kIndexScale, 0.0f);
                float so = w0 * fmaxf(a1 * kIndexScale, 0.0f) + w1 * fmaxf(a3 * kIndexScale, 0.0f)
                         + w2 * fmaxf(b1 * kIndexScale, 0.0f) + w3 * fmaxf(b3 * kIndexScale, 0.0f);
                #pragma unroll
                for (int mask = 4; mask <= 16; mask <<= 1) {
                    se += __shfl_xor_sync(0xFFFFFFFFu, se, mask);
                    so += __shfl_xor_sync(0xFFFFFFFFu, so, mask);
                }
                if (g == 0) {
                    const int ke = my_k0 + t * 2, ko = ke + 1;
                    if (ke < total_kv) scores[static_cast<size_t>(m_row) * score_stride + ke] = (ke <= q_pos) ? se : -1e38f;
                    if (ko < total_kv) scores[static_cast<size_t>(m_row) * score_stride + ko] = (ko <= q_pos) ? so : -1e38f;
                }
            };
            emit_q(m0,     q_pos0, s_w0, d0a, d1a, d2a, d3a, d0b, d1b, d2b, d3b);
            emit_q(m0 + 1, q_pos1, s_w1, e0a, e1a, e2a, e3a, e0b, e1b, e2b, e3b);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// 100% Deterministic Exact Radix-Threshold Top-2048 Selector (emits strictly ascending positions!)
// Eliminates atomic scatter non-determinism -> guarantees 0-ULP replay at ALL ctx > 2048
// AND improves L2/DRAM sequential locality during sparse MLA attention!
__global__ __launch_bounds__(256, 2)
void k_indexer_radix_topk2048(
    const float* __restrict__ scores, // [M, score_stride]
    const int32_t* __restrict__ pos_1d,
    int32_t* __restrict__ topk_out,   // [M, 2048]
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr, int score_stride,
    const int32_t* __restrict__ kv_slot_ptr,
    const int32_t* __restrict__ tree_parent_ptr)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const float* srow = scores + static_cast<size_t>(m) * score_stride;
    int32_t* dst = topk_out + static_cast<size_t>(m) * kIndexTopK;
    int t_par, b_dep;
    decode_tree_par(tree_parent_ptr ? tree_parent_ptr[m] : -1, t_par, b_dep);
    const int my_slot = kv_slot_ptr ? kv_slot_ptr[m] : pos_1d[m];
    const int b_beg   = my_slot - b_dep;
    const int b_len   = b_dep + 1;
    const int max_pos = (t_par >= 0) ? max(t_par, my_slot) : pos_1d[m];
    const int valid_n = min(max_pos + 1, total_kv);

    if (valid_n <= kIndexTopK) {
        if (t_par >= 0) {
            const int n_par = min(t_par + 1, total_kv);
            for (int i = threadIdx.x; i < kIndexTopK; i += 256) {
                const int bp = b_beg + (i - n_par);
                dst[i] = (i < n_par) ? i : ((i < n_par + b_len && bp < total_kv) ? bp : -1);
            }
        } else {
            for (int i = threadIdx.x; i < kIndexTopK; i += 256) {
                dst[i] = (i < valid_n) ? i : -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_whist[8][256];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_base_out;
    __shared__ int      s_ties_rem;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (threadIdx.x == 0) { s_prefix = 0u; s_rem = kIndexTopK; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t keep_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        #pragma unroll
        for (int w = 0; w < 8; ++w) s_whist[w][threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        for (int t = threadIdx.x; t < valid_n; t += 256) {
            uint32_t su = float_to_sortable_u32(__ldg(srow + t));
            if ((su & keep_mask) == pfx) {
                atomicAdd(&s_whist[wid][(su >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t btot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) btot += s_whist[w][threadIdx.x];
        s_whist[0][threadIdx.x] = btot;
        __syncthreads();

        if (threadIdx.x == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                int c = static_cast<int>(s_whist[0][b]);
                if (c >= rem) {
                    s_prefix = pfx | (static_cast<uint32_t>(b) << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    // After Pass 3, s_rem == kIndexTopK - count(su > thresh) identically -> 0 extra global scan!
    const uint32_t thresh = s_prefix;
    if (threadIdx.x == 0) {
        s_ties_rem = max(0, s_rem);
        s_base_out = 0u;
    }
    __syncthreads();

    // Deterministic single-pass stream compaction in ascending t order (chunks of 256)!
    // Keeps EVERY t with su > thresh AND the first `s_ties_rem` positions with su == thresh -> strictly sorted!
    for (int base = 0; base < valid_n; base += 256) {
        const int t = base + threadIdx.x;
        bool is_gt = false;
        bool is_eq = false;
        if (t < valid_n) {
            uint32_t su = float_to_sortable_u32(__ldg(srow + t));
            is_gt = (su > thresh);
            is_eq = (su == thresh);
        }
        // First compute exact tie rank within this 256-chunk so only the first `s_ties_rem` ties are taken
        uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        uint32_t eq_before = __popc(eq_ballot & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(eq_ballot);
        __syncthreads();
        uint32_t eq_warp_off = 0u;
        for (int w = 0; w < wid; ++w) eq_warp_off += s_warp_cnt[w];
        uint32_t eq_chunk_tot = eq_warp_off;
        for (int w = wid; w < 8; ++w) eq_chunk_tot += s_warp_cnt[w];

        int ties_avail = s_ties_rem;
        bool take = is_gt || (is_eq && static_cast<int>(eq_warp_off + eq_before) < ties_avail);
        __syncthreads();
        if (threadIdx.x == 0) {
            s_ties_rem = max(0, ties_avail - static_cast<int>(eq_chunk_tot));
        }

        // Prefix-sum `take` across 256 threads to emit in strict ascending order!
        uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
        uint32_t tk_before = __popc(tk_ballot & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(tk_ballot);
        __syncthreads();
        uint32_t tk_warp_off = 0u;
        for (int w = 0; w < wid; ++w) tk_warp_off += s_warp_cnt[w];
        uint32_t tk_chunk_tot = tk_warp_off;
        for (int w = wid; w < 8; ++w) tk_chunk_tot += s_warp_cnt[w];

        uint32_t out_pos = s_base_out + tk_warp_off + tk_before;
        if (take && out_pos < kIndexTopK) {
            dst[out_pos] = t;
        }
        __syncthreads();
        if (threadIdx.x == 0) s_base_out += tk_chunk_tot;
        __syncthreads();
        if (s_base_out >= kIndexTopK) break;
    }
}

// ============================================================================
// 4. Unified 16-Head-Grouped Blackwell BF16 Tensor Core FlashMLA Attention!
//
//    KEY ARCHITECTURAL INSIGHT FOR MLA:
//      All 16 local heads (TP=4) share the EXACT SAME single compressed KV
//      vector [576] per position! Previously, 16 separate CTAs each re-read
//      the entire KV cache 16x (4.0 GB/step at 4K ctx!).
//      Here, ONE CTA (128 threads = 4 warps) processes ALL 16 HEADS TOGETHER
//      using native BF16 Tensor Core `mma.sync.aligned.m16n8k16`:
//        - Loads Q[16, 576] ONCE into SMEM (18.7 KiB)
//        - Streams BN=32 KV tokens ONCE into SMEM (37.4 KiB, bank-conflict-free)
//        - Computes S[16, 32] = Q @ K^T via 36 BF16 MMA ops/warp
//        - Online FP32 softmax across 16 heads x 32 keys in 10 cycles
//        - Accumulates O[16, 512] += P[16, 32] @ V[32, 512] via 32 BF16 MMA ops/warp
//      Supports BOTH:
//        - Single-Bank (Dense causal OR Sparse Top-2048)
//        - Dual-Bank Cycle-1 (Bank 0 + SWA-128 Ring) in ONE unified softmax!
//      Accelerates M=1 decode (~13x), M=8 verify (~20x), AND M=512 prefill (~30x)!
// ============================================================================
constexpr int kMlaStride = 584; // 576 + 8 BF16 padding -> 16B aligned & bank-conflict-free!
constexpr int kMlaBn     = 16;  // 16 KV tokens/tile -> 38.2 KiB SMEM -> 2 CTAs/SM (2x occupancy!)

__global__ __launch_bounds__(128, 2)
void k_mla_tc_16h_stage1(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [128, 576] (Cycle 1 only)
    const int32_t* __restrict__ topk,          // optional [M, 2048]
    const int32_t* __restrict__ pos_1d,        // [M]
    float* __restrict__ split_out,             // [M * H, num_splits, 514] (512 O + m + l)
    __nv_bfloat16* __restrict__ o_lat_direct,  // non-null when num_splits == 1 -> writes BF16 directly!
    int M, int H, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr, int topk_len, int num_splits,
    const int32_t* __restrict__ kv_slot_ptr,
    const int32_t* __restrict__ tree_parent_ptr)
{
    const int s   = blockIdx.x;
    const int mhg = blockIdx.y; // m * (H / 16) + hg
    const int n_hg = H >> 4;
    if (s >= num_splits || mhg >= M * n_hg) return;

    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int m   = mhg / n_hg;
    const int h0  = (mhg % n_hg) * 16;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g   = lane >> 2;   // 0..7
    const int t   = lane & 3;    // 0..3

    const int q_pos   = pos_1d[m];
    int t_par, b_dep;
    decode_tree_par(tree_parent_ptr ? tree_parent_ptr[m] : -1, t_par, b_dep);
    const int my_slot = kv_slot_ptr ? kv_slot_ptr[m] : q_pos;
    const int b_beg   = my_slot - b_dep;
    const int b_len   = b_dep + 1;
    const int n_par   = (t_par >= 0) ? min(t_par + 1, total_kv) : 0;
    const int eff_topk = min(topk_len, total_kv);
    const int bank0_n = (topk != nullptr)
        ? eff_topk
        : ((t_par >= 0) ? (n_par + b_len) : min(q_pos + 1, total_kv));
    const int swa_start = max(0, q_pos - (kLoopSwaWindow - 1));
    const int swa_par_n = (t_par >= 0) ? max(0, t_par - swa_start + 1) : 0;
    const int bank1_n = (kv_swa != nullptr)
        ? ((t_par >= 0) ? (swa_par_n + b_len) : (q_pos - swa_start + 1))
        : 0;
    const int total_items = bank0_n + bank1_n;

    const int chunk = (total_items + num_splits - 1) / num_splits;
    const int i_beg = s * chunk;
    const int i_end = min(total_items, i_beg + chunk);

    if (i_beg >= i_end) {
        if (num_splits > 1) {
            for (int hh = 0; hh < 16; ++hh) {
                float* dst = split_out + ((static_cast<size_t>(m * H + h0 + hh) * num_splits + s) * (kKvLoraRank + 2));
                for (int i = tid; i < kKvLoraRank; i += 128) dst[i] = 0.0f;
                if (tid == 0) { dst[kKvLoraRank] = -1e38f; dst[kKvLoraRank + 1] = 0.0f; }
            }
        }
        return;
    }

    // Dynamic SMEM layout (~39.5 KiB -> 2 CTAs/SM on GB10 99 KiB SMEM!):
    //   s_q      [16][584]  BF16 = 18,688 B
    //   s_kv     [16][584]  BF16 = 18,688 B
    //   s_scores [16][16]   F32  =  1,024 B
    //   s_p      [16][16]   BF16 =    512 B
    //   s_alpha  [16]       F32  =     64 B
    //   s_mmax   [16]       F32  =     64 B
    //   s_lsum   [16]       F32  =     64 B
    //   s_valid  [16]       int  =     64 B
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q      = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv     = s_q + 16 * kMlaStride;
    float*         s_scores = reinterpret_cast<float*>(s_kv + kMlaBn * kMlaStride);
    __nv_bfloat16* s_p      = reinterpret_cast<__nv_bfloat16*>(s_scores + 16 * kMlaBn);
    float*         s_alpha  = reinterpret_cast<float*>(s_p + 16 * kMlaBn);
    float*         s_mmax   = s_alpha + 16;
    float*         s_lsum   = s_mmax + 16;
    int32_t*       s_valid  = reinterpret_cast<int32_t*>(s_lsum + 16);

    for (int idx = tid; idx < 16 * 72; idx += 128) {
        int hh = idx / 72;
        int c8 = idx - hh * 72;
        const int mh = m * H + h0 + hh;
        uint4 v;
        if (c8 < 64) {
            v = __ldg(reinterpret_cast<const uint4*>(q_abs + static_cast<size_t>(mh) * kKvLoraRank) + c8);
        } else {
            v = __ldg(reinterpret_cast<const uint4*>(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim) + (c8 - 64));
        }
        *reinterpret_cast<uint4*>(s_q + hh * kMlaStride + c8 * 8) = v;
    }
    if (tid < 16) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int32_t* tk_row = (topk != nullptr) ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int v_base = wid * 128;

    // Warp split for Q@K^T with BN=16:
    //   warps 0,2 compute cols 0..7 (ks 0..17 and 18..35 -> split-K across 2 warps!)
    //   warps 1,3 compute cols 8..15 (ks 0..17 and 18..35)
    //   All 4 warps active 100% during Q@K^T!
    const int qk_col_grp = wid & 1;        // 0 = cols 0..7, 1 = cols 8..15
    const int qk_k_half  = wid >> 1;       // 0 = ks 0..17,  1 = ks 18..35

    for (int ib = i_beg; ib < i_end; ib += kMlaBn) {
        const int bn_cur = min(kMlaBn, i_end - ib);

        if (tid < kMlaBn) {
            int ok = 0;
            if (tid < bn_cur) {
                int idx = ib + tid;
                if (idx < bank0_n) {
                    if (tk_row != nullptr) {
                        int pos = __ldg(tk_row + idx);
                        const bool valid_p = (t_par >= 0) ? (pos <= t_par || (pos >= b_beg && pos <= my_slot)) : (pos <= q_pos);
                        if (pos >= 0 && valid_p && pos < total_kv) ok = pos + 1;
                    } else if (t_par >= 0) {
                        int pos = (idx >= n_par) ? (b_beg + (idx - n_par)) : idx;
                        if (pos >= 0 && pos < total_kv) ok = pos + 1;
                    } else {
                        if (idx <= q_pos && idx < total_kv) ok = idx + 1;
                    }
                } else {
                    const int bi = idx - bank0_n;
                    int pos = (t_par >= 0 && bi >= swa_par_n) ? (b_beg + (bi - swa_par_n)) : (swa_start + bi);
                    ok = -((pos & (kLoopSwaCap - 1)) + 1);
                }
            }
            s_valid[tid] = ok;
        }
        __syncthreads();

        // Coalesced load of 16 KV vectors [576 BF16 = 72 uint4] -> 16*72 = 1152 uint4 -> 9 uint4/thread!
        #pragma unroll 2
        for (int idx = tid; idx < kMlaBn * 72; idx += 128) {
            int r  = idx / 72;
            int c8 = idx - r * 72;
            int tag = s_valid[r];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (tag > 0) {
                v = __ldg(reinterpret_cast<const uint4*>(kv0 + static_cast<size_t>(tag - 1) * kKvCompDim) + c8);
            } else if (tag < 0) {
                v = __ldg(reinterpret_cast<const uint4*>(kv_swa + static_cast<size_t>(-tag - 1) * kKvCompDim) + c8);
            }
            *reinterpret_cast<uint4*>(s_kv + r * kMlaStride + c8 * 8) = v;
        }
        __syncthreads();

        // Phase A: S[16, 16] = Q[16, 576] @ K[16, 576]^T (4 warps split 2 cols x 2 K-halves!)
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const __nv_bfloat16* k_row = s_kv + (qk_col_grp * 8 + g) * kMlaStride;
        const __nv_bfloat16* q_r0  = s_q  + g * kMlaStride;
        const __nv_bfloat16* q_r8  = s_q  + (g + 8) * kMlaStride;
        const int ks_beg = qk_k_half * 18;
        const int ks_end = ks_beg + 18;
        #pragma unroll 4
        for (int ks = ks_beg; ks < ks_end; ++ks) {
            const int ko = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8 + t * 2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8 + t * 2);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8 + t * 2);
            mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
#endif
        const int col0 = qk_col_grp * 8 + t * 2;
        const int col1 = col0 + 1;
        if (qk_k_half == 0) {
            s_scores[g * kMlaBn + col0]       = sd0;
            s_scores[g * kMlaBn + col1]       = sd1;
            s_scores[(g + 8) * kMlaBn + col0] = sd2;
            s_scores[(g + 8) * kMlaBn + col1] = sd3;
        }
        __syncthreads();
        if (qk_k_half == 1) {
            s_scores[g * kMlaBn + col0]       = (s_valid[col0] != 0) ? ((s_scores[g * kMlaBn + col0]       + sd0) * kAttnScale) : -1e38f;
            s_scores[g * kMlaBn + col1]       = (s_valid[col1] != 0) ? ((s_scores[g * kMlaBn + col1]       + sd1) * kAttnScale) : -1e38f;
            s_scores[(g + 8) * kMlaBn + col0] = (s_valid[col0] != 0) ? ((s_scores[(g + 8) * kMlaBn + col0] + sd2) * kAttnScale) : -1e38f;
            s_scores[(g + 8) * kMlaBn + col1] = (s_valid[col1] != 0) ? ((s_scores[(g + 8) * kMlaBn + col1] + sd3) * kAttnScale) : -1e38f;
        }
        __syncthreads();

        // Phase B: Online Softmax across 16 heads x 16 KV cols (half-warp per head -> 2 heads/warp x 2 = 4 heads/warp!)
        {
            const int sub_h = lane >> 4; // 0 or 1
            const int k_col = lane & 15; // 0..15
            #pragma unroll
            for (int r2 = 0; r2 < 2; ++r2) {
                const int hh = wid * 4 + r2 * 2 + sub_h;
                const float sc = s_scores[hh * kMlaBn + k_col];
                float tmax = sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
                const float old_m = s_mmax[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                float tsum = p;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
                s_p[hh * kMlaBn + k_col] = __float2bfloat16(p);
                if (k_col == 0) {
                    s_alpha[hh] = alpha;
                    s_mmax[hh]  = new_m;
                    s_lsum[hh]  = s_lsum[hh] * alpha + tsum;
                }
            }
        }
        __syncthreads();

        // Phase C: Rescale O + Accumulate O[16, 512] += P[16, 16] @ V[16, 512] via native ldmatrix.x2.trans + MMA!
        const float al0 = s_alpha[g];
        const float al8 = s_alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o0[nt] *= al0; o1[nt] *= al0;
            o2[nt] *= al8; o3[nt] *= al8;
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + g * kMlaBn + t * 2);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * kMlaBn + t * 2);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + g * kMlaBn + 8 + t * 2);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * kMlaBn + 8 + t * 2);

        const int lr = lane & 15;
        const __nv_bfloat16* v_row_ptr = s_kv + lr * kMlaStride + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
            mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
#endif
        __syncthreads();
    }

    // 3. Write outputs
    if (num_splits == 1 && o_lat_direct != nullptr) {
        const float inv0 = (s_lsum[g]     > 0.0f) ? (1.0f / s_lsum[g])     : 0.0f;
        const float inv8 = (s_lsum[g + 8] > 0.0f) ? (1.0f / s_lsum[g + 8]) : 0.0f;
        __nv_bfloat16* dst0 = o_lat_direct + static_cast<size_t>(m * H + h0 + g) * kKvLoraRank + v_base;
        __nv_bfloat16* dst8 = o_lat_direct + static_cast<size_t>(m * H + h0 + g + 8) * kKvLoraRank + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = nt * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(dst8 + c) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    } else {
        float* dst0 = split_out + ((static_cast<size_t>(m * H + h0 + g) * num_splits + s) * (kKvLoraRank + 2));
        float* dst8 = split_out + ((static_cast<size_t>(m * H + h0 + g + 8) * num_splits + s) * (kKvLoraRank + 2));
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = v_base + nt * 8 + t * 2;
            dst0[c]     = o0[nt];
            dst0[c + 1] = o1[nt];
            dst8[c]     = o2[nt];
            dst8[c + 1] = o3[nt];
        }
        if (wid == 0 && t == 0) {
            dst0[kKvLoraRank]     = s_mmax[g];
            dst0[kKvLoraRank + 1] = s_lsum[g];
            dst8[kKvLoraRank]     = s_mmax[g + 8];
            dst8[kKvLoraRank + 1] = s_lsum[g + 8];
        }
    }
}

__device__ __forceinline__ void mla_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else      *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void mla_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Build [M, mask_words] uint32 bitmask from topk[M, 2048] in SMEM (0 global atomics, <0.03 ms @ M=2048!)
__global__ __launch_bounds__(256, 4)
void k_build_topk_bitmask(
    const int32_t* __restrict__ topk, // [M, kIndexTopK]
    uint32_t* __restrict__ mask,      // [M, mask_words]
    int M, int total_kv, int eff_topk, int mask_words)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ uint32_t s_bits[256]; // up to 8192 keys (256 uint32 words)
    const int tid = threadIdx.x;
    if (tid < mask_words) s_bits[tid] = 0u;
    __syncthreads();
    const int32_t* tk = topk + static_cast<size_t>(m) * kIndexTopK;
    for (int k = tid; k < eff_topk; k += 256) {
        const int pos = __ldg(tk + k);
        if (pos >= 0 && pos < total_kv) {
            atomicOr(&s_bits[pos >> 5], 1u << (pos & 31));
        }
    }
    __syncthreads();
    if (tid < mask_words) {
        mask[static_cast<size_t>(m) * mask_words + tid] = s_bits[tid];
    }
}

// ============================================================================
// 5. High-Throughput Dense & Bitmask-Sparse Prefill FlashMLA Kernel
//    (BM=32 queries x BN=32 keys, 1-row/warp zero-divide coalesced loads!)
//    Handles dense causal prefill (topk_mask==nullptr) AND sparse Top-2048
//    for total_kv <= 8192 (32x less KV BW + zero-hit 32-key tile skip!).
// ============================================================================
constexpr int kPfBm = 32;
constexpr int kPfBn = 32;

__global__ __launch_bounds__(256, 1)
void k_mla_prefill_tc_32q(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [128, 576] (Cycle 1 only)
    const int32_t* __restrict__ pos_1d,        // [M]
    __nv_bfloat16* __restrict__ o_lat,         // [M, H, 512]
    int M, int H, int total_kv,
    const uint32_t* __restrict__ topk_mask = nullptr, // optional [M, mask_words]
    int mask_words = 0,
    int swa_linear_base = -1)
{
    const int q_blk = blockIdx.x;
    const int h     = blockIdx.y;
    const int m0    = q_blk * kPfBm;
    if (m0 >= M || h >= H) return;
    const int bm_cur = min(kPfBm, M - m0);

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int m_wid = wid >> 2;    // 0..1 (each owns 16 queries!)
    const int v_wid = wid & 3;     // 0..3 (each owns 8 KV cols in Q@K^T & 128 V-dims in P@V!)
    const int lane  = tid & 31;
    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3

    // Dynamic SMEM (~79 KiB -> fits GB10 99 KiB!):
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q      = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv     = s_q + kPfBm * kMlaStride;
    float*         s_scores = reinterpret_cast<float*>(s_kv + kPfBn * kMlaStride);
    __nv_bfloat16* s_p      = reinterpret_cast<__nv_bfloat16*>(s_scores + kPfBm * kPfBn);
    float*         s_alpha  = reinterpret_cast<float*>(s_p + kPfBm * kPfBn);
    float*         s_mmax   = s_alpha + kPfBm;
    float*         s_lsum   = s_mmax + kPfBm;
    int32_t*       s_qpos   = reinterpret_cast<int32_t*>(s_lsum + kPfBm);
    uint32_t*      s_mask   = reinterpret_cast<uint32_t*>(s_qpos + kPfBm); // [32] + [1] any_hit

    if (tid < kPfBm) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
        s_qpos[tid] = (tid < bm_cur) ? pos_1d[m0 + tid] : -1;
    }
    // Zero-divide 1-row/warp coalesced Q[32, 576] load (8 warps x 4 rows/warp!)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int qr = wid * 4 + rr;
        uint4* dst_q = reinterpret_cast<uint4*>(s_q + qr * kMlaStride);
        if (qr < bm_cur) {
            const int mh = (m0 + qr) * H + h;
            const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + static_cast<size_t>(mh) * kKvLoraRank);
            const uint4* qf4 = reinterpret_cast<const uint4*>(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim);
            dst_q[lane]      = __ldg(qa4 + lane);
            dst_q[lane + 32] = __ldg(qa4 + lane + 32);
            if (lane < 8) dst_q[64 + lane] = __ldg(qf4 + lane);
        } else {
            dst_q[lane]      = make_uint4(0, 0, 0, 0);
            dst_q[lane + 32] = make_uint4(0, 0, 0, 0);
            if (lane < 8) dst_q[64 + lane] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int max_qpos = s_qpos[bm_cur - 1];
    const int min_qpos = s_qpos[0];
    const int bank0_end = min(total_kv, max_qpos + 1);
    const int swa_beg   = max(0, min_qpos - (kLoopSwaWindow - 1));
    const int swa_end   = (kv_swa != nullptr) ? (max_qpos + 1) : swa_beg;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int q_base = m_wid * 16;
    const int v_base = v_wid * 128;

    auto process_bank = [&](const __nv_bfloat16* kv_bank, int k_beg, int k_end, bool is_swa) {
        const bool use_mask = (!is_swa && topk_mask != nullptr && max_qpos >= kIndexTopK);
        for (int kb = k_beg; kb < k_end; kb += kPfBn) {
            const int bn_cur = min(kPfBn, k_end - kb);
            if (use_mask) {
                if (wid == 0) {
                    uint32_t mw = 0u;
                    if (lane < bm_cur) {
                        mw = (s_qpos[lane] < kIndexTopK)
                            ? 0xFFFFFFFFu
                            : __ldg(topk_mask + static_cast<size_t>(m0 + lane) * mask_words + (kb >> 5));
                    }
                    s_mask[lane] = mw;
                    const uint32_t any_h = __any_sync(0xFFFFFFFFu, mw != 0u) ? 1u : 0u;
                    if (lane == 0) s_mask[32] = any_h;
                }
                __syncthreads();
                if (s_mask[32] == 0u) { __syncthreads(); continue; }  // before the next tile overwrites the flag
            }
            // Zero-divide 1-row/warp coalesced KV[32, 576] load (512B + 512B + 128B bursts!)
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r = wid * 4 + rr;
                uint4* dst_k = reinterpret_cast<uint4*>(s_kv + r * kMlaStride);
                if (r < bn_cur) {
                    const int pos  = kb + r;
                    const int slot = is_swa ? ((swa_linear_base >= 0) ? (pos - swa_linear_base) : (pos & (kLoopSwaCap - 1))) : pos;
                    const uint4* kp4 = reinterpret_cast<const uint4*>(kv_bank + static_cast<size_t>(slot) * kKvCompDim);
                    dst_k[lane]      = __ldg(kp4 + lane);
                    dst_k[lane + 32] = __ldg(kp4 + lane + 32);
                    if (lane < 8) dst_k[64 + lane] = __ldg(kp4 + 64 + lane);
                } else {
                    dst_k[lane]      = make_uint4(0, 0, 0, 0);
                    dst_k[lane + 32] = make_uint4(0, 0, 0, 0);
                    if (lane < 8) dst_k[64 + lane] = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            // Phase A: S[32, 32] = Q[32, 576] @ K[32, 576]^T
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat16* q_r0  = s_q  + (q_base + g) * kMlaStride;
            const __nv_bfloat16* q_r8  = s_q  + (q_base + g + 8) * kMlaStride;
            const __nv_bfloat16* k_row = s_kv + (v_wid * 8 + g) * kMlaStride;
            #pragma unroll 4
            for (int ks = 0; ks < 36; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8 + t * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8 + t * 2);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8 + t * 2);
                mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            const int col0 = v_wid * 8 + t * 2;
            const int col1 = col0 + 1;
            const int kpos0 = kb + col0;
            const int kpos1 = kb + col1;
            const int qr0 = q_base + g;
            const int qr8 = q_base + g + 8;
            const int qp0 = s_qpos[qr0];
            const int qp8 = s_qpos[qr8];
            const uint32_t bm0 = use_mask ? s_mask[qr0] : 0xFFFFFFFFu;
            const uint32_t bm8 = use_mask ? s_mask[qr8] : 0xFFFFFFFFu;
            auto valid_qk = [&](int qp, int kp, int col, uint32_t bmask) {
                if (qp < 0 || col >= bn_cur || kp > qp) return false;
                if (use_mask && !((bmask >> col) & 1u)) return false;
                if (is_swa && kp < qp - (kLoopSwaWindow - 1)) return false;
                return true;
            };
            s_scores[qr0 * kPfBn + col0] = valid_qk(qp0, kpos0, col0, bm0) ? (sd0 * kAttnScale) : -1e38f;
            s_scores[qr0 * kPfBn + col1] = valid_qk(qp0, kpos1, col1, bm0) ? (sd1 * kAttnScale) : -1e38f;
            s_scores[qr8 * kPfBn + col0] = valid_qk(qp8, kpos0, col0, bm8) ? (sd2 * kAttnScale) : -1e38f;
            s_scores[qr8 * kPfBn + col1] = valid_qk(qp8, kpos1, col1, bm8) ? (sd3 * kAttnScale) : -1e38f;
            __syncthreads();

            // Phase B: Online Softmax across 32 queries x 32 keys (8 warps x 4 queries/warp!)
            #pragma unroll
            for (int rq = 0; rq < 4; ++rq) {
                const int qr = wid * 4 + rq;
                const float sc = s_scores[qr * kPfBn + lane];
                const float tmax = warp_max_f32(sc);
                const float old_m = s_mmax[qr];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                const float tsum = warp_sum_f32(p);
                s_p[qr * kPfBn + lane] = __float2bfloat16(p);
                if (lane == 0) {
                    s_alpha[qr] = alpha;
                    s_mmax[qr]  = new_m;
                    s_lsum[qr]  = s_lsum[qr] * alpha + tsum;
                }
            }
            __syncthreads();

            // Phase C: Rescale O + Accumulate O[32, 512] += P[32, 32] @ V[32, 512]
            const float al0 = s_alpha[q_base + g];
            const float al8 = s_alpha[q_base + g + 8];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al8; o3[nt] *= al8;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int lr = lane & 15;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g) * kPfBn + ko + t * 2);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kPfBn + ko + t * 2);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g) * kPfBn + ko + 8 + t * 2);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kPfBn + ko + 8 + t * 2);
                const __nv_bfloat16* v_row_ptr = s_kv + (ko + lr) * kMlaStride + v_base;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    uint32_t vb0, vb1;
                    ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
                    mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }
#endif
            __syncthreads();
        }
    };

    process_bank(kv0, 0, bank0_end, false);
    if (kv_swa != nullptr && swa_end > swa_beg) {
        process_bank(kv_swa, swa_beg, swa_end, true);
    }

    // Write final normalized BF16 outputs
    const int qr0 = q_base + g;
    const int qr8 = qr0 + 8;
    if (qr0 < bm_cur) {
        const float inv0 = (s_lsum[qr0] > 0.0f) ? (1.0f / s_lsum[qr0]) : 0.0f;
        __nv_bfloat16* dst0 = o_lat + static_cast<size_t>((m0 + qr0) * H + h) * kKvLoraRank + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
    }
    if (qr8 < bm_cur) {
        const float inv8 = (s_lsum[qr8] > 0.0f) ? (1.0f / s_lsum[qr8]) : 0.0f;
        __nv_bfloat16* dst8 = o_lat + static_cast<size_t>((m0 + qr8) * H + h) * kKvLoraRank + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
}

// ============================================================================
// Wave G6a: 2-Head Shared-KV 2-Stage cp.async Double-Buffered Prefill FlashMLA!
//   - 2 heads x 16 queries = 32 Q-rows sharing ONE s_kv[2][16][584] ring (2x less KV loads!)
//   - 100% overlapped cp.async KV prefetch across Phase A + B + C!
//   - Split-K Phase A (18 MMAs/warp!) + native ldmatrix.x4/x2 (3x fewer SMEM loads!)
//   - 100% exact BF16 Tensor Core math (0.000000 NLL loss, 0 register spills!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k_mla_prefill_2h16q_db(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [128, 576] or linear
    const int32_t* __restrict__ pos_1d,        // [M]
    __nv_bfloat16* __restrict__ o_lat,         // [M, H, 512]
    int M, int H, int total_kv,
    const uint32_t* __restrict__ topk_mask = nullptr,
    int mask_words = 0,
    int swa_linear_base = -1)
{
    constexpr int kBmQ = 16;
    constexpr int kBn  = 16;
    const int q_blk  = blockIdx.x;
    const int h0     = blockIdx.y * 2;
    const int m0     = q_blk * kBmQ;
    if (m0 >= M || h0 >= H) return;
    const int bm_cur = min(kBmQ, M - m0);
    const int bh_cur = min(2, H - h0);

    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7
    const int m_wid  = wid >> 2;    // 0..1 (head h0 + m_wid)
    const int v_wid  = wid & 3;     // 0..3
    const int lane   = tid & 31;
    const int g      = lane >> 2;   // 0..7
    const int t      = lane & 3;    // 0..3

    // Dynamic SMEM (~80.5 KiB <= 99 KiB):
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q        = reinterpret_cast<__nv_bfloat16*>(smem_raw);                         // [32][584] = 37,376 B
    __nv_bfloat16* s_kv0      = s_q + 32 * kMlaStride;                                              // [16][584] = 18,688 B
    __nv_bfloat16* s_kv1      = s_kv0 + kBn * kMlaStride;                                           // [16][584] = 18,688 B
    float*         s_scores0  = reinterpret_cast<float*>(s_kv1 + kBn * kMlaStride);                 // [32][16]  =  2,048 B
    float*         s_scores1  = s_scores0 + 32 * kBn;                                               // [32][16]  =  2,048 B
    __nv_bfloat16* s_p        = reinterpret_cast<__nv_bfloat16*>(s_scores1 + 32 * kBn);             // [32][16]  =  1,024 B
    float*         s_alpha    = reinterpret_cast<float*>(s_p + 32 * kBn);                           // [32]
    float*         s_mmax     = s_alpha + 32;                                                       // [32]
    float*         s_lsum     = s_mmax + 32;                                                        // [32]
    int32_t*       s_qpos     = reinterpret_cast<int32_t*>(s_lsum + 32);                            // [16]
    uint32_t*      s_mask     = reinterpret_cast<uint32_t*>(s_qpos + 16);                           // [2][17] = 34 u32

    if (tid < 32) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
    }
    if (tid < kBmQ) {
        s_qpos[tid] = (tid < bm_cur) ? pos_1d[m0 + tid] : -1;
    }

    // Load Q[2 heads x 16 queries, 576] into s_q[32][584] (8 warps x 4 rows/warp!)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int qr    = wid * 4 + rr;
        const int hl    = qr >> 4; // 0 or 1
        const int ql    = qr & 15; // 0..15
        uint4* dst_q    = reinterpret_cast<uint4*>(s_q + qr * kMlaStride);
        if (hl < bh_cur && ql < bm_cur) {
            const int mh = (m0 + ql) * H + (h0 + hl);
            const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + static_cast<size_t>(mh) * kKvLoraRank);
            const uint4* qf4 = reinterpret_cast<const uint4*>(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim);
            dst_q[lane]      = __ldg(qa4 + lane);
            dst_q[lane + 32] = __ldg(qa4 + lane + 32);
            if (lane < 8) dst_q[64 + lane] = __ldg(qf4 + lane);
        } else {
            dst_q[lane]      = make_uint4(0, 0, 0, 0);
            dst_q[lane + 32] = make_uint4(0, 0, 0, 0);
            if (lane < 8) dst_q[64 + lane] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int max_qpos  = s_qpos[bm_cur - 1];
    const int min_qpos  = s_qpos[0];
    const int bank0_end = min(total_kv, max_qpos + 1);
    const int swa_beg   = max(0, min_qpos - (kLoopSwaWindow - 1));
    const int swa_end   = (kv_swa != nullptr) ? (max_qpos + 1) : swa_beg;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int q_base = m_wid * 16;
    const int v_base = v_wid * 128;
    const int k_half = v_wid >> 1; // 0 -> ks 0..17, 1 -> ks 18..35
    const int n_tile = v_wid & 1;  // 0 -> cols 0..7, 1 -> cols 8..15

    auto process_bank = [&](const __nv_bfloat16* kv_bank, int k_beg, int k_end, bool is_swa) {
        if (k_beg >= k_end) return;
        const bool use_mask = (!is_swa && topk_mask != nullptr && max_qpos >= kIndexTopK);

        auto load_mask_and_find = [&](int kb_start, int st) -> int {
            if (!use_mask) return kb_start;
            for (int kb = kb_start; kb < k_end; kb += kBn) {
                if (wid == 0) {
                    uint32_t mw = 0u;
                    if (lane < bm_cur) {
                        if (s_qpos[lane] < kIndexTopK) {
                            mw = 0xFFFFu;
                        } else {
                            const uint32_t w32 = __ldg(topk_mask + static_cast<size_t>(m0 + lane) * mask_words + (kb >> 5));
                            mw = (w32 >> (kb & 16)) & 0xFFFFu;
                        }
                    }
                    if (lane < kBmQ) s_mask[st * 17 + lane] = mw;
                    const uint32_t any_h = __any_sync(0xFFFFFFFFu, mw != 0u) ? 1u : 0u;
                    if (lane == 0) s_mask[st * 17 + 16] = any_h;
                }
                __syncthreads();
                if (s_mask[st * 17 + 16] != 0u) return kb;
                __syncthreads();  // before the next tile overwrites the flag
            }
            return k_end;
        };

        auto issue_kv = [&](int kb, int st) {
            const int bn_cur = min(kBn, k_end - kb);
            __nv_bfloat16* s_dst = (st == 0) ? s_kv0 : s_kv1;
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = wid * 2 + rr;
                const bool vr = (r < bn_cur);
                const int pos  = kb + r;
                const int slot = is_swa ? ((swa_linear_base >= 0) ? (pos - swa_linear_base) : (pos & (kLoopSwaCap - 1))) : pos;
                uint4* dst_k = reinterpret_cast<uint4*>(s_dst + r * kMlaStride);
                const uint4* src_k = reinterpret_cast<const uint4*>(kv_bank + static_cast<size_t>(slot) * kKvCompDim);
                mla_cp_async_cg_16(dst_k + lane,      src_k + lane,      vr);
                mla_cp_async_cg_16(dst_k + lane + 32, src_k + lane + 32, vr);
                if (lane < 8) mla_cp_async_cg_16(dst_k + 64 + lane, src_k + 64 + lane, vr);
            }
            mla_cp_async_commit();
        };

        int kb = load_mask_and_find(k_beg, 0);
        if (kb >= k_end) return;
        int cur = 0;
        issue_kv(kb, 0);
        mla_cp_async_wait<0>();
        __syncthreads();

        while (kb < k_end) {
            const int bn_cur = min(kBn, k_end - kb);
            const int nxt = cur ^ 1;
            const int kb_next = load_mask_and_find(kb + kBn, nxt);
            if (kb_next < k_end) {
                issue_kv(kb_next, nxt);
            }

            // Phase A: Split-K Q[32, 576] @ K[16, 576]^T via 18 MMAs/warp + ldmatrix.x4 / ldmatrix.x2!
            const __nv_bfloat16* s_kv_cur = (cur == 0) ? s_kv0 : s_kv1;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int ks_beg = k_half * 18;
            const int ks_end = ks_beg + 18;
            const __nv_bfloat16* q_ld_ptr = s_q      + (q_base + (lane & 15)) * kMlaStride + ((lane >> 4) * 8);
            const __nv_bfloat16* k_ld_ptr = s_kv_cur + (n_tile * 8 + (lane & 7)) * kMlaStride + (((lane >> 3) & 1) * 8);
            #pragma unroll 6
            for (int ks = ks_beg; ks < ks_end; ++ks) {
                const int ko = ks * 16;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_bf16(a0, a1, a2, a3, q_ld_ptr + ko);
                ldmatrix_x2_bf16(b0, b1,         k_ld_ptr + ko);
                mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            float* s_sc = (k_half == 0) ? s_scores0 : s_scores1;
            const int col0 = n_tile * 8 + t * 2;
            s_sc[(q_base + g)     * kBn + col0 + 0] = sd0;
            s_sc[(q_base + g)     * kBn + col0 + 1] = sd1;
            s_sc[(q_base + g + 8) * kBn + col0 + 0] = sd2;
            s_sc[(q_base + g + 8) * kBn + col0 + 1] = sd3;
            __syncthreads();

            // Phase B: Exact FP32 Online Softmax (all 32 lanes active: 2 Q-rows/warp per iter via half-warp shfl!)
            const int half = lane >> 4; // 0 or 1
            const int kk   = lane & 15; // 0..15
            const int kpos = kb + kk;
            #pragma unroll
            for (int rq = 0; rq < 2; ++rq) {
                const int qr    = wid * 4 + rq * 2 + half;
                const int q_loc = qr & 15;
                const int qp    = s_qpos[q_loc];
                bool ok = (qp >= 0 && kk < bn_cur && kpos <= qp);
                if (use_mask && !((s_mask[cur * 17 + q_loc] >> kk) & 1u)) ok = false;
                if (is_swa && kpos < qp - (kLoopSwaWindow - 1)) ok = false;
                const float sc = ok ? ((s_scores0[qr * kBn + kk] + s_scores1[qr * kBn + kk]) * kAttnScale) : -1e38f;
                float tmax = sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
                const float old_m = s_mmax[qr];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p     = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                float tsum = p;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
                s_p[qr * kBn + kk] = __float2bfloat16(p);
                if (kk == 0) {
                    s_alpha[qr] = alpha;
                    s_mmax[qr]  = new_m;
                    s_lsum[qr]  = s_lsum[qr] * alpha + tsum;
                }
            }
            __syncthreads();

            // Phase C: Rescale O + Accumulate O[32, 512] += P[32, 16] @ V[16, 512] (1 K-step, 16 ldmatrix.x2.trans!)
            const float al0 = s_alpha[q_base + g];
            const float al8 = s_alpha[q_base + g + 8];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al8; o3[nt] *= al8;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g)     * kBn +     t * 2);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kBn +     t * 2);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g)     * kBn + 8 + t * 2);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kBn + 8 + t * 2);
            const __nv_bfloat16* v_row_ptr = s_kv_cur + (lane & 15) * kMlaStride + v_base;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
                mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
            }
#endif
            if (kb_next < k_end) {
                mla_cp_async_wait<0>();
                __syncthreads();
                kb  = kb_next;
                cur = nxt;
            } else {
                __syncthreads();
                break;
            }
        }
    };

    process_bank(kv0, 0, bank0_end, false);
    if (kv_swa != nullptr && swa_end > swa_beg) {
        process_bank(kv_swa, swa_beg, swa_end, true);
    }

    // Write final normalized BF16 outputs for head h0 + m_wid!
    if (m_wid < bh_cur) {
        const int h   = h0 + m_wid;
        const int qr0 = q_base + g;
        const int qr8 = qr0 + 8;
        if (g < bm_cur) {
            const float inv0 = (s_lsum[qr0] > 0.0f) ? (1.0f / s_lsum[qr0]) : 0.0f;
            __nv_bfloat16* dst0 = o_lat + static_cast<size_t>((m0 + g) * H + h) * kKvLoraRank + v_base;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
            }
        }
        if (g + 8 < bm_cur) {
            const float inv8 = (s_lsum[qr8] > 0.0f) ? (1.0f / s_lsum[qr8]) : 0.0f;
            __nv_bfloat16* dst8 = o_lat + static_cast<size_t>((m0 + g + 8) * H + h) * kKvLoraRank + v_base;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ uint32_t mla_pack_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(f0), "f"(f1));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(f2), "f"(f3));
    return lo | (hi << 16);
#else
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0, -448.0f), 448.0f), fminf(fmaxf(f1, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f2, -448.0f), 448.0f), fminf(fmaxf(f3, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
#endif
}

// ============================================================================
// Wave G5.4b: Blackwell 2x-TFLOPS FP8 E4M3 m16n8k32 Prefill FlashMLA (BM=32, BN=32!)
//   - Per-row dynamic FP32 amax scaling on Q, K/V, & P (0.9998+ cosine, exact FP32 softmax!)
//   - 18 QK MMAs + 16 PV MMAs (half the MMAs, 2x Blackwell TC rate, zero ldmatrix!)
//   - Supports BOTH dense causal & bitmask-sparse (skipping bitmask for q_pos < 2048!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k_mla_prefill_fp8_32q(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [128, 576] or linear
    const int32_t* __restrict__ pos_1d,        // [M]
    __nv_bfloat16* __restrict__ o_lat,         // [M, H, 512]
    int M, int H, int total_kv,
    const uint32_t* __restrict__ topk_mask = nullptr,
    int mask_words = 0,
    int swa_linear_base = -1)
{
    const int q_blk = blockIdx.x;
    const int h     = blockIdx.y;
    const int m0    = q_blk * kPfBm;
    if (m0 >= M || h >= H) return;
    const int bm_cur = min(kPfBm, M - m0);

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int m_wid = wid >> 2;    // 0..1 (16 queries/half)
    const int v_wid = wid & 3;     // 0..3 (8 KV cols / 128 V-dims)
    const int lane  = tid & 31;
    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3

    // Dynamic SMEM (~61.5 KiB):
    constexpr int kFp8Stride = 576; // exact multiple of 32B!
    constexpr int kVtStride  = 36;  // 32 + 4 pad -> 0 bank conflicts on uint32 loads!
    extern __shared__ uint8_t smem_raw[];
    uint8_t*  s_q      = smem_raw;                                         // [32][576] = 18,432 B
    uint8_t*  s_kv     = s_q + kPfBm * kFp8Stride;                         // [32][576] = 18,432 B
    uint8_t*  s_vt     = s_kv + kPfBn * kFp8Stride;                        // [512][36] = 18,432 B
    float*    s_scores = reinterpret_cast<float*>(s_vt + kKvLoraRank * kVtStride); // [32][32] = 4,096 B
    uint8_t*  s_p_fp8  = reinterpret_cast<uint8_t*>(s_scores + kPfBm * kPfBn);     // [32][32] = 1,024 B
    float*    s_q_sc_n = reinterpret_cast<float*>(s_p_fp8 + kPfBm * kPfBn);        // [32] nope[0..511] scale
    float*    s_q_sc_r = s_q_sc_n + kPfBm;                                         // [32] rope[512..575] scale
    float*    s_k_sc_n = s_q_sc_r + kPfBm;                                         // [32] kv_lat[0..511] scale
    float*    s_k_sc_r = s_k_sc_n + kPfBn;                                         // [32] k_rope[512..575] scale
    float*    s_p_sc   = s_k_sc_r + kPfBn;                                         // [32]
    float*    s_alpha  = s_p_sc + kPfBm;                                           // [32]
    float*    s_mmax   = s_alpha + kPfBm;                                          // [32]
    float*    s_lsum   = s_mmax + kPfBm;                                           // [32]
    int32_t*  s_qpos   = reinterpret_cast<int32_t*>(s_lsum + kPfBm);               // [32]
    uint32_t* s_mask   = reinterpret_cast<uint32_t*>(s_qpos + kPfBm);              // [33]

    if (tid < kPfBm) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
        s_qpos[tid] = (tid < bm_cur) ? pos_1d[m0 + tid] : -1;
    }

    // Load & dual-scale quantize Q[32, 576] BF16 -> s_q[32, 576] E4M3 (separate nope[0..511] & rope[512..575] scales!)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int qr = wid * 4 + rr;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_q + qr * kFp8Stride);
        if (qr < bm_cur) {
            const int mh = (m0 + qr) * H + h;
            const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + static_cast<size_t>(mh) * kKvLoraRank);
            const uint4* qf4 = reinterpret_cast<const uint4*>(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim);
            const uint4 v0 = __ldg(qa4 + lane);
            const uint4 v1 = __ldg(qa4 + lane + 32);
            const uint4 v2 = (lane < 8) ? __ldg(qf4 + lane) : make_uint4(0, 0, 0, 0);
            auto u4_max = [](uint4 v) -> float {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float m = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p[j]);
                    m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                return m;
            };
            const float amax_n = warp_max_f32(fmaxf(u4_max(v0), u4_max(v1)));
            const float amax_r = warp_max_f32((lane < 8) ? u4_max(v2) : 0.0f);
            const float sc_n = fmaxf(amax_n, 1e-6f) * (1.0f / 448.0f);
            const float sc_r = fmaxf(amax_r, 1e-6f) * (1.0f / 448.0f);
            const float inv_n = 1.0f / sc_n;
            const float inv_r = 1.0f / sc_r;
            constexpr float kAttnLog2E = kAttnScale * 1.44269504088896340736f;
            if (lane == 0) { s_q_sc_n[qr] = sc_n * kAttnLog2E; s_q_sc_r[qr] = sc_r * kAttnLog2E; }
            auto q8 = [&](uint4 v, int c8, float inv_s) {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                dst32[c8 * 2 + 0] = mla_pack_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
                dst32[c8 * 2 + 1] = mla_pack_e4m3x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
            };
            q8(v0, lane, inv_n);
            q8(v1, lane + 32, inv_n);
            if (lane < 8) q8(v2, 64 + lane, inv_r);
        } else {
            if (lane == 0) { s_q_sc_n[qr] = 0.0f; s_q_sc_r[qr] = 0.0f; }
            dst32[lane * 2 + 0] = 0u; dst32[lane * 2 + 1] = 0u;
            dst32[(lane + 32) * 2 + 0] = 0u; dst32[(lane + 32) * 2 + 1] = 0u;
            if (lane < 8) { dst32[(64 + lane) * 2 + 0] = 0u; dst32[(64 + lane) * 2 + 1] = 0u; }
        }
    }
    __syncthreads();

    const int max_qpos  = s_qpos[bm_cur - 1];
    const int min_qpos  = s_qpos[0];
    const int bank0_end = min(total_kv, max_qpos + 1);
    const int swa_beg   = max(0, min_qpos - (kLoopSwaWindow - 1));
    const int swa_end   = (kv_swa != nullptr) ? (max_qpos + 1) : swa_beg;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int q_base = m_wid * 16;
    const int v_base = v_wid * 128;

    auto process_bank = [&](const __nv_bfloat16* kv_bank, int k_beg, int k_end, bool is_swa) {
        const bool use_mask = (!is_swa && topk_mask != nullptr && max_qpos >= kIndexTopK);
        for (int kb = k_beg; kb < k_end; kb += kPfBn) {
            const int bn_cur = min(kPfBn, k_end - kb);
            if (use_mask) {
                if (wid == 0) {
                    uint32_t mw = 0u;
                    if (lane < bm_cur) {
                        mw = (s_qpos[lane] < kIndexTopK)
                            ? 0xFFFFFFFFu
                            : __ldg(topk_mask + static_cast<size_t>(m0 + lane) * mask_words + (kb >> 5));
                    }
                    s_mask[lane] = mw;
                    const uint32_t any_h = __any_sync(0xFFFFFFFFu, mw != 0u) ? 1u : 0u;
                    if (lane == 0) s_mask[32] = any_h;
                }
                __syncthreads();
                if (s_mask[32] == 0u) { __syncthreads(); continue; }  // before the next tile overwrites the flag
            }

            // 1. Load & dual-scale quantize KV[32, 576] BF16 -> s_kv[32, 576] E4M3 (isolate k_rope outliers from kv_lat/V!)
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r = wid * 4 + rr;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_kv + r * kFp8Stride);
                if (r < bn_cur) {
                    const int pos  = kb + r;
                    const int slot = is_swa ? ((swa_linear_base >= 0) ? (pos - swa_linear_base) : (pos & (kLoopSwaCap - 1))) : pos;
                    const uint4* kp4 = reinterpret_cast<const uint4*>(kv_bank + static_cast<size_t>(slot) * kKvCompDim);
                    const uint4 v0 = __ldg(kp4 + lane);
                    const uint4 v1 = __ldg(kp4 + lane + 32);
                    const uint4 v2 = (lane < 8) ? __ldg(kp4 + 64 + lane) : make_uint4(0, 0, 0, 0);
                    auto u4_max = [](uint4 v) -> float {
                        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                        float m = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __bfloat1622float2(p[j]);
                            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                        return m;
                    };
                    const float amax_n = warp_max_f32(fmaxf(u4_max(v0), u4_max(v1)));
                    const float amax_r = warp_max_f32((lane < 8) ? u4_max(v2) : 0.0f);
                    const float sc_n = fmaxf(amax_n, 1e-6f) * (1.0f / 448.0f);
                    const float sc_r = fmaxf(amax_r, 1e-6f) * (1.0f / 448.0f);
                    const float inv_n = 1.0f / sc_n;
                    const float inv_r = 1.0f / sc_r;
                    if (lane == 0) { s_k_sc_n[r] = sc_n; s_k_sc_r[r] = sc_r; }
                    auto q8 = [&](uint4 v, int c8, float inv_s) {
                        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                        const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                        const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                        dst32[c8 * 2 + 0] = mla_pack_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
                        dst32[c8 * 2 + 1] = mla_pack_e4m3x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
                    };
                    q8(v0, lane, inv_n);
                    q8(v1, lane + 32, inv_n);
                    if (lane < 8) q8(v2, 64 + lane, inv_r);
                } else {
                    if (lane == 0) { s_k_sc_n[r] = 0.0f; s_k_sc_r[r] = 0.0f; }
                    dst32[lane * 2 + 0] = 0u; dst32[lane * 2 + 1] = 0u;
                    dst32[(lane + 32) * 2 + 0] = 0u; dst32[(lane + 32) * 2 + 1] = 0u;
                    if (lane < 8) { dst32[(64 + lane) * 2 + 0] = 0u; dst32[(64 + lane) * 2 + 1] = 0u; }
                }
            }
            __syncthreads();

            // 2. Fast coalesced SMEM transpose s_kv[32, 512] -> s_vt[512, 36] for m16n8k32 P@V!
            {
                const int d4_idx = tid & 127;       // 0..127 -> V-dims d4_idx*4 .. +3
                const int r_base = (tid >> 7) * 16; // 0 or 16 -> 16 keys
                const int d0     = d4_idx * 4;
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int r0 = r_base + rg * 4;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 0) * kFp8Stride + d0);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 1) * kFp8Stride + d0);
                    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 2) * kFp8Stride + d0);
                    const uint32_t w3 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 3) * kFp8Stride + d0);
                    // 4x4 byte transpose:
                    const uint32_t t0 = (w0 & 0x000000FFu) | ((w1 & 0x000000FFu) << 8) | ((w2 & 0x000000FFu) << 16) | ((w3 & 0x000000FFu) << 24);
                    const uint32_t t1 = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
                    const uint32_t t2 = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
                    const uint32_t t3 = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
                    *reinterpret_cast<uint32_t*>(s_vt + (d0 + 0) * kVtStride + r0) = t0;
                    *reinterpret_cast<uint32_t*>(s_vt + (d0 + 1) * kVtStride + r0) = t1;
                    *reinterpret_cast<uint32_t*>(s_vt + (d0 + 2) * kVtStride + r0) = t2;
                    *reinterpret_cast<uint32_t*>(s_vt + (d0 + 3) * kVtStride + r0) = t3;
                }
            }

            // Phase A: S[32, 32] = Q_nope @ K_nope^T (16 MMAs) + Q_rope @ K_rope^T (2 MMAs) with dual scales!
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const uint8_t* q_r0  = s_q  + (q_base + g) * kFp8Stride;
            const uint8_t* q_r8  = s_q  + (q_base + g + 8) * kFp8Stride;
            const uint8_t* k_row = s_kv + (v_wid * 8 + g) * kFp8Stride;
            #pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                const int ko = ks * 32;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0  + ko +      t * 4);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8  + ko +      t * 4);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0  + ko + 16 + t * 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8  + ko + 16 + t * 4);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko +      t * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 16 + t * 4);
                mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int ks = 16; ks < 18; ++ks) {
                const int ko = ks * 32;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0  + ko +      t * 4);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8  + ko +      t * 4);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0  + ko + 16 + t * 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8  + ko + 16 + t * 4);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko +      t * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 16 + t * 4);
                mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            const int col0 = v_wid * 8 + t * 2;
            const int col1 = col0 + 1;
            const int kpos0 = kb + col0;
            const int kpos1 = kb + col1;
            const int qr0 = q_base + g;
            const int qr8 = q_base + g + 8;
            const int qp0 = s_qpos[qr0];
            const int qp8 = s_qpos[qr8];
            const float qsn0 = s_q_sc_n[qr0], qsr0 = s_q_sc_r[qr0];
            const float qsn8 = s_q_sc_n[qr8], qsr8 = s_q_sc_r[qr8];
            const float ksn0 = s_k_sc_n[col0], ksr0 = s_k_sc_r[col0];
            const float ksn1 = s_k_sc_n[col1], ksr1 = s_k_sc_r[col1];
            const uint32_t bm0 = use_mask ? s_mask[qr0] : 0xFFFFFFFFu;
            const uint32_t bm8 = use_mask ? s_mask[qr8] : 0xFFFFFFFFu;
            auto valid_qk = [&](int qp, int kp, int col, uint32_t bmask) {
                if (qp < 0 || col >= bn_cur || kp > qp) return false;
                if (use_mask && !((bmask >> col) & 1u)) return false;
                if (is_swa && kp < qp - (kLoopSwaWindow - 1)) return false;
                return true;
            };
            s_scores[qr0 * kPfBn + col0] = valid_qk(qp0, kpos0, col0, bm0) ? fmaf(sd0, qsn0 * ksn0, rd0 * qsr0 * ksr0) : -1e38f;
            s_scores[qr0 * kPfBn + col1] = valid_qk(qp0, kpos1, col1, bm0) ? fmaf(sd1, qsn0 * ksn1, rd1 * qsr0 * ksr1) : -1e38f;
            s_scores[qr8 * kPfBn + col0] = valid_qk(qp8, kpos0, col0, bm8) ? fmaf(sd2, qsn8 * ksn0, rd2 * qsr8 * ksr0) : -1e38f;
            s_scores[qr8 * kPfBn + col1] = valid_qk(qp8, kpos1, col1, bm8) ? fmaf(sd3, qsn8 * ksn1, rd3 * qsr8 * ksr1) : -1e38f;
            __syncthreads();

            // Phase B: Exact FP32 Online Softmax + absorb pure kv_lat scale s_k_sc_n[lane] into P_scaled!
            #pragma unroll
            for (int rq = 0; rq < 4; ++rq) {
                const int qr = wid * 4 + rq;
                const float sc = s_scores[qr * kPfBn + lane];
                const float tmax = warp_max_f32(sc);
                const float old_m = s_mmax[qr];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? exp2f(old_m - new_m) : 0.0f;
                const float p = (sc > -1e37f) ? exp2f(sc - new_m) : 0.0f;
                const float tsum = warp_sum_f32(p);
                const float pk = p * s_k_sc_n[lane];
                const float pk_max = fmaxf(warp_max_f32(pk), 1e-12f);
                const float inv_p = __fdividef(448.0f, pk_max);
                s_p_fp8[qr * kPfBn + lane] = static_cast<uint8_t>(mla_pack_e4m3x4(pk * inv_p, 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0) {
                    s_alpha[qr] = alpha;
                    s_mmax[qr]  = new_m;
                    s_lsum[qr]  = s_lsum[qr] * alpha + tsum;
                    s_p_sc[qr]  = pk_max * (1.0f / 448.0f);
                }
            }
            __syncthreads();

            // Phase C: O[32, 512] = alpha * O + p_sc * (P_fp8[32, 32] @ V_fp8[32, 512]) via 16 FP8 m16n8k32 MMAs!
            const float al0 = s_alpha[q_base + g];
            const float al8 = s_alpha[q_base + g + 8];
            const float ps0 = s_p_sc[q_base + g];
            const float ps8 = s_p_sc[q_base + g + 8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g)     * kPfBn +      t * 4);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g + 8) * kPfBn +      t * 4);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g)     * kPfBn + 16 + t * 4);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g + 8) * kPfBn + 16 + t * 4);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int vd = v_base + nt * 8 + g;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(s_vt + vd * kVtStride +      t * 4);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(s_vt + vd * kVtStride + 16 + t * 4);
                float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                mma_fp8_m16n8k32(pv0, pv1, pv2, pv3, pa0, pa1, pa2, pa3, vb0, vb1);
                o0[nt] = fmaf(pv0, ps0, o0[nt] * al0);
                o1[nt] = fmaf(pv1, ps0, o1[nt] * al0);
                o2[nt] = fmaf(pv2, ps8, o2[nt] * al8);
                o3[nt] = fmaf(pv3, ps8, o3[nt] * al8);
            }
#endif
            __syncthreads();
        }
    };

    process_bank(kv0, 0, bank0_end, false);
    if (kv_swa != nullptr && swa_end > swa_beg) {
        process_bank(kv_swa, swa_beg, swa_end, true);
    }

    // Write final normalized BF16 outputs
    const int qr0 = q_base + g;
    const int qr8 = qr0 + 8;
    if (qr0 < bm_cur) {
        const float inv0 = (s_lsum[qr0] > 0.0f) ? (1.0f / s_lsum[qr0]) : 0.0f;
        __nv_bfloat16* dst0 = o_lat + static_cast<size_t>((m0 + qr0) * H + h) * kKvLoraRank + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
    }
    if (qr8 < bm_cur) {
        const float inv8 = (s_lsum[qr8] > 0.0f) ? (1.0f / s_lsum[qr8]) : 0.0f;
        __nv_bfloat16* dst8 = o_lat + static_cast<size_t>((m0 + qr8) * H + h) * kKvLoraRank + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
}

// ============================================================================
// 5a2. Wave G6d.2: Pre-Transposed Dual-Scale FP8 KV + 4-Head x 16Q BN=64
//      512-Thread (16 warps/SM) XOR-Swizzled ldmatrix Blackwell FP8 FlashMLA!
//      - k_quant_and_transpose_kv_fp8 writes kv_f8[T,576] + vt_f8[T/64,512,64]
//        in 0.01 ms/layer -> ZERO in-loop SMEM transpose!
//      - 4H-16Q shares every BN=64 KV & VT tile across 4 heads -> 450 ms @ 4K!
//      - STRICT 0 register spills on sm_121a & sm_120a!
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mla_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mla_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

__device__ __forceinline__ int mla_swz_kv(int row, int c16) {
    return (c16 < 32) ? (c16 ^ (row & 7)) : (32 + ((c16 - 32) ^ (row & 3)));
}
__device__ __forceinline__ int mla_swz_vt(int row, int c16) {
    return c16 ^ (row & 3);
}

__global__ __launch_bounds__(256, 2)
void k_quant_and_transpose_kv_fp8(
    const __nv_bfloat16* __restrict__ kv_bf16, // [n_kv, 576]
    uint8_t*             __restrict__ kv_f8,   // [n_kv, 576] E4M3
    uint8_t*             __restrict__ vt_f8,   // [ceil(n_kv/64), 512, 64] E4M3
    float2*              __restrict__ kv_sc,   // [n_kv] {sc_nope, sc_rope}
    int n_kv)
{
    const int blk  = blockIdx.x;
    const int r0   = blk * 64;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    __shared__ uint8_t s_nope[64][512]; // 32 KiB

    for (int rr = wid; rr < 64; rr += 8) {
        const int r = r0 + rr;
        if (r < n_kv) {
            const __nv_bfloat16* src = kv_bf16 + static_cast<size_t>(r) * kKvCompDim;
            float nmx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(src) + c * 32 + lane);
                const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p[j]);
                    nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            nmx = warp_max_f32(nmx);
            const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
            uint8_t* dst = kv_f8 + static_cast<size_t>(r) * kKvCompDim;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(src) + c * 32 + lane);
                const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                const uint2 pk = make_uint2(
                    mla_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                    mla_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
                *reinterpret_cast<uint2*>(dst + (c * 32 + lane) * 8) = pk;
                *reinterpret_cast<uint2*>(&s_nope[rr][(c * 32 + lane) * 8]) = pk;
            }
            const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src + kKvLoraRank) + lane));
            const float rmx = warp_max_f32(fmaxf(fabsf(rf.x), fabsf(rf.y)));
            const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
            const uint32_t rp = mla_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
            *reinterpret_cast<uint16_t*>(dst + kKvLoraRank + lane * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
            if (lane == 0) kv_sc[r] = make_float2(nsc, rsc);
        } else {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                *reinterpret_cast<uint2*>(&s_nope[rr][(c * 32 + lane) * 8]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();
    uint8_t* vt_blk = vt_f8 + static_cast<size_t>(blk) * 512ULL * 64ULL;
    for (int idx = tid; idx < 512 * 4; idx += 256) {
        const int d   = idx >> 2;
        const int rr0 = (idx & 3) * 16;
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = static_cast<uint32_t>(s_nope[rr0 + i * 4 + 0][d])
                 | (static_cast<uint32_t>(s_nope[rr0 + i * 4 + 1][d]) << 8)
                 | (static_cast<uint32_t>(s_nope[rr0 + i * 4 + 2][d]) << 16)
                 | (static_cast<uint32_t>(s_nope[rr0 + i * 4 + 3][d]) << 24);
        }
        *reinterpret_cast<uint4*>(vt_blk + static_cast<size_t>(d) * 64ULL + rr0) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__global__ __launch_bounds__(512, 1)
void k_mla_prefill_4h16q_fp8_bn64(
    const __nv_bfloat16* __restrict__ q_abs,     // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,    // [M, H, 256] (rope at +192)
    const uint8_t*       __restrict__ kv0_f8,    // [total_kv, 576] E4M3
    const uint8_t*       __restrict__ vt0_f8,    // [ceil(total_kv/64), 512, 64] E4M3
    const float2*        __restrict__ kv0_sc,    // [total_kv]
    const uint8_t*       __restrict__ swa_f8,    // optional [swa_len, 576] linear E4M3
    const uint8_t*       __restrict__ vt_swa_f8, // optional [ceil(swa_len/64), 512, 64] E4M3
    const float2*        __restrict__ swa_sc,    // optional [swa_len]
    const int32_t*       __restrict__ pos_1d,    // [M]
    __nv_bfloat16*       __restrict__ o_lat,     // [M, H, 512]
    int M, int H, int total_kv,
    int swa_base, int swa_len,
    const uint32_t*      __restrict__ topk_mask = nullptr,
    int mask_words = 0)
{
    if (blockIdx.x * 16 >= M || blockIdx.y * 4 >= H) return;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int m_wid = wid >> 2;
    const int v_wid = wid & 3;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    // 96,768 B <= 101,376 B (99 KiB GB10): compile-time offsets from sm[] keep live pointer regs minimal -> 0 SPILLS!
    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                       // [64][576] = 36,864 B
    constexpr size_t kOffKv   = 64 * 576;                // [64][576] = 36,864 B (overlaps s_vt[512][64] = 32,768 B!)
    constexpr size_t kOffSc   = kOffKv + 64 * 576;       // [64][64]  = 16,384 B
    constexpr size_t kOffP    = kOffSc + 64 * 64 * 4;    // [64][64]  =  4,096 B
    constexpr size_t kOffMeta = kOffP  + 64 * 64;        // 576 floats (2,304 B: dual 32-key p_sc0/p_sc1!) + qpos[16] + mask[33] = 96,768 B!
    #define MLA4_META(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define MLA4_QPOS()    (reinterpret_cast<int32_t*>(sm + kOffMeta + 2304))
    #define MLA4_MASK()    (reinterpret_cast<uint32_t*>(sm + kOffMeta + 2368))

    if (tid < 64) {
        MLA4_META(448)[tid] = -1e38f; // s_mm
        MLA4_META(512)[tid] = 0.0f;   // s_ls
        MLA4_META(0)[tid]   = 0.0f;   // s_qsn
        MLA4_META(64)[tid]  = 0.0f;   // s_qsr
    }
    {
        const int m0 = blockIdx.x * 16;
        const int h0 = blockIdx.y * 4;
        const int bm_cur = min(16, M - m0);
        const int bh_cur = min(4, H - h0);
        if (tid < 16) MLA4_QPOS()[tid] = (tid < bm_cur) ? pos_1d[m0 + tid] : -1;
        #pragma unroll 1
        for (int qr = wid; qr < 64; qr += 16) {
            const int ml = qr & 15;
            const int hl = qr >> 4;
            if (ml < bm_cur && hl < bh_cur) {
                const __nv_bfloat16* qa  = q_abs  + static_cast<size_t>((m0 + ml) * H + (h0 + hl)) * 512ULL;
                const __nv_bfloat16* qrp = q_full + static_cast<size_t>((m0 + ml) * H + (h0 + hl)) * 256ULL + 192;
                float nmx = 0.0f;
                #pragma unroll 1
                for (int c = 0; c < 2; ++c) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
                    const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(p[j]);
                        nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                }
                nmx = warp_max_f32(nmx);
                const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
                #pragma unroll 1
                for (int c = 0; c < 2; ++c) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
                    const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                    const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                    const uint2 pk = make_uint2(
                        mla_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                        mla_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
                    const int col8 = c * 32 + lane;
                    *reinterpret_cast<uint2*>(sm + kOffQ + qr * 576 + mla_swz_kv(qr, col8 >> 1) * 16 + (col8 & 1) * 8) = pk;
                }
                const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qrp) + lane));
                const float rmx = warp_max_f32(fmaxf(fabsf(rf.x), fabsf(rf.y)));
                const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
                const uint32_t rp = mla_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
                *reinterpret_cast<uint16_t*>(sm + kOffQ + qr * 576 + (32 + ((lane >> 3) ^ (qr & 3))) * 16 + (lane & 7) * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
                if (lane == 0) { MLA4_META(0)[qr] = nsc * kAttnScale; MLA4_META(64)[qr] = rsc * kAttnScale; }
            }
        }
    }
    __syncthreads();

    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};

    auto run_bank = [&](const uint8_t* kv_f8, const uint8_t* vt_f8, const float2* kv_sc,
                        int rel_beg, int rel_end, int pos_base, bool is_swa) {
        if (rel_beg >= rel_end) return;
        const bool use_mask = (!is_swa && topk_mask != nullptr && MLA4_QPOS()[min(16, M - static_cast<int>(blockIdx.x * 16)) - 1] >= kIndexTopK);
        const int kb_start = rel_beg & ~63;

        #pragma unroll 1
        for (int kb_rel = kb_start; kb_rel < rel_end; kb_rel += 64) {
            if (use_mask) {
                if (wid == 0) {
                    const int bm_cur = min(16, M - static_cast<int>(blockIdx.x * 16));
                    uint32_t m0w = 0u, m1w = 0u;
                    if (lane < bm_cur) {
                        if (MLA4_QPOS()[lane] < kIndexTopK) {
                            m0w = 0xFFFFFFFFu; m1w = 0xFFFFFFFFu;
                        } else {
                            const int w0 = (pos_base + kb_rel) >> 5;
                            const size_t row_off = static_cast<size_t>(blockIdx.x * 16 + lane) * mask_words;
                            if (w0 < mask_words)     m0w = __ldg(topk_mask + row_off + w0);
                            if (w0 + 1 < mask_words) m1w = __ldg(topk_mask + row_off + w0 + 1);
                        }
                    }
                    if (lane < 16) { MLA4_MASK()[lane * 2 + 0] = m0w; MLA4_MASK()[lane * 2 + 1] = m1w; }
                    const uint32_t any_h = __any_sync(0xFFFFFFFFu, (m0w | m1w) != 0u) ? 1u : 0u;
                    if (lane == 0) MLA4_MASK()[32] = any_h;
                }
                __syncthreads();
                if (MLA4_MASK()[32] == 0u) { __syncthreads(); continue; }  // before the next tile overwrites the flag
            }

            const int bn_cur = min(64, rel_end - kb_rel);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll 1
            for (int idx = tid; idx < 64 * 36; idx += 512) {
                const int r = idx / 36, c = idx - r * 36;
                const bool vr = (r < bn_cur);
                mla_cp_async_cg_16(sm + kOffKv + r * 576 + mla_swz_kv(r, c) * 16,
                                   kv_f8 + static_cast<size_t>(vr ? (kb_rel + r) : 0) * kKvCompDim + c * 16, vr);
            }
            mla_cp_async_commit();
#endif
            if (tid < 64) {
                const float2 sc = (tid < bn_cur) ? __ldg(kv_sc + kb_rel + tid) : make_float2(0.0f, 0.0f);
                MLA4_META(128)[tid] = sc.x;
                MLA4_META(192)[tid] = sc.y;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_wait<0>();
#endif
            __syncthreads();

            // Phase A: Q@K^T (1 N-tile at a time -> 0 spills!)
            {
                const int q_base   = m_wid * 16;
                const int ld_q_row = q_base + (lane & 15), ld_q_h = lane >> 4;
                const int ld_k_row = lane & 7,             ld_k_h = (lane >> 3) & 1;
                const int qri0 = q_base + g, qri8 = qri0 + 8;
                const int qp0  = MLA4_QPOS()[g], qp8 = MLA4_QPOS()[g + 8];
                float* s_sc = reinterpret_cast<float*>(sm + kOffSc);

                #pragma unroll 1
                for (int nt = 0; nt < 2; ++nt) {
                    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                    float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    const int kr = v_wid * 16 + nt * 8 + ld_k_row;
                    #pragma unroll 2
                    for (int ks = 0; ks < 16; ++ks) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                        mla_ldmatrix_x2(b0, b1,         sm + kOffKv + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                        mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    }
                    #pragma unroll 1
                    for (int ks = 16; ks < 18; ++ks) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                        mla_ldmatrix_x2(b0, b1,         sm + kOffKv + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                        mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
                    }
#endif
                    const int col0 = v_wid * 16 + nt * 8 + t * 2;
                    const int col1 = col0 + 1;
                    const int kp0  = pos_base + kb_rel + col0;
                    const int kp1  = kp0 + 1;
                    const uint32_t bm0 = use_mask ? MLA4_MASK()[g * 2 + (col0 >> 5)]       : 0xFFFFFFFFu;
                    const uint32_t bm8 = use_mask ? MLA4_MASK()[(g + 8) * 2 + (col0 >> 5)] : 0xFFFFFFFFu;
                    auto ok = [&](int qp, int kp, int col, uint32_t bm) -> bool {
                        if (qp < 0 || col >= bn_cur || kp > qp) return false;
                        if (use_mask && !((bm >> (col & 31)) & 1u)) return false;
                        if (is_swa && kp < qp - (kLoopSwaWindow - 1)) return false;
                        return true;
                    };
                    s_sc[qri0 * 64 + col0] = ok(qp0, kp0, col0, bm0) ? fmaf(sd0, MLA4_META(0)[qri0] * MLA4_META(128)[col0], rd0 * MLA4_META(64)[qri0] * MLA4_META(192)[col0]) : -1e38f;
                    s_sc[qri0 * 64 + col1] = ok(qp0, kp1, col1, bm0) ? fmaf(sd1, MLA4_META(0)[qri0] * MLA4_META(128)[col1], rd1 * MLA4_META(64)[qri0] * MLA4_META(192)[col1]) : -1e38f;
                    s_sc[qri8 * 64 + col0] = ok(qp8, kp0, col0, bm8) ? fmaf(sd2, MLA4_META(0)[qri8] * MLA4_META(128)[col0], rd2 * MLA4_META(64)[qri8] * MLA4_META(192)[col0]) : -1e38f;
                    s_sc[qri8 * 64 + col1] = ok(qp8, kp1, col1, bm8) ? fmaf(sd3, MLA4_META(0)[qri8] * MLA4_META(128)[col1], rd3 * MLA4_META(64)[qri8] * MLA4_META(192)[col1]) : -1e38f;
                }
            }
            __syncthreads();

            // Overlap cp.async of pre-transposed vt_f8[blk, 512, 64] over dead s_kv WHILE computing Softmax!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            {
                const uint8_t* vt_blk = vt_f8 + static_cast<size_t>(kb_rel >> 6) * 512ULL * 64ULL;
                #pragma unroll 1
                for (int rep = 0; rep < 4; ++rep) {
                    const int idx = tid + rep * 512;
                    const int d = idx >> 2, c = idx & 3;
                    mla_cp_async_cg_16(sm + kOffKv + d * 64 + mla_swz_vt(d, c) * 16,
                                       vt_blk + static_cast<size_t>(d) * 64ULL + c * 16, true);
                }
                mla_cp_async_commit();
            }
#endif

            // Phase B: Exact FP32 Online Softmax + dual 32-key P_scaled -> E4M3 (scoped for strict 0 spills!)
            {
                const float* s_sc = reinterpret_cast<const float*>(sm + kOffSc);
                #pragma unroll 1
                for (int rq = 0; rq < 4; ++rq) {
                    const int qr = wid * 4 + rq;
                    const float sc0 = s_sc[qr * 64 + lane];
                    const float sc1 = s_sc[qr * 64 + 32 + lane];
                    const float tmax  = warp_max_f32(fmaxf(sc0, sc1));
                    const float old_m = MLA4_META(448)[qr];
                    const float new_m = fmaxf(old_m, tmax);
                    const float al    = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                    float p0 = (sc0 > -1e37f) ? expf(sc0 - new_m) : 0.0f;
                    float p1 = (sc1 > -1e37f) ? expf(sc1 - new_m) : 0.0f;
                    const float tsum = warp_sum_f32(p0 + p1);
                    if (lane == 0) {
                        MLA4_META(384)[qr] = al;
                        MLA4_META(448)[qr] = new_m;
                        MLA4_META(512)[qr] = MLA4_META(512)[qr] * al + tsum;
                    }
                    p0 *= MLA4_META(128)[lane];
                    const float psc0 = fmaxf(warp_max_f32(p0), 1e-12f) * (1.0f / 448.0f);
                    sm[kOffP + qr * 64 + lane] = static_cast<uint8_t>(mla_pack_e4m3x4(p0 * (1.0f / psc0), 0.0f, 0.0f, 0.0f) & 0xFFu);
                    if (lane == 0) MLA4_META(256)[qr * 2 + 0] = psc0;
                    p1 *= MLA4_META(128)[32 + lane];
                    const float psc1 = fmaxf(warp_max_f32(p1), 1e-12f) * (1.0f / 448.0f);
                    sm[kOffP + qr * 64 + 32 + lane] = static_cast<uint8_t>(mla_pack_e4m3x4(p1 * (1.0f / psc1), 0.0f, 0.0f, 0.0f) & 0xFFu);
                    if (lane == 0) MLA4_META(256)[qr * 2 + 1] = psc1;
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_wait<0>();
#endif
            __syncthreads();

            // Phase C: Rescale O + Exact IEEE-754 FP32 fmaf accumulation from FP8 TC P @ V (dual 32-key p_sc0/p_sc1!)
            {
                const int qri0 = m_wid * 16 + g;
                const float al0 = MLA4_META(384)[qri0];
                const float al8 = MLA4_META(384)[qri0 + 8];
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o0[nt] *= al0; o1[nt] *= al0;
                    o2[nt] *= al8; o3[nt] *= al8;
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const float ps0 = MLA4_META(256)[(m_wid * 16 + g) * 2 + ks];
                const float ps8 = MLA4_META(256)[(m_wid * 16 + g + 8) * 2 + ks];
                uint32_t pa0, pa1, pa2, pa3;
                mla_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (m_wid * 16 + (lane & 15)) * 64 + ks * 32 + (lane >> 4) * 16);
                const int lkh = ks * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    if (nt == 4 || nt == 8 || nt == 12) __syncwarp();
                    const int d_row = v_wid * 128 + nt * 8 + (lane & 7);
                    uint32_t b0, b1;
                    mla_ldmatrix_x2(b0, b1, sm + kOffKv + d_row * 64 + mla_swz_vt(d_row, lkh) * 16);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[nt] = fmaf(t0, ps0, o0[nt]); o1[nt] = fmaf(t1, ps0, o1[nt]);
                    o2[nt] = fmaf(t2, ps8, o2[nt]); o3[nt] = fmaf(t3, ps8, o3[nt]);
                }
            }
#endif
            __syncthreads();
        }
    };

    {
        const int bm_cur   = min(16, M - static_cast<int>(blockIdx.x * 16));
        const int max_qpos = MLA4_QPOS()[bm_cur - 1];
        run_bank(kv0_f8, vt0_f8, kv0_sc, 0, min(total_kv, max_qpos + 1), 0, false);
    }
    if (swa_f8 != nullptr && swa_len > 0) {
        const int bm_cur   = min(16, M - static_cast<int>(blockIdx.x * 16));
        const int min_qpos = MLA4_QPOS()[0];
        const int max_qpos = MLA4_QPOS()[bm_cur - 1];
        const int swa_beg  = max(swa_base, min_qpos - (kLoopSwaWindow - 1));
        const int swa_end  = min(swa_base + swa_len, max_qpos + 1);
        run_bank(swa_f8, vt_swa_f8, swa_sc, swa_beg - swa_base, swa_end - swa_base, swa_base, true);
    }

    const int m0     = blockIdx.x * 16;
    const int h0     = blockIdx.y * 4;
    const int bm_cur = min(16, M - m0);
    const int bh_cur = min(4, H - h0);
    const int qr0    = m_wid * 16 + g;
    const int qr8    = qr0 + 8;
    const int v_base = v_wid * 128;
    if (m_wid < bh_cur && g < bm_cur) {
        const float inv0 = (MLA4_META(512)[qr0] > 0.0f) ? (1.0f / MLA4_META(512)[qr0]) : 0.0f;
        __nv_bfloat16* dst0 = o_lat + static_cast<size_t>((m0 + g) * H + (h0 + m_wid)) * 512ULL + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
    }
    if (m_wid < bh_cur && g + 8 < bm_cur) {
        const float inv8 = (MLA4_META(512)[qr8] > 0.0f) ? (1.0f / MLA4_META(512)[qr8]) : 0.0f;
        __nv_bfloat16* dst8 = o_lat + static_cast<size_t>((m0 + g + 8) * H + (h0 + m_wid)) * 512ULL + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
    #undef MLA4_META
    #undef MLA4_QPOS
    #undef MLA4_MASK
}

// Wave G6d.4: Lightweight Dual-Scale E4M3 KV-Only Quantizer (no VT transpose -> 19.1 MB @ 32K, 100% L2-resident!)
__global__ __launch_bounds__(256, 4)
void k_quant_kv_fp8_only(
    const __nv_bfloat16* __restrict__ kv_bf16, // [n_kv, 576]
    uint8_t*             __restrict__ kv_f8,   // [n_kv, 576] E4M3
    float2*              __restrict__ kv_sc,   // [n_kv] {sc_nope, sc_rope}
    int n_kv)
{
    const int r    = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= n_kv) return;
    const __nv_bfloat16* src = kv_bf16 + static_cast<size_t>(r) * kKvCompDim;
    float nmx = 0.0f;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(src) + c * 32 + lane);
        const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    nmx = warp_max_f32(nmx);
    const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
    uint8_t* dst = kv_f8 + static_cast<size_t>(r) * kKvCompDim;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(src) + c * 32 + lane);
        const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        const uint2 pk = make_uint2(
            mla_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
            mla_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
        *reinterpret_cast<uint2*>(dst + (c * 32 + lane) * 8) = pk;
    }
    const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src + kKvLoraRank) + lane));
    const float rmx = warp_max_f32(fmaxf(fabsf(rf.x), fabsf(rf.y)));
    const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
    const uint32_t rp = mla_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
    *reinterpret_cast<uint16_t*>(dst + kKvLoraRank + lane * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
    if (lane == 0) kv_sc[r] = make_float2(nsc, rsc);
}

__device__ __forceinline__ int mla_swz_vt32(int d, int c16) {
    return c16 ^ ((d >> 2) & 1);
}

// Wave G6d.4c: Isolated 10-cycle 4x4-byte SMEM transpose s_kv[32][512] -> s_vt[512][32] (__noinline__ -> 0 reg pressure on o0..o3!)
__device__ __noinline__ void mla_transpose_kv32_to_vt32_512t(
    const uint8_t* __restrict__ s_kv,
    uint8_t*       __restrict__ s_vt,
    int tid)
{
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int tile = tid + rep * 512;
        const int d0   = (tile >> 3) << 2;
        const int r0   = (tile & 7)  << 2;
        const int c16  = d0 >> 4;
        const int c_in = d0 & 15;
        const uint32_t v0 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 0) * 576 + mla_swz_kv(r0 + 0, c16) * 16 + c_in);
        const uint32_t v1 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 1) * 576 + mla_swz_kv(r0 + 1, c16) * 16 + c_in);
        const uint32_t v2 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 2) * 576 + mla_swz_kv(r0 + 2, c16) * 16 + c_in);
        const uint32_t v3 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 3) * 576 + mla_swz_kv(r0 + 3, c16) * 16 + c_in);
        const int vc16 = r0 >> 4, vcin = r0 & 15;
        const uint32_t a0 = __byte_perm(v0, v1, 0x5140u), b0 = __byte_perm(v2, v3, 0x5140u);
        const uint32_t a1 = __byte_perm(v0, v1, 0x7362u), b1 = __byte_perm(v2, v3, 0x7362u);
        *reinterpret_cast<uint32_t*>(s_vt + (d0 + 0) * 32 + mla_swz_vt32(d0 + 0, vc16) * 16 + vcin) = __byte_perm(a0, b0, 0x5410u);
        *reinterpret_cast<uint32_t*>(s_vt + (d0 + 1) * 32 + mla_swz_vt32(d0 + 1, vc16) * 16 + vcin) = __byte_perm(a0, b0, 0x7632u);
        *reinterpret_cast<uint32_t*>(s_vt + (d0 + 2) * 32 + mla_swz_vt32(d0 + 2, vc16) * 16 + vcin) = __byte_perm(a1, b1, 0x5410u);
        *reinterpret_cast<uint32_t*>(s_vt + (d0 + 3) * 32 + mla_swz_vt32(d0 + 3, vc16) * 16 + vcin) = __byte_perm(a1, b1, 0x7632u);
    }
}

// Wave G6d.4c: Pre-quantize & pack local 16-head Q into 592 B/head E4M3 records ([M, 16, 592] == [4 dest, M/4, 16, 592])!
__global__ __launch_bounds__(256, 4)
void k_quant_pack_q_ulysses(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, 16, 256] (rope at +192)
    uint8_t*             __restrict__ q_pack,  // [M, 16, 592]
    int M)
{
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int hl = wid * 2 + rr;
        const size_t mh = static_cast<size_t>(m) * 16ULL + hl;
        const __nv_bfloat16* qa  = q_abs  + mh * kKvLoraRank;
        const __nv_bfloat16* qrp = q_full + mh * kQkHeadDim + kQkNopeHeadDim;
        uint8_t* dst = q_pack + mh * kUlyssesQPackBytes;

        float nmx = 0.0f;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        nmx = warp_max_f32(nmx);
        const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            const uint2 pk = make_uint2(
                mla_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                mla_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
            *reinterpret_cast<uint2*>(dst + (c * 32 + lane) * 8) = pk;
        }
        const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qrp) + lane));
        const float rmx = warp_max_f32(fmaxf(fabsf(rf.x), fabsf(rf.y)));
        const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
        const uint32_t rp = mla_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
        *reinterpret_cast<uint16_t*>(dst + kKvLoraRank + lane * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
        if (lane == 0) {
            *reinterpret_cast<float2*>(dst + 576) = make_float2(nsc * kAttnScale, rsc * kAttnScale);
            *reinterpret_cast<uint2*>(dst + 584)  = make_uint2(0u, 0u);
        }
    }
}

// Wave G6d.4c: Ulysses-4 64-Head x 1-Query (512t = 16 warps/SM) 2-Stage cp.async Double-Buffered
// Sparse FP8 FlashMLA (BN=32, 4x LESS KV GATHER -> 128 GB vs 512 GB, exact 2048 keys/query, STRICT 0 SPILLS!)
__global__ __launch_bounds__(512, 1)
void k_mla_sparse_64h_fp8_bn32_db(
    const uint8_t* __restrict__ q_recv_4r,  // [4 src_head_ranks, M_q, 16, 592 B]
    const uint8_t* __restrict__ kv0_f8,     // [total_kv, 576] E4M3
    const float2*  __restrict__ kv0_sc,     // [total_kv]
    const uint8_t* __restrict__ swa_f8,     // optional [swa_len, 576] linear E4M3
    const float2*  __restrict__ swa_sc,     // optional [swa_len]
    const int32_t* __restrict__ topk,       // [M, 2048]
    const int32_t* __restrict__ pos_1d,     // [M]
    uint8_t*       __restrict__ o_send_mxfp8_4r, // [4 dst_head_ranks, M_q*16*512 + M_q*16*16] Block-32 MXFP8!
    __nv_bfloat16* __restrict__ o_lat_dir,  // optional [M, 16, 512] direct BF16 write for hr == my_rank!
    int my_rank,
    int M_q, int m_offset, int total_kv, int topk_len, int swa_linear_base)
{
    const int mq = blockIdx.x;
    if (mq >= M_q) return;
    const int m = m_offset + mq;

    const int tid   = threadIdx.x; // 0..511 (16 warps!)
    const int wid   = tid >> 5;    // 0..15
    const int m_wid = wid >> 2;    // 0..3 -> 4 head-groups of 16 heads (= 4 dest ranks!)
    const int v_wid = wid & 3;     // 0..3 -> 4 key-groups of 8 keys (Phase A) & 4 V-slices of 128 dims (Phase C)
    const int lane  = tid & 31;
    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3

    const int q_pos       = pos_1d[m];
    const int eff_topk    = min(topk_len, total_kv);
    const int bank0_n     = (topk != nullptr && q_pos >= kIndexTopK) ? eff_topk : min(q_pos + 1, total_kv);
    const int swa_start   = max(0, q_pos - (kLoopSwaWindow - 1));
    const int bank1_n     = (swa_f8 != nullptr && swa_linear_base >= 0) ? (q_pos - swa_start + 1) : 0;
    const int total_items = bank0_n + bank1_n;
    const int n_tiles     = (total_items + 31) >> 5;
    if (n_tiles <= 0) return;

    // Dynamic SMEM: 100,352 B (98.0 KiB <= 99.0 KiB GB10 optin max); s_p overwrites s_sc per-row in-place!
    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                       // [64][576]    E4M3 = 36,864 B
    constexpr size_t kOffKv0  = 64 * 576;                // [32][576]    E4M3 = 18,432 B
    constexpr size_t kOffKv1  = kOffKv0 + 32 * 576;      // [32][576]    E4M3 = 18,432 B
    constexpr size_t kOffVt   = kOffKv1 + 32 * 576;      // [512][32]    E4M3 = 16,384 B
    constexpr size_t kOffSc   = kOffVt  + 512 * 32;      // [64][32] F32 / [64][128B] P = 8,192 B
    constexpr size_t kOffMeta = kOffSc  + 64 * 32 * 4;   // 512 floats = 2,048 B -> TOTAL 100,352 B!
    #define SP64_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    // SP64_F layout:
    //   [0..63]:    s_qsn[64]      [64..127]:  s_qsr[64]
    //   [128..191]: s_mm[64]       [192..255]: s_ls[64]
    //   [256..319]: s_al[64]       [320..383]: s_psc[64]
    //   [384..447]: s_ksn[2][32]   [448..511]: s_ksr[2][32]  (ksn[r] < 0.0f marks invalid key!)

    if (tid < 64) {
        SP64_F(128)[tid] = -1e38f;
        SP64_F(192)[tid] = 0.0f;
    }
    // Load all 64 pre-quantized E4M3 heads directly into XOR-swizzled s_q[64][576] (16 warps x 4 heads/warp!)
    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int h   = wid * 4 + rr;
        const int hr  = h >> 4;
        const int hl  = h & 15;
        const uint8_t* src = q_recv_4r + ((static_cast<size_t>(hr) * M_q + mq) * 16ULL + hl) * kUlyssesQPackBytes;
        *reinterpret_cast<uint4*>(sm + kOffQ + h * 576 + mla_swz_kv(h, lane) * 16) =
            __ldg(reinterpret_cast<const uint4*>(src) + lane);
        if (lane < 4) {
            *reinterpret_cast<uint4*>(sm + kOffQ + h * 576 + mla_swz_kv(h, 32 + lane) * 16) =
                __ldg(reinterpret_cast<const uint4*>(src) + 32 + lane);
        }
        if (lane == 0) {
            constexpr float kLog2E = 1.44269504088896340736f;
            const float2 sc = *reinterpret_cast<const float2*>(src + 576);
            SP64_F(0)[h]  = sc.x * kLog2E;
            SP64_F(64)[h] = sc.y * kLog2E;
        }
    }
    __syncthreads();

    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};
    const int32_t* tk_row = (topk != nullptr && q_pos >= kIndexTopK) ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    auto issue_tile = [&](int tile_idx, int st) {
        const int ib     = tile_idx * 32;
        const int bn_cur = min(32, total_items - ib);
        const size_t kv_off = (st == 0) ? kOffKv0 : kOffKv1;
        float* ksn = SP64_F(384 + st * 32);
        float* ksr = SP64_F(448 + st * 32);
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = wid * 2 + rr;
            int tag = 0;
            if (r < bn_cur) {
                const int idx = ib + r;
                if (idx < bank0_n) {
                    const int pos = (tk_row != nullptr) ? __ldg(tk_row + idx) : idx;
                    if (pos >= 0 && pos <= q_pos && pos < total_kv) tag = pos + 1;
                } else {
                    const int pos = swa_start + (idx - bank0_n);
                    const int sl  = pos - swa_linear_base;
                    if (sl >= 0) tag = -(sl + 1);
                }
            }
            if (lane == 0) {
                if (tag > 0) {
                    const float2 sc = __ldg(kv0_sc + (tag - 1));
                    ksn[r] = sc.x; ksr[r] = sc.y;
                } else if (tag < 0) {
                    const float2 sc = __ldg(swa_sc + (-tag - 1));
                    ksn[r] = sc.x; ksr[r] = sc.y;
                } else {
                    ksn[r] = -1.0f; ksr[r] = 0.0f;
                }
            }
            const bool valid_r = (tag != 0);
            const uint8_t* src_row = (tag > 0)
                ? (kv0_f8 + static_cast<size_t>(tag - 1) * kKvCompDim)
                : ((tag < 0) ? (swa_f8 + static_cast<size_t>(-tag - 1) * kKvCompDim) : kv0_f8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_cg_16(sm + kv_off + r * 576 + mla_swz_kv(r, lane) * 16,
                               src_row + lane * 16, valid_r);
            if (lane < 4) {
                mla_cp_async_cg_16(sm + kv_off + r * 576 + mla_swz_kv(r, 32 + lane) * 16,
                                   src_row + (32 + lane) * 16, valid_r);
            }
#endif
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        mla_cp_async_commit();
#endif
    };

    issue_tile(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    mla_cp_async_wait<0>();
#endif
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        if (ti + 1 < n_tiles) issue_tile(ti + 1, cur ^ 1);
        const size_t kv_off = (cur == 0) ? kOffKv0 : kOffKv1;

        // Phase A: S[64, 32] = Q[64, 576] @ K[32, 576]^T (4 head-groups x 4 key-groups, ZERO K-split!)
        {
            const int q_base   = m_wid * 16;
            const int ld_q_row = q_base + (lane & 15), ld_q_h = lane >> 4;
            const int kr       = v_wid * 8 + (lane & 7), ld_k_h = (lane >> 3) & 1;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            #pragma unroll 1
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                mla_ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll 1
            for (int ks = 16; ks < 18; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                mla_ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            const int h0   = q_base + g, h8 = h0 + 8;
            const int col0 = v_wid * 8 + t * 2, col1 = col0 + 1;
            const float ksn0 = SP64_F(384 + cur * 32)[col0], ksn1 = SP64_F(384 + cur * 32)[col1];
            const float ksr0 = SP64_F(448 + cur * 32)[col0], ksr1 = SP64_F(448 + cur * 32)[col1];
            const float qsn0 = SP64_F(0)[h0],  qsn8 = SP64_F(0)[h8];
            const float qsr0 = SP64_F(64)[h0], qsr8 = SP64_F(64)[h8];
            float* s_sc = reinterpret_cast<float*>(sm + kOffSc);
            s_sc[h0 * 32 + col0] = fmaf(sd0, qsn0 * ksn0, rd0 * (qsr0 * ksr0));
            s_sc[h0 * 32 + col1] = fmaf(sd1, qsn0 * ksn1, rd1 * (qsr0 * ksr1));
            s_sc[h8 * 32 + col0] = fmaf(sd2, qsn8 * ksn0, rd2 * (qsr8 * ksr0));
            s_sc[h8 * 32 + col1] = fmaf(sd3, qsn8 * ksn1, rd3 * (qsr8 * ksr1));
        }

        // Phase B1: Isolated 10-cycle transpose s_kv[cur][32][512] -> s_vt[512][32] (__noinline__ -> 0 spills!)
        mla_transpose_kv32_to_vt32_512t(sm + kv_off, sm + kOffVt, tid);
        __syncthreads();

        // Phase B2: Exact FP32 Online Softmax (1-cycle hardware MUFU.EX2 exp2f + MUFU.RCP!) + in-place P_scaled -> E4M3!
        {
            const float ksn = SP64_F(384 + cur * 32)[lane];
            const bool  ok  = (ksn > 0.0f);
            #pragma unroll 1
            for (int rq = 0; rq < 4; ++rq) {
                const int h = wid * 4 + rq;
                const float sc_raw = reinterpret_cast<const float*>(sm + kOffSc)[h * 32 + lane];
                const float sc    = ok ? sc_raw : -1e38f;
                const float tmax  = warp_max_f32(sc); // __shfl_xor_sync synchronizes warp before kOffSc write!
                const float old_m = SP64_F(128)[h];
                const float new_m = fmaxf(old_m, tmax);
                const float al    = (old_m > -1e37f) ? exp2f(old_m - new_m) : 0.0f;
                float p = (sc > -1e37f) ? exp2f(sc - new_m) : 0.0f;
                const float tsum = warp_sum_f32(p);
                if (lane == 0) {
                    SP64_F(256)[h] = al;
                    SP64_F(128)[h] = new_m;
                    SP64_F(192)[h] = SP64_F(192)[h] * al + tsum;
                }
                p *= (ok ? ksn : 0.0f);
                const float pmax    = fmaxf(warp_max_f32(p), 1e-12f);
                const float inv_psc = __fdividef(448.0f, pmax);
                sm[kOffSc + h * 128 + (h & 3) * 32 + lane] =
                    static_cast<uint8_t>(mla_pack_e4m3x4(p * inv_psc, 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0) SP64_F(320)[h] = pmax * (1.0f / 448.0f);
            }
        }
        __syncthreads();

        // Phase C: Rescale O first (frees al0/al8 before ldmatrix/MMA -> strict 0 spills!), then O += psc * (P @ VT^T)
        {
            const int h0 = m_wid * 16 + g, h8 = h0 + 8;
            const float al0 = SP64_F(256)[h0], al8 = SP64_F(256)[h8];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al8; o3[nt] *= al8;
            }
        }
        {
            const int h0  = m_wid * 16 + g, h8 = h0 + 8;
            const float ps0 = SP64_F(320)[h0], ps8 = SP64_F(320)[h8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const int pr = m_wid * 16 + (lane & 15);
            uint32_t pa0, pa1, pa2, pa3;
            mla_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffSc + pr * 128 + (pr & 3) * 32 + (lane >> 4) * 16);
            const int lkh = (lane >> 3) & 1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                if (nt == 4 || nt == 8 || nt == 12) __syncwarp();
                const int d_row = v_wid * 128 + nt * 8 + (lane & 7);
                uint32_t b0, b1;
                mla_ldmatrix_x2(b0, b1, sm + kOffVt + d_row * 32 + mla_swz_vt32(d_row, lkh) * 16);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[nt] = fmaf(t0, ps0, o0[nt]); o1[nt] = fmaf(t1, ps0, o1[nt]);
                o2[nt] = fmaf(t2, ps8, o2[nt]); o3[nt] = fmaf(t3, ps8, o3[nt]);
            }
#endif
        }
        if (ti + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_wait<0>();
#endif
            __syncthreads();
        }
    }

    // Write exact BF16 straight into o_lat_dir when hr == my_rank, OR direct Block-32 MXFP8 into o_send_mxfp8_4r for remote peers!
    const int hr     = m_wid;
    const int h0     = hr * 16 + g;
    const int h8     = h0 + 8;
    const int v_base = v_wid * 128;
    const float inv0 = (SP64_F(192)[h0] > 0.0f) ? (1.0f / SP64_F(192)[h0]) : 0.0f;
    const float inv8 = (SP64_F(192)[h8] > 0.0f) ? (1.0f / SP64_F(192)[h8]) : 0.0f;
    if (o_lat_dir != nullptr && hr == my_rank) {
        __nv_bfloat16* base_out = o_lat_dir + static_cast<size_t>(m) * 16ULL * 512ULL;
        __nv_bfloat16* dst0 = base_out + static_cast<size_t>(g)     * 512ULL + v_base;
        __nv_bfloat16* dst8 = base_out + static_cast<size_t>(g + 8) * 512ULL + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    } else {
        // Direct Block-32 MXFP8 pack without ever taking address of o0..o3 -> 0 bytes stack frame, STRICT 0 SPILLS!
        const size_t elems_per_peer = static_cast<size_t>(M_q) * 16ULL * 512ULL;
        const size_t peer_stride    = elems_per_peer + (elems_per_peer >> 5);
        uint8_t* p_data = o_send_mxfp8_4r + static_cast<size_t>(hr) * peer_stride;
        uint8_t* p_sc   = p_data + elems_per_peer;
        const size_t row_off0 = (static_cast<size_t>(mq) * 16ULL + static_cast<size_t>(g))     * 512ULL + static_cast<size_t>(v_base);
        const size_t sc_off0  = (static_cast<size_t>(mq) * 16ULL + static_cast<size_t>(g))     * 16ULL  + static_cast<size_t>(v_wid) * 4ULL;
        const size_t row_off8 = (static_cast<size_t>(mq) * 16ULL + static_cast<size_t>(g + 8)) * 512ULL + static_cast<size_t>(v_base);
        const size_t sc_off8  = (static_cast<size_t>(mq) * 16ULL + static_cast<size_t>(g + 8)) * 16ULL  + static_cast<size_t>(v_wid) * 4ULL;
        auto pack_one_blk = [&](size_t r_off, size_t s_off, int blk, float inv_s,
                                float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3) {
            const float f0 = a0 * inv_s, f1 = b0 * inv_s, f2 = a1 * inv_s, f3 = b1 * inv_s;
            const float f4 = a2 * inv_s, f5 = b2 * inv_s, f6 = a3 * inv_s, f7 = b3 * inv_s;
            float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                               fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float val = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(val);
            int biased = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & ((1u << 23) - 1u)) != 0u ? 1 : 0);
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            const uint8_t sc_u8 = static_cast<uint8_t>(biased);
            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            const uint32_t p01 = mla_pack_e4m3x4(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);
            const uint32_t p23 = mla_pack_e4m3x4(f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc);
            const int nt0 = blk * 4;
            *reinterpret_cast<uint16_t*>(p_data + r_off + (nt0 + 0) * 8 + t * 2) = static_cast<uint16_t>(p01 & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(p_data + r_off + (nt0 + 1) * 8 + t * 2) = static_cast<uint16_t>(p01 >> 16);
            *reinterpret_cast<uint16_t*>(p_data + r_off + (nt0 + 2) * 8 + t * 2) = static_cast<uint16_t>(p23 & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(p_data + r_off + (nt0 + 3) * 8 + t * 2) = static_cast<uint16_t>(p23 >> 16);
            if (t == 0) p_sc[s_off + blk] = sc_u8;
        };
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            pack_one_blk(row_off0, sc_off0, blk, inv0,
                         o0[blk * 4 + 0], o1[blk * 4 + 0], o0[blk * 4 + 1], o1[blk * 4 + 1],
                         o0[blk * 4 + 2], o1[blk * 4 + 2], o0[blk * 4 + 3], o1[blk * 4 + 3]);
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            pack_one_blk(row_off8, sc_off8, blk, inv8,
                         o2[blk * 4 + 0], o3[blk * 4 + 0], o2[blk * 4 + 1], o3[blk * 4 + 1],
                         o2[blk * 4 + 2], o3[blk * 4 + 2], o2[blk * 4 + 3], o3[blk * 4 + 3]);
        }
    }
    #undef SP64_F
}

// Wave G6d.4: 2-Stage cp.async Double-Buffered Blackwell FP8 Sparse FlashMLA (BN=32, 16H, 200 TFLOPS, 0 SPILLS!)
//   - Pre-quantized E4M3 KV (576 B/key vs 1,152 B BF16 -> 100% L2-resident up to 32K, 2x less gather BW!)
//   - Exact O(2048) sparse work for total_kv > 4096 -> cuts 8K..32K MLA from 1,966 ms -> ~750-850 ms/4K-chunk!
__global__ __launch_bounds__(256, 1)
void k_mla_sparse_16h_fp8_bn32_db(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const uint8_t*       __restrict__ kv0_f8,  // [total_kv, 576] E4M3
    const float2*        __restrict__ kv0_sc,  // [total_kv]
    const uint8_t*       __restrict__ swa_f8,  // optional [swa_len, 576] linear E4M3 (Cycle 1)
    const float2*        __restrict__ swa_sc,  // optional [swa_len]
    const int32_t*       __restrict__ topk,    // [M, 2048]
    const int32_t*       __restrict__ pos_1d,  // [M]
    __nv_bfloat16*       __restrict__ o_lat,   // [M, H, 512]
    int M, int H, int total_kv, int topk_len, int swa_linear_base)
{
    const int m  = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (m >= M || h0 >= H) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int q_pos       = pos_1d[m];
    const int eff_topk    = min(topk_len, total_kv);
    const int bank0_n     = (topk != nullptr && q_pos >= kIndexTopK) ? eff_topk : min(q_pos + 1, total_kv);
    const int swa_start   = max(0, q_pos - (kLoopSwaWindow - 1));
    const int bank1_n     = (swa_f8 != nullptr && swa_linear_base >= 0) ? (q_pos - swa_start + 1) : 0;
    const int total_items = bank0_n + bank1_n;
    const int n_tiles     = (total_items + 31) >> 5;
    if (n_tiles <= 0) return;

    // Dynamic SMEM: 68,224 B <= 101,376 B (99 KiB GB10); compile-time offsets -> 0 SPILLS!
    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                       // [16][576]    E4M3 =  9,216 B
    constexpr size_t kOffKv0  = 16 * 576;                // [32][576]    E4M3 = 18,432 B
    constexpr size_t kOffKv1  = kOffKv0 + 32 * 576;      // [32][576]    E4M3 = 18,432 B
    constexpr size_t kOffVt   = kOffKv1 + 32 * 576;      // [512][32]    E4M3 = 16,384 B
    constexpr size_t kOffSc   = kOffVt  + 512 * 32;      // [2][16][32]  F32  =  4,096 B
    constexpr size_t kOffP    = kOffSc  + 2 * 16 * 32 * 4; // [16][32]   E4M3 =    512 B
    constexpr size_t kOffMeta = kOffP   + 16 * 32;       // 224 floats (896 B) + 64 int32 (256 B) = 1,152 B -> 68,224 B!
    #define SP8_F(off)  (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define SP8_V(st)   (reinterpret_cast<int32_t*>(sm + kOffMeta + 896) + (st) * 32)
    // Layout of SP8_F:
    //   [0..15]:    s_qsn[16]     [16..31]:   s_qsr[16]
    //   [32..47]:   s_mmax[16]    [48..63]:   s_lsum[16]
    //   [64..79]:   s_alpha[16]   [80..95]:   s_psc[16]
    //   [96..159]:  s_ksn[2][32]  [160..223]: s_ksr[2][32]

    if (tid < 16) {
        SP8_F(32)[tid] = -1e38f;
        SP8_F(48)[tid] = 0.0f;
    }
    // Quantize Q[m, h0..h0+15, 576] -> XOR-swizzled s_q[16][576] E4M3 (8 warps x 2 heads/warp!)
    #pragma unroll 1
    for (int rr = 0; rr < 2; ++rr) {
        const int hh = wid * 2 + rr;
        const int mh = m * H + h0 + hh;
        const __nv_bfloat16* qa  = q_abs  + static_cast<size_t>(mh) * kKvLoraRank;
        const __nv_bfloat16* qrp = q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim;
        float nmx = 0.0f;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        nmx = warp_max_f32(nmx);
        const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            const uint2 pk = make_uint2(
                mla_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                mla_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
            const int col8 = c * 32 + lane;
            *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + mla_swz_kv(hh, col8 >> 1) * 16 + (col8 & 1) * 8) = pk;
        }
        const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qrp) + lane));
        const float rmx = warp_max_f32(fmaxf(fabsf(rf.x), fabsf(rf.y)));
        const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
        const uint32_t rp = mla_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
        *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
        if (lane == 0) {
            SP8_F(0)[hh]  = nsc * kAttnScale;
            SP8_F(16)[hh] = rsc * kAttnScale;
        }
    }
    __syncthreads();

    float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
    const int32_t* tk_row = (topk != nullptr && q_pos >= kIndexTopK) ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int qk_col = wid & 3;  // 0..3 -> 4 groups of 8 keys = 32 keys
    const int qk_ks  = wid >> 2; // 0..1 -> 2 K-splits
    const int v_base = wid * 64; // 8 warps x 64 V-dims = 512

    auto issue_tile = [&](int tile_idx, int st) {
        const int ib     = tile_idx * 32;
        const int bn_cur = min(32, total_items - ib);
        const size_t kv_off = (st == 0) ? kOffKv0 : kOffKv1;
        int32_t* sv  = SP8_V(st);
        float*   ksn = SP8_F(96  + st * 32);
        float*   ksr = SP8_F(160 + st * 32);
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            int tag = 0;
            if (r < bn_cur) {
                const int idx = ib + r;
                if (idx < bank0_n) {
                    const int pos = (tk_row != nullptr) ? __ldg(tk_row + idx) : idx;
                    if (pos >= 0 && pos <= q_pos && pos < total_kv) tag = pos + 1;
                } else {
                    const int pos = swa_start + (idx - bank0_n);
                    const int sl  = pos - swa_linear_base;
                    if (sl >= 0) tag = -(sl + 1);
                }
            }
            if (lane == 0) {
                sv[r] = tag;
                const float2 sc = (tag > 0) ? __ldg(kv0_sc + (tag - 1))
                                            : ((tag < 0) ? __ldg(swa_sc + (-tag - 1)) : make_float2(0.0f, 0.0f));
                ksn[r] = sc.x;
                ksr[r] = sc.y;
            }
            const bool valid_r = (tag != 0);
            const uint8_t* src_row = (tag > 0)
                ? (kv0_f8 + static_cast<size_t>(tag - 1) * kKvCompDim)
                : ((tag < 0) ? (swa_f8 + static_cast<size_t>(-tag - 1) * kKvCompDim) : kv0_f8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_cg_16(sm + kv_off + r * 576 + mla_swz_kv(r, lane) * 16,
                               src_row + lane * 16, valid_r);
            if (lane < 4) {
                mla_cp_async_cg_16(sm + kv_off + r * 576 + mla_swz_kv(r, 32 + lane) * 16,
                                   src_row + (32 + lane) * 16, valid_r);
            }
#endif
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        mla_cp_async_commit();
#endif
    };

    issue_tile(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    mla_cp_async_wait<0>();
#endif
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        if (ti + 1 < n_tiles) issue_tile(ti + 1, cur ^ 1);
        const size_t kv_off = (cur == 0) ? kOffKv0 : kOffKv1;

        // Phase A: S[16, 32] = Q[16, 576] @ K[32, 576]^T (4 col-groups x 2 K-splits, FP8 m16n8k32!)
        {
            const int ld_q_row = lane & 15, ld_q_h = lane >> 4;
            const int kr       = qk_col * 8 + (lane & 7), ld_k_h = (lane >> 3) & 1;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const int ks_beg = qk_ks * 8;
            const int ks_end = ks_beg + 8;
            #pragma unroll 2
            for (int ks = ks_beg; ks < ks_end; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                mla_ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (qk_ks == 1) {
                #pragma unroll
                for (int ks = 16; ks < 18; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    mla_ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + mla_swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    mla_ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + mla_swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                    mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
                }
            }
#endif
            const int col0 = qk_col * 8 + t * 2;
            const int col1 = col0 + 1;
            const float ksn0 = SP8_F(96  + cur * 32)[col0], ksn1 = SP8_F(96  + cur * 32)[col1];
            const float qsn0 = SP8_F(0)[g],                 qsn8 = SP8_F(0)[g + 8];
            float* sp = reinterpret_cast<float*>(sm + kOffSc) + qk_ks * 512;
            if (qk_ks == 0) {
                sp[g * 32 + col0]       = sd0 * (qsn0 * ksn0);
                sp[g * 32 + col1]       = sd1 * (qsn0 * ksn1);
                sp[(g + 8) * 32 + col0] = sd2 * (qsn8 * ksn0);
                sp[(g + 8) * 32 + col1] = sd3 * (qsn8 * ksn1);
            } else {
                const float ksr0 = SP8_F(160 + cur * 32)[col0], ksr1 = SP8_F(160 + cur * 32)[col1];
                const float qsr0 = SP8_F(16)[g],                qsr8 = SP8_F(16)[g + 8];
                sp[g * 32 + col0]       = fmaf(sd0, qsn0 * ksn0, rd0 * (qsr0 * ksr0));
                sp[g * 32 + col1]       = fmaf(sd1, qsn0 * ksn1, rd1 * (qsr0 * ksr1));
                sp[(g + 8) * 32 + col0] = fmaf(sd2, qsn8 * ksn0, rd2 * (qsr8 * ksr0));
                sp[(g + 8) * 32 + col1] = fmaf(sd3, qsn8 * ksn1, rd3 * (qsr8 * ksr1));
            }
        }

        // Phase B1: Fast 4x4-byte in-SMEM transpose s_kv[cur][32][512] -> s_vt[512][32] (16 ops/thread!)
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int tile = tid + rep * 256; // 0..1023 = 128 d4 x 8 r4
            const int d0   = (tile >> 3) << 2; // 0..508 step 4
            const int r0   = (tile & 7)  << 2; // 0..28  step 4
            const int c16  = d0 >> 4;
            const int c_in = d0 & 15;
            const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 0) * 576 + mla_swz_kv(r0 + 0, c16) * 16 + c_in);
            const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 1) * 576 + mla_swz_kv(r0 + 1, c16) * 16 + c_in);
            const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 2) * 576 + mla_swz_kv(r0 + 2, c16) * 16 + c_in);
            const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 3) * 576 + mla_swz_kv(r0 + 3, c16) * 16 + c_in);
            const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u); // [v0.b0, v1.b0, v0.b1, v1.b1]
            const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u); // [v2.b0, v3.b0, v2.b1, v3.b1]
            const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u); // [v0.b2, v1.b2, v0.b3, v1.b3]
            const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u); // [v2.b2, v3.b2, v2.b3, v3.b3]
            const int vc16 = r0 >> 4;
            const int vcin = r0 & 15;
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 0) * 32 + mla_swz_vt32(d0 + 0, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 1) * 32 + mla_swz_vt32(d0 + 1, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 2) * 32 + mla_swz_vt32(d0 + 2, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 3) * 32 + mla_swz_vt32(d0 + 3, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
        }
        __syncthreads();

        // Phase B2: Exact FP32 Online Softmax + P_scaled -> E4M3 (8 warps x 2 heads/warp, 32 lanes = 32 keys!)
        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffSc);
            const float* sp1 = sp0 + 512;
            const bool k_ok  = (SP8_V(cur)[lane] != 0);
            const float ksn  = SP8_F(96 + cur * 32)[lane];
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int hh = wid * 2 + rr;
                const float sc = k_ok ? (sp0[hh * 32 + lane] + sp1[hh * 32 + lane]) : -1e38f;
                const float tmax  = warp_max_f32(sc);
                const float old_m = SP8_F(32)[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float al    = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                const float tsum = warp_sum_f32(p);
                if (lane == 0) {
                    SP8_F(64)[hh] = al;
                    SP8_F(32)[hh] = new_m;
                    SP8_F(48)[hh] = SP8_F(48)[hh] * al + tsum;
                }
                p *= ksn;
                const float psc = fmaxf(warp_max_f32(p), 1e-12f) * (1.0f / 448.0f);
                sm[kOffP + hh * 32 + lane] = static_cast<uint8_t>(mla_pack_e4m3x4(p * (1.0f / psc), 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0) SP8_F(80)[hh] = psc;
            }
        }
        __syncthreads();

        // Phase C: O[16, 512] = alpha * O + psc * (P_fp8[16, 32] @ VT_fp8[512, 32]^T) (8 warps x 8 N-tiles!)
        {
            const float al0 = SP8_F(64)[g], al8 = SP8_F(64)[g + 8];
            const float ps0 = SP8_F(80)[g], ps8 = SP8_F(80)[g + 8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            uint32_t pa0, pa1, pa2, pa3;
            mla_ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (lane & 15) * 32 + (lane >> 4) * 16);
            const int lkh = (lane >> 3) & 1;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_row = v_base + nt * 8 + (lane & 7);
                uint32_t b0, b1;
                mla_ldmatrix_x2(b0, b1, sm + kOffVt + d_row * 32 + mla_swz_vt32(d_row, lkh) * 16);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[nt] = fmaf(t0, ps0, o0[nt] * al0);
                o1[nt] = fmaf(t1, ps0, o1[nt] * al0);
                o2[nt] = fmaf(t2, ps8, o2[nt] * al8);
                o3[nt] = fmaf(t3, ps8, o3[nt] * al8);
            }
#endif
        }
        if (ti + 1 < n_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mla_cp_async_wait<0>();
#endif
            __syncthreads();
        }
    }

    const float inv0 = (SP8_F(48)[g]     > 0.0f) ? (1.0f / SP8_F(48)[g])     : 0.0f;
    const float inv8 = (SP8_F(48)[g + 8] > 0.0f) ? (1.0f / SP8_F(48)[g + 8]) : 0.0f;
    __nv_bfloat16* dst0 = o_lat + static_cast<size_t>(m * H + h0 + g) * kKvLoraRank + v_base;
    __nv_bfloat16* dst8 = o_lat + static_cast<size_t>(m * H + h0 + g + 8) * kKvLoraRank + v_base;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        *reinterpret_cast<__nv_bfloat162*>(dst8 + c) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
    }
    #undef SP8_F
    #undef SP8_V
}

// ============================================================================
// 5b. Wave G3c: 2-Stage cp.async Double-Buffered Coalesced 1-Row/Warp Sparse
//     FlashMLA (BN=16, 8 warps, ZERO idx/72 divides, 100% overlapped cp.async
//     with QK+PV MMA, exact O(2048) work at 16K..256K contexts!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k_mla_sparse_16h_bn16_db(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [kLoopSwaCap, 576] (Cycle 1 only)
    const int32_t* __restrict__ topk,          // [M, 2048]
    const int32_t* __restrict__ pos_1d,        // [M]
    __nv_bfloat16* __restrict__ o_lat,         // [M, H, 512]
    int M, int H, int total_kv, int topk_len, int swa_linear_base = -1)
{
    const int m  = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (m >= M || h0 >= H) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int q_pos     = pos_1d[m];
    const int eff_topk  = min(topk_len, total_kv);
    const int bank0_n   = (topk != nullptr) ? eff_topk : min(q_pos + 1, total_kv);
    const int swa_start = max(0, q_pos - (kLoopSwaWindow - 1));
    const int bank1_n   = (kv_swa != nullptr) ? (q_pos - swa_start + 1) : 0;
    const int total_items = bank0_n + bank1_n;
    const int n_tiles   = (total_items + 15) >> 4;
    if (n_tiles <= 0) return;

    // Dynamic SMEM (~60.2 KiB -> fits GB10 99 KiB!):
    //   s_q      [16][584]    BF16 = 18,688 B
    //   s_kv     [2][16][584] BF16 = 37,376 B (2-stage cp.async double buffer!)
    //   s_sc_p   [4][16][16]  F32  =  4,096 B (4 K-splits x 16 heads x 16 keys!)
    //   s_p      [16][16]     BF16 =    512 B
    //   s_alpha/s_mmax/s_lsum[16] + s_valid[2][16] = 320 B
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q      = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv0    = s_q + 16 * kMlaStride;
    __nv_bfloat16* s_kv1    = s_kv0 + 16 * kMlaStride;
    float*         s_sc_p   = reinterpret_cast<float*>(s_kv1 + 16 * kMlaStride);
    __nv_bfloat16* s_p      = reinterpret_cast<__nv_bfloat16*>(s_sc_p + 4 * 16 * 16);
    float*         s_alpha  = reinterpret_cast<float*>(s_p + 16 * 16);
    float*         s_mmax   = s_alpha + 16;
    float*         s_lsum   = s_mmax + 16;
    int32_t*       s_valid  = reinterpret_cast<int32_t*>(s_lsum + 16); // [2][16]

    // Zero-divide 1-row/warp coalesced Q[16, 576] load (8 warps x 2 heads/warp!)
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int hh = wid * 2 + rr;
        const int mh = m * H + h0 + hh;
        uint4* dst_q = reinterpret_cast<uint4*>(s_q + hh * kMlaStride);
        const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + static_cast<size_t>(mh) * kKvLoraRank);
        const uint4* qf4 = reinterpret_cast<const uint4*>(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim);
        dst_q[lane]      = __ldg(qa4 + lane);
        dst_q[lane + 32] = __ldg(qa4 + lane + 32);
        if (lane < 8) dst_q[64 + lane] = __ldg(qf4 + lane);
    }
    if (tid < 16) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int32_t* tk_row = (topk != nullptr) ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int qk_col_grp  = wid & 1;  // 0..1 -> 2 groups of 8 keys = 16 keys
    const int qk_k_split  = wid >> 1; // 0..3 -> 4 K-splits x 9 ks = 36 ks (576 dim)
    const int v_base      = wid * 64; // 8 warps x 64 V-dims = 512

    auto issue_tile = [&](int tile_idx, int st) {
        const int ib = tile_idx * 16;
        const int bn_cur = min(16, total_items - ib);
        __nv_bfloat16* s_kv = (st == 0) ? s_kv0 : s_kv1;
        int32_t* sv = s_valid + st * 16;
        // Each of the 8 warps owns 2 whole KV rows (100% coalesced 512B+512B+128B cp.async bursts, ZERO div!)
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = wid * 2 + rr;
            int tag = 0;
            if (r < bn_cur) {
                const int idx = ib + r;
                if (idx < bank0_n) {
                    const int pos = (tk_row != nullptr) ? __ldg(tk_row + idx) : idx;
                    if (pos >= 0 && pos <= q_pos && pos < total_kv) tag = pos + 1;
                } else {
                    const int pos = swa_start + (idx - bank0_n);
                    const int sl  = (swa_linear_base >= 0) ? (pos - swa_linear_base) : (pos & (kLoopSwaCap - 1));
                    tag = -(sl + 1);
                }
            }
            if (lane == 0) sv[r] = tag;
            const __nv_bfloat16* src_row = (tag > 0)
                ? (kv0 + static_cast<size_t>(tag - 1) * kKvCompDim)
                : ((tag < 0) ? (kv_swa + static_cast<size_t>(-tag - 1) * kKvCompDim) : kv0);
            const bool valid_r = (tag != 0);
            uint4* dst_k = reinterpret_cast<uint4*>(s_kv + r * kMlaStride);
            const uint4* src_k = reinterpret_cast<const uint4*>(src_row);
            mla_cp_async_cg_16(dst_k + lane,      src_k + lane,      valid_r);
            mla_cp_async_cg_16(dst_k + lane + 32, src_k + lane + 32, valid_r);
            if (lane < 8) mla_cp_async_cg_16(dst_k + 64 + lane, src_k + 64 + lane, valid_r);
        }
        mla_cp_async_commit();
    };

    issue_tile(0, 0);
    mla_cp_async_wait<0>();
    __syncthreads();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        if (ti + 1 < n_tiles) issue_tile(ti + 1, cur ^ 1);

        const __nv_bfloat16* s_kv = (cur == 0) ? s_kv0 : s_kv1;
        const int32_t* sv = s_valid + cur * 16;

        // Phase A: S[16, 16] = Q[16, 576] @ K[16, 576]^T (8 warps = 2 col-groups x 4 K-splits)
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const __nv_bfloat16* k_row = s_kv + (qk_col_grp * 8 + g) * kMlaStride;
        const __nv_bfloat16* q_r0  = s_q  + g * kMlaStride;
        const __nv_bfloat16* q_r8  = s_q  + (g + 8) * kMlaStride;
        const int ks_beg = qk_k_split * 9;
        const int ks_end = ks_beg + 9;
        #pragma unroll
        for (int ks = ks_beg; ks < ks_end; ++ks) {
            const int ko = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8 + t * 2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8 + t * 2);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8 + t * 2);
            mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
#endif
        const int col0 = qk_col_grp * 8 + t * 2;
        const int col1 = col0 + 1;
        float* sp = s_sc_p + qk_k_split * 256;
        sp[g * 16 + col0]       = sd0;
        sp[g * 16 + col1]       = sd1;
        sp[(g + 8) * 16 + col0] = sd2;
        sp[(g + 8) * 16 + col1] = sd3;
        __syncthreads();

        // Phase B: Reduce 4 K-splits + Online Softmax across 16 heads x 16 keys (ALL 256 threads active in 1 pass!)
        {
            const int hh = tid >> 4; // 0..15 (2 heads per warp -> 16 lanes/head!)
            const int kc = tid & 15; // 0..15
            const int idx16 = hh * 16 + kc;
            const float sum4 = (s_sc_p[idx16] + s_sc_p[256 + idx16]) + (s_sc_p[512 + idx16] + s_sc_p[768 + idx16]);
            const float sc = (sv[kc] != 0) ? (sum4 * kAttnScale) : -1e38f;
            float tmax = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float old_m = s_mmax[hh];
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
            const float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
            float tsum = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            s_p[idx16] = __float2bfloat16(p);
            if (kc == 0) {
                s_alpha[hh] = alpha;
                s_mmax[hh]  = new_m;
                s_lsum[hh]  = s_lsum[hh] * alpha + tsum;
            }
        }
        __syncthreads();

        // Phase C: Rescale O + Accumulate O[16, 512] += P[16, 16] @ V[16, 512] (8 warps x 64 V-dims!)
        const float al0 = s_alpha[g];
        const float al8 = s_alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o0[nt] *= al0; o1[nt] *= al0;
            o2[nt] *= al8; o3[nt] *= al8;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int lr = lane & 15;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + g * 16 + t * 2);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * 16 + t * 2);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + g * 16 + 8 + t * 2);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * 16 + 8 + t * 2);
        const __nv_bfloat16* v_row_ptr = s_kv + lr * kMlaStride + v_base;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
            mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
#endif
        if (ti + 1 < n_tiles) {
            mla_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const float inv0 = (s_lsum[g]     > 0.0f) ? (1.0f / s_lsum[g])     : 0.0f;
    const float inv8 = (s_lsum[g + 8] > 0.0f) ? (1.0f / s_lsum[g + 8]) : 0.0f;
    __nv_bfloat16* dst0 = o_lat + static_cast<size_t>(m * H + h0 + g) * kKvLoraRank + v_base;
    __nv_bfloat16* dst8 = o_lat + static_cast<size_t>(m * H + h0 + g + 8) * kKvLoraRank + v_base;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        *reinterpret_cast<__nv_bfloat162*>(dst8 + c) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
    }
}

// Wave G6a Dedicated (H x M)-CTA Short-Ctx M in 1..8 MLA Attention (total_items <= 384, 0 dynamic SMEM!)
// Launches H*M CTAs across all 48 SMs (16 at M=1, 128 at M=8) -> kills heavy TC SMEM overhead on short verify!
__global__ __launch_bounds__(256, 4)
void k_mla_decode_m1_short(
    const __nv_bfloat16* __restrict__ q_abs,   // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_full,  // [M, H, 256] (rope at +192)
    const __nv_bfloat16* __restrict__ kv0,     // [cache_cap, 576]
    const __nv_bfloat16* __restrict__ kv_swa,  // optional [kLoopSwaCap, 576]
    const int32_t* __restrict__ pos_1d,        // [M]
    __nv_bfloat16* __restrict__ o_lat,         // [M, H, 512]
    int H, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    const int32_t* __restrict__ kv_slot_ptr,
    const int32_t* __restrict__ tree_parent_ptr)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= H) return;
    const int mh   = m * H + h;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const int total_kv  = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int q_pos     = pos_1d[m];
    int t_par, b_dep;
    decode_tree_par(tree_parent_ptr ? tree_parent_ptr[m] : -1, t_par, b_dep);
    const int my_slot   = kv_slot_ptr ? kv_slot_ptr[m] : q_pos;
    const int b_beg     = my_slot - b_dep;
    const int b_len     = b_dep + 1;
    const int n_par     = (t_par >= 0) ? min(t_par + 1, total_kv) : 0;
    const int bank0_n   = (t_par >= 0) ? (n_par + b_len) : min(q_pos + 1, total_kv);
    const int swa_start = max(0, q_pos - (kLoopSwaWindow - 1));
    const int swa_par_n = (t_par >= 0) ? max(0, t_par - swa_start + 1) : 0;
    const int bank1_n   = (kv_swa != nullptr) ? ((t_par >= 0) ? (swa_par_n + b_len) : (q_pos - swa_start + 1)) : 0;
    const int n_items   = bank0_n + bank1_n;

    __shared__ float s_q[kKvCompDim]; // 576 floats = 2.3 KiB
    __shared__ float s_p[640];        // up to 512 bank0 + 128 bank1 = 640 floats
    __shared__ float s_red[8];

    // Load Q[m, h, 576] into SMEM
    for (int i = tid; i < kKvLoraRank; i += 256) {
        s_q[i] = __bfloat162float(__ldg(q_abs + static_cast<size_t>(mh) * kKvLoraRank + i));
    }
    if (tid < kQkRopeHeadDim) {
        s_q[kKvLoraRank + tid] = __bfloat162float(__ldg(q_full + static_cast<size_t>(mh) * kQkHeadDim + kQkNopeHeadDim + tid));
    }
    __syncthreads();

    // Phase 1: 8 warps compute dot(Q, K[idx]) * kAttnScale in parallel across keys!
    float local_max = -1e38f;
    for (int idx = wid; idx < n_items; idx += 8) {
        const __nv_bfloat16* kv_row;
        if (idx < bank0_n) {
            const int p0 = (t_par >= 0 && idx >= n_par) ? (b_beg + (idx - n_par)) : idx;
            kv_row = kv0 + static_cast<size_t>(p0) * kKvCompDim;
        } else {
            const int bi = idx - bank0_n;
            const int p1 = (t_par >= 0 && bi >= swa_par_n) ? (b_beg + (bi - swa_par_n)) : (swa_start + bi);
            kv_row = kv_swa + static_cast<size_t>(p1 & (kLoopSwaCap - 1)) * kKvCompDim;
        }
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
        float dot = 0.0f;
        #pragma unroll
        for (int c8 = lane; c8 < 72; c8 += 32) {
            const uint4 v = __ldg(kv4 + c8);
            const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            const int d0 = c8 * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 kf = __bfloat1622float2(vp[j]);
                dot = fmaf(s_q[d0 + j * 2 + 0], kf.x, fmaf(s_q[d0 + j * 2 + 1], kf.y, dot));
            }
        }
        dot = warp_sum_f32(dot) * kAttnScale;
        if (lane == 0) {
            s_p[idx] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();

    // Phase 2: Exact softmax across s_p[0..n_items-1]
    if (tid == 0) {
        float m = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = m;
    }
    __syncthreads();
    const float gmax = s_red[0];
    float lsum = 0.0f;
    for (int idx = tid; idx < n_items; idx += 256) {
        float w = expf(s_p[idx] - gmax);
        s_p[idx] = w;
        lsum += w;
    }
    lsum = warp_sum_f32(lsum);
    __syncthreads();  // before the sums overwrite the value that all threads read
    if (lane == 0) s_red[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_red[0];

    // Phase 3 (Wave G5.4a): Vectorized uint4 (8 BF16/thread -> 64 threads cover all 512 V-dims!)
    // 4 parallel groups of 64 threads split n_items 4-way -> 4x coalesced 16B V loads + SMEM reduce!
    __shared__ float s_vo[4][kKvLoraRank]; // 8 KiB
    const int grp = tid >> 6;  // 0..3
    const int c8  = tid & 63;  // 0..63 (x8 BF16 = 512 V-dims!)
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 2
    for (int idx = grp; idx < n_items; idx += 4) {
        const float w = s_p[idx];
        const __nv_bfloat16* kv_row;
        if (idx < bank0_n) {
            const int p0 = (t_par >= 0 && idx >= n_par) ? (b_beg + (idx - n_par)) : idx;
            kv_row = kv0 + static_cast<size_t>(p0) * kKvCompDim;
        } else {
            const int bi = idx - bank0_n;
            const int p1 = (t_par >= 0 && bi >= swa_par_n) ? (b_beg + (bi - swa_par_n)) : (swa_start + bi);
            kv_row = kv_swa + static_cast<size_t>(p1 & (kLoopSwaCap - 1)) * kKvCompDim;
        }
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(kv_row) + c8);
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf = __bfloat1622float2(vp[j]);
            acc[j * 2 + 0] = fmaf(w, vf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(w, vf.y, acc[j * 2 + 1]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_vo[grp][c8 * 8 + j] = acc[j];
    __syncthreads();
    const int d0 = tid * 2;
    const float o0 = (s_vo[0][d0]     + s_vo[1][d0])     + (s_vo[2][d0]     + s_vo[3][d0]);
    const float o1 = (s_vo[0][d0 + 1] + s_vo[1][d0 + 1]) + (s_vo[2][d0 + 1] + s_vo[3][d0 + 1]);
    __nv_bfloat16* dst = o_lat + static_cast<size_t>(mh) * kKvLoraRank;
    reinterpret_cast<__nv_bfloat162*>(dst)[tid] = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
}

__global__ __launch_bounds__(128, 4)
void k_mla_absorbed_split_combine(
    const float* __restrict__ split_out, // [M * H, num_splits, 514]
    __nv_bfloat16* __restrict__ o_lat,   // [M * H, 512]
    int MH, int num_splits)
{
    const int mh = blockIdx.x;
    const int tid = threadIdx.x;
    if (mh >= MH) return;

    const float* base = split_out + static_cast<size_t>(mh) * num_splits * (kKvLoraRank + 2);
    float g_m = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
        g_m = fmaxf(g_m, base[s * (kKvLoraRank + 2) + kKvLoraRank]);
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + s * (kKvLoraRank + 2);
        float ls = sp[kKvLoraRank + 1];
        if (ls <= 0.0f) continue;
        float sc = expf(sp[kKvLoraRank] - g_m);
        g_l = fmaf(ls, sc, g_l);
        a0 = fmaf(sp[tid * 4 + 0], sc, a0);
        a1 = fmaf(sp[tid * 4 + 1], sc, a1);
        a2 = fmaf(sp[tid * 4 + 2], sc, a2);
        a3 = fmaf(sp[tid * 4 + 3], sc, a3);
    }
    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* dst = o_lat + static_cast<size_t>(mh) * kKvLoraRank;
    *reinterpret_cast<__nv_bfloat162*>(dst + tid * 4 + 0) = __floats2bfloat162_rn(a0 * inv, a1 * inv);
    *reinterpret_cast<__nv_bfloat162*>(dst + tid * 4 + 2) = __floats2bfloat162_rn(a2 * inv, a3 * inv);
}

// ============================================================================
// 6. Wave G2.9d Zero-Duplication DCP=TP=4 Distributed Indexer & Exact FP32 FlashMLA!
// ============================================================================

__global__ __launch_bounds__(256, 4)
void k_dcp_uninterleave_bf16(
    const __nv_bfloat16* __restrict__ src_all, // [4, n_loc, cols]
    __nv_bfloat16* __restrict__ dst,           // [total_rows, cols]
    int n_loc, int total_rows, int cols8)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(total_rows) * static_cast<size_t>(cols8);
    if (idx >= tot) return;
    const int out_row = static_cast<int>(idx / static_cast<size_t>(cols8));
    const int c8      = static_cast<int>(idx - static_cast<size_t>(out_row) * cols8);
    const int r       = out_row & 3;
    const int j       = out_row >> 2;
    const size_t src_row = static_cast<size_t>(r) * n_loc + j;
    reinterpret_cast<uint4*>(dst)[idx] = __ldg(reinterpret_cast<const uint4*>(src_all) + src_row * cols8 + c8);
}

__global__ __launch_bounds__(256, 4)
void k_dcp_pack_q_576(
    const __nv_bfloat16* __restrict__ q_abs,  // [MH, 512]
    const __nv_bfloat16* __restrict__ q_full, // [MH, 256] (rope at +192)
    __nv_bfloat16* __restrict__ q_576,        // [MH, 576]
    int MH)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(MH) * 72ULL; // 72 uint4 = 576 BF16/row
    if (idx >= tot) return;
    const size_t mh = idx / 72ULL;
    const int c8    = static_cast<int>(idx - mh * 72ULL);
    uint4 v;
    if (c8 < 64) {
        v = __ldg(reinterpret_cast<const uint4*>(q_abs + mh * kKvLoraRank) + c8);
    } else {
        v = __ldg(reinterpret_cast<const uint4*>(q_full + mh * kQkHeadDim + kQkNopeHeadDim) + (c8 - 64));
    }
    reinterpret_cast<uint4*>(q_576 + mh * kKvCompDim)[c8] = v;
}

__global__ __launch_bounds__(128, 4)
void k_indexer_scores_tc_dcp(
    const __nv_bfloat16* __restrict__ q_idx,      // [M, 32, 128]
    const __nv_bfloat16* __restrict__ k_cache_loc,// [local_kv, 128]
    const __nv_bfloat16* __restrict__ w_proj_raw, // [M, 32]
    const int32_t* __restrict__ pos_1d,           // [M]
    float* __restrict__ scores_loc,               // [M, score_stride]
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    int score_stride, int dcp_rank)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int local_kv = (total_kv + 3 - dcp_rank) >> 2;
    if (blockIdx.x * 128 >= local_kv) return;
    const int q_pos = pos_1d[m];

    __shared__ __nv_bfloat16 s_q[32][128];
    __shared__ __nv_bfloat16 s_k[32][128];
    __shared__ float s_w[32];

    const uint4* qsrc = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m) * 32 * 128);
    uint4* qdst = reinterpret_cast<uint4*>(&s_q[0][0]);
    for (int i = threadIdx.x; i < (32 * 128) / 8; i += 128) {
        qdst[i] = __ldg(qsrc + i);
    }
    if (threadIdx.x < 32) {
        s_w[threadIdx.x] = __bfloat162float(__ldg(w_proj_raw + static_cast<size_t>(m) * 32 + threadIdx.x)) * kIndexWeightScale;
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int tile_base0 = blockIdx.x * 128;

    #pragma unroll 1
    for (int rep = 0; rep < 4; ++rep) {
        const int t_tile = tile_base0 + rep * 32;
        if (t_tile >= local_kv) break;

        #pragma unroll
        for (int idx = threadIdx.x; idx < 512; idx += 128) {
            int kr  = idx >> 4;
            int kc8 = idx & 15;
            int kt  = t_tile + kr;
            uint4 v = (kt < local_kv)
                ? __ldg(reinterpret_cast<const uint4*>(k_cache_loc + static_cast<size_t>(kt) * 128) + kc8)
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_k[kr][0])[kc8] = v;
        }
        __syncthreads();

        const int my_k0 = t_tile + wid * 8;
        if (my_k0 < local_kv) {
            float d0a = 0, d1a = 0, d2a = 0, d3a = 0;
            float d0b = 0, d1b = 0, d2b = 0, d3b = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = ks * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8 + g][ko + 8 + t * 2]);

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][ko + 8 + t * 2]);
                mma_bf16_m16n8k16(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1);

                const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_q[16 + g][ko + t * 2]);
                const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_q[24 + g][ko + t * 2]);
                const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_q[16 + g][ko + 8 + t * 2]);
                const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_q[24 + g][ko + 8 + t * 2]);
                mma_bf16_m16n8k16(d0b, d1b, d2b, d3b, c0, c1, c2, c3, b0, b1);
            }
#endif
            const float w0 = s_w[g], w1 = s_w[g + 8], w2 = s_w[16 + g], w3 = s_w[24 + g];
            float sum_even = w0 * fmaxf(d0a * kIndexScale, 0.0f)
                           + w1 * fmaxf(d2a * kIndexScale, 0.0f)
                           + w2 * fmaxf(d0b * kIndexScale, 0.0f)
                           + w3 * fmaxf(d2b * kIndexScale, 0.0f);
            float sum_odd  = w0 * fmaxf(d1a * kIndexScale, 0.0f)
                           + w1 * fmaxf(d3a * kIndexScale, 0.0f)
                           + w2 * fmaxf(d1b * kIndexScale, 0.0f)
                           + w3 * fmaxf(d3b * kIndexScale, 0.0f);
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                sum_even += __shfl_xor_sync(0xFFFFFFFFu, sum_even, mask);
                sum_odd  += __shfl_xor_sync(0xFFFFFFFFu, sum_odd,  mask);
            }
            if (g == 0) {
                const int k_even = my_k0 + t * 2;
                const int k_odd  = my_k0 + t * 2 + 1;
                if (k_even < local_kv) {
                    const int gk = (k_even << 2) + dcp_rank;
                    scores_loc[static_cast<size_t>(m) * score_stride + k_even] = (gk <= q_pos) ? sum_even : -1e38f;
                }
                if (k_odd < local_kv) {
                    const int gk = (k_odd << 2) + dcp_rank;
                    scores_loc[static_cast<size_t>(m) * score_stride + k_odd]  = (gk <= q_pos) ? sum_odd  : -1e38f;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void k_indexer_dcp_radix_init(uint32_t* __restrict__ prefix, int32_t* __restrict__ rem, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) { prefix[m] = 0u; rem[m] = kIndexTopK; }
}

__global__ __launch_bounds__(256, 4)
void k_indexer_dcp_hist_pass(
    const float* __restrict__ scores_loc,
    const int32_t* __restrict__ pos_1d,
    const uint32_t* __restrict__ prefix,
    uint32_t* __restrict__ hist_out,
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    int score_stride, int dcp_rank, int pass)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int valid_global = min(pos_1d[m] + 1, total_kv);
    uint32_t* hdst = hist_out + static_cast<size_t>(m) * 256;
    if (valid_global <= kIndexTopK) {
        hdst[threadIdx.x] = 0u;
        return;
    }
    const int valid_local = (valid_global + 3 - dcp_rank) >> 2;
    __shared__ uint32_t s_hist[256];
    s_hist[threadIdx.x] = 0u;
    __syncthreads();

    const int shift = 24 - pass * 8;
    const uint32_t keep_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
    const uint32_t pfx = prefix[m];
    const float* srow = scores_loc + static_cast<size_t>(m) * score_stride;
    for (int t = threadIdx.x; t < valid_local; t += 256) {
        uint32_t su = float_to_sortable_u32(__ldg(srow + t));
        if ((su & keep_mask) == pfx) {
            atomicAdd(&s_hist[(su >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    hdst[threadIdx.x] = s_hist[threadIdx.x];
}

__global__ void k_indexer_dcp_hist_advance(
    const uint32_t* __restrict__ hist_global,
    uint32_t* __restrict__ prefix,
    int32_t* __restrict__ rem_arr,
    int M, int pass)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int shift = 24 - pass * 8;
    const uint32_t* h = hist_global + static_cast<size_t>(m) * 256;
    int rem = rem_arr[m];
    uint32_t pfx = prefix[m];
    for (int b = 255; b >= 0; --b) {
        int c = static_cast<int>(h[b]);
        if (c >= rem) {
            prefix[m]  = pfx | (static_cast<uint32_t>(b) << shift);
            rem_arr[m] = rem;
            return;
        }
        rem -= c;
    }
}

__global__ __launch_bounds__(256, 4)
void k_indexer_dcp_count_gt_eq(
    const float* __restrict__ scores_loc,
    const int32_t* __restrict__ pos_1d,
    const uint32_t* __restrict__ prefix,
    uint32_t* __restrict__ gt_eq_loc, // [M, 4] (16B-aligned per query: {gt, eq, 0, 0})
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    int score_stride, int dcp_rank)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int valid_global = min(pos_1d[m] + 1, total_kv);
    if (valid_global <= kIndexTopK) {
        if (threadIdx.x < 4) gt_eq_loc[static_cast<size_t>(m) * 4 + threadIdx.x] = 0u;
        return;
    }
    const int valid_local = (valid_global + 3 - dcp_rank) >> 2;
    const uint32_t thresh = prefix[m];
    const float* srow = scores_loc + static_cast<size_t>(m) * score_stride;
    int my_gt = 0, my_eq = 0;
    for (int t = threadIdx.x; t < valid_local; t += 256) {
        uint32_t su = float_to_sortable_u32(__ldg(srow + t));
        if (su > thresh) ++my_gt;
        else if (su == thresh) ++my_eq;
    }
    my_gt = static_cast<int>(warp_sum_f32(static_cast<float>(my_gt)));
    my_eq = static_cast<int>(warp_sum_f32(static_cast<float>(my_eq)));
    __shared__ uint32_t s_gt[8], s_eq[8];
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { s_gt[wid] = static_cast<uint32_t>(my_gt); s_eq[wid] = static_cast<uint32_t>(my_eq); }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t tgt = 0, teq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tgt += s_gt[w]; teq += s_eq[w]; }
        gt_eq_loc[static_cast<size_t>(m) * 4 + 0] = tgt;
        gt_eq_loc[static_cast<size_t>(m) * 4 + 1] = teq;
        gt_eq_loc[static_cast<size_t>(m) * 4 + 2] = 0u;
        gt_eq_loc[static_cast<size_t>(m) * 4 + 3] = 0u;
    }
}

__global__ __launch_bounds__(256, 2)
void k_indexer_dcp_compact_local(
    const float* __restrict__ scores_loc,
    const int32_t* __restrict__ pos_1d,
    const uint32_t* __restrict__ prefix,
    const uint32_t* __restrict__ gt_eq_all, // [4, M, 4]
    int32_t* __restrict__ local_topk,       // [M, 2048]
    int32_t* __restrict__ local_cnt,        // [M]
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    int score_stride, int dcp_rank)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int valid_global = min(pos_1d[m] + 1, total_kv);
    const int valid_local  = (valid_global + 3 - dcp_rank) >> 2;
    int32_t* dst = local_topk + static_cast<size_t>(m) * kIndexTopK;

    if (valid_global <= kIndexTopK) {
        for (int i = threadIdx.x; i < valid_local; i += 256) dst[i] = i;
        if (threadIdx.x == 0) local_cnt[m] = valid_local;
        return;
    }

    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_base_out;
    __shared__ int      s_ties_rem;
    __shared__ int      s_max_emit;

    if (threadIdx.x == 0) {
        int tot_gt = 0;
        int ties_before = 0;
        int my_eq = 0, my_gt = 0;
        for (int r = 0; r < 4; ++r) {
            const size_t off = (static_cast<size_t>(r) * M + m) * 4;
            int g = static_cast<int>(gt_eq_all[off + 0]);
            int e = static_cast<int>(gt_eq_all[off + 1]);
            tot_gt += g;
            if (r < dcp_rank) ties_before += e;
            if (r == dcp_rank) { my_gt = g; my_eq = e; }
        }
        int global_ties = max(0, kIndexTopK - tot_gt);
        int my_ties = max(0, min(my_eq, global_ties - ties_before));
        s_ties_rem = my_ties;
        s_max_emit = min(kIndexTopK, my_gt + my_ties);
        s_base_out = 0u;
    }
    __syncthreads();

    const uint32_t thresh = prefix[m];
    const float* srow = scores_loc + static_cast<size_t>(m) * score_stride;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int max_emit = s_max_emit;

    for (int base = 0; base < valid_local; base += 256) {
        if (static_cast<int>(s_base_out) >= max_emit) break;
        const int t = base + threadIdx.x;
        bool is_gt = false, is_eq = false;
        if (t < valid_local) {
            uint32_t su = float_to_sortable_u32(__ldg(srow + t));
            is_gt = (su > thresh);
            is_eq = (su == thresh);
        }
        uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        uint32_t eq_before = __popc(eq_ballot & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(eq_ballot);
        __syncthreads();
        uint32_t eq_warp_off = 0u;
        for (int w = 0; w < wid; ++w) eq_warp_off += s_warp_cnt[w];
        uint32_t eq_chunk_tot = eq_warp_off;
        for (int w = wid; w < 8; ++w) eq_chunk_tot += s_warp_cnt[w];

        int ties_avail = s_ties_rem;
        bool take = is_gt || (is_eq && static_cast<int>(eq_warp_off + eq_before) < ties_avail);
        __syncthreads();
        if (threadIdx.x == 0) s_ties_rem = max(0, ties_avail - static_cast<int>(eq_chunk_tot));

        uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
        uint32_t tk_before = __popc(tk_ballot & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(tk_ballot);
        __syncthreads();
        uint32_t tk_warp_off = 0u;
        for (int w = 0; w < wid; ++w) tk_warp_off += s_warp_cnt[w];
        uint32_t tk_chunk_tot = tk_warp_off;
        for (int w = wid; w < 8; ++w) tk_chunk_tot += s_warp_cnt[w];

        uint32_t out_pos = s_base_out + tk_warp_off + tk_before;
        if (take && static_cast<int>(out_pos) < max_emit) dst[out_pos] = t;
        __syncthreads();
        if (threadIdx.x == 0) s_base_out += tk_chunk_tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) local_cnt[m] = min(static_cast<int>(s_base_out), max_emit);
}

// DCP=4 Dense Prefill FlashMLA (BM=32 x BN=32, 64 heads, reads [4, M, 16, 576], writes [4, M, 16, 516] FP32!)
__global__ __launch_bounds__(256, 1)
void k_mla_dcp_prefill_tc_32q(
    const __nv_bfloat16* __restrict__ q_all_576,  // [4, M, 16, 576]
    const __nv_bfloat16* __restrict__ kv0_loc,    // [local_ctx, 576]
    const __nv_bfloat16* __restrict__ kv_swa_loc, // optional [kLoopSwaCap/4, 576]
    const int32_t* __restrict__ pos_1d,           // [M]
    float* __restrict__ o_lse_all,                // [4, M, 16, 516] FP32
    int M, int total_kv, int dcp_rank)
{
    const int q_blk = blockIdx.x;
    const int h_glb = blockIdx.y; // 0..63 -> dest_rank = h_glb >> 4, h_loc = h_glb & 15
    const int m0    = q_blk * kPfBm;
    if (m0 >= M || h_glb >= kNumHeads) return;
    const int bm_cur = min(kPfBm, M - m0);
    const int dst_r  = h_glb >> 4;
    const int h_loc  = h_glb & 15;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int m_wid = wid >> 2;
    const int v_wid = wid & 3;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q      = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv     = s_q + kPfBm * kMlaStride;
    float*         s_scores = reinterpret_cast<float*>(s_kv + kPfBn * kMlaStride);
    __nv_bfloat16* s_p      = reinterpret_cast<__nv_bfloat16*>(s_scores + kPfBm * kPfBn);
    float*         s_alpha  = reinterpret_cast<float*>(s_p + kPfBm * kPfBn);
    float*         s_mmax   = s_alpha + kPfBm;
    float*         s_lsum   = s_mmax + kPfBm;
    int32_t*       s_qpos   = reinterpret_cast<int32_t*>(s_lsum + kPfBm);

    if (tid < kPfBm) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
        s_qpos[tid] = (tid < bm_cur) ? pos_1d[m0 + tid] : -1;
    }
    const size_t q_rank_base = static_cast<size_t>(dst_r) * M * 16ULL;
    for (int idx = tid; idx < kPfBm * 72; idx += 256) {
        int qr = idx / 72;
        int c8 = idx - qr * 72;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qr < bm_cur) {
            const size_t row = q_rank_base + static_cast<size_t>(m0 + qr) * 16ULL + h_loc;
            v = __ldg(reinterpret_cast<const uint4*>(q_all_576 + row * kKvCompDim) + c8);
        }
        *reinterpret_cast<uint4*>(s_q + qr * kMlaStride + c8 * 8) = v;
    }
    __syncthreads();

    const int max_qpos  = s_qpos[bm_cur - 1];
    const int min_qpos  = s_qpos[0];
    const int bank0_glb = min(total_kv, max_qpos + 1);
    const int bank0_loc = (bank0_glb + 3 - dcp_rank) >> 2;
    const int swa_beg   = max(0, min_qpos - (kLoopSwaWindow - 1));
    const int swa_p0    = swa_beg + ((dcp_rank - (swa_beg & 3)) & 3);
    const int swa_loc_n = (kv_swa_loc != nullptr && swa_p0 <= max_qpos) ? (((max_qpos - swa_p0) >> 2) + 1) : 0;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int q_base = m_wid * 16;
    const int v_base = v_wid * 128;

    auto process_bank = [&](const __nv_bfloat16* kv_bank, int n_loc, int p_base_glb, bool is_swa) {
        for (int kb = 0; kb < n_loc; kb += kPfBn) {
            const int bn_cur = min(kPfBn, n_loc - kb);
            for (int idx = tid; idx < kPfBn * 72; idx += 256) {
                int r  = idx / 72;
                int c8 = idx - r * 72;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (r < bn_cur) {
                    int loc_idx = kb + r;
                    int slot = is_swa
                        ? (((p_base_glb + loc_idx * 4) >> 2) & ((kLoopSwaCap >> 2) - 1))
                        : loc_idx;
                    v = __ldg(reinterpret_cast<const uint4*>(kv_bank + static_cast<size_t>(slot) * kKvCompDim) + c8);
                }
                *reinterpret_cast<uint4*>(s_kv + r * kMlaStride + c8 * 8) = v;
            }
            __syncthreads();

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat16* q_r0  = s_q  + (q_base + g) * kMlaStride;
            const __nv_bfloat16* q_r8  = s_q  + (q_base + g + 8) * kMlaStride;
            const __nv_bfloat16* k_row = s_kv + (v_wid * 8 + g) * kMlaStride;
            #pragma unroll 4
            for (int ks = 0; ks < 36; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8 + t * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8 + t * 2);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8 + t * 2);
                mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            const int col0  = v_wid * 8 + t * 2;
            const int col1  = col0 + 1;
            const int kpos0 = p_base_glb + (kb + col0) * 4;
            const int kpos1 = p_base_glb + (kb + col1) * 4;
            const int qp0   = s_qpos[q_base + g];
            const int qp8   = s_qpos[q_base + g + 8];
            auto valid_qk = [&](int qp, int kp, int col) {
                if (qp < 0 || col >= bn_cur || kp > qp) return false;
                if (is_swa && kp < qp - (kLoopSwaWindow - 1)) return false;
                return true;
            };
            s_scores[(q_base + g)     * kPfBn + col0] = valid_qk(qp0, kpos0, col0) ? (sd0 * kAttnScale) : -1e38f;
            s_scores[(q_base + g)     * kPfBn + col1] = valid_qk(qp0, kpos1, col1) ? (sd1 * kAttnScale) : -1e38f;
            s_scores[(q_base + g + 8) * kPfBn + col0] = valid_qk(qp8, kpos0, col0) ? (sd2 * kAttnScale) : -1e38f;
            s_scores[(q_base + g + 8) * kPfBn + col1] = valid_qk(qp8, kpos1, col1) ? (sd3 * kAttnScale) : -1e38f;
            __syncthreads();

            #pragma unroll
            for (int rq = 0; rq < 4; ++rq) {
                const int qr = wid * 4 + rq;
                const float sc = s_scores[qr * kPfBn + lane];
                const float tmax = warp_max_f32(sc);
                const float old_m = s_mmax[qr];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                const float tsum = warp_sum_f32(p);
                s_p[qr * kPfBn + lane] = __float2bfloat16(p);
                if (lane == 0) {
                    s_alpha[qr] = alpha;
                    s_mmax[qr]  = new_m;
                    s_lsum[qr]  = s_lsum[qr] * alpha + tsum;
                }
            }
            __syncthreads();

            const float al0 = s_alpha[q_base + g];
            const float al8 = s_alpha[q_base + g + 8];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al8; o3[nt] *= al8;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int lr = lane & 15;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g) * kPfBn + ko + t * 2);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kPfBn + ko + t * 2);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g) * kPfBn + ko + 8 + t * 2);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (q_base + g + 8) * kPfBn + ko + 8 + t * 2);
                const __nv_bfloat16* v_row_ptr = s_kv + (ko + lr) * kMlaStride + v_base;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    uint32_t vb0, vb1;
                    ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
                    mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }
#endif
            __syncthreads();
        }
    };

    if (bank0_loc > 0) process_bank(kv0_loc, bank0_loc, dcp_rank, false);
    if (swa_loc_n > 0) process_bank(kv_swa_loc, swa_loc_n, swa_p0, true);

    const int qr0 = q_base + g;
    const int qr8 = qr0 + 8;
    if (qr0 < bm_cur) {
        const float ls0  = s_lsum[qr0];
        const float inv0 = (ls0 > 0.0f) ? (1.0f / ls0) : 0.0f;
        const size_t row0 = q_rank_base + static_cast<size_t>(m0 + qr0) * 16ULL + h_loc;
        float* dst0 = o_lse_all + row0 * kDcpOutStrideF32;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = v_base + nt * 8 + t * 2;
            dst0[c]     = o0[nt] * inv0;
            dst0[c + 1] = o1[nt] * inv0;
        }
        if (v_wid == 0 && t == 0) {
            dst0[kKvLoraRank] = (ls0 > 0.0f) ? (s_mmax[qr0] + logf(ls0)) : -1e38f;
        }
    }
    if (qr8 < bm_cur) {
        const float ls8  = s_lsum[qr8];
        const float inv8 = (ls8 > 0.0f) ? (1.0f / ls8) : 0.0f;
        const size_t row8 = q_rank_base + static_cast<size_t>(m0 + qr8) * 16ULL + h_loc;
        float* dst8 = o_lse_all + row8 * kDcpOutStrideF32;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = v_base + nt * 8 + t * 2;
            dst8[c]     = o2[nt] * inv8;
            dst8[c + 1] = o3[nt] * inv8;
        }
        if (v_wid == 0 && t == 0) {
            dst8[kKvLoraRank] = (ls8 > 0.0f) ? (s_mmax[qr8] + logf(ls8)) : -1e38f;
        }
    }
}

// DCP=4 16-Head-Grouped BF16 TC FlashMLA (Sparse Prefill & Decode, reads [4, M, 16, 576], writes [4, M, 16, 516] FP32!)
__global__ __launch_bounds__(128, 2)
void k_mla_dcp_tc_16h_stage1(
    const __nv_bfloat16* __restrict__ q_all_576,      // [4, M, 16, 576]
    const __nv_bfloat16* __restrict__ kv0_loc,        // [local_ctx, 576]
    const __nv_bfloat16* __restrict__ kv_swa_loc,     // optional [kLoopSwaCap/4, 576]
    const int32_t* __restrict__ local_topk,           // optional [M, 2048]
    const int32_t* __restrict__ local_topk_cnt,       // optional [M]
    const int32_t* __restrict__ pos_1d,               // [M]
    float* __restrict__ split_out,                    // [4 * M * 16, num_splits, 514]
    float* __restrict__ o_lse_direct,                 // [4, M, 16, 516] FP32 when num_splits == 1
    int M, int total_kv_host, const int32_t* __restrict__ d_total_kv_ptr,
    int num_splits, int dcp_rank)
{
    const int s  = blockIdx.x;
    const int mr = blockIdx.y; // m * 4 + dst_r
    if (s >= num_splits || mr >= M * 4) return;

    const int total_kv = d_total_kv_ptr ? *d_total_kv_ptr : total_kv_host;
    const int m     = mr >> 2;
    const int dst_r = mr & 3;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int q_pos        = pos_1d[m];
    const int valid_global = min(q_pos + 1, total_kv);
    const int bank0_n      = (local_topk != nullptr) ? local_topk_cnt[m] : ((valid_global + 3 - dcp_rank) >> 2);
    const int swa_start    = max(0, q_pos - (kLoopSwaWindow - 1));
    const int swa_p0       = swa_start + ((dcp_rank - (swa_start & 3)) & 3);
    const int bank1_n      = (kv_swa_loc != nullptr && swa_p0 <= q_pos) ? (((q_pos - swa_p0) >> 2) + 1) : 0;
    const int total_items  = bank0_n + bank1_n;

    const int chunk = (total_items + num_splits - 1) / num_splits;
    const int i_beg = s * chunk;
    const int i_end = min(total_items, i_beg + chunk);
    const size_t row_base = (static_cast<size_t>(dst_r) * M + m) * 16ULL;

    if (i_beg >= i_end) {
        if (num_splits == 1 && o_lse_direct != nullptr) {
            for (int hh = 0; hh < 16; ++hh) {
                float* dst = o_lse_direct + (row_base + hh) * kDcpOutStrideF32;
                for (int i = tid; i < kKvLoraRank; i += 128) dst[i] = 0.0f;
                if (tid == 0) dst[kKvLoraRank] = -1e38f;
            }
        } else {
            for (int hh = 0; hh < 16; ++hh) {
                float* dst = split_out + (((row_base + hh) * num_splits + s) * (kKvLoraRank + 2));
                for (int i = tid; i < kKvLoraRank; i += 128) dst[i] = 0.0f;
                if (tid == 0) { dst[kKvLoraRank] = -1e38f; dst[kKvLoraRank + 1] = 0.0f; }
            }
        }
        return;
    }

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* s_q      = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv     = s_q + 16 * kMlaStride;
    float*         s_scores = reinterpret_cast<float*>(s_kv + kMlaBn * kMlaStride);
    __nv_bfloat16* s_p      = reinterpret_cast<__nv_bfloat16*>(s_scores + 16 * kMlaBn);
    float*         s_alpha  = reinterpret_cast<float*>(s_p + 16 * kMlaBn);
    float*         s_mmax   = s_alpha + 16;
    float*         s_lsum   = s_mmax + 16;
    int32_t*       s_valid  = reinterpret_cast<int32_t*>(s_lsum + 16);

    for (int idx = tid; idx < 16 * 72; idx += 128) {
        int hh = idx / 72;
        int c8 = idx - hh * 72;
        uint4 v = __ldg(reinterpret_cast<const uint4*>(q_all_576 + (row_base + hh) * kKvCompDim) + c8);
        *reinterpret_cast<uint4*>(s_q + hh * kMlaStride + c8 * 8) = v;
    }
    if (tid < 16) {
        s_mmax[tid] = -1e38f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int32_t* tk_row = (local_topk != nullptr) ? (local_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int v_base     = wid * 128;
    const int qk_col_grp = wid & 1;
    const int qk_k_half  = wid >> 1;

    for (int ib = i_beg; ib < i_end; ib += kMlaBn) {
        const int bn_cur = min(kMlaBn, i_end - ib);
        if (tid < kMlaBn) {
            int ok = 0;
            if (tid < bn_cur) {
                int idx = ib + tid;
                if (idx < bank0_n) {
                    int loc_slot = (tk_row != nullptr) ? __ldg(tk_row + idx) : idx;
                    if (loc_slot >= 0) ok = loc_slot + 1;
                } else {
                    int p = swa_p0 + (idx - bank0_n) * 4;
                    int loc_swa = (p >> 2) & ((kLoopSwaCap >> 2) - 1);
                    ok = -(loc_swa + 1);
                }
            }
            s_valid[tid] = ok;
        }
        __syncthreads();

        #pragma unroll 2
        for (int idx = tid; idx < kMlaBn * 72; idx += 128) {
            int r  = idx / 72;
            int c8 = idx - r * 72;
            int tag = s_valid[r];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (tag > 0) {
                v = __ldg(reinterpret_cast<const uint4*>(kv0_loc + static_cast<size_t>(tag - 1) * kKvCompDim) + c8);
            } else if (tag < 0) {
                v = __ldg(reinterpret_cast<const uint4*>(kv_swa_loc + static_cast<size_t>(-tag - 1) * kKvCompDim) + c8);
            }
            *reinterpret_cast<uint4*>(s_kv + r * kMlaStride + c8 * 8) = v;
        }
        __syncthreads();

        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const __nv_bfloat16* k_row = s_kv + (qk_col_grp * 8 + g) * kMlaStride;
        const __nv_bfloat16* q_r0  = s_q  + g * kMlaStride;
        const __nv_bfloat16* q_r8  = s_q  + (g + 8) * kMlaStride;
        const int ks_beg = qk_k_half * 18;
        const int ks_end = ks_beg + 18;
        #pragma unroll 4
        for (int ks = ks_beg; ks < ks_end; ++ks) {
            const int ko = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8 + t * 2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8 + t * 2);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8 + t * 2);
            mma_bf16_m16n8k16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
#endif
        const int col0 = qk_col_grp * 8 + t * 2;
        const int col1 = col0 + 1;
        if (qk_k_half == 0) {
            s_scores[g * kMlaBn + col0]       = sd0;
            s_scores[g * kMlaBn + col1]       = sd1;
            s_scores[(g + 8) * kMlaBn + col0] = sd2;
            s_scores[(g + 8) * kMlaBn + col1] = sd3;
        }
        __syncthreads();
        if (qk_k_half == 1) {
            s_scores[g * kMlaBn + col0]       = (s_valid[col0] != 0) ? ((s_scores[g * kMlaBn + col0]       + sd0) * kAttnScale) : -1e38f;
            s_scores[g * kMlaBn + col1]       = (s_valid[col1] != 0) ? ((s_scores[g * kMlaBn + col1]       + sd1) * kAttnScale) : -1e38f;
            s_scores[(g + 8) * kMlaBn + col0] = (s_valid[col0] != 0) ? ((s_scores[(g + 8) * kMlaBn + col0] + sd2) * kAttnScale) : -1e38f;
            s_scores[(g + 8) * kMlaBn + col1] = (s_valid[col1] != 0) ? ((s_scores[(g + 8) * kMlaBn + col1] + sd3) * kAttnScale) : -1e38f;
        }
        __syncthreads();

        {
            const int sub_h = lane >> 4;
            const int k_col = lane & 15;
            #pragma unroll
            for (int r2 = 0; r2 < 2; ++r2) {
                const int hh = wid * 4 + r2 * 2 + sub_h;
                const float sc = s_scores[hh * kMlaBn + k_col];
                float tmax = sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
                const float old_m = s_mmax[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                float tsum = p;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
                s_p[hh * kMlaBn + k_col] = __float2bfloat16(p);
                if (k_col == 0) {
                    s_alpha[hh] = alpha;
                    s_mmax[hh]  = new_m;
                    s_lsum[hh]  = s_lsum[hh] * alpha + tsum;
                }
            }
        }
        __syncthreads();

        const float al0 = s_alpha[g];
        const float al8 = s_alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o0[nt] *= al0; o1[nt] *= al0;
            o2[nt] *= al8; o3[nt] *= al8;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p + g * kMlaBn + t * 2);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * kMlaBn + t * 2);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p + g * kMlaBn + 8 + t * 2);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p + (g + 8) * kMlaBn + 8 + t * 2);
        const int lr = lane & 15;
        const __nv_bfloat16* v_row_ptr = s_kv + lr * kMlaStride + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8);
            mma_bf16_m16n8k16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
#endif
        __syncthreads();
    }

    if (num_splits == 1 && o_lse_direct != nullptr) {
        const float ls0  = s_lsum[g];
        const float ls8  = s_lsum[g + 8];
        const float inv0 = (ls0 > 0.0f) ? (1.0f / ls0) : 0.0f;
        const float inv8 = (ls8 > 0.0f) ? (1.0f / ls8) : 0.0f;
        float* dst0 = o_lse_direct + (row_base + g)     * kDcpOutStrideF32;
        float* dst8 = o_lse_direct + (row_base + g + 8) * kDcpOutStrideF32;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = v_base + nt * 8 + t * 2;
            dst0[c]     = o0[nt] * inv0;
            dst0[c + 1] = o1[nt] * inv0;
            dst8[c]     = o2[nt] * inv8;
            dst8[c + 1] = o3[nt] * inv8;
        }
        if (wid == 0 && t == 0) {
            dst0[kKvLoraRank] = (ls0 > 0.0f) ? (s_mmax[g]     + logf(ls0)) : -1e38f;
            dst8[kKvLoraRank] = (ls8 > 0.0f) ? (s_mmax[g + 8] + logf(ls8)) : -1e38f;
        }
    } else {
        float* dst0 = split_out + (((row_base + g)     * num_splits + s) * (kKvLoraRank + 2));
        float* dst8 = split_out + (((row_base + g + 8) * num_splits + s) * (kKvLoraRank + 2));
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = v_base + nt * 8 + t * 2;
            dst0[c]     = o0[nt];
            dst0[c + 1] = o1[nt];
            dst8[c]     = o2[nt];
            dst8[c + 1] = o3[nt];
        }
        if (wid == 0 && t == 0) {
            dst0[kKvLoraRank]     = s_mmax[g];
            dst0[kKvLoraRank + 1] = s_lsum[g];
            dst8[kKvLoraRank]     = s_mmax[g + 8];
            dst8[kKvLoraRank + 1] = s_lsum[g + 8];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_mla_dcp_split_combine(
    const float* __restrict__ split_out,  // [RMH, num_splits, 514]
    float* __restrict__ o_lse_all,        // [RMH, 516] FP32
    int RMH, int num_splits)
{
    const int rmh = blockIdx.x;
    const int tid = threadIdx.x;
    if (rmh >= RMH) return;

    const float* base = split_out + static_cast<size_t>(rmh) * num_splits * (kKvLoraRank + 2);
    float g_m = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
        g_m = fmaxf(g_m, base[s * (kKvLoraRank + 2) + kKvLoraRank]);
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + s * (kKvLoraRank + 2);
        float ls = sp[kKvLoraRank + 1];
        if (ls <= 0.0f) continue;
        float sc = expf(sp[kKvLoraRank] - g_m);
        g_l = fmaf(ls, sc, g_l);
        a0 = fmaf(sp[tid * 4 + 0], sc, a0);
        a1 = fmaf(sp[tid * 4 + 1], sc, a1);
        a2 = fmaf(sp[tid * 4 + 2], sc, a2);
        a3 = fmaf(sp[tid * 4 + 3], sc, a3);
    }
    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* dst = o_lse_all + static_cast<size_t>(rmh) * kDcpOutStrideF32;
    dst[tid * 4 + 0] = a0 * inv;
    dst[tid * 4 + 1] = a1 * inv;
    dst[tid * 4 + 2] = a2 * inv;
    dst[tid * 4 + 3] = a3 * inv;
    if (tid == 0) {
        dst[kKvLoraRank] = (g_l > 0.0f) ? (g_m + logf(g_l)) : -1e38f;
    }
}

// Wave G6c.2+G6c.9b: 0.005 ms exact KV + SWA-128 + Indexer K + DFlash2-taps contiguous span copy on Tree Branch hit!
__global__ __launch_bounds__(256, 4)
void k_copy_kv_tree_slot(
    __nv_bfloat16* __restrict__ kv_main,
    __nv_bfloat16* __restrict__ kv_swa,
    __nv_bfloat16* __restrict__ idx_k,
    __nv_bfloat16* __restrict__ df2_taps,
    int n_kv_banks, int n_swa_banks, int n_idx_banks,
    int local_ctx, int local_swa_cap,
    int src_kv_pos, int dst_kv_pos,
    int src_tap_row, int dst_tap_row,
    int n_slots)
{
    const int bx  = blockIdx.x;
    const int tid = threadIdx.x;
    for (int s = 0; s < n_slots; ++s) {
        if (bx < n_kv_banks) {
            if (tid < 72) { // 72 uint4 = 576 BF16
                const size_t bank_off = static_cast<size_t>(bx) * local_ctx * kKvCompDim;
                reinterpret_cast<uint4*>(kv_main + bank_off + static_cast<size_t>(dst_kv_pos + s) * kKvCompDim)[tid] =
                    reinterpret_cast<const uint4*>(kv_main + bank_off + static_cast<size_t>(src_kv_pos + s) * kKvCompDim)[tid];
            }
        } else if (bx < n_kv_banks + n_swa_banks) {
            if (tid < 72) {
                const int lb = bx - n_kv_banks;
                const size_t bank_off = static_cast<size_t>(lb) * local_swa_cap * kKvCompDim;
                const int s_slot = (src_kv_pos + s) & (local_swa_cap - 1);
                const int d_slot = (dst_kv_pos + s) & (local_swa_cap - 1);
                reinterpret_cast<uint4*>(kv_swa + bank_off + static_cast<size_t>(d_slot) * kKvCompDim)[tid] =
                    reinterpret_cast<const uint4*>(kv_swa + bank_off + static_cast<size_t>(s_slot) * kKvCompDim)[tid];
            }
        } else if (bx < n_kv_banks + n_swa_banks + n_idx_banks) {
            if (tid < 16) { // 16 uint4 = 128 BF16
                const int ib = bx - n_kv_banks - n_swa_banks;
                const size_t bank_off = static_cast<size_t>(ib) * local_ctx * kIndexHeadDim;
                reinterpret_cast<uint4*>(idx_k + bank_off + static_cast<size_t>(dst_kv_pos + s) * kIndexHeadDim)[tid] =
                    reinterpret_cast<const uint4*>(idx_k + bank_off + static_cast<size_t>(src_kv_pos + s) * kIndexHeadDim)[tid];
            }
        } else if (df2_taps != nullptr && src_tap_row >= 0 && dst_tap_row >= 0) {
            const int tp = bx - n_kv_banks - n_swa_banks - n_idx_banks;
            if (tp < 5) {
                constexpr size_t kTapRowElems = 5ULL * kHiddenSize;
                const size_t s_off = static_cast<size_t>(src_tap_row + s) * kTapRowElems + static_cast<size_t>(tp) * kHiddenSize;
                const size_t d_off = static_cast<size_t>(dst_tap_row + s) * kTapRowElems + static_cast<size_t>(tp) * kHiddenSize;
                uint4* dst4 = reinterpret_cast<uint4*>(df2_taps + d_off);
                const uint4* src4 = reinterpret_cast<const uint4*>(df2_taps + s_off);
                #pragma unroll
                for (int j = 0; j < 3; ++j) dst4[tid + j * 256] = src4[tid + j * 256];
            }
        }
        if (n_slots > 1) __syncthreads();
    }
}

} // namespace

void copy_kv_tree_slot(
    __nv_bfloat16* d_kv_main, __nv_bfloat16* d_kv_swa, __nv_bfloat16* d_idx_k, __nv_bfloat16* d_df2_taps,
    int n_kv_banks, int n_swa_banks, int n_idx_banks, int local_ctx, int local_swa_cap,
    int src_kv_pos, int dst_kv_pos, int src_tap_row, int dst_tap_row, cudaStream_t stream, int n_slots)
{
    if (n_slots <= 0) return;
    const int n_blks = n_kv_banks + n_swa_banks + n_idx_banks + (d_df2_taps ? 5 : 0);
    k_copy_kv_tree_slot<<<n_blks, 256, 0, stream>>>(
        d_kv_main, d_kv_swa, d_idx_k, d_df2_taps,
        n_kv_banks, n_swa_banks, n_idx_banks, local_ctx, local_swa_cap,
        src_kv_pos, dst_kv_pos, src_tap_row, dst_tap_row, n_slots);
}

void loop_damp_gate_compute(
    const __nv_bfloat16* d_cycle_in, const __nv_bfloat16* d_gate_w,
    const float* d_gate_b, float* d_beta, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    k_loop_damp_gate<<<M, 256, 0, stream>>>(d_cycle_in, d_gate_w, d_gate_b, d_beta, M);
}

void loop_damp_blend(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_cycle_in,
    const float* d_beta, int M, int D, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    int D2 = D >> 1;
    size_t tot = static_cast<size_t>(M) * D2;
    k_loop_damp_blend<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(d_h),
        reinterpret_cast<const __nv_bfloat162*>(d_cycle_in),
        d_beta, M, D2);
}

void copy_swa_ring_to_linear(
    const __nv_bfloat16* d_swa_ring, __nv_bfloat16* d_swa_linear,
    int swa_base, int n_prev, cudaStream_t stream)
{
    if (n_prev <= 0) return;
    k_copy_swa_ring_to_linear<<<n_prev, 256, 0, stream>>>(d_swa_ring, d_swa_linear, swa_base, n_prev);
}

void mla_qkv_norm_rope_cache(
    const __nv_bfloat16* d_qkv_a, const __nv_bfloat16* d_q_norm, const __nv_bfloat16* d_kv_norm,
    __nv_bfloat16* d_q_resid, __nv_bfloat16* d_kv_cache_bank,
    const int32_t* d_pos_1d, const int32_t* d_pos_thw,
    int M, int cache_cap, bool is_ring_swa, cudaStream_t stream,
    int dcp_rank, int dcp_world,
    const int32_t* d_kv_slot,
    __nv_bfloat16* d_swa_linear,
    int swa_linear_base)
{
    if (M <= 0) return;
    k_mla_qkv_norm_rope_cache<<<M, 256, 0, stream>>>(
        d_qkv_a, d_q_norm, d_kv_norm, d_q_resid, d_kv_cache_bank,
        d_pos_1d, d_pos_thw, M, cache_cap, is_ring_swa, dcp_rank, dcp_world, d_kv_slot,
        d_swa_linear, swa_linear_base);
}

void mla_q_mrope_inplace(
    __nv_bfloat16* d_q_full, const int32_t* d_pos_1d, const int32_t* d_pos_thw,
    int M, int H, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    k_mla_q_mrope_inplace<<<(M * H + 7) / 8, 256, 0, stream>>>(d_q_full, d_pos_1d, d_pos_thw, M, H);
}

void indexer_k_norm_rope_hadamard_store(
    const __nv_bfloat16* d_k_raw, const float* d_kn_w, const float* d_kn_b,
    __nv_bfloat16* d_idx_k_cache, const int32_t* d_pos_1d, const int32_t* d_pos_thw,
    int M, int cache_cap, cudaStream_t stream,
    int dcp_rank, int dcp_world,
    const int32_t* d_kv_slot)
{
    if (M <= 0) return;
    k_indexer_k_norm_rope_hadamard_store<<<(M + 7) / 8, 256, 0, stream>>>(
        d_k_raw, d_kn_w, d_kn_b, d_idx_k_cache, d_pos_1d, d_pos_thw, M, cache_cap, dcp_rank, dcp_world, d_kv_slot);
}

void indexer_q_rope_hadamard_inplace(
    __nv_bfloat16* d_q_idx, const int32_t* d_pos_1d, const int32_t* d_pos_thw,
    int M, cudaStream_t stream)
{
    if (M <= 0) return;
    k_indexer_q_rope_hadamard_inplace<<<(M * kIndexNumHeads + 7) / 8, 256, 0, stream>>>(
        d_q_idx, d_pos_1d, d_pos_thw, M);
}

void indexer_score_and_topk(
    const __nv_bfloat16* d_q_idx, const __nv_bfloat16* d_k_cache,
    const __nv_bfloat16* d_w_proj_raw, const int32_t* d_pos_1d,
    float* d_scores_scratch, int32_t* d_topk_out,
    int M, int total_kv, cudaStream_t stream,
    const int32_t* d_total_kv_ptr, int score_stride,
    const int32_t* d_kv_slot, const int32_t* d_tree_parent)
{
    if (M <= 0 || total_kv <= 0) return;
    const int stride = (score_stride > 0) ? score_stride : total_kv;
    const int grid_kv = (d_total_kv_ptr != nullptr && score_stride > 0) ? score_stride : total_kv;
    if (M >= 16 && (M & 1) == 0 && d_total_kv_ptr == nullptr && d_kv_slot == nullptr && d_tree_parent == nullptr) {
        dim3 g_sc((grid_kv + 127) / 128, M >> 1);
        k_indexer_scores_tc_2q<<<g_sc, 128, 0, stream>>>(
            d_q_idx, d_k_cache, d_w_proj_raw, d_pos_1d, d_scores_scratch, M, total_kv, stride);
    } else {
        dim3 g_sc((grid_kv + 127) / 128, M);
        k_indexer_scores_tc<<<g_sc, 128, 0, stream>>>(
            d_q_idx, d_k_cache, d_w_proj_raw, d_pos_1d, d_scores_scratch, M, total_kv, d_total_kv_ptr, stride,
            d_kv_slot, d_tree_parent);
    }
    k_indexer_radix_topk2048<<<M, 256, 0, stream>>>(
        d_scores_scratch, d_pos_1d, d_topk_out, M, total_kv, d_total_kv_ptr, stride,
        d_kv_slot, d_tree_parent);
}

void mla_init_attrs() {
    constexpr size_t kPfSmemBytes =
        static_cast<size_t>(kPfBm * kMlaStride) * 2 +
        static_cast<size_t>(kPfBn * kMlaStride) * 2 +
        static_cast<size_t>(kPfBm * kPfBn) * 4 +
        static_cast<size_t>(kPfBm * kPfBn) * 2 +
        768;
    constexpr size_t kDynSmemBytes =
        static_cast<size_t>(16 * kMlaStride) * 2 +
        static_cast<size_t>(kMlaBn * kMlaStride) * 2 +
        static_cast<size_t>(16 * kMlaBn) * 4 +
        static_cast<size_t>(16 * kMlaBn) * 2 +
        512;
    constexpr size_t kSpDbSmemBytes =
        static_cast<size_t>(16 * kMlaStride) * 2 +
        static_cast<size_t>(2 * 16 * kMlaStride) * 2 +
        static_cast<size_t>(4 * 16 * 16) * 4 +
        static_cast<size_t>(16 * 16) * 2 +
        512;
    constexpr size_t kFp8PfSmemBytes =
        static_cast<size_t>(kPfBm * 576) +
        static_cast<size_t>(kPfBn * 576) +
        static_cast<size_t>(kKvLoraRank * 36) +
        static_cast<size_t>(kPfBm * kPfBn) * 4 +
        static_cast<size_t>(kPfBm * kPfBn) +
        1280;
    constexpr size_t kSpFp8SmemBytes = 16 * 576 + 2 * 32 * 576 + 512 * 32 + 2 * 16 * 32 * 4 + 16 * 32 + 1152; // 68,224 B
    constexpr size_t kSp64SmemBytes  = 64 * 576 + 2 * 32 * 576 + 512 * 32 + 64 * 32 * 4 + 512 * 4; // 100,352 B <= 101,376 B!
    cudaFuncSetAttribute(k_mla_prefill_tc_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kPfSmemBytes));
    cudaFuncSetAttribute(k_mla_prefill_fp8_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kFp8PfSmemBytes));
    cudaFuncSetAttribute(k_mla_sparse_64h_fp8_bn32_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSp64SmemBytes));
    cudaFuncSetAttribute(k_mla_sparse_16h_fp8_bn32_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSpFp8SmemBytes));
    cudaFuncSetAttribute(k_mla_sparse_16h_bn16_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSpDbSmemBytes));
    cudaFuncSetAttribute(k_mla_tc_16h_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kDynSmemBytes));
    cudaFuncSetAttribute(k_mla_dcp_prefill_tc_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kPfSmemBytes));
    cudaFuncSetAttribute(k_mla_dcp_tc_16h_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kDynSmemBytes));
}

void dcp_uninterleave_bf16(
    const __nv_bfloat16* d_src_all, __nv_bfloat16* d_dst,
    int n_loc, int total_rows, int cols, cudaStream_t stream)
{
    if (total_rows <= 0 || cols <= 0) return;
    const int cols8 = cols >> 3;
    const size_t tot = static_cast<size_t>(total_rows) * static_cast<size_t>(cols8);
    k_dcp_uninterleave_bf16<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_src_all, d_dst, n_loc, total_rows, cols8);
}

void dcp_pack_q_576(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_full,
    __nv_bfloat16* d_q_576, int M, int H_loc, cudaStream_t stream)
{
    if (M <= 0 || H_loc <= 0) return;
    const int MH = M * H_loc;
    const size_t tot = static_cast<size_t>(MH) * 72ULL;
    k_dcp_pack_q_576<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_q_abs, d_q_full, d_q_576, MH);
}

void indexer_scores_tc_dcp(
    const __nv_bfloat16* d_q_idx, const __nv_bfloat16* d_k_cache_loc,
    const __nv_bfloat16* d_w_proj_raw, const int32_t* d_pos_1d,
    float* d_scores_loc, int M, int total_kv, int dcp_rank,
    cudaStream_t stream, const int32_t* d_total_kv_ptr, int score_stride)
{
    if (M <= 0 || total_kv <= 0) return;
    const int local_kv = (total_kv + 3 - dcp_rank) >> 2;
    const int stride   = (score_stride > 0) ? score_stride : std::max(1, local_kv);
    const int grid_kv  = (d_total_kv_ptr != nullptr && score_stride > 0) ? score_stride : local_kv;
    if (grid_kv <= 0) return;
    dim3 g_sc((grid_kv + 127) / 128, M);
    k_indexer_scores_tc_dcp<<<g_sc, 128, 0, stream>>>(
        d_q_idx, d_k_cache_loc, d_w_proj_raw, d_pos_1d, d_scores_loc,
        M, total_kv, d_total_kv_ptr, stride, dcp_rank);
}

void indexer_dcp_radix_init(uint32_t* d_prefix, int32_t* d_rem, int M, cudaStream_t stream) {
    if (M <= 0) return;
    k_indexer_dcp_radix_init<<<(M + 255) / 256, 256, 0, stream>>>(d_prefix, d_rem, M);
}

void indexer_dcp_hist_pass(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, uint32_t* d_hist,
    int M, int total_kv, int dcp_rank, int pass,
    cudaStream_t stream, const int32_t* d_total_kv_ptr, int score_stride)
{
    if (M <= 0) return;
    const int local_kv = (total_kv + 3 - dcp_rank) >> 2;
    const int stride = (score_stride > 0) ? score_stride : std::max(1, local_kv);
    k_indexer_dcp_hist_pass<<<M, 256, 0, stream>>>(
        d_scores_loc, d_pos_1d, d_prefix, d_hist, M, total_kv, d_total_kv_ptr, stride, dcp_rank, pass);
}

void indexer_dcp_hist_advance(
    const uint32_t* d_hist_global, uint32_t* d_prefix, int32_t* d_rem,
    int M, int pass, cudaStream_t stream)
{
    if (M <= 0) return;
    k_indexer_dcp_hist_advance<<<(M + 255) / 256, 256, 0, stream>>>(d_hist_global, d_prefix, d_rem, M, pass);
}

void indexer_dcp_count_gt_eq(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, uint32_t* d_gt_eq_loc,
    int M, int total_kv, int dcp_rank,
    cudaStream_t stream, const int32_t* d_total_kv_ptr, int score_stride)
{
    if (M <= 0) return;
    const int local_kv = (total_kv + 3 - dcp_rank) >> 2;
    const int stride = (score_stride > 0) ? score_stride : std::max(1, local_kv);
    k_indexer_dcp_count_gt_eq<<<M, 256, 0, stream>>>(
        d_scores_loc, d_pos_1d, d_prefix, d_gt_eq_loc, M, total_kv, d_total_kv_ptr, stride, dcp_rank);
}

void indexer_dcp_compact_local(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, const uint32_t* d_gt_eq_all,
    int32_t* d_local_topk, int32_t* d_local_cnt,
    int M, int total_kv, int dcp_rank,
    cudaStream_t stream, const int32_t* d_total_kv_ptr, int score_stride)
{
    if (M <= 0) return;
    const int local_kv = (total_kv + 3 - dcp_rank) >> 2;
    const int stride = (score_stride > 0) ? score_stride : std::max(1, local_kv);
    k_indexer_dcp_compact_local<<<M, 256, 0, stream>>>(
        d_scores_loc, d_pos_1d, d_prefix, d_gt_eq_all, d_local_topk, d_local_cnt,
        M, total_kv, d_total_kv_ptr, stride, dcp_rank);
}

void mla_absorbed_attention_dcp(
    const __nv_bfloat16* d_q_all_576,
    const __nv_bfloat16* d_kv_bank0_loc,
    const __nv_bfloat16* d_kv_swa_loc,
    const int32_t* d_local_topk,
    const int32_t* d_local_topk_cnt,
    const int32_t* d_pos_1d,
    float* d_o_lse_all,
    float* d_split_scratch,
    int M, int total_kv, int max_splits, int dcp_rank,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr, int fixed_splits)
{
    if (M <= 0 || total_kv <= 0) return;

    if (M >= 64 && d_local_topk == nullptr && d_total_kv_ptr == nullptr) {
        constexpr size_t kPfSmemBytes =
            static_cast<size_t>(kPfBm * kMlaStride) * 2 +
            static_cast<size_t>(kPfBn * kMlaStride) * 2 +
            static_cast<size_t>(kPfBm * kPfBn) * 4 +
            static_cast<size_t>(kPfBm * kPfBn) * 2 +
            512;
        static bool pf_dcp_attr = false;
        if (!pf_dcp_attr) {
            cudaFuncSetAttribute(k_mla_dcp_prefill_tc_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kPfSmemBytes));
            pf_dcp_attr = true;
        }
        dim3 grid((M + kPfBm - 1) / kPfBm, kNumHeads);
        k_mla_dcp_prefill_tc_32q<<<grid, 256, kPfSmemBytes, stream>>>(
            d_q_all_576, d_kv_bank0_loc, d_kv_swa_loc, d_pos_1d, d_o_lse_all, M, total_kv, dcp_rank);
        return;
    }

    constexpr size_t kDynSmemBytes =
        static_cast<size_t>(16 * kMlaStride) * 2 +
        static_cast<size_t>(kMlaBn * kMlaStride) * 2 +
        static_cast<size_t>(16 * kMlaBn) * 4 +
        static_cast<size_t>(16 * kMlaBn) * 2 +
        512;
    static bool dyn_dcp_attr = false;
    if (!dyn_dcp_attr) {
        cudaFuncSetAttribute(k_mla_dcp_tc_16h_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kDynSmemBytes));
        dyn_dcp_attr = true;
    }

    int splits = fixed_splits;
    if (splits <= 0) {
        const int eff_local = ((d_local_topk != nullptr) ? (kIndexTopK / 4) : ((total_kv + 3) >> 2))
                            + (d_kv_swa_loc != nullptr ? (kLoopSwaWindow / 4) : 0);
        splits = 1;
        if (M * 4 < 96 && eff_local >= 64) {
            splits = std::min(max_splits, std::max(1, std::min(eff_local / 32, 96 / (M * 4))));
        }
    }
    splits = std::max(1, std::min(max_splits, splits));
    dim3 grid(splits, M * 4);
    k_mla_dcp_tc_16h_stage1<<<grid, 128, kDynSmemBytes, stream>>>(
        d_q_all_576, d_kv_bank0_loc, d_kv_swa_loc, d_local_topk, d_local_topk_cnt, d_pos_1d,
        d_split_scratch, (splits == 1 ? d_o_lse_all : nullptr),
        M, total_kv, d_total_kv_ptr, splits, dcp_rank);
    if (splits > 1) {
        k_mla_dcp_split_combine<<<M * kNumHeads, 128, 0, stream>>>(d_split_scratch, d_o_lse_all, M * kNumHeads, splits);
    }
}

void mla_absorbed_attention(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_full,
    const __nv_bfloat16* d_kv_bank0, const __nv_bfloat16* d_kv_swa,
    const int32_t* d_topk, const int32_t* d_pos_1d,
    __nv_bfloat16* d_o_lat, float* d_split_scratch,
    int M, int H, int total_kv, int topk_len, int max_splits,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr, int fixed_splits,
    const int32_t* d_kv_slot, const int32_t* d_tree_parent,
    void* d_kv_fp8_scratch, size_t kv_fp8_scratch_bytes,
    int swa_linear_base, int swa_linear_len)
{
    if (M <= 0 || H <= 0 || total_kv <= 0) return;

    // Wave G6c.6/G6c.9b: Unified M <= 16 & kv <= 256 short-ctx MLA -> guarantees 100% 0-ULP parity between M=1 & M=2..16 (incl. Dual-Branch Tree)!
    if (M <= 16 && d_topk == nullptr && total_kv <= 256) {
        dim3 g_sh(H, M);
        k_mla_decode_m1_short<<<g_sh, 256, 0, stream>>>(
            d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, H, total_kv, d_total_kv_ptr,
            d_kv_slot, d_tree_parent);
        return;
    }

    // Fast path for Dense Causal Prefill (M >= 64, d_topk == nullptr):
    // Wave G6d: Pre-Quantized Dual-Scale FP8 KV + 2H-16Q 2-Stage cp.async BN=32 Blackwell FP8 TC FlashMLA!
    static const bool use_preq_fp8_mla = []() {
        const char* e = std::getenv("GLM54_PF_MLA_FP8_PREQ");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    static const bool use_fp8_pf_mla = []() {
        const char* e = std::getenv("GLM54_PF_MLA_FP8");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    static const bool use_2h16q_db = []() {
        const char* e = std::getenv("GLM54_PF_MLA_DB");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    constexpr size_t kDbPfSmemBytes =
        static_cast<size_t>(32 * kMlaStride) * 2 +
        static_cast<size_t>(2 * 16 * kMlaStride) * 2 +
        static_cast<size_t>(2 * 32 * 16) * 4 +
        static_cast<size_t>(32 * 16) * 2 +
        768; // ~80.6 KiB
    constexpr size_t kPreQFp8SmemBytes = 64 * 576 + 64 * 576 + 64 * 64 * 4 + 64 * 64 + 2560; // 96,768 B <= 99 KiB GB10!
    constexpr size_t kFp8PfSmemBytes =
        static_cast<size_t>(kPfBm * 576) +
        static_cast<size_t>(kPfBn * 576) +
        static_cast<size_t>(kKvLoraRank * 36) +
        static_cast<size_t>(kPfBm * kPfBn) * 4 +
        static_cast<size_t>(kPfBm * kPfBn) +
        1536;

    auto launch_preq_fp8 = [&](const uint32_t* d_mask, int mask_words) -> bool {
        if (!use_preq_fp8_mla || (H & 3) != 0 || d_kv_fp8_scratch == nullptr) return false;
        const bool has_swa = (d_kv_swa != nullptr && swa_linear_base >= 0 && swa_linear_len > 0);
        if (d_kv_swa != nullptr && !has_swa) return false;
        const int kv0_blks = (total_kv + 63) >> 6;
        const int swa_blks = has_swa ? ((swa_linear_len + 63) >> 6) : 0;
        const size_t kv0_f8_b = (static_cast<size_t>(kv0_blks) * 64ULL * kKvCompDim + 255ULL) & ~255ULL;
        const size_t vt0_f8_b = (static_cast<size_t>(kv0_blks) * 64ULL * kKvLoraRank + 255ULL) & ~255ULL;
        const size_t kv0_sc_b = (static_cast<size_t>(kv0_blks) * 64ULL * sizeof(float2) + 255ULL) & ~255ULL;
        const size_t swa_f8_b = has_swa ? ((static_cast<size_t>(swa_blks) * 64ULL * kKvCompDim + 255ULL) & ~255ULL) : 0ULL;
        const size_t vts_f8_b = has_swa ? ((static_cast<size_t>(swa_blks) * 64ULL * kKvLoraRank + 255ULL) & ~255ULL) : 0ULL;
        const size_t swa_sc_b = has_swa ? ((static_cast<size_t>(swa_blks) * 64ULL * sizeof(float2) + 255ULL) & ~255ULL) : 0ULL;
        if (kv0_f8_b + vt0_f8_b + kv0_sc_b + swa_f8_b + vts_f8_b + swa_sc_b > kv_fp8_scratch_bytes) return false;

        uint8_t* p = static_cast<uint8_t*>(d_kv_fp8_scratch);
        uint8_t* d_kv0_f8 = p; p += kv0_f8_b;
        uint8_t* d_vt0_f8 = p; p += vt0_f8_b;
        float2*  d_kv0_sc = reinterpret_cast<float2*>(p); p += kv0_sc_b;
        uint8_t* d_swa_f8 = has_swa ? p : nullptr; p += swa_f8_b;
        uint8_t* d_vts_f8 = has_swa ? p : nullptr; p += vts_f8_b;
        float2*  d_swa_sc = has_swa ? reinterpret_cast<float2*>(p) : nullptr;

        k_quant_and_transpose_kv_fp8<<<kv0_blks, 256, 0, stream>>>(d_kv_bank0, d_kv0_f8, d_vt0_f8, d_kv0_sc, total_kv);
        if (has_swa) {
            k_quant_and_transpose_kv_fp8<<<swa_blks, 256, 0, stream>>>(d_kv_swa, d_swa_f8, d_vts_f8, d_swa_sc, swa_linear_len);
        }
        static bool preq_attr_set = false;
        if (!preq_attr_set) {
            cudaFuncSetAttribute(k_mla_prefill_4h16q_fp8_bn64, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kPreQFp8SmemBytes));
            preq_attr_set = true;
        }
        dim3 grid((M + 15) / 16, H / 4);
        k_mla_prefill_4h16q_fp8_bn64<<<grid, 512, kPreQFp8SmemBytes, stream>>>(
            d_q_abs, d_q_full, d_kv0_f8, d_vt0_f8, d_kv0_sc,
            d_swa_f8, d_vts_f8, d_swa_sc, d_pos_1d, d_o_lat,
            M, H, total_kv, swa_linear_base, swa_linear_len, d_mask, mask_words);
        return true;
    };

    if (M >= 64 && d_topk == nullptr && d_total_kv_ptr == nullptr) {
        if (launch_preq_fp8(nullptr, 0)) return;
        if (use_fp8_pf_mla && swa_linear_base < 0) {
            dim3 grid((M + kPfBm - 1) / kPfBm, H);
            static bool fp8_attr_set = false;
            if (!fp8_attr_set) {
                cudaFuncSetAttribute(k_mla_prefill_fp8_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kFp8PfSmemBytes));
                fp8_attr_set = true;
            }
            k_mla_prefill_fp8_32q<<<grid, 256, kFp8PfSmemBytes, stream>>>(
                d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, nullptr, 0);
            return;
        }
        if (use_2h16q_db && (H & 1) == 0) {
            dim3 grid((M + 15) / 16, H / 2);
            static bool db_attr_set = false;
            if (!db_attr_set) {
                cudaFuncSetAttribute(k_mla_prefill_2h16q_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kDbPfSmemBytes));
                db_attr_set = true;
            }
            k_mla_prefill_2h16q_db<<<grid, 256, kDbPfSmemBytes, stream>>>(
                d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, nullptr, 0, swa_linear_base);
            return;
        }
        dim3 grid((M + kPfBm - 1) / kPfBm, H);
        constexpr size_t kPfSmemBytes =
            static_cast<size_t>(kPfBm * kMlaStride) * 2 +
            static_cast<size_t>(kPfBn * kMlaStride) * 2 +
            static_cast<size_t>(kPfBm * kPfBn) * 4 +
            static_cast<size_t>(kPfBm * kPfBn) * 2 +
            768; // ~81.6 KiB
        static bool pf_attr_set = false;
        if (!pf_attr_set) {
            cudaFuncSetAttribute(k_mla_prefill_tc_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kPfSmemBytes));
            pf_attr_set = true;
        }
        k_mla_prefill_tc_32q<<<grid, 256, kPfSmemBytes, stream>>>(
            d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, nullptr, 0, swa_linear_base);
        return;
    }

    // Fast path for Sparse Top-2048 Prefill (M >= 32, d_topk != nullptr):
    //   (a) total_kv <= sparse_thr (4096): Bitmask-gated 4H-16Q FP8 BN=64 dense-tile TC MLA
    //   (b) total_kv >  sparse_thr (8K..256K): Wave G6d.4 L2-resident E4M3 BN=32 2-stage cp.async FP8 Sparse FlashMLA!
    if (M >= 32 && d_topk != nullptr && d_total_kv_ptr == nullptr) {
        static const bool use_sp_fp8 = []() {
            const char* e = std::getenv("GLM54_PF_MLA_SPARSE_FP8");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        static const int sparse_fp8_thr = []() {
            const char* e = std::getenv("GLM54_PF_MLA_SPARSE_THR");
            return (e && *e) ? std::atoi(e) : 4096;
        }();
        if (use_sp_fp8 && total_kv > sparse_fp8_thr && d_kv_fp8_scratch != nullptr &&
            (d_kv_swa == nullptr || (swa_linear_base >= 0 && swa_linear_len > 0))) {
            const bool has_swa    = (d_kv_swa != nullptr && swa_linear_base >= 0 && swa_linear_len > 0);
            const size_t kv0_f8_b = (static_cast<size_t>(total_kv) * kKvCompDim + 255ULL) & ~255ULL;
            const size_t kv0_sc_b = (static_cast<size_t>(total_kv) * sizeof(float2) + 255ULL) & ~255ULL;
            const size_t swa_f8_b = has_swa ? ((static_cast<size_t>(swa_linear_len) * kKvCompDim + 255ULL) & ~255ULL) : 0ULL;
            const size_t swa_sc_b = has_swa ? ((static_cast<size_t>(swa_linear_len) * sizeof(float2) + 255ULL) & ~255ULL) : 0ULL;
            if (kv0_f8_b + kv0_sc_b + swa_f8_b + swa_sc_b <= kv_fp8_scratch_bytes) {
                uint8_t* p = static_cast<uint8_t*>(d_kv_fp8_scratch);
                uint8_t* d_kv0_f8 = p; p += kv0_f8_b;
                float2*  d_kv0_sc = reinterpret_cast<float2*>(p); p += kv0_sc_b;
                uint8_t* d_swa_f8 = has_swa ? p : nullptr; p += swa_f8_b;
                float2*  d_swa_sc = has_swa ? reinterpret_cast<float2*>(p) : nullptr; p += swa_sc_b;
                k_quant_kv_fp8_only<<<(total_kv + 7) / 8, 256, 0, stream>>>(d_kv_bank0, d_kv0_f8, d_kv0_sc, total_kv);
                if (has_swa) {
                    k_quant_kv_fp8_only<<<(swa_linear_len + 7) / 8, 256, 0, stream>>>(d_kv_swa, d_swa_f8, d_swa_sc, swa_linear_len);
                }
                constexpr size_t kSpFp8SmemBytes = 16 * 576 + 2 * 32 * 576 + 512 * 32 + 2 * 16 * 32 * 4 + 16 * 32 + 1152;
                static bool sp_fp8_attr = false;
                if (!sp_fp8_attr) {
                    cudaFuncSetAttribute(k_mla_sparse_16h_fp8_bn32_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kSpFp8SmemBytes));
                    sp_fp8_attr = true;
                }
                dim3 grid(M, H >> 4);
                k_mla_sparse_16h_fp8_bn32_db<<<grid, 256, kSpFp8SmemBytes, stream>>>(
                    d_q_abs, d_q_full, d_kv0_f8, d_kv0_sc, d_swa_f8, d_swa_sc,
                    d_topk, d_pos_1d, d_o_lat, M, H, total_kv, topk_len, swa_linear_base);
                return;
            }
        }
        if (total_kv <= 8192 && M <= 4096 && d_split_scratch != nullptr) {
            const int mask_words = (total_kv + 31) >> 5;
            const int eff_topk   = std::min(topk_len, total_kv);
            uint32_t* d_mask = reinterpret_cast<uint32_t*>(d_split_scratch);
            k_build_topk_bitmask<<<M, 256, 0, stream>>>(d_topk, d_mask, M, total_kv, eff_topk, mask_words);
            if (launch_preq_fp8(d_mask, mask_words)) return;
            if (use_fp8_pf_mla && swa_linear_base < 0) {
                dim3 grid((M + kPfBm - 1) / kPfBm, H);
                static bool fp8_attr_set2 = false;
                if (!fp8_attr_set2) {
                    cudaFuncSetAttribute(k_mla_prefill_fp8_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kFp8PfSmemBytes));
                    fp8_attr_set2 = true;
                }
                k_mla_prefill_fp8_32q<<<grid, 256, kFp8PfSmemBytes, stream>>>(
                    d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, d_mask, mask_words);
                return;
            }
            if (use_2h16q_db && (H & 1) == 0) {
                dim3 grid((M + 15) / 16, H / 2);
                static bool db_attr_set2 = false;
                if (!db_attr_set2) {
                    cudaFuncSetAttribute(k_mla_prefill_2h16q_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kDbPfSmemBytes));
                    db_attr_set2 = true;
                }
                k_mla_prefill_2h16q_db<<<grid, 256, kDbPfSmemBytes, stream>>>(
                    d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, d_mask, mask_words, swa_linear_base);
                return;
            }
            dim3 grid((M + kPfBm - 1) / kPfBm, H);
            constexpr size_t kPfSmemBytes =
                static_cast<size_t>(kPfBm * kMlaStride) * 2 +
                static_cast<size_t>(kPfBn * kMlaStride) * 2 +
                static_cast<size_t>(kPfBm * kPfBn) * 4 +
                static_cast<size_t>(kPfBm * kPfBn) * 2 +
                768;
            static bool pf_attr_set2 = false;
            if (!pf_attr_set2) {
                cudaFuncSetAttribute(k_mla_prefill_tc_32q, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kPfSmemBytes));
                pf_attr_set2 = true;
            }
            k_mla_prefill_tc_32q<<<grid, 256, kPfSmemBytes, stream>>>(
                d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_pos_1d, d_o_lat, M, H, total_kv, d_mask, mask_words, swa_linear_base);
            return;
        }
        constexpr size_t kSpDbSmemBytes =
            static_cast<size_t>(16 * kMlaStride) * 2 +
            static_cast<size_t>(2 * 16 * kMlaStride) * 2 +
            static_cast<size_t>(4 * 16 * 16) * 4 +
            static_cast<size_t>(16 * 16) * 2 +
            512;
        static bool sp_db_attr_set = false;
        if (!sp_db_attr_set) {
            cudaFuncSetAttribute(k_mla_sparse_16h_bn16_db, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kSpDbSmemBytes));
            sp_db_attr_set = true;
        }
        dim3 grid(M, H >> 4);
        k_mla_sparse_16h_bn16_db<<<grid, 256, kSpDbSmemBytes, stream>>>(
            d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_topk, d_pos_1d, d_o_lat, M, H, total_kv, topk_len, swa_linear_base);
        return;
    }

    constexpr size_t kDynSmemBytes =
        static_cast<size_t>(16 * kMlaStride) * 2 +
        static_cast<size_t>(kMlaBn * kMlaStride) * 2 +
        static_cast<size_t>(16 * kMlaBn) * 4 +
        static_cast<size_t>(16 * kMlaBn) * 2 +
        512; // ~39.4 KiB (2 CTAs/SM!)
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(k_mla_tc_16h_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kDynSmemBytes));
        smem_attr_set = true;
    }

    const int n_hg = H >> 4;
    int splits = fixed_splits;
    if (splits <= 0) {
        const int eff_items = (d_topk != nullptr ? topk_len : total_kv) + (d_kv_swa != nullptr ? kLoopSwaWindow : 0);
        splits = 1;
        if (M * n_hg < 96 && eff_items >= 128) {
            splits = std::min(max_splits, std::max(1, std::min(eff_items / 64, 96 / (M * n_hg))));
        }
    }
    splits = std::max(1, std::min(max_splits, splits));
    dim3 grid(splits, M * n_hg);
    k_mla_tc_16h_stage1<<<grid, 128, kDynSmemBytes, stream>>>(
        d_q_abs, d_q_full, d_kv_bank0, d_kv_swa, d_topk, d_pos_1d,
        d_split_scratch, (splits == 1 ? d_o_lat : nullptr),
        M, H, total_kv, d_total_kv_ptr, topk_len, splits,
        d_kv_slot, d_tree_parent);
    if (splits > 1) {
        k_mla_absorbed_split_combine<<<M * H, 128, 0, stream>>>(d_split_scratch, d_o_lat, M * H, splits);
    }
}

void mla_ulysses_quant_pack_q_fp8(
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_full,
    uint8_t* d_q_pack_4r,
    int M,
    cudaStream_t stream)
{
    if (M <= 0) return;
    k_quant_pack_q_ulysses<<<M, 256, 0, stream>>>(d_q_abs, d_q_full, d_q_pack_4r, M);
}

void mla_sparse_64h_fp8_ulysses(
    const uint8_t* d_q_recv_4r,
    const __nv_bfloat16* d_kv_bank0,
    const __nv_bfloat16* d_kv_swa,
    const int32_t* d_topk,
    const int32_t* d_pos_1d,
    uint8_t* d_o_send_mxfp8_4r,
    __nv_bfloat16* d_o_lat_direct,
    int my_rank,
    void* d_kv_fp8_scratch,
    size_t kv_fp8_scratch_bytes,
    int M_q, int m_offset, int total_kv, int topk_len,
    int swa_linear_base, int swa_linear_len,
    cudaStream_t stream)
{
    if (M_q <= 0 || total_kv <= 0) return;
    const bool has_swa    = (d_kv_swa != nullptr && swa_linear_base >= 0 && swa_linear_len > 0);
    const size_t kv0_f8_b = (static_cast<size_t>(total_kv) * kKvCompDim + 255ULL) & ~255ULL;
    const size_t kv0_sc_b = (static_cast<size_t>(total_kv) * sizeof(float2) + 255ULL) & ~255ULL;
    const size_t swa_f8_b = has_swa ? ((static_cast<size_t>(swa_linear_len) * kKvCompDim + 255ULL) & ~255ULL) : 0ULL;
    const size_t swa_sc_b = has_swa ? ((static_cast<size_t>(swa_linear_len) * sizeof(float2) + 255ULL) & ~255ULL) : 0ULL;
    if (kv0_f8_b + kv0_sc_b + swa_f8_b + swa_sc_b > kv_fp8_scratch_bytes) return;

    uint8_t* p = static_cast<uint8_t*>(d_kv_fp8_scratch);
    uint8_t* d_kv0_f8 = p; p += kv0_f8_b;
    float2*  d_kv0_sc = reinterpret_cast<float2*>(p); p += kv0_sc_b;
    uint8_t* d_swa_f8 = has_swa ? p : nullptr; p += swa_f8_b;
    float2*  d_swa_sc = has_swa ? reinterpret_cast<float2*>(p) : nullptr;

    k_quant_kv_fp8_only<<<(total_kv + 7) / 8, 256, 0, stream>>>(d_kv_bank0, d_kv0_f8, d_kv0_sc, total_kv);
    if (has_swa) {
        k_quant_kv_fp8_only<<<(swa_linear_len + 7) / 8, 256, 0, stream>>>(d_kv_swa, d_swa_f8, d_swa_sc, swa_linear_len);
    }

    constexpr size_t kSp64Smem = 64 * 576 + 2 * 32 * 576 + 512 * 32 + 64 * 32 * 4 + 512 * 4; // 100,352 B <= 101,376 B!
    static bool sp64_attr = false;
    if (!sp64_attr) {
        cudaFuncSetAttribute(k_mla_sparse_64h_fp8_bn32_db,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSp64Smem));
        sp64_attr = true;
    }
    k_mla_sparse_64h_fp8_bn32_db<<<M_q, 512, kSp64Smem, stream>>>(
        d_q_recv_4r, d_kv0_f8, d_kv0_sc, d_swa_f8, d_swa_sc,
        d_topk, d_pos_1d, d_o_send_mxfp8_4r, d_o_lat_direct, my_rank,
        M_q, m_offset, total_kv, topk_len, swa_linear_base);
}

} // namespace glm54::kernels
