// ============================================================================
// glm54_vision.cu — Native GlmLoopVisionModel Encoder (Rank 0)
//
// Exact match to modeling_glm_loop.py:
//   - PatchEmbed: Conv3d(3, 1024, [2,14,14]) -> [N, 1024]
//   - 2D Axial RoPE (theta=10000, spatial_dim=32 -> cat([h, w, h, w]))
//   - 24x GlmLoopVisionBlock:
//       norm1 -> qkv -> q_norm/k_norm -> 2D RoPE -> bidirectional FlashAttn -> proj + res
//       norm2 -> SwiGLU(gate, up) -> down + res
//   - post_layernorm -> 2x2 spatial permute [N/4, 2, 2, 1024] -> [N/4, 1024, 2, 2]
//   - downsample Linear([N/4, 4096] -> [N/4, 6144]) + bias
//   - PatchMerger: proj -> LayerNorm(6144, eps=1e-5) -> GELU -> SwiGLU(10240) -> down
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace glm54::kernels {
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Compute 2D axial RoPE cos/sin [N, 64] from host-computed position_ids [N, 2] (h, w)
__global__ void k_vis_rope_cos_sin(
    const int32_t* __restrict__ pos_hw, // [N, 2]
    float* __restrict__ cos_out,        // [N, 64]
    float* __restrict__ sin_out,        // [N, 64]
    int N)
{
    const int n = blockIdx.x;
    const int i = threadIdx.x; // 0..15 (spatial_dim/2 = 16 freqs each for h and w)
    if (n >= N || i >= 16) return;
    float inv = powf(kVisRopeTheta, -static_cast<float>(2 * i) / 32.0f);
    float ah = static_cast<float>(pos_hw[n * 2 + 0]) * inv;
    float aw = static_cast<float>(pos_hw[n * 2 + 1]) * inv;
    float ch = cosf(ah), sh = sinf(ah);
    float cw = cosf(aw), sw = sinf(aw);
    // freq.flatten(1) -> [h_0..15, w_0..15], cat([freq, freq]) -> [h, w, h, w]
    float* cr = cos_out + static_cast<size_t>(n) * 64;
    float* sr = sin_out + static_cast<size_t>(n) * 64;
    cr[i]      = ch; cr[16 + i] = cw; cr[32 + i] = ch; cr[48 + i] = cw;
    sr[i]      = sh; sr[16 + i] = sw; sr[32 + i] = sh; sr[48 + i] = sw;
}

// Split QKV [N, 3072] -> Q[N, 16, 64], K[N, 16, 64], V[N, 16, 64], apply q_norm/k_norm + 2D RoPE!
__global__ void k_vis_qkv_norm_rope(
    const __nv_bfloat16* __restrict__ qkv,   // [N, 3, 16, 64]
    const __nv_bfloat16* __restrict__ q_nw,  // [64]
    const __nv_bfloat16* __restrict__ k_nw,  // [64]
    const float* __restrict__ cos_tab,       // [N, 64]
    const float* __restrict__ sin_tab,       // [N, 64]
    __nv_bfloat16* __restrict__ Q,           // [N, 16, 64]
    __nv_bfloat16* __restrict__ K,           // [N, 16, 64]
    __nv_bfloat16* __restrict__ V,           // [N, 16, 64]
    int N)
{
    const int nh = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31; // 2 dims per lane: d0 = lane, d1 = lane + 32 (matches rotate_half!)
    if (nh >= N * kVisNumHeads) return;
    const int n = nh / kVisNumHeads;
    const int h = nh % kVisNumHeads;

    const __nv_bfloat16* base = qkv + static_cast<size_t>(n) * (3 * kVisHiddenSize);
    const __nv_bfloat16* qp = base + 0 * kVisHiddenSize + h * kVisHeadDim;
    const __nv_bfloat16* kp = base + 1 * kVisHiddenSize + h * kVisHeadDim;
    const __nv_bfloat16* vp = base + 2 * kVisHiddenSize + h * kVisHeadDim;

    // Copy V directly
    __nv_bfloat16* vd = V + static_cast<size_t>(nh) * kVisHeadDim;
    vd[lane]      = __ldg(vp + lane);
    vd[lane + 32] = __ldg(vp + lane + 32);

    // RMSNorm + rotate_half RoPE on Q
    float q0 = __bfloat162float(__ldg(qp + lane));
    float q1 = __bfloat162float(__ldg(qp + lane + 32));
    float qsq = warp_sum_f32(q0 * q0 + q1 * q1);
    float qinv = rsqrtf(qsq * (1.0f / 64.0f) + kVisRmsEps);
    q0 = __bfloat162float(__float2bfloat16(q0 * qinv)) * __bfloat162float(__ldg(q_nw + lane));
    q1 = __bfloat162float(__float2bfloat16(q1 * qinv)) * __bfloat162float(__ldg(q_nw + lane + 32));

    float k0 = __bfloat162float(__ldg(kp + lane));
    float k1 = __bfloat162float(__ldg(kp + lane + 32));
    float ksq = warp_sum_f32(k0 * k0 + k1 * k1);
    float kinv = rsqrtf(ksq * (1.0f / 64.0f) + kVisRmsEps);
    k0 = __bfloat162float(__float2bfloat16(k0 * kinv)) * __bfloat162float(__ldg(k_nw + lane));
    k1 = __bfloat162float(__float2bfloat16(k1 * kinv)) * __bfloat162float(__ldg(k_nw + lane + 32));

    const float c0 = cos_tab[n * 64 + lane];
    const float s0 = sin_tab[n * 64 + lane];
    const float c1 = cos_tab[n * 64 + lane + 32];
    const float s1 = sin_tab[n * 64 + lane + 32];

    __nv_bfloat16* qd = Q + static_cast<size_t>(nh) * kVisHeadDim;
    __nv_bfloat16* kd = K + static_cast<size_t>(nh) * kVisHeadDim;
    // rotate_half([x0, x1]) = [-x1, x0]
    qd[lane]      = __float2bfloat16(q0 * c0 - q1 * s0);
    qd[lane + 32] = __float2bfloat16(q1 * c1 + q0 * s1);
    kd[lane]      = __float2bfloat16(k0 * c0 - k1 * s0);
    kd[lane + 32] = __float2bfloat16(k1 * c1 + k0 * s1);
}

// Bidirectional chunked attention for Vision (per-image segment [seg_beg, seg_end))
__global__ void k_vis_attn_seg(
    const __nv_bfloat16* __restrict__ Q, // [N, 16, 64]
    const __nv_bfloat16* __restrict__ K, // [N, 16, 64]
    const __nv_bfloat16* __restrict__ V, // [N, 16, 64]
    __nv_bfloat16* __restrict__ O,       // [N, 16, 64]
    int seg_beg, int seg_len)
{
    // 1 warp per (q_local, head)
    const int qh = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31; // 2 dims/lane
    if (qh >= seg_len * kVisNumHeads) return;
    const int ql = qh / kVisNumHeads;
    const int h  = qh % kVisNumHeads;
    const int qg = seg_beg + ql;

    const __nv_bfloat16* qp = Q + (static_cast<size_t>(qg) * kVisNumHeads + h) * kVisHeadDim;
    float q0 = __bfloat162float(__ldg(qp + lane * 2 + 0));
    float q1 = __bfloat162float(__ldg(qp + lane * 2 + 1));

    float m_max = -1e38f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    for (int kl = 0; kl < seg_len; ++kl) {
        const int kg = seg_beg + kl;
        const __nv_bfloat16* kp = K + (static_cast<size_t>(kg) * kVisNumHeads + h) * kVisHeadDim;
        const __nv_bfloat16* vp = V + (static_cast<size_t>(kg) * kVisNumHeads + h) * kVisHeadDim;
        float k0 = __bfloat162float(__ldg(kp + lane * 2 + 0));
        float k1 = __bfloat162float(__ldg(kp + lane * 2 + 1));
        float dot = warp_sum_f32(q0 * k0 + q1 * k1) * kScale;
        float nm = fmaxf(m_max, dot);
        float a = (m_max > -1e37f) ? expf(m_max - nm) : 0.0f;
        float w = expf(dot - nm);
        l_sum = l_sum * a + w;
        o0 = fmaf(w, __bfloat162float(__ldg(vp + lane * 2 + 0)), o0 * a);
        o1 = fmaf(w, __bfloat162float(__ldg(vp + lane * 2 + 1)), o1 * a);
        m_max = nm;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* op = O + (static_cast<size_t>(qg) * kVisNumHeads + h) * kVisHeadDim;
    op[lane * 2 + 0] = __float2bfloat16(o0 * inv);
    op[lane * 2 + 1] = __float2bfloat16(o1 * inv);
}

__global__ void k_vis_swiglu_separate(
    const __nv_bfloat16* G,
    const __nv_bfloat16* U,
    __nv_bfloat16* O,
    size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(__ldg(G + i));
        float u = __bfloat162float(__ldg(U + i));
        O[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

// Permute [M_merged, 2, 2, 1024] -> [M_merged, 1024, 2, 2] (matches PyTorch Conv2d downsample input!)
__global__ void k_vis_permute_2x2(
    const __nv_bfloat16* __restrict__ in,  // [M_merged, 4, 1024]
    __nv_bfloat16* __restrict__ out,       // [M_merged, 1024, 4]
    int M_merged)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M_merged) * 4 * kVisHiddenSize;
    if (idx < tot) {
        int m   = static_cast<int>(idx / (4 * kVisHiddenSize));
        int rem = static_cast<int>(idx % (4 * kVisHiddenSize));
        int c   = rem / 4;
        int hw  = rem & 3;
        out[idx] = __ldg(in + (static_cast<size_t>(m) * 4 + hw) * kVisHiddenSize + c);
    }
}

// LayerNorm(6144, eps=1e-5) + exact GELU (for GlmLoopVisionPatchMerger)
__global__ void k_vis_layernorm_gelu(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* Y,
    int M, int D, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * D;
    __nv_bfloat16* yr       = Y + static_cast<size_t>(m) * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) sum += __bfloat162float(__ldg(xr + i));
    sum = warp_sum_f32(sum);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += sw[w];
        sw[0] = t / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sw[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        float d = __bfloat162float(__ldg(xr + i)) - mean;
        var = fmaf(d, d, var);
    }
    var = warp_sum_f32(var);
    __syncthreads();  // before the sums overwrite the value that all threads read
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += sw[w];
        sw[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    for (int i = threadIdx.x; i < D; i += 256) {
        float v = (__bfloat162float(__ldg(xr + i)) - mean) * inv;
        v = v * __bfloat162float(__ldg(W + i)) + (B ? __bfloat162float(__ldg(B + i)) : 0.0f);
        // Exact erf-based GELU (torch.nn.GELU default approximate='none')
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        yr[i] = __float2bfloat16(g);
    }
}

} // namespace

void vision_forward(
    GemmHandle& gh,
    const VisionWeights& vw,
    const __nv_bfloat16* d_patches,
    const int32_t* h_grid_thw,
    int num_images,
    __nv_bfloat16* d_out_embeds,
    cudaStream_t stream)
{
    if (!vw.valid || num_images <= 0) return;

    // Build 2D position_ids [N, 2] (h, w) in spatial-merge (2x2 block) order & per-image segments
    std::vector<int32_t> pos_hw;
    std::vector<int> seg_begs, seg_lens;
    int total_patches = 0;
    for (int im = 0; im < num_images; ++im) {
        int T = h_grid_thw[im * 3 + 0];
        int H = h_grid_thw[im * 3 + 1];
        int W = h_grid_thw[im * 3 + 2];
        int m = kVisSpatialMerge;
        for (int t = 0; t < T; ++t) {
            seg_begs.push_back(total_patches);
            seg_lens.push_back(H * W);
            for (int bh = 0; bh < H / m; ++bh) {
                for (int bw = 0; bw < W / m; ++bw) {
                    for (int dh = 0; dh < m; ++dh) {
                        for (int dw = 0; dw < m; ++dw) {
                            pos_hw.push_back(bh * m + dh);
                            pos_hw.push_back(bw * m + dw);
                            ++total_patches;
                        }
                    }
                }
            }
        }
    }
    const int N = total_patches;
    const int M_merged = N / 4;

    // Allocate temporary vision activations (tiny: for a 448x448 image N=1024 -> ~32 MiB!)
    int32_t* d_pos_hw = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr;
    __nv_bfloat16 *d_h = nullptr, *d_norm = nullptr, *d_qkv = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_o = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_g = nullptr, *d_u = nullptr;
    __nv_bfloat16 *d_perm = nullptr, *d_ds = nullptr, *d_mp = nullptr, *d_mg = nullptr, *d_mu = nullptr;

    cudaMalloc(&d_pos_hw, pos_hw.size() * sizeof(int32_t));
    cudaMalloc(&d_cos, static_cast<size_t>(N) * 64 * sizeof(float));
    cudaMalloc(&d_sin, static_cast<size_t>(N) * 64 * sizeof(float));
    cudaMalloc(&d_h,      static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_norm,   static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_qkv,    static_cast<size_t>(N) * 3 * kVisHiddenSize * 2);
    cudaMalloc(&d_q,      static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_k,      static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_v,      static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_attn_o, static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_proj,   static_cast<size_t>(N) * kVisHiddenSize * 2);
    cudaMalloc(&d_g,      static_cast<size_t>(N) * kVisInterSize * 2);
    cudaMalloc(&d_u,      static_cast<size_t>(N) * kVisInterSize * 2);
    cudaMalloc(&d_perm,   static_cast<size_t>(M_merged) * 4 * kVisHiddenSize * 2);
    cudaMalloc(&d_ds,     static_cast<size_t>(M_merged) * kVisOutHidden * 2);
    cudaMalloc(&d_mp,     static_cast<size_t>(M_merged) * kVisOutHidden * 2);
    cudaMalloc(&d_mg,     static_cast<size_t>(M_merged) * kVisProjInter * 2);
    cudaMalloc(&d_mu,     static_cast<size_t>(M_merged) * kVisProjInter * 2);

    cudaMemcpyAsync(d_pos_hw, pos_hw.data(), pos_hw.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    k_vis_rope_cos_sin<<<N, 32, 0, stream>>>(d_pos_hw, d_cos, d_sin, N);

    // 1. PatchEmbed
    bf16_linear(gh, d_patches, static_cast<const __nv_bfloat16*>(vw.patch_w), d_h,
                N, kVisHiddenSize, 3 * kVisTemporalPatch * kVisPatchSize * kVisPatchSize,
                stream, static_cast<const __nv_bfloat16*>(vw.patch_b));

    // 2. 24 Vision Blocks
    for (int b = 0; b < kVisDepth; ++b) {
        const auto& vb = vw.blocks[b];
        rms_norm_bf16(d_h, static_cast<const __nv_bfloat16*>(vb.norm1), d_norm, N, kVisHiddenSize, kVisRmsEps, stream);
        bf16_linear(gh, d_norm, static_cast<const __nv_bfloat16*>(vb.qkv_w), d_qkv,
                    N, 3 * kVisHiddenSize, kVisHiddenSize, stream, static_cast<const __nv_bfloat16*>(vb.qkv_b));
        k_vis_qkv_norm_rope<<<(N * kVisNumHeads + 3) / 4, 128, 0, stream>>>(
            d_qkv, static_cast<const __nv_bfloat16*>(vb.q_norm), static_cast<const __nv_bfloat16*>(vb.k_norm),
            d_cos, d_sin, d_q, d_k, d_v, N);
        for (size_t s = 0; s < seg_begs.size(); ++s) {
            k_vis_attn_seg<<<(seg_lens[s] * kVisNumHeads + 3) / 4, 128, 0, stream>>>(
                d_q, d_k, d_v, d_attn_o, seg_begs[s], seg_lens[s]);
        }
        bf16_linear(gh, d_attn_o, static_cast<const __nv_bfloat16*>(vb.proj_w), d_proj,
                    N, kVisHiddenSize, kVisHiddenSize, stream, static_cast<const __nv_bfloat16*>(vb.proj_b));
        add_rms_norm_bf16(d_h, d_proj, static_cast<const __nv_bfloat16*>(vb.norm2), d_norm,
                          N, kVisHiddenSize, kVisRmsEps, stream);
        bf16_linear(gh, d_norm, static_cast<const __nv_bfloat16*>(vb.gate_w), d_g,
                    N, kVisInterSize, kVisHiddenSize, stream, static_cast<const __nv_bfloat16*>(vb.gate_b));
        bf16_linear(gh, d_norm, static_cast<const __nv_bfloat16*>(vb.up_w), d_u,
                    N, kVisInterSize, kVisHiddenSize, stream, static_cast<const __nv_bfloat16*>(vb.up_b));
        size_t inter_n = static_cast<size_t>(N) * kVisInterSize;
        k_vis_swiglu_separate<<<static_cast<int>((inter_n + 255) / 256), 256, 0, stream>>>(d_g, d_u, d_g, inter_n);
        bf16_linear(gh, d_g, static_cast<const __nv_bfloat16*>(vb.down_w), d_proj,
                    N, kVisHiddenSize, kVisInterSize, stream, static_cast<const __nv_bfloat16*>(vb.down_b));
        add_bf16_inplace(d_h, d_proj, static_cast<size_t>(N) * kVisHiddenSize, stream);
    }

    // 3. post_layernorm -> 2x2 permute -> downsample -> PatchMerger
    rms_norm_bf16(d_h, static_cast<const __nv_bfloat16*>(vw.post_norm), d_norm, N, kVisHiddenSize, kVisRmsEps, stream);
    size_t perm_n = static_cast<size_t>(M_merged) * 4 * kVisHiddenSize;
    k_vis_permute_2x2<<<static_cast<int>((perm_n + 255) / 256), 256, 0, stream>>>(d_norm, d_perm, M_merged);
    bf16_linear(gh, d_perm, static_cast<const __nv_bfloat16*>(vw.ds_w), d_ds,
                M_merged, kVisOutHidden, 4 * kVisHiddenSize, stream, static_cast<const __nv_bfloat16*>(vw.ds_b));

    // Merger: proj -> LayerNorm -> GELU -> SwiGLU -> down
    bf16_linear(gh, d_ds, static_cast<const __nv_bfloat16*>(vw.m_proj_w), d_mp,
                M_merged, kVisOutHidden, kVisOutHidden, stream);
    k_vis_layernorm_gelu<<<M_merged, 256, 0, stream>>>(
        d_mp, static_cast<const __nv_bfloat16*>(vw.m_norm_w), static_cast<const __nv_bfloat16*>(vw.m_norm_b),
        d_mp, M_merged, kVisOutHidden, kVisRmsEps);
    bf16_linear(gh, d_mp, static_cast<const __nv_bfloat16*>(vw.m_gate_w), d_mg,
                M_merged, kVisProjInter, kVisOutHidden, stream);
    bf16_linear(gh, d_mp, static_cast<const __nv_bfloat16*>(vw.m_up_w), d_mu,
                M_merged, kVisProjInter, kVisOutHidden, stream);
    size_t mn = static_cast<size_t>(M_merged) * kVisProjInter;
    k_vis_swiglu_separate<<<static_cast<int>((mn + 255) / 256), 256, 0, stream>>>(d_mg, d_mu, d_mg, mn);
    bf16_linear(gh, d_mg, static_cast<const __nv_bfloat16*>(vw.m_down_w), d_out_embeds,
                M_merged, kVisOutHidden, kVisProjInter, stream);

    cudaStreamSynchronize(stream);
    cudaFree(d_pos_hw); cudaFree(d_cos); cudaFree(d_sin);
    cudaFree(d_h); cudaFree(d_norm); cudaFree(d_qkv);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn_o);
    cudaFree(d_proj); cudaFree(d_g); cudaFree(d_u);
    cudaFree(d_perm); cudaFree(d_ds); cudaFree(d_mp); cudaFree(d_mg); cudaFree(d_mu);
}

} // namespace glm54::kernels
