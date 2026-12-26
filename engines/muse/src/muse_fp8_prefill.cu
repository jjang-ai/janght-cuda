// ============================================================================
// muse_fp8_prefill.cu — Blackwell sm_121a / sm_120a 200+ TFLOPS Row-Scaled
//                       FP8 E4M3 cuBLASLt Prefill Engine for ALL JANG Quants
//                       + Arbitrary M Padding (M_pad = align16(M))
//                       + Double-Buffered Async Side-Stream Weight Dequant!
//                       + Fused SwiGLU -> Direct FP8 (Zero d_act DRAM!)
// ============================================================================

#define MUSE_WITH_CUDA 1
#include "muse_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace muse::kernels {

namespace {

using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

static __device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float block_max_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_max_f(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float m = (lane < 8) ? sm[lane] : 0.0f;
    m = warp_max_f(m);
    __syncthreads();
    return m;
}

[[maybe_unused]] static __device__ __forceinline__ uint8_t f32_to_fp8_e4m3_raw(float v) {
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

static __device__ __forceinline__ u32 pack4_fp8(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16);
#else
    return static_cast<u32>(f32_to_fp8_e4m3_raw(a))
         | (static_cast<u32>(f32_to_fp8_e4m3_raw(b)) << 8)
         | (static_cast<u32>(f32_to_fp8_e4m3_raw(c)) << 16)
         | (static_cast<u32>(f32_to_fp8_e4m3_raw(d)) << 24);
#endif
}

static __device__ __forceinline__ void fp8_st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

// ============================================================================
// 1. Row-Scaled BF16 -> FP8 E4M3 Activation Quantizer (Zero-Pads [M .. M_pad))
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_bf16_to_row_fp8_pad(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3*       __restrict__ x_fp8,
    float*               __restrict__ s_x,
    int M, int M_pad, int K)
{
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(x_fp8) + static_cast<i64>(row) * K;
    const int k8 = K >> 3;

    if (row >= M) {
        if (threadIdx.x == 0) s_x[row] = 1.0f;
        for (int i = threadIdx.x; i < k8; i += blockDim.x) {
            *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(0u, 0u);
        }
        return;
    }

    const __nv_bfloat16* xr = x + static_cast<i64>(row) * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i * 8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax = fmaxf(amax, fabsf(__bfloat162float(b2[j].x)));
            amax = fmaxf(amax, fabsf(__bfloat162float(b2[j].y)));
        }
    }
    const float row_amax = block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) s_x[row] = sc;

    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i * 8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint2 out8;
        out8.x = pack4_fp8(
            __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
            __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
        out8.y = pack4_fp8(
            __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
            __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
        *reinterpret_cast<uint2*>(dst + i * 8) = out8;
    }
}

// ============================================================================
// 2. Coalesced Affine (2/3/4/5/6/8-bit) -> Row-Scaled FP8 E4M3 Weight Dequant
//    Uses 128-bit streaming loads (`ld.global.nc.L1::no_allocate.v4.u32`)!
// ============================================================================
static __device__ __forceinline__ uint4 fp8_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = *reinterpret_cast<const uint4*>(p);
#endif
    return r;
}

template <u32 BITS>
__global__ void __launch_bounds__(256, 4) k_dequant_affine_to_row_fp8(
    const u32*           __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    __nv_fp8_e4m3*       __restrict__ w_fp8,
    float*               __restrict__ s_w,
    int N, int K, int row_words, int sb_stride, int group_size)
{
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= N) return;

    const u32* wr = w + static_cast<i64>(wid) * row_words;
    const __nv_bfloat16* sr = scales + static_cast<i64>(wid) * sb_stride;
    const __nv_bfloat16* br = biases + static_cast<i64>(wid) * sb_stride;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<i64>(wid) * K;

    constexpr float kMaxQ = static_cast<float>((1u << BITS) - 1u);
    float amax = 0.0f;
    for (int g = lane; g < sb_stride; g += 32) {
        const float sc = __bfloat162float(__ldg(&sr[g]));
        const float bi = __bfloat162float(__ldg(&br[g]));
        amax = fmaxf(amax, fmaxf(fabsf(bi), fabsf(fmaf(kMaxQ, sc, bi))));
    }
    const float row_amax = warp_max_f(amax);
    const float sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (lane == 0) s_w[wid] = sw;

    const u32 k_chunks = static_cast<u32>(K) >> 4;
    const u32 gs_shift = (group_size == 128) ? 3u : ((group_size == 64) ? 2u : 1u);
    constexpr u32 kMask = (1u << BITS) - 1u;

    __shared__ __align__(16) u32 s_buf[8][96];
    const int warp_in_cta = threadIdx.x >> 5;

    if constexpr (BITS == 6u) {
        // 24 lanes issue ONE 128-bit streaming load each -> 384B (3 full 128B cache lines!)
        for (u32 c0 = 0u; c0 < k_chunks; c0 += 32u) {
            const u32 wbase = c0 * 3u;
            const u32 rem_chunks = min(32u, k_chunks - c0);
            const u32 rem_words  = rem_chunks * 3u;
            if (rem_words == 96u) {
                if (lane < 24) {
                    *reinterpret_cast<uint4*>(&s_buf[warp_in_cta][lane * 4]) = fp8_ld_stream_u4(wr + wbase + lane * 4);
                }
            } else {
                if (lane < rem_words)        s_buf[warp_in_cta][lane]        = __ldg(&wr[wbase + lane]);
                if (lane + 32u < rem_words)  s_buf[warp_in_cta][lane + 32u]  = __ldg(&wr[wbase + lane + 32u]);
                if (lane + 64u < rem_words)  s_buf[warp_in_cta][lane + 64u]  = __ldg(&wr[wbase + lane + 64u]);
            }
            __syncwarp();
            const u32 c = c0 + static_cast<u32>(lane);
            if (c < k_chunks) {
                const u32 w0 = s_buf[warp_in_cta][lane * 3 + 0];
                const u32 w1 = s_buf[warp_in_cta][lane * 3 + 1];
                const u32 w2 = s_buf[warp_in_cta][lane * 3 + 2];
                const u32 g  = c >> gs_shift;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                uint4 out16;
                out16.x = pack4_fp8(
                    fmaf(static_cast<float>(w0 & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 6) & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 12) & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 18) & 63u), sc, bi));
                out16.y = pack4_fp8(
                    fmaf(static_cast<float>((w0 >> 24) & 63u), sc, bi),
                    fmaf(static_cast<float>(((w0 >> 30) | (w1 << 2)) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 4) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 10) & 63u), sc, bi));
                out16.z = pack4_fp8(
                    fmaf(static_cast<float>((w1 >> 16) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 22) & 63u), sc, bi),
                    fmaf(static_cast<float>(((w1 >> 28) | (w2 << 4)) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 2) & 63u), sc, bi));
                out16.w = pack4_fp8(
                    fmaf(static_cast<float>((w2 >> 8) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 14) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 20) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 26) & 63u), sc, bi));
                fp8_st_cs_u4(dst + static_cast<i64>(c) * 16, out16);
            }
            __syncwarp();
        }
    } else if constexpr (BITS == 8u) {
        for (u32 c = static_cast<u32>(lane); c < k_chunks; c += 32u) {
            const uint4 raw = fp8_ld_stream_u4(wr + static_cast<i64>(c) * 4);
            const u32 g = c >> gs_shift;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            auto cvt4 = [&](u32 wv) -> u32 {
                return pack4_fp8(
                    fmaf(static_cast<float>(wv & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 8) & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 16) & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 24) & 255u), sc, bi));
            };
            fp8_st_cs_u4(dst + static_cast<i64>(c) * 16,
                         make_uint4(cvt4(raw.x), cvt4(raw.y), cvt4(raw.z), cvt4(raw.w)));
        }
    } else if constexpr (BITS == 4u) {
        for (u32 c = static_cast<u32>(lane); c < k_chunks; c += 32u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(wr + static_cast<i64>(c) * 2);
            const u32 g = c >> gs_shift;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            auto cvt4 = [&](u32 wv) -> u32 {
                return pack4_fp8(
                    fmaf(static_cast<float>(wv & 15u), sc, bi),
                    fmaf(static_cast<float>((wv >> 4) & 15u), sc, bi),
                    fmaf(static_cast<float>((wv >> 8) & 15u), sc, bi),
                    fmaf(static_cast<float>((wv >> 12) & 15u), sc, bi));
            };
            fp8_st_cs_u4(dst + static_cast<i64>(c) * 16,
                         make_uint4(cvt4(raw.x), cvt4(raw.x >> 16), cvt4(raw.y), cvt4(raw.y >> 16)));
        }
    } else if constexpr (BITS == 2u) {
        for (u32 c = static_cast<u32>(lane); c < k_chunks; c += 32u) {
            const u32 raw = __ldg(&wr[c]);
            const u32 g = c >> gs_shift;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            auto cvt4 = [&](u32 wv) -> u32 {
                return pack4_fp8(
                    fmaf(static_cast<float>(wv & 3u), sc, bi),
                    fmaf(static_cast<float>((wv >> 2) & 3u), sc, bi),
                    fmaf(static_cast<float>((wv >> 4) & 3u), sc, bi),
                    fmaf(static_cast<float>((wv >> 6) & 3u), sc, bi));
            };
            fp8_st_cs_u4(dst + static_cast<i64>(c) * 16,
                         make_uint4(cvt4(raw), cvt4(raw >> 8), cvt4(raw >> 16), cvt4(raw >> 24)));
        }
    } else {
        for (u32 c = static_cast<u32>(lane); c < k_chunks; c += 32u) {
            const u32 g = c >> gs_shift;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            u32 bit0 = c * 16u * BITS;
            u32 wi = bit0 >> 5;
            u32 sh = bit0 & 31u;
            u32 w0 = __ldg(&wr[wi]);
            u32 w1 = (wi + 1u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 1u]) : 0u;
            u32 w2 = (wi + 2u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 2u]) : 0u;
            u32 outw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float fv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u32 b = sh + (q * 4 + j) * BITS;
                    u32 code;
                    if (b < 32u) {
                        code = w0 >> b;
                        if (b + BITS > 32u) code |= w1 << (32u - b);
                    } else if (b < 64u) {
                        u32 b2 = b - 32u;
                        code = w1 >> b2;
                        if (b2 + BITS > 32u) code |= w2 << (32u - b2);
                    } else {
                        code = w2 >> (b - 64u);
                    }
                    fv[j] = fmaf(static_cast<float>(code & kMask), sc, bi);
                }
                outw[q] = pack4_fp8(fv[0], fv[1], fv[2], fv[3]);
            }
            fp8_st_cs_u4(dst + static_cast<i64>(c) * 16,
                         make_uint4(outw[0], outw[1], outw[2], outw[3]));
        }
    }
}

// ============================================================================
// 3. Zero-ALU Single-PRMT JANGH2 2-bit -> FP8 E4M3 Weight Unpacker!
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_dequant_jangh2_to_row_fp8(
    const u32*     __restrict__ w,
    const __half*  __restrict__ scales,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float*         __restrict__ s_w,
    int N, int K, int row_words)
{
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= N) return;

    constexpr float kJangh2Fp8Scale = 1.51044375f / 3.75f;
    if (lane == 0) s_w[wid] = __half2float(__ldg(&scales[wid])) * kJangh2Fp8Scale;

    const u32* wr = w + static_cast<i64>(wid) * row_words;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<i64>(wid) * K;
    const u32 n_words = static_cast<u32>(K) >> 4;
    constexpr u32 kLut = 0x4739B9C7u;

    for (u32 c = static_cast<u32>(lane); c < n_words; c += 32u) {
        const u32 word = __ldg(&wr[c]);
        auto map4 = [&](u32 b8) -> u32 {
            const u32 sel = (b8 & 3u) | (((b8 >> 2) & 3u) << 4) | (((b8 >> 4) & 3u) << 8) | (((b8 >> 6) & 3u) << 12);
            return __byte_perm(kLut, 0u, sel);
        };
        *reinterpret_cast<uint4*>(dst + static_cast<i64>(c) * 16) =
            make_uint4(map4(word), map4(word >> 8), map4(word >> 16), map4(word >> 24));
    }
}

// ============================================================================
// 4. Fused Row-Scale Epilogues & Direct SwiGLU -> Row-FP8 (Zero d_act DRAM!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_fp8_rescale_bf16(
    const __nv_bfloat16* __restrict__ c_in,
    const float*         __restrict__ s_x,
    const float*         __restrict__ s_w,
    __nv_bfloat16*       __restrict__ out_bf16,
    float*               __restrict__ out_f32,
    int M, int N, float out_mult, float softcap)
{
    const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const i64 n2 = static_cast<i64>(M) * (N >> 1);
    if (idx >= n2) return;
    const int row = static_cast<int>(idx / (N >> 1));
    const int c2  = static_cast<int>(idx - static_cast<i64>(row) * (N >> 1)) * 2;
    const float sx = s_x[row] * out_mult;
    const __nv_bfloat162 cv = reinterpret_cast<const __nv_bfloat162*>(c_in)[idx];
    float v0 = __bfloat162float(cv.x) * sx * s_w[c2];
    float v1 = __bfloat162float(cv.y) * sx * s_w[c2 + 1];
    if (softcap > 0.0f) {
        v0 = softcap * tanhf(v0 / softcap);
        v1 = softcap * tanhf(v1 / softcap);
    }
    if (out_f32) {
        out_f32[static_cast<i64>(row) * N + c2]     = v0;
        out_f32[static_cast<i64>(row) * N + c2 + 1] = v1;
    } else {
        reinterpret_cast<__nv_bfloat162*>(out_bf16)[idx] = __floats2bfloat162_rn(v0, v1);
    }
}

static __device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float block_sum_256_f(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum_f(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum_f(tot);
    __syncthreads();
    return tot;
}

// ============================================================================
// 4b. Wave M5c: SMEM-Cached Single-Pass Vectorized Fused SwiGLU -> Row-FP8!
//     - N <= 10240 (TP=2 N=9984 & TP=4 N=4992): computes silu(g)*u (+ H32!) ONCE
//       into SMEM (20 KiB), eliminating BOTH second cg/cu DRAM read AND second expf()!
//     - N > 10240 (TP=1 N=19968): falls back cleanly to 2-pass vectorized path.
// ============================================================================
__global__ void __launch_bounds__(256, 3) k_fp8_fused_swiglu_to_row_fp8(
    const __nv_bfloat16* __restrict__ cg,
    const __nv_bfloat16* __restrict__ cu,
    const float*         __restrict__ s_x_in,
    const float*         __restrict__ sw_g,
    const float*         __restrict__ sw_u,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8, // [M_pad, N]
    float*               __restrict__ out_s_x,   // [M_pad]
    int M, int M_pad, int N, bool apply_h32)
{
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<i64>(row) * N;

    if (row >= M) {
        if (threadIdx.x == 0) out_s_x[row] = 1.0f;
        const int n8 = N >> 3;
        for (int i = threadIdx.x; i < n8; i += 256) {
            *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(0u, 0u);
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_act[10240]; // 20 KiB -> fits TP=2 (9984) & TP=4 (4992)!
    const __nv_bfloat16* cgr = cg + static_cast<i64>(row) * N;
    const __nv_bfloat16* cur = cu + static_cast<i64>(row) * N;
    const float sx = s_x_in[row];
    const bool use_smem = (N <= 10240);

    if (!apply_h32) {
        const int n8 = N >> 3;
        float amax = 0.0f;
        for (int i = threadIdx.x; i < n8; i += 256) {
            const uint4 gr = *reinterpret_cast<const uint4*>(cgr + i * 8);
            const uint4 ur = *reinterpret_cast<const uint4*>(cur + i * 8);
            const float4 sg0 = *reinterpret_cast<const float4*>(sw_g + i * 8);
            const float4 sg1 = *reinterpret_cast<const float4*>(sw_g + i * 8 + 4);
            const float4 su0 = *reinterpret_cast<const float4*>(sw_u + i * 8);
            const float4 su1 = *reinterpret_cast<const float4*>(sw_u + i * 8 + 4);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const float sg[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
            const float su[8] = {su0.x, su0.y, su0.z, su0.w, su1.x, su1.y, su1.z, su1.w};
            uint4 act_u4;
            __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&act_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv0 = __bfloat162float(g2[j].x) * sx * sg[2 * j];
                float uv0 = __bfloat162float(u2[j].x) * sx * su[2 * j];
                float av0 = (gv0 / (1.0f + expf(-gv0))) * uv0;
                float gv1 = __bfloat162float(g2[j].y) * sx * sg[2 * j + 1];
                float uv1 = __bfloat162float(u2[j].y) * sx * su[2 * j + 1];
                float av1 = (gv1 / (1.0f + expf(-gv1))) * uv1;
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(av0, av1);
                a2[j] = bf2;
                amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(bf2.x)), fabsf(__bfloat162float(bf2.y))));
            }
            if (use_smem) *reinterpret_cast<uint4*>(&s_act[i * 8]) = act_u4;
        }
        const float row_amax = block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) out_s_x[row] = sc;

        if (use_smem) {
            for (int i = threadIdx.x; i < n8; i += 256) {
                const uint4 sv = *reinterpret_cast<const uint4*>(&s_act[i * 8]);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                uint2 out8;
                out8.x = pack4_fp8(
                    __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
                    __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
                out8.y = pack4_fp8(
                    __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
                    __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
                *reinterpret_cast<uint2*>(dst + i * 8) = out8;
            }
            return;
        }

        for (int i = threadIdx.x; i < n8; i += 256) {
            const uint4 gr = *reinterpret_cast<const uint4*>(cgr + i * 8);
            const uint4 ur = *reinterpret_cast<const uint4*>(cur + i * 8);
            const float4 sg0 = *reinterpret_cast<const float4*>(sw_g + i * 8);
            const float4 sg1 = *reinterpret_cast<const float4*>(sw_g + i * 8 + 4);
            const float4 su0 = *reinterpret_cast<const float4*>(sw_u + i * 8);
            const float4 su1 = *reinterpret_cast<const float4*>(sw_u + i * 8 + 4);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const float sg[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
            const float su[8] = {su0.x, su0.y, su0.z, su0.w, su1.x, su1.y, su1.z, su1.w};
            float av[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv0 = __bfloat162float(g2[j].x) * sx * sg[2 * j];
                float uv0 = __bfloat162float(u2[j].x) * sx * su[2 * j];
                av[2 * j]     = (gv0 / (1.0f + expf(-gv0))) * uv0 * inv_s;
                float gv1 = __bfloat162float(g2[j].y) * sx * sg[2 * j + 1];
                float uv1 = __bfloat162float(u2[j].y) * sx * su[2 * j + 1];
                av[2 * j + 1] = (gv1 / (1.0f + expf(-gv1))) * uv1 * inv_s;
            }
            uint2 out8;
            out8.x = pack4_fp8(av[0], av[1], av[2], av[3]);
            out8.y = pack4_fp8(av[4], av[5], av[6], av[7]);
            *reinterpret_cast<uint2*>(dst + i * 8) = out8;
        }
        return;
    }

    // JANGH2 path: warp-register H32 (+ single-pass SMEM cache when N <= 10240!)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = N >> 5;
    float amax = 0.0f;
    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float gv = __bfloat162float(cgr[d]) * sx * __ldg(&sw_g[d]);
        const float uv = __bfloat162float(cur[d]) * sx * __ldg(&sw_u[d]);
        float av = (gv / (1.0f + expf(-gv))) * uv;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float partner = __shfl_xor_sync(0xffffffffu, av, mask);
            av = (lane & mask) ? (partner - av) : (av + partner);
        }
        av *= 0.1767766952966369f;
        const __nv_bfloat16 bf = __float2bfloat16(av);
        if (use_smem) s_act[d] = bf;
        amax = fmaxf(amax, fabsf(__bfloat162float(bf)));
    }
    const float row_amax = block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) out_s_x[row] = sc;

    if (use_smem) {
        const int n8 = N >> 3;
        for (int i = threadIdx.x; i < n8; i += 256) {
            const uint4 sv = *reinterpret_cast<const uint4*>(&s_act[i * 8]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            uint2 out8;
            out8.x = pack4_fp8(
                __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
                __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
            out8.y = pack4_fp8(
                __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
                __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
            *reinterpret_cast<uint2*>(dst + i * 8) = out8;
        }
        return;
    }

    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float gv = __bfloat162float(cgr[d]) * sx * __ldg(&sw_g[d]);
        const float uv = __bfloat162float(cur[d]) * sx * __ldg(&sw_u[d]);
        float av = (gv / (1.0f + expf(-gv))) * uv;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float partner = __shfl_xor_sync(0xffffffffu, av, mask);
            av = (lane & mask) ? (partner - av) : (av + partner);
        }
        av *= 0.1767766952966369f;
        const u32 q0 = static_cast<u32>(f32_to_fp8_e4m3_raw(av * inv_s));
        const u32 q1 = __shfl_down_sync(0xffffffffu, q0, 1);
        const u32 q2 = __shfl_down_sync(0xffffffffu, q0, 2);
        const u32 q3 = __shfl_down_sync(0xffffffffu, q0, 3);
        if ((lane & 3) == 0) {
            *reinterpret_cast<u32*>(dst + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
}

// ============================================================================
// 4c. Wave M3c: Fused FP8 Rescale + Dual-Eps Sandwich Norm -> Direct Row-FP8!
//     Eliminates d_o write/read, d_norm write/read, k_bf16_to_row_fp8_pad, AND
//     hadamard32_bf16 DRAM round-trip on 1x Spark FP8 cold prefill!
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_fp8_rescale_sandwich_to_fp8(
    const __nv_bfloat16* __restrict__ c_in,     // [M_pad, D]
    const float*         __restrict__ s_x_in,   // [M_pad]
    const float*         __restrict__ s_w,      // [D]
    __nv_bfloat16*       __restrict__ x_res,    // [M, D] (updated in-place!)
    const __nv_bfloat16* __restrict__ post_w,   // [D]
    const __nv_bfloat16* __restrict__ next_w,   // [D] nullable
    __nv_bfloat16*       __restrict__ next_bf16,// [M, D] nullable (when !write_fp8)
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,// [M_pad, D] (when write_fp8)
    float*               __restrict__ out_s_x,  // [M_pad]    (when write_fp8)
    int M, int M_pad, int D, float post_eps, float next_eps,
    bool next_h32, bool write_fp8)
{
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    if (row >= M) {
        if (write_fp8) {
            if (threadIdx.x == 0) out_s_x[row] = 1.0f;
            uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<i64>(row) * D;
            const int d8 = D >> 3;
            for (int i = threadIdx.x; i < d8; i += 256) {
                *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192]; // fits D <= 8192 (Muse-Glimmer D=6656!)
    const __nv_bfloat16* cr = c_in  + static_cast<i64>(row) * D;
    __nv_bfloat16*       xr = x_res + static_cast<i64>(row) * D;
    const float sx = s_x_in[row];
    const int d8 = D >> 3;

    // Pass 1: vectorized load c_in * sx * s_w -> cache in s_buf + sum of squares
    float sq_o = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(cr + i * 8);
        const float4 sw0 = *reinterpret_cast<const float4*>(s_w + i * 8);
        const float4 sw1 = *reinterpret_cast<const float4*>(s_w + i * 8 + 4);
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
        uint4 obuf;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&obuf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = __bfloat162float(c2[j].x) * sx * sw[2 * j];
            float b = __bfloat162float(c2[j].y) * sx * sw[2 * j + 1];
            __nv_bfloat162 bf2 = __floats2bfloat162_rn(a, b);
            o2[j] = bf2;
            float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
            sq_o = fmaf(fa, fa, fmaf(fb, fb, sq_o));
        }
        *reinterpret_cast<uint4*>(&s_buf[i * 8]) = obuf;
    }
    const float inv_o = rsqrtf(block_sum_256_f(sq_o) / static_cast<float>(D) + post_eps);

    // Pass 2: x_new = x + o * inv_o * post_w -> store to x_res & s_buf + sum of squares
    float sq_x = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 ov = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + i * 8);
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
                float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
                sq_x = fmaf(fa, fa, fmaf(fb, fb, sq_x));
            }
        }
        *reinterpret_cast<uint4*>(xr + i * 8) = out_u4;
        if (next_w) *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
    }
    if (!next_w) return;

    const float inv_x = rsqrtf(block_sum_256_f(sq_x) / static_cast<float>(D) + next_eps);

    if (!write_fp8) {
        if (!next_bf16) return;
        __nv_bfloat16* nr = next_bf16 + static_cast<i64>(row) * D;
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
            *reinterpret_cast<uint4*>(nr + i * 8) = out_u4;
        }
        return;
    }

    // Pass 3: compute next_norm (+ inline H32 if JANGH2!) in s_buf + find row_amax!
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<i64>(row) * D;
    float amax = 0.0f;
    if (!next_h32) {
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
            const uint4 nw = *reinterpret_cast<const uint4*>(next_w + i * 8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
            uint4 out_u4;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                    __bfloat162float(x2[j].x) * inv_x * __bfloat162float(n2[j].x),
                    __bfloat162float(x2[j].y) * inv_x * __bfloat162float(n2[j].y));
                r2[j] = bf2;
                amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(bf2.x)), fabsf(__bfloat162float(bf2.y))));
            }
            *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
        }
    } else {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int n_blk = D >> 5;
        for (int b = wid; b < n_blk; b += 8) {
            const int d = (b << 5) + lane;
            float v = __bfloat162float(__float2bfloat16(__bfloat162float(s_buf[d]) * inv_x * __bfloat162float(next_w[d])));
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                const float partner = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (partner - v) : (v + partner);
            }
            v *= 0.1767766952966369f;
            __nv_bfloat16 bf = __float2bfloat16(v);
            s_buf[d] = bf;
            amax = fmaxf(amax, fabsf(__bfloat162float(bf)));
        }
    }

    const float row_amax = block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) out_s_x[row] = sc;

    // Pass 4: read s_buf (SMEM!) -> coalesced uint2 (8B) FP8 store! (0 DRAM reads!)
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 sv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        uint2 out8;
        out8.x = pack4_fp8(
            __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
            __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
        out8.y = pack4_fp8(
            __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
            __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
        *reinterpret_cast<uint2*>(dst + i * 8) = out8;
    }
}

// ============================================================================
// 5. Persistent cuBLASLt Handle + Double-Buffered Async Side-Stream Dequant!
// ============================================================================
struct LtPlan {
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool valid = false;
};

struct Fp8PrefillState {
    cublasLtHandle_t lt = nullptr;
    cudaStream_t     deq_stream = nullptr;
    cudaEvent_t      ev_deq_done[2] = {nullptr, nullptr};
    cudaEvent_t      ev_w_done[2]   = {nullptr, nullptr};
    cudaEvent_t      ev_sw_done[3]  = {nullptr, nullptr, nullptr};
    void* d_ws = nullptr;
    size_t ws_bytes = 32ULL * 1024 * 1024;

    __nv_fp8_e4m3* d_w_fp8[2] = {nullptr, nullptr};
    size_t cap_w = 0;
    float* d_sw[3] = {nullptr, nullptr, nullptr};
    size_t cap_n = 0;

    __nv_fp8_e4m3* d_x_fp8 = nullptr;
    size_t cap_x = 0;
    float* d_sx = nullptr;
    float* d_sx_alt = nullptr;
    size_t cap_m = 0;

    __nv_bfloat16* d_c0 = nullptr;
    __nv_bfloat16* d_c1 = nullptr;
    size_t cap_c = 0;

    __nv_bfloat16* d_h32_tmp = nullptr;
    size_t cap_h32 = 0;

    // Cache last quantized X (either from d_x BF16, fused SwiGLU->FP8, or fused Sandwich->FP8!)
    const __nv_bfloat16* last_x_ptr = nullptr;
    int last_x_M = 0, last_x_K = 0;
    bool last_x_h32 = false;

    // Prefetched weight tracking on `deq_stream` (415/416 matrices hidden behind GEMM/Attention!)
    const void* pref_w_ptr = nullptr;
    int pref_w_slot  = -1;
    int pref_sw_slot = -1;

    std::unordered_map<uint64_t, LtPlan> plans;

    void init_once() {
        if (lt) return;
        cublasLtCreate(&lt);
        MUSE_CUDA_CHECK(cudaStreamCreateWithFlags(&deq_stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            MUSE_CUDA_CHECK(cudaEventCreateWithFlags(&ev_deq_done[i], cudaEventDisableTiming));
            MUSE_CUDA_CHECK(cudaEventCreateWithFlags(&ev_w_done[i], cudaEventDisableTiming));
            MUSE_CUDA_CHECK(cudaEventRecord(ev_deq_done[i], 0));
            MUSE_CUDA_CHECK(cudaEventRecord(ev_w_done[i], 0));
        }
        for (int i = 0; i < 3; ++i) {
            MUSE_CUDA_CHECK(cudaEventCreateWithFlags(&ev_sw_done[i], cudaEventDisableTiming));
            MUSE_CUDA_CHECK(cudaEventRecord(ev_sw_done[i], 0));
        }
        MUSE_CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    }

    void ensure(int M_pad, int N, int K, bool need_h32) {
        init_once();
        const size_t nw = static_cast<size_t>(N) * K;
        if (nw > cap_w) {
            MUSE_CUDA_CHECK(cudaStreamSynchronize(deq_stream));
            for (int i = 0; i < 2; ++i) {
                if (d_w_fp8[i]) cudaFree(d_w_fp8[i]);
            }
            cap_w = std::max(nw, static_cast<size_t>(19968) * 6656);
            for (int i = 0; i < 2; ++i) MUSE_CUDA_CHECK(cudaMalloc(&d_w_fp8[i], cap_w));
            pref_w_ptr = nullptr;
        }
        if (static_cast<size_t>(N) > cap_n) {
            MUSE_CUDA_CHECK(cudaStreamSynchronize(deq_stream));
            for (int i = 0; i < 3; ++i) if (d_sw[i]) cudaFree(d_sw[i]);
            cap_n = std::max(static_cast<size_t>(N), static_cast<size_t>(202048));
            for (int i = 0; i < 3; ++i) MUSE_CUDA_CHECK(cudaMalloc(&d_sw[i], cap_n * sizeof(float)));
            pref_w_ptr = nullptr;
        }
        const size_t nx = static_cast<size_t>(M_pad) * K;
        if (nx > cap_x) {
            const size_t new_cap = std::max(nx, static_cast<size_t>(2048) * 19968);
            __nv_fp8_e4m3* grown = nullptr;
            MUSE_CUDA_CHECK(cudaMalloc(&grown, new_cap));
            // Keep a ready X: the fused sandwich/SwiGLU steps write it here only, so it cannot be quantized again from BF16.
            if (d_x_fp8 && last_x_ptr) {
                MUSE_CUDA_CHECK(cudaDeviceSynchronize());
                MUSE_CUDA_CHECK(cudaMemcpy(grown, d_x_fp8, cap_x, cudaMemcpyDeviceToDevice));
                MUSE_CUDA_CHECK(cudaDeviceSynchronize());
            }
            if (d_x_fp8) cudaFree(d_x_fp8);
            d_x_fp8 = grown;
            cap_x = new_cap;
        }
        if (static_cast<size_t>(M_pad) > cap_m) {
            if (d_sx) cudaFree(d_sx);
            if (d_sx_alt) cudaFree(d_sx_alt);
            cap_m = std::max(static_cast<size_t>(M_pad), static_cast<size_t>(4096));
            MUSE_CUDA_CHECK(cudaMalloc(&d_sx, cap_m * sizeof(float)));
            MUSE_CUDA_CHECK(cudaMalloc(&d_sx_alt, cap_m * sizeof(float)));
            last_x_ptr = nullptr;
        }
        const size_t nc = static_cast<size_t>(M_pad) * N;
        if (nc > cap_c) {
            if (d_c0) cudaFree(d_c0);
            if (d_c1) cudaFree(d_c1);
            cap_c = std::max(nc, static_cast<size_t>(2048) * 19968);
            MUSE_CUDA_CHECK(cudaMalloc(&d_c0, cap_c * sizeof(__nv_bfloat16)));
            MUSE_CUDA_CHECK(cudaMalloc(&d_c1, cap_c * sizeof(__nv_bfloat16)));
        }
        if (need_h32 && nx > cap_h32) {
            if (d_h32_tmp) cudaFree(d_h32_tmp);
            cap_h32 = std::max(nx, static_cast<size_t>(2048) * 19968);
            MUSE_CUDA_CHECK(cudaMalloc(&d_h32_tmp, cap_h32 * sizeof(__nv_bfloat16)));
        }
    }

    const LtPlan* get_plan(int M_pad, int N, int K) {
        const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) ^ (static_cast<uint64_t>(N) << 20) ^ static_cast<uint64_t>(K);
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.valid ? &it->second : nullptr;

        LtPlan p;
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
        cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_8F_E4M3, K, M_pad, K);
        cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16BF,    N, M_pad, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t hr{};
        int ret = 0;
        auto st = cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.lA, p.lB, p.lC, p.lC, pref, 1, &hr, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = hr.algo;
            p.valid = true;
        }
        auto ins = plans.emplace(key, p);
        return ins.first->second.valid ? &ins.first->second : nullptr;
    }

    void dequant_w_to_slot(const LinearWeight& w, int w_slot, int sw_slot, cudaStream_t s) {
        if (w.kind == QuantKind::Affine) {
            const int grid = (w.N + 7) / 8;
            const u32* wp = static_cast<const u32*>(w.d_weight);
            const __nv_bfloat16* sp = static_cast<const __nv_bfloat16*>(w.d_scales);
            const __nv_bfloat16* bp = static_cast<const __nv_bfloat16*>(w.d_biases);
            switch (w.bits) {
                case 2: k_dequant_affine_to_row_fp8<2><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                case 3: k_dequant_affine_to_row_fp8<3><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                case 4: k_dequant_affine_to_row_fp8<4><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                case 5: k_dequant_affine_to_row_fp8<5><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                case 6: k_dequant_affine_to_row_fp8<6><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                case 8: k_dequant_affine_to_row_fp8<8><<<grid, 256, 0, s>>>(wp, sp, bp, d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words, w.sb_stride, w.group_size); break;
                default: break;
            }
        } else if (w.kind == QuantKind::Jangh && w.bits == 2) {
            const int grid = (w.N + 7) / 8;
            k_dequant_jangh2_to_row_fp8<<<grid, 256, 0, s>>>(
                static_cast<const u32*>(w.d_weight), static_cast<const __half*>(w.d_scales),
                d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.K, w.row_words);
        } else {
            k_bf16_to_row_fp8_pad<<<w.N, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(w.d_weight), d_w_fp8[w_slot], d_sw[sw_slot], w.N, w.N, w.K);
        }
    }

    // Strict event-gated async dequant onto `deq_stream` (0.00% data race possible!)
    void launch_async_deq(const LinearWeight& w, int w_slot, int sw_slot) {
        MUSE_CUDA_CHECK(cudaStreamWaitEvent(deq_stream, ev_w_done[w_slot], 0));
        MUSE_CUDA_CHECK(cudaStreamWaitEvent(deq_stream, ev_sw_done[sw_slot], 0));
        dequant_w_to_slot(w, w_slot, sw_slot, deq_stream);
        MUSE_CUDA_CHECK(cudaEventRecord(ev_deq_done[w_slot], deq_stream));
        pref_w_ptr   = w.d_weight;
        pref_w_slot  = w_slot;
        pref_sw_slot = sw_slot;
    }

    void prepare_x(const __nv_bfloat16* d_x, int M, int M_pad, int K, bool need_h32, bool x_is_h32, bool force_recompute, cudaStream_t stream) {
        if (!force_recompute && last_x_ptr == d_x && last_x_M == M && last_x_K == K && last_x_h32 == need_h32) {
            return;
        }
        const __nv_bfloat16* src = d_x;
        if (need_h32 && !x_is_h32) {
            hadamard32_bf16(d_x, d_h32_tmp, M, K, stream);
            src = d_h32_tmp;
        }
        k_bf16_to_row_fp8_pad<<<M_pad, 256, 0, stream>>>(src, d_x_fp8, d_sx, M, M_pad, K);
        last_x_ptr = d_x;
        last_x_M = M;
        last_x_K = K;
        last_x_h32 = need_h32;
    }
};

static Fp8PrefillState& fp8_state() {
    static Fp8PrefillState st;
    return st;
}

} // namespace

bool fp8_prefill_enabled() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("MUSE_PREFILL_PREC");
        if (env && (std::strcmp(env, "int8") == 0 || std::strcmp(env, "0") == 0)) mode = 0;
        else mode = 1;
    }
    return mode == 1;
}

void fp8_prefill_invalidate_x_cache() {
    auto& st = fp8_state();
    st.last_x_ptr = nullptr;
    st.pref_w_ptr = nullptr;
}

void fp8_prefill_prefetch_weight(const LinearWeight& w, cudaStream_t main_stream) {
    if (!fp8_prefill_enabled()) return;
    (void)main_stream;
    auto& st = fp8_state();
    st.ensure(64, w.N, w.K, false);
    if (st.pref_w_ptr == w.d_weight) return;
    st.launch_async_deq(w, 0, 2);
}

void fp8_prefill_get_x_buf(int M, int K, void** out_x_fp8, float** out_sx, int* out_M_pad) {
    const int M_pad = (M + 15) & ~15;
    auto& st = fp8_state();
    st.ensure(M_pad, 6656, K, false);
    if (out_x_fp8) *out_x_fp8 = st.d_x_fp8;
    if (out_sx)    *out_sx    = st.d_sx;
    if (out_M_pad) *out_M_pad = M_pad;
}

void fp8_prefill_mark_x_ready(const __nv_bfloat16* tag_ptr, int M, int K, bool is_h32) {
    auto& st = fp8_state();
    st.last_x_ptr = tag_ptr;
    st.last_x_M   = M;
    st.last_x_K   = K;
    st.last_x_h32 = is_h32;
}

bool fp8_prefill_linear_raw(
    const LinearWeight&  w,
    const __nv_bfloat16* d_in,
    int M, bool in_is_h32,
    Fp8PrefillRaw& out,
    cudaStream_t stream,
    const LinearWeight*  next_prefetch_w)
{
    if (!fp8_prefill_enabled() || M < 64 || (w.K & 15) != 0 || (w.N & 15) != 0 || w.N > 8192) {
        return false;
    }
    const int M_pad = (M + 15) & ~15;
    auto& st = fp8_state();
    const bool need_h32 = (w.kind == QuantKind::Jangh);
    const int max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
    const int max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
    st.ensure(M_pad, max_n, max_k, need_h32 && !in_is_h32);
    const LtPlan* plan = st.get_plan(M_pad, w.N, w.K);
    if (!plan) return false;

    int w_slot = 0, sw_slot = 0;
    if (st.pref_w_ptr == w.d_weight && st.pref_w_slot >= 0) {
        w_slot  = st.pref_w_slot;
        sw_slot = st.pref_sw_slot;
        st.pref_w_ptr = nullptr;
    } else {
        st.launch_async_deq(w, 0, 0);
        st.pref_w_ptr = nullptr;
    }

    const bool hit_prequant = (st.last_x_ptr == d_in && st.last_x_M == M && st.last_x_K == w.K && st.last_x_h32 == need_h32);
    st.prepare_x(d_in, M, M_pad, w.K, need_h32, in_is_h32, !hit_prequant, stream);

    MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[w_slot], 0));
    if (next_prefetch_w && (next_prefetch_w->K & 15) == 0 && (next_prefetch_w->N & 15) == 0) {
        const int nw_slot  = w_slot ^ 1;
        const int nsw_slot = (sw_slot == 0) ? 1 : 0;
        st.launch_async_deq(*next_prefetch_w, nw_slot, nsw_slot);
    }

    const float alpha = 1.0f, beta = 0.0f;
    if (cublasLtMatmul(st.lt, plan->op, &alpha, st.d_w_fp8[w_slot], plan->lA, st.d_x_fp8, plan->lB,
                       &beta, st.d_c0, plan->lC, st.d_c0, plan->lC, &plan->algo, st.d_ws, st.ws_bytes, stream)
        != CUBLAS_STATUS_SUCCESS) return false;
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[w_slot], stream));

    out.d_c0     = st.d_c0;
    out.d_sx     = st.d_sx;
    out.d_sw     = st.d_sw[sw_slot];
    out.d_x_fp8  = st.d_x_fp8;
    out.d_sx_alt = st.d_sx_alt;
    out.M_pad    = M_pad;
    out.sw_slot  = sw_slot;
    return true;
}

void fp8_prefill_finish_raw(
    const Fp8PrefillRaw& raw,
    const __nv_bfloat16* next_tag_ptr,
    int M, int K, bool next_is_h32, bool wrote_fp8,
    cudaStream_t stream)
{
    auto& st = fp8_state();
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[raw.sw_slot], stream));
    if (wrote_fp8 && next_tag_ptr) {
        std::swap(st.d_sx, st.d_sx_alt);
        st.last_x_ptr = next_tag_ptr;
        st.last_x_M   = M;
        st.last_x_K   = K;
        st.last_x_h32 = next_is_h32;
    } else {
        st.last_x_ptr = nullptr;
    }
}

bool fp8_prefill_linear(
    const LinearWeight& w,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_out_bf16,
    float* d_out_f32,
    int M, float out_mult, float softcap,
    bool x_is_h32, bool reuse_cached_x,
    cudaStream_t stream,
    const LinearWeight* next_prefetch_w)
{
    if (!fp8_prefill_enabled() || M < 64 || (w.K & 15) != 0 || (w.N & 15) != 0) {
        return false;
    }
    const int M_pad = (M + 15) & ~15;
    auto& st = fp8_state();
    const bool need_h32 = (w.kind == QuantKind::Jangh);
    const int max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
    const int max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
    st.ensure(M_pad, max_n, max_k, need_h32 && !x_is_h32);
    const LtPlan* plan = st.get_plan(M_pad, w.N, w.K);
    if (!plan) return false;

    int w_slot = 0, sw_slot = 0;
    if (st.pref_w_ptr == w.d_weight && st.pref_w_slot >= 0) {
        w_slot = st.pref_w_slot;
        sw_slot = st.pref_sw_slot;
        st.pref_w_ptr = nullptr;
    } else {
        st.launch_async_deq(w, 0, 0);
        st.pref_w_ptr = nullptr;
    }

    const bool hit_prequant = (st.last_x_ptr == d_x && st.last_x_M == M && st.last_x_K == w.K && st.last_x_h32 == need_h32);
    st.prepare_x(d_x, M, M_pad, w.K, need_h32, x_is_h32, !(reuse_cached_x || hit_prequant), stream);

    MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[w_slot], 0));
    if (next_prefetch_w && (next_prefetch_w->K & 15) == 0 && (next_prefetch_w->N & 15) == 0) {
        const int nw_slot  = w_slot ^ 1;
        const int nsw_slot = (sw_slot == 0) ? 1 : 0;
        st.launch_async_deq(*next_prefetch_w, nw_slot, nsw_slot);
    }

    const float alpha = 1.0f, beta = 0.0f;
    auto err = cublasLtMatmul(
        st.lt, plan->op, &alpha,
        st.d_w_fp8[w_slot], plan->lA,
        st.d_x_fp8, plan->lB,
        &beta,
        st.d_c0, plan->lC,
        st.d_c0, plan->lC,
        &plan->algo, st.d_ws, st.ws_bytes, stream);
    if (err != CUBLAS_STATUS_SUCCESS) return false;
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[w_slot], stream));

    const i64 n2 = static_cast<i64>(M) * (w.N >> 1);
    k_fp8_rescale_bf16<<<static_cast<int>((n2 + 255) / 256), 256, 0, stream>>>(
        st.d_c0, st.d_sx, st.d_sw[sw_slot], d_out_bf16, d_out_f32, M, w.N, out_mult, softcap);
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[sw_slot], stream));
    return true;
}

// Fused FP8 Linear + Dual-Eps Sandwich Residual Norm -> Direct Row-FP8 (+ optional H32)!
bool fp8_prefill_linear_sandwich(
    const LinearWeight& w,
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_x_res,
    const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_out_bf16,
    int M, float post_eps, float next_eps,
    bool in_is_h32, bool next_is_h32, bool write_fp8,
    cudaStream_t stream,
    const LinearWeight* next_prefetch_w)
{
    if (!fp8_prefill_enabled() || M < 64 || (w.K & 15) != 0 || (w.N & 15) != 0 || w.N > 8192) {
        return false;
    }
    const int M_pad = (M + 15) & ~15;
    auto& st = fp8_state();
    const bool need_h32 = (w.kind == QuantKind::Jangh);
    const int max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
    const int max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
    st.ensure(M_pad, max_n, max_k, need_h32 && !in_is_h32);
    const LtPlan* plan = st.get_plan(M_pad, w.N, w.K);
    if (!plan) return false;

    int w_slot = 0, sw_slot = 0;
    if (st.pref_w_ptr == w.d_weight && st.pref_w_slot >= 0) {
        w_slot = st.pref_w_slot;
        sw_slot = st.pref_sw_slot;
        st.pref_w_ptr = nullptr;
    } else {
        st.launch_async_deq(w, 0, 0);
        st.pref_w_ptr = nullptr;
    }

    const bool hit_prequant = (st.last_x_ptr == d_in && st.last_x_M == M && st.last_x_K == w.K && st.last_x_h32 == need_h32);
    st.prepare_x(d_in, M, M_pad, w.K, need_h32, in_is_h32, !hit_prequant, stream);

    MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[w_slot], 0));
    if (next_prefetch_w && (next_prefetch_w->K & 15) == 0 && (next_prefetch_w->N & 15) == 0) {
        const int nw_slot  = w_slot ^ 1;
        const int nsw_slot = (sw_slot == 0) ? 1 : 0;
        st.launch_async_deq(*next_prefetch_w, nw_slot, nsw_slot);
    }

    const float alpha = 1.0f, beta = 0.0f;
    if (cublasLtMatmul(st.lt, plan->op, &alpha, st.d_w_fp8[w_slot], plan->lA, st.d_x_fp8, plan->lB,
                       &beta, st.d_c0, plan->lC, st.d_c0, plan->lC, &plan->algo, st.d_ws, st.ws_bytes, stream)
        != CUBLAS_STATUS_SUCCESS) return false;
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[w_slot], stream));

    const bool do_fp8_out = write_fp8 && (d_next_norm_w != nullptr);
    k_fp8_rescale_sandwich_to_fp8<<<do_fp8_out ? M_pad : M, 256, 0, stream>>>(
        st.d_c0, st.d_sx, st.d_sw[sw_slot],
        d_x_res, d_post_norm_w, d_next_norm_w,
        do_fp8_out ? nullptr : d_next_out_bf16,
        st.d_x_fp8, st.d_sx_alt,
        M, M_pad, w.N, post_eps, next_eps, next_is_h32, do_fp8_out);
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[sw_slot], stream));

    if (do_fp8_out) {
        std::swap(st.d_sx, st.d_sx_alt);
        st.last_x_ptr = d_next_out_bf16; // marks d_norm_ as already pre-quantized in d_x_fp8!
        st.last_x_M   = M;
        st.last_x_K   = w.N;
        st.last_x_h32 = next_is_h32;
    } else {
        st.last_x_ptr = nullptr;
    }
    return true;
}

// Overlapped Q + AGate + K + V FP8 Prefill (+ async prefetch of o_proj behind Attention!)
bool fp8_prefill_qkva_overlapped(
    const LinearWeight& wq, const LinearWeight& wag, const LinearWeight& wk, const LinearWeight& wv,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_q, __nv_bfloat16* d_ag, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
    int M, cudaStream_t stream,
    const LinearWeight* next_prefetch_w)
{
    if (!fp8_prefill_enabled() || M < 64 || (wq.K & 15) != 0) return false;
    const int M_pad = (M + 15) & ~15;
    const LinearWeight* ws[4] = {&wq, &wag, &wk, &wv};
    __nv_bfloat16* outs[4]    = {d_q, d_ag, d_k, d_v};
    auto& st = fp8_state();
    int max_n = std::max({wq.N, wag.N, wk.N, wv.N});
    int max_k = wq.K;
    if (next_prefetch_w) {
        max_n = std::max(max_n, next_prefetch_w->N);
        max_k = std::max(max_k, next_prefetch_w->K);
    }
    st.ensure(M_pad, max_n, max_k, false);
    const LtPlan* plans[4];
    for (int i = 0; i < 4; ++i) {
        if ((ws[i]->N & 15) != 0) return false;
        plans[i] = st.get_plan(M_pad, ws[i]->N, ws[i]->K);
        if (!plans[i]) return false;
    }

    int cur = 0, cur_sw = 0;
    if (st.pref_w_ptr == ws[0]->d_weight && st.pref_w_slot >= 0) {
        cur    = st.pref_w_slot;
        cur_sw = st.pref_sw_slot;
        st.pref_w_ptr = nullptr;
    } else {
        st.launch_async_deq(*ws[0], 0, 0);
        st.pref_w_ptr = nullptr;
    }

    const bool hit_prequant = (st.last_x_ptr == d_x && st.last_x_M == M && st.last_x_K == wq.K && !st.last_x_h32);
    st.prepare_x(d_x, M, M_pad, wq.K, false, false, !hit_prequant, stream);

    const float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int nxt    = cur ^ 1;
        const int nxt_sw = (cur_sw == 0) ? 1 : 0;
        MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[cur], 0));
        if (i + 1 < 4) {
            st.launch_async_deq(*ws[i + 1], nxt, nxt_sw);
            st.pref_w_ptr = nullptr;
        } else if (next_prefetch_w && (next_prefetch_w->K & 15) == 0 && (next_prefetch_w->N & 15) == 0) {
            // Overlap o_proj dequant behind v_proj GEMM + QK-Norm/RoPE + Attention!!
            st.launch_async_deq(*next_prefetch_w, nxt, 2);
        }
        if (cublasLtMatmul(st.lt, plans[i]->op, &alpha,
                           st.d_w_fp8[cur], plans[i]->lA, st.d_x_fp8, plans[i]->lB,
                           &beta, st.d_c0, plans[i]->lC, st.d_c0, plans[i]->lC,
                           &plans[i]->algo, st.d_ws, st.ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[cur], stream));
        const i64 n2 = static_cast<i64>(M) * (ws[i]->N >> 1);
        k_fp8_rescale_bf16<<<static_cast<int>((n2 + 255) / 256), 256, 0, stream>>>(
            st.d_c0, st.d_sx, st.d_sw[cur_sw], outs[i], nullptr, M, ws[i]->N, 1.0f, 0.0f);
        MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[cur_sw], stream));
        cur    = nxt;
        cur_sw = nxt_sw;
    }
    return true;
}

// Overlapped Gate + Up + Vectorized Fused SwiGLU -> Direct FP8 (+ async prefetch of down_proj behind Up GEMM!!)
bool fp8_prefill_fused_gate_up_swiglu(
    const LinearWeight& wg,
    const LinearWeight& wu,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_out_act,
    int M, bool x_is_h32, bool next_down_is_jangh,
    cudaStream_t stream,
    const LinearWeight* next_prefetch_w)
{
    if (!fp8_prefill_enabled() || M < 64 || wg.N != wu.N || wg.K != wu.K ||
        (wg.K & 15) != 0 || (wg.N & 31) != 0) {
        return false;
    }
    const int M_pad = (M + 15) & ~15;
    auto& st = fp8_state();
    const bool need_h32 = (wg.kind == QuantKind::Jangh);
    if ((wu.kind == QuantKind::Jangh) != need_h32) return false;

    const int max_n = next_prefetch_w ? std::max(wg.N, next_prefetch_w->N) : wg.N;
    const int max_k = next_prefetch_w ? std::max({wg.K, wg.N, next_prefetch_w->K}) : std::max(wg.K, wg.N);
    st.ensure(M_pad, max_n, max_k, need_h32 && !x_is_h32);
    const LtPlan* plan = st.get_plan(M_pad, wg.N, wg.K);
    if (!plan) return false;

    int g_slot = 0, g_sw = 0;
    if (st.pref_w_ptr == wg.d_weight && st.pref_w_slot >= 0) {
        g_slot = st.pref_w_slot;
        g_sw   = st.pref_sw_slot;
        st.pref_w_ptr = nullptr;
    } else {
        st.launch_async_deq(wg, 0, 0);
        st.pref_w_ptr = nullptr;
    }
    const int u_slot = g_slot ^ 1;
    const int u_sw   = (g_sw == 0) ? 1 : 0;

    const bool hit_prequant = (st.last_x_ptr == d_x && st.last_x_M == M && st.last_x_K == wg.K && st.last_x_h32 == need_h32);
    st.prepare_x(d_x, M, M_pad, wg.K, need_h32, x_is_h32, !hit_prequant, stream);

    const float alpha = 1.0f, beta = 0.0f;
    // 1. Wait for gate dequant -> launch up dequant in parallel with gate GEMM!
    MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[g_slot], 0));
    st.launch_async_deq(wu, u_slot, u_sw);
    st.pref_w_ptr = nullptr;

    if (cublasLtMatmul(st.lt, plan->op, &alpha, st.d_w_fp8[g_slot], plan->lA, st.d_x_fp8, plan->lB,
                       &beta, st.d_c0, plan->lC, st.d_c0, plan->lC, &plan->algo, st.d_ws, st.ws_bytes, stream)
        != CUBLAS_STATUS_SUCCESS) return false;
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[g_slot], stream));

    // 2. IMMEDIATELY prefetch down_proj into `g_slot` + `sw_slot 2` (NOT touching `d_sw[g_sw]`!)
    //    so 100% of down_proj dequant (~1.6 ms) hides behind up_proj GEMM (2.68 ms) + SwiGLU!!
    if (next_prefetch_w && (next_prefetch_w->K & 15) == 0 && (next_prefetch_w->N & 15) == 0) {
        st.launch_async_deq(*next_prefetch_w, g_slot, 2);
    }

    // 3. Wait for up dequant (already done during gate GEMM!) -> run up GEMM!
    MUSE_CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_deq_done[u_slot], 0));
    if (cublasLtMatmul(st.lt, plan->op, &alpha, st.d_w_fp8[u_slot], plan->lA, st.d_x_fp8, plan->lB,
                       &beta, st.d_c1, plan->lC, st.d_c1, plan->lC, &plan->algo, st.d_ws, st.ws_bytes, stream)
        != CUBLAS_STATUS_SUCCESS) return false;
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_w_done[u_slot], stream));

    // 4. Vectorized Fused SwiGLU + RowRescale -> Direct Row-FP8 (+ H32 if down_proj is JANGH2!)
    k_fp8_fused_swiglu_to_row_fp8<<<M_pad, 256, 0, stream>>>(
        st.d_c0, st.d_c1, st.d_sx, st.d_sw[g_sw], st.d_sw[u_sw],
        st.d_x_fp8, st.d_sx_alt, M, M_pad, wg.N, next_down_is_jangh);
    std::swap(st.d_sx, st.d_sx_alt);
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[g_sw], stream));
    MUSE_CUDA_CHECK(cudaEventRecord(st.ev_sw_done[u_sw], stream));

    st.last_x_ptr = d_out_act;
    st.last_x_M   = M;
    st.last_x_K   = wg.N;
    st.last_x_h32 = next_down_is_jangh;
    return true;
}

} // namespace muse::kernels
