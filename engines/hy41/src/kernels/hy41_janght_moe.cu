// ============================================================================
// hy41_janght_moe.cu — LatentMoE with JANGHT routed experts (smaller than NVFP4)
//
// The kernels are the Spark paths of engines/ds41j/src/kernels/ds41j_janght_moe.cu, cut down to
// Hy4.1-flash: 512 experts, top-16, 1536-wide latent, 1536/768/384 intermediate on 1x/2x/4x.
// Not carried over: host-mapped staging, the RTX PRO paths, FP8 prefill, row trimming.
//
//   M = 1        every routed expert once, FP16 tensor cores, weights decoded in registers
//   M = 2..64    experts grouped, same arithmetic in the same order as M = 1
//   M > 64       prefill, MXFP4 activations x E2M1 weights (HY41_PREFILL_JANGHT_EXACT=1 uses the
//                exact path in 64-row pieces instead: slow, for judging what the 4-bit step costs)
//
// Launch sizes depend on M only and nothing syncs with the host, so CUDA Graphs can capture it.
// Format: hy41_janght.h
// ============================================================================

#include "hy41_kernels.h"
#include "hy41_weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace hy41::kernels {
namespace {

#define HY41_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[hy41_janght] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

constexpr int   kExactRows  = 64; // most rows of one grouped exact step
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32  = 0.1767766952966369f;


__device__ __forceinline__ uint32_t fshr_u32(uint32_t lo, uint32_t hi, int sh) {
    return __funnelshift_r(lo, hi, sh);
}

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ void cp_async16_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async8_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async8_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async4_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async4_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16864_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2_moe(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint32_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                     (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

__device__ __forceinline__ uint32_t cvt_h2_e2m1x2_moe(__half2 h) {
    const float2 f = __half22float2(h);
    return cvt_f32x2_e2m1x2_moe(f.x, f.y);
}

__device__ __forceinline__ uint8_t mxfp4_ceil_pow2_ue8m0_early(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ int swz_dec_a(int r, int c16) {
    return (c16 ^ (r & 7)) << 2;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

template <uint32_t MULT>
__device__ __forceinline__ __half2 decode_trellis_raw_h2(uint32_t st12) {
    uint32_t p = ((st12 * MULT) & kJangtMask) | kJangtOrb;
    return *reinterpret_cast<const __half2*>(&p);
}

__device__ __forceinline__ float ds_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

template <int BITS>
__device__ __forceinline__ uint16_t jangh_level_h16(int idx) {
    if constexpr (BITS == 2) {
        constexpr uint16_t kLv2[4] = {0xbe0bu, 0xb73fu, 0x373fu, 0x3e0bu};
        return kLv2[idx];
    } else if constexpr (BITS == 3) {
        constexpr uint16_t kLv3[8] = {0xc04bu, 0xbd70u, 0xb9f8u, 0xb396u, 0x3396u, 0x39f8u, 0x3d70u, 0x404bu};
        return kLv3[idx];
    } else {
        constexpr uint16_t kLv4[16] = {
            0xc161u, 0xc048u, 0xbeb0u, 0xbd18u, 0xbb74u, 0xb913u, 0xb5e3u, 0xafb6u,
            0x2fb6u, 0x35e3u, 0x3913u, 0x3b74u, 0x3d18u, 0x3eb0u, 0x4048u, 0x4161u
        };
        return kLv4[idx];
    }
}

__device__ __forceinline__ int swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

// ============================================================================
// Exact path (1 to 64 rows)
// ============================================================================

// Lists each expert hit by the step once per 16 rows, so its weights are read once for all of them
__global__ void __launch_bounds__(256, 4) k_group_decode_experts_spark(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * GRP_MAX]
    int32_t* __restrict__ d_num_grps,             // [1]
    int32_t* __restrict__ d_tile_ctr,             // [4] (zeroed for CUDA-Graph-safe dynamic work-stealing!)
    int routes
) {
    constexpr int GRP_MAX   = 16;
    constexpr int GRP_SHIFT = 4;
    constexpr int GRP_MASK  = GRP_MAX - 1;
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_exp_g0[kNumRoutedExperts];
    __shared__ int32_t s_route_pos[kExactRows * kTopK];
    __shared__ int32_t s_ng;

    const int tid = threadIdx.x;
    for (int e = tid; e < kNumRoutedExperts; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < kNumRoutedExperts) {
            s_route_pos[r] = atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        const int c = s_cnt[e];
        if (c > 0) {
            const int n_g = (c + GRP_MASK) >> GRP_SHIFT;
            const int g0  = atomicAdd(&s_ng, n_g);
            s_exp_g0[e]   = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = e;
                grp_cnt[g0 + k] = min(GRP_MAX, c - k * GRP_MAX);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < kNumRoutedExperts) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e] + (p >> GRP_SHIFT);
            grp_slots[g * GRP_MAX + (p & GRP_MASK)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
}

// H128 input rotation held in registers: 6 warps x 2 blocks (1536), 6 x 1 (768) or 3 x 1 (384)
template <int N_WARPS, int MAX_BLKS_PER_WARP>
__global__ void __launch_bounds__(N_WARPS * 32, 4) k_jangt_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    float* __restrict__ out_bias,                 // [out_rows]
    float inv_sd0, float inv_sd1,
    float bias0, float bias1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 12, 6 or 3

    __shared__ int32_t s_oc[16];
    __shared__ float   s_wmax[N_WARPS];
    __shared__ float   s_wsum[N_WARPS];
    __shared__ float   s_inv_sc;

    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    if (tid < 16) {
        const int cg = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
        s_oc[tid] = cg;
    }
    if (n_out > 0) __syncthreads();

    float local_max  = 0.0f;
    float local_bias = 0.0f;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;
    float r0[MAX_BLKS_PER_WARP], r1[MAX_BLKS_PER_WARP], r2[MAX_BLKS_PER_WARP], r3[MAX_BLKS_PER_WARP];

#pragma unroll
    for (int il = 0; il < MAX_BLKS_PER_WARP; ++il) {
        const int blk = warp + il * N_WARPS;
        if (blk < n_blk128) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xffff0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xffff0000u);

            float4 s4 = *reinterpret_cast<const float4*>(su + i0);
            if (csr) {
                float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j >= n_out) break;
                    int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            local_bias = fmaf(bias0, v0 + v2, fmaf(bias1, v1 + v3, local_bias));
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max  = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_wmax[warp] = local_max;
        s_wsum[warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        float amax = warp_max((lane < N_WARPS) ? s_wmax[lane] : 0.0f);
        float btot = warp_sum((lane < N_WARPS) ? s_wsum[lane] : 0.0f);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 128.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_inv_sc = 1.0f / sc;
            out_sc[row]   = sc;
            out_bias[row] = btot;
        }
    }
    __syncthreads();

    const float inv_sc = s_inv_sc;
    uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(row) * (K >> 1));
#pragma unroll
    for (int il = 0; il < MAX_BLKS_PER_WARP; ++il) {
        const int blk = warp + il * N_WARPS;
        if (blk < n_blk128) {
            const __half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            const __half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                 *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

// Zero-s_rot-SMEM 9-warp (288t) H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K = 1536, 768 or 384)
template <int MAX_BLKS>
__global__ void __launch_bounds__(288, 4) k_jangh_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;                    
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ float s_wmax[9];
    __shared__ float s_inv_sc;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    float rv[MAX_BLKS];
    float local_max = 0.0f;

#pragma unroll
    for (int il = 0; il < MAX_BLKS; ++il) {
        const int blk = warp + il * 9;
        if (blk < n_blk32) {
            const float v = warp_fwht32(__bfloat162float(xr[(blk << 5) + lane]));
            rv[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = warp_max((lane < 9) ? s_wmax[lane] : 0.0f);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_inv_sc = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = s_inv_sc;
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
#pragma unroll
    for (int il = 0; il < MAX_BLKS; ++il) {
        const int blk = warp + il * 9;
        if (blk < n_blk32) {
            const float v0 = rv[il] * inv_sc;
            const float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
}

// Wave D6: Full-Tile 512B 4x-MLP Sequential-Burst High-Occupancy 0-ULP Split-Gate/Up Single-Hit Blackwell FP16 TC (M == 1):
//   - Warp 0 = Gate, Warp 1 = Up (64t, BN=8, direct dim3(n_rb, routes) -> 0 loop, 0 div, 1 barrier!)
//   - Stages all 8*W words per warp in dynamic SMEM (10.1 KiB jt1 -> 9 CTAs/SM, 15.1 KiB jt1.5 -> 6 CTAs/SM!)
//     via 100% coalesced 32-lane 512B 4x-MLP uint4 bursts -> ZERO ring barriers, ZERO nxt regs (~58 regs, 0 spills!)
//   - Direct __ldg(x_u32) -> exact mma.m16n8k16.f16 in IDENTICAL K-order to k_jangt_pair_swiglu_tc -> 0-ULP BIT-EXACT!
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, (STEP_BITS <= 8) ? 9 : ((STEP_BITS <= 12) ? 6 : 4)) k_jangt_pair_swiglu_tc_s1(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K]
    const int32_t* __restrict__ topk_ids,         // [routes]
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int W, int routes, int n_out, float swiglu_limit, bool x_per_route
) {
    const int rb  = static_cast<int>(blockIdx.x);
    const int grp = static_cast<int>(blockIdx.y);
    const int n_rb = N >> 3;
    if (rb >= n_rb || grp >= routes) return;

    extern __shared__ uint32_t s_w_dyn[];          // [2][8 * W] (10.1 KiB jt1, 15.1 KiB jt1.5, 0 bank conflicts!)
    __shared__ float s_gate[8];                    // 32 B Gate -> Up SwiGLU handoff

    const int tid   = threadIdx.x;                 // 0..63
    const int warp  = tid >> 5;                    // 0 = Gate, 1 = Up
    const int lane  = tid & 31;
    const int g     = lane >> 2;                   // 0..7
    const int t     = lane & 3;                    // 0..3
    const int sh_t  = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int kh2   = K >> 1;
    const int n_kt  = K >> 7;                      

    const uint32_t* w_packed = (warp == 0) ? g_packed : u_packed;
    const float*    w_scale  = (warp == 0) ? g_scale  : u_scale;
    const int32_t*  w_ocol   = (warp == 0) ? g_ocol   : u_ocol;
    const __half*   w_wout   = (warp == 0) ? g_wout   : u_wout;

    const int row0  = rb * 8;
    const int e     = topk_ids[grp];
    const int x_idx = x_per_route ? grp : 0;
    const size_t eo = static_cast<size_t>(e) * N;
    const uint32_t* wp_raw = w_packed + (eo + row0) * W;
    const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(x_h2 + static_cast<size_t>(x_idx) * kh2);

    const bool aligned_u4 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(wp_raw) & 15u) == 0u);
    if (aligned_u4) {
        const int tot_u4 = W * 2;                  // 8 * W / 4 = exact 2 * W!
        const uint4* src4 = reinterpret_cast<const uint4*>(wp_raw);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * tot_u4;
        int idx = lane;
        for (; idx + 96 < tot_u4; idx += 128) {
            const uint4 v0 = ld_stream_u4(src4 + idx);
            const uint4 v1 = ld_stream_u4(src4 + idx + 32);
            const uint4 v2 = ld_stream_u4(src4 + idx + 64);
            const uint4 v3 = ld_stream_u4(src4 + idx + 96);
            dst4[idx]      = v0;
            dst4[idx + 32] = v1;
            dst4[idx + 64] = v2;
            dst4[idx + 96] = v3;
        }
#pragma unroll 1
        for (; idx < tot_u4; idx += 32) {
            dst4[idx] = ld_stream_u4(src4 + idx);
        }
    } else {
        const int tot_w = 8 * W;
        uint32_t* dst = s_w_dyn + warp * tot_w;
        for (int idx = lane; idx < tot_w; idx += 32) dst[idx] = ld_stream_u32(wp_raw + idx);
    }
    __syncwarp();

    const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * W;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    constexpr int KT_WORDS = STEP_BITS >> 1;       // 4, 6, 8, 10, 12 words per kt=128
    constexpr int RW_N     = KT_WORDS + 1;         // 5, 7, 9, 11, 13 words incl. lookahead
    for (int kt = 0; kt < n_kt; ++kt) {
        uint32_t rw[RW_N];
        const uint32_t* sw_kt = sw_row + kt * KT_WORDS;
#pragma unroll
        for (int wi = 0; wi < RW_N; ++wi) rw[wi] = sw_kt[wi];

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kp = kt * 64 + ks * 8;
            const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
            const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;

            const int bit0 = (ks << 1) * STEP_BITS;
            const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
            const uint32_t kr0 = (sh0 == 0) ? rw[wi0] : fshr_u32(rw[wi0], rw[wi0 + 1], sh0);
            const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

            const int bit1 = ((ks << 1) + 1) * STEP_BITS;
            const int wi1  = bit1 >> 5, sh1 = bit1 & 31;
            const uint32_t kr1 = (sh1 == 0) ? rw[wi1] : fshr_u32(rw[wi1], rw[wi1 + 1], sh1);
            const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

            mma_m16n8k16_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
    }

    float y0 = 0.0f, y1 = 0.0f;
    const int col0 = row0 + t * 2;
    if (g == 0) {
        const float xsc  = x_sc[x_idx];
        const float xb   = x_bias[x_idx];
        const float wsc0 = w_scale[eo + col0];
        const float wsc1 = w_scale[eo + col0 + 1];
        y0 = fmaf(d0 * xsc, wsc0, xb * wsc0);
        y1 = fmaf(d1 * xsc, wsc1, xb * wsc1);
        if constexpr (HAS_OUTLIERS) {
            if (w_ocol != nullptr) {
                const int32_t* oc_e = w_ocol + static_cast<size_t>(e) * n_out;
                const __half* wo0 = w_wout + (eo + col0) * n_out;
                const __half* wo1 = w_wout + (eo + col0 + 1) * n_out;
                for (int oj = 0; oj < n_out; ++oj) {
                    const int oc = oc_e[oj];
                    if (oc >= 0) {
                        const float xv = __bfloat162float(x_raw[oc]);
                        y0 = fmaf(xv, __half2float(wo0[oj]), y0);
                        y1 = fmaf(xv, __half2float(wo1[oj]), y1);
                    }
                }
            }
        }
        if (warp == 0) {
            s_gate[t * 2 + 0] = y0;
            s_gate[t * 2 + 1] = y1;
        }
    }
    __syncthreads();
    if (warp == 1 && g == 0) {
        const float g0 = s_gate[t * 2 + 0];
        const float g1 = s_gate[t * 2 + 1];
        *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(grp) * N + col0) =
            __floats2bfloat162_rn(ds_swiglu(g0, y0, swiglu_limit), ds_swiglu(g1, y1, swiglu_limit));
    }
}

// Wave D10: Zero-Bank-Conflict [68] 16-Byte L1::no_allocate ld_stream_u4 Ring (5 CTAs/SM, 0 spills!)
//           + union nxt_g/nxt_u (-16 live regs vs D5!) + compile-time rw[5] preload on jt1 + dynamic d_tile_ctr!
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, 5) k_jangt_pair_swiglu_tc(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K] (for outliers)
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2] (reads [0])
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic work-stealing counter
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    constexpr int NWARPS = 2;
    constexpr int BN = NWARPS * 8;                // 16 rows/CTA, 5 CTAs/SM, 0 spills!
    constexpr int KT_WORDS = STEP_BITS >> 1;      // 4, 6, 8, 10, 12
    constexpr int RW_N     = KT_WORDS + 1;        // 5, 7, 9, 11, 13
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;
    const int n_rb = N >> 4;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t sA[2][16][64];     // 8,192 B
    alignas(16) __shared__ uint32_t s_wg[NWARPS][8][68]; // 4,352 B (stride 68 % 32 == 4 -> 0 bank conflicts!)
    alignas(16) __shared__ uint32_t s_wu[NWARPS][8][68]; // 4,352 B (stride 68 % 32 == 4 -> 0 bank conflicts!)
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_xidxs[16];
    __shared__ float   s_xsc[16];
    __shared__ float   s_xbias[16];
    __shared__ float   s_xout_g[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ float   s_xout_u[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ int     s_tidx;

    const int tid   = threadIdx.x;                 // 0..63
    const int warp  = tid >> 5;                    // 0..1
    const int lane  = tid & 31;
    const int g     = lane >> 2;                   // 0..7
    const int t     = lane & 3;                    // 0..3
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;                  // 0..3
    const int c16_a   = tid & 15;
    const int r_grp   = lane >> 3;                 // 0..3 (16B uint4 burst!)
    const int u8      = lane & 7;                  // 0..7 (8 x 16B = 128B full cache line!)
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int kh2  = K >> 1;
    const int n_kt = K >> 7;                       

    int tidx = 0;
    if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp = tidx / n_rb;
        const int rb  = tidx - grp * n_rb;
        const int row0_w = rb * BN + warp * 8;

        const int e   = grp_exp[grp];
        const int cnt = grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if (tid < 16) {
            const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            const int xi = x_per_route ? sl : (sl / topk);
            s_slots[tid] = sl;
            s_xidxs[tid] = xi;
            s_xsc[tid]   = (tid < cnt) ? x_sc[xi] : 0.0f;
            s_xbias[tid] = (tid < cnt) ? x_bias[xi] : 0.0f;
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            for (int idx = tid; idx < cnt * n_out; idx += 64) {
                const int om  = idx / n_out;
                const int oj  = idx - om * n_out;
                const int tok = s_slots[om] / topk;
                const int cg  = g_ocol ? g_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                const int cu  = u_ocol ? u_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout_g[om][oj] = (cg >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cg]) : 0.0f;
                s_xout_u[om][oj] = (cu >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cu]) : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                       reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                       rm_a < cnt);
            if (cnt > 4) {
                const int rb1 = rm_a + 4;
                cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb1]) * kh2) + kt_idx * 16 + c16_a,
                           rb1 < cnt);
            }
            if (cnt > 8) {
                const int rb2 = rm_a + 8;
                cp_async16(&sA[stg][rb2][swz_dec_a(rb2, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb2]) * kh2) + kt_idx * 16 + c16_a,
                           rb2 < cnt);
            }
            if (cnt > 12) {
                const int rb3 = rm_a + 12;
                cp_async16(&sA[stg][rb3][swz_dec_a(rb3, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb3]) * kh2) + kt_idx * 16 + c16_a,
                           rb3 < cnt);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        load_sa(0, 0);

        const uint32_t* gp_raw = g_packed + (eo + row0_w) * W;
        const uint32_t* up_raw = u_packed + (eo + row0_w) * W;
        const int  row_shift  = ((W & 3) == 2) ? 2 : 0;
        const int  W4_lim     = (W + row_shift + 3) >> 2;
        const int  r_off      = (g & 1) ? row_shift : 0;

        uint4 nxt_g[2], nxt_u[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r_grp + i * 4;
            const size_t off_w = static_cast<size_t>(r) * W - ((r & 1) ? row_shift : 0);
            const uint4* rpg4 = reinterpret_cast<const uint4*>(gp_raw + off_w);
            const uint4* rpu4 = reinterpret_cast<const uint4*>(up_raw + off_w);
            const uint4 g0 = ld_stream_u4(rpg4 + 0 + u8);
            const uint4 g1 = (8 + u8 < W4_lim) ? ld_stream_u4(rpg4 + 8 + u8) : make_uint4(0u, 0u, 0u, 0u);
            nxt_g[i]    = (16 + u8 < W4_lim) ? ld_stream_u4(rpg4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 u0 = ld_stream_u4(rpu4 + 0 + u8);
            const uint4 u1 = (8 + u8 < W4_lim) ? ld_stream_u4(rpu4 + 8 + u8) : make_uint4(0u, 0u, 0u, 0u);
            nxt_u[i]    = (16 + u8 < W4_lim) ? ld_stream_u4(rpu4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_wg[warp][r][ 0 + u8 * 4]) = g0;
            *reinterpret_cast<uint4*>(&s_wg[warp][r][32 + u8 * 4]) = g1;
            *reinterpret_cast<uint4*>(&s_wu[warp][r][ 0 + u8 * 4]) = u0;
            *reinterpret_cast<uint4*>(&s_wu[warp][r][32 + u8 * 4]) = u1;
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        int loaded_half = 2;

        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < n_kt) load_sa(kt + 1, nxt);

            const int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1 + row_shift;
            const int need_half   = (w_max_plus1 >> 5) + 1;
            if (need_half > loaded_half) {
                __syncwarp();
                const int h       = loaded_half;
                const int dst_off = (h & 1) ? 32 : 0;
                const int pf_u4 = (h + 1) * 8 + u8;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = r_grp + i * 4;
                    const size_t off_w = static_cast<size_t>(r) * W - ((r & 1) ? row_shift : 0);
                    *reinterpret_cast<uint4*>(&s_wg[warp][r][dst_off + u8 * 4]) = nxt_g[i];
                    *reinterpret_cast<uint4*>(&s_wu[warp][r][dst_off + u8 * 4]) = nxt_u[i];
                    nxt_g[i] = (pf_u4 < W4_lim) ? ld_stream_u4(reinterpret_cast<const uint4*>(gp_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                    nxt_u[i] = (pf_u4 < W4_lim) ? ld_stream_u4(reinterpret_cast<const uint4*>(up_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();
                ++loaded_half;
            }

            if constexpr (STEP_BITS <= 8) {
                const int w0 = kt * KT_WORDS + r_off;
                uint32_t rwg[RW_N], rwu[RW_N];
#pragma unroll
                for (int wi = 0; wi < RW_N; ++wi) {
                    const int idx64 = (w0 + wi) & 63;
                    rwg[wi] = s_wg[warp][g][idx64];
                    rwu[wi] = s_wu[warp][g][idx64];
                }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                    const int bit0 = (ks << 1) * STEP_BITS;
                    const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
                    const int bit1 = ((ks << 1) + 1) * STEP_BITS;
                    const int wi1  = bit1 >> 5, sh1 = bit1 & 31;

                    const uint32_t kg0 = (sh0 == 0) ? rwg[wi0] : fshr_u32(rwg[wi0], rwg[wi0 + 1], sh0);
                    const uint32_t kg1 = (sh1 == 0) ? rwg[wi1] : fshr_u32(rwg[wi1], rwg[wi1 + 1], sh1);
                    const uint32_t bg0 = (((((kg0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t bg1 = (((((kg1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);

                    const uint32_t ku0 = (sh0 == 0) ? rwu[wi0] : fshr_u32(rwu[wi0], rwu[wi0 + 1], sh0);
                    const uint32_t ku1 = (sh1 == 0) ? rwu[wi1] : fshr_u32(rwu[wi1], rwu[wi1 + 1], sh1);
                    const uint32_t bu0 = (((((ku0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t bu1 = (((((ku1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                    const int q0   = (kt << 4) + (ks << 1);
                    const int bit0 = q0 * STEP_BITS;
                    const int wi0  = (bit0 >> 5) + r_off, sh0 = bit0 & 31;
                    const int bit1 = (q0 + 1) * STEP_BITS;
                    const int wi1  = (bit1 >> 5) + r_off, sh1 = bit1 & 31;
                    const int i0a = wi0 & 63, i0b = (wi0 + 1) & 63;
                    const int i1a = wi1 & 63, i1b = (wi1 + 1) & 63;

                    const uint32_t kg0 = (sh0 == 0) ? s_wg[warp][g][i0a] : fshr_u32(s_wg[warp][g][i0a], s_wg[warp][g][i0b], sh0);
                    const uint32_t kg1 = (sh1 == 0) ? s_wg[warp][g][i1a] : fshr_u32(s_wg[warp][g][i1a], s_wg[warp][g][i1b], sh1);
                    const uint32_t bg0 = (((((kg0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t bg1 = (((((kg1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);

                    const uint32_t ku0 = (sh0 == 0) ? s_wu[warp][g][i0a] : fshr_u32(s_wu[warp][g][i0a], s_wu[warp][g][i0b], sh0);
                    const uint32_t ku1 = (sh1 == 0) ? s_wu[warp][g][i1a] : fshr_u32(s_wu[warp][g][i1a], s_wu[warp][g][i1b], sh1);
                    const uint32_t bu0 = (((((ku0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t bu1 = (((((ku1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
                }
            }
            if (kt + 1 < n_kt) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const int col0 = row0_w + t * 2;
        const float gs0 = g_scale[eo + col0],     gs1 = g_scale[eo + col0 + 1];
        const float us0 = u_scale[eo + col0],     us1 = u_scale[eo + col0 + 1];
        const __half* gwo0 = HAS_OUTLIERS ? (g_wout + (eo + col0) * n_out) : nullptr;
        const __half* gwo1 = HAS_OUTLIERS ? (g_wout + (eo + col0 + 1) * n_out) : nullptr;
        const __half* uwo0 = HAS_OUTLIERS ? (u_wout + (eo + col0) * n_out) : nullptr;
        const __half* uwo1 = HAS_OUTLIERS ? (u_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float vg0, float vg1, float vu0, float vu1) {
            if (m_idx >= cnt) return;
            const float xs = s_xsc[m_idx], xb = s_xbias[m_idx];
            float yg0 = fmaf(vg0 * xs, gs0, xb * gs0);
            float yg1 = fmaf(vg1 * xs, gs1, xb * gs1);
            float yu0 = fmaf(vu0 * xs, us0, xb * us0);
            float yu1 = fmaf(vu1 * xs, us1, xb * us1);
            if constexpr (HAS_OUTLIERS) {
                for (int oj = 0; oj < n_out; ++oj) {
                    const float xog = s_xout_g[m_idx][oj];
                    const float xou = s_xout_u[m_idx][oj];
                    yg0 = fmaf(xog, __half2float(gwo0[oj]), yg0);
                    yg1 = fmaf(xog, __half2float(gwo1[oj]), yg1);
                    yu0 = fmaf(xou, __half2float(uwo0[oj]), yu0);
                    yu1 = fmaf(xou, __half2float(uwo1[oj]), yu1);
                }
            }
            const __nv_bfloat162 out2 = __floats2bfloat162_rn(
                ds_swiglu(yg0, yu0, swiglu_limit), ds_swiglu(yg1, yu1, swiglu_limit));
            *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(s_slots[m_idx]) * N + col0) = out2;
        };

        emit_pair(g, dg0, dg1, du0, du1);
        emit_pair(g + 8, dg2, dg3, du2, du3);
        __syncthreads();
        if (d_tile_ctr != nullptr) {
            if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
            __syncthreads();
            tidx = s_tidx;
        } else {
            tidx += static_cast<int>(gridDim.x);
        }
    }
}

// Mode: 0 = Grouped (cnt 2..16), 1 = DirectM1 (topk_ids, cnt=1, 64t high-occ!), 2 = Grp1 (grp1_exp/grp1_slot, cnt=1)
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
__global__ void __launch_bounds__((Mode == 1) ? 64 : 128, (Mode == 1) ? 10 : ((Mode == 2) ? 5 : 4)) k_jangt_down_tc(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const float* __restrict__ mid_bias,           // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const int32_t* __restrict__ topk_ids,         // Mode==1: topk_ids, Mode==2: grp1_exp
    const int32_t* __restrict__ grp_exp,          // Mode==0: grp_exp,  Mode==2: grp1_slot
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic work-stealing (Mode==0)
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int W, int routes, int n_out
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = (Mode == 1) ? 2 : 4;
    constexpr int BN = NWARPS * 8;                // 16 rows/CTA (Mode==1, 2x occupancy!) or 32 rows/CTA (Mode==0/2)
    const int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    const int n_rb = (Mode == 1) ? (N >> 4) : (N >> 5);
    const int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];         // [NWARPS][8 * W]
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float   s_xsc[IsSingle ? 1 : 16];
    __shared__ float   s_xbias[IsSingle ? 1 : 16];
    __shared__ float   s_xout[HAS_OUTLIERS ? (IsSingle ? 1 : 16) : 1][8];
    __shared__ int     s_tidx;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;
    const int c16_a   = tid & 15;
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int kh2  = K >> 1;
    const int n_kt = K >> 7;
    const int tot_u4 = W * 2;

    int tidx = 0;
    if constexpr (Mode == 1) {
        if (static_cast<int>(blockIdx.x) >= n_rb || static_cast<int>(blockIdx.y) >= routes) return;
        tidx = static_cast<int>(blockIdx.y) * n_rb + static_cast<int>(blockIdx.x);
    } else if (!IsSingle && d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp = (Mode == 1) ? static_cast<int>(blockIdx.y) : (tidx / n_rb);
        const int rb  = (Mode == 1) ? static_cast<int>(blockIdx.x) : (tidx - grp * n_rb);
        const int row0_w = rb * BN + warp * 8;

        const int e   = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        const int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        const int cnt = IsSingle ? 1 : grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid]   = (tid < cnt) ? mid_sc[sl] : 0.0f;
                s_xbias[tid] = (tid < cnt) ? mid_bias[sl] : 0.0f;
            }
            __syncthreads();
        }

        if constexpr (HAS_OUTLIERS && !IsSingle) {
            for (int idx = tid; idx < cnt * n_out; idx += 128) {
                const int om = idx / n_out;
                const int oj = idx - om * n_out;
                const int sl = s_slots[om];
                const int c  = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout[om][oj] = (c >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(sl) * K + c]) : 0.0f;
            }
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    const int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rb1]) * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                asm volatile("cp.async.commit_group;\n");
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(
            d_packed + (eo + row0_w) * W);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * tot_u4;
        int idx = lane;
        for (; idx + 96 < tot_u4; idx += 128) {
            const uint4 v0 = ld_stream_u4(src4 + idx);
            const uint4 v1 = ld_stream_u4(src4 + idx + 32);
            const uint4 v2 = ld_stream_u4(src4 + idx + 64);
            const uint4 v3 = ld_stream_u4(src4 + idx + 96);
            dst4[idx]      = v0;
            dst4[idx + 32] = v1;
            dst4[idx + 64] = v2;
            dst4[idx + 96] = v3;
        }
#pragma unroll 1
        for (; idx < tot_u4; idx += 32) {
            dst4[idx] = ld_stream_u4(src4 + idx);
        }
        if constexpr (!IsSingle) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + static_cast<size_t>(sl1) * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * W;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        constexpr int KT_WORDS = STEP_BITS >> 1;
        constexpr int RW_N     = KT_WORDS + 1;
        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

            uint32_t rw[RW_N];
            const uint32_t* sw_kt = sw_row + kt * KT_WORDS;
#pragma unroll
            for (int wi = 0; wi < RW_N; ++wi) rw[wi] = sw_kt[wi];

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    const int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                const int bit0 = (ks << 1) * STEP_BITS;
                const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
                const uint32_t kr0 = (sh0 == 0) ? rw[wi0] : fshr_u32(rw[wi0], rw[wi0 + 1], sh0);
                const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                const int bit1 = ((ks << 1) + 1) * STEP_BITS;
                const int wi1  = bit1 >> 5, sh1 = bit1 & 31;
                const uint32_t kr1 = (sh1 == 0) ? rw[wi1] : fshr_u32(rw[wi1], rw[wi1 + 1], sh1);
                const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                }
            }
        }

        const int col0 = row0_w + t * 2;
        const float wsc0 = d_scale[eo + col0];
        const float wsc1 = d_scale[eo + col0 + 1];
        const __half* wop0 = HAS_OUTLIERS ? (d_wout + (eo + col0) * n_out) : nullptr;
        const __half* wop1 = HAS_OUTLIERS ? (d_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            const int sl = IsSingle ? sl1 : s_slots[m_idx];
            const float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            const float xb = IsSingle ? mid_bias[sl1] : s_xbias[m_idx];
            float y0 = fmaf(v0 * xs, wsc0, xb * wsc0);
            float y1 = fmaf(v1 * xs, wsc1, xb * wsc1);
            if constexpr (HAS_OUTLIERS) {
                if constexpr (IsSingle) {
                    if (d_ocol != nullptr) {
                        const int32_t* oc_e = d_ocol + static_cast<size_t>(e) * n_out;
                        const __nv_bfloat16* mr = mid_raw + static_cast<size_t>(sl1) * K;
                        for (int oj = 0; oj < n_out; ++oj) {
                            const int c = oc_e[oj];
                            const float xo = (c >= 0) ? __bfloat162float(mr[c]) : 0.0f;
                            y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                            y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                        }
                    }
                } else {
                    for (int oj = 0; oj < n_out; ++oj) {
                        const float xo = s_xout[m_idx][oj];
                        y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                        y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                    }
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(sl) * N + col0) =
                __floats2bfloat162_rn(y0, y1);
        };

        emit_pair(g, d0, d1);
        if constexpr (Mode == 1) {
            break;
        } else if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
            if (d_tile_ctr != nullptr) {
                if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
                __syncthreads();
                tidx = s_tidx;
            } else {
                tidx += static_cast<int>(gridDim.x);
            }
        } else {
            __syncwarp();
            tidx += static_cast<int>(gridDim.x);
        }
    }
}

// Mode: 0 = Grouped (cnt 2..16), 1 = DirectM1 (topk_ids, cnt=1, 64t high-occ!), 2 = Grp1 (grp1_exp/grp1_slot, cnt=1)
template <int BITS, int Mode>
__global__ void __launch_bounds__((Mode == 1) ? 64 : 128, (Mode == 1) ? 10 : ((Mode == 2) ? 5 : 4)) k_jangh_down_tc(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ topk_ids,         // Mode==1: topk_ids, Mode==2: grp1_exp
    const int32_t* __restrict__ grp_exp,          // Mode==0: grp_exp,  Mode==2: grp1_slot
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic work-stealing (Mode==0)
    const uint32_t* __restrict__ tq2_packed,      // [E, N, (K/32)*BITS]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int routes
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = (Mode == 1) ? 2 : 4;
    constexpr int NTH    = NWARPS * 32;
    constexpr int BN = NWARPS * 8;
    const int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    const int n_rb = (Mode == 1) ? (N >> 4) : (N >> 5);
    const int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ int32_t  s_slots[IsSingle ? 1 : 16];
    __shared__ float    s_xsc[IsSingle ? 1 : 16];
    __shared__ int      s_tidx;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;
    const int c16_a   = tid & 15;
    const int kh2       = K >> 1;
    const int n_kt      = K >> 7;
    const int row_words = (K >> 5) * BITS;
    const int pad       = ((row_words & 7) == 0) ? 4 : 0;
    const int row_stride = row_words + pad;
    const int rw_u4     = row_words >> 2;
    const int rs_u4     = row_stride >> 2;
    const int tot_u4    = 8 * rw_u4;

    {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask  = (1 << BITS) - 1;
        for (int b = tid; b < kLutSz; b += NTH) {
            const uint32_t lo = static_cast<uint32_t>(jangh_level_h16<BITS>(b & kMask));
            const uint32_t hi = static_cast<uint32_t>(jangh_level_h16<BITS>(b >> BITS));
            s_lut_u32[b] = lo | (hi << 16);
        }
    }
    __syncthreads();

    int tidx = 0;
    if constexpr (Mode == 1) {
        if (static_cast<int>(blockIdx.x) >= n_rb || static_cast<int>(blockIdx.y) >= routes) return;
        tidx = static_cast<int>(blockIdx.y) * n_rb + static_cast<int>(blockIdx.x);
    } else if (!IsSingle && d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp = (Mode == 1) ? static_cast<int>(blockIdx.y) : (tidx / n_rb);
        const int rb  = (Mode == 1) ? static_cast<int>(blockIdx.x) : (tidx - grp * n_rb);
        const int row0_w = rb * BN + warp * 8;

        const int e   = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        const int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        const int cnt = IsSingle ? 1 : grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid]   = (tid < cnt) ? mid_sc[sl] : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    const int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rb1]) * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                asm volatile("cp.async.commit_group;\n");
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(
            tq2_packed + (eo + row0_w) * row_words);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * (8 * rs_u4);
        if (pad == 0) {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                const uint4 v0 = ld_stream_u4(src4 + idx);
                const uint4 v1 = ld_stream_u4(src4 + idx + 32);
                const uint4 v2 = ld_stream_u4(src4 + idx + 64);
                const uint4 v3 = ld_stream_u4(src4 + idx + 96);
                dst4[idx]      = v0;
                dst4[idx + 32] = v1;
                dst4[idx + 64] = v2;
                dst4[idx + 96] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                dst4[idx] = ld_stream_u4(src4 + idx);
            }
        } else {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                const uint4 v0 = ld_stream_u4(src4 + idx);
                const uint4 v1 = ld_stream_u4(src4 + idx + 32);
                const uint4 v2 = ld_stream_u4(src4 + idx + 64);
                const uint4 v3 = ld_stream_u4(src4 + idx + 96);
                const int r0 = idx / rw_u4,         c0 = idx - r0 * rw_u4;
                const int r1 = (idx + 32) / rw_u4,  c1 = (idx + 32) - r1 * rw_u4;
                const int r2 = (idx + 64) / rw_u4,  c2 = (idx + 64) - r2 * rw_u4;
                const int r3 = (idx + 96) / rw_u4,  c3 = (idx + 96) - r3 * rw_u4;
                dst4[r0 * rs_u4 + c0] = v0;
                dst4[r1 * rs_u4 + c1] = v1;
                dst4[r2 * rs_u4 + c2] = v2;
                dst4[r3 * rs_u4 + c3] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                const int r = idx / rw_u4;
                const int c = idx - r * rw_u4;
                dst4[r * rs_u4 + c] = ld_stream_u4(src4 + idx);
            }
        }
        if constexpr (!IsSingle) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + static_cast<size_t>(sl1) * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * row_stride;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    const int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                uint32_t b0, b1;
                if constexpr (BITS == 2) {
                    const uint32_t w = sw_row[kt * 8 + ks];
                    b0 = s_lut_u32[(w >> (t * 4)) & 0xFu];
                    b1 = s_lut_u32[(w >> (16 + t * 4)) & 0xFu];
                } else if constexpr (BITS == 3) {
                    const int bit0 = ((kt << 7) + (ks << 4) + (t << 1)) * 3;
                    const int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                    const uint32_t q0 = (sh0 <= 26)
                        ? ((sw_row[wi0] >> sh0) & 63u)
                        : (fshr_u32(sw_row[wi0], sw_row[wi0 + 1], sh0) & 63u);
                    const int bit1 = bit0 + 24;
                    const int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                    const uint32_t q1 = (sh1 <= 26)
                        ? ((sw_row[wi1] >> sh1) & 63u)
                        : (fshr_u32(sw_row[wi1], sw_row[wi1 + 1], sh1) & 63u);
                    b0 = s_lut_u32[q0];
                    b1 = s_lut_u32[q1];
                } else {
                    const int wi = (kt * 8 + ks) * 2;
                    b0 = s_lut_u32[(sw_row[wi + 0] >> (t * 8)) & 0xFFu];
                    b1 = s_lut_u32[(sw_row[wi + 1] >> (t * 8)) & 0xFFu];
                }
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                }
            }
        }

        const int col0 = row0_w + t * 2;
        const float wsc0 = __half2float(__ldg(tq2_scales + eo + col0));
        const float wsc1 = __half2float(__ldg(tq2_scales + eo + col0 + 1));

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            const int sl = IsSingle ? sl1 : s_slots[m_idx];
            const float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(sl) * N + col0) =
                __floats2bfloat162_rn(v0 * xs * wsc0, v1 * xs * wsc1);
        };

        emit_pair(g, d0, d1);
        if constexpr (Mode == 1) {
            break;
        } else if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
            if (d_tile_ctr != nullptr) {
                if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
                __syncthreads();
                tidx = s_tidx;
            } else {
                tidx += static_cast<int>(gridDim.x);
            }
        } else {
            __syncwarp();
            tidx += static_cast<int>(gridDim.x);
        }
    }
}

// ============================================================================
// 6. Deterministic Ascending-ID MoE Combine (vectorized uint4 = 8x BF16/thread!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_moe_combine_bf16(
    const __nv_bfloat16* __restrict__ slot_out,   // [M * topk, H] (raw or expert-sorted!)
    const int32_t* __restrict__ inv_sorted_pos,   // optional [M * topk] (route -> sorted_pos)
    const float* __restrict__ topk_wts,           // [M, topk]
    __nv_bfloat16* __restrict__ y_out,            // [M, H]
    int M, int H, int topk
) {
    const int m = blockIdx.y;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d = d8 << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const float w = topk_wts[m * topk + k];
        const int r = m * topk + k;
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const uint4 sv = ld_stream_u4(reinterpret_cast<const uint4*>(slot_out + static_cast<size_t>(sp) * H + d));
        a0 = fmaf(w, __uint_as_float(sv.x << 16), a0); a1 = fmaf(w, __uint_as_float(sv.x & 0xffff0000u), a1);
        a2 = fmaf(w, __uint_as_float(sv.y << 16), a2); a3 = fmaf(w, __uint_as_float(sv.y & 0xffff0000u), a3);
        a4 = fmaf(w, __uint_as_float(sv.z << 16), a4); a5 = fmaf(w, __uint_as_float(sv.z & 0xffff0000u), a5);
        a6 = fmaf(w, __uint_as_float(sv.w << 16), a6); a7 = fmaf(w, __uint_as_float(sv.w & 0xffff0000u), a7);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&b0);
    out4.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4.z = *reinterpret_cast<const uint32_t*>(&b2);
    out4.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(m) * H + d) = out4;
}

// ============================================================================
// Prefill (more than 64 rows): 4-bit activations and weights on the FP4 tensor cores
// ============================================================================

constexpr float kJangtFp4Scale    = 2.0f;
constexpr float kInvJangtFp4Scale = 1.0f / kJangtFp4Scale;

// Wave P2: 3-Bucket Adaptive Sort + Tile Builder (BM=32/BN=128, BM=64/BN=128, BM=128/BN=nb2)!
//   - Bucket 0: cnt in [1..32]  (Decoder Pyramid, 2K, hot-expert remainder 1..32 -> 4x higher TC util!)
//   - Bucket 1: cnt in [33..64] (medium experts & remainder 33..64 -> BN=128, 2x fewer X reads!)
//   - Bucket 2: cnt in [65..128] (full 128-row hot experts -> max weight reuse!)
//   - d_num_tiles[0..2] = {n0, n1, n2}, d_num_tiles[3..5] = {off0, off1, off2}, d_tile_ctr[0..2] = {0, 0, 0}
__global__ void __launch_bounds__(256, 1) k_pf_sort_and_tile_bucketed(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ exp_counts,             // [E]
    int32_t* __restrict__ exp_offs,               // [E + 1]
    int32_t* __restrict__ sorted_slots,           // [routes]
    int32_t* __restrict__ inv_sorted_pos,         // [routes]
    int32_t* __restrict__ tile_meta,              // [max_tiles * 4]: (e, start, cnt, nb)
    int32_t* __restrict__ d_num_tiles,            // [8]: [0..2]=counts, [3..5]=base offsets
    int32_t* __restrict__ d_tile_ctr,             // [4]: [0..2]=counters
    int routes, int E, int nb_b0, int nb_b1, int nb_b2,
    int b1_bm = 64, int b2_bm = 128, int max_b2_chunk = 0
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk_cap = (max_b2_chunk > 0) ? max_b2_chunk : b2_bm;

    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff2[kNumRoutedExperts + 1];
    __shared__ int32_t s_bbase[3];

    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        atomicAdd(&s_cnt[topk_ids[r]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = s_cnt[e];
            s_off[e] = sum;
            exp_offs[e] = sum;
            s_cnt[e] = sum; // reuse as scatter write cursor
            s_toff0[e] = n0;
            s_toff1[e] = n1;
            s_toff2[e] = n2;
            sum += c;
            if (c <= 0) continue;
            if (max_b2_chunk > 0) {
                if (c > b1_bm) {
                    const int k = (c + chunk_cap - 1) / chunk_cap;
                    n2 += k * nb_b2;
                } else if (c > 32) {
                    n1 += nb_b1;
                } else {
                    n0 += nb_b0;
                }
            } else {
                int rem = c;
                while (rem > b1_bm) {
                    n2 += nb_b2;
                    rem -= min(b2_bm, rem);
                }
                if (rem > 32)      n1 += nb_b1;
                else if (rem > 0)  n0 += nb_b0;
            }
        }
        s_off[E] = sum;
        exp_offs[E] = sum;
        s_bbase[0] = 0;
        s_bbase[1] = n0;
        s_bbase[2] = n0 + n1;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = n0;
        d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0] = 0;
        d_tile_ctr[1] = 0;
        d_tile_ctr[2] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int e = warp; e < E; e += 8) {
        const int st  = s_off[e];
        const int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        if (max_b2_chunk > 0) {
            if (cnt > b1_bm) {
                const int k    = (cnt + chunk_cap - 1) / chunk_cap;
                const int bsz  = cnt / k;
                const int xtra = cnt - bsz * k;
                int off = 0;
                int tb2 = base2 + s_toff2[e];
                for (int ci = 0; ci < k; ++ci) {
                    const int cur = bsz + ((ci < xtra) ? 1 : 0);
                    for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                    tb2 += nb_b2;
                    off += cur;
                }
            } else if (cnt > 32) {
                const int tb1 = base1 + s_toff1[e];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st, cnt, nb);
            } else {
                const int tb0 = base0 + s_toff0[e];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st, cnt, nb);
            }
        } else {
            int off = 0;
            int rem = cnt;
            int tb2 = base2 + s_toff2[e];
            while (rem > b1_bm) {
                const int cur = min(b2_bm, rem);
                for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                tb2 += nb_b2;
                off += cur;
                rem -= cur;
            }
            if (rem > 32) {
                const int tb1 = base1 + s_toff1[e];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st + off, rem, nb);
            } else if (rem > 0) {
                const int tb0 = base0 + s_toff0[e];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st + off, rem, nb);
            }
        }
    }

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        const int pos = atomicAdd(&s_cnt[e], 1);
        sorted_slots[pos] = r;
        inv_sorted_pos[r] = pos;
    }
}

__global__ void __launch_bounds__(256, 1) k_pf_build_tiles_bucketed(
    const int32_t* __restrict__ exp_offs,         // [E + 1]
    int32_t* __restrict__ tile_meta,              // [max_tiles * 4]
    int32_t* __restrict__ d_num_tiles,            // [8]
    int32_t* __restrict__ d_tile_ctr,             // [4]
    int e_lo, int e_hi, int nb_b0, int nb_b1, int nb_b2,
    int b1_bm = 64, int b2_bm = 128, int max_b2_chunk = 0
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_e  = e_hi - e_lo;
    const int chunk_cap = (max_b2_chunk > 0) ? max_b2_chunk : b2_bm;

    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff2[kNumRoutedExperts + 1];
    __shared__ int32_t s_bbase[3];

    for (int i = tid; i <= n_e; i += 256) s_off[i] = exp_offs[e_lo + i];
    __syncthreads();

    if (tid == 0) {
        int n0 = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < n_e; ++i) {
            s_toff0[i] = n0;
            s_toff1[i] = n1;
            s_toff2[i] = n2;
            const int c = s_off[i + 1] - s_off[i];
            if (c <= 0) continue;
            if (max_b2_chunk > 0) {
                if (c > b1_bm) {
                    const int k = (c + chunk_cap - 1) / chunk_cap;
                    n2 += k * nb_b2;
                } else if (c > 32) {
                    n1 += nb_b1;
                } else {
                    n0 += nb_b0;
                }
            } else {
                int rem = c;
                while (rem > b1_bm) {
                    n2 += nb_b2;
                    rem -= min(b2_bm, rem);
                }
                if (rem > 32)     n1 += nb_b1;
                else if (rem > 0) n0 += nb_b0;
            }
        }
        s_bbase[0] = 0;
        s_bbase[1] = n0;
        s_bbase[2] = n0 + n1;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = n0;
        d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0] = 0;
        d_tile_ctr[1] = 0;
        d_tile_ctr[2] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int i = warp; i < n_e; i += 8) {
        const int st  = s_off[i];
        const int cnt = s_off[i + 1] - st;
        if (cnt <= 0) continue;
        const int e = e_lo + i;
        if (max_b2_chunk > 0) {
            if (cnt > b1_bm) {
                const int k    = (cnt + chunk_cap - 1) / chunk_cap;
                const int bsz  = cnt / k;
                const int xtra = cnt - bsz * k;
                int off = 0;
                int tb2 = base2 + s_toff2[i];
                for (int ci = 0; ci < k; ++ci) {
                    const int cur = bsz + ((ci < xtra) ? 1 : 0);
                    for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                    tb2 += nb_b2;
                    off += cur;
                }
            } else if (cnt > 32) {
                const int tb1 = base1 + s_toff1[i];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st, cnt, nb);
            } else {
                const int tb0 = base0 + s_toff0[i];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st, cnt, nb);
            }
        } else {
            int off = 0;
            int rem = cnt;
            int tb2 = base2 + s_toff2[i];
            while (rem > b1_bm) {
                const int cur = min(b2_bm, rem);
                for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                tb2 += nb_b2;
                off += cur;
                rem -= cur;
            }
            if (rem > 32) {
                const int tb1 = base1 + s_toff1[i];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st + off, rem, nb);
            } else if (rem > 0) {
                const int tb0 = base0 + s_toff0[i];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st + off, rem, nb);
            }
        }
    }
}

// Zero-SMEM Single-Pass 1-Warp-Per-H128-Block Activation Prep -> MXFP4 (E2M1 x2 + 1x32 UE8M0)!
// Eliminates 20 KiB s_rot SMEM, global row-max barrier, and second pass (~5x faster than FP8 prep!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp4(
    const __nv_bfloat16* __restrict__ x,          // [src_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes]
    const int32_t* __restrict__ sorted_slots,     // optional [routes]
    uint8_t* __restrict__ out_fp4,                // [out_rows, K/2]
    uint8_t* __restrict__ out_sc,                 // [out_rows, K/32]
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route, bool x_is_sorted_in
) {
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk128  = K >> 7;
    const size_t tot_blks = static_cast<size_t>(out_rows) * static_cast<size_t>(n_blk128);
    if (warp_g >= tot_blks) return;

    const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk128));
    const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk128));

    const int sl      = per_sorted_route ? __ldg(sorted_slots + row) : row;
    const int e       = (per_sorted_route && topk_ids) ? __ldg(topk_ids + sl) : 0;
    const int src_row = x_is_sorted_in ? row : ((x_row_div > 1) ? (sl / x_row_div) : sl);

    const int i0 = (blk << 7) + (lane << 2);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(src_row) * K + i0));
    float v0 = __uint_as_float(raw.x << 16);
    float v1 = __uint_as_float(raw.x & 0xffff0000u);
    float v2 = __uint_as_float(raw.y << 16);
    float v3 = __uint_as_float(raw.y & 0xffff0000u);

    float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
    if (cs != nullptr) {
        const float4 c4 = __ldg(reinterpret_cast<const float4*>(cs + static_cast<size_t>(e) * K + i0));
        s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
    }
    if (n_out > 0 && ocol != nullptr) {
        const int32_t* ocp = ocol + static_cast<size_t>(e) * n_out;
        for (int j = 0; j < n_out; ++j) {
            const int c = __ldg(ocp + j);
            if (c >= i0 && c < i0 + 4) {
                const int off = c - i0;
                if (off == 0) s4.x = 0.0f;
                else if (off == 1) s4.y = 0.0f;
                else if (off == 2) s4.z = 0.0f;
                else s4.w = 0.0f;
            }
        }
    }
    v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
    warp_fwht128(v0, v1, v2, v3);

    // 8 lanes = 32 consecutive floats = 1 exact MXFP4 UE8M0 block!
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint16_t pk16 = static_cast<uint16_t>(
        cvt_f32x2_e2m1x2_moe(v0 * inv_sc, v1 * inv_sc) |
        (cvt_f32x2_e2m1x2_moe(v2 * inv_sc, v3 * inv_sc) << 8));

    *reinterpret_cast<uint16_t*>(out_fp4 + static_cast<size_t>(row) * (K >> 1) + (i0 >> 1)) = pk16;
    if ((lane & 7) == 0) {
        out_sc[static_cast<size_t>(row) * (K >> 5) + (blk << 2) + (lane >> 3)] = sc_u8;
    }
}

// Wave 2F: Exact 0-ULP 4-Lane (t=0..3, 8 elems/lane) FWHT-H32 + MXFP4 E2M1/UE8M0 Pack!
// Matches k_pf_prep_jangh_fp4 (warp_fwht32 -> UE8M0 -> E2M1) bit-for-bit, deleting 453 MB/layer d_mid_raw!
__device__ __forceinline__ void emit_4lane_h32_mxfp4(
    float v[8], int g, int t, int row_abs, int col_blk, int N_half, int N_blk,
    bool valid_row, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sc
) {
    // Stage 1: mask = 1 (pairs 0/1, 2/3, 4/5, 6/7)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j * 2 + 0], b = v[j * 2 + 1];
        v[j * 2 + 0] = a + b;
        v[j * 2 + 1] = a - b;
    }
    // Stage 2: mask = 2 (lane t ^ 1)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float b = __shfl_xor_sync(0xffffffffu, v[i], 1);
        v[i] = ((t & 1) == 0) ? (v[i] + b) : (b - v[i]);
    }
    // Stage 3: mask = 4 (lane t ^ 2)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float b = __shfl_xor_sync(0xffffffffu, v[i], 2);
        v[i] = ((t & 2) == 0) ? (v[i] + b) : (b - v[i]);
    }
    // Stage 4: mask = 8 (j pairs 0/1 and 2/3)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float a0 = v[0 + p], b0 = v[2 + p]; v[0 + p] = a0 + b0; v[2 + p] = a0 - b0;
        float a1 = v[4 + p], b1 = v[6 + p]; v[4 + p] = a1 + b1; v[6 + p] = a1 - b1;
    }
    // Stage 5: mask = 16 (j pairs 0/2 and 1/3) + normalize by 1/sqrt(32)
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = v[k], b = v[k + 4];
        const float r0 = (a + b) * kInvSqrt32;
        const float r1 = (a - b) * kInvSqrt32;
        v[k]     = r0;
        v[k + 4] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint32_t pack =
         cvt_f32x2_e2m1x2_moe(v[0] * inv_sc, v[1] * inv_sc)        |
        (cvt_f32x2_e2m1x2_moe(v[2] * inv_sc, v[3] * inv_sc) <<  8) |
        (cvt_f32x2_e2m1x2_moe(v[4] * inv_sc, v[5] * inv_sc) << 16) |
        (cvt_f32x2_e2m1x2_moe(v[6] * inv_sc, v[7] * inv_sc) << 24);
    const uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
    const uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
    const uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
    const uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
    if (valid_row) {
        const int sh = t << 3;
        const uint32_t out4 =
             ((p0 >> sh) & 0xFFu)        |
            (((p1 >> sh) & 0xFFu) <<  8) |
            (((p2 >> sh) & 0xFFu) << 16) |
            (((p3 >> sh) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(row_abs) * N_half + (col_blk >> 1) + t * 4) = out4;
        if (t == 0) out_sc[static_cast<size_t>(row_abs) * N_blk + (col_blk >> 5)] = sc_u8;
    }
}

// Zero-SMEM Single-Pass 1-Warp-Per-H32-Block Activation Prep -> MXFP4 (E2M1 x2 + 1x32 UE8M0)!
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp4(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K]
    uint8_t* __restrict__ out_fp4,                // [routes, K/2]
    uint8_t* __restrict__ out_sc,                 // [routes, K/32]
    int K, int routes
) {
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk32   = K >> 5;
    const size_t tot_blks = static_cast<size_t>(routes) * static_cast<size_t>(n_blk32);
    if (warp_g >= tot_blks) return;

    const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk32));
    const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk32));
    const float v = warp_fwht32(__bfloat162float(__ldg(mid_sorted + static_cast<size_t>(row) * K + (blk << 5) + lane)));

    const float amax    = warp_max(fabsf(v));
    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const float vs      = v * inv_sc;
    const float v_hi    = __shfl_down_sync(0xffffffffu, vs, 1);

    if ((lane & 1) == 0) {
        out_fp4[static_cast<size_t>(row) * (K >> 1) + (blk << 4) + (lane >> 1)] =
            static_cast<uint8_t>(cvt_f32x2_e2m1x2_moe(vs, v_hi));
    }
    if (lane == 0) {
        out_sc[static_cast<size_t>(row) * n_blk32 + blk] = sc_u8;
    }
}

// ============================================================================
// Wave 2A: Blackwell 492.7-TFLOPS MXFP4 (m16n8k64.mxf4) JANGT Prefill TC!
//   - BK = 128 elements (64 bytes/row) -> 2x Tensor Core throughput vs FP8!
//   - 4 KiB SMEM E2M1 Trellis LUT `s_jt_e2m1[4096]` -> 4x fewer decode insns!
//   - Zero bank-conflict XOR-swizzled ldmatrix.x4 on BOTH s_x and s_w!
//   - 0 register spills across ALL 5 rates & ALL 3 buckets!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ void __launch_bounds__(256, (BM == 32 && BN == 64) ? ((STEP_BITS <= 12) ? 4 : 3) : 2) k_jangt_pf_fp4_tc(
    const uint8_t* __restrict__ x_fp4,            // [x_rows, K/2] E2M1
    const uint8_t* __restrict__ x_sc,             // [x_rows, K/32] UE8M0
    const __nv_bfloat16* __restrict__ x_raw,      // [raw_rows, K] (for outliers)
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [8]
    int32_t* __restrict__ d_tile_ctr,             // [4]
    const uint32_t* __restrict__ w0_packed,
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const __half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const __half* __restrict__ w1_wout,
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int bucket,
    uint8_t* __restrict__ out_mid_fp4 = nullptr,   // optional E2M1 mid for a JANGH down [routes, N/2]
    uint8_t* __restrict__ out_mid_sc  = nullptr    // optional UE8M0 mid scales [routes, N/32]
) {
    constexpr int BK_BYTES  = 64;                 // 128 E2M1 elements = 64 bytes!
    constexpr int WM_WARPS  = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS  = 8 / WM_WARPS;       // 4 for BM=32, 2 for BM=64/128
    constexpr int WM_ROWS   = BM / WM_WARPS;      // 16 (BM=32/64) or 32 (BM=128)
    constexpr int M_ITERS   = WM_ROWS / 16;       // 1 or 2
    constexpr int WN_COLS   = BN / WN_WARPS;      // 16, 32, or 64
    constexpr int WN_N8     = WN_COLS / 8;        // 2, 4, or 8
    constexpr int W_ROWS    = BN / 16;            // 4 (BN=64) or 8 (BN=128)
    constexpr int RAW_WORDS = STEP_BITS + 1;      // 9, 13, 17, 21, 25 words per K_SUPER=256
    constexpr int RAW_U2    = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 1;    // exact words per BK=128: 4, 6, 8, 10, 12!
    constexpr int TP_ROW2    = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4    = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t BASE_SMEM   = 2ULL * static_cast<size_t>(BM + BN) * static_cast<size_t>(BK_BYTES);
    constexpr size_t WRAW_BYTES  = static_cast<size_t>(BN) * static_cast<size_t>(RAW_STRIDE) * 4ULL;
    constexpr size_t SMEM_BUDGET = (BM == 32 && BN == 64) ? 19968ULL : 44032ULL;
    constexpr bool RING3_PAIR    = PairMode && ((BASE_SMEM + 3ULL * WRAW_BYTES) <= SMEM_BUDGET);
    constexpr bool DB_WRAW       = !PairMode && ((BASE_SMEM + 2ULL * WRAW_BYTES) <= SMEM_BUDGET);

    extern __shared__ uint8_t smem_pf[];
    uint8_t (*s_x)[BM][BK_BYTES]        = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_pf);
    uint8_t (*s_w)[BN][BK_BYTES]        = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + 2 * BM * BK_BYTES);
    uint32_t (*s_wraw)[BN][RAW_STRIDE]  = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);

    __shared__ uint32_t sA_sc[2][BM];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int32_t  s_oc0[16];
    __shared__ int32_t  s_oc1[16];
    __shared__ int      s_has_oc0;
    __shared__ int      s_has_oc1;
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const __half2 h_inv_sc  = __floats2half2_rn(inv_sd0 * kJangtFp4Scale, inv_sd1 * kJangtFp4Scale);
    const __half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kJangtFp4Scale, neg_mu_inv1 * kJangtFp4Scale);

    const int wg      = tid >> 4;                 // 0..15 (W_ROWS rows/wg)
    const int gl      = tid & 15;                 // 0..15 (16 groups of 8 = 128 weights = 64B!)
    const int rel_bit = gl * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int c16_gl  = gl >> 2;                  // 0..3
    const int u32_gl  = gl & 3;                   // 0..3
    const int K_half  = K >> 1;
    const int K_blk   = K >> 5;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp4 + static_cast<size_t>(xr) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    const bool even_w = ((W & 1) == 0);
    bool pin_w = false;
    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e_local, int col0, int k0_super) {
        const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        const size_t e_off = static_cast<size_t>(e_local) * N;
        if (even_w) {
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 256 / TP_ROW2;
            if (wi2 < RAW_U2) {
                const int w_idx = w0_super + (wi2 << 1);
                const bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async8_l2_last(&s_wraw[slot][r][wi2 << 1], src, ok);
                    else       cp_async8_l2_first(&s_wraw[slot][r][wi2 << 1], src, ok);
                }
            }
        } else {
            const int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
            const int wi    = tid & (TP_ROW4 - 1);
            constexpr int R_STEP = 256 / TP_ROW4;
            if (wi < RAW_WORDS) {
                const int w_idx = w0_super + wi;
                const bool wi_ok = (w_idx < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async4_l2_last(&s_wraw[slot][r][wi], src, ok);
                    else       cp_async4_l2_first(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    auto decode_w_sub = [&](int wstage, int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        const bool need_hi = (sh + SH3 + 12 > 32);
#pragma unroll 1
        for (int j = j_lo; j < j_hi; ++j) {
            const int rr = wg * W_ROWS + j;
            uint32_t pack4 = 0u;
            if (col0 + rr < N) {
                const uint32_t p0 = s_wraw[slot][rr][sw_base];
                const uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                const uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                const __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                pack4 =  cvt_h2_e2m1x2_moe(v0)        |
                        (cvt_h2_e2m1x2_moe(v1) <<  8) |
                        (cvt_h2_e2m1x2_moe(v2) << 16) |
                        (cvt_h2_e2m1x2_moe(v3) << 24);
            }
            *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + u32_gl * 4]) = pack4;
        }
    };

    auto mma_ks = [&](int ks_idx, int xstage, int wstage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        const uint32_t sa0 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        const int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks_idx * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                sa1 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks_idx * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
            if (ks_idx == 0) {
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start0  = s_meta.y;
        const int tot_cnt = s_meta.z;
        const int col0    = s_meta.w * BN;
        pin_w = (tot_cnt > BM);

        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + static_cast<size_t>(e) * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                    int v = p0[oj];
                    s_oc0[oj] = v;
                    if (v >= 0) h0 = 1;
                }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + static_cast<size_t>(e) * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        int v = p1[oj];
                        s_oc1[oj] = v;
                        if (v >= 0) h1 = 1;
                    }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
        const int start = start0 + m_off;
        const int cnt   = min(BM, tot_cnt - m_off);

        if (tid < BM) {
            const int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_xrow[tid]  = x_is_sorted_route ? (start + tid) : (sl / topk);
        }
        __syncthreads();

        float acc0[M_ITERS][WN_N8][4];
        float acc1[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }

        load_x_tile(0, 0, cnt);
        issue_wraw_256(0, w0_packed, e, col0, 0);
        if constexpr (PairMode) issue_wraw_256(1, w1_packed, e, col0, 0);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
        __syncthreads();

        const bool do_wm = (wm * WM_ROWS < cnt);
        constexpr int HALF_W = W_ROWS >> 1;

        if constexpr (RING3_PAIR) {
            int xstage = 0;
            int s0 = 0, s1 = 1, s2 = 2;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(2, (K - k0_super) >> 7);
                const bool has_next_super = (k0_super + 256 < K);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 128;
                    const bool has_next_k   = (k0 + 128 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(xstage ^ 1, k0 + 128, cnt);
                    if (sub == 0 && has_next_super) {
                        issue_wraw_256(s2, w0_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    } else if (!has_next_sub && has_next_super) {
                        issue_wraw_256(s0, w1_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(0, xstage, 0, cnt, acc0);
                    decode_w_sub(1, s1, col0, sub, 0, HALF_W);
                    if (do_wm) mma_ks(1, xstage, 0, cnt, acc0);
                    decode_w_sub(1, s1, col0, sub, HALF_W, W_ROWS);
                    if (!has_next_sub && has_next_super) {
                        asm volatile("cp.async.wait_group 2;\n");
                    }
                    __syncthreads();

                    if (do_wm) mma_ks(0, xstage, 1, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, s0, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_super) {
                        decode_w_sub(0, s2, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(1, xstage, 1, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, s0, col0, sub + 1, HALF_W, W_ROWS);
                        if (sub == 0 && has_next_super) {
                            asm volatile("cp.async.wait_group 1;\n");
                        } else {
                            asm volatile("cp.async.wait_group 0;\n");
                        }
                        __syncthreads();
                        xstage ^= 1;
                    } else if (has_next_super) {
                        decode_w_sub(0, s2, col0, 0, HALF_W, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        xstage ^= 1;
                        const int old_s0 = s0;
                        s0 = s2;
                        s2 = s1;
                        s1 = old_s0;
                    }
                }
            }
        } else if constexpr (PairMode) {
            int xstage = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(2, (K - k0_super) >> 7);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 128;
                    const bool has_next_k   = (k0 + 128 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(0, w0_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (has_next_k) load_x_tile(xstage ^ 1, k0 + 128, cnt);

                    if (do_wm) mma_ks(0, xstage, 0, cnt, acc0);
                    decode_w_sub(1, 1, col0, sub, 0, HALF_W);
                    if (do_wm) mma_ks(1, xstage, 0, cnt, acc0);
                    decode_w_sub(1, 1, col0, sub, HALF_W, W_ROWS);
                    if (!has_next_sub && has_next_k) {
                        asm volatile("cp.async.wait_group 1;\n");
                    }
                    __syncthreads();

                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(1, w1_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (do_wm) mma_ks(0, xstage, 1, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, 0, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_k) {
                        decode_w_sub(0, 0, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(1, xstage, 1, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, 0, col0, sub + 1, HALF_W, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        xstage ^= 1;
                    } else if (has_next_k) {
                        decode_w_sub(0, 0, col0, 0, HALF_W, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        xstage ^= 1;
                    }
                }
            }
        } else if constexpr (DB_WRAW) {
            int stage = 0;
            int wraw_st = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(2, (K - k0_super) >> 7);
                const bool has_next_super = (k0_super + 256 < K);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 128;
                    const bool has_next_k   = (k0 + 128 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                    if (sub == 0 && has_next_super) {
                        issue_wraw_256(wraw_st ^ 1, w0_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(0, stage, stage, cnt, acc0);
                    if (has_next_sub) {
                        decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_k) {
                        asm volatile("cp.async.wait_group 1;\n");
                        __syncthreads();
                        decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(1, stage, stage, cnt, acc0);
                    if (has_next_sub) {
                        decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, HALF_W, W_ROWS);
                        if (sub == 0 && has_next_super) {
                            asm volatile("cp.async.wait_group 1;\n");
                        } else {
                            asm volatile("cp.async.wait_group 0;\n");
                        }
                        __syncthreads();
                        stage ^= 1;
                    } else if (has_next_k) {
                        decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, HALF_W, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        stage ^= 1;
                        wraw_st ^= 1;
                    }
                }
            }
        } else {
            int stage = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(2, (K - k0_super) >> 7);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 128;
                    const bool has_next_k   = (k0 + 128 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(0, w0_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(0, stage, stage, cnt, acc0);
                    if (has_next_sub) decode_w_sub(stage ^ 1, 0, col0, sub + 1, 0, HALF_W);
                    if (do_wm) mma_ks(1, stage, stage, cnt, acc0);
                    if (has_next_sub) {
                        decode_w_sub(stage ^ 1, 0, col0, sub + 1, HALF_W, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        stage ^= 1;
                    } else if (has_next_k) {
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        decode_w_sub(stage ^ 1, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();
                        stage ^= 1;
                    }
                }
            }
        }

        const float* sc0_e = w0_scale + static_cast<size_t>(e) * N;
        const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(e) * N) : nullptr;
        const bool has_oc0 = (s_has_oc0 != 0);
        const bool has_oc1 = PairMode && (s_has_oc1 != 0);

        if constexpr (PairMode && (WN_COLS % 32 == 0)) {
            if (out_mid_fp4 != nullptr && out_mid_sc != nullptr && ((N & 31) == 0)) {
                constexpr int N_BLK32 = WN_COLS / 32;
                const int N_half = N >> 1;
                const int N_blk  = N >> 5;
#pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                    const int r_base = wm * WM_ROWS + mi * 16 + g;
#pragma unroll
                    for (int nb32 = 0; nb32 < N_BLK32; ++nb32) {
                        const int col_blk = col0 + wn * WN_COLS + nb32 * 32;
                        if (col_blk + 31 >= N) continue;
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int rm = r_base + r_sub * 8;
                            float v[8];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                float g0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                float g1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                float u0 = ((r_sub == 0) ? acc1[mi][ni][0] : acc1[mi][ni][2]) * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                                float u1 = ((r_sub == 0) ? acc1[mi][ni][1] : acc1[mi][ni][3]) * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                                if ((has_oc0 || has_oc1) && rm < cnt) {
                                    const int raw_r = sorted_slots[start + rm] / topk;
                                    const size_t er0 = static_cast<size_t>(e) * N + c_base;
                                    if (has_oc0) {
#pragma unroll 1
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            const int oc = s_oc0[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                            }
                                        }
                                    }
                                    if (has_oc1) {
#pragma unroll 1
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            const int oc = s_oc1[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                                u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                            }
                                        }
                                    }
                                }
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                v[j * 2 + 0] = __uint_as_float(bu << 16);
                                v[j * 2 + 1] = __uint_as_float(bu & 0xffff0000u);
                            }
                            emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_mid_fp4, out_mid_sc);
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }

#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                    if (rm >= cnt) return;
                    float g0 = a00 * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                    float g1 = a01 * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                    if (has_oc0) {
                        const int raw_r = PairMode ? (sorted_slots[start + rm] / topk) : (start + rm);
                        const size_t er0 = static_cast<size_t>(e) * N + c_base;
                        for (int oj = 0; oj < n_out; ++oj) {
                            const int oc = s_oc0[oj];
                            if (oc >= 0) {
                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                            }
                        }
                    }
                    __nv_bfloat162 out2;
                    if constexpr (PairMode) {
                        float u0 = a10 * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                        float u1 = a11 * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                        if (has_oc1) {
                            const int raw_r = sorted_slots[start + rm] / topk;
                            const size_t er0 = static_cast<size_t>(e) * N + c_base;
                            for (int oj = 0; oj < n_out; ++oj) {
                                const int oc = s_oc1[oj];
                                if (oc >= 0) {
                                    const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                }
                            }
                        }
                        out2 = __floats2bfloat162_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                    } else {
                        out2 = __floats2bfloat162_rn(g0, g1);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) = out2;
                };
                finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1],
                              PairMode ? acc1[mi][ni][0] : 0.0f, PairMode ? acc1[mi][ni][1] : 0.0f);
                finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3],
                              PairMode ? acc1[mi][ni][2] : 0.0f, PairMode ? acc1[mi][ni][3] : 0.0f);
            }
        }
        __syncthreads();
        }
    }
}

// ============================================================================
// Wave 2C: 512-Thread (16-Warp) BM=256 Blackwell MXFP4 JANGT Prefill TC!
//   - 2x fewer trellis weight loads & decodes (fits ~90% of 1x 8K experts in 1 tile!)
//   - 2x faster trellis decode (512 threads -> W_ROWS = 2 for Pair, 4 for Down!)
//   - PairMode==true  (BN=64):  Warp-Split Gate (W0..7) + Up (W8..15), 64 acc regs/t, 0 spills!
//   - PairMode==false (BN=128): 4 M-warps x 4 N-warps, 64 acc regs/t, MXFP8 d_down_slot, 0 spills!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BN>
__global__ void __launch_bounds__(512, 1) k_jangt_pf_fp4_bm256_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const __nv_bfloat16* __restrict__ x_raw,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ w0_packed,
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const __half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const __half* __restrict__ w1_wout,
    __nv_bfloat16* __restrict__ out_bf16,
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int bucket,
    uint8_t* __restrict__ out_mid_fp4 = nullptr,
    uint8_t* __restrict__ out_mid_sc  = nullptr
) {
    constexpr int BM         = 256;
    constexpr int BK_BYTES   = 64;
    constexpr int M_ITERS    = 4;                 // 64 rows / warp (4 M-warps!)
    constexpr int WN_COLS    = 32;                // 32 cols / warp (2 N-warps Pair, 4 N-warps Down!)
    constexpr int WN_N8      = 4;
    constexpr int W_ROWS     = BN / 32;           // 2 (Pair BN=64) or 4 (Down BN=128)!
    constexpr int RAW_WORDS  = STEP_BITS + 1;
    constexpr int RAW_U2     = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 1;
    constexpr int TP_ROW2    = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4    = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t SX_BYTES   = 2ULL * static_cast<size_t>(BM) * BK_BYTES;                    // 32,768 B
    constexpr size_t SW_BYTES   = (PairMode ? 4ULL : 2ULL) * static_cast<size_t>(BN) * BK_BYTES;// 16,384 B
    constexpr size_t BASE_SMEM  = SX_BYTES + SW_BYTES;                                          // 49,152 B

    extern __shared__ uint8_t smem_pf[];
    uint8_t  (*s_x)[BM][BK_BYTES]         = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_pf);
    uint8_t  (*s_w0)[BN][BK_BYTES]        = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + SX_BYTES);
    uint8_t  (*s_w1)[BN][BK_BYTES]        = PairMode ? reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + SX_BYTES + 2ULL * BN * BK_BYTES) : nullptr;
    uint32_t (*s_wraw)[BN][RAW_STRIDE]    = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);
    float    (*s_ep)[72]                  = reinterpret_cast<float (*)[72]>(smem_pf);           // 64*72*4=18,432 B <= 32,768 B!

    __shared__ uint32_t sA_sc[2][BM];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int32_t  s_oc0[16];
    __shared__ int32_t  s_oc1[16];
    __shared__ int      s_has_oc0;
    __shared__ int      s_has_oc1;
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;                 // 0..511
    const int warp = tid >> 5;                    // 0..15
    const int lane = tid & 31;
    const bool is_up = PairMode && (warp >= 8);
    const int wm   = PairMode ? ((warp & 7) >> 1) : (warp >> 2); // 0..3
    const int wn   = PairMode ? (warp & 1)        : (warp & 3);  // 0..1 (Pair) or 0..3 (Down)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const __half2 h_inv_sc  = __floats2half2_rn(inv_sd0 * kJangtFp4Scale, inv_sd1 * kJangtFp4Scale);
    const __half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kJangtFp4Scale, neg_mu_inv1 * kJangtFp4Scale);

    const int wg      = tid >> 4;                 // 0..31
    const int gl      = tid & 15;                 // 0..15
    const int rel_bit = gl * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int c16_gl  = gl >> 2;
    const int u32_gl  = gl & 3;
    const int K_half  = K >> 1;
    const int K_blk   = K >> 5;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;            // 1024 -> 2 iters @ 512t!
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 512) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp4 + static_cast<size_t>(xr) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    const bool even_w = ((W & 1) == 0);
    bool pin_w = false;
    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e_local, int col0, int k0_super) {
        const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        const size_t e_off = static_cast<size_t>(e_local) * N;
        if (even_w) {
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 512 / TP_ROW2;
            if (wi2 < RAW_U2) {
                const int w_idx = w0_super + (wi2 << 1);
                const bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async8_l2_last(&s_wraw[slot][r][wi2 << 1], src, ok);
                    else       cp_async8_l2_first(&s_wraw[slot][r][wi2 << 1], src, ok);
                }
            }
        } else {
            const int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
            const int wi    = tid & (TP_ROW4 - 1);
            constexpr int R_STEP = 512 / TP_ROW4;
            if (wi < RAW_WORDS) {
                const int w_idx = w0_super + wi;
                const bool wi_ok = (w_idx < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async4_l2_last(&s_wraw[slot][r][wi], src, ok);
                    else       cp_async4_l2_first(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    auto decode_w_sub = [&](uint8_t (*dst_w)[BK_BYTES], int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        const bool need_hi = (sh + SH3 + 12 > 32);
#pragma unroll 1
        for (int j = j_lo; j < j_hi; ++j) {
            const int rr = wg * W_ROWS + j;
            uint32_t pack4 = 0u;
            if (col0 + rr < N) {
                const uint32_t p0 = s_wraw[slot][rr][sw_base];
                const uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                const uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                const __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                pack4 =  cvt_h2_e2m1x2_moe(v0)        |
                        (cvt_h2_e2m1x2_moe(v1) <<  8) |
                        (cvt_h2_e2m1x2_moe(v2) << 16) |
                        (cvt_h2_e2m1x2_moe(v3) << 24);
            }
            *reinterpret_cast<uint32_t*>(&dst_w[rr][swz64_u4(rr, c16_gl) * 16 + u32_gl * 4]) = pack4;
        }
    };

    auto mma_ks = [&](int ks_idx, int stage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        const uint8_t (*cur_w)[BK_BYTES] = (PairMode && is_up) ? s_w1[stage] : s_w0[stage];
        uint32_t a0_r[M_ITERS], a1_r[M_ITERS], a2_r[M_ITERS], a3_r[M_ITERS], sa_r[M_ITERS];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int m0 = wm * 64 + mi * 16;
            if (m0 < cnt) {
                sa_r[mi] = (t < 2) ? sA_sc[stage][m0 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                const int ar = m0 + la_row;
                ldmatrix_x4(a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi],
                            &s_x[stage][ar][swz64_u4(ar, ks_idx * 2 + la_half) * 16]);
            } else {
                a0_r[mi] = 0u; a1_r[mi] = 0u; a2_r[mi] = 0u; a3_r[mi] = 0u; sa_r[mi] = 0x7F7F7F7Fu;
            }
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &cur_w[br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 < cnt) {
                    if (ks_idx == 0) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    } else {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start0  = s_meta.y;
        const int tot_cnt = s_meta.z;
        const int col0    = s_meta.w * BN;
        pin_w = (tot_cnt > BM);

        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + static_cast<size_t>(e) * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) { int v = p0[oj]; s_oc0[oj] = v; if (v >= 0) h0 = 1; }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + static_cast<size_t>(e) * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) { int v = p1[oj]; s_oc1[oj] = v; if (v >= 0) h1 = 1; }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
        const int start = start0 + m_off;
        const int cnt   = min(BM, tot_cnt - m_off);

        if (tid < BM) {
            const int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_xrow[tid]  = x_is_sorted_route ? (start + tid) : (sl / topk);
        }
        __syncthreads();

        float acc[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, 0, cnt);
        issue_wraw_256(0, w0_packed, e, col0, 0);
        if constexpr (PairMode) issue_wraw_256(1, w1_packed, e, col0, 0);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        decode_w_sub(s_w0[0], 0, col0, 0, 0, W_ROWS);
        if constexpr (PairMode) decode_w_sub(s_w1[0], 1, col0, 0, 0, W_ROWS);
        __syncthreads();

        const bool do_wm = (wm * 64 < cnt);
        int stage = 0;
        int wraw_st = 0;
        for (int k0_super = 0; k0_super < K; k0_super += 256) {
            const int n_subs = min(2, (K - k0_super) >> 7);
            const bool has_next_super = (k0_super + 256 < K);
            for (int sub = 0; sub < n_subs; ++sub) {
                const int k0 = k0_super + sub * 128;
                const bool has_next_k   = (k0 + 128 < K);
                const bool has_next_sub = (sub + 1 < n_subs);
                if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                if constexpr (!PairMode) {
                    if (sub == 0 && has_next_super) {
                        issue_wraw_256(wraw_st ^ 1, w0_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (do_wm) mma_ks(0, stage, cnt, acc);
                    if (has_next_sub) {
                        decode_w_sub(s_w0[stage ^ 1], wraw_st, col0, sub + 1, 0, W_ROWS >> 1);
                    } else if (has_next_k) {
                        asm volatile("cp.async.wait_group 1;\n");
                        __syncthreads();
                        decode_w_sub(s_w0[stage ^ 1], wraw_st ^ 1, col0, 0, 0, W_ROWS >> 1);
                    }
                    if (do_wm) mma_ks(1, stage, cnt, acc);
                    if (has_next_sub) {
                        decode_w_sub(s_w0[stage ^ 1], wraw_st, col0, sub + 1, W_ROWS >> 1, W_ROWS);
                        if (sub == 0 && has_next_super) { asm volatile("cp.async.wait_group 1;\n"); }
                        else                            { asm volatile("cp.async.wait_group 0;\n"); }
                        __syncthreads();
                        stage ^= 1;
                    } else if (has_next_k) {
                        decode_w_sub(s_w0[stage ^ 1], wraw_st ^ 1, col0, 0, W_ROWS >> 1, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        stage ^= 1;
                        wraw_st ^= 1;
                    }
                } else {
                    // PairMode: 4 double-buffered wraw slots (wraw_st*2 + {0,1}) -> ZERO DRAM stall across k0_super!
                    if (sub == 0 && has_next_super) {
                        const int nw = (wraw_st ^ 1) * 2;
                        issue_wraw_256(nw + 0, w0_packed, e, col0, k0_super + 256);
                        issue_wraw_256(nw + 1, w1_packed, e, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (do_wm) mma_ks(0, stage, cnt, acc);
                    if (has_next_sub) {
                        decode_w_sub(s_w0[stage ^ 1], wraw_st * 2 + 0, col0, sub + 1, 0, W_ROWS);
                    } else if (has_next_k) {
                        asm volatile("cp.async.wait_group 1;\n");
                        __syncthreads();
                        decode_w_sub(s_w0[stage ^ 1], (wraw_st ^ 1) * 2 + 0, col0, 0, 0, W_ROWS);
                    }
                    if (do_wm) mma_ks(1, stage, cnt, acc);
                    if (has_next_sub) {
                        decode_w_sub(s_w1[stage ^ 1], wraw_st * 2 + 1, col0, sub + 1, 0, W_ROWS);
                        if (sub == 0 && has_next_super) { asm volatile("cp.async.wait_group 1;\n"); }
                        else                            { asm volatile("cp.async.wait_group 0;\n"); }
                        __syncthreads();
                        stage ^= 1;
                    } else if (has_next_k) {
                        decode_w_sub(s_w1[stage ^ 1], (wraw_st ^ 1) * 2 + 1, col0, 0, 0, W_ROWS);
                        asm volatile("cp.async.wait_group 0;\n");
                        __syncthreads();
                        stage ^= 1;
                        wraw_st ^= 1;
                    }
                }
            }
        }

        const float* sc0_e = w0_scale + static_cast<size_t>(e) * N;
        const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(e) * N) : nullptr;
        const bool has_oc0 = (s_has_oc0 != 0);
        const bool has_oc1 = PairMode && (s_has_oc1 != 0);

        if constexpr (PairMode) {
            __syncthreads();                      // s_x dead -> safe to alias s_ep[64][72]!
            const bool fuse_h32_fp4 = (out_mid_fp4 != nullptr && out_mid_sc != nullptr && ((N & 31) == 0));
            const int N_half = N >> 1;
            const int N_blk  = N >> 5;
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (!is_up) {
#pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        const int c_ep = wn * 32 + ni * 8 + t * 2;
                        *reinterpret_cast<float2*>(&s_ep[wm * 16 + g    ][c_ep]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                        *reinterpret_cast<float2*>(&s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
                __syncthreads();
                if (is_up && wm * 64 + mi * 16 < cnt) {
                    const int r_base = wm * 64 + mi * 16 + g;
                    if (fuse_h32_fp4 && (col0 + wn * 32 + 31 < N)) {
                        const int col_blk = col0 + wn * 32;
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int rm   = r_base + r_sub * 8;
                            const int r_ep = wm * 16 + g + r_sub * 8;
                            float v[8];
#pragma unroll
                            for (int ni = 0; ni < WN_N8; ++ni) {
                                const int c_ep   = wn * 32 + ni * 8 + t * 2;
                                const int c_base = col0 + c_ep;
                                const float2 gv = *reinterpret_cast<const float2*>(&s_ep[r_ep][c_ep]);
                                float g0 = gv.x * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                float g1 = gv.y * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                float u0 = ((r_sub == 0) ? acc[mi][ni][0] : acc[mi][ni][2]) * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                                float u1 = ((r_sub == 0) ? acc[mi][ni][1] : acc[mi][ni][3]) * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                                if ((has_oc0 || has_oc1) && rm < cnt) {
                                    const int raw_r = sorted_slots[start + rm] / topk;
                                    const size_t er0 = static_cast<size_t>(e) * N + c_base;
                                    if (has_oc0) {
#pragma unroll 1
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            const int oc = s_oc0[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                            }
                                        }
                                    }
                                    if (has_oc1) {
#pragma unroll 1
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            const int oc = s_oc1[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                                u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                            }
                                        }
                                    }
                                }
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                v[ni * 2 + 0] = __uint_as_float(bu << 16);
                                v[ni * 2 + 1] = __uint_as_float(bu & 0xffff0000u);
                            }
                            emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_mid_fp4, out_mid_sc);
                        }
                    } else {
                    const int r0 = r_base;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        const int c_ep   = wn * 32 + ni * 8 + t * 2;
                        const int c_base = col0 + c_ep;
                        if (c_base + 1 >= N) continue;
                        auto emit_pair = [&](int rm, int r_ep, float u0_raw, float u1_raw) {
                            if (rm >= cnt) return;
                            const float2 gv = *reinterpret_cast<const float2*>(&s_ep[r_ep][c_ep]);
                            float g0 = gv.x * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                            float g1 = gv.y * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                            float u0 = u0_raw * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                            float u1 = u1_raw * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                            if (has_oc0 || has_oc1) {
                                const int raw_r = sorted_slots[start + rm] / topk;
                                const size_t er0 = static_cast<size_t>(e) * N + c_base;
                                if (has_oc0) {
#pragma unroll 1
                                    for (int oj = 0; oj < n_out; ++oj) {
                                        const int oc = s_oc0[oj];
                                        if (oc >= 0) {
                                            const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                            g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                            g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                        }
                                    }
                                }
                                if (has_oc1) {
#pragma unroll 1
                                    for (int oj = 0; oj < n_out; ++oj) {
                                        const int oc = s_oc1[oj];
                                        if (oc >= 0) {
                                            const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                            u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                            u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                        }
                                    }
                                }
                            }
                            *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) =
                                __floats2bfloat162_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                        };
                        emit_pair(r0, wm * 16 + g,     acc[mi][ni][0], acc[mi][ni][1]);
                        emit_pair(r1, wm * 16 + g + 8, acc[mi][ni][2], acc[mi][ni][3]);
                    }
                    }
                }
                __syncthreads();
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 >= cnt) continue;
                const int r0 = wm * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    auto emit_dn = [&](int rm, float a0, float a1) {
                        if (rm >= cnt) return;
                        float v0 = a0 * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                        float v1 = a1 * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                        if (has_oc0) {
                            const size_t er0 = static_cast<size_t>(e) * N + c_base;
#pragma unroll 1
                            for (int oj = 0; oj < n_out; ++oj) {
                                const int oc = s_oc0[oj];
                                if (oc >= 0) {
                                    const float xv = __bfloat162float(x_raw[static_cast<size_t>(start + rm) * K + oc]);
                                    v0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), v0);
                                    v1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), v1);
                                }
                            }
                        }
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) =
                            __floats2bfloat162_rn(v0, v1);
                    };
                    emit_dn(r0, acc[mi][ni][0], acc[mi][ni][1]);
                    emit_dn(r1, acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
            __syncthreads();
        }
        }
    }
}

// ============================================================================
// Wave 2A: Blackwell 492.7-TFLOPS MXFP4 (m16n8k64.mxf4) JANGH Down Prefill TC!
//   - BK = 128 elements (64 bytes/row), BN = 128, 33.5 KiB SMEM -> 2 CTAs/SM!
// ============================================================================
template <int BITS, int BM = 128>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_fp4_tc(
    const uint8_t* __restrict__ x_fp4,            // [routes, K/2]
    const uint8_t* __restrict__ x_sc,             // [routes, K/32]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [8]
    int32_t* __restrict__ d_tile_ctr,             // [4]
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    int N, int K, int bucket
) {
    constexpr int BN       = 128;
    constexpr int BK_BYTES = 64;                  // 128 E2M1 elements!
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS  = BM / WM_WARPS;
    constexpr int M_ITERS  = WM_ROWS / 16;
    constexpr int WN_COLS  = BN / WN_WARPS;
    constexpr int WN_N8    = WN_COLS / 8;
    constexpr int NW       = 4 * BITS;            // 8, 12, or 16 words per BK=128 (<= 16!)
    constexpr float kJhScale = (BITS == 2) ? 4.05f : ((BITS == 3) ? 2.80f : 2.07f);
    constexpr float kInvJhScale = 1.0f / kJhScale;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK_BYTES];
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint16_t s_lut2[(BITS == 2) ? 256 : 1];
    __shared__ uint8_t  s_lut34[(BITS == 2) ? 1 : (1 << (BITS * 2))];
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    if constexpr (BITS == 2) {
        const uint16_t h0 = jangh_level_h16<2>( tid       & 3);
        const uint16_t h1 = jangh_level_h16<2>((tid >> 2) & 3);
        const uint16_t h2 = jangh_level_h16<2>((tid >> 4) & 3);
        const uint16_t h3 = jangh_level_h16<2>((tid >> 6) & 3);
        const float lv0 = __half2float(*reinterpret_cast<const __half*>(&h0)) * kJhScale;
        const float lv1 = __half2float(*reinterpret_cast<const __half*>(&h1)) * kJhScale;
        const float lv2 = __half2float(*reinterpret_cast<const __half*>(&h2)) * kJhScale;
        const float lv3 = __half2float(*reinterpret_cast<const __half*>(&h3)) * kJhScale;
        s_lut2[tid] = static_cast<uint16_t>(
            cvt_f32x2_e2m1x2_moe(lv0, lv1) | (cvt_f32x2_e2m1x2_moe(lv2, lv3) << 8));
    } else {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask  = (1 << BITS) - 1;
        if (tid < kLutSz) {
            const uint16_t h0 = jangh_level_h16<BITS>(tid & kMask);
            const uint16_t h1 = jangh_level_h16<BITS>(tid >> BITS);
            const float v0 = __half2float(*reinterpret_cast<const __half*>(&h0)) * kJhScale;
            const float v1 = __half2float(*reinterpret_cast<const __half*>(&h1)) * kJhScale;
            s_lut34[tid] = static_cast<uint8_t>(cvt_f32x2_e2m1x2_moe(v0, v1));
        }
    }
    __syncthreads();

    const int qw      = tid >> 4;                 // 0..15 (8 rows/qw = 128 rows!)
    const int ql      = tid & 15;                 // 0..15 (16 groups of 8 weights = 128!)
    const int qw_base = (qw & 1) << 4;            // 0 or 16 inside warp
    const int c16_ql  = ql >> 2;                  // 0..3
    const int u32_ql  = ql & 3;                   // 0..3
    const int row_words = (K >> 5) * BITS;
    const int K_half    = K >> 1;
    const int K_blk     = K >> 5;
    const int rel_bit   = ql * (8 * BITS);
    const int rel_wi    = rel_bit >> 5;
    const int sh        = rel_bit & 31;

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const void* src = x_fp4 + static_cast<size_t>(start + (valid ? r : 0)) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(start + tid) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[8]) {
        const int w0_idx = (k0 >> 5) * BITS;
        const bool ld = (ql < NW);
        const int r0 = qw * 8;
        const size_t er0 = static_cast<size_t>(e) * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? __ldg(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        const int rr = qw * 8 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j;
        } else {
            const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 15)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else                     bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        uint32_t pk = 0u;
        if (col0 + rr < N) {
            if constexpr (BITS == 2) {
                pk = static_cast<uint32_t>(s_lut2[bits & 0xFFu]) |
                     (static_cast<uint32_t>(s_lut2[(bits >> 8) & 0xFFu]) << 16);
            } else if constexpr (BITS == 3) {
                pk = static_cast<uint32_t>(s_lut34[ bits        & 63u])        |
                    (static_cast<uint32_t>(s_lut34[(bits >>  6) & 63u]) <<  8) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 12) & 63u]) << 16) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 18) & 63u]) << 24);
            } else {
                pk = static_cast<uint32_t>(s_lut34[ bits        & 0xFFu])        |
                    (static_cast<uint32_t>(s_lut34[(bits >>  8) & 0xFFu]) <<  8) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 16) & 0xFFu]) << 16) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 24) & 0xFFu]) << 24);
            }
        }
        *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + u32_ql * 4]) = pk;
    };

    auto mma_ks = [&](int ks_idx, int stage, bool do_m1, float acc[M_ITERS][WN_N8][4]) {
        const uint32_t sa0 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
        const int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks_idx * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                sa1 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks_idx * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
            if (ks_idx == 0) {
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start0  = s_meta.y;
        const int tot_cnt = s_meta.z;
        const int col0    = s_meta.w * BN;
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
        const int start = start0 + m_off;
        const int cnt   = min(BM, tot_cnt - m_off);

        float acc[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        uint32_t pw[8];
        prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < 8; ++j) finish_w_row(0, col0, j, pw[j]);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int stage = 0;
        const bool do_wm = (wm * WM_ROWS < cnt);
        const bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += 128) {
            const bool has_next = (k0 + 128 < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + 128, cnt);
                prefetch_w_tile(e, col0, k0 + 128, pw);
            }
            if (do_wm) mma_ks(0, stage, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw[0]);
                finish_w_row(stage ^ 1, col0, 1, pw[1]);
                finish_w_row(stage ^ 1, col0, 2, pw[2]);
                finish_w_row(stage ^ 1, col0, 3, pw[3]);
            }
            if (do_wm) mma_ks(1, stage, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 4, pw[4]);
                finish_w_row(stage ^ 1, col0, 5, pw[5]);
                finish_w_row(stage ^ 1, col0, 6, pw[6]);
                finish_w_row(stage ^ 1, col0, 7, pw[7]);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                stage ^= 1;
            }
        }

        const __half* sc_e = tq2_scales + static_cast<size_t>(e) * N;
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                if (r0 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                }
                if (r1 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
                }
            }
        }
        __syncthreads();
        }
    }
}

// Wave 2C: 512-Thread (16-Warp) BM=256 BN=128 Blackwell MXFP4 JANGH Down Prefill TC!
template <int BITS>
__global__ void __launch_bounds__(512, 1) k_jangh_pf_fp4_bm256_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const __half* __restrict__ tq2_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K, int bucket
) {
    constexpr int BM       = 256;
    constexpr int BN       = 128;
    constexpr int BK_BYTES = 64;
    constexpr int M_ITERS  = 4;                   // 4 M-warps x 64 rows
    constexpr int WN_N8    = 4;                   // 4 N-warps x 32 cols
    constexpr int NW       = 4 * BITS;
    constexpr float kJhScale = (BITS == 2) ? 4.05f : ((BITS == 3) ? 2.80f : 2.07f);
    constexpr float kInvJhScale = 1.0f / kJhScale;

    extern __shared__ uint8_t smem_jh[];
    uint8_t (*s_x)[BM][BK_BYTES] = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_jh);                 // 32,768 B
    uint8_t (*s_w)[BN][BK_BYTES] = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_jh + 32768);         // 16,384 B
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint16_t s_lut2[(BITS == 2) ? 256 : 1];
    __shared__ uint8_t  s_lut34[(BITS == 2) ? 1 : (1 << (BITS * 2))];
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;                   // 0..3
    const int wn   = warp & 3;                    // 0..3
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    if constexpr (BITS == 2) {
        if (tid < 256) {
            const uint16_t h0 = jangh_level_h16<2>( tid       & 3);
            const uint16_t h1 = jangh_level_h16<2>((tid >> 2) & 3);
            const uint16_t h2 = jangh_level_h16<2>((tid >> 4) & 3);
            const uint16_t h3 = jangh_level_h16<2>((tid >> 6) & 3);
            s_lut2[tid] = static_cast<uint16_t>(
                cvt_f32x2_e2m1x2_moe(__half2float(*reinterpret_cast<const __half*>(&h0)) * kJhScale,
                                     __half2float(*reinterpret_cast<const __half*>(&h1)) * kJhScale) |
               (cvt_f32x2_e2m1x2_moe(__half2float(*reinterpret_cast<const __half*>(&h2)) * kJhScale,
                                     __half2float(*reinterpret_cast<const __half*>(&h3)) * kJhScale) << 8));
        }
    } else {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask  = (1 << BITS) - 1;
        if (tid < kLutSz) {
            const uint16_t h0 = jangh_level_h16<BITS>(tid & kMask);
            const uint16_t h1 = jangh_level_h16<BITS>(tid >> BITS);
            s_lut34[tid] = static_cast<uint8_t>(
                cvt_f32x2_e2m1x2_moe(__half2float(*reinterpret_cast<const __half*>(&h0)) * kJhScale,
                                     __half2float(*reinterpret_cast<const __half*>(&h1)) * kJhScale));
        }
    }
    __syncthreads();

    const int qw      = tid >> 4;                 // 0..31 (4 rows/qw = 128 rows!)
    const int ql      = tid & 15;
    const int qw_base = (qw & 1) << 4;
    const int c16_ql  = ql >> 2;
    const int u32_ql  = ql & 3;
    const int row_words = (K >> 5) * BITS;
    const int K_half    = K >> 1;
    const int K_blk     = K >> 5;
    const int rel_bit   = ql * (8 * BITS);
    const int rel_wi    = rel_bit >> 5;
    const int sh        = rel_bit & 31;

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 512) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const void* src = x_fp4 + static_cast<size_t>(start + (valid ? r : 0)) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(start + tid) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[4]) {
        const int w0_idx = (k0 >> 5) * BITS;
        const bool ld = (ql < NW);
        const int r0 = qw * 4;
        const size_t er0 = static_cast<size_t>(e) * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? __ldg(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        const int rr = qw * 4 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j;
        } else {
            const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 15)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else                     bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        uint32_t pk = 0u;
        if (col0 + rr < N) {
            if constexpr (BITS == 2) {
                pk = static_cast<uint32_t>(s_lut2[bits & 0xFFu]) |
                     (static_cast<uint32_t>(s_lut2[(bits >> 8) & 0xFFu]) << 16);
            } else if constexpr (BITS == 3) {
                pk = static_cast<uint32_t>(s_lut34[ bits        & 63u])        |
                    (static_cast<uint32_t>(s_lut34[(bits >>  6) & 63u]) <<  8) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 12) & 63u]) << 16) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 18) & 63u]) << 24);
            } else {
                pk = static_cast<uint32_t>(s_lut34[ bits        & 0xFFu])        |
                    (static_cast<uint32_t>(s_lut34[(bits >>  8) & 0xFFu]) <<  8) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 16) & 0xFFu]) << 16) |
                    (static_cast<uint32_t>(s_lut34[(bits >> 24) & 0xFFu]) << 24);
            }
        }
        *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + u32_ql * 4]) = pk;
    };

    auto mma_ks = [&](int ks_idx, int stage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_r[M_ITERS], a1_r[M_ITERS], a2_r[M_ITERS], a3_r[M_ITERS], sa_r[M_ITERS];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int m0 = wm * 64 + mi * 16;
            if (m0 < cnt) {
                sa_r[mi] = (t < 2) ? sA_sc[stage][m0 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                const int ar = m0 + la_row;
                ldmatrix_x4(a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi],
                            &s_x[stage][ar][swz64_u4(ar, ks_idx * 2 + la_half) * 16]);
            } else {
                a0_r[mi] = 0u; a1_r[mi] = 0u; a2_r[mi] = 0u; a3_r[mi] = 0u; sa_r[mi] = 0x7F7F7F7Fu;
            }
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int br = wn * 32 + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 < cnt) {
                    if (ks_idx == 0) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    } else {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start0  = s_meta.y;
        const int tot_cnt = s_meta.z;
        const int col0    = s_meta.w * BN;
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
        const int start = start0 + m_off;
        const int cnt   = min(BM, tot_cnt - m_off);

        float acc[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        uint32_t pw[4];
        prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < 4; ++j) finish_w_row(0, col0, j, pw[j]);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int stage = 0;
        const bool do_wm = (wm * 64 < cnt);
        for (int k0 = 0; k0 < K; k0 += 128) {
            const bool has_next = (k0 + 128 < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + 128, cnt);
                prefetch_w_tile(e, col0, k0 + 128, pw);
            }
            if (do_wm) mma_ks(0, stage, cnt, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw[0]);
                finish_w_row(stage ^ 1, col0, 1, pw[1]);
            }
            if (do_wm) mma_ks(1, stage, cnt, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 2, pw[2]);
                finish_w_row(stage ^ 1, col0, 3, pw[3]);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                stage ^= 1;
            }
        }

        const __half* sc_e = tq2_scales + static_cast<size_t>(e) * N;
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            if (wm * 64 + mi * 16 >= cnt) continue;
            const int r0 = wm * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                if (r0 < cnt) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) = __floats2bfloat162_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                if (r1 < cnt) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) = __floats2bfloat162_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
            }
        }
        __syncthreads();
        }
    }
}

// ============================================================================
// Rate dispatch
// ============================================================================

[[noreturn]] static void die(const char* fmt, int v) {
    std::fprintf(stderr, "[hy41_janght] ");
    std::fprintf(stderr, fmt, v);
    std::fprintf(stderr, "\n");
    std::abort();
}

static int sm_count() {
    static const int n = []() {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 48;
        return sms;
    }();
    return n;
}

// 64-column tiles for experts with up to 32 rows: better on the 48-SM Spark
static bool small_tile_n64() { return sm_count() <= 64; }

struct JangtNormConsts { float mu0, mu1, inv_sd0, inv_sd1; };

static JangtNormConsts get_jangt_consts(int bits_x2) {
    const JangtRateInfo& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtNormConsts c{};
    std::memcpy(&c.mu0, &r.mu0_bits, 4);
    std::memcpy(&c.mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    return c;
}

template <bool PairMode, int BM, int BN>
static void dispatch_jangt_pf_fp4_one(
    int bits_x2, int bucket, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    uint8_t* out_mid_fp4 = nullptr, uint8_t* out_mid_sc = nullptr
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w0_pk = w0.jt_packed;
    const uint32_t* w1_pk = w1 ? w1->jt_packed : nullptr;
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    if constexpr (BM == 256) {
        const int grid = sm_count();
        auto launch_r256 = [&]<int SB, int S1, int S2, int S3, uint32_t ML>() {
            constexpr size_t kRawStride = (static_cast<size_t>(SB) + 2ULL) & ~1ULL;
            constexpr size_t kWrawSlots = PairMode ? 4ULL : 2ULL;
            constexpr size_t kDynSmem   = 49152ULL + kWrawSlots * static_cast<size_t>(BN) * kRawStride * 4ULL;
            auto fn = k_jangt_pf_fp4_bm256_tc<SB, S1, S2, S3, ML, PairMode, BN>;
            static std::once_flag once[16];
            int dev = 0; cudaGetDevice(&dev);
            const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
            const int smem_bytes = static_cast<int>(kDynSmem);
            std::call_once(once[dslot], [fn, smem_bytes]() {
                HY41_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            });
            fn<<<grid, 512, kDynSmem, s>>>(
                x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
                out_bf16, c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
                w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, bucket,
                out_mid_fp4, out_mid_sc);
        };
        switch (bits_x2) {
            case 2: launch_r256.template operator()< 8, 2,  4,  6,  590428815u>(); break;
            case 3: launch_r256.template operator()<12, 2,  6,  8, 2124823417u>(); break;
            case 4: launch_r256.template operator()<16, 4,  8, 12,  636231159u>(); break;
            case 5: launch_r256.template operator()<20, 4, 10, 14,  636231159u>(); break;
            case 6: launch_r256.template operator()<24, 6, 12, 18,  668265263u>(); break;
            default: die("Unsupported JANGT bits_x2=%d in BM256 FP4 prefill TC", bits_x2);
        }
        return;
    } else {
        const int grid = sm_count() * ((BM == 32 && BN == 64) ? ((bits_x2 <= 3) ? 4 : 3) : 2);
        auto launch_rate = [&]<int SB, int S1, int S2, int S3, uint32_t ML>() {
            constexpr size_t kRawStride   = (static_cast<size_t>(SB) + 2ULL) & ~1ULL;
            constexpr size_t kBaseSmem    = 2ULL * static_cast<size_t>(BM + BN) * 64ULL;
            constexpr size_t kWrawBytes   = static_cast<size_t>(BN) * kRawStride * 4ULL;
            constexpr size_t kSmemBudget  = (BM == 32 && BN == 64) ? 19968ULL : 44032ULL;
            constexpr bool   kRing3Pair   = PairMode && ((kBaseSmem + 3ULL * kWrawBytes) <= kSmemBudget);
            constexpr bool   kDbWraw      = !PairMode && ((kBaseSmem + 2ULL * kWrawBytes) <= kSmemBudget);
            constexpr size_t kWrawSlots   = kRing3Pair ? 3ULL : ((PairMode || kDbWraw) ? 2ULL : 1ULL);
            constexpr size_t kDynSmem     = kBaseSmem + kWrawSlots * kWrawBytes;
            auto fn = k_jangt_pf_fp4_tc<SB, S1, S2, S3, ML, PairMode, BM, BN>;
            if constexpr (kDynSmem > 36864ULL) {
                static std::once_flag once[16];
                int dev = 0; cudaGetDevice(&dev);
                const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
                const int smem_bytes = static_cast<int>(kDynSmem);
                std::call_once(once[dslot], [fn, smem_bytes]() {
                    HY41_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
                });
            }
            fn<<<grid, 256, kDynSmem, s>>>(
                x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
                out_bf16, c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
                w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, bucket,
                out_mid_fp4, out_mid_sc);
        };
        switch (bits_x2) {
            case 2: launch_rate.template operator()< 8, 2,  4,  6,  590428815u>(); break;
            case 3: launch_rate.template operator()<12, 2,  6,  8, 2124823417u>(); break;
            case 4: launch_rate.template operator()<16, 4,  8, 12,  636231159u>(); break;
            case 5: launch_rate.template operator()<20, 4, 10, 14,  636231159u>(); break;
            case 6: launch_rate.template operator()<24, 6, 12, 18,  668265263u>(); break;
            default: die("Unsupported JANGT bits_x2=%d in FP4 prefill TC", bits_x2);
        }
    }
}

template <bool PairMode>
static void dispatch_jangt_pf_fp4_bucketed(
    int bits_x2, int routes, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    bool use_bm256 = false,
    uint8_t* out_mid_fp4 = nullptr, uint8_t* out_mid_sc = nullptr
) {
    const bool use_b0_n64 = (out_mid_fp4 == nullptr) && small_tile_n64();
    if (use_b0_n64) {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 64>(
            bits_x2, 0, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
            out_mid_fp4, out_mid_sc);
    } else {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 128>(
            bits_x2, 0, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
            out_mid_fp4, out_mid_sc);
    }
    if (routes > 32) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 128, 64>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 128, 128>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            }
        } else if constexpr (PairMode) {
            if (bits_x2 <= 4) {
                dispatch_jangt_pf_fp4_one<true, 64, 128>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<true, 64, 64>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            }
        } else {
            dispatch_jangt_pf_fp4_one<false, 64, 128>(
                bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                out_mid_fp4, out_mid_sc);
        }
    }
    if (routes > (use_bm256 ? 128 : 64)) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 256, 64>(
                    bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 256, 128>(
                    bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                    out_mid_fp4, out_mid_sc);
            }
        } else if constexpr (PairMode) {
            dispatch_jangt_pf_fp4_one<true, 128, 64>(
                bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                out_mid_fp4, out_mid_sc);
        } else {
            dispatch_jangt_pf_fp4_one<false, 128, 128>(
                bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route,
                out_mid_fp4, out_mid_sc);
        }
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_tc_s1(
    int bits_x2, dim3 grid, size_t smem_bytes, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const int32_t* topk_ids,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int routes, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_tc_s1< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_tc_s1<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_tc_s1<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_tc_s1<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_tc_s1<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair tc_s1", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_tc(
    int bits_x2, int grid, size_t smem_bytes, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair tc", bits_x2);
    }
}

template <bool HAS_OUTLIERS, int Mode>
static void dispatch_jangt_down_tc(
    int bits_x2, dim3 grid, size_t smem_bytes, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const float* mid_bias, const __nv_bfloat16* mid_raw,
    const int32_t* topk_ids,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& down,
    __nv_bfloat16* slot_out, int routes
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 3: k_jangt_down_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 4: k_jangt_down_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 5: k_jangt_down_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 6: k_jangt_down_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down tc", bits_x2);
    }
}

template <int Mode>
static void dispatch_jangh_down_tc(
    int jh_bits, dim3 grid, size_t smem_bytes, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc,
    const int32_t* topk_ids,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& down,
    __nv_bfloat16* slot_out, int routes
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    const auto* sc = static_cast<const __half*>(down.tq2_scales);
    switch (jh_bits) {
        case 2: k_jangh_down_tc<2, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, slot_out, down.N, down.K, routes); break;
        case 3: k_jangh_down_tc<3, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, slot_out, down.N, down.K, routes); break;
        case 4: k_jangh_down_tc<4, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, slot_out, down.N, down.K, routes); break;
        default: die("Unsupported JANGH bits=%d in down tc", jh_bits);
    }
}

// H128 rotation of `rows` inputs into range-scaled FP16 pairs, with the trellis mean as a separate bias
static void launch_prep_jangt(
    const __nv_bfloat16* x, const ExpertProjWeights& w, const int32_t* route_ids,
    __half2* out_h2, float* out_sc, float* out_bias, int rows, bool per_route, bool x_is_per_route, cudaStream_t s
) {
    const auto c = get_jangt_consts(w.bits_x2);
    auto go = [&]<int WARPS, int BLKS>() {
        k_jangt_prep_x_h2_spark<WARPS, BLKS><<<rows, WARPS * 32, 0, s>>>(
            x, w.jt_su, w.jt_cs, w.jt_ocol, route_ids, out_h2, out_sc, out_bias,
            c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
            w.K, rows, kTopK, w.n_out, per_route, x_is_per_route);
    };
    switch (w.K) {
        case 1536: go.template operator()<6, 2>(); break;
        case 768:  go.template operator()<6, 1>(); break;
        case 384:  go.template operator()<3, 1>(); break;
        default:   die("Unsupported JANGT width K=%d", w.K);
    }
}

static void launch_prep_jangh(const __nv_bfloat16* x, __half2* out_h2, float* out_sc, int K, int rows, cudaStream_t s) {
    switch (K) {
        case 1536: k_jangh_prep_x_h2_spark<6><<<rows, 288, 0, s>>>(x, out_h2, out_sc, K, rows); break;
        case 768:  k_jangh_prep_x_h2_spark<3><<<rows, 288, 0, s>>>(x, out_h2, out_sc, K, rows); break;
        case 384:  k_jangh_prep_x_h2_spark<2><<<rows, 288, 0, s>>>(x, out_h2, out_sc, K, rows); break;
        default:   die("Unsupported JANGH width K=%d", K);
    }
}

static void moe_exact(
    const __nv_bfloat16* x, const int32_t* route_ids, const float* route_w,
    const ExpertProjWeights& gate, const ExpertProjWeights& up, const ExpertProjWeights& down,
    __nv_bfloat16* y, JanghtMoeScratch& sc, int M, float swiglu_limit, cudaStream_t s
) {
    const int  routes = M * kTopK;
    const int  sms    = sm_count();
    const bool single = (M == 1);
    const bool gu_per_route = (gate.n_out > 0 || gate.jt_cs != nullptr); // the input then depends on the expert
    __half2* x_h2   = reinterpret_cast<__half2*>(sc.d_x_h2);
    __half2* mid_h2 = reinterpret_cast<__half2*>(sc.d_mid_h2);

    if (!single) {
        k_group_decode_experts_spark<<<1, 256, 0, s>>>(
            route_ids, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_tile_ctr, routes);
    }

    // Gate + up + SwiGLU
    launch_prep_jangt(x, gate, route_ids, x_h2, sc.d_x_sc, sc.d_x_bias, gu_per_route ? routes : M, gu_per_route, false, s);
    auto gate_up = [&]<bool OUT>() {
        if (single) {
            dispatch_jangt_pair_tc_s1<OUT>(
                gate.bits_x2, dim3(gate.N >> 3, routes), 2ULL * 8ULL * gate.W * sizeof(uint32_t), s,
                x_h2, sc.d_x_sc, sc.d_x_bias, x, route_ids, gate, up, sc.d_mid, routes, swiglu_limit, gu_per_route);
        } else {
            dispatch_jangt_pair_tc<OUT>(
                gate.bits_x2, std::min(routes * (gate.N >> 4), sms * 5), 0, s,
                x_h2, sc.d_x_sc, sc.d_x_bias, x, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps,
                sc.d_tile_ctr, gate, up, sc.d_mid, kTopK, swiglu_limit, gu_per_route);
        }
    };
    if (gate.n_out > 0) gate_up.template operator()<true>(); else gate_up.template operator()<false>();

    // Down, one output row per route
    if (down.scheme == ExpertScheme::Jangt) {
        launch_prep_jangt(sc.d_mid, down, route_ids, mid_h2, sc.d_mid_sc, sc.d_mid_bias, routes, true, true, s);
        const size_t row_bytes = static_cast<size_t>(down.W) * sizeof(uint32_t);
        auto dn = [&]<bool OUT>() {
            if (single) {
                dispatch_jangt_down_tc<OUT, 1>(
                    down.bits_x2, dim3(down.N >> 4, routes), 16ULL * row_bytes, s,
                    mid_h2, sc.d_mid_sc, sc.d_mid_bias, sc.d_mid, route_ids, nullptr, nullptr, nullptr, nullptr, nullptr,
                    down, sc.d_slot, routes);
            } else {
                dispatch_jangt_down_tc<OUT, 0>(
                    down.bits_x2, dim3(std::min(routes * (down.N >> 5), sms * 4)), 32ULL * row_bytes, s,
                    mid_h2, sc.d_mid_sc, sc.d_mid_bias, sc.d_mid, nullptr,
                    sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_tile_ctr + 1, down, sc.d_slot, routes);
            }
        };
        if (down.n_out > 0) dn.template operator()<true>(); else dn.template operator()<false>();
    } else {
        launch_prep_jangh(sc.d_mid, mid_h2, sc.d_mid_sc, down.K, routes, s);
        const int    row_words = (down.K >> 5) * down.jh_bits;
        const size_t row_bytes = static_cast<size_t>(row_words + ((row_words & 7) == 0 ? 4 : 0)) * sizeof(uint32_t);
        if (single) {
            dispatch_jangh_down_tc<1>(
                down.jh_bits, dim3(down.N >> 4, routes), 16ULL * row_bytes, s,
                mid_h2, sc.d_mid_sc, route_ids, nullptr, nullptr, nullptr, nullptr, nullptr, down, sc.d_slot, routes);
        } else {
            dispatch_jangh_down_tc<0>(
                down.jh_bits, dim3(std::min(routes * (down.N >> 5), sms * 4)), 32ULL * row_bytes, s,
                mid_h2, sc.d_mid_sc, nullptr,
                sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_tile_ctr + 1, down, sc.d_slot, routes);
        }
    }

    // Weighted sum in route order, the same for every M
    k_moe_combine_bf16<<<dim3((kLatentDim / 8 + 255) / 256, M), 256, 0, s>>>(
        sc.d_slot, nullptr, route_w, y, M, kLatentDim, kTopK);
}

static void moe_prefill(
    const __nv_bfloat16* x, const int32_t* route_ids, const float* route_w,
    const ExpertProjWeights& gate, const ExpertProjWeights& up, const ExpertProjWeights& down,
    __nv_bfloat16* y, JanghtMoeScratch& sc, int M, float swiglu_limit, cudaStream_t s
) {
    const int  routes = M * kTopK;
    const int  sms    = sm_count();
    const bool gu_per_route = (gate.n_out > 0 || gate.jt_cs != nullptr);
    const bool jangh_down   = (down.scheme == ExpertScheme::Jangh);

    // Tile shapes by rows per expert: up to 32, up to b1, more
    const bool big    = (routes >= 4096);
    const int  b1     = big ? 128 : 64;
    const int  b2     = big ? 256 : 128;
    const int  b2_cap = big ? ((routes >= 32768) ? 2048 : ((routes >= 16384) ? 1024 : 512)) : 0;
    auto tiles = [](int n, int bn) { return (n + bn - 1) / bn; };
    const int gu_nb0 = tiles(gate.N, (!jangh_down && small_tile_n64()) ? 64 : 128);
    const int gu_nb1 = tiles(gate.N, (big || gate.bits_x2 > 4) ? 64 : 128);
    k_pf_sort_and_tile_bucketed<<<1, 256, 0, s>>>(
        route_ids, sc.d_exp_counts, sc.d_exp_offs, sc.d_sorted_slots, sc.d_inv_sorted,
        sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr, routes, kNumRoutedExperts,
        gu_nb0, gu_nb1, tiles(gate.N, 64), b1, b2, b2_cap);

    // Gate + up + SwiGLU, output sorted by expert. A JANGH down takes its rotated 4-bit input straight from here.
    const int x_rows = gu_per_route ? routes : M;
    k_pf_prep_jangt_fp4<<<(x_rows * (gate.K >> 7) + 7) / 8, 256, 0, s>>>(
        x, gate.jt_su, gate.jt_cs, gate.jt_ocol,
        gu_per_route ? route_ids : nullptr, gu_per_route ? sc.d_sorted_slots : nullptr,
        sc.d_pf_fp4, sc.d_pf_sc, gate.K, x_rows, gate.n_out, gu_per_route ? kTopK : 1, gu_per_route, false);
    dispatch_jangt_pf_fp4_bucketed<true>(
        gate.bits_x2, routes, s, sc.d_pf_fp4, sc.d_pf_sc, x,
        sc.d_sorted_slots, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
        gate, &up, sc.d_mid, kTopK, swiglu_limit, gu_per_route, big,
        jangh_down ? sc.d_pf_mid_fp4 : nullptr, jangh_down ? sc.d_pf_mid_sc : nullptr);

    // Down
    const int dn_nb = tiles(down.N, 128);
    k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(
        sc.d_exp_offs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr, 0, kNumRoutedExperts,
        tiles(down.N, (!jangh_down && small_tile_n64()) ? 64 : 128), dn_nb, dn_nb, b1, b2, b2_cap);
    if (!jangh_down) {
        k_pf_prep_jangt_fp4<<<(routes * (down.K >> 7) + 7) / 8, 256, 0, s>>>(
            sc.d_mid, down.jt_su, down.jt_cs, down.jt_ocol, route_ids, sc.d_sorted_slots,
            sc.d_pf_mid_fp4, sc.d_pf_mid_sc, down.K, routes, down.n_out, 1, true, true);
        dispatch_jangt_pf_fp4_bucketed<false>(
            down.bits_x2, routes, s, sc.d_pf_mid_fp4, sc.d_pf_mid_sc, sc.d_mid,
            sc.d_sorted_slots, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
            down, nullptr, sc.d_slot, kTopK, 0.0f, true, big);
    } else {
        auto run = [&]<int BITS>() {
            const auto* scales = static_cast<const __half*>(down.tq2_scales);
            auto bucket = [&]<int BM>(int b) {
                k_jangh_pf_fp4_tc<BITS, BM><<<sms * 2, 256, 0, s>>>(
                    sc.d_pf_mid_fp4, sc.d_pf_mid_sc, sc.d_sorted_slots, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                    down.tq2_packed, scales, sc.d_slot, down.N, down.K, b);
            };
            bucket.template operator()<32>(0);
            if (!big) {
                bucket.template operator()<64>(1);
                bucket.template operator()<128>(2);
                return;
            }
            bucket.template operator()<128>(1);
            constexpr int kSmem = 49152;
            static std::once_flag once;
            std::call_once(once, [] {
                HY41_CUDA_CHECK(cudaFuncSetAttribute(
                    k_jangh_pf_fp4_bm256_tc<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
            });
            k_jangh_pf_fp4_bm256_tc<BITS><<<sms, 512, kSmem, s>>>(
                sc.d_pf_mid_fp4, sc.d_pf_mid_sc, sc.d_sorted_slots, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                down.tq2_packed, scales, sc.d_slot, down.N, down.K, 2);
        };
        switch (down.jh_bits) {
            case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break;
            case 4: run.template operator()<4>(); break;
            default: die("Unsupported JANGH bits=%d", down.jh_bits);
        }
    }

    k_moe_combine_bf16<<<dim3((kLatentDim / 8 + 255) / 256, M), 256, 0, s>>>(
        sc.d_slot, sc.d_inv_sorted, route_w, y, M, kLatentDim, kTopK);
}

} // namespace

void JanghtMoeScratch::init(int max_m, int inter_loc) {
    destroy();
    const size_t routes = static_cast<size_t>(std::max(max_m, kExactRows)) * kTopK;
    const size_t exact  = static_cast<size_t>(kExactRows) * kTopK;
    // Worst case per expert: one part-filled tile row plus its full ones, in 64-column tiles
    const size_t tiles  = (kNumRoutedExperts + routes / 32 + 64) * (static_cast<size_t>(kLatentDim) / 64);
    auto alloc = [](auto*& p, size_t n) { HY41_CUDA_CHECK(cudaMalloc(&p, n * sizeof(*p))); };
    alloc(d_mid, routes * inter_loc);
    alloc(d_slot, routes * kLatentDim);
    alloc(d_tile_ctr, 4);
    alloc(d_grp_exp, exact);
    alloc(d_grp_cnt, exact);
    alloc(d_grp_slots, exact * 16);
    alloc(d_num_grps, 2);
    alloc(d_x_h2, exact * kLatentDim);
    alloc(d_x_sc, exact);
    alloc(d_x_bias, exact);
    alloc(d_mid_h2, exact * inter_loc);
    alloc(d_mid_sc, exact);
    alloc(d_mid_bias, exact);
    alloc(d_exp_counts, kNumRoutedExperts);
    alloc(d_exp_offs, kNumRoutedExperts + 1);
    alloc(d_sorted_slots, routes);
    alloc(d_inv_sorted, routes);
    alloc(d_tile_meta, tiles * 4);
    alloc(d_num_tiles, 8);
    alloc(d_pf_fp4, routes * kLatentDim / 2);  // per route when gate/up have outliers or column scales
    alloc(d_pf_sc, routes * kLatentDim / 32);
    alloc(d_pf_mid_fp4, routes * inter_loc / 2);
    alloc(d_pf_mid_sc, routes * inter_loc / 32);
}

void JanghtMoeScratch::destroy() {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_mid); cf(d_slot); cf(d_tile_ctr);
    cf(d_grp_exp); cf(d_grp_cnt); cf(d_grp_slots); cf(d_num_grps);
    cf(d_x_h2); cf(d_x_sc); cf(d_x_bias); cf(d_mid_h2); cf(d_mid_sc); cf(d_mid_bias);
    cf(d_exp_counts); cf(d_exp_offs); cf(d_sorted_slots); cf(d_inv_sorted); cf(d_tile_meta); cf(d_num_tiles);
    cf(d_pf_fp4); cf(d_pf_sc); cf(d_pf_mid_fp4); cf(d_pf_mid_sc);
}

void launch_janght_latent_moe(
    const __nv_bfloat16* d_latent_in, const int32_t* d_route_ids, const float* d_route_w,
    const ExpertProjWeights& gate, const ExpertProjWeights& up, const ExpertProjWeights& down,
    __nv_bfloat16* d_latent_out, JanghtMoeScratch& sc, int M, float swiglu_limit, cudaStream_t stream)
{
    static const bool exact_prefill = []() {
        const char* e = std::getenv("HY41_PREFILL_JANGHT_EXACT");
        return e && e[0] == '1';
    }();
    if (M > kExactRows && !exact_prefill) {
        moe_prefill(d_latent_in, d_route_ids, d_route_w, gate, up, down, d_latent_out, sc, M, swiglu_limit, stream);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += kExactRows) {
        const size_t o = static_cast<size_t>(m0);
        moe_exact(d_latent_in + o * kLatentDim, d_route_ids + o * kTopK, d_route_w + o * kTopK, gate, up, down,
                  d_latent_out + o * kLatentDim, sc, std::min(kExactRows, M - m0), swiglu_limit, stream);
    }
}

} // namespace hy41::kernels
