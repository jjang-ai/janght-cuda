// ============================================================================
// ds41j_janght_moe.cu — Blackwell sm_121a Fused Hadamard Trellis (JANGT) &
//                       JANGH MoE Kernels and Megakernels
//
// Supports ALL DeepSeek-V4.1-Flash-1214 JANGHT1.4 (TP=1, I=2304) and
// JANGHT3.0 (TP=2, I=1152) mixed projections:
//   - JANGT v1 (12-bit trellis, H128): jt1, jt1.5, jt2, jt2.5, jt3
//     (with/without outliers jt_ocol/jt_wout, optional per-expert jt_cs)
//   - JANGH v2 (OddCubicV2, H32):      jh2, jh3, jh4
//
// Execution paths:
//   1. M == 1 (Lean Decode Megakernels):
//      - Fused H128 rotate + range-scale pack
//      - Warp-split Gate+Up JANGT pair -> in-register SwiGLU(10.0) -> BF16 mid
//      - Fused Down (JANGT or JANGH) + deterministic ascending-ID combine (220+ GB/s)
//   2. M == 2..16 (Expert-Grouped Blackwell m16n8k16 FP16 Tensor Core Verify):
//      - Zero-sync 1-CTA bitonic/count expert grouper (static CUDA-Graph safe!)
//      - Reads each unique active expert's packed trellis weights ONCE for all
//        cnt in [1..16] tokens hitting that expert (3.8-4.5x faster than ungrouped!)
//      - Dedicated fast paths for cnt == 1 (scalar/half2) and cnt >= 2 (mma.m16n8k16)
//   3. M > 16 (Blackwell sm_121a FP8 m16n8k32.e4m3 Tensor Core Prefill):
//      - Fused H128 / H32 activation rotation -> FP8 e4m3
//      - Decodes JANGT trellis directly to e4m3x2 via single-insn cvt.rn.satfinite.e4m3x2.f16x2
//        and JANGH via single-insn prmt.b32 LUT -> feeds mma.sync.aligned.m16n8k32.e4m3!
//      - Work-stealing dynamic tile scheduler across all 48 GB10 SMs!
// ============================================================================

#include "ds41j_kernels.h"
#include "ds41j_comm.h"

#include <cuda_bf16.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace ds41j::kernels {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32  = 0.1767766952966369f;
constexpr float kFp8WeightScale = 32.0f;
constexpr float kInvFp8WeightScale = 1.0f / 32.0f;

__device__ __forceinline__ uint32_t fshr_u32(uint32_t lo, uint32_t hi, int sh) {
    return __funnelshift_r(lo, hi, sh);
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

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t cvt_h2_e4m3x2(uint32_t h2) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "r"(h2));
    return r;
}

[[maybe_unused]] __device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async16_cg_sz(void* smem_dst, const void* gmem_src, int src_sz) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void cp_async16_cg_l2_first(void* smem_dst, const void* gmem_src, int src_sz) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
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

__device__ __forceinline__ void cp_async_commit_grp() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

__device__ __forceinline__ float ue8m0_to_f32_moe(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

[[maybe_unused]] __device__ __forceinline__ float fp8_e4m3_to_f32_moe(uint8_t b) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = b;
    return static_cast<float>(q);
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

// Exact Sylvester H128 across 32 lanes x 4 consecutive floats/lane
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

// Exact Sylvester H32 across 32 lanes x 1 float/lane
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

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

struct JangtNormConsts {
    float mu0, mu1, inv_sd0, inv_sd1;
    __half2 h_inv_scaled;   // inv_sd * kFp8WeightScale
    __half2 h_bias_scaled;  // (-mu * inv_sd) * kFp8WeightScale
    __half2 h_inv;
    __half2 h_bias;
};

static inline JangtNormConsts get_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtNormConsts c{};
    std::memcpy(&c.mu0, &r.mu0_bits, 4);
    std::memcpy(&c.mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    c.h_inv  = __floats2half2_rn(c.inv_sd0, c.inv_sd1);
    c.h_bias = __floats2half2_rn(-c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1);
    c.h_inv_scaled  = __floats2half2_rn(c.inv_sd0 * kFp8WeightScale, c.inv_sd1 * kFp8WeightScale);
    c.h_bias_scaled = __floats2half2_rn(-c.mu0 * c.inv_sd0 * kFp8WeightScale, -c.mu1 * c.inv_sd1 * kFp8WeightScale);
    return c;
}

// ============================================================================
// 1. Exact DeepSeek-V4.1-Flash-1214 Router:
//    logits = x @ gate_w^T -> s = sqrt(softplus(logits))
//    sel = s + (is_img ? bias_vl : bias) -> top-k (tie-break ascending expert id!)
//    w = s[ids] / sum(s[ids]) * routed_scale (1.5)
// ============================================================================
__device__ __forceinline__ float sqrt_softplus(float x) {
    // Exact numerically stable softplus: log(1 + exp(x))
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return sqrtf(fmaxf(sp, 0.0f));
}

// Missing winners must never reach the histogram or the grouped row packer.
// Safety case from ds41-fast 1a042ca (MIT). Independent implementation.
__device__ __forceinline__ float router_choice(float logit, float bias, float& weight) {
    weight = sqrt_softplus(logit);
    const float value = weight + bias;
    return isfinite(logit) && isfinite(value) ? value : -CUDART_INF_F;
}

// High-occupancy Blackwell 188-SM zero-atomic cooperative Router GEMV (384 CTAs x 256 threads = 16 warps/SM!)
// Followed by zero-SMEM zero-barrier 1-warp-per-token k_moe_router_topk_from_logits (~7 us total vs 17.7 us w/ atomicAdd!)
template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_moe_router_gemv_coop(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int D8 = kHiddenSize >> 3;          // 640 uint4s per row
    const uint4* w4 = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(e) * kHiddenSize);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = tid; i < D8; i += 256) {
        const uint4 wv = ld_stream_u4(w4 + i);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize) + i);
                float a = acc[m];
                a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
                a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
                a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
                a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
                a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
                acc[m] = a;
            }
        }
    }

    __shared__ float s_w[MAX_M][8];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        out_logits[static_cast<size_t>(m) * E + e] =
            s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] +
            s_w[m][4] + s_w[m][5] + s_w[m][6] + s_w[m][7];
    }
}

// Wave-5 Parallel Router GEMV (M <= 16): reads gate_w [E, 5120] ONCE across all SMs!
// NW=8 -> 48 CTAs on 48-SM GB10; NW=2 -> 192 CTAs on 188-SM RTX PRO 6000!
template <int MAX_M, int NW>
__global__ void __launch_bounds__(NW * 32, 4) k_moe_router_gemv_mr(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.x * NW + warp;

    // Tile K in chunks of 512 BF16 (M <= 16 -> max 16 KiB SMEM!)
    __shared__ alignas(16) __nv_bfloat16 s_x[MAX_M][512];
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* we = (e < E) ? (gate_w + static_cast<size_t>(e) * kHiddenSize) : nullptr;

    for (int k0 = 0; k0 < kHiddenSize; k0 += 512) {
        // Load x[0..M-1, k0..k0+511] cooperatively (64 uint4s per row)
        const int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += NW * 32) {
            const int m = idx >> 6;
            const int c8 = idx & 63;
            *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize + k0 + c8 * 8));
        }
        __syncthreads();

        if (e < E) {
            // 32 lanes * 2 iterations * 8 elems = 512 elems
            const uint4* w4 = reinterpret_cast<const uint4*>(we + k0);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int c8 = it * 32 + lane;
                const uint4 wv = ld_stream_u4(w4 + c8);
                const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][c8 * 8]);
                        float a = acc[m];
                        a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                        a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
                        a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                        a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
                        a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
                        a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
                        a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                        a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
                        acc[m] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (e < E) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) out_logits[static_cast<size_t>(m) * E + e] = v;
            }
        }
    }
}

// DS41J_GREETING_GUARD: bias_first is the untouched bias for the row that holds position 0. With row_pos, that is any row at
// position 0; without it, the caller passes bias_first only when its first row is position 0.
__device__ __forceinline__ bool first_token_row(const float* bias_first, const int32_t* row_pos, int m) {
    return bias_first != nullptr && (row_pos != nullptr ? row_pos[m] == 0 : m == 0);
}

// Ultra-fast ZERO-STACK 4-warp (128 threads x 3 scalar regs = 384 experts) exact 1214 Router Top-K!
// 0 bytes stack frame, 0 s_sc/s_sel SMEM arrays, 6 barriers total (~2 us vs 12 us stack-spilling 1-warp!)
__global__ void __launch_bounds__(128, 8) k_moe_router_topk_fast(
    const float* __restrict__ logits,             // [M, E] (or [4, M, E] int32_t when sk_splits==4 & x_s!=nullptr!)
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale, int sk_splits = 1,
    const float* __restrict__ gate_s_i8 = nullptr,
    const float* __restrict__ x_s_i8 = nullptr,
    const float* __restrict__ bias_first = nullptr, const int32_t* __restrict__ row_pos = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3
    const int lane = tid & 31;

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : (first_token_row(bias_first, row_pos, m) ? bias_first : bias);
    const size_t stride_sk = static_cast<size_t>(M) * E;
    const float* lrow = logits + static_cast<size_t>(m) * E;
    const int32_t* irow = reinterpret_cast<const int32_t*>(logits) + static_cast<size_t>(m) * E;
    const bool exact_i32_sk = ((sk_splits == 4 || sk_splits == 8) && gate_s_i8 != nullptr && x_s_i8 != nullptr);
    const float xs_m = exact_i32_sk ? __ldg(x_s_i8 + m) : 0.0f;

    auto load_l = [&](int e) -> float {
        if (exact_i32_sk) {
            int32_t s = __ldg(irow + e) + __ldg(irow + stride_sk + e)
                      + __ldg(irow + 2 * stride_sk + e) + __ldg(irow + 3 * stride_sk + e);
            if (sk_splits == 8) {
                s += __ldg(irow + 4 * stride_sk + e) + __ldg(irow + 5 * stride_sk + e)
                   + __ldg(irow + 6 * stride_sk + e) + __ldg(irow + 7 * stride_sk + e);
            }
            return static_cast<float>(s) * (__ldg(gate_s_i8 + e) * xs_m);
        }
        float v = __ldg(lrow + e);
        if (sk_splits == 4) {
            v = (v + __ldg(lrow + stride_sk + e))
              + (__ldg(lrow + 2 * stride_sk + e) + __ldg(lrow + 3 * stride_sk + e));
        }
        return v;
    };

    // Exactly 3 scalar experts per thread -> 0 bytes local stack, 100% live registers!
    const int e0 = tid;
    const int e1 = tid + 128;
    const int e2 = tid + 256;

    float sc0 = 0.0f, sel0 = -CUDART_INF_F;
    float sc1 = 0.0f, sel1 = -CUDART_INF_F;
    float sc2 = 0.0f, sel2 = -CUDART_INF_F;
    if (e0 < E) sel0 = router_choice(load_l(e0), active_bias ? __ldg(active_bias + e0) : 0.0f, sc0);
    if (e1 < E) sel1 = router_choice(load_l(e1), active_bias ? __ldg(active_bias + e1) : 0.0f, sc1);
    if (e2 < E) sel2 = router_choice(load_l(e2), active_bias ? __ldg(active_bias + e2) : 0.0f, sc2);

    __shared__ float   s_wv[2][4];
    __shared__ int32_t s_we[2][4];
    __shared__ float   s_wsc[2][4];
    __shared__ int32_t s_win_ids[8];
    __shared__ float   s_win_wts[8];

    for (int k = 0; k < topk; ++k) {
        const int buf = k & 1;
        float   bv  = sel0;
        int32_t be  = e0;
        float   bsc = sc0;
        if (sel1 > bv || (sel1 == bv && e1 < be)) { bv = sel1; be = e1; bsc = sc1; }
        if (sel2 > bv || (sel2 == bv && e2 < be)) { bv = sel2; be = e2; bsc = sc2; }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov  = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oe  = __shfl_xor_sync(0xffffffffu, be, off);
            const float   osc = __shfl_xor_sync(0xffffffffu, bsc, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bsc = osc; }
        }
        if (lane == 0) {
            s_wv[buf][warp]  = bv;
            s_we[buf][warp]  = be;
            s_wsc[buf][warp] = bsc;
        }
        __syncthreads();

        // All 128 threads independently reduce 4 warp winners in registers -> ZERO 2nd barrier (double-buffered s_wv)!
        float   gv  = s_wv[buf][0];
        int32_t ge  = s_we[buf][0];
        float   gsc = s_wsc[buf][0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float   wv  = s_wv[buf][w];
            const int32_t we  = s_we[buf][w];
            const float   wsc = s_wsc[buf][w];
            if (wv > gv || (wv == gv && we < ge)) { gv = wv; ge = we; gsc = wsc; }
        }
        if (e0 == ge) sel0 = -CUDART_INF_F;
        if (e1 == ge) sel1 = -CUDART_INF_F;
        if (e2 == ge) sel2 = -CUDART_INF_F;
        if (tid == 0) {
            s_win_ids[k] = isfinite(gv) ? ge : E;
            s_win_wts[k] = gsc;
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (s_win_ids[j] < s_win_ids[i]) {
                    int32_t ti = s_win_ids[i]; s_win_ids[i] = s_win_ids[j]; s_win_ids[j] = ti;
                    float tw = s_win_wts[i]; s_win_wts[i] = s_win_wts[j]; s_win_wts[j] = tw;
                }
            }
        }
        // Missing winners sort last. Keep topk distinct, in-range slots with no contribution.
        const bool complete = s_win_ids[topk - 1] < E && isfinite(wsum);
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[static_cast<size_t>(m) * topk + k] = complete ? s_win_ids[k] : k;
            out_wts[static_cast<size_t>(m) * topk + k] = complete ? s_win_wts[k] * inv : 0.0f;
        }
    }
}

// Fast 1-warp-per-token ZERO-SMEM ZERO-BARRIER exact 1214 router top-k selection from FP32 logits [M, E]
// 8 tokens/CTA (256 threads), 12 experts/lane in registers (E <= 384), 0-ULP ascending tie-break & exact wsum!
__global__ void __launch_bounds__(256, 4) k_moe_router_topk_from_logits(
    const float* __restrict__ logits,             // [M, E]
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale,
    const float* __restrict__ bias_first = nullptr, const int32_t* __restrict__ row_pos = nullptr
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m >= M) return;

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : (first_token_row(bias_first, row_pos, m) ? bias_first : bias);
    const float* lrow = logits + static_cast<size_t>(m) * E;

    constexpr int kPerLane = 12; // 12 * 32 = 384 == E!
    float r_sc[kPerLane];
    float r_sel[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + j * 32;
        if (e < E) {
            r_sel[j] = router_choice(__ldg(lrow + e), active_bias ? __ldg(active_bias + e) : 0.0f, r_sc[j]);
        } else {
            r_sc[j]  = 0.0f;
            r_sel[j] = -CUDART_INF_F;
        }
    }

    int32_t win_ids[8];
    float   win_wts[8];
    for (int k = 0; k < topk; ++k) {
        float best_v = -CUDART_INF_F;
        int32_t best_e = 1000000;
        float best_sc = 0.0f;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const int e = lane + j * 32;
            const float v = r_sel[j];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v  = v;
                best_e  = e;
                best_sc = r_sc[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v  = ov;
                best_e  = oe;
                best_sc = osc;
            }
        }
        win_ids[k] = isfinite(best_v) ? best_e : E;
        win_wts[k] = best_sc;
        if ((best_e & 31) == lane) {
            const int jw = best_e >> 5;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                if (j == jw) r_sel[j] = -CUDART_INF_F;
            }
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (win_ids[j] < win_ids[i]) {
                    int32_t ti = win_ids[i]; win_ids[i] = win_ids[j]; win_ids[j] = ti;
                    float tw = win_wts[i]; win_wts[i] = win_wts[j]; win_wts[j] = tw;
                }
            }
        }
        // Missing winners sort last. Keep topk distinct, in-range slots with no contribution.
        const bool complete = win_ids[topk - 1] < E && isfinite(wsum);
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = complete ? win_ids[k] : k;
            out_wts[m * topk + k] = complete ? win_wts[k] * inv : 0.0f;
        }
    }
}

// Low-latency 256-thread cooperative Top-K per token (for M <= 8: 8 warps parallelize E=384 -> ~3x faster M=1!)
// Mathematically 0-ULP identical to k_moe_router_topk_from_logits (exact same tie-break & wsum order!)
__global__ void __launch_bounds__(256, 4) k_moe_router_topk_coop(
    const float* __restrict__ logits,             // [M, E]
    const float* __restrict__ gate_bias,          // [E]
    const float* __restrict__ gate_bias_vl,       // optional [E]
    const uint8_t* __restrict__ row_image_mask,   // optional [M]
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale,
    const float* __restrict__ bias_first = nullptr, const int32_t* __restrict__ row_pos = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_vl = (row_image_mask != nullptr && gate_bias_vl != nullptr && row_image_mask[m] != 0);
    const float* active_bias = is_vl ? gate_bias_vl : (first_token_row(bias_first, row_pos, m) ? bias_first : gate_bias);
    const float* lrow = logits + static_cast<size_t>(m) * E;

    __shared__ float   s_sc[384];
    __shared__ float   s_sel[384];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_we[8];
    __shared__ float   s_wsc[8];
    __shared__ int32_t s_win_ids[8];
    __shared__ float   s_win_wts[8];

    for (int e = tid; e < E; e += 256) {
        s_sel[e] = router_choice(__ldg(lrow + e), active_bias ? __ldg(active_bias + e) : 0.0f, s_sc[e]);
    }
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float best_v = -CUDART_INF_F;
        int32_t best_e = 1000000;
        float best_sc = 0.0f;
        for (int e = tid; e < E; e += 256) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v  = v;
                best_e  = e;
                best_sc = s_sc[e];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov; best_e = oe; best_sc = osc;
            }
        }
        if (lane == 0) {
            s_wv[warp] = best_v;
            s_we[warp] = best_e;
            s_wsc[warp] = best_sc;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -CUDART_INF_F, gsc = 0.0f;
            int32_t ge = 1000000;
            for (int w = 0; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
                    gv = s_wv[w]; ge = s_we[w]; gsc = s_wsc[w];
                }
            }
            s_win_ids[k] = isfinite(gv) ? ge : E;
            s_win_wts[k] = gsc;
            if (ge >= 0 && ge < E) s_sel[ge] = -CUDART_INF_F;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (s_win_ids[j] < s_win_ids[i]) {
                    int32_t ti = s_win_ids[i]; s_win_ids[i] = s_win_ids[j]; s_win_ids[j] = ti;
                    float tw = s_win_wts[i]; s_win_wts[i] = s_win_wts[j]; s_win_wts[j] = tw;
                }
            }
        }
        // Missing winners sort last. Keep topk distinct, in-range slots with no contribution.
        const bool complete = s_win_ids[topk - 1] < E && isfinite(wsum);
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = complete ? s_win_ids[k] : k;
            out_wts[m * topk + k] = complete ? s_win_wts[k] * inv : 0.0f;
        }
    }
}

// Per-device thread-safe router scratch (fixes multi-GPU single-process device race!)
struct RouterScratch {
    float*    d_logits = nullptr;
    uint32_t* d_done_cnt = nullptr;
    size_t cap = 0;
    std::mutex mu;
    void ensure(size_t elems) {
        if (elems <= cap && d_done_cnt != nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (elems <= cap && d_done_cnt != nullptr) return;
        if (!d_done_cnt) {
            CUDA_CHECK(cudaMalloc(&d_done_cnt, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_done_cnt, 0, sizeof(uint32_t)));
        }
        if (elems > cap) {
            if (d_logits) cudaFree(d_logits);
            size_t new_cap = std::max<size_t>(elems, 32768ULL * 384ULL);
            CUDA_CHECK(cudaMalloc(&d_logits, new_cap * sizeof(float)));
            cap = new_cap;
        }
    }
};
static RouterScratch g_router_scratch[16];
static RouterScratch& ensure_router_scratch(size_t elems) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    g_router_scratch[dev].ensure(elems);
    return g_router_scratch[dev];
}

// ============================================================================
// 2. Wave 2A: Zero-SMEM Register-Buffered Factored-Bias Prep & 16-Slot Grouper
// ============================================================================

// Shared-su H128 rotation + factored (inv_sd0, inv_sd1) pre-scale + exact trellis mean bias `out_bias`!
// Zero 20 KiB s_rot SMEM (all 5 H128 blocks stay in registers!), vectorized uint2 writes!
// Removes ALL 4 __hfma2 from the JANGT inner TC loop (exact algebraic identity!).
__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    float* __restrict__ out_bias,                 // [out_rows]
    float mu0, float mu1, float inv_sd0, float inv_sd1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 4, 5, 9, 18, or 40 (<= 40 -> max 5 iters/warp!)

    __shared__ int32_t s_oc[16];
    __shared__ float s_meta[24];

    if (n_out > 0 && tid < 16) {
        s_oc[tid] = (ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    if (n_out > 0) __syncthreads();

    const float c0 = -mu0 * inv_sd0;
    const float c1 = -mu1 * inv_sd1;
    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;

    float r0[5], r1[5], r2[5], r3[5];
    float local_max = 1e-6f;
    float local_bias = 0.0f;

#pragma unroll
    for (int il = 0; il < 5; ++il) {
        const int blk = warp + il * 8;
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
            local_bias += c0 * (v0 + v2) + c1 * (v1 + v3);
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_meta[warp] = local_max;
        s_meta[8 + warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_meta[lane] : 1e-6f);
        const float gb = warp_sum((lane < 8) ? s_meta[8 + lane] : 0.0f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_meta[16] = 1.0f / sc;
            out_sc[row] = sc;
            out_bias[row] = gb;
        }
    }
    __syncthreads();

    const float inv_sc = s_meta[16];
    uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(row) * (K >> 1));
#pragma unroll
    for (int il = 0; il < 5; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk128) {
            const __half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            const __half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                 *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

// Zero-SMEM Register-Buffered H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K in {512,640,1152,2304})
__global__ void __launch_bounds__(256, 6) k_jangh_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;                   // 16, 20, 36, or 72 (<= 72 -> max 9 iters/warp!)

    __shared__ float s_wmax[10];
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    float r[9];
    float local_max = 1e-6f;

#pragma unroll
    for (int il = 0; il < 9; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const int idx = (blk << 5) + lane;
            const float v = warp_fwht32(__bfloat162float(xr[idx]));
            r[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_wmax[lane] : 1e-6f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_wmax[8] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = s_wmax[8];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
#pragma unroll
    for (int il = 0; il < 9; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const float v0 = r[il] * inv_sc;
            const float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
}

// Zero-sync O(routes) 256-thread parallel expert grouper for M = 1..kMaxVerifyRows (routes <= 288, E <= 384)
// Wave 2A-Final: Splits active experts into:
//   - d_num_grps[0] -> (grp_exp, grp_cnt, grp_slots[g*16..]) for cnt in [2..16] (or cnt>=1 when !split_single)
//   - d_num_grps[1] -> (grp1_exp, grp1_slot) for cnt == 1 fast path (0 dead CTAs, 20+ warps/SM!)
__global__ void __launch_bounds__(256, 1) k_group_decode_experts(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * 16]
    int32_t* __restrict__ grp1_exp,               // [routes]
    int32_t* __restrict__ grp1_slot,              // [routes]
    int32_t* __restrict__ d_num_grps,             // [2]
    int routes,
    bool split_single
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_cur[384];
    __shared__ int32_t s_gbase[384];
    __shared__ int32_t s_g1base[384];
    __shared__ int32_t s_chunk_tot[12];
    __shared__ int32_t s_chunk_off[12];
    __shared__ int32_t s_c1_tot[12];
    __shared__ int32_t s_c1_off[12];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < 384; e += 256) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 12 chunks of 32 experts -> dual warp-level exclusive prefix sum for multi-hit groups & single-hit experts
    for (int ch = warp; ch < 12; ch += 8) {
        const int e = ch * 32 + lane;
        const int c = s_cnt[e];
        const int is1 = (split_single && c == 1) ? 1 : 0;
        const int ng  = (c > 0 && !is1) ? ((c + 15) >> 4) : 0;
        int incl = ng, incl1 = is1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n  = __shfl_up_sync(0xffffffffu, incl, off);
            const int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        s_gbase[e]  = incl - ng;
        s_g1base[e] = incl1 - is1;
        if (lane == 31) {
            s_chunk_tot[ch] = incl;
            s_c1_tot[ch]    = incl1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int v  = (lane < 12) ? s_chunk_tot[lane] : 0;
        const int v1 = (lane < 12) ? s_c1_tot[lane] : 0;
        int incl = v, incl1 = v1;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n  = __shfl_up_sync(0xffffffffu, incl, off);
            const int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        if (lane < 12) {
            s_chunk_off[lane] = incl - v;
            s_c1_off[lane]    = incl1 - v1;
        }
        if (lane == 11) {
            d_num_grps[0] = incl;
            d_num_grps[1] = incl1;
        }
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
        const int cnt = s_cnt[e];
        if (cnt > 0) {
            if (split_single && cnt == 1) {
                const int g1 = s_g1base[e] + s_c1_off[e >> 5];
                s_g1base[e] = g1;
                grp1_exp[g1] = e;
            } else {
                const int gb = s_gbase[e] + s_chunk_off[e >> 5];
                s_gbase[e] = gb;
                const int ng = (cnt + 15) >> 4;
                for (int k = 0; k < ng; ++k) {
                    grp_exp[gb + k] = e;
                    grp_cnt[gb + k] = min(16, cnt - k * 16);
                }
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            if (split_single && s_cnt[e] == 1) {
                grp1_slot[s_g1base[e]] = r;
            } else {
                const int pos = atomicAdd(&s_cur[e], 1);
                const int g   = s_gbase[e] + (pos >> 4);
                grp_slots[g * 16 + (pos & 15)] = r;
            }
        }
    }
}

// Coalesced 128-bit uint4 PCIe Gen5 -> GDDR7 active-expert gather for is_host_mapped projections!
// Copies ONLY the `min(n_grp, stage_cap)` active experts into compact GDDR7 staging at 50+ GB/s!
__global__ void __launch_bounds__(256, 4) k_gather_host_experts_u4(
    const uint32_t* __restrict__ src_packed,      // [E, exp_words] (in pinned HostMapped RAM)
    uint32_t* __restrict__ dst_stage,             // [stage_cap, exp_words] (in GDDR7)
    const int32_t* __restrict__ grp_exp,          // [96]
    const int32_t* __restrict__ d_num_grps,       // [1]
    size_t exp_words,
    int stage_cap
) {
    const int n_grp = min(d_num_grps[0], stage_cap);
    if (n_grp <= 0) return;
    const size_t exp_u4 = exp_words >> 2;
    const size_t tot_u4 = static_cast<size_t>(n_grp) * exp_u4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const int grp = static_cast<int>(idx / exp_u4);
        const size_t off = idx - static_cast<size_t>(grp) * exp_u4;
        const int e = grp_exp[grp];
        const uint4* sp = reinterpret_cast<const uint4*>(src_packed + static_cast<size_t>(e) * exp_words);
        uint4* dp       = reinterpret_cast<uint4*>(dst_stage + static_cast<size_t>(grp) * exp_words);
        dp[off] = sp[off];
    }
}


// Compile-time exact IEEE-754 RNE FP16 centroids for JANGH (BITS = 2, 3, 4) — ZERO FP64 ops on GPU!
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


// ============================================================================
// 5B. WAVE 2A: UNIFIED BLACKWELL NATIVE FP16 TENSOR CORE (mma.m16n8k16.f16)
//     MoE DECODE & VERIFY MEGAKERNELS (M = 1..48, cnt = 1..16)
//   - Factored trellis mean bias (ZERO __hfma2 in inner JANGT loop!)
//   - Single unified Tensor Core math path for M=1 (UseDirectTopk=true) AND
//     M=2..48 (UseDirectTopk=false) -> 100.000% 0-ULP M=1 == M=6 == M=16 == M=48!
//   - 2-stage cp.async + ldmatrix.x4 swizzled sA[2][16][64] + L1::no_allocate weights
//   - Persistent strided tile scheduling -> 0 dead CTAs & balanced SM occupancy!
// ============================================================================

// Wave 2A-Final: Hybrid Blackwell MoE Decode & Verify Engine (M = 1..48):
//   1. Single-hit experts (cnt == 1, both M==1 & grp1 in M=2..48):
//        - Gate+Up: k_jangt_pair_swiglu_gemv1 (factored bias -> 0 __hfma2, FP32 FMA, 4x-MLP, 20+ warps/SM, 0 spills!)
//        - Down:    k_jangt_down_tc / k_jangh_down_tc<SingleHitMode> (ZERO sA, ZERO kt barriers, 4x-MLP uint4 burst!)
//   2. Multi-hit experts (cnt in [2..16]):
//        - Gate+Up: k_jangt_pair_swiglu_tc (BN=16, 2 warps/CTA, 5 CTAs/SM, 2-stage cp.async, mma.m16n8k16.f16!)
//        - Down:    k_jangt_down_tc / k_jangh_down_tc<GroupedMode> (BN=32, 4 warps/CTA, 4x-MLP uint4 burst, mma.m16n8k16.f16!)
//
// Mode enum for down_tc: 0 = Grouped (cnt 2..16 or host-mapped), 1 = DirectM1 (topk_ids), 2 = Grp1 (d_grp1_exp/slot)!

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
    const int n_kt  = K >> 7;                      // K=5120 -> 40 kt-tiles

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
    const uint32_t* __restrict__ g_stage,
    int g_stage_cap,
    const uint32_t* __restrict__ u_stage,
    int u_stage_cap,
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
    const int u16     = lane & 15;
    const int r_lo    = lane >> 4;
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int W2   = W >> 1;
    const int kh2  = K >> 1;
    const int n_kt = K >> 7;                       // 40 for K=5120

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

        const uint32_t* gp_raw = (grp < g_stage_cap) ? (g_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                                                     : (g_packed + (eo + row0_w) * W);
        const uint32_t* up_raw = (grp < u_stage_cap) ? (u_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                                                     : (u_packed + (eo + row0_w) * W);
        const bool aligned_u4 = ((W & 1) == 0) &&
                                ((reinterpret_cast<uintptr_t>(gp_raw) & 15u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(up_raw) & 15u) == 0u);
        const int  row_shift  = aligned_u4 ? (((W & 3) == 2) ? 2 : 0) : 0;
        const int  W4_lim     = (W + row_shift + 3) >> 2;
        const int  r_off      = (g & 1) ? row_shift : 0;

        union { uint4 u4[2]; uint2 u2[4]; } nxt_g, nxt_u;
        if (aligned_u4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = r_grp + i * 4;
                const size_t off_w = static_cast<size_t>(r) * W - ((r & 1) ? row_shift : 0);
                const uint4* rpg4 = reinterpret_cast<const uint4*>(gp_raw + off_w);
                const uint4* rpu4 = reinterpret_cast<const uint4*>(up_raw + off_w);
                const uint4 g0 = ld_stream_u4(rpg4 + 0 + u8);
                const uint4 g1 = ld_stream_u4(rpg4 + 8 + u8);
                nxt_g.u4[i]    = (16 + u8 < W4_lim) ? ld_stream_u4(rpg4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 u0 = ld_stream_u4(rpu4 + 0 + u8);
                const uint4 u1 = ld_stream_u4(rpu4 + 8 + u8);
                nxt_u.u4[i]    = (16 + u8 < W4_lim) ? ld_stream_u4(rpu4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_wg[warp][r][ 0 + u8 * 4]) = g0;
                *reinterpret_cast<uint4*>(&s_wg[warp][r][32 + u8 * 4]) = g1;
                *reinterpret_cast<uint4*>(&s_wu[warp][r][ 0 + u8 * 4]) = u0;
                *reinterpret_cast<uint4*>(&s_wu[warp][r][32 + u8 * 4]) = u1;
            }
        } else {
            const uint2* gp_base2 = reinterpret_cast<const uint2*>(gp_raw);
            const uint2* up_base2 = reinterpret_cast<const uint2*>(up_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r_lo + i * 2;
                const uint2* rpg = gp_base2 + static_cast<size_t>(r) * W2;
                const uint2* rpu = up_base2 + static_cast<size_t>(r) * W2;
                const uint2 g0 = ld_stream_u2(rpg + u16);
                const uint2 g1 = ld_stream_u2(rpg + 16 + u16);
                nxt_g.u2[i]    = ld_stream_u2(rpg + 32 + u16);
                const uint2 u0 = ld_stream_u2(rpu + u16);
                const uint2 u1 = ld_stream_u2(rpu + 16 + u16);
                nxt_u.u2[i]    = ld_stream_u2(rpu + 32 + u16);
                *reinterpret_cast<uint2*>(&s_wg[warp][r][u16 * 2])      = g0;
                *reinterpret_cast<uint2*>(&s_wg[warp][r][32 + u16 * 2]) = g1;
                *reinterpret_cast<uint2*>(&s_wu[warp][r][u16 * 2])      = u0;
                *reinterpret_cast<uint2*>(&s_wu[warp][r][32 + u16 * 2]) = u1;
            }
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
                if (aligned_u4) {
                    const int pf_u4 = (h + 1) * 8 + u8;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int r = r_grp + i * 4;
                        const size_t off_w = static_cast<size_t>(r) * W - ((r & 1) ? row_shift : 0);
                        *reinterpret_cast<uint4*>(&s_wg[warp][r][dst_off + u8 * 4]) = nxt_g.u4[i];
                        *reinterpret_cast<uint4*>(&s_wu[warp][r][dst_off + u8 * 4]) = nxt_u.u4[i];
                        nxt_g.u4[i] = (pf_u4 < W4_lim) ? ld_stream_u4(reinterpret_cast<const uint4*>(gp_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                        nxt_u.u4[i] = (pf_u4 < W4_lim) ? ld_stream_u4(reinterpret_cast<const uint4*>(up_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    const uint2* gp_base2 = reinterpret_cast<const uint2*>(gp_raw);
                    const uint2* up_base2 = reinterpret_cast<const uint2*>(up_raw);
                    const int pf_u2 = (h + 1) * 16 + u16;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int r = r_lo + i * 2;
                        *reinterpret_cast<uint2*>(&s_wg[warp][r][dst_off + u16 * 2]) = nxt_g.u2[i];
                        *reinterpret_cast<uint2*>(&s_wu[warp][r][dst_off + u16 * 2]) = nxt_u.u2[i];
                        nxt_g.u2[i] = (pf_u2 < W2) ? ld_stream_u2(gp_base2 + static_cast<size_t>(r) * W2 + pf_u2) : make_uint2(0u, 0u);
                        nxt_u.u2[i] = (pf_u2 < W2) ? ld_stream_u2(up_base2 + static_cast<size_t>(r) * W2 + pf_u2) : make_uint2(0u, 0u);
                    }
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
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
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
            (!IsSingle && grp < d_stage_cap)
                ? (d_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                : (d_packed + (eo + row0_w) * W));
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
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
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
            (!IsSingle && grp < d_stage_cap)
                ? (d_stage + (static_cast<size_t>(grp) * N + row0_w) * row_words)
                : (tq2_packed + (eo + row0_w) * row_words));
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
    int M, int H, int topk, bool add_to_y
) {
    const int m = blockIdx.y;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d = d8 << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (add_to_y) {
        const uint4 yv = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d);
        a0 = __uint_as_float(yv.x << 16); a1 = __uint_as_float(yv.x & 0xffff0000u);
        a2 = __uint_as_float(yv.y << 16); a3 = __uint_as_float(yv.y & 0xffff0000u);
        a4 = __uint_as_float(yv.z << 16); a5 = __uint_as_float(yv.z & 0xffff0000u);
        a6 = __uint_as_float(yv.w << 16); a7 = __uint_as_float(yv.w & 0xffff0000u);
    }
    for (int k = 0; k < topk; ++k) {
        const float w = topk_wts[m * topk + k];
        if (w == 0.0f) continue;                  // left out: its slot holds an older step's numbers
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

__device__ __forceinline__ void st_cs_u2_moe(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ void st_cs_u4_moe(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_wt_u4_moe(void* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Wave 2K: Keep 1-byte Down scale writes L2-cached so L2 write-combines all 40 tiles/row into 5 clean 32B sectors
// instead of 160 separate st.global.cs.u8 write-evictions (eliminates 32x write amplification on out_dn_sc!).
__device__ __forceinline__ void st_cs_u8_moe(uint8_t* p, uint8_t v) {
    *p = v;
}

__device__ __forceinline__ uint32_t cvt_f32x2_e4m3x2_moe(float lo, float hi) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ float2 fp8x2_to_f32x2_moe(uint16_t raw16) {
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
}

// Wave 2B/2H: 2x-Less-DRAM MXFP8-Compressed MoE Combine (hardware cvt.rn.f16x2.e4m3x2 + 1 scale load / 4 lanes!)
__global__ void __launch_bounds__(256, 4) k_moe_combine_mxfp8(
    const uint8_t* __restrict__ slot_fp8,         // [routes, H] FP8 E4M3
    const uint8_t* __restrict__ slot_sc,          // [routes, H/32] UE8M0
    const int32_t* __restrict__ inv_sorted_pos,   // optional [M * topk]
    const float* __restrict__ topk_wts,           // [M, topk]
    __nv_bfloat16* __restrict__ y_out,            // [M, H]
    int M, int H, int topk, bool add_to_y
) {
    const int m = blockIdx.y;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d   = d8 << 3;
    const int blk = d >> 5;
    const int H_blk = H >> 5;
    const int lane4 = threadIdx.x & 3;
    const int grp_l0 = (threadIdx.x & 31) & ~3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (add_to_y) {
        const uint4 yv = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d);
        a0 = __uint_as_float(yv.x << 16); a1 = __uint_as_float(yv.x & 0xffff0000u);
        a2 = __uint_as_float(yv.y << 16); a3 = __uint_as_float(yv.y & 0xffff0000u);
        a4 = __uint_as_float(yv.z << 16); a5 = __uint_as_float(yv.z & 0xffff0000u);
        a6 = __uint_as_float(yv.w << 16); a7 = __uint_as_float(yv.w & 0xffff0000u);
    }
    for (int k = 0; k < topk; ++k) {
        const float w = topk_wts[m * topk + k];
        if (w == 0.0f) continue;
        const int r  = m * topk + k;
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const float sc_f = (lane4 == 0) ? ue8m0_to_f32_moe(__ldg(slot_sc + static_cast<size_t>(sp) * H_blk + blk)) : 0.0f;
        const float w_eff = w * __shfl_sync(0xffffffffu, sc_f, grp_l0);
        const uint2 sv = ld_stream_u2(reinterpret_cast<const uint2*>(slot_fp8 + static_cast<size_t>(sp) * H + d));
        const float2 p0 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(sv.x & 0xFFFFu));
        const float2 p1 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(sv.x >> 16));
        const float2 p2 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(sv.y & 0xFFFFu));
        const float2 p3 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(sv.y >> 16));
        a0 = fmaf(w_eff, p0.x, a0); a1 = fmaf(w_eff, p0.y, a1);
        a2 = fmaf(w_eff, p1.x, a2); a3 = fmaf(w_eff, p1.y, a3);
        a4 = fmaf(w_eff, p2.x, a4); a5 = fmaf(w_eff, p2.y, a5);
        a6 = fmaf(w_eff, p3.x, a6); a7 = fmaf(w_eff, p3.y, a7);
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

// Wave 2K: Zero-Waste 320-Thread (16-Byte ld_stream_u4) MXFP8 MoE Combine + Fused Direct NIC RS2/RS4 MXFP8 Staging!
//   - Grid: dim3(H / 5120, M, 1), Block: 320 threads (10 warps x 512 elems = 5120 elems/CTA -> 0% wasted threads!)
//   - rs_world == 0: streaming st.global.cs.v4.u32 BF16 write to y_out
//   - rs_world == 2 or 4 (add_to_y == false): writes own rank shard to y_out (BF16) and directly stages peer shards
//     as 100% 0-ULP bit-identical MXFP8 via st.global.wt.v4.u32 into NIC send_cw/send_ccw (DELETES k_stage_rs4!)
__global__ void __launch_bounds__(320, 4) k_moe_combine_mxfp8_rs(
    const uint8_t* __restrict__ slot_fp8,         // [routes, H] FP8 E4M3
    const uint8_t* __restrict__ slot_sc,          // [routes, H/32] UE8M0
    const int32_t* __restrict__ inv_sorted_pos,   // optional [M * topk]
    const float* __restrict__ topk_wts,           // [M, topk]
    __nv_bfloat16* __restrict__ y_out,            // [M, H]
    int M, int H, int topk, bool add_to_y,
    int rs_world, int rs_rank,
    uint8_t* __restrict__ send_cw,
    uint8_t* __restrict__ send_ccw,
    size_t cur_e, size_t s_pack, size_t s0_bytes
) {
    const int m = blockIdx.y;
    const int d = (blockIdx.x * 320 + threadIdx.x) * 16;
    if (m >= M || d >= H) return;
    const int lane  = threadIdx.x & 31;
    const int blk   = d >> 5;
    const int H_blk = H >> 5;
    float a[16];
    if (add_to_y) {
        const uint4 y0 = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d + 0);
        const uint4 y1 = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d + 8);
        a[ 0] = __uint_as_float(y0.x << 16); a[ 1] = __uint_as_float(y0.x & 0xffff0000u);
        a[ 2] = __uint_as_float(y0.y << 16); a[ 3] = __uint_as_float(y0.y & 0xffff0000u);
        a[ 4] = __uint_as_float(y0.z << 16); a[ 5] = __uint_as_float(y0.z & 0xffff0000u);
        a[ 6] = __uint_as_float(y0.w << 16); a[ 7] = __uint_as_float(y0.w & 0xffff0000u);
        a[ 8] = __uint_as_float(y1.x << 16); a[ 9] = __uint_as_float(y1.x & 0xffff0000u);
        a[10] = __uint_as_float(y1.y << 16); a[11] = __uint_as_float(y1.y & 0xffff0000u);
        a[12] = __uint_as_float(y1.z << 16); a[13] = __uint_as_float(y1.z & 0xffff0000u);
        a[14] = __uint_as_float(y1.w << 16); a[15] = __uint_as_float(y1.w & 0xffff0000u);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) a[i] = 0.0f;
    }
    for (int k = 0; k < topk; ++k) {
        const float w = topk_wts[m * topk + k];
        if (w == 0.0f) continue;
        const int r  = m * topk + k;
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const float sc_f = ((lane & 1) == 0) ? ue8m0_to_f32_moe(__ldg(slot_sc + static_cast<size_t>(sp) * H_blk + blk)) : 0.0f;
        const float w_eff = w * __shfl_sync(0xffffffffu, sc_f, lane & ~1);
        const uint4 sv = ld_stream_u4(reinterpret_cast<const uint4*>(slot_fp8 + static_cast<size_t>(sp) * H + d));
        const uint32_t words[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 p0 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(words[q] & 0xFFFFu));
            const float2 p1 = fp8x2_to_f32x2_moe(static_cast<uint16_t>(words[q] >> 16));
            a[q * 4 + 0] = fmaf(w_eff, p0.x, a[q * 4 + 0]);
            a[q * 4 + 1] = fmaf(w_eff, p0.y, a[q * 4 + 1]);
            a[q * 4 + 2] = fmaf(w_eff, p1.x, a[q * 4 + 2]);
            a[q * 4 + 3] = fmaf(w_eff, p1.y, a[q * 4 + 3]);
        }
    }
    auto pack_bf = [](float x, float y) -> uint32_t {
        const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&b);
    };
    const uint4 out0 = make_uint4(pack_bf(a[ 0], a[ 1]), pack_bf(a[ 2], a[ 3]),
                                  pack_bf(a[ 4], a[ 5]), pack_bf(a[ 6], a[ 7]));
    const uint4 out1 = make_uint4(pack_bf(a[ 8], a[ 9]), pack_bf(a[10], a[11]),
                                  pack_bf(a[12], a[13]), pack_bf(a[14], a[15]));
    if (rs_world == 0) {
        st_cs_u4_moe(y_out + static_cast<size_t>(m) * H + d + 0, out0);
        st_cs_u4_moe(y_out + static_cast<size_t>(m) * H + d + 8, out1);
        return;
    }
    const int M_loc = static_cast<int>(cur_e / static_cast<size_t>(H));
    const int shard = m / M_loc;
    if (shard == rs_rank) {
        st_cs_u4_moe(y_out + static_cast<size_t>(m) * H + d + 0, out0);
        st_cs_u4_moe(y_out + static_cast<size_t>(m) * H + d + 8, out1);
        return;
    }
    // Peer shard: exact 0-ULP BF16 -> MXFP8 direct NIC staging (bit-identical to k_stage_rs4/one_bf16_to_mxfp8!)
    const uint32_t bfw[8] = {out0.x, out0.y, out0.z, out0.w, out1.x, out1.y, out1.z, out1.w};
    float f[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i * 2 + 0] = __uint_as_float(bfw[i] << 16);
        f[i * 2 + 1] = __uint_as_float(bfw[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(f[i * 2 + 0]), fabsf(f[i * 2 + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv     = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint4 q4 = make_uint4(
        cvt_f32x2_e4m3x2_moe(f[ 0] * inv, f[ 1] * inv) | (cvt_f32x2_e4m3x2_moe(f[ 2] * inv, f[ 3] * inv) << 16),
        cvt_f32x2_e4m3x2_moe(f[ 4] * inv, f[ 5] * inv) | (cvt_f32x2_e4m3x2_moe(f[ 6] * inv, f[ 7] * inv) << 16),
        cvt_f32x2_e4m3x2_moe(f[ 8] * inv, f[ 9] * inv) | (cvt_f32x2_e4m3x2_moe(f[10] * inv, f[11] * inv) << 16),
        cvt_f32x2_e4m3x2_moe(f[12] * inv, f[13] * inv) | (cvt_f32x2_e4m3x2_moe(f[14] * inv, f[15] * inv) << 16));
    const uint32_t s_lo = static_cast<uint32_t>(sc_u8);
    const uint32_t s1   = __shfl_down_sync(0xffffffffu, s_lo, 2);
    const uint32_t s2   = __shfl_down_sync(0xffffffffu, s_lo, 4);
    const uint32_t s3   = __shfl_down_sync(0xffffffffu, s_lo, 6);
    const uint32_t w    = s_lo | (s1 << 8) | (s2 << 16) | (s3 << 24);
    const uint32_t w0   = __shfl_sync(0xffffffffu, w, 0);
    const uint32_t w1   = __shfl_sync(0xffffffffu, w, 8);
    const uint32_t w2   = __shfl_sync(0xffffffffu, w, 16);
    const uint32_t w3   = __shfl_sync(0xffffffffu, w, 24);
    const uint4 sw      = make_uint4(w0, w1, w2, w3);

    const int ml = m - shard * M_loc;
    const size_t data_off = static_cast<size_t>(ml) * H + d;
    const size_t warp_blk = (static_cast<size_t>(ml) * H + static_cast<size_t>(blockIdx.x * 320 + (threadIdx.x & ~31)) * 16ULL) >> 5;
    if (rs_world == 2) {
        st_wt_u4_moe(send_cw + data_off, q4);
        if (lane == 0) st_wt_u4_moe(send_cw + cur_e + warp_blk, sw);
    } else {
        const int cw_r  = (rs_rank + 1) & 3;
        const int ccw_r = (rs_rank + 3) & 3;
        if (shard == cw_r) {
            st_wt_u4_moe(send_cw + data_off, q4);
            if (lane == 0) st_wt_u4_moe(send_cw + cur_e + warp_blk, sw);
        } else if (shard == ccw_r) {
            st_wt_u4_moe(send_ccw + data_off, q4);
            if (lane == 0) st_wt_u4_moe(send_ccw + cur_e + warp_blk, sw);
        } else {
            if (data_off < s0_bytes) {
                st_wt_u4_moe(send_cw  + s_pack + data_off, q4);
            } else {
                st_wt_u4_moe(send_ccw + s_pack + (data_off - s0_bytes), q4);
            }
            if (lane == 0) st_wt_u4_moe(send_ccw + s_pack + (cur_e + warp_blk - s0_bytes), sw);
        }
    }
}

static inline bool pf_down_fp8_active() noexcept {
    static int mode = []() {
        const char* e = std::getenv("DS41J_PF_DOWN_FP8");
        if (e && *e) return std::atoi(e);
        return (current_device_sm_count() <= 64) ? 1 : 0;
    }();
    return mode != 0;
}

// ============================================================================
// 7. BLACKWELL sm_121a FP8 TENSOR CORE PREFILL (M > 16)
//    - Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32!
//    - Sorts routes by expert ID (zero host sync!) -> builds (e, start, cnt, n_blk) tiles
//    - Decodes JANGT trellis -> e4m3x2 in 1 instruction (`cvt.rn.satfinite.e4m3x2.f16x2`)
//    - Decodes JANGH codes -> e4m3x4 in 1 instruction (`prmt.b32`)!
// ============================================================================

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

    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff0[385];
    __shared__ int32_t s_toff1[385];
    __shared__ int32_t s_toff2[385];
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

    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff0[385];
    __shared__ int32_t s_toff1[385];
    __shared__ int32_t s_toff2[385];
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

// Prefill activation H128 -> FP8 E4M3 + per-row scale (1 CTA per row, general K <= 5120)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8(
    const __nv_bfloat16* __restrict__ x,          // [src_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes]
    const int32_t* __restrict__ sorted_slots,     // optional [routes] (if per_sorted_route)
    uint8_t* __restrict__ out_fp8,                // [out_rows, K]
    float* __restrict__ out_sc,                   // [out_rows]
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route, bool x_is_sorted_in
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk128 = K >> 7;

    const int sl = per_sorted_route ? sorted_slots[row] : row;
    const int e = (per_sorted_route && topk_ids) ? topk_ids[sl] : 0;

    __shared__ alignas(16) float s_rot[kHiddenSize];
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];
    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    __syncthreads();

    const int src_row = x_is_sorted_in ? row : ((x_row_div > 1) ? (sl / x_row_div) : sl);
    const __nv_bfloat16* xr = x + static_cast<size_t>(src_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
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
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
    }
}

// Pack C5/C6: 1-Warp-Per-Route Zero-SMEM Register-Only H128 -> FP8 for Down Prefill (K <= 1152!)
// 8 routes/CTA, 100% coalesced contiguous d_mid_raw reads, ZERO __syncthreads(), ~15x faster than 20KB-SMEM CTA!
template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8_fast(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes, int n_out
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= routes) return;

    const int n_blk128 = K >> 7; // 4 (K=512), 5 (K=640), or 9 (K=1152)
    const int e = (cs || (n_out > 0 && ocol)) ? topk_ids[sorted_slots[row]] : 0;
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    const float* csr = cs ? (cs + static_cast<size_t>(e) * K) : nullptr;

    int32_t oc_reg[8];
    if (n_out > 0 && ocol) {
        const int32_t* ocp = ocol + static_cast<size_t>(e) * n_out;
#pragma unroll
        for (int j = 0; j < 8; ++j) oc_reg[j] = (j < n_out) ? __ldg(ocp + j) : -1;
    }

    float r0[MAX_BLK], r1[MAX_BLK], r2[MAX_BLK], r3[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xffff0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xffff0000u);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
            if (csr) {
                float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0 && ocol) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= n_out) break;
                    int c = oc_reg[j];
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
            r0[blk] = v0; r1[blk] = v1; r2[blk] = v2; r3[blk] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(r0[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r1[blk] * inv_sc, -448.0f), 448.0f)));
            __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(r2[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r3[blk] * inv_sc, -448.0f), 448.0f)));
            dst4[(blk << 5) + lane] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
        }
    }
}

// Pack C5/C6: 1-Warp-Per-Route Zero-SMEM Register-Only H32 -> FP8 for JANGH Down Prefill (K <= 1152!)
template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8_fast(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= routes) return;

    const int n_blk32 = K >> 5; // 16 (K=512), 20 (K=640), or 36 (K=1152)
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    float rv[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            float v = warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
            rv[blk] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            __nv_fp8_e4m3 q(fminf(fmaxf(rv[blk] * inv_sc, -448.0f), 448.0f));
            dst[(blk << 5) + lane] = q.__x;
        }
    }
}

// Wave P2: 2-Warp-Per-Route Zero-s_rot-SMEM Register-Only H128 -> FP8 for 1x Spark Down Prefill (K=2304 = 18x128!)
// 4 routes/CTA (2 warps x 9 blocks of 128 each = 36 regs), ZERO 20 KiB SMEM, 4x fewer CTAs -> ~3.5x faster!
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8_fast2w(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes, int n_out
) {
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;                  // 0..7
    const int lane   = tid & 31;
    const int r_loc  = warp >> 1;                 // 0..3 (4 routes/CTA!)
    const int half_w = warp & 1;                  // 0..1 (each handles 9 blocks of 128!)
    const int row    = static_cast<int>(blockIdx.x) * 4 + r_loc;

    __shared__ float s_half_max[4][2];
    const bool valid_row = (row < routes);
    const int n_blk128 = K >> 7;                  // 18 for K=2304
    const int blk_lo = half_w * 9;
    const int e = (valid_row && (cs || (n_out > 0 && ocol))) ? topk_ids[sorted_slots[row]] : 0;
    const __nv_bfloat16* xr = valid_row ? (mid_sorted + static_cast<size_t>(row) * K) : nullptr;
    const float* csr = (valid_row && cs) ? (cs + static_cast<size_t>(e) * K) : nullptr;

    int32_t oc_reg[8];
    if (valid_row && n_out > 0 && ocol) {
        const int32_t* ocp = ocol + static_cast<size_t>(e) * n_out;
#pragma unroll
        for (int j = 0; j < 8; ++j) oc_reg[j] = (j < n_out) ? __ldg(ocp + j) : -1;
    }

    float r0[9], r1[9], r2[9], r3[9];
    float amax = 0.0f;
    if (valid_row) {
#pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk128) {
                const int i0 = (blk << 7) + (lane << 2);
                const uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
                float v0 = __uint_as_float(raw.x << 16);
                float v1 = __uint_as_float(raw.x & 0xffff0000u);
                float v2 = __uint_as_float(raw.y << 16);
                float v3 = __uint_as_float(raw.y & 0xffff0000u);
                float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
                if (csr) {
                    float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                    s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
                }
                if (n_out > 0 && ocol) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j >= n_out) break;
                        int c = oc_reg[j];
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
                r0[b] = v0; r1[b] = v1; r2[b] = v2; r3[b] = v3;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        amax = warp_max(amax);
    }
    if (lane == 0) s_half_max[r_loc][half_w] = amax;
    __syncthreads();
    if (!valid_row) return;

    const float tot_max = fmaxf(s_half_max[r_loc][0], s_half_max[r_loc][1]);
    const float sc = (tot_max > 1e-12f) ? (tot_max / 400.0f) : 1.0f;
    if (half_w == 0 && lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
#pragma unroll
    for (int b = 0; b < 9; ++b) {
        const int blk = blk_lo + b;
        if (blk < n_blk128) {
            __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(r0[b] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r1[b] * inv_sc, -448.0f), 448.0f)));
            __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(r2[b] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r3[b] * inv_sc, -448.0f), 448.0f)));
            dst4[(blk << 5) + lane] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
        }
    }
}

// Wave P2: 2-Warp-Per-Route Zero-s_rot-SMEM Register-Only H32 -> FP8 for 1x Spark JANGH Down Prefill (K=2304 = 72x32!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8_fast2w(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K]
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = warp >> 1;                 // 0..3
    const int half_w = warp & 1;                  // 0..1 (36 blocks of 32 each!)
    const int row    = static_cast<int>(blockIdx.x) * 4 + r_loc;

    __shared__ float s_half_max[4][2];
    const bool valid_row = (row < routes);
    const int n_blk32 = K >> 5;                   // 72
    const int blk_lo  = half_w * 36;
    const __nv_bfloat16* xr = valid_row ? (mid_sorted + static_cast<size_t>(row) * K) : nullptr;

    float rv[36];
    float amax = 0.0f;
    if (valid_row) {
#pragma unroll
        for (int b = 0; b < 36; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk32) {
                float v = warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
                rv[b] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        amax = warp_max(amax);
    }
    if (lane == 0) s_half_max[r_loc][half_w] = amax;
    __syncthreads();
    if (!valid_row) return;

    const float tot_max = fmaxf(s_half_max[r_loc][0], s_half_max[r_loc][1]);
    const float sc = (tot_max > 1e-12f) ? (tot_max / 400.0f) : 1.0f;
    if (half_w == 0 && lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
#pragma unroll
    for (int b = 0; b < 36; ++b) {
        const int blk = blk_lo + b;
        if (blk < n_blk32) {
            __nv_fp8_e4m3 q(fminf(fmaxf(rv[b] * inv_sc, -448.0f), 448.0f));
            dst[(blk << 5) + lane] = q.__x;
        }
    }
}

// Prefill activation H32 -> FP8 E4M3 for JANGH down_proj (general K > 640: I=1152/2304, contiguous mid_sorted!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ alignas(16) float s_rot[2304];
    __shared__ float s_wmax[8];
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    float local_max = 0.0f;
    for (int blk = warp; blk < n_blk32; blk += 8) {
        const int idx = (blk << 5) + lane;
        float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
    }
}

// ============================================================================
// Megakernel Pack C4: Blackwell sm_120a/121a BM=128 FP8 m16n8k32.e4m3 TC Prefill Turbo
//  - BM=128, BN=64, BK=64, 256 threads (8 warps: wm=0..3 x 2 m16 = 32 rows, wn=0..1 x 4 n8 = 32 cols)!
//    * Doubles M-reuse per trellis/JANGH weight decode on M=4096 (cuts hot-expert re-decodes by ~40%!)
//  - 32 quarter-warps x 2 rows/quarter-warp (1 single 2x-MLP burst per BK=64!)
//  - Double-buffered s_x[2][128][64] (16 KiB) + s_w[2][64][64] (8 KiB) = 24 KiB SMEM (zero bank conflicts!)
// ============================================================================
__device__ __forceinline__ int swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

[[maybe_unused]] __device__ __forceinline__ int swz128_u4(int r, int c16) {
    return c16 ^ (r & 7);
}

// ============================================================================
// Wave P2v2: Blackwell sm_120a/121a Adaptive BM=32/64/128 x K_SUPER=256 Coalesced
//            Raw-Weight Burst + Pure-Register Inline Trellis FP8 TC JANGT Prefill!
//   - Eliminates jt_lut random LSU traffic (pure INT/FP16 register decode in parallel w/ MMA!)
//   - Stages K_SUPER=256 raw packed words ONCE per 4 K-steps in coalesced 36B-100B bursts
//     -> 2.5x less L2/DRAM sector overfetch & ZERO shuffles in decode!
//   - Guaranteed 2 CTAs/SM (<= 47.6 KiB total SMEM, 0 spills) across ALL 3 buckets & 5 rates!
//   - 100% identical ascending K-order mma.m16n8k32.e4m3 -> 0-ULP bit-exact!
// ============================================================================
static inline bool pf_b0_n64_enabled() {
    static int mode = []() {
        const char* e = std::getenv("DS41J_PF_B0_N64");
        if (e && *e) return std::atoi(e);
        return (current_device_sm_count() <= 64) ? 1 : 0;
    }();
    return mode != 0;
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ void __launch_bounds__(256, (BM == 32 && BN == 64) ? ((!PairMode && STEP_BITS == 16) ? 3 : 4) : 2) k_jangt_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [x_rows, K]
    const float* __restrict__ x_sc,               // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [raw_rows, K] (for outliers)
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [8]: [bucket]=ntiles, [3+bucket]=tile_off
    int32_t* __restrict__ d_tile_ctr,             // [4]: [bucket]=ctr
    const uint32_t* __restrict__ w0_packed,       // gate (PairMode) or down (!PairMode)
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const __half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,       // up (PairMode) or nullptr
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const __half* __restrict__ w1_wout,
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int w0_ebase, int w1_ebase, int bucket
) {
    constexpr int BK       = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;        // 4 for BM=32, 2 for BM=64/128
    constexpr int WM_ROWS  = BM / WM_WARPS;       // 16 (BM=32/64) or 32 (BM=128)
    constexpr int M_ITERS  = WM_ROWS / 16;        // 1 or 2
    constexpr int WN_COLS  = BN / WN_WARPS;       // 16, 32, or 64
    constexpr int WN_N8    = WN_COLS / 8;         // 2, 4, or 8
    constexpr int W_ROWS   = BN / 32;             // 2 (BN=64) or 4 (BN=128)
    constexpr int RAW_WORDS  = STEP_BITS + 1;     // 9, 13, 17, 21, 25 words per K_SUPER=256
    constexpr int RAW_U2     = (RAW_WORDS + 1) >> 1; // 5, 7, 9, 11, 13 uint2s (8B aligned!)
    constexpr int RAW_STRIDE = RAW_U2 * 2;        // 10, 14, 18, 22, 26 (even)
    constexpr int SUB_W_STEP = STEP_BITS >> 2;    // exact words per BK=64: 2, 3, 4, 5, 6!
    constexpr int TP_ROW2    = (RAW_U2 <= 8) ? 8 : 16; // 8t/row (jt1/1.5: 32 rows/wave!) or 16t/row (jt2/2.5/3: 16 rows/wave!)
    constexpr int TP_ROW4    = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t BASE_SMEM   = 2ULL * static_cast<size_t>(BM + BN) * static_cast<size_t>(BK);
    constexpr size_t WRAW_BYTES  = static_cast<size_t>(BN) * static_cast<size_t>(RAW_STRIDE) * 4ULL;
    constexpr size_t SMEM_BUDGET = (BM == 32 && BN == 64) ? 24064ULL : 48128ULL;
    // Wave P7/P9: 3-Slot Zero-Stall Ring s_wraw[3] for PairMode + DB_WRAW double-buffered s_wraw[2] for Down!
    //             BM=32, BN=64 fits <= 24 KiB -> 4 CTAs/SM (32 warps/SM, 2x higher occupancy!)
    constexpr bool RING3_PAIR   = PairMode && ((BASE_SMEM + 3ULL * WRAW_BYTES) <= SMEM_BUDGET);
    constexpr bool DB_WRAW      = !PairMode && ((BASE_SMEM + 2ULL * WRAW_BYTES) <= SMEM_BUDGET);

    extern __shared__ uint8_t smem_pf[];
    uint8_t (*s_x)[BM][BK]              = reinterpret_cast<uint8_t (*)[BM][BK]>(smem_pf);
    uint8_t (*s_w)[BN][BK]              = reinterpret_cast<uint8_t (*)[BN][BK]>(smem_pf + 2 * BM * BK);
    uint32_t (*s_wraw)[BN][RAW_STRIDE]  = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);
    __shared__ int32_t s_xrow[BM];
    __shared__ float   s_xsc[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int     s_has_oc0;
    __shared__ int     s_has_oc1;
    __shared__ int4    s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                    // 0..7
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

    const int wg     = tid >> 3;                  // 0..31 (W_ROWS rows/wg)
    const int gl     = tid & 7;                   // 0..7  (8 groups of 8 = 64 weights)
    const int rel_bit = gl * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int c16_gl  = gl >> 1;
    const int sub_gl  = gl & 1;

    const __half2 h_inv_sc  = __floats2half2_rn(inv_sd0 * kFp8WeightScale, inv_sd1 * kFp8WeightScale);
    const __half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kFp8WeightScale, neg_mu_inv1 * kFp8WeightScale);

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Async hardware-DMA 8B-burst (cp.async8) load of K_SUPER=256 raw packed words for all BN rows:
    //   - ZERO live weight registers -> 0 BYTES SPILL across ALL 5 rates & ALL 3 buckets!
    //   - Full async hardware MLP (2..4 cp_async8/thread!) overlapped directly behind Tensor Core MMA!
    const bool even_w = ((W & 1) == 0);
    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e_local, int col0, int k0_super) {
        const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        const size_t e_off = static_cast<size_t>(e_local) * N;
        if (even_w) {
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 256 / TP_ROW2; // 32 (jt1/1.5) or 16 (jt2/2.5/3)
            if (wi2 < RAW_U2) {
                const int w_idx = w0_super + (wi2 << 1);
                const bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    cp_async8(&s_wraw[slot][r][wi2 << 1], src, ok);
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
                    cp_async4(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    // Inline pure-register Trellis -> FP8 E4M3x2 (ZERO SMEM bank conflicts, 0 spills!)
    auto decode_w_sub = [&](int wstage, int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        const bool need_hi = (sh + SH3 + 12 > 32);
        auto dec_one_row = [&](int j) {
            const int rr = wg * W_ROWS + j;
            if (col0 + rr < N) {
                const uint32_t p0 = s_wraw[slot][rr][sw_base];
                const uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                const uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                const __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                const uint32_t qa = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v0)) |
                                   (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v1)) << 16);
                const uint32_t qb = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v2)) |
                                   (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v3)) << 16);
                *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(qa, qb);
            } else {
                *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(0u, 0u);
            }
        };
        if constexpr (PairMode && BM == 64 && BN == 128) {
#pragma unroll 1
            for (int j = j_lo; j < j_hi; ++j) dec_one_row(j);
        } else {
#pragma unroll
            for (int j = j_lo; j < j_hi; ++j) dec_one_row(j);
        }
    };

    auto mma_ks = [&](int xstage, int wstage, int ks, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_0, a0_1, a0_2, a0_3;
        const int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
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
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            int xr = x_is_sorted_route ? (start + tid) : (sl / topk);
            s_xrow[tid] = xr;
            s_xsc[tid] = (tid < cnt) ? x_sc[xr] : 0.0f;
        }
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
        __syncthreads();

        float acc0[M_ITERS][WN_N8][4];
        float acc1[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }
            }
        }

        // Prologue: async DMA first K_SUPER=256 raw words + first X tile in ONE combined group!
        load_x_tile(0, 0, cnt);
        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, 0);
        if constexpr (PairMode) issue_wraw_256(1, w1_packed, e - w1_ebase, col0, 0);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
        __syncthreads();

        const bool do_wm = (wm * WM_ROWS < cnt);
        constexpr int HALF_W = W_ROWS >> 1;
        if constexpr (RING3_PAIR) {
            // Wave P7: 3-Slot Zero-Stall Ring (s0=w0_cur, s1=w1_cur, s2=free):
            //   - sub==0: prefetch w0(next) into s2 (4 full MMA phases early, wait_group 1!)
            //   - sub==1: wait_group 0 finishes w0(next) + X2 cleanly (zero DRAM stall!)
            //   - sub==2: decode_w_sub(w0, sub=3) finishes reading s0 -> s0 is FREE at sub==3!
            //   - sub==3: prefetch w1(next) into s0 (2 full MMA phases early!), decode w0(next, sub=0) from s2, rotate!
            int xstage = 0;
            int s0 = 0, s1 = 1, s2 = 2;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(4, (K - k0_super) >> 6);
                const bool has_next_super = (k0_super + 256 < K);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 64;
                    const bool has_next_k   = (k0 + 64 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(xstage ^ 1, k0 + 64, cnt);
                    if (sub == 0 && has_next_super) {
                        issue_wraw_256(s2, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    } else if (!has_next_sub && has_next_super) {
                        issue_wraw_256(s0, w1_packed, e - w1_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(xstage, 0, 0, cnt, acc0);
                    decode_w_sub(1, s1, col0, sub, 0, HALF_W);
                    if (do_wm) mma_ks(xstage, 0, 1, cnt, acc0);
                    decode_w_sub(1, s1, col0, sub, HALF_W, W_ROWS);
                    __syncthreads();

                    if (do_wm) mma_ks(xstage, 1, 0, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, s0, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_super) {
                        decode_w_sub(0, s2, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(xstage, 1, 1, cnt, acc1);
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
                        const int tmp = s0;
                        s0 = s2;
                        s2 = s1;
                        s1 = tmp;
                    }
                }
            }
        } else if constexpr (PairMode) {
            // Fallback 2-slot PairMode when 3 slots exceed 48 KiB (jt2+ on BN=128)
            int xstage = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(4, (K - k0_super) >> 6);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 64;
                    const bool has_next_k   = (k0 + 64 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (has_next_k) load_x_tile(xstage ^ 1, k0 + 64, cnt);

                    if (do_wm) mma_ks(xstage, 0, 0, cnt, acc0);
                    decode_w_sub(1, 1, col0, sub, 0, HALF_W);
                    if (do_wm) mma_ks(xstage, 0, 1, cnt, acc0);
                    decode_w_sub(1, 1, col0, sub, HALF_W, W_ROWS);
                    if (!has_next_sub && has_next_k) {
                        asm volatile("cp.async.wait_group 1;\n");
                    }
                    __syncthreads();

                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(1, w1_packed, e - w1_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }
                    if (do_wm) mma_ks(xstage, 1, 0, cnt, acc1);
                    if (has_next_sub) {
                        decode_w_sub(0, 0, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_k) {
                        decode_w_sub(0, 0, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(xstage, 1, 1, cnt, acc1);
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
            // Wave P4: Double-buffered s_wraw[2] Down pipeline (64+ MMAs early wraw_256 + overlapped decode_w_sub(0)!)
            int stage = 0;
            int wraw_st = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                const int n_subs = min(4, (K - k0_super) >> 6);
                const bool has_next_super = (k0_super + 256 < K);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 64;
                    const bool has_next_k   = (k0 + 64 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(stage ^ 1, k0 + 64, cnt);
                    if (sub == 0 && has_next_super) {
                        issue_wraw_256(wraw_st ^ 1, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(stage, stage, 0, cnt, acc0);
                    if (has_next_sub) {
                        decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, 0, HALF_W);
                    } else if (has_next_k) {
                        decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, 0, HALF_W);
                    }
                    if (do_wm) mma_ks(stage, stage, 1, cnt, acc0);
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
                const int n_subs = min(4, (K - k0_super) >> 6);
                for (int sub = 0; sub < n_subs; ++sub) {
                    const int k0 = k0_super + sub * 64;
                    const bool has_next_k   = (k0 + 64 < K);
                    const bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(stage ^ 1, k0 + 64, cnt);
                    if (!has_next_sub && has_next_k) {
                        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    }

                    if (do_wm) mma_ks(stage, stage, 0, cnt, acc0);
                    if (has_next_sub) decode_w_sub(stage ^ 1, 0, col0, sub + 1, 0, HALF_W);
                    if (do_wm) mma_ks(stage, stage, 1, cnt, acc0);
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
                    const float xscale = s_xsc[rm] * kInvFp8WeightScale;
                    float g0 = a00 * sc0_e[c_base + 0] * xscale;
                    float g1 = a01 * sc0_e[c_base + 1] * xscale;
                    if (has_oc0) {
                        const int raw_r = PairMode ? (sorted_slots[start + rm] / topk) : (start + rm);
                        const size_t er0 = static_cast<size_t>(e) * N + c_base;
                        for (int oj = 0; oj < n_out; ++oj) {
                            int oc = s_oc0[oj];
                            if (oc >= 0) {
                                float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                            }
                        }
                    }
                    __nv_bfloat162 out2;
                    if constexpr (PairMode) {
                        float u0 = a10 * sc1_e[c_base + 0] * xscale;
                        float u1 = a11 * sc1_e[c_base + 1] * xscale;
                        if (has_oc1) {
                            const int raw_r = sorted_slots[start + rm] / topk;
                            const size_t er0 = static_cast<size_t>(e) * N + c_base;
                            for (int oj = 0; oj < n_out; ++oj) {
                                int oc = s_oc1[oj];
                                if (oc >= 0) {
                                    float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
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

// ============================================================================
// Wave P2: Adaptive BM=32/64/128 x BN=128 L1-Cached FP8 TC JANGH Down Prefill!
// ============================================================================
template <int BITS, int BM = 128>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [routes, K]
    const float* __restrict__ x_sc,               // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [8]
    int32_t* __restrict__ d_tile_ctr,             // [4]
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    int N, int K, int e_base, int bucket
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;        // 4 for BM=32, 2 for BM=64/128
    constexpr int WM_ROWS  = BM / WM_WARPS;       // 16 (BM=32/64) or 32 (BM=128)
    constexpr int M_ITERS  = WM_ROWS / 16;        // 1 or 2
    constexpr int WN_COLS  = BN / WN_WARPS;       // 32 (BM=32) or 64 (BM=64/128)
    constexpr int WN_N8    = WN_COLS / 8;         // 4 or 8
    constexpr int NW = 2 * BITS;                  // 4, 6, or 8 words (<= 8!)

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];
    __shared__ float   s_xsc[BM];
    __shared__ int4    s_meta;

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

    const int qw      = tid >> 3;                 // 0..31 (4 rows/qw = 128 rows!)
    const int ql      = tid & 7;                  // 0..7  (8 groups of 8 weights = 64!)
    const int qw_base = (qw & 3) << 3;
    const int c16_ql  = ql >> 1;
    const int sub_ql  = ql & 1;
    const int row_words = (K >> 5) * BITS;

    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        const double half = 0.5 * static_cast<double>((1 << BITS) - 1);
        const double u = static_cast<double>(lane) - half;
        const double a = (BITS == 2) ? 0.8929999999999999 : ((BITS == 3) ? 0.47124999999999995 : 0.2405);
        const double b = (BITS == 2) ? 0.05065 : ((BITS == 3) ? 0.011599999999999997 : 0.002100000000000002);
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(static_cast<float>(u * (a + b * u * u)) * kFp8WeightScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, lut_u8, idx); };
    const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    const uint32_t lut1 = (BITS >= 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;
    const uint32_t lut2 = (BITS == 4) ? (b_at(8) | (b_at(9) << 8) | (b_at(10) << 16) | (b_at(11) << 24)) : 0u;
    const uint32_t lut3 = (BITS == 4) ? (b_at(12) | (b_at(13) << 8) | (b_at(14) << 16) | (b_at(15) << 24)) : 0u;

    auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
        if constexpr (BITS == 2) {
            const uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
            return prmt_b32(lut0, 0u, sel);
        } else if constexpr (BITS == 3) {
            const uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
            return prmt_b32(lut0, lut1, sel);
        } else {
            const uint32_t sel7 = c & 0x7777u;
            const uint32_t lo = prmt_b32(lut0, lut1, sel7);
            const uint32_t hi = prmt_b32(lut2, lut3, sel7);
            const uint32_t s = c & 0x8888u;
            const uint32_t m = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                                ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 255u;
            return (lo & ~m) | (hi & m);
        }
    };

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            const int r   = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const void* src = x_fp8 + static_cast<size_t>(start + (valid ? r : 0)) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int rel_bit = ql * (8 * BITS);
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    // L1-cached __ldg avoids 2x L2 sector overfetch on jh2 (16B) & jh3 (24B)!
    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[4]) {
        const int w0_idx = (k0 >> 5) * BITS;
        const bool ld = (ql < NW);
        const int r0 = qw * 4;
        const size_t er0 = static_cast<size_t>(e - e_base) * N + col0 + r0;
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
            const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else                     bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        if (col0 + rr < N) {
            uint32_t qa = decode4_fp8(bits);
            uint32_t qb = decode4_fp8(bits >> (4 * BITS));
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int stage, int ks, bool do_m1, float acc[M_ITERS][WN_N8][4]) {
        const int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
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
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            s_xsc[tid] = (tid < cnt) ? x_sc[start + tid] : 0.0f;
        }
        __syncthreads();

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
        const bool do_wm = (wm * WM_ROWS < cnt);
        const bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + BK, cnt);
                prefetch_w_tile(e, col0, k0 + BK, pw);
            }
            if (do_wm) mma_ks(stage, 0, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw[0]);
                finish_w_row(stage ^ 1, col0, 1, pw[1]);
            }
            if (do_wm) mma_ks(stage, 1, do_m1, acc);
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
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvFp8WeightScale;
                const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvFp8WeightScale;
                if (r0 < cnt) {
                    const float xs = s_xsc[r0];
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][0] * s0 * xs, acc[mi][ni][1] * s1 * xs);
                }
                if (r1 < cnt) {
                    const float xs = s_xsc[r1];
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][2] * s0 * xs, acc[mi][ni][3] * s1 * xs);
                }
            }
        }
        __syncthreads();
    }
}

constexpr float kJangtFp4Scale    = 2.0f;
constexpr float kInvJangtFp4Scale = 1.0f / kJangtFp4Scale;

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
    int w0_ebase, int w1_ebase, int bucket,
    uint8_t* __restrict__ out_dn_fp8 = nullptr,   // optional MXFP8 Down output [routes, N]
    uint8_t* __restrict__ out_dn_sc  = nullptr    // optional UE8M0 Down scales [routes, N/32]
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
        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, 0);
        if constexpr (PairMode) issue_wraw_256(1, w1_packed, e - w1_ebase, col0, 0);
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
                        issue_wraw_256(s2, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        asm volatile("cp.async.commit_group;\n");
                    } else if (!has_next_sub && has_next_super) {
                        issue_wraw_256(s0, w1_packed, e - w1_ebase, col0, k0_super + 256);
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
                        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, k0_super + 256);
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
                        issue_wraw_256(1, w1_packed, e - w1_ebase, col0, k0_super + 256);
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
                        issue_wraw_256(wraw_st ^ 1, w0_packed, e - w0_ebase, col0, k0_super + 256);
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
                        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, k0_super + 256);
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
            if (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0)) {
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
                            emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_dn_fp8, out_dn_sc);
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }

        if constexpr (!PairMode && (WN_COLS % 32 == 0)) {
            if (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0)) {
                constexpr int N_BLK32 = WN_COLS / 32;
                const int N_blk = N >> 5;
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
                            float f0[4], f1[4];
                            float amax = 0.0f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                float v0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                float v1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                if (has_oc0 && rm < cnt) {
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
                                f0[j] = v0; f1[j] = v1;
                                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                            }
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                            const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                            uint32_t q16[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                q16[j] = cvt_f32x2_e4m3x2_moe(f0[j] * inv_sc, f1[j] * inv_sc);
                            }
                            const uint32_t pack01 = q16[0] | (q16[1] << 16);
                            const uint32_t pack23 = q16[2] | (q16[3] << 16);
                            const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                            const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                            const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                            const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                            const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                            const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                            const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                            const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                            if (rm < cnt) {
                                uint2 out2;
                                if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                                else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                                else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                                else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                                st_cs_u2_moe(out_dn_fp8 + static_cast<size_t>(start + rm) * N + col_blk + t * 8, out2);
                                if (t == 0) st_cs_u8_moe(out_dn_sc + static_cast<size_t>(start + rm) * N_blk + (col_blk >> 5), sc_u8);
                            }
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
    int w0_ebase, int w1_ebase, int bucket,
    uint8_t* __restrict__ out_dn_fp8 = nullptr,
    uint8_t* __restrict__ out_dn_sc  = nullptr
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
        issue_wraw_256(0, w0_packed, e - w0_ebase, col0, 0);
        if constexpr (PairMode) issue_wraw_256(1, w1_packed, e - w1_ebase, col0, 0);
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
                        issue_wraw_256(wraw_st ^ 1, w0_packed, e - w0_ebase, col0, k0_super + 256);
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
                        issue_wraw_256(nw + 0, w0_packed, e - w0_ebase, col0, k0_super + 256);
                        issue_wraw_256(nw + 1, w1_packed, e - w1_ebase, col0, k0_super + 256);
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
            const bool fuse_h32_fp4 = (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0));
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
                            emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_dn_fp8, out_dn_sc);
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
        } else if (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0)) {
            const int N_blk = N >> 5;
            const int col_blk = col0 + wn * 32;
            if (col_blk + 31 < N) {
#pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    if (wm * 64 + mi * 16 >= cnt) continue;
                    const int r_base = wm * 64 + mi * 16 + g;
#pragma unroll
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int rm = r_base + r_sub * 8;
                        float f0[4], f1[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int c_base = col_blk + j * 8 + t * 2;
                            float v0 = ((r_sub == 0) ? acc[mi][j][0] : acc[mi][j][2]) * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                            float v1 = ((r_sub == 0) ? acc[mi][j][1] : acc[mi][j][3]) * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                            if (has_oc0 && rm < cnt) {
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
                            f0[j] = v0; f1[j] = v1;
                            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        uint32_t q16[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            q16[j] = cvt_f32x2_e4m3x2_moe(f0[j] * inv_sc, f1[j] * inv_sc);
                        }
                        const uint32_t pack01 = q16[0] | (q16[1] << 16);
                        const uint32_t pack23 = q16[2] | (q16[3] << 16);
                        const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                        const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                        const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                        const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                        const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                        const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                        const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                        const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                        if (rm < cnt) {
                            uint2 out2;
                            if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                            else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                            else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                            else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                            st_cs_u2_moe(out_dn_fp8 + static_cast<size_t>(start + rm) * N + col_blk + t * 8, out2);
                            if (t == 0) st_cs_u8_moe(out_dn_sc + static_cast<size_t>(start + rm) * N_blk + (col_blk >> 5), sc_u8);
                        }
                    }
                }
            }
            __syncthreads();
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
    int N, int K, int e_base, int bucket,
    uint8_t* __restrict__ out_dn_fp8 = nullptr,   // optional MXFP8 Down output [routes, N]
    uint8_t* __restrict__ out_dn_sc  = nullptr    // optional UE8M0 Down scales [routes, N/32]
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
        const size_t er0 = static_cast<size_t>(e - e_base) * N + col0 + r0;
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
        if (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0)) {
            constexpr int N_BLK32 = WN_COLS / 32;
            const int N_blk = N >> 5;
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
                        float f0[4], f1[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int ni = nb32 * 4 + j;
                            const int c_base = col_blk + j * 8 + t * 2;
                            const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                            const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                            f0[j] = ((r_sub == 0) ? acc[mi][ni][0] : acc[mi][ni][2]) * s0;
                            f1[j] = ((r_sub == 0) ? acc[mi][ni][1] : acc[mi][ni][3]) * s1;
                            amax = fmaxf(amax, fmaxf(fabsf(f0[j]), fabsf(f1[j])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        uint32_t q16[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            __nv_fp8_e4m3 q0(fminf(fmaxf(f0[j] * inv_sc, -448.0f), 448.0f));
                            __nv_fp8_e4m3 q1(fminf(fmaxf(f1[j] * inv_sc, -448.0f), 448.0f));
                            q16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q0)) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q1)) << 8);
                        }
                        const uint32_t pack01 = q16[0] | (q16[1] << 16);
                        const uint32_t pack23 = q16[2] | (q16[3] << 16);
                        const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                        const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                        const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                        const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                        const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                        const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                        const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                        const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                        if (rm < cnt) {
                            uint2 out2;
                            if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                            else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                            else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                            else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                            st_cs_u2_moe(out_dn_fp8 + static_cast<size_t>(start + rm) * N + col_blk + t * 8, out2);
                            if (t == 0) st_cs_u8_moe(out_dn_sc + static_cast<size_t>(start + rm) * N_blk + (col_blk >> 5), sc_u8);
                        }
                    }
                }
            }
        } else {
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
    int N, int K, int e_base, int bucket,
    uint8_t* __restrict__ out_dn_fp8 = nullptr,
    uint8_t* __restrict__ out_dn_sc  = nullptr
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
        const size_t er0 = static_cast<size_t>(e - e_base) * N + col0 + r0;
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
        if (out_dn_fp8 != nullptr && out_dn_sc != nullptr && ((N & 31) == 0)) {
            const int N_blk = N >> 5;
            const int col_blk = col0 + wn * 32;
            if (col_blk + 31 < N) {
#pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    if (wm * 64 + mi * 16 >= cnt) continue;
                    const int r_base = wm * 64 + mi * 16 + g;
#pragma unroll
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int rm = r_base + r_sub * 8;
                        float f0[4], f1[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int c_base = col_blk + j * 8 + t * 2;
                            const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                            const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                            f0[j] = ((r_sub == 0) ? acc[mi][j][0] : acc[mi][j][2]) * s0;
                            f1[j] = ((r_sub == 0) ? acc[mi][j][1] : acc[mi][j][3]) * s1;
                            amax = fmaxf(amax, fmaxf(fabsf(f0[j]), fabsf(f1[j])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0_early(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        uint32_t q16[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            __nv_fp8_e4m3 q0(fminf(fmaxf(f0[j] * inv_sc, -448.0f), 448.0f));
                            __nv_fp8_e4m3 q1(fminf(fmaxf(f1[j] * inv_sc, -448.0f), 448.0f));
                            q16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q0)) |
                                     (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q1)) << 8);
                        }
                        const uint32_t pack01 = q16[0] | (q16[1] << 16);
                        const uint32_t pack23 = q16[2] | (q16[3] << 16);
                        const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                        const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                        const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                        const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                        const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                        const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                        const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                        const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                        if (rm < cnt) {
                            uint2 out2;
                            if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                            else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                            else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                            else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                            st_cs_u2_moe(out_dn_fp8 + static_cast<size_t>(start + rm) * N + col_blk + t * 8, out2);
                            if (t == 0) st_cs_u8_moe(out_dn_sc + static_cast<size_t>(start + rm) * N_blk + (col_blk >> 5), sc_u8);
                        }
                    }
                }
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
                    const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                    const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                    if (r0 < cnt) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) = __floats2bfloat162_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                    if (r1 < cnt) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) = __floats2bfloat162_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
                }
            }
        }
        __syncthreads();
        }
    }
}

template <bool PairMode, int BM, int BN>
static void dispatch_jangt_pf_fp4_one(
    int bits_x2, int bucket, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    const uint32_t* w0_pk_ov = nullptr, int w0_ebase = 0,
    const uint32_t* w1_pk_ov = nullptr, int w1_ebase = 0,
    uint8_t* out_dn_fp8 = nullptr, uint8_t* out_dn_sc = nullptr
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w0_pk = w0_pk_ov ? w0_pk_ov : w0.jt_packed;
    const uint32_t* w1_pk = w1_pk_ov ? w1_pk_ov : (w1 ? w1->jt_packed : nullptr);
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    if constexpr (BM == 256) {
        const int grid = current_device_sm_count();
        auto launch_r256 = [&](auto sb_t, auto s1_t, auto s2_t, auto s3_t, auto ml_t) {
            constexpr int SB = decltype(sb_t)::value;
            constexpr int S1 = decltype(s1_t)::value;
            constexpr int S2 = decltype(s2_t)::value;
            constexpr int S3 = decltype(s3_t)::value;
            constexpr uint32_t ML = decltype(ml_t)::value;
            constexpr size_t kRawStride = (static_cast<size_t>(SB) + 2ULL) & ~1ULL;
            constexpr size_t kWrawSlots = PairMode ? 4ULL : 2ULL;
            constexpr size_t kDynSmem   = 49152ULL + kWrawSlots * static_cast<size_t>(BN) * kRawStride * 4ULL;
            auto fn = k_jangt_pf_fp4_bm256_tc<SB, S1, S2, S3, ML, PairMode, BN>;
            static std::once_flag once[16];
            int dev = 0; cudaGetDevice(&dev);
            const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
            const int smem_bytes = static_cast<int>(kDynSmem);
            std::call_once(once[dslot], [fn, smem_bytes]() {
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            });
            fn<<<grid, 512, kDynSmem, s>>>(
                x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
                out_bf16, c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
                w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase, bucket,
                out_dn_fp8, out_dn_sc);
        };
        switch (bits_x2) {
            case 2: launch_r256(std::integral_constant<int,  8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int,  4>{}, std::integral_constant<int,  6>{}, std::integral_constant<uint32_t,  590428815u>{}); break;
            case 3: launch_r256(std::integral_constant<int, 12>{}, std::integral_constant<int, 2>{}, std::integral_constant<int,  6>{}, std::integral_constant<int,  8>{}, std::integral_constant<uint32_t, 2124823417u>{}); break;
            case 4: launch_r256(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int,  8>{}, std::integral_constant<int, 12>{}, std::integral_constant<uint32_t,  636231159u>{}); break;
            case 5: launch_r256(std::integral_constant<int, 20>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 10>{}, std::integral_constant<int, 14>{}, std::integral_constant<uint32_t,  636231159u>{}); break;
            case 6: launch_r256(std::integral_constant<int, 24>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 12>{}, std::integral_constant<int, 18>{}, std::integral_constant<uint32_t,  668265263u>{}); break;
            default: die("Unsupported JANGT bits_x2=%d in BM256 FP4 prefill TC", bits_x2);
        }
        return;
    } else {
        const int grid = current_device_sm_count() * ((BM == 32 && BN == 64) ? ((bits_x2 <= 3) ? 4 : 3) : 2);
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
                    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
                });
            }
            fn<<<grid, 256, kDynSmem, s>>>(
                x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
                out_bf16, c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
                w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase, bucket,
                out_dn_fp8, out_dn_sc);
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
    const uint32_t* w0_pk_ov = nullptr, int w0_ebase = 0,
    const uint32_t* w1_pk_ov = nullptr, int w1_ebase = 0,
    bool use_bm256 = false,
    uint8_t* out_dn_fp8 = nullptr, uint8_t* out_dn_sc = nullptr
) {
    const bool use_b0_n64 = (out_dn_fp8 == nullptr) && pf_b0_n64_enabled();
    if (use_b0_n64) {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 64>(
            bits_x2, 0, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
            out_dn_fp8, out_dn_sc);
    } else {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 128>(
            bits_x2, 0, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
            out_dn_fp8, out_dn_sc);
    }
    if (routes > 32) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 128, 64>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 128, 128>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            }
        } else if constexpr (PairMode) {
            if (bits_x2 <= 4) {
                dispatch_jangt_pf_fp4_one<true, 64, 128>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            } else {
                dispatch_jangt_pf_fp4_one<true, 64, 64>(
                    bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            }
        } else {
            dispatch_jangt_pf_fp4_one<false, 64, 128>(
                bits_x2, 1, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                out_dn_fp8, out_dn_sc);
        }
    }
    if (routes > (use_bm256 ? 128 : 64)) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 256, 64>(
                    bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 256, 128>(
                    bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                    out_dn_fp8, out_dn_sc);
            }
        } else if constexpr (PairMode) {
            dispatch_jangt_pf_fp4_one<true, 128, 64>(
                bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                out_dn_fp8, out_dn_sc);
        } else {
            dispatch_jangt_pf_fp4_one<false, 128, 128>(
                bits_x2, 2, s, x_fp4, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase,
                out_dn_fp8, out_dn_sc);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_swiglu_limit_bf16(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    size_t n, float limit
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(ds_swiglu(__bfloat162float(g[i]), __bfloat162float(u[i]), limit));
}

// Wave D6 dispatch helpers: Full-tile 512B 4x-MLP linear-burst M==1 & M>=2 TC!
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
    const uint32_t* g_stage, int g_stage_cap, const uint32_t* u_stage, int u_stage_cap,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, smem_bytes, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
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
    const ExpertProjWeights& down, const uint32_t* d_stage, int d_stage_cap,
    __nv_bfloat16* slot_out, int routes
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 3: k_jangt_down_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 4: k_jangt_down_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 5: k_jangt_down_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 6: k_jangt_down_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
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
    const ExpertProjWeights& down, const uint32_t* d_stage, int d_stage_cap,
    __nv_bfloat16* slot_out, int routes
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    const auto* sc = static_cast<const __half*>(down.tq2_scales);
    switch (jh_bits) {
        case 2: k_jangh_down_tc<2, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        case 3: k_jangh_down_tc<3, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        case 4: k_jangh_down_tc<4, Mode><<<grid, kBlk, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        default: die("Unsupported JANGH bits=%d in down tc", jh_bits);
    }
}

template <bool PairMode, int BM, int BN>
static void dispatch_jangt_pf_tc_one(
    int bits_x2, int bucket, cudaStream_t s,
    const uint8_t* x_fp8, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    const uint32_t* w0_pk_ov = nullptr, int w0_ebase = 0,
    const uint32_t* w1_pk_ov = nullptr, int w1_ebase = 0
) {
    const auto c = get_jangt_consts(bits_x2);
    const int grid = current_device_sm_count() * ((BM == 32 && BN == 64) ? 4 : 2);
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w0_pk = w0_pk_ov ? w0_pk_ov : w0.jt_packed;
    const uint32_t* w1_pk = w1_pk_ov ? w1_pk_ov : (w1 ? w1->jt_packed : nullptr);
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    auto launch_rate = [&]<int SB, int S1, int S2, int S3, uint32_t ML>() {
        constexpr size_t kRawStride   = (static_cast<size_t>(SB) + 2ULL) & ~1ULL;
        constexpr size_t kBaseSmem    = 2ULL * static_cast<size_t>(BM + BN) * 64ULL;
        constexpr size_t kWrawBytes   = static_cast<size_t>(BN) * kRawStride * 4ULL;
        constexpr size_t kSmemBudget  = (BM == 32 && BN == 64) ? 24064ULL : 48128ULL;
        constexpr bool   kRing3Pair   = PairMode && ((kBaseSmem + 3ULL * kWrawBytes) <= kSmemBudget);
        constexpr bool   kDbWraw      = !PairMode && ((kBaseSmem + 2ULL * kWrawBytes) <= kSmemBudget);
        constexpr size_t kWrawSlots   = kRing3Pair ? 3ULL : ((PairMode || kDbWraw) ? 2ULL : 1ULL);
        constexpr size_t kDynSmem     = kBaseSmem + kWrawSlots * kWrawBytes;
        auto fn = k_jangt_pf_e4m3_tc<SB, S1, S2, S3, ML, PairMode, BM, BN>;
        if constexpr (kDynSmem > 45056ULL) {
            static std::once_flag once[16];
            int dev = 0; cudaGetDevice(&dev);
            const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
            const int smem_bytes = static_cast<int>(kDynSmem);
            std::call_once(once[dslot], [fn, smem_bytes]() {
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            });
        }
        fn<<<grid, 256, kDynSmem, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1,
            w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase, bucket);
    };
    switch (bits_x2) {
        case 2: launch_rate.template operator()< 8, 2,  4,  6,  590428815u>(); break;
        case 3: launch_rate.template operator()<12, 2,  6,  8, 2124823417u>(); break;
        case 4: launch_rate.template operator()<16, 4,  8, 12,  636231159u>(); break;
        case 5: launch_rate.template operator()<20, 4, 10, 14,  636231159u>(); break;
        case 6: launch_rate.template operator()<24, 6, 12, 18,  668265263u>(); break;
        default: die("Unsupported JANGT bits_x2=%d in prefill TC", bits_x2);
    }
}

template <bool PairMode>
static void dispatch_jangt_pf_tc_bucketed(
    int bits_x2, int routes, cudaStream_t s,
    const uint8_t* x_fp8, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    const uint32_t* w0_pk_ov = nullptr, int w0_ebase = 0,
    const uint32_t* w1_pk_ov = nullptr, int w1_ebase = 0
) {
    // Bucket 0: BM=32 (Wave P9: BN=64 4-CTA/SM = 32 warps/SM on UMA vs BN=128 2-CTA/SM!)
    if (pf_b0_n64_enabled()) {
        dispatch_jangt_pf_tc_one<PairMode, 32, 64>(
            bits_x2, 0, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
    } else {
        dispatch_jangt_pf_tc_one<PairMode, 32, 128>(
            bits_x2, 0, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
    }
    // Bucket 1: BM=64 (Wave P4: PairMode uses BN=128 on jt1..jt2.5 [<=47.1 KiB, 2 CTAs/SM, 0 spills, 2x less X traffic!]; Down: BN=128!)
    if (routes > 32) {
        if constexpr (PairMode) {
            if (bits_x2 <= 5) {
                dispatch_jangt_pf_tc_one<true, 64, 128>(
                    bits_x2, 1, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
            } else {
                dispatch_jangt_pf_tc_one<true, 64, 64>(
                    bits_x2, 1, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                    w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
            }
        } else {
            dispatch_jangt_pf_tc_one<false, 64, 128>(
                bits_x2, 1, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
        }
    }
    // Bucket 2: BM=128 (PairMode: BN=64 2-CTA/SM; Down: BN=128 2-CTA/SM — 0 spills!)
    if (routes > 64) {
        if constexpr (PairMode) {
            dispatch_jangt_pf_tc_one<true, 128, 64>(
                bits_x2, 2, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
        } else {
            dispatch_jangt_pf_tc_one<false, 128, 128>(
                bits_x2, 2, s, x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
                w0, w1, out_bf16, topk, swiglu_limit, x_is_sorted_route, w0_pk_ov, w0_ebase, w1_pk_ov, w1_ebase);
        }
    }
}


// ============================================================================
// Spark GB10 UMA (48 SMs, 273 GB/s LPDDR5X) Persistent Grouped MoE Decode
// (Auto-dispatched ONLY when sm_count <= 64 && !any_host && M <= 24;
//  RTX PRO 6000 188-SM TC path stays 100% untouched!)
// ============================================================================
// ============================================================================
// Wave D3: Zero-s_rot-SMEM Register-Only Spark H128 & H32 Activation Prep!
//   - K == 5120: 256 threads (8 warps x exact 5 H128 blocks/warp -> 0 s_rot SMEM!)
//   - K == 2304 / 1152: 288 threads (9 warps x exact 2 or 1 H128 blocks/warp -> 0 warp tail!)
// ============================================================================
template <int N_WARPS, int MAX_BLKS_PER_WARP>
__global__ void __launch_bounds__(N_WARPS * 32, 4) k_jangt_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ u_ocol,           // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    float* __restrict__ out_bias,                 // [out_rows]
    float* __restrict__ out_xout_g,               // optional [out_rows, 4]
    float* __restrict__ out_xout_u,               // optional [out_rows, 4]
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
    if (per_route && e < 0) return;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 40 (5120), 18 (2304), 9 (1152)

    __shared__ int32_t s_oc[16];
    __shared__ float   s_wmax[N_WARPS];
    __shared__ float   s_wsum[N_WARPS];
    __shared__ float   s_inv_sc;

    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    if (tid < 16) {
        const int cg = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
        s_oc[tid] = cg;
        if (tid < 4 && out_xout_g != nullptr) {
            out_xout_g[static_cast<size_t>(row) * 4 + tid] = (cg >= 0) ? __bfloat162float(__ldg(xr + cg)) : 0.0f;
        }
        if (tid < 4 && out_xout_u != nullptr) {
            const int cu = (n_out > 0 && u_ocol && tid < n_out) ? u_ocol[static_cast<size_t>(e) * n_out + tid] : -1;
            out_xout_u[static_cast<size_t>(row) * 4 + tid] = (cu >= 0) ? __bfloat162float(__ldg(xr + cu)) : 0.0f;
        }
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

static inline void launch_jangt_prep_x_h2_spark(
    const __nv_bfloat16* x, const float* su, const float* cs, const int32_t* ocol, const int32_t* u_ocol,
    const int32_t* topk_ids, __half2* out_h2, float* out_sc, float* out_bias,
    float* out_xout_g, float* out_xout_u,
    float inv_sd0, float inv_sd1, float bias0, float bias1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route, cudaStream_t s
) {
    if (K <= 1152) {
        k_jangt_prep_x_h2_spark<9, 1><<<out_rows, 288, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    } else if (K <= 2304) {
        k_jangt_prep_x_h2_spark<9, 2><<<out_rows, 288, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    } else {
        k_jangt_prep_x_h2_spark<8, 5><<<out_rows, 256, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    }
}

// Zero-s_rot-SMEM 9-warp (288t) H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K = 2304 or 1152)
template <int MAX_BLKS>
__global__ void __launch_bounds__(288, 4) k_jangh_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    const int32_t* __restrict__ topk_ids,         // nullable [routes]
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    if (topk_ids && topk_ids[row] < 0) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;                    // 0..8 (exact divisor of 36 & 72!)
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

// Wave-9.6/3I: Parallel 256-thread SMEM-Histogram Expert Grouper (GRP_MAX=16 for JANGH/JANGT, 32 for Native MXFP4!)
template <int GRP_MAX = 16>
__global__ void __launch_bounds__(256, 4) k_group_decode_experts_spark(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * GRP_MAX]
    int32_t* __restrict__ d_num_grps,             // [1]
    int32_t* __restrict__ d_tile_ctr,             // [4] (zeroed for CUDA-Graph-safe dynamic work-stealing!)
    int routes,
    float* __restrict__ topk_wts = nullptr,       // [routes], with row_cap only
    const float* __restrict__ row_cap = nullptr,  // [routes / topk]
    int topk = 0
) {
    constexpr int GRP_SHIFT = (GRP_MAX == 32) ? 5 : 4;
    constexpr int GRP_MASK  = GRP_MAX - 1;
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_exp_g0[384];
    __shared__ int32_t s_route_pos[kMaxVerifyRows * kTopK]; // Wave 4B: 1536 (6 KiB) supports M<=256!
    __shared__ int32_t s_ng;

    const int tid = threadIdx.x;
    // Own-row trim: a row leaves out its lightest experts while their weight together stays within its cap. The others keep their
    // weight. It looks at nothing but the row itself, so a row comes out the same in any company.
    if (row_cap != nullptr && tid * topk < routes && row_cap[tid] > 0.0f) {
        int32_t* id = const_cast<int32_t*>(topk_ids) + tid * topk;
        float* w = topk_wts + tid * topk;
        float left = 0.0f;
        for (int k = 0; k < topk; ++k) left += w[k];
        left *= row_cap[tid];
        for (int n = 1; n < topk; ++n) {
            int b = -1;
            for (int k = 0; k < topk; ++k) if (id[k] >= 0 && (b < 0 || w[k] < w[b])) b = k;
            if (b < 0 || w[b] > left) break;
            left -= w[b];
            id[b] = -1;
            w[b] = 0.0f;
        }
    }
    for (int e = tid; e < 384; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            s_route_pos[r] = atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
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
        if (e >= 0 && e < 384) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e] + (p >> GRP_SHIFT);
            grp_slots[g * GRP_MAX + (p & GRP_MASK)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
}

// Whole-tile load for k_jangt_down_grouped when the packed tile is contiguous and 16-byte aligned.
// Loads all 16 rows in one streamed uint4 wave into shared memory instead of dependent per-chunk pieces.
// Same words, same arithmetic order -> 0-ULP bit-identical. Set DS41J_WHOLE_TILE=0 (or 00) to disable.
__constant__ int c_whole_tile[2];

// ============================================================================
// 3. WAVE D3: ZERO-__syncthreads() WARP-INDEPENDENT 2-ROW x_h2-REUSE JANGT PAIR
//    - 64 threads/CTA (2 independent warps, 0 __syncthreads() ever!), up to 16 CTAs/SM = 32 warps/SM!
//    - Each warp owns 2 contiguous rows of Gate+Up in private SMEM, loaded via 512B coalesced uint4 bursts!
//    - For cnt==1: loads x_h2 uint4 ONCE and reuses across BOTH Gate+Up rows (2x less L1/LSU traffic!)
//    - 100.000% identical g8_chunk half2/FP32 order -> 0-ULP bit-exact across M=1..48!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, (STEP_BITS <= 12) ? 10 : ((STEP_BITS <= 16) ? 8 : 6)) k_jangt_pair_swiglu_grouped(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K]
    const float* __restrict__ pre_xout_g,         // optional [routes, 4]
    const float* __restrict__ pre_xout_u,         // optional [routes, 4]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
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
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS  = 4 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 4 * STEP_BITS + 4;
    constexpr int N_U4         = STEP_BITS;
    constexpr int N_LD         = (CHUNK_WORDS + 31) >> 5;
    constexpr int TILE_W       = 20 * STEP_BITS + 2;
    constexpr int WARP_WORDS   = 2 * (TILE_W > CHUNK_STRIDE ? TILE_W : CHUNK_STRIDE);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;                   // 0..1 (100% independent!)
    const int lane  = tid & 31;
    const int wid   = static_cast<int>(blockIdx.x) * 2 + warp;
    const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
    const int n_tiles = (N + 1) >> 1;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;
    const int lbit = lane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile_g[2][WARP_WORDS];
    __shared__ alignas(16) uint32_t s_tile_u[2][WARP_WORDS];
    uint32_t* sg_w = s_tile_g[warp];
    uint32_t* su_w = s_tile_u[warp];

    const bool whole = c_whole_tile[1] && (K == 5120) && (W == TILE_W) && ((N & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(g_packed) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(u_packed) & 15u) == 0u);

    auto load_pair_chunk = [&](const uint32_t* gp, const uint32_t* up, int w_chunk, bool row_aligned16, bool keep_l2 = false) {
        if (aligned_u2) {
            if (row_aligned16) {
                if (lane < N_U4) {
                    const int idx = w_chunk + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    *reinterpret_cast<uint4*>(&sg_w[lane << 2]) = vg;
                    *reinterpret_cast<uint4*>(&su_w[lane << 2]) = vu;
                }
                if (lane == 0) {
                    const int tail = w_chunk + 4 * STEP_BITS;
                    sg_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ld_stream_u32(gp + tail)) : 0u;
                    su_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ld_stream_u32(up + tail)) : 0u;
                }
            } else {
                if (lane == 0) {
                    const uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(gp + w_chunk))) : make_uint2(0u, 0u);
                    const uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(up + w_chunk))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sg_w[0]) = lg;
                    *reinterpret_cast<uint2*>(&su_w[0]) = lu;
                }
                if (lane < N_U4) {
                    const int idx = w_chunk + 2 + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    const int sw = 2 + (lane << 2);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 0]) = make_uint2(vg.x, vg.y);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 2]) = make_uint2(vg.z, vg.w);
                    *reinterpret_cast<uint2*>(&su_w[sw + 0]) = make_uint2(vu.x, vu.y);
                    *reinterpret_cast<uint2*>(&su_w[sw + 2]) = make_uint2(vu.z, vu.w);
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 32 + lane;
                if (wi < CHUNK_WORDS) {
                    const int idx = w_chunk + wi;
                    sg_w[wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ld_stream_u32(gp + idx)) : 0u;
                    su_w[wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ld_stream_u32(up + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_outliers_lane0 = [&](int e, size_t er, int sl, float& vg, float& vu) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out == 4) {
                const float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + static_cast<size_t>(sl) * 4));
                const float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + static_cast<size_t>(sl) * 4));
                const uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                const uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.x));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.y));
                const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.x));
                const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.y));
                vg = fmaf(xg.x, g0.x, fmaf(xg.y, g0.y, fmaf(xg.z, g1.x, fmaf(xg.w, g1.y, vg))));
                vu = fmaf(xu.x, u0.x, fmaf(xu.y, u0.y, fmaf(xu.z, u1.x, fmaf(xu.w, u1.y, vu))));
            } else {
                const int tok = sl / topk;
                for (int oj = 0; oj < n_out; ++oj) {
                    const int cg = g_ocol ? __ldg(g_ocol + static_cast<size_t>(e) * n_out + oj) : -1;
                    const int cu = u_ocol ? __ldg(u_ocol + static_cast<size_t>(e) * n_out + oj) : -1;
                    if (cg >= 0) vg = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                    if (cu >= 0) vu = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                }
            }
        }
    };

    const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 4 : 2) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        const int grp  = tidx / n_tiles;
        const int nt   = tidx - grp * n_tiles;
        const int row0 = nt * 2;
        const int e    = __ldg(grp_exp + grp);
        const int cnt  = __ldg(grp_cnt + grp);

        if (whole) {
            const size_t base_w = (static_cast<size_t>(e) * N + row0) * TILE_W;
            const uint4* g4 = reinterpret_cast<const uint4*>(g_packed + base_w);
            const uint4* u4 = reinterpret_cast<const uint4*>(u_packed + base_w);
            constexpr int TOTAL_U4 = TILE_W >> 1; // 2 * TILE_W / 4 = exact integer!
            for (int u = lane; u < TOTAL_U4; u += 32) {
                reinterpret_cast<uint4*>(sg_w)[u] = ld_stream_u4(g4 + u);
                reinterpret_cast<uint4*>(su_w)[u] = ld_stream_u4(u4 + u);
            }
            __syncwarp();
        }

        if (whole && cnt == 1) {
            const int sl = __ldg(grp_slots + grp * 16);
            const int xi = x_per_route ? sl : (sl / topk);
            const float xsc = __ldg(x_sc + xi);
            const float xb  = __ldg(x_bias + xi);
            const __half2* xh = x_h2 + static_cast<size_t>(xi) * (K >> 1);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                __half2 gh0 = __floats2half2_rn(0.0f, 0.0f), uh0 = __floats2half2_rn(0.0f, 0.0f);
                __half2 gh1 = __floats2half2_rn(0.0f, 0.0f), uh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int g8 = g8_chunk + sub * 32 + lane;
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);

                    const int sw0 = w_chunk + sub * STEP_BITS + lwi;
                    {
                        const uint32_t gw0 = sg_w[sw0];
                        const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                        const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), x0, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh0);

                        const uint32_t uw0 = su_w[sw0];
                        const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                        const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), x0, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh0);
                    }
                    {
                        const uint32_t gw0 = sg_w[TILE_W + sw0];
                        const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[TILE_W + sw0 + 1] : 0u;
                        const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), x0, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh1);

                        const uint32_t uw0 = su_w[TILE_W + sw0];
                        const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[TILE_W + sw0 + 1] : 0u;
                        const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), x0, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh1);
                    }
                }
                const float2 fg0 = __half22float2(gh0), fu0 = __half22float2(uh0);
                const float2 fg1 = __half22float2(gh1), fu1 = __half22float2(uh1);
                ag0 += fg0.x + fg0.y; au0 += fu0.x + fu0.y;
                ag1 += fg1.x + fg1.y; au1 += fu1.x + fu1.y;
            }
            const size_t er0 = static_cast<size_t>(e) * N + row0;
            ag0 = (warp_sum(ag0) * xsc + xb) * __ldg(g_scale + er0);
            au0 = (warp_sum(au0) * xsc + xb) * __ldg(u_scale + er0);
            ag1 = (warp_sum(ag1) * xsc + xb) * __ldg(g_scale + er0 + 1);
            au1 = (warp_sum(au1) * xsc + xb) * __ldg(u_scale + er0 + 1);
            if (lane == 0) {
                apply_outliers_lane0(e, er0,     sl, ag0, au0);
                apply_outliers_lane0(e, er0 + 1, sl, ag1, au1);
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(sl) * N + row0) =
                    __floats2bfloat162_rn(ds_swiglu(ag0, au0, swiglu_limit), ds_swiglu(ag1, au1, swiglu_limit));
            }
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                const int row = row0 + rr;
                if (row >= N) continue;
                const size_t er = static_cast<size_t>(e) * N + row;
                const uint32_t* gp = g_packed + er * W;
                const uint32_t* up = u_packed + er * W;
                const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                           ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
                const float gs = __ldg(g_scale + er), us = __ldg(u_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4], xis[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        xis[c] = x_per_route ? sls[c] : (sls[c] / topk);
                    }
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                        const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                        if (!whole) load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
                        const int br = whole ? (rr * TILE_W + w_chunk) : 0;
                        __half2 gh[4], uh[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            gh[c] = __floats2half2_rn(0.0f, 0.0f);
                            uh[c] = __floats2half2_rn(0.0f, 0.0f);
                        }
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (g8_chunk + sub * 32 >= n_groups8) break;
                            const int g8 = g8_chunk + sub * 32 + lane;
                            if (g8 < n_groups8) {
                                const int sw0 = br + sub * STEP_BITS + lwi;
                                const uint32_t gw0 = sg_w[sw0];
                                const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                                const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                                const __half2 g0 = decode_trellis_raw_h2<MULT>( gb         & 0xFFFu);
                                const __half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                                const __half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                                const __half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                                const uint32_t uw0 = su_w[sw0];
                                const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                                const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                                const __half2 u0 = decode_trellis_raw_h2<MULT>( ub         & 0xFFFu);
                                const __half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                                const __half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                                const __half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            x_h2 + static_cast<size_t>(xis[c]) * (K >> 1) + g8 * 4));
                                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                                        gh[c] = __hfma2(g0, x0, gh[c]); gh[c] = __hfma2(g1, x1, gh[c]);
                                        gh[c] = __hfma2(g2, x2, gh[c]); gh[c] = __hfma2(g3, x3, gh[c]);
                                        uh[c] = __hfma2(u0, x0, uh[c]); uh[c] = __hfma2(u1, x1, uh[c]);
                                        uh[c] = __hfma2(u2, x2, uh[c]); uh[c] = __hfma2(u3, x3, uh[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 fg = __half22float2(gh[c]);
                                const float2 fu = __half22float2(uh[c]);
                                ag[c] += fg.x + fg.y;
                                au[c] += fu.x + fu.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const float xsc = __ldg(x_sc + xis[c]);
                            const float xb  = __ldg(x_bias + xis[c]);
                            float vg = (warp_sum(ag[c]) * xsc + xb) * gs;
                            float vu = (warp_sum(au[c]) * xsc + xb) * us;
                            if (lane == 0) {
                                apply_outliers_lane0(e, er, sls[c], vg, vu);
                                mid_out[static_cast<size_t>(sls[c]) * N + row] = __float2bfloat16(ds_swiglu(vg, vu, swiglu_limit));
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

// ============================================================================
// 4. WAVE D3/D4: ZERO-__syncthreads() WARP-INDEPENDENT 4-ROW mid_h2-REUSE JANGT DOWN
//    - 64 threads/CTA (2 independent warps, 0 __syncthreads() ever!), 12 CTAs/SM = 24 warps/SM, 0 spills!
//    - Each warp owns 8 contiguous rows in private SMEM, loaded via 512B coalesced uint4 bursts!
//    - Each 16-lane sub-warp computes 4 rows per tile, loading mid_h2 uint4 ONCE -> 4x less L1/LSU traffic!
//    - Batched atomicAdd cuts global atomic contention 2x on M>1!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, (STEP_BITS <= 12) ? (HAS_OUTLIERS ? 10 : 12) : ((STEP_BITS <= 16) ? 8 : 6)) k_jangt_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const float* __restrict__ mid_bias,           // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const float* __restrict__ pre_xout_dn,        // optional [routes, 4]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int W, int n_out
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS  = 2 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;
    constexpr int N_U2         = STEP_BITS;
    constexpr int N_LD2        = (N_U2 + 15) >> 4;
    constexpr int N_LD         = (CHUNK_WORDS + 15) >> 4;
    constexpr int SUB_WORDS    = STEP_BITS >> 1;
    constexpr int TILE_W_1152  = (STEP_BITS * 144) / 32 + 2;
    constexpr int TILE_W_2304  = (STEP_BITS * 288) / 32 + 2;
    constexpr int WARP_WORDS   = 8 * (TILE_W_2304 > CHUNK_STRIDE ? TILE_W_2304 : CHUNK_STRIDE);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;                   // 0..1 (100% independent!)
    const int lane  = tid & 31;
    const int sub   = lane >> 4;                  // 0..1 (2 sub-warps per warp -> 4 rows each!)
    const int slane = lane & 15;                  // 0..15
    const int wid   = static_cast<int>(blockIdx.x) * 2 + warp;
    const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
    const int n_tiles = (N + 7) >> 3;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;
    const int lbit = slane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile[2][WARP_WORDS];
    uint32_t* sw = s_tile[warp];
    uint32_t (*s_w_sub)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(sw);

    const bool whole = c_whole_tile[0] &&
                       ((K == 1152 && W == TILE_W_1152) || (K == 2304 && W == TILE_W_2304)) &&
                       ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_packed) & 15u) == 0u);

    auto load_chunk = [&](const uint32_t* dp, int g8_chunk, bool keep_l2 = false) {
        const int w_chunk   = (g8_chunk >> 5) * STEP_BITS;
        const int rem_g8    = min(64, n_groups8 - g8_chunk);
        const int rem_words = (rem_g8 * STEP_BITS) >> 5;
        const int rem_u2    = rem_words >> 1;
        if (aligned_u2) {
#pragma unroll
            for (int it = 0; it < N_LD2; ++it) {
                const int u2i = it * 16 + slane;
                if (u2i < rem_u2) {
                    const int idx = w_chunk + (u2i << 1);
                    const uint2 v = (idx + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(dp + idx)) : ld_stream_u2(reinterpret_cast<const uint2*>(dp + idx))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_w_sub[sub][u2i << 1]) = v;
                }
            }
            if (slane == 0) {
                const int tail = w_chunk + rem_words;
                s_w_sub[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ld_stream_u32(dp + tail)) : 0u;
            }
        } else {
            const int lim_w = rem_words + 1;
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 16 + slane;
                if (wi < lim_w) {
                    const int idx = w_chunk + wi;
                    s_w_sub[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ld_stream_u32(dp + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_dn_outliers_slane0 = [&](int e, size_t er, int sl, float& val) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_dn != nullptr && n_out == 4) {
                const float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + static_cast<size_t>(sl) * 4));
                const uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&dw2.x));
                const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&dw2.y));
                val = fmaf(xd.x, d0.x, fmaf(xd.y, d0.y, fmaf(xd.z, d1.x, fmaf(xd.w, d1.y, val))));
            } else {
                for (int oj = 0; oj < n_out; ++oj) {
                    const int col = d_ocol ? __ldg(d_ocol + static_cast<size_t>(e) * n_out + oj) : -1;
                    if (col >= 0) val = fmaf(__bfloat162float(__ldg(mid_raw + static_cast<size_t>(sl) * K + col)), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                }
            }
        }
    };

    const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        const int grp  = tidx / n_tiles;
        const int nt   = tidx - grp * n_tiles;
        const int row0 = nt * 8;
        const int e    = __ldg(grp_exp + grp);
        const int cnt  = __ldg(grp_cnt + grp);

        if (whole) {
            const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + (static_cast<size_t>(e) * N + row0) * W);
            const int total_u4 = 2 * W;           // 8 * W / 4 = 2 * W exact!
            for (int u = lane; u < total_u4; u += 32) reinterpret_cast<uint4*>(sw)[u] = ld_stream_u4(t4 + u);
            __syncwarp();
        }

        if (whole && cnt == 1) {
            const int sl = __ldg(grp_slots + grp * 16);
            const float xsc = __ldg(mid_sc + sl);
            const float xb  = __ldg(mid_bias + sl);
            const __half2* xh = mid_h2 + static_cast<size_t>(sl) * (K >> 1);
            const int r_base = sub * 4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                const int br0 = (r_base + 0) * W + w_chunk;
                const int br1 = (r_base + 1) * W + w_chunk;
                const int br2 = (r_base + 2) * W + w_chunk;
                const int br3 = (r_base + 3) * W + w_chunk;
                __half2 ah0 = __floats2half2_rn(0.0f, 0.0f);
                __half2 ah1 = __floats2half2_rn(0.0f, 0.0f);
                __half2 ah2 = __floats2half2_rn(0.0f, 0.0f);
                __half2 ah3 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sk = 0; sk < 4; ++sk) {
                    if (g8_chunk + sk * 16 >= n_groups8) break;
                    const int g8 = g8_chunk + sk * 16 + slane;
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                    const int sw0 = sk * SUB_WORDS + lwi;
                    auto acc_row = [&](int br, __half2& ah) {
                        const uint32_t w0 = sw[br + sw0];
                        const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                        const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), x0, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), x1, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), x2, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), x3, ah);
                    };
                    acc_row(br0, ah0);
                    acc_row(br1, ah1);
                    acc_row(br2, ah2);
                    acc_row(br3, ah3);
                }
                const float2 f0 = __half22float2(ah0), f1 = __half22float2(ah1);
                const float2 f2 = __half22float2(ah2), f3 = __half22float2(ah3);
                a0 += f0.x + f0.y; a1 += f1.x + f1.y;
                a2 += f2.x + f2.y; a3 += f3.x + f3.y;
            }
            auto red16 = [](float v) -> float {
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                return v;
            };
            const int r_out = row0 + r_base;
            const size_t er0 = static_cast<size_t>(e) * N + r_out;
            a0 = (red16(a0) * xsc + xb) * __ldg(d_scale + er0 + 0);
            a1 = (red16(a1) * xsc + xb) * __ldg(d_scale + er0 + 1);
            a2 = (red16(a2) * xsc + xb) * __ldg(d_scale + er0 + 2);
            a3 = (red16(a3) * xsc + xb) * __ldg(d_scale + er0 + 3);
            if (slane == 0) {
                apply_dn_outliers_slane0(e, er0 + 0, sl, a0);
                apply_dn_outliers_slane0(e, er0 + 1, sl, a1);
                apply_dn_outliers_slane0(e, er0 + 2, sl, a2);
                apply_dn_outliers_slane0(e, er0 + 3, sl, a3);
                const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
                const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
                *reinterpret_cast<uint2*>(down_slot_out + static_cast<size_t>(sl) * N + r_out) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
            }
        } else {
            const int r_base = sub * 4;
#pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                const int row = row0 + r_base + rr;
                if (row >= N) continue;
                const size_t er = static_cast<size_t>(e) * N + row;
                const uint32_t* dp = d_packed + er * W;
                const float ds = __ldg(d_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                        if (!whole) load_chunk(dp, g8_chunk, keep_l2);
                        const int br = whole ? ((r_base + rr) * W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                        __half2 ah[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            if (g8_chunk + sk * 16 >= n_groups8) break;
                            const int g8 = g8_chunk + sk * 16 + slane;
                            if (g8 < n_groups8) {
                                const int sw0 = sk * SUB_WORDS + lwi;
                                const uint32_t w0 = sw[br + sw0];
                                const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                                const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                                const __half2 v0 = decode_trellis_raw_h2<MULT>( b         & 0xFFFu);
                                const __half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                                const __half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                                const __half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + g8 * 4));
                                        ah[c] = __hfma2(v0, *reinterpret_cast<const __half2*>(&xv.x), ah[c]);
                                        ah[c] = __hfma2(v1, *reinterpret_cast<const __half2*>(&xv.y), ah[c]);
                                        ah[c] = __hfma2(v2, *reinterpret_cast<const __half2*>(&xv.z), ah[c]);
                                        ah[c] = __hfma2(v3, *reinterpret_cast<const __half2*>(&xv.w), ah[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 f = __half22float2(ah[c]);
                                acc[c] += f.x + f.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const int sl = sls[c];
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 8);
                            v += __shfl_xor_sync(0xffffffffu, v, 4);
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            v = (v * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                            if (slane == 0) {
                                apply_dn_outliers_slane0(e, er, sl, v);
                                down_slot_out[static_cast<size_t>(sl) * N + row] = __float2bfloat16(v);
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

// ============================================================================
// 5. WAVE-D4: ZERO-__syncthreads() WARP-INDEPENDENT 64t JANGH (jh2/3/4) DOWN_PROJ
//    - 64 threads/CTA (2 independent warps, 0 __syncthreads() in loop!), up to 10 CTAs/SM = 20 warps/SM!
//    - 8 contiguous rows/warp in private SMEM via 512B coalesced uint4 bursts + 4-lane sub-warp SMEM LUT!
//    - Batched atomicAdd(d_tile_ctr, t_batch) -> 2x less atomic contention on M>1!
// ============================================================================
template <int BITS>
__device__ __forceinline__ __half2 decode_jangh_pair_h2(uint32_t pair_bits, __half2 h_sub, __half2 h_a, __half2 h_b) {
    uint32_t raw;
    if constexpr (BITS == 4) {
        raw = ((pair_bits << 1) & 0x0000001Eu) | ((pair_bits << 13) & 0x001E0000u) | 0x60006000u;
    } else if constexpr (BITS == 3) {
        raw = ((pair_bits << 1) & 0x0000000Eu) | ((pair_bits << 14) & 0x000E0000u) | 0x60006000u;
    } else {
        raw = ((pair_bits << 1) & 0x00000006u) | ((pair_bits << 15) & 0x00060000u) | 0x60006000u;
    }
    const __half2 u = __hsub2(*reinterpret_cast<const __half2*>(&raw), h_sub);
    return __hmul2(u, __hfma2(__hmul2(u, u), h_b, h_a));
}

template <int BITS>
__global__ void __launch_bounds__(64, (BITS == 2) ? 10 : 8) k_jangh_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,             // optional [1] dynamic persistent work-stealing counter
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int ROWS_WARP   = 8;
    constexpr int STAGE_PCS   = (BITS == 2) ? 72 : 36;
    constexpr int STAGE_W     = STAGE_PCS * BITS;       // 144 (jh2), 108 (jh3), 144 (jh4) words/row!
    const int tid       = threadIdx.x;                  // 0..63
    const int warp      = tid >> 5;                     // 0..1 (100% independent in loop!)
    const int lane      = tid & 31;                     // 0..31
    const int r_in_warp = lane >> 2;                    // 0..7
    const int slane     = lane & 3;                     // 0..3
    const int wid       = static_cast<int>(blockIdx.x) * 2 + warp;
    const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
    const int n_tiles   = (N + ROWS_WARP - 1) / ROWS_WARP;
    const int total_tiles = n_grp * n_tiles;
    const int pieces    = K >> 5;                       // 36 (TP=2) or 72 (TP=1)
    const int row_words = pieces * BITS;

    constexpr float kSubF = (BITS == 2) ? 513.5f : ((BITS == 3) ? 515.5f : 519.5f);
    constexpr float kAF   = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
    constexpr float kBF   = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
    const __half2 h_sub = __floats2half2_rn(kSubF, kSubF);
    const __half2 h_a   = __floats2half2_rn(kAF,   kAF);
    const __half2 h_b   = __floats2half2_rn(kBF,   kBF);

    __shared__ alignas(16) uint32_t s_w[2][ROWS_WARP * STAGE_W]; // 9.0 KiB (jh2/4) / 6.75 KiB (jh3) -> 8..10 CTAs/SM!
    __shared__ alignas(16) __half2  s_lut[1 << (2 * BITS)];      // 64B / 256B / 1 KiB!

    if constexpr (BITS == 2) {
        if (tid < 16) s_lut[tid] = decode_jangh_pair_h2<2>(static_cast<uint32_t>(tid), h_sub, h_a, h_b);
    } else if constexpr (BITS == 3) {
        s_lut[tid] = decode_jangh_pair_h2<3>(static_cast<uint32_t>(tid), h_sub, h_a, h_b);
    } else {
        s_lut[tid]       = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid),       h_sub, h_a, h_b);
        s_lut[tid +  64] = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid +  64), h_sub, h_a, h_b);
        s_lut[tid + 128] = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid + 128), h_sub, h_a, h_b);
        s_lut[tid + 192] = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid + 192), h_sub, h_a, h_b);
    }
    __syncthreads();

    uint32_t* sw_w = s_w[warp];
    const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int warp_row0 = nt * ROWS_WARP;
        const int row = warp_row0 + r_in_warp;
        const int safe_row = min(row, N - 1);
        const int e = __ldg(grp_exp + grp);
        const int cnt = __ldg(grp_cnt + grp);

        {
            const size_t er = static_cast<size_t>(e) * N + safe_row;
            const uint32_t* wr = tq2_packed + er * row_words;
            const float rsc = __half2float(__ldg(tq2_scales + er));
            const bool full_row_smem = ((pieces == 36) || (BITS == 2 && pieces == 72)) &&
                                       (warp_row0 + ROWS_WARP - 1 < N) && ((row_words & 3) == 0);
            const bool chunk36_smem  = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N);

            // Load ALL 8 contiguous rows of this warp in 100% 32-lane 512B coalesced uint4 bursts!
            if (full_row_smem) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    tq2_packed + (static_cast<size_t>(e) * N + warp_row0) * row_words);
                uint4* sp4 = reinterpret_cast<uint4*>(sw_w);
                const int total_u4 = (ROWS_WARP * row_words) >> 2;
                for (int u = lane; u < total_u4; u += 32) {
                    sp4[u] = ld_stream_u4(wp4 + u);
                }
                __syncwarp();
            }

            auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
                if constexpr (BITS >= 3) {
                    if (chunk36_smem) {
                        constexpr int ROW_U4 = (36 * BITS) >> 2;
                        const uint32_t* base_e = tq2_packed + (static_cast<size_t>(e) * N + warp_row0) * row_words + pc_chunk * BITS;
#pragma unroll
                        for (int r = 0; r < ROWS_WARP; ++r) {
                            const uint4* rp4 = reinterpret_cast<const uint4*>(base_e + static_cast<size_t>(r) * row_words);
                            uint4* dp4 = reinterpret_cast<uint4*>(sw_w + r * STAGE_W);
#pragma unroll
                            for (int u = lane; u < ROW_U4; u += 32) {
                                dp4[u] = keep_l2 ? __ldg(rp4 + u) : ld_stream_u4(rp4 + u);
                            }
                        }
                        __syncwarp();
                    }
                }
            };

            const int smem_row_stride = full_row_smem ? row_words : STAGE_W;
            auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                if constexpr (BITS == 2) {
                    if (full_row_smem) {
                        const uint2 wv = *reinterpret_cast<const uint2*>(sw_w + r_in_warp * smem_row_stride + pc * 2);
                        w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                    } else {
                        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wr + pc * 2));
                        w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                    }
                } else if constexpr (BITS == 3) {
                    if (full_row_smem || chunk36_smem) {
                        const uint32_t* sp = sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 3;
                        w0 = sp[0]; w1 = sp[1]; w2 = sp[2]; w3 = 0u;
                    } else {
                        w0 = __ldg(wr + pc * 3 + 0);
                        w1 = __ldg(wr + pc * 3 + 1);
                        w2 = __ldg(wr + pc * 3 + 2);
                        w3 = 0u;
                    }
                } else {
                    uint4 wv;
                    if (full_row_smem || chunk36_smem) {
                        wv = *reinterpret_cast<const uint4*>(sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 4);
                    } else {
                        wv = __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                    }
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
            };
            auto lut_q = [&](int q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                             __half2& p0, __half2& p1, __half2& p2, __half2& p3) {
                if constexpr (BITS == 2) {
                    const uint32_t ww = (q < 2) ? w0 : w1;
                    const uint32_t hw = (q & 1) ? (ww >> 16) : ww;
                    p0 = s_lut[ hw        & 15u];
                    p1 = s_lut[(hw >>  4) & 15u];
                    p2 = s_lut[(hw >>  8) & 15u];
                    p3 = s_lut[(hw >> 12) & 15u];
                } else if constexpr (BITS == 3) {
                    if (q == 0) {
                        p0 = s_lut[ w0        & 63u];
                        p1 = s_lut[(w0 >>  6) & 63u];
                        p2 = s_lut[(w0 >> 12) & 63u];
                        p3 = s_lut[(w0 >> 18) & 63u];
                    } else if (q == 1) {
                        p0 = s_lut[(w0 >> 24) & 63u];
                        p1 = s_lut[fshr_u32(w0, w1, 30) & 63u];
                        p2 = s_lut[(w1 >>  4) & 63u];
                        p3 = s_lut[(w1 >> 10) & 63u];
                    } else if (q == 2) {
                        p0 = s_lut[(w1 >> 16) & 63u];
                        p1 = s_lut[(w1 >> 22) & 63u];
                        p2 = s_lut[fshr_u32(w1, w2, 28) & 63u];
                        p3 = s_lut[(w2 >>  2) & 63u];
                    } else {
                        p0 = s_lut[(w2 >>  8) & 63u];
                        p1 = s_lut[(w2 >> 14) & 63u];
                        p2 = s_lut[(w2 >> 20) & 63u];
                        p3 = s_lut[(w2 >> 26) & 63u];
                    }
                } else {
                    const uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                    p0 = s_lut[ ww        & 255u];
                    p1 = s_lut[(ww >>  8) & 255u];
                    p2 = s_lut[(ww >> 16) & 255u];
                    p3 = s_lut[ ww >> 24        ];
                }
            };

            const int chunk_step = (BITS == 2) ? 72 : 36;
            if (cnt == 1) {
                const int sl0 = __ldg(grp_slots + grp * 16);
                const float xsc0 = __ldg(mid_sc + sl0);
                const __half2* xbase = mid_h2 + static_cast<size_t>(sl0) * (K >> 1);
                float acc0 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    const int chunk_end = min(pieces, pc_chunk + chunk_step);
                    for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                        const int pc = pc0 + slane;
                        uint32_t w0, w1, w2, w3;
                        load_w(pc, pc_chunk, w0, w1, w2, w3);
                        const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                        __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            __half2 p0, p1, p2, p3;
                            lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                            const uint4 xv = __ldg(xp + q);
                            sum_h = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                            sum_h = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                            sum_h = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                            sum_h = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                        }
                        const float2 f = __half22float2(sum_h);
                        acc0 += f.x + f.y;
                    }
                    if (chunk36_smem) __syncwarp();
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(acc0 * rsc * xsc0);
            } else if (cnt == 2) {
                const int sl0 = __ldg(grp_slots + grp * 16 + 0);
                const int sl1 = __ldg(grp_slots + grp * 16 + 1);
                const __half2* xb0 = mid_h2 + static_cast<size_t>(sl0) * (K >> 1);
                const __half2* xb1 = mid_h2 + static_cast<size_t>(sl1) * (K >> 1);
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    const int chunk_end = min(pieces, pc_chunk + chunk_step);
                    for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                        const int pc = pc0 + slane;
                        uint32_t w0, w1, w2, w3;
                        load_w(pc, pc_chunk, w0, w1, w2, w3);
                        const uint4* xp0 = reinterpret_cast<const uint4*>(xb0 + pc * 16);
                        const uint4* xp1 = reinterpret_cast<const uint4*>(xb1 + pc * 16);
                        __half2 sh0 = __floats2half2_rn(0.0f, 0.0f);
                        __half2 sh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            __half2 p0, p1, p2, p3;
                            lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                            const uint4 xv0 = __ldg(xp0 + q);
                            const uint4 xv1 = __ldg(xp1 + q);
                            sh0 = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv0.x), sh0);
                            sh0 = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv0.y), sh0);
                            sh0 = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv0.z), sh0);
                            sh0 = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv0.w), sh0);
                            sh1 = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv1.x), sh1);
                            sh1 = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv1.y), sh1);
                            sh1 = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv1.z), sh1);
                            sh1 = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv1.w), sh1);
                        }
                        const float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                        acc0 += f0.x + f0.y;
                        acc1 += f1.x + f1.y;
                    }
                    if (chunk36_smem) __syncwarp();
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                if (slane == 0 && row < N) {
                    down_slot_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(acc0 * rsc * __ldg(mid_sc + sl0));
                    down_slot_out[static_cast<size_t>(sl1) * N + row] = __float2bfloat16(acc1 * rsc * __ldg(mid_sc + sl1));
                }
            } else {
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4];
                    const __half2* xb[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        xb[c]  = (c < c_rem) ? (mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1)) : nullptr;
                    }
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                        if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                        const int chunk_end = min(pieces, pc_chunk + chunk_step);
                        for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                            const int pc = pc0 + slane;
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            __half2 sh[4] = {__floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f),
                                             __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f)};
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                __half2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb[c] + pc * 16) + q);
                                        sh[c] = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv.x), sh[c]);
                                        sh[c] = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv.y), sh[c]);
                                        sh[c] = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv.z), sh[c]);
                                        sh[c] = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv.w), sh[c]);
                                    }
                                }
                            }
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < c_rem) {
                                    const float2 f = __half22float2(sh[c]);
                                    acc[c] += f.x + f.y;
                                }
                            }
                        }
                        if (chunk36_smem) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(sls[c]) * N + row] = __float2bfloat16(v * rsc * __ldg(mid_sc + sls[c]));
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const float* pre_xout_g, const float* pre_xout_u,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair decode", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_down_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const float* mid_bias, const __nv_bfloat16* mid_raw,
    const float* pre_xout_dn,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& down, __nv_bfloat16* slot_out
) {
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 3: k_jangt_down_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 4: k_jangt_down_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 5: k_jangt_down_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 6: k_jangt_down_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down decode", bits_x2);
    }
}

// ============================================================================
// 8. NATIVE BLACKWELL sm_120a / sm_121a OCP MXFP4 (E2M1 x2 + 1x32 UE8M0)
//    MoE KERNELS (Decode M=1, Grouped Verify M=2..48, Bucketed TC Prefill M>16)
//    - Uses identical hardware QMMA.SF (`f32.e4m3.e2m1.f32.ue8m0`) in exact
//      ascending K-block order across ALL batch sizes -> 100% 0-ULP invariance!
//    - Zero register spills on BOTH sm_120a (RTX PRO) and sm_121a (DGX Spark)!
// ============================================================================
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16832_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint8_t mxfp4_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

// Fused lo16/hi16 select + 4-nibble E2M1 unpack (perm_sel = (t & 1) ? 0x3322u : 0x1100u)
__device__ __forceinline__ uint32_t mxfp4_unpack4_b8_sel(uint32_t word32, uint32_t perm_sel) {
    const uint32_t p = __byte_perm(word32, 0u, perm_sel);
    return ((p & 0x000F000Fu) << 2) | ((p >> 2) & 0x3C003C00u);
}

// Zero-bank-conflict XOR swizzles for MXFP4 prefill SMEM tiles (0 bytes padding!)
__device__ __forceinline__ int swz_mxfp4_a(int r, int c16) {
    return (c16 ^ ((r >> 1) & 3)) << 2;
}
__device__ __forceinline__ int swz_mxfp4_b(int rn, int c16) {
    return (c16 ^ ((rn >> 2) & 1)) << 2;
}

// Alignment-safe 4-byte UE8M0 scale loader (handles K=576 odd rows with 2B alignment and kb_rem=2 tail!)
__device__ __forceinline__ uint32_t mxfp4_load_sc4(
    const uint8_t* ptr, int kb0, int kb_rem, bool aligned4
) {
    if (!ptr) return 0x7F7F7F7Fu;
    if (kb_rem == 4 && aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr + kb0));
    }
    if (kb_rem == 4 && ((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u)) {
        const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0)));
        const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0 + 2)));
        return lo | (hi << 16);
    }
    if (kb_rem == 2 && ((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u)) {
        return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0)));
    }
    uint32_t v = 0x7F7F7F7Fu;
    if (kb_rem >= 1) v = (v & 0xFFFFFF00u) | static_cast<uint32_t>(__ldg(ptr + kb0 + 0));
    if (kb_rem >= 2) v = (v & 0xFFFF00FFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 1)) << 8);
    if (kb_rem >= 3) v = (v & 0xFF00FFFFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 2)) << 16);
    if (kb_rem >= 4) v = (v & 0x00FFFFFFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 3)) << 24);
    return v;
}

// Vectorized 4-lane sub-warp BF16 -> OCP MXFP8 (E4M3 + 1x32 UE8M0) activation quantizer
// Matches ds41j_mxfp8.cu & official 1214 act_quant (amax = max(amax, 1e-4f)) bit-for-bit!
__global__ void __launch_bounds__(256, 4) k_mxfp4_quant_bf16_to_e4m3_ue8m0(
    const __nv_bfloat16* __restrict__ x,          // [rows, K]
    uint8_t* __restrict__ out_fp8,                // [rows, K]
    uint8_t* __restrict__ out_sc,                 // [rows, K/32]
    int rows, int K
) {
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    const int K_blk  = K >> 5;
    if (blk_id >= rows * K_blk) return;

    const int r  = blk_id / K_blk;
    const int kb = blk_id - r * K_blk;
    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + base));

    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q8(fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f));
        q[i] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    uint2 out2;
    out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
             (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
             (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
}

// Native MXFP4 Gate+Up+SwiGLU Decode/Verify TC Megakernel (64 threads: Warp 0 = Gate 8 rows, Warp 1 = Up 8 rows)
//   - Mode == 1: Direct M==1 (`dim3(N>>3, routes)`, 2.3 KiB s_w, 128B full-cache-line 2x-MLP K_STEP=256 prefetch, 16 CTAs/SM!)
//   - Mode == 0: Grouped Verify M=2..48 (`cnt == 1` zero-s_x zero-barrier fast path + `cnt >= 2` s_x path -> 247+ GB/s!)
template <int Mode>
__global__ void __launch_bounds__(64, (Mode == 1) ? 16 : 12) k_mxfp4_pair_swiglu_tc(
    const uint8_t* __restrict__ x_fp8,            // [M, K] E4M3
    const uint8_t* __restrict__ x_sc,             // [M, K/32] UE8M0
    const int32_t* __restrict__ topk_ids,         // Mode==1: [routes]
    const int32_t* __restrict__ grp_exp,          // Mode==0: [n_grp]
    const int32_t* __restrict__ grp_cnt,          // Mode==0: [n_grp]
    const int32_t* __restrict__ grp_slots,        // Mode==0: [n_grp * 16]
    const int32_t* __restrict__ d_num_grps,       // Mode==0: [1]
    int32_t* __restrict__ d_tile_ctr,             // Mode==0: optional dynamic tile counter
    const uint8_t* __restrict__ g_w,              // [E, N, K/2]
    const uint8_t* __restrict__ g_sc,             // [E, N, K/32]
    const uint8_t* __restrict__ u_w,              // [E, N, K/2]
    const uint8_t* __restrict__ u_sc,             // [E, N, K/32]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int routes, int topk, float swiglu_limit
) {
    constexpr bool IsDirect = (Mode == 1);
    const int n_rb = N >> 3;
    const int n_grp = IsDirect ? routes : d_num_grps[0];
    if (n_grp <= 0) return;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t s_w[IsDirect ? 2 : 1][IsDirect ? 8 : 1][IsDirect ? 36 : 1]; // 2,304 B (Mode==1)
    alignas(16) __shared__ uint32_t s_x[IsDirect ? 1 : 2][IsDirect ? 1 : 16][IsDirect ? 1 : 36]; // 4,608 B (Mode==0)
    __shared__ uint32_t s_xsc[IsDirect ? 1 : 2][IsDirect ? 1 : 16];             // 128 B
    __shared__ float    s_gate[IsDirect ? 1 : 16][10];                          // 40 B or 640 B (0 bank conflicts!)
    __shared__ int32_t  s_slots[IsDirect ? 1 : 16];
    __shared__ int32_t  s_xrows[IsDirect ? 1 : 16];
    __shared__ int      s_tidx;

    const int tid  = threadIdx.x;                 // 0..63
    const int warp = tid >> 5;                    // 0 = Gate, 1 = Up
    const int lane = tid & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_blk  = K >> 5;

    const uint8_t* w_base  = (warp == 0) ? g_w  : u_w;
    const uint8_t* sc_base = (warp == 0) ? g_sc : u_sc;

    int tidx = 0;
    if constexpr (IsDirect) {
        if (static_cast<int>(blockIdx.x) >= n_rb || static_cast<int>(blockIdx.y) >= routes) return;
        tidx = static_cast<int>(blockIdx.y) * n_rb + static_cast<int>(blockIdx.x);
    } else if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    auto shfl_unpack_b = [&](uint4 wv, int C, uint32_t& b0, uint32_t& b1) {
        const int src_lane = (g << 2) | C;
        const uint32_t ux = __shfl_sync(0xffffffffu, wv.x, src_lane);
        const uint32_t uy = __shfl_sync(0xffffffffu, wv.y, src_lane);
        const uint32_t uz = __shfl_sync(0xffffffffu, wv.z, src_lane);
        const uint32_t uw = __shfl_sync(0xffffffffu, wv.w, src_lane);
        const uint32_t p0 = (t < 2) ? ux : uy;
        const uint32_t p1 = (t < 2) ? uz : uw;
        b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
        b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
    };

    while (tidx < total_tiles) {
        const int grp  = IsDirect ? static_cast<int>(blockIdx.y) : (tidx / n_rb);
        const int rb   = IsDirect ? static_cast<int>(blockIdx.x) : (tidx - grp * n_rb);
        const int row0 = rb * 8;
        const int e    = IsDirect ? topk_ids[grp] : grp_exp[grp];
        const int cnt  = IsDirect ? 1 : grp_cnt[grp];

        const size_t er = static_cast<size_t>(e) * N + row0 + g;
        const uint8_t* w_row  = w_base  + er * K_half;
        const uint8_t* sc_row = (t == 0) ? (sc_base + er * K_blk) : nullptr;
        const bool w_sc_al4   = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);
        const int col0 = row0 + t * 2;

        if constexpr (IsDirect) {
            const int r_ld = lane >> 3;           // 0..3
            const int c_ld = lane & 7;            // 0..7 (8 x 16B = 128B full cache line!)
            const uint8_t* w_grp  = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
            const uint8_t* w_ld0  = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1  = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
            const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
            const bool x_sc_al4   = ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s1.template operator()<0>();
                run_s1.template operator()<1>();
                run_s1.template operator()<2>();
                run_s1.template operator()<3>();
                run_s1.template operator()<4>();
                run_s1.template operator()<5>();
                run_s1.template operator()<6>();
                run_s1.template operator()<7>();
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (warp == 0 && g == 0) {
                s_gate[0][t * 2 + 0] = d0;
                s_gate[0][t * 2 + 1] = d1;
            }
            __syncthreads();
            if (warp == 1 && g == 0) {
                const float g0 = s_gate[0][t * 2 + 0];
                const float g1 = s_gate[0][t * 2 + 1];
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(grp) * N + col0) =
                    __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
            }
            break;
        } else if (cnt == 1) {
            // Wave 3C: Alias 2,304 B s_w1[2][8][36] onto unused s_x[2][16][36] (4,608 B) ->
            // 128B full-cache-line K_STEP=256 prefetch on 85%+ of 4x Native speculative verify experts!
            const int slot0 = grp_slots[grp * 16];
            const int xrow0 = slot0 / topk;
            const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8 + static_cast<size_t>(xrow0) * K);
            const uint8_t* x_sc_r = x_sc + static_cast<size_t>(xrow0) * K_blk;
            const bool x_sc_al4   = ((reinterpret_cast<uintptr_t>(x_sc_r) & 3u) == 0u);
            uint32_t (*s_w1)[8][36] = reinterpret_cast<uint32_t (*)[8][36]>(s_x);

            const int r_ld = lane >> 3;
            const int c_ld = lane & 7;
            const uint8_t* w_grp = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
            const uint8_t* w_ld0 = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1 = w_grp + static_cast<size_t>(r_ld + 4) * K_half;

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w1[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w1[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc_r, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc_r, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_c1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w1[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w1[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_c1.template operator()<0>();
                run_c1.template operator()<1>();
                run_c1.template operator()<2>();
                run_c1.template operator()<3>();
                run_c1.template operator()<4>();
                run_c1.template operator()<5>();
                run_c1.template operator()<6>();
                run_c1.template operator()<7>();
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (warp == 0 && g == 0) {
                s_gate[0][t * 2 + 0] = d0;
                s_gate[0][t * 2 + 1] = d1;
            }
            __syncthreads();
            if (warp == 1 && g == 0) {
                const float g0 = s_gate[0][t * 2 + 0];
                const float g1 = s_gate[0][t * 2 + 1];
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(slot0) * N + col0) =
                    __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
            }
        } else {
            if (tid < 16) {
                const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xrows[tid] = sl / topk;
            }
            __syncthreads();

            auto load_x_stage = [&](int st, int kb0) {
                const int kb_rem = min(4, K_blk - kb0);
                const int tot_u4 = cnt * 8;
                for (int idx = tid; idx < tot_u4; idx += 64) {
                    const int rm  = idx >> 3;
                    const int c16 = idx & 7;
                    const uint4 xv = (c16 < kb_rem * 2)
                        ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(s_xrows[rm]) * K + kb0 * 32) + c16)
                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = xv;
                }
                if (tid < 16) {
                    if (tid < cnt) {
                        const uint8_t* xp = x_sc + static_cast<size_t>(s_xrows[tid]) * K_blk;
                        s_xsc[st][tid] = mxfp4_load_sc4(xp, kb0, kb_rem, ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u));
                    } else {
                        s_xsc[st][tid] = 0x7F7F7F7Fu;
                    }
                }
            };

            load_x_stage(0, 0);
            __syncthreads();

            int kb_rem_cur = min(4, K_blk);
            uint4 wv_cur = (t < kb_rem_cur)
                ? ld_stream_u4(reinterpret_cast<const uint4*>(w_row + t * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_cur = mxfp4_load_sc4(sc_row, 0, kb_rem_cur, w_sc_al4);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int st = 0;

            for (int kb0 = 0; kb0 < K_blk; kb0 += 4) {
                const int kb_rem = min(4, K_blk - kb0);
                const bool has_next = (kb0 + 4 < K_blk);
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(4, K_blk - (kb0 + 4));
                    if (t < kb_rem_n) {
                        wv_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_row + (kb0 + 4) * 16 + t * 16));
                    }
                    sb_nxt = mxfp4_load_sc4(sc_row, kb0 + 4, kb_rem_n, w_sc_al4);
                    load_x_stage(st ^ 1, kb0 + 4);
                }
                const uint32_t sa = (t < 2) ? s_xsc[st][(t & 1) * 8 + g] : 0x7F7F7F7Fu;
                auto run_cm = [&]<int C>() {
                    if (C >= kb_rem) return;
                    uint32_t b0, b1;
                    shfl_unpack_b(wv_cur, C, b0, b1);
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < cnt) ? s_x[st][r0][C * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < cnt) ? s_x[st][r1][C * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < cnt) ? s_x[st][r0][C * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < cnt) ? s_x[st][r1][C * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb_cur);
                };
                run_cm.template operator()<0>();
                run_cm.template operator()<1>();
                run_cm.template operator()<2>();
                run_cm.template operator()<3>();
                wv_cur = wv_nxt;
                sb_cur = sb_nxt;
                if (has_next) {
                    __syncthreads();
                    st ^= 1;
                }
            }
            if (warp == 0) {
                if (g < cnt) {
                    s_gate[g][t * 2 + 0] = d0;
                    s_gate[g][t * 2 + 1] = d1;
                }
                if (g + 8 < cnt) {
                    s_gate[g + 8][t * 2 + 0] = d2;
                    s_gate[g + 8][t * 2 + 1] = d3;
                }
            }
            __syncthreads();
            if (warp == 1) {
                if (g < cnt) {
                    const float g0 = s_gate[g][t * 2 + 0];
                    const float g1 = s_gate[g][t * 2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(s_slots[g]) * N + col0) =
                        __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
                }
                if (g + 8 < cnt) {
                    const float g0 = s_gate[g + 8][t * 2 + 0];
                    const float g1 = s_gate[g + 8][t * 2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(s_slots[g + 8]) * N + col0) =
                        __floats2bfloat162_rn(ds_swiglu(g0, d2, swiglu_limit), ds_swiglu(g1, d3, swiglu_limit));
                }
            }
        }
        if constexpr (!IsDirect) {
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
}

// Native MXFP4 Down Decode/Verify TC Megakernel (Wave 3I: 128B full-line K_STEP=256 + 1..32 tokens/group!)
//   - Mode == 1: Direct M==1 (64t = 2 warps = BN=16, dim3(N>>4, routes), 2.3 KiB s_w, 128B full-line 2x-MLP prefetch, 16 CTAs/SM!)
//   - Mode == 0: Grouped Verify M=2..96 (Wave 3L: 256t = 8 warps = BN=64, 128B full-line K_STEP=256 on cnt=1..32 -> 2x fewer s_x loads & atomics!)
template <int Mode, int GRP_MAX = 32>
__global__ void __launch_bounds__((Mode == 1) ? 64 : 256, (Mode == 1) ? 16 : 4) k_mxfp4_down_tc(
    const uint8_t* __restrict__ mid_fp8,          // [routes, K] E4M3
    const uint8_t* __restrict__ mid_sc,           // [routes, K/32] UE8M0
    const int32_t* __restrict__ topk_ids,         // Mode==1: [routes]
    const int32_t* __restrict__ grp_exp,          // Mode==0: [n_grp]
    const int32_t* __restrict__ grp_cnt,          // Mode==0: [n_grp]
    const int32_t* __restrict__ grp_slots,        // Mode==0: [n_grp * GRP_MAX]
    const int32_t* __restrict__ d_num_grps,       // Mode==0: [1]
    int32_t* __restrict__ d_tile_ctr,             // Mode==0: optional dynamic tile counter
    const uint8_t* __restrict__ d_w,              // [E, N, K/2]
    const uint8_t* __restrict__ d_sc,             // [E, N, K/32]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int routes
) {
    constexpr bool IsDirect = (Mode == 1);
    constexpr int  NW       = IsDirect ? 2 : 8;
    constexpr int  NTH      = NW * 32;
    constexpr int  BN       = NW * 8;             // 16 (Mode==1) or 64 (Mode==0)
    const int n_rb  = IsDirect ? (N >> 4) : (N >> 6);
    const int n_grp = IsDirect ? routes : d_num_grps[0];
    if (n_grp <= 0) return;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t s_w[NW][8][36];                             // 2,304 B (Mode==1) or 4,608 B (Mode==0)
    alignas(16) __shared__ uint32_t s_x[IsDirect ? 1 : 32][IsDirect ? 1 : 68];  // 8,704 B (Mode==0: 32 rows x 256B, 0 bank conflicts!)
    __shared__ uint32_t s_xsc[IsDirect ? 1 : 32][IsDirect ? 1 : 2];             // 256 B (lo + hi UE8M0 scales)
    __shared__ int32_t  s_slots[IsDirect ? 1 : 32];                             // 128 B
    __shared__ int      s_tidx;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_blk  = K >> 5;

    int tidx = 0;
    if constexpr (IsDirect) {
        if (static_cast<int>(blockIdx.x) >= n_rb || static_cast<int>(blockIdx.y) >= routes) return;
        tidx = static_cast<int>(blockIdx.y) * n_rb + static_cast<int>(blockIdx.x);
    } else if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp    = IsDirect ? static_cast<int>(blockIdx.y) : (tidx / n_rb);
        const int rb     = IsDirect ? static_cast<int>(blockIdx.x) : (tidx - grp * n_rb);
        const int row0_w = rb * BN + warp * 8;
        const int e      = IsDirect ? topk_ids[grp] : grp_exp[grp];
        const int cnt    = IsDirect ? 1 : grp_cnt[grp];

        const uint8_t* w_grp   = d_w + (static_cast<size_t>(e) * N + row0_w) * K_half;
        const uint8_t* w_ld0   = w_grp + static_cast<size_t>(r_ld) * K_half;
        const uint8_t* w_ld1   = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
        const uint8_t* sc_row  = (t == 0) ? (d_sc + (static_cast<size_t>(e) * N + row0_w + g) * K_blk) : nullptr;
        const bool w_sc_al4    = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);
        const int col0 = row0_w + t * 2;

        if constexpr (IsDirect) {
            const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(grp) * K);
            const uint8_t* x_sc_r0 = mid_sc + static_cast<size_t>(grp) * K_blk;
            const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc_r0) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc_r0, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc_r0, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s1.template operator()<0>();
                run_s1.template operator()<1>();
                run_s1.template operator()<2>();
                run_s1.template operator()<3>();
                run_s1.template operator()<4>();
                run_s1.template operator()<5>();
                run_s1.template operator()<6>();
                run_s1.template operator()<7>();
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (g == 0) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(grp) * N + col0) =
                    __floats2bfloat162_rn(d0, d1);
            }
            break;
        } else if (cnt == 1) {
            const int slot0 = grp_slots[grp * GRP_MAX];
            const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(slot0) * K);
            const uint8_t* x_sc_r0 = mid_sc + static_cast<size_t>(slot0) * K_blk;
            const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc_r0) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc_r0, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc_r0, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_c1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_c1.template operator()<0>();
                run_c1.template operator()<1>();
                run_c1.template operator()<2>();
                run_c1.template operator()<3>();
                run_c1.template operator()<4>();
                run_c1.template operator()<5>();
                run_c1.template operator()<6>();
                run_c1.template operator()<7>();
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (g == 0) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(slot0) * N + col0) =
                    __floats2bfloat162_rn(d0, d1);
            }
        } else {
            // Wave 3I: 128B full-line K_STEP=256 weight loads + single-pass 2..32 tokens/group!
            if (tid < 32) s_slots[tid] = (tid < cnt) ? grp_slots[grp * GRP_MAX + tid] : 0;
            __syncthreads();

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            const bool hi_rows = (cnt > 16);

            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;

                const int tot_u4 = cnt * 16;
                for (int idx = tid; idx < tot_u4; idx += NTH) {
                    const int rm  = idx >> 4;
                    const int c16 = idx & 15;
                    const uint4 xv = (c16 < kb_rem * 2)
                        ? __ldg(reinterpret_cast<const uint4*>(mid_fp8 + static_cast<size_t>(s_slots[rm]) * K + kb0 * 32) + c16)
                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = xv;
                }
                if (tid < 32) {
                    if (tid < cnt) {
                        const uint8_t* xp = mid_sc + static_cast<size_t>(s_slots[tid]) * K_blk;
                        const bool al4 = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);
                        s_xsc[tid][0] = mxfp4_load_sc4(xp, kb0, min(4, kb_rem), al4);
                        s_xsc[tid][1] = (kb_rem > 4) ? mxfp4_load_sc4(xp, kb0 + 4, kb_rem - 4, al4) : 0x7F7F7F7Fu;
                    } else {
                        s_xsc[tid][0] = 0x7F7F7F7Fu;
                        s_xsc[tid][1] = 0x7F7F7F7Fu;
                    }
                }
                __syncthreads();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }

                const uint32_t sa_lo0 = (t < 2) ? s_xsc[(t & 1) * 8 + g][0] : 0x7F7F7F7Fu;
                const uint32_t sa_hi0 = (t < 2) ? s_xsc[(t & 1) * 8 + g][1] : 0x7F7F7F7Fu;
                const uint32_t sa_lo1 = (hi_rows && t < 2) ? s_xsc[16 + (t & 1) * 8 + g][0] : 0x7F7F7F7Fu;
                const uint32_t sa_hi1 = (hi_rows && t < 2) ? s_xsc[16 + (t & 1) * 8 + g][1] : 0x7F7F7F7Fu;

                auto run_cm = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const uint32_t sb_c = (C < 4) ? sb_lo_cur : sb_hi_cur;
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < cnt) ? s_x[r0][C * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < cnt) ? s_x[r1][C * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < cnt) ? s_x[r0][C * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < cnt) ? s_x[r1][C * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, (C < 4) ? sa_lo0 : sa_hi0, sb_c);
                    if (hi_rows) {
                        const int r2 = g + 16, r3 = g + 24;
                        const uint32_t c0 = (r2 < cnt) ? s_x[r2][C * 8 + t]     : 0u;
                        const uint32_t c1 = (r3 < cnt) ? s_x[r3][C * 8 + t]     : 0u;
                        const uint32_t c2 = (r2 < cnt) ? s_x[r2][C * 8 + 4 + t] : 0u;
                        const uint32_t c3 = (r3 < cnt) ? s_x[r3][C * 8 + 4 + t] : 0u;
                        qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, (C < 4) ? sa_lo1 : sa_hi1, sb_c);
                    }
                };
                run_cm.template operator()<0>();
                run_cm.template operator()<1>();
                run_cm.template operator()<2>();
                run_cm.template operator()<3>();
                run_cm.template operator()<4>();
                run_cm.template operator()<5>();
                run_cm.template operator()<6>();
                run_cm.template operator()<7>();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
                if (has_next) __syncthreads();
            }
            if (g < cnt) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g]) * N + col0) =
                    __floats2bfloat162_rn(d0, d1);
            }
            if (g + 8 < cnt) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 8]) * N + col0) =
                    __floats2bfloat162_rn(d2, d3);
            }
            if (hi_rows) {
                if (g + 16 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 16]) * N + col0) =
                        __floats2bfloat162_rn(e0, e1);
                }
                if (g + 24 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 24]) * N + col0) =
                        __floats2bfloat162_rn(e2, e3);
                }
            }
        }
        if constexpr (!IsDirect) {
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
}

// Wave 4B/4H: BN=128 (N_TILES=2, 40 tiles/exp = 2x fewer atomics & L2 reads!) K=576 Resident-SMEM MXFP4 Down TC (GRP_MAX=32)!
//   - cnt == 1: zero-s_x zero-__syncthreads() L1-direct fast path!
//   - cnt = 2..32: loads ALL 576B of mid_fp8 + all 18 UE8M0 scales ONCE into SMEM (28.9 KiB -> 3 CTAs/SM, 0 spills!)
//     -> ZERO __syncthreads() in K-loop + cross-tile nt=0 -> nt=1 prefetch + ZERO group splitting on B=16/32!
//   - 100.000% 0-ULP bit-identical ascending kb0=0,8,16 QMMA.SF order!
template <int GRP_MAX = 32>
__global__ void __launch_bounds__(256, 2) k_mxfp4_down_tc_bn128_k576(
    const uint8_t* __restrict__ mid_fp8,          // [routes, 576] E4M3
    const uint8_t* __restrict__ mid_sc,           // [routes, 18]  UE8M0
    const int32_t* __restrict__ grp_exp,          // [n_grp]
    const int32_t* __restrict__ grp_cnt,          // [n_grp]
    const int32_t* __restrict__ grp_slots,        // [n_grp * GRP_MAX]
    const int32_t* __restrict__ d_num_grps,       // [1]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic tile counter
    const uint8_t* __restrict__ d_w,              // [E, N, 288]
    const uint8_t* __restrict__ d_sc,             // [E, N, 18]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N
) {
    constexpr int K      = 576;
    constexpr int K_half = 288;
    constexpr int K_blk  = 18;
    const int n_rb  = N >> 7;                     // BN = 128 cols/CTA (40 tiles @ N=5120!)
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0 || n_rb <= 0) return;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t s_w[8][8][36];        //  9,216 B
    alignas(16) __shared__ uint32_t s_x[32][148];         // 18,944 B (up to 32 rows x 576B, +4 pad!)
    __shared__ uint32_t s_xsc[32][5];                     //    640 B (all 18 scales in 5 u32s!)
    __shared__ int32_t  s_slots[32];                      //    128 B
    __shared__ int      s_tidx;

    const int tid  = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int r_ld = lane >> 3;                   // 0..3
    const int c_ld = lane & 7;                    // 0..7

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
        const int e   = grp_exp[grp];
        const int cnt = grp_cnt[grp];

        const int base_row = e * N + rb * 128 + warp * 8;
        auto load_w0 = [&](int nt, size_t byte_off) -> uint4 {
            const size_t off = static_cast<size_t>(base_row + nt * 64 + r_ld) * K_half + byte_off;
            return ld_stream_u4(reinterpret_cast<const uint4*>(d_w + off) + c_ld);
        };
        auto load_w1 = [&](int nt, size_t byte_off) -> uint4 {
            const size_t off = static_cast<size_t>(base_row + nt * 64 + r_ld + 4) * K_half + byte_off;
            return ld_stream_u4(reinterpret_cast<const uint4*>(d_w + off) + c_ld);
        };
        auto load_sc = [&](int nt, int off, int rem) -> uint32_t {
            if (t != 0) return 0x7F7F7F7Fu;
            const uint8_t* p = d_sc + static_cast<size_t>(base_row + nt * 64 + g) * K_blk;
            return mxfp4_load_sc4(p, off, rem, (reinterpret_cast<uintptr_t>(p) & 3u) == 0u);
        };

        if (cnt == 1) {
            // Zero-SMEM Zero-__syncthreads() L1-direct fast path for single-token experts!
            const int slot0 = grp_slots[grp * GRP_MAX];
            const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(slot0) * K);
            const uint8_t*  xp    = mid_sc + static_cast<size_t>(slot0) * K_blk;
            const bool x_al4      = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);

#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = load_w0(nt, 0);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = load_w1(nt, 0);
                __syncwarp();
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint4 v0_nxt = load_w0(nt, 128);
                uint4 v1_nxt = load_w1(nt, 128);

                auto step4_c1 = [&](int k_u32_base, int sc_off, int blk_half) {
                    const uint32_t sa = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, sc_off, 4, x_al4) : 0x7F7F7F7Fu;
                    const uint32_t sb = load_sc(nt, sc_off, 4);
                    const uint32_t ps = (t & 1) ? 0x3322u : 0x1100u;
                    auto one = [&]<int C>() {
                        const int blk = blk_half * 4 + C;
                        const uint32_t p0 = s_w[warp][g][blk * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][blk * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                        const int cw = k_u32_base + C * 8;
                        const uint32_t a0 = (g == 0) ? __ldg(x_u32 + cw + t)     : 0u;
                        const uint32_t a2 = (g == 0) ? __ldg(x_u32 + cw + 4 + t) : 0u;
                        qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa, sb);
                    };
                    one.template operator()<0>(); one.template operator()<1>();
                    one.template operator()<2>(); one.template operator()<3>();
                };
                step4_c1(0,  0, 0);
                step4_c1(32, 4, 1);
                __syncwarp();

                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_nxt;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_nxt;
                __syncwarp();
                v0_nxt = (c_ld < 2) ? load_w0(nt, 256) : make_uint4(0u, 0u, 0u, 0u);
                v1_nxt = (c_ld < 2) ? load_w1(nt, 256) : make_uint4(0u, 0u, 0u, 0u);

                step4_c1(64, 8,  0);
                step4_c1(96, 12, 1);
                __syncwarp();

                if (c_ld < 2) {
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_nxt;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_nxt;
                }
                __syncwarp();
                const uint32_t sa4 = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, 16, 2, x_al4) : 0x7F7F7F7Fu;
                const uint32_t sb4 = load_sc(nt, 16, 2);
                const uint32_t ps4 = (t & 1) ? 0x3322u : 0x1100u;
                auto one_tail = [&]<int C>() {
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps4);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps4);
                    const int cw = 128 + C * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + cw + t)     : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + cw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa4, sb4);
                };
                one_tail.template operator()<0>();
                one_tail.template operator()<1>();
                __syncwarp();

                if (g == 0) {
                    const int col0 = rb * 128 + warp * 8 + nt * 64 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(slot0) * N + col0) =
                        __floats2bfloat162_rn(d0, d1);
                }
            }
        } else {
            // Load slots + ALL 576B mid_fp8 + ALL 18 UE8M0 scales ONCE into SMEM (0 reloads across BN=128!)
            if (tid < 32) s_slots[tid] = (tid < cnt) ? grp_slots[grp * GRP_MAX + tid] : 0;
            __syncthreads();

            const int tot_u4 = cnt * 36;
            for (int idx = tid; idx < tot_u4; idx += 256) {
                const int rm  = idx / 36;
                const int c16 = idx - rm * 36;
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(mid_fp8 + static_cast<size_t>(s_slots[rm]) * K) + c16);
                *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = xv;
            }
            const int tot_sc = cnt * 5;
            if (tid < tot_sc) {
                const int rm = tid / 5;
                const int sb = tid - rm * 5;
                const uint8_t* xp = mid_sc + static_cast<size_t>(s_slots[rm]) * K_blk;
                const bool al4 = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);
                const int rem = (sb < 4) ? 4 : 2;
                s_xsc[rm][sb] = mxfp4_load_sc4(xp, sb * 4, rem, al4);
            }
            __syncthreads(); // s_x & s_xsc ready for ALL 8 warps -> ZERO __syncthreads() for the entire BN=128 compute!

#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = load_w0(nt, 0);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = load_w1(nt, 0);
                __syncwarp();
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

                // --- kb0 = 0 (blocks 0..7) ---
                uint4 v0_nxt = load_w0(nt, 128);
                uint4 v1_nxt = load_w1(nt, 128);

                auto step4 = [&](int k_u32_base, int sc_slot) {
                    const int sri = (t & 1) * 8 + g;
                    const uint32_t sa0 = (t < 2 && sri < cnt) ? s_xsc[sri][sc_slot] : 0x7F7F7F7Fu;
                    const uint32_t sb_c = load_sc(nt, sc_slot * 4, 4);
                    const uint32_t ps = (t & 1) ? 0x3322u : 0x1100u;
                    const int r0 = g, r1 = g + 8;
                    auto one = [&]<int C>() {
                        const int blk = (sc_slot & 1) * 4 + C;
                        const uint32_t p0 = s_w[warp][g][blk * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][blk * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                        const int cw = k_u32_base + C * 8;
                        const uint32_t a0 = (r0 < cnt) ? s_x[r0][cw + t]     : 0u;
                        const uint32_t a1 = (r1 < cnt) ? s_x[r1][cw + t]     : 0u;
                        const uint32_t a2 = (r0 < cnt) ? s_x[r0][cw + 4 + t] : 0u;
                        const uint32_t a3 = (r1 < cnt) ? s_x[r1][cw + 4 + t] : 0u;
                        qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa0, sb_c);
                        if (cnt > 16) {
                            const uint32_t sa1 = (t < 2 && (sri + 16) < cnt) ? s_xsc[sri + 16][sc_slot] : 0x7F7F7F7Fu;
                            const int r2 = g + 16, r3 = g + 24;
                            const uint32_t c0 = (r2 < cnt) ? s_x[r2][cw + t]     : 0u;
                            const uint32_t c1 = (r3 < cnt) ? s_x[r3][cw + t]     : 0u;
                            const uint32_t c2 = (r2 < cnt) ? s_x[r2][cw + 4 + t] : 0u;
                            const uint32_t c3 = (r3 < cnt) ? s_x[r3][cw + 4 + t] : 0u;
                            qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sa1, sb_c);
                        }
                    };
                    one.template operator()<0>(); one.template operator()<1>();
                    one.template operator()<2>(); one.template operator()<3>();
                };

                step4(0,  0);
                step4(32, 1);
                __syncwarp();

                // --- kb0 = 8 (blocks 8..15) ---
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_nxt;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_nxt;
                __syncwarp();
                v0_nxt = (c_ld < 2) ? load_w0(nt, 256) : make_uint4(0u, 0u, 0u, 0u);
                v1_nxt = (c_ld < 2) ? load_w1(nt, 256) : make_uint4(0u, 0u, 0u, 0u);

                step4(64, 2);
                step4(96, 3);
                __syncwarp();

                // --- kb0 = 16 (blocks 16..17) ---
                if (c_ld < 2) {
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_nxt;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_nxt;
                }
                __syncwarp();
                const int sri4 = (t & 1) * 8 + g;
                const uint32_t sa4_0 = (t < 2 && sri4 < cnt) ? s_xsc[sri4][4] : 0x7F7F7F7Fu;
                const uint32_t sb_tail = load_sc(nt, 16, 2);
                const uint32_t ps4 = (t & 1) ? 0x3322u : 0x1100u;
                const int r0 = g, r1 = g + 8;
                auto one_tail = [&]<int C>() {
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps4);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps4);
                    const int cw = 128 + C * 8;
                    const uint32_t a0 = (r0 < cnt) ? s_x[r0][cw + t]     : 0u;
                    const uint32_t a1 = (r1 < cnt) ? s_x[r1][cw + t]     : 0u;
                    const uint32_t a2 = (r0 < cnt) ? s_x[r0][cw + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < cnt) ? s_x[r1][cw + 4 + t] : 0u;
                    qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa4_0, sb_tail);
                    if (cnt > 16) {
                        const uint32_t sa4_1 = (t < 2 && (sri4 + 16) < cnt) ? s_xsc[sri4 + 16][4] : 0x7F7F7F7Fu;
                        const int r2 = g + 16, r3 = g + 24;
                        const uint32_t c0 = (r2 < cnt) ? s_x[r2][cw + t]     : 0u;
                        const uint32_t c1 = (r3 < cnt) ? s_x[r3][cw + t]     : 0u;
                        const uint32_t c2 = (r2 < cnt) ? s_x[r2][cw + 4 + t] : 0u;
                        const uint32_t c3 = (r3 < cnt) ? s_x[r3][cw + 4 + t] : 0u;
                        qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sa4_1, sb_tail);
                    }
                };
                one_tail.template operator()<0>();
                one_tail.template operator()<1>();
                __syncwarp();

                const int col0 = rb * 128 + warp * 8 + nt * 64 + t * 2;
                if (r0 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[r0]) * N + col0) =
                        __floats2bfloat162_rn(d0, d1);
                }
                if (r1 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[r1]) * N + col0) =
                        __floats2bfloat162_rn(d2, d3);
                }
                if (cnt > 16) {
                    if (g + 16 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 16]) * N + col0) =
                            __floats2bfloat162_rn(e0, e1);
                    }
                    if (g + 24 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 24]) * N + col0) =
                            __floats2bfloat162_rn(e2, e3);
                    }
                }
            }
        }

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

// Wave 4H-L1 / 4J: Contiguous-Burst Zero-Barrier L1-Direct BN=64 K=576 MXFP4 Down Projection!
//   - 256t = 8 warps = BN=64 (80 fine-grained tiles/expert), 19.7 KiB SMEM -> 4 CTAs/SM (GRP_MAX=16) / 3 CTAs/SM (GRP_MAX=32)!
//   - 8 rows x 288B = 2,304B (256B-aligned!) loaded via 5 coalesced full-warp 512B/256B streaming bursts + 144B coalesced scale burst!
//   - Eliminates 3-pass unaligned strided weight loads, 75%-idle tail pass, AND byte-by-byte odd-row scale loads (100% 0-ULP)!
template <int GRP_MAX = 32>
__global__ void __launch_bounds__(256, (GRP_MAX <= 16) ? 4 : 3) k_mxfp4_down_tc_bn64_k576_l1(
    const uint8_t* __restrict__ mid_fp8,          // [routes, 576] E4M3
    const uint8_t* __restrict__ mid_sc,           // [routes, 18]  UE8M0
    const int32_t* __restrict__ grp_exp,          // [n_grp]
    const int32_t* __restrict__ grp_cnt,          // [n_grp]
    const int32_t* __restrict__ grp_slots,        // [n_grp * GRP_MAX]
    const int32_t* __restrict__ d_num_grps,       // [1]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic tile counter
    const uint8_t* __restrict__ d_w,              // [E, N, 288]
    const uint8_t* __restrict__ d_sc,             // [E, N, 18]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N
) {
    constexpr int K_u32  = 144;
    constexpr int K_half = 288;
    constexpr int K_blk  = 18;
    const int n_rb  = N >> 6;                     // BN = 64 cols/CTA (80 @ N=5120)
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0 || n_rb <= 0) return;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint4   s_w[8][144];           // 18,432 B (8 warps x 8 rows x 288 B!)
    alignas(16) __shared__ uint4   s_sc[8][9];            //  1,152 B (8 warps x 8 rows x 18 B!)
    __shared__ int32_t             s_slots[GRP_MAX];      // 64..128 B
    __shared__ int                 s_tidx;

    const int tid  = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const uint32_t ps = (t & 1) ? 0x3322u : 0x1100u;
    const uint32_t* mid_u32 = reinterpret_cast<const uint32_t*>(mid_fp8);
    const uint32_t* sw_row  = reinterpret_cast<const uint32_t*>(&s_w[warp][0]) + g * 72;
    const uint8_t*  sc_row  = reinterpret_cast<const uint8_t*>(&s_sc[warp][0]) + g * 18;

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
        const int e   = grp_exp[grp];
        const int cnt = grp_cnt[grp];
        const int col0 = rb * 64 + warp * 8 + t * 2;

        // Issue ALL 2,304 B weights (5 contiguous warp bursts) + 144 B scales (1 burst) BEFORE s_slots sync!
        const size_t base_row0 = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(rb * 64 + warp * 8);
        const uint4* w_u4  = reinterpret_cast<const uint4*>(d_w  + base_row0 * K_half);
        const uint4* sc_u4 = reinterpret_cast<const uint4*>(d_sc + base_row0 * K_blk);
        const uint4 w0  = ld_stream_u4(w_u4 + lane);
        const uint4 w1  = ld_stream_u4(w_u4 + 32 + lane);
        const uint4 w2  = ld_stream_u4(w_u4 + 64 + lane);
        const uint4 w3  = ld_stream_u4(w_u4 + 96 + lane);
        const uint4 w4  = (lane < 16) ? ld_stream_u4(w_u4 + 128 + lane) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 scv = (lane < 9)  ? __ldg(sc_u4 + lane)             : make_uint4(0u, 0u, 0u, 0u);

        if (cnt > 1) {
            if (tid < GRP_MAX) s_slots[tid] = (tid < cnt) ? grp_slots[grp * GRP_MAX + tid] : 0;
            __syncthreads();
        }

        s_w[warp][lane]      = w0;
        s_w[warp][32 + lane] = w1;
        s_w[warp][64 + lane] = w2;
        s_w[warp][96 + lane] = w3;
        if (lane < 16) s_w[warp][128 + lane] = w4;
        if (lane < 9)  s_sc[warp][lane]      = scv;
        __syncwarp();

        auto load_sb4 = [&](int off) -> uint32_t {
            if (t != 0) return 0x7F7F7F7Fu;
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(sc_row + off);
            return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
        };
        const uint32_t sb4 = (t == 0) ? (0x7F7F0000u | static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sc_row + 16))) : 0x7F7F7F7Fu;

        if (cnt == 1) {
            const int slot0 = grp_slots[grp * GRP_MAX];
            const uint32_t* x0 = mid_u32 + static_cast<size_t>(slot0) * K_u32;
            const uint8_t* xp  = mid_sc + static_cast<size_t>(slot0) * K_blk;
            const bool x_al4   = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            auto step4_c1 = [&](int blk0) {
                const uint32_t sa_c = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, blk0, 4, x_al4) : 0x7F7F7F7Fu;
                const uint32_t sb_c = load_sb4(blk0);
                auto one = [&]<int C>() {
                    const int blk = blk0 + C;
                    const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                    const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                    const int cw = blk * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x0 + cw + t)     : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x0 + cw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa_c, sb_c);
                };
                one.template operator()<0>(); one.template operator()<1>();
                one.template operator()<2>(); one.template operator()<3>();
            };
            step4_c1(0); step4_c1(4); step4_c1(8); step4_c1(12);
            const uint32_t sa4 = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, 16, 2, x_al4) : 0x7F7F7F7Fu;
            auto one_t = [&]<int C>() {
                const int blk = 16 + C;
                const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                const int cw = blk * 8;
                const uint32_t a0 = (g == 0) ? __ldg(x0 + cw + t)     : 0u;
                const uint32_t a2 = (g == 0) ? __ldg(x0 + cw + 4 + t) : 0u;
                qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa4, sb4);
            };
            one_t.template operator()<0>();
            one_t.template operator()<1>();

            if (g == 0) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(slot0) * N + col0) =
                    __floats2bfloat162_rn(d0, d1);
            }
        } else {
            const int r0 = g, r1 = g + 8;
            const uint32_t* xp0 = (r0 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r0]) * K_u32) : nullptr;
            const uint32_t* xp1 = (r1 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r1]) * K_u32) : nullptr;
            const int sri0 = (t & 1) * 8 + g;
            const uint8_t* sp0 = (t < 2 && sri0 < cnt) ? (mid_sc + static_cast<size_t>(s_slots[sri0]) * K_blk) : nullptr;
            const bool sp0_al4 = (sp0 != nullptr) && ((reinterpret_cast<uintptr_t>(sp0) & 3u) == 0u);
            const bool hi_rows = (GRP_MAX > 16) && (cnt > 16);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

            auto step4 = [&](int blk0) {
                const uint32_t sa0 = sp0 ? mxfp4_load_sc4(sp0, blk0, 4, sp0_al4) : 0x7F7F7F7Fu;
                uint32_t sa1 = 0x7F7F7F7Fu;
                if constexpr (GRP_MAX > 16) {
                    if (hi_rows && t < 2 && (sri0 + 16) < cnt) {
                        const uint8_t* sp1 = mid_sc + static_cast<size_t>(s_slots[sri0 + 16]) * K_blk;
                        sa1 = mxfp4_load_sc4(sp1, blk0, 4, (reinterpret_cast<uintptr_t>(sp1) & 3u) == 0u);
                    }
                }
                const uint32_t sb_c = load_sb4(blk0);
                auto one = [&]<int C>() {
                    const int blk = blk0 + C;
                    const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                    const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                    const int cw = blk * 8;
                    const uint32_t a0 = xp0 ? __ldg(xp0 + cw + t)     : 0u;
                    const uint32_t a1 = xp1 ? __ldg(xp1 + cw + t)     : 0u;
                    const uint32_t a2 = xp0 ? __ldg(xp0 + cw + 4 + t) : 0u;
                    const uint32_t a3 = xp1 ? __ldg(xp1 + cw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa0, sb_c);
                    if constexpr (GRP_MAX > 16) {
                        if (hi_rows) {
                            const int r2 = g + 16, r3 = g + 24;
                            const uint32_t* xp2 = (r2 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r2]) * K_u32) : nullptr;
                            const uint32_t* xp3 = (r3 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r3]) * K_u32) : nullptr;
                            const uint32_t c0 = xp2 ? __ldg(xp2 + cw + t)     : 0u;
                            const uint32_t c1 = xp3 ? __ldg(xp3 + cw + t)     : 0u;
                            const uint32_t c2 = xp2 ? __ldg(xp2 + cw + 4 + t) : 0u;
                            const uint32_t c3 = xp3 ? __ldg(xp3 + cw + 4 + t) : 0u;
                            qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sa1, sb_c);
                        }
                    }
                };
                one.template operator()<0>(); one.template operator()<1>();
                one.template operator()<2>(); one.template operator()<3>();
            };

            step4(0); step4(4); step4(8); step4(12);
            const uint32_t sa4_0 = sp0 ? mxfp4_load_sc4(sp0, 16, 2, sp0_al4) : 0x7F7F7F7Fu;
            uint32_t sa4_1 = 0x7F7F7F7Fu;
            if constexpr (GRP_MAX > 16) {
                if (hi_rows && t < 2 && (sri0 + 16) < cnt) {
                    const uint8_t* sp1 = mid_sc + static_cast<size_t>(s_slots[sri0 + 16]) * K_blk;
                    sa4_1 = mxfp4_load_sc4(sp1, 16, 2, (reinterpret_cast<uintptr_t>(sp1) & 3u) == 0u);
                }
            }
            auto one_tail = [&]<int C>() {
                const int blk = 16 + C;
                const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                const int cw = blk * 8;
                const uint32_t a0 = xp0 ? __ldg(xp0 + cw + t)     : 0u;
                const uint32_t a1 = xp1 ? __ldg(xp1 + cw + t)     : 0u;
                const uint32_t a2 = xp0 ? __ldg(xp0 + cw + 4 + t) : 0u;
                const uint32_t a3 = xp1 ? __ldg(xp1 + cw + 4 + t) : 0u;
                qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa4_0, sb4);
                if constexpr (GRP_MAX > 16) {
                    if (hi_rows) {
                        const int r2 = g + 16, r3 = g + 24;
                        const uint32_t* xp2 = (r2 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r2]) * K_u32) : nullptr;
                        const uint32_t* xp3 = (r3 < cnt) ? (mid_u32 + static_cast<size_t>(s_slots[r3]) * K_u32) : nullptr;
                        const uint32_t c0 = xp2 ? __ldg(xp2 + cw + t)     : 0u;
                        const uint32_t c1 = xp3 ? __ldg(xp3 + cw + t)     : 0u;
                        const uint32_t c2 = xp2 ? __ldg(xp2 + cw + 4 + t) : 0u;
                        const uint32_t c3 = xp3 ? __ldg(xp3 + cw + 4 + t) : 0u;
                        qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sa4_1, sb4);
                    }
                }
            };
            one_tail.template operator()<0>();
            one_tail.template operator()<1>();

            if (r0 < cnt) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[r0]) * N + col0) =
                    __floats2bfloat162_rn(d0, d1);
            }
            if (r1 < cnt) {
                *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[r1]) * N + col0) =
                    __floats2bfloat162_rn(d2, d3);
            }
            if constexpr (GRP_MAX > 16) {
                if (hi_rows) {
                    if (g + 16 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 16]) * N + col0) =
                            __floats2bfloat162_rn(e0, e1);
                    }
                    if (g + 24 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_slots[g + 24]) * N + col0) =
                            __floats2bfloat162_rn(e2, e3);
                    }
                }
            }
        }

        if (d_tile_ctr != nullptr) {
            __syncthreads();
            if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
            __syncthreads();
            tidx = s_tidx;
        } else {
            if (cnt > 1) __syncthreads();
            tidx += static_cast<int>(gridDim.x);
        }
    }
}

// Wave 4H-L1 / 4J: Zero-Barrier L1-Direct BN_SUPER*32 (256t = 4 Gate + 4 Up warps, 13.0 KiB SMEM!) Fused MXFP4 Pair+SwiGLU->MXFP8!
//   - BN_SUPER=2 (64 cols/work-item): 2x fewer atomics/s_slots setups, branchless K_blk%8==0 fast loop, & next-subtile weight preload behind emit_qfp8!
//   - GRP_MAX=16: 4 CTAs/SM (32 warps/SM); GRP_MAX=32: 3 CTAs/SM (24 warps/SM) — 0 spills, 100% 0-ULP!
template <int GRP_MAX = 32, int BN_SUPER = 2>
__global__ void __launch_bounds__(256, 3) k_mxfp4_pair_swiglu_qfp8_grp_l1(
    const uint8_t* __restrict__ x_fp8,            // [M, K] E4M3
    const uint8_t* __restrict__ x_sc,             // [M, K/32] UE8M0
    const int32_t* __restrict__ grp_exp,          // [n_grp]
    const int32_t* __restrict__ grp_cnt,          // [n_grp]
    const int32_t* __restrict__ grp_slots,        // [n_grp * GRP_MAX]
    const int32_t* __restrict__ d_num_grps,       // [1]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic tile counter
    const uint8_t* __restrict__ g_w,              // [E, N, K/2]
    const uint8_t* __restrict__ g_sc,             // [E, N, K/32]
    const uint8_t* __restrict__ u_w,              // [E, N, K/2]
    const uint8_t* __restrict__ u_sc,             // [E, N, K/32]
    uint8_t* __restrict__ mid_fp8_out,            // [routes, N] E4M3
    uint8_t* __restrict__ mid_sc_out,             // [routes, N/32] UE8M0
    int N, int K, int topk, float swiglu_limit, int grp_stride = GRP_MAX
) {
    const int n_rb    = N >> 5;                     // BN = 32 cols/sub-tile (18 @ N=576)
    const int n_super = n_rb / BN_SUPER;            // 9 super-tiles/expert @ BN_SUPER=2
    const int n_grp   = d_num_grps[0];
    if (n_grp <= 0 || n_super <= 0) return;
    const int total_tiles = n_grp * n_super;
    const int n_sc_blk = N >> 5;

    alignas(16) __shared__ uint32_t s_w[8][8][36];        // 9,216 B
    __shared__ float         s_gate[16][4][10];           // 2,560 B
    __shared__ __nv_bfloat16 s_bf16[16][32];              // 1,024 B
    __shared__ int32_t       s_slots[GRP_MAX];            // 64..128 B
    __shared__ int32_t       s_xrows[GRP_MAX];            // 64..128 B
    __shared__ int           s_tidx;

    const int tid   = threadIdx.x;                 // 0..255
    const int warp  = tid >> 5;                    // 0..7
    const int lane  = tid & 31;
    const bool is_up = (warp >= 4);
    const int sub_w = warp & 3;                    // 0..3 (32 cols = 4 warps x 8 cols)
    const int g     = lane >> 2;                   // 0..7
    const int t     = lane & 3;                    // 0..3
    const int r_ld  = lane >> 3;                   // 0..3
    const int c_ld  = lane & 7;                    // 0..7
    const uint32_t ps = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_u32  = K >> 2;
    const int K_blk  = K >> 5;
    const uint8_t* w_base  = is_up ? u_w  : g_w;
    const uint8_t* sc_base = is_up ? u_sc : g_sc;
    const uint32_t* x_u32_base = reinterpret_cast<const uint32_t*>(x_fp8);

    int tidx = 0;
    if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp    = tidx / n_super;
        const int sb_idx = tidx - grp * n_super;
        const int nb0    = sb_idx * BN_SUPER;
        const int e      = grp_exp[grp];
        const int cnt    = grp_cnt[grp];

        const int row0_base = nb0 * 32 + sub_w * 8;
        const uint8_t* w_ld0 = w_base + (static_cast<size_t>(e) * N + row0_base + r_ld) * K_half;
        const uint8_t* sc_row = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0_base + g) * K_blk) : nullptr;
        const bool w_sc_al4   = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

        if (cnt == 1) {
            const int slot0 = grp_slots[grp * grp_stride];
            const int xrow0 = slot0 / topk;
            const uint32_t* x0 = x_u32_base + static_cast<size_t>(xrow0) * K_u32;
            const uint8_t* xp  = x_sc + static_cast<size_t>(xrow0) * K_blk;
            const bool x_al4   = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);

            #pragma unroll 1
            for (int st = 0; st < BN_SUPER; ++st) {
                if (st > 0) {
                    w_ld0 += static_cast<size_t>(K_half) * 32ULL;
                    if (sc_row) sc_row += static_cast<size_t>(K_blk) * 32ULL;
                }
                const int nb = nb0 + st;
                uint4 v0_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld);
                uint4 v1_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + static_cast<size_t>(K_half) * 4ULL) + c_ld);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll 1
                for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                    const bool has_next = (kb0 + 8 < K_blk);
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                    __syncwarp();

                    uint32_t sa = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, kb0, 4, x_al4) : 0x7F7F7F7Fu;
                    uint32_t sb = mxfp4_load_sc4(sc_row, kb0, 4, w_sc_al4);
                    auto run_c1 = [&]<int C>(uint32_t sa_c, uint32_t sb_c) {
                        const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                        const int kw = (kb0 + C) * 8;
                        const uint32_t a0 = (g == 0) ? __ldg(x0 + kw + t)     : 0u;
                        const uint32_t a2 = (g == 0) ? __ldg(x0 + kw + 4 + t) : 0u;
                        qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa_c, sb_c);
                    };
                    run_c1.template operator()<0>(sa, sb); run_c1.template operator()<1>(sa, sb);
                    run_c1.template operator()<2>(sa, sb); run_c1.template operator()<3>(sa, sb);
                    if (has_next) {
                        const size_t n_off = static_cast<size_t>(kb0 + 8) * 16ULL;
                        v0_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + n_off) + c_ld);
                        v1_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + static_cast<size_t>(K_half) * 4ULL + n_off) + c_ld);
                    }
                    sa = (g == 0 && t == 0) ? mxfp4_load_sc4(xp, kb0 + 4, 4, x_al4) : 0x7F7F7F7Fu;
                    sb = mxfp4_load_sc4(sc_row, kb0 + 4, 4, w_sc_al4);
                    run_c1.template operator()<4>(sa, sb); run_c1.template operator()<5>(sa, sb);
                    run_c1.template operator()<6>(sa, sb); run_c1.template operator()<7>(sa, sb);
                    if (has_next) __syncwarp();
                }
                if (!is_up && g == 0) {
                    s_gate[0][sub_w][t * 2 + 0] = d0;
                    s_gate[0][sub_w][t * 2 + 1] = d1;
                }
                __syncthreads();
                if (is_up && g == 0) {
                    const float g0 = s_gate[0][sub_w][t * 2 + 0];
                    const float g1 = s_gate[0][sub_w][t * 2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(&s_bf16[0][sub_w * 8 + t * 2]) =
                        __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
                }
                __syncthreads();
                if (warp == 0) {
                    const float v = __bfloat162float(s_bf16[0][lane]);
                    float amax = fabsf(v);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
                    mid_fp8_out[static_cast<size_t>(slot0) * N + nb * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
                    if (lane == 0) mid_sc_out[static_cast<size_t>(slot0) * n_sc_blk + nb] = sc_u8;
                }
                if (st + 1 < BN_SUPER) __syncthreads();
            }
        } else {
            if (tid < GRP_MAX) {
                const int sl = (tid < cnt) ? grp_slots[grp * grp_stride + tid] : 0;
                s_slots[tid] = sl;
                s_xrows[tid] = sl / topk;
            }
            __syncthreads(); // ONLY sync before ALL BN_SUPER sub-tiles!

            const int sri0 = (t & 1) * 8 + g;
            const bool hi_rows = (GRP_MAX > 16) && (cnt > 16);

            #pragma unroll 1
            for (int st = 0; st < BN_SUPER; ++st) {
                if (st > 0) {
                    w_ld0 += static_cast<size_t>(K_half) * 32ULL;
                    if (sc_row) sc_row += static_cast<size_t>(K_blk) * 32ULL;
                }
                const int nb = nb0 + st;
                uint4 v0_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld);
                uint4 v1_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + static_cast<size_t>(K_half) * 4ULL) + c_ld);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

                #pragma unroll 1
                for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                    const bool has_next = (kb0 + 8 < K_blk);
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                    __syncwarp();

                    auto load_sa = [&](int k_off, uint32_t& sa0_o, uint32_t& sa1_o) {
                        sa0_o = 0x7F7F7F7Fu; sa1_o = 0x7F7F7F7Fu;
                        if (t < 2 && sri0 < cnt) {
                            const uint8_t* sp0 = x_sc + static_cast<size_t>(s_xrows[sri0]) * K_blk;
                            sa0_o = mxfp4_load_sc4(sp0, k_off, 4, (reinterpret_cast<uintptr_t>(sp0) & 3u) == 0u);
                        }
                        if constexpr (GRP_MAX > 16) {
                            if (hi_rows && t < 2 && (sri0 + 16) < cnt) {
                                const uint8_t* sp1 = x_sc + static_cast<size_t>(s_xrows[sri0 + 16]) * K_blk;
                                sa1_o = mxfp4_load_sc4(sp1, k_off, 4, (reinterpret_cast<uintptr_t>(sp1) & 3u) == 0u);
                            }
                        }
                    };
                    const uint32_t* xp0 = (g < cnt)     ? (x_u32_base + static_cast<size_t>(s_xrows[g]) * K_u32)     : nullptr;
                    const uint32_t* xp1 = (g + 8 < cnt) ? (x_u32_base + static_cast<size_t>(s_xrows[g + 8]) * K_u32) : nullptr;
                    auto run_cm = [&]<int C>(uint32_t sa0_c, uint32_t sa1_c, uint32_t sb_c) {
                        const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, ps);
                        const int kw = (kb0 + C) * 8;
                        const uint32_t a0 = xp0 ? __ldg(xp0 + kw + t)     : 0u;
                        const uint32_t a1 = xp1 ? __ldg(xp1 + kw + t)     : 0u;
                        const uint32_t a2 = xp0 ? __ldg(xp0 + kw + 4 + t) : 0u;
                        const uint32_t a3 = xp1 ? __ldg(xp1 + kw + 4 + t) : 0u;
                        qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa0_c, sb_c);
                        if constexpr (GRP_MAX > 16) {
                            if (hi_rows) {
                                const int r2 = g + 16, r3 = g + 24;
                                const uint32_t* xp2 = (r2 < cnt) ? (x_u32_base + static_cast<size_t>(s_xrows[r2]) * K_u32) : nullptr;
                                const uint32_t* xp3 = (r3 < cnt) ? (x_u32_base + static_cast<size_t>(s_xrows[r3]) * K_u32) : nullptr;
                                const uint32_t c0 = xp2 ? __ldg(xp2 + kw + t)     : 0u;
                                const uint32_t c1 = xp3 ? __ldg(xp3 + kw + t)     : 0u;
                                const uint32_t c2 = xp2 ? __ldg(xp2 + kw + 4 + t) : 0u;
                                const uint32_t c3 = xp3 ? __ldg(xp3 + kw + 4 + t) : 0u;
                                qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                                    e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sa1_c, sb_c);
                            }
                        }
                    };
                    uint32_t sa0, sa1;
                    load_sa(kb0, sa0, sa1);
                    uint32_t sb = mxfp4_load_sc4(sc_row, kb0, 4, w_sc_al4);
                    run_cm.template operator()<0>(sa0, sa1, sb); run_cm.template operator()<1>(sa0, sa1, sb);
                    run_cm.template operator()<2>(sa0, sa1, sb); run_cm.template operator()<3>(sa0, sa1, sb);
                    if (has_next) {
                        const size_t n_off = static_cast<size_t>(kb0 + 8) * 16ULL;
                        v0_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + n_off) + c_ld);
                        v1_cur = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + static_cast<size_t>(K_half) * 4ULL + n_off) + c_ld);
                    }
                    load_sa(kb0 + 4, sa0, sa1);
                    sb = mxfp4_load_sc4(sc_row, kb0 + 4, 4, w_sc_al4);
                    run_cm.template operator()<4>(sa0, sa1, sb); run_cm.template operator()<5>(sa0, sa1, sb);
                    run_cm.template operator()<6>(sa0, sa1, sb); run_cm.template operator()<7>(sa0, sa1, sb);
                    if (has_next) __syncwarp();
                }

                auto emit_qfp8 = [&](int m_off, int m_cnt, float a0, float a1, float a2, float a3) {
                    if (!is_up) {
                        if (g < m_cnt) {
                            s_gate[g][sub_w][t * 2 + 0] = a0;
                            s_gate[g][sub_w][t * 2 + 1] = a1;
                        }
                        if (g + 8 < m_cnt) {
                            s_gate[g + 8][sub_w][t * 2 + 0] = a2;
                            s_gate[g + 8][sub_w][t * 2 + 1] = a3;
                        }
                    }
                    __syncthreads();
                    if (is_up) {
                        if (g < m_cnt) {
                            const float g0 = s_gate[g][sub_w][t * 2 + 0];
                            const float g1 = s_gate[g][sub_w][t * 2 + 1];
                            *reinterpret_cast<__nv_bfloat162*>(&s_bf16[g][sub_w * 8 + t * 2]) =
                                __floats2bfloat162_rn(ds_swiglu(g0, a0, swiglu_limit), ds_swiglu(g1, a1, swiglu_limit));
                        }
                        if (g + 8 < m_cnt) {
                            const float g2 = s_gate[g + 8][sub_w][t * 2 + 0];
                            const float g3 = s_gate[g + 8][sub_w][t * 2 + 1];
                            *reinterpret_cast<__nv_bfloat162*>(&s_bf16[g + 8][sub_w * 8 + t * 2]) =
                                __floats2bfloat162_rn(ds_swiglu(g2, a2, swiglu_limit), ds_swiglu(g3, a3, swiglu_limit));
                        }
                    }
                    __syncthreads();
                    for (int rm = warp; rm < m_cnt; rm += 8) {
                        const float v = __bfloat162float(s_bf16[rm][lane]);
                        float amax = fabsf(v);
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
                        const int sl = s_slots[m_off + rm];
                        mid_fp8_out[static_cast<size_t>(sl) * N + nb * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
                        if (lane == 0) mid_sc_out[static_cast<size_t>(sl) * n_sc_blk + nb] = sc_u8;
                    }
                };
                emit_qfp8(0, min(cnt, 16), d0, d1, d2, d3);
                if constexpr (GRP_MAX > 16) {
                    if (hi_rows) {
                        __syncthreads();
                        emit_qfp8(16, cnt - 16, e0, e1, e2, e3);
                    }
                }
                if (st + 1 < BN_SUPER) __syncthreads();
            }
        }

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

// Wave 3M/4H: Grouped M=2..96 BN=64 (512t = 8 Gate + 8 Up warps, 2 CTAs/SM = 32 warps/SM) Fused MXFP4 Pair + SwiGLU -> MXFP8 Quant!
//   - Double-buffered s_x[2][32][68] aliased with epilogue s_gate/s_bf16 (36.6 KiB SMEM!) cuts K-loop __syncthreads() in HALF (40 -> 20)
//     and overlaps next-stage s_x L2 loads with QMMA.SF! 100% 0-ULP bit-identical!
template <int GRP_MAX = 32>
__global__ void __launch_bounds__(512, 2) k_mxfp4_pair_swiglu_qfp8_grp(
    const uint8_t* __restrict__ x_fp8,            // [M, K] E4M3
    const uint8_t* __restrict__ x_sc,             // [M, K/32] UE8M0
    const int32_t* __restrict__ grp_exp,          // [n_grp]
    const int32_t* __restrict__ grp_cnt,          // [n_grp]
    const int32_t* __restrict__ grp_slots,        // [n_grp * GRP_MAX]
    const int32_t* __restrict__ d_num_grps,       // [1]
    int32_t* __restrict__ d_tile_ctr,             // optional dynamic tile counter
    const uint8_t* __restrict__ g_w,              // [E, N, K/2]
    const uint8_t* __restrict__ g_sc,             // [E, N, K/32]
    const uint8_t* __restrict__ u_w,              // [E, N, K/2]
    const uint8_t* __restrict__ u_sc,             // [E, N, K/32]
    uint8_t* __restrict__ mid_fp8_out,            // [routes, N] E4M3
    uint8_t* __restrict__ mid_sc_out,             // [routes, N/32] UE8M0
    int N, int K, int topk, float swiglu_limit
) {
    const int n_rb  = N >> 6;                     // BN = 64 cols/CTA (exact for N=576/1152/2304!)
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0 || n_rb <= 0) return;
    const int total_tiles = n_grp * n_rb;
    const int n_sc_blk = N >> 5;                  // N / 32 MXFP8 scale blocks

    alignas(16) __shared__ uint32_t s_w[16][8][36];      // 18,432 B (0 bank conflicts!)
    union EpilogueUnion {
        struct {
            alignas(16) uint32_t x[2][32][68];           // 17,408 B (double-buffered 32 rows x 256B!)
            uint32_t xsc[2][32][2];                      //    512 B
        } db;
        struct {
            float         gate[16][8][10];               //  5,120 B
            __nv_bfloat16 bf16[16][64];                  //  2,048 B
        } ep;
    };
    alignas(16) __shared__ EpilogueUnion s_u;            // 17,920 B (total SMEM ~36.6 KiB -> 2 CTAs/SM!)
    __shared__ int32_t       s_slots[32];
    __shared__ int32_t       s_xrows[32];
    __shared__ int           s_tidx;
    auto& s_x    = s_u.db.x;
    auto& s_xsc  = s_u.db.xsc;
    auto& s_gate = s_u.ep.gate;
    auto& s_bf16 = s_u.ep.bf16;

    const int tid   = threadIdx.x;                       // 0..511
    const int warp  = tid >> 5;                          // 0..15
    const int lane  = tid & 31;
    const bool is_up = (warp >= 8);
    const int sub_w = warp & 7;                          // 0..7 (64 cols = 8 warps x 8 cols)
    const int g     = lane >> 2;                         // 0..7
    const int t     = lane & 3;                          // 0..3
    const int r_ld  = lane >> 3;                         // 0..3
    const int c_ld  = lane & 7;                          // 0..7
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_blk  = K >> 5;
    const uint8_t* w_base  = is_up ? u_w  : g_w;
    const uint8_t* sc_base = is_up ? u_sc : g_sc;

    int tidx = 0;
    if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = static_cast<int>(blockIdx.x);
    }

    while (tidx < total_tiles) {
        const int grp  = tidx / n_rb;
        const int nb   = tidx - grp * n_rb;
        const int row0 = nb * 64 + sub_w * 8;
        const int e    = grp_exp[grp];
        const int cnt  = grp_cnt[grp];

        const uint8_t* w_grp  = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
        const uint8_t* w_ld0  = w_grp + static_cast<size_t>(r_ld) * K_half;
        const uint8_t* w_ld1  = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
        const uint8_t* sc_row = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
        const bool w_sc_al4   = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

        if (cnt == 1) {
            const int slot0 = grp_slots[grp * GRP_MAX];
            const int xrow0 = slot0 / topk;
            const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8 + static_cast<size_t>(xrow0) * K);
            const uint8_t* x_sc_r = x_sc + static_cast<size_t>(xrow0) * K_blk;
            const bool x_sc_al4   = ((reinterpret_cast<uintptr_t>(x_sc_r) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc_r, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc_r, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_c1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_c1.template operator()<0>();
                run_c1.template operator()<1>();
                run_c1.template operator()<2>();
                run_c1.template operator()<3>();
                run_c1.template operator()<4>();
                run_c1.template operator()<5>();
                run_c1.template operator()<6>();
                run_c1.template operator()<7>();
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (!is_up && g == 0) {
                s_gate[0][sub_w][t * 2 + 0] = d0;
                s_gate[0][sub_w][t * 2 + 1] = d1;
            }
            __syncthreads();
            if (is_up && g == 0) {
                const float g0 = s_gate[0][sub_w][t * 2 + 0];
                const float g1 = s_gate[0][sub_w][t * 2 + 1];
                *reinterpret_cast<__nv_bfloat162*>(&s_bf16[0][sub_w * 8 + t * 2]) =
                    __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
            }
            __syncthreads();
            if (warp < 2) {
                const int h32 = warp; // 0 -> cols 0..31, 1 -> cols 32..63
                const float v = __bfloat162float(s_bf16[0][h32 * 32 + lane]);
                float amax = fabsf(v);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
                mid_fp8_out[static_cast<size_t>(slot0) * N + nb * 64 + h32 * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
                if (lane == 0) mid_sc_out[static_cast<size_t>(slot0) * n_sc_blk + nb * 2 + h32] = sc_u8;
            }
        } else {
            if (tid < 32) {
                const int sl = (tid < cnt) ? grp_slots[grp * GRP_MAX + tid] : 0;
                s_slots[tid] = sl;
                s_xrows[tid] = sl / topk;
            }
            __syncthreads();

            auto load_x_stage = [&](int st, int kb0) {
                const int kb_rem = min(8, K_blk - kb0);
                const int tot_u4 = cnt * 16;
                if (tid < tot_u4) {
                    const int rm  = tid >> 4;
                    const int c16 = tid & 15;
                    const uint4 xv = (c16 < kb_rem * 2)
                        ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(s_xrows[rm]) * K + kb0 * 32) + c16)
                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = xv;
                }
                if (tid < 32) {
                    if (tid < cnt) {
                        const uint8_t* xp = x_sc + static_cast<size_t>(s_xrows[tid]) * K_blk;
                        const bool al4 = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);
                        s_xsc[st][tid][0] = mxfp4_load_sc4(xp, kb0, min(4, kb_rem), al4);
                        s_xsc[st][tid][1] = (kb_rem > 4) ? mxfp4_load_sc4(xp, kb0 + 4, kb_rem - 4, al4) : 0x7F7F7F7Fu;
                    } else {
                        s_xsc[st][tid][0] = 0x7F7F7F7Fu;
                        s_xsc[st][tid][1] = 0x7F7F7F7Fu;
                    }
                }
            };

            const int kb_rem0 = min(8, K_blk);
            load_x_stage(0, 0);
            uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;
            __syncthreads(); // s_x[0] & s_xsc[0] ready!

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            const bool hi_rows = (cnt > 16);
            int st = 0;

            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp(); // per-warp s_w[warp] -> NO __syncthreads() needed!

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                    load_x_stage(st ^ 1, kb0 + 8);
                }

                const uint32_t sa_lo0 = (t < 2) ? s_xsc[st][(t & 1) * 8 + g][0] : 0x7F7F7F7Fu;
                const uint32_t sa_hi0 = (t < 2) ? s_xsc[st][(t & 1) * 8 + g][1] : 0x7F7F7F7Fu;
                const uint32_t sa_lo1 = (hi_rows && t < 2) ? s_xsc[st][16 + (t & 1) * 8 + g][0] : 0x7F7F7F7Fu;
                const uint32_t sa_hi1 = (hi_rows && t < 2) ? s_xsc[st][16 + (t & 1) * 8 + g][1] : 0x7F7F7F7Fu;

                auto run_cm = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const uint32_t sb_c = (C < 4) ? sb_lo_cur : sb_hi_cur;
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < cnt) ? s_x[st][r0][C * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < cnt) ? s_x[st][r1][C * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < cnt) ? s_x[st][r0][C * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < cnt) ? s_x[st][r1][C * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, (C < 4) ? sa_lo0 : sa_hi0, sb_c);
                    if (hi_rows) {
                        const int r2 = g + 16, r3 = g + 24;
                        const uint32_t c0 = (r2 < cnt) ? s_x[st][r2][C * 8 + t]     : 0u;
                        const uint32_t c1 = (r3 < cnt) ? s_x[st][r3][C * 8 + t]     : 0u;
                        const uint32_t c2 = (r2 < cnt) ? s_x[st][r2][C * 8 + 4 + t] : 0u;
                        const uint32_t c3 = (r3 < cnt) ? s_x[st][r3][C * 8 + 4 + t] : 0u;
                        qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, (C < 4) ? sa_lo1 : sa_hi1, sb_c);
                    }
                };
                run_cm.template operator()<0>();
                run_cm.template operator()<1>();
                run_cm.template operator()<2>();
                run_cm.template operator()<3>();
                run_cm.template operator()<4>();
                run_cm.template operator()<5>();
                run_cm.template operator()<6>();
                run_cm.template operator()<7>();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
                if (has_next) {
                    __syncthreads();
                    st ^= 1;
                }
            }
            __syncthreads(); // Ensure all warps finished reading s_x before aliasing s_gate/s_bf16!

            auto emit_qfp8 = [&](int m_off, int m_cnt, float a0, float a1, float a2, float a3) {
                if (!is_up) {
                    if (g < m_cnt) {
                        s_gate[g][sub_w][t * 2 + 0] = a0;
                        s_gate[g][sub_w][t * 2 + 1] = a1;
                    }
                    if (g + 8 < m_cnt) {
                        s_gate[g + 8][sub_w][t * 2 + 0] = a2;
                        s_gate[g + 8][sub_w][t * 2 + 1] = a3;
                    }
                }
                __syncthreads();
                if (is_up) {
                    if (g < m_cnt) {
                        const float g0 = s_gate[g][sub_w][t * 2 + 0];
                        const float g1 = s_gate[g][sub_w][t * 2 + 1];
                        *reinterpret_cast<__nv_bfloat162*>(&s_bf16[g][sub_w * 8 + t * 2]) =
                            __floats2bfloat162_rn(ds_swiglu(g0, a0, swiglu_limit), ds_swiglu(g1, a1, swiglu_limit));
                    }
                    if (g + 8 < m_cnt) {
                        const float g0 = s_gate[g + 8][sub_w][t * 2 + 0];
                        const float g1 = s_gate[g + 8][sub_w][t * 2 + 1];
                        *reinterpret_cast<__nv_bfloat162*>(&s_bf16[g + 8][sub_w * 8 + t * 2]) =
                            __floats2bfloat162_rn(ds_swiglu(g0, a2, swiglu_limit), ds_swiglu(g1, a3, swiglu_limit));
                    }
                }
                __syncthreads();
                const int tot_blk = m_cnt * 2;
                for (int rb_i = warp; rb_i < tot_blk; rb_i += 16) {
                    const int r   = rb_i >> 1;
                    const int h32 = rb_i & 1;
                    const float v = __bfloat162float(s_bf16[r][h32 * 32 + lane]);
                    float amax = fabsf(v);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
                    const int sl = s_slots[m_off + r];
                    mid_fp8_out[static_cast<size_t>(sl) * N + nb * 64 + h32 * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
                    if (lane == 0) mid_sc_out[static_cast<size_t>(sl) * n_sc_blk + nb * 2 + h32] = sc_u8;
                }
            };
            emit_qfp8(0, min(16, cnt), d0, d1, d2, d3);
            if (hi_rows) {
                __syncthreads();
                emit_qfp8(16, cnt - 16, e0, e1, e2, e3);
            }
        }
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

// Wave 3G: M==1 Fused MXFP4 Pair + SwiGLU -> Direct MXFP8 (E4M3 + UE8M0) Quant Epilogue (0-ULP bit-identical!)
//   - 256t = 4 Gate + 4 Up warps = BN=32 cols (exact 1x32 MXFP8 scale group!), 128B full-line K_STEP=256 prefetch
//   - Eliminates d_mid_raw BF16 DRAM write/read AND all 40 launch_mxfp4_quant(mid) kernel launches per M=1 step!
__global__ void __launch_bounds__(256, 4) k_mxfp4_pair_swiglu_qfp8_m1(
    const uint8_t* __restrict__ x_fp8,            // [1, K] E4M3
    const uint8_t* __restrict__ x_sc,             // [1, K/32] UE8M0
    const int32_t* __restrict__ topk_ids,         // [routes]
    const uint8_t* __restrict__ g_w,              // [E, N, K/2]
    const uint8_t* __restrict__ g_sc,             // [E, N, K/32]
    const uint8_t* __restrict__ u_w,              // [E, N, K/2]
    const uint8_t* __restrict__ u_sc,             // [E, N, K/32]
    uint8_t* __restrict__ mid_fp8_out,            // [routes, N] E4M3
    uint8_t* __restrict__ mid_sc_out,             // [routes, N/32] UE8M0
    int N, int K, int routes, float swiglu_limit
) {
    const int grp = static_cast<int>(blockIdx.y);
    const int nb  = static_cast<int>(blockIdx.x); // 0 .. (N>>5)-1
    if (grp >= routes || nb * 32 >= N) return;

    alignas(16) __shared__ uint32_t s_w[8][8][36]; // 9,216 B (0 bank conflicts!)
    __shared__ float         s_gate[4][10];
    __shared__ __nv_bfloat16 s_bf16[32];

    const int tid   = threadIdx.x;                 // 0..255
    const int warp  = tid >> 5;                    // 0..7
    const int lane  = tid & 31;
    const bool is_up = (warp >= 4);
    const int sub_w = warp & 3;                    // 0..3
    const int g     = lane >> 2;                   // 0..7
    const int t     = lane & 3;                    // 0..3
    const int r_ld  = lane >> 3;                   // 0..3
    const int c_ld  = lane & 7;                    // 0..7 (128B full cache line!)
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_blk  = K >> 5;

    const int e    = topk_ids[grp];
    const int row0 = nb * 32 + sub_w * 8;
    const uint8_t* w_base  = is_up ? u_w  : g_w;
    const uint8_t* sc_base = is_up ? u_sc : g_sc;

    const uint8_t* w_grp  = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
    const uint8_t* w_ld0  = w_grp + static_cast<size_t>(r_ld) * K_half;
    const uint8_t* w_ld1  = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
    const uint8_t* sc_row = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
    const bool w_sc_al4   = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const bool x_sc_al4   = ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);

    const int kb_rem0 = min(8, K_blk);
    uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
    uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
    uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
        const int kb_rem = min(8, K_blk - kb0);
        const bool has_next = (kb0 + 8 < K_blk);
        *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
        *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
        __syncwarp();

        uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
        if (has_next) {
            const int kb_rem_n = min(8, K_blk - (kb0 + 8));
            if (c_ld < kb_rem_n) {
                v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
            }
            sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
            sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
        }
        const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
        const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

        auto run_s1 = [&]<int C>() {
            if (C >= kb_rem) return;
            const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
            const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
            const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
            const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
            const int kw = (kb0 + C) * 8;
            const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
            const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
            qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
        };
        run_s1.template operator()<0>();
        run_s1.template operator()<1>();
        run_s1.template operator()<2>();
        run_s1.template operator()<3>();
        run_s1.template operator()<4>();
        run_s1.template operator()<5>();
        run_s1.template operator()<6>();
        run_s1.template operator()<7>();
        if (has_next) __syncwarp();
        v0_cur = v0_nxt; v1_cur = v1_nxt;
        sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
    }

    if (!is_up && g == 0) {
        s_gate[sub_w][t * 2 + 0] = d0;
        s_gate[sub_w][t * 2 + 1] = d1;
    }
    __syncthreads();
    if (is_up && g == 0) {
        const float g0 = s_gate[sub_w][t * 2 + 0];
        const float g1 = s_gate[sub_w][t * 2 + 1];
        *reinterpret_cast<__nv_bfloat162*>(&s_bf16[sub_w * 8 + t * 2]) =
            __floats2bfloat162_rn(ds_swiglu(g0, d0, swiglu_limit), ds_swiglu(g1, d1, swiglu_limit));
    }
    __syncthreads();
    if (warp == 0) {
        const float v = __bfloat162float(s_bf16[lane]);
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
        mid_fp8_out[static_cast<size_t>(grp) * N + nb * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
        if (lane == 0) mid_sc_out[static_cast<size_t>(grp) * (N >> 5) + nb] = sc_u8;
    }
}

// Wave 3G: M==1 Fused MXFP4 Down + Weighted BF16 Residual Combine (0-ULP bit-identical!)
//   - 64t = 2 warps = BN=16, loops r=0..topk-1 in registers -> BF16 round -> exact fmaf combine onto y_out
//   - Eliminates d_down_slot DRAM write/read, 40 k_moe_combine_bf16 launches, and 6x CTA startup overhead!
__global__ void __launch_bounds__(64, 16) k_mxfp4_down_combine_m1(
    const uint8_t* __restrict__ mid_fp8,          // [topk, K] E4M3
    const uint8_t* __restrict__ mid_sc,           // [topk, K/32] UE8M0
    const int32_t* __restrict__ topk_ids,         // [topk]
    const float* __restrict__ topk_wts,           // [topk]
    const uint8_t* __restrict__ d_w,              // [E, N, K/2]
    const uint8_t* __restrict__ d_sc,             // [E, N, K/32]
    __nv_bfloat16* __restrict__ y_out,            // [1, N]
    int N, int K, int topk, bool add_to_y
) {
    const int rb = static_cast<int>(blockIdx.x);
    const int warp = threadIdx.x >> 5;            // 0..1
    const int lane = threadIdx.x & 31;
    const int row0_w = rb * 16 + warp * 8;
    if (row0_w >= N) return;

    alignas(16) __shared__ uint32_t s_w[2][8][36]; // 2,304 B
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
    const int K_half = K >> 1;
    const int K_blk  = K >> 5;
    const int col0   = row0_w + t * 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (g == 0 && add_to_y) {
        const uint32_t y2 = *reinterpret_cast<const uint32_t*>(y_out + col0);
        acc0 = __uint_as_float(y2 << 16);
        acc1 = __uint_as_float(y2 & 0xffff0000u);
    }

    // Wave 3L: Cross-expert prefetch of next active expert's kb0=0 weights (hides 5 of 6 cold DRAM stalls, 0-ULP identical!)
    int r_cur = 0;
    while (r_cur < topk && topk_wts[r_cur] == 0.0f) ++r_cur;
    if (r_cur < topk) {
        const int kb_rem0 = min(8, K_blk);
        int e_cur = topk_ids[r_cur];
        const uint8_t* w_grp   = d_w + (static_cast<size_t>(e_cur) * N + row0_w) * K_half;
        const uint8_t* w_ld0   = w_grp + static_cast<size_t>(r_ld) * K_half;
        const uint8_t* w_ld1   = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
        const uint8_t* sc_row  = (t == 0) ? (d_sc + (static_cast<size_t>(e_cur) * N + row0_w + g) * K_blk) : nullptr;
        bool w_sc_al4 = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

        uint4 v0_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_cur = (c_ld < kb_rem0) ? ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb_lo_cur = mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
        uint32_t sb_hi_cur = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

        while (r_cur < topk) {
            const float wt = topk_wts[r_cur];
            int r_nxt = r_cur + 1;
            while (r_nxt < topk && topk_wts[r_nxt] == 0.0f) ++r_nxt;
            const uint8_t* w_ld0_ne = nullptr;
            const uint8_t* w_ld1_ne = nullptr;
            const uint8_t* sc_row_ne = nullptr;
            bool w_sc_al4_ne = false;
            if (r_nxt < topk) {
                const int e_nxt = topk_ids[r_nxt];
                const uint8_t* wg_ne = d_w + (static_cast<size_t>(e_nxt) * N + row0_w) * K_half;
                w_ld0_ne = wg_ne + static_cast<size_t>(r_ld) * K_half;
                w_ld1_ne = wg_ne + static_cast<size_t>(r_ld + 4) * K_half;
                sc_row_ne = (t == 0) ? (d_sc + (static_cast<size_t>(e_nxt) * N + row0_w + g) * K_blk) : nullptr;
                w_sc_al4_ne = (sc_row_ne != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row_ne) & 3u) == 0u);
            }
            const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(r_cur) * K);
            const uint8_t* x_sc_r0 = mid_sc + static_cast<size_t>(r_cur) * K_blk;
            const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc_r0) & 3u) == 0u);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                } else if (r_nxt < topk) {
                    if (c_ld < kb_rem0) {
                        v0_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0_ne) + c_ld);
                        v1_nxt = ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1_ne) + c_ld);
                    }
                    sb_lo_nxt = mxfp4_load_sc4(sc_row_ne, 0, min(4, kb_rem0), w_sc_al4_ne);
                    sb_hi_nxt = (kb_rem0 > 4) ? mxfp4_load_sc4(sc_row_ne, 4, kb_rem0 - 4, w_sc_al4_ne) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? mxfp4_load_sc4(x_sc_r0, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? mxfp4_load_sc4(x_sc_r0, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s1 = [&]<int C>() {
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s1.template operator()<0>();
                run_s1.template operator()<1>();
                run_s1.template operator()<2>();
                run_s1.template operator()<3>();
                run_s1.template operator()<4>();
                run_s1.template operator()<5>();
                run_s1.template operator()<6>();
                run_s1.template operator()<7>();
                __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (g == 0) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(d0, d1);
                const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
                acc0 = fmaf(wt, __uint_as_float(u2 << 16), acc0);
                acc1 = fmaf(wt, __uint_as_float(u2 & 0xffff0000u), acc1);
            }
            r_cur = r_nxt;
            w_ld0 = w_ld0_ne; w_ld1 = w_ld1_ne;
            sc_row = sc_row_ne; w_sc_al4 = w_sc_al4_ne;
        }
    }
    if (g == 0) {
        *reinterpret_cast<__nv_bfloat162*>(y_out + col0) = __floats2bfloat162_rn(acc0, acc1);
    }
}

// Native MXFP4 Blackwell QMMA.SF Prefill TC Kernel v2 (BM in {32, 64, 128}, BK = 64, 8 warps = 256t):
//   - IS_PAIR == true  (BN = 64):  Warp-Split Gate (Warps 0..3) / Up (Warps 4..7), 0-bank-conflict XOR-swizzled
//                                  sA + hardware ldmatrix.x4 + conflict-free LDS.32 sB + union s_ep[32][72] +
//                                  Fused 0-ULP BF16->MXFP8 (E4M3 + UE8M0) Quant Epilogue (zero d_mid_raw traffic!)
//   - IS_PAIR == false (BN = 128): WM_WARPS=2, WN_WARPS=4 (2x fewer mid_fp8 DRAM reads & 2x fewer Down tiles!)
//   - Exact same hardware QMMA.SF & ascending K-block order as Decode -> 100% 0-ULP Decode == Prefill!
template <int BM, bool IS_PAIR>
__global__ void __launch_bounds__(256, (BM == 128) ? 2 : ((BM == 64) ? 3 : 4)) k_mxfp4_pf_tc(
    const uint8_t* __restrict__ x_fp8,            // [M or routes, K] E4M3
    const uint8_t* __restrict__ x_sc,             // [M or routes, K/32] UE8M0
    const int32_t* __restrict__ sorted_slots,     // [routes] (only used when IS_PAIR)
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]: (e, start, cnt, nb)
    const int32_t* __restrict__ d_num_tiles,      // [8]: [0..2]=counts, [3..5]=offsets
    int32_t* __restrict__ d_tile_ctr,             // [4]: [0..2]=dynamic counters
    const uint8_t* __restrict__ w0_ptr,           // [E, N, K/2] (Gate or Down)
    const uint8_t* __restrict__ sc0_ptr,          // [E, N, K/32]
    const uint8_t* __restrict__ w1_ptr,           // [E, N, K/2] (Up, when IS_PAIR)
    const uint8_t* __restrict__ sc1_ptr,          // [E, N, K/32]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N] (Down or IS_PAIR fallback)
    uint8_t* __restrict__ out_fp8,                // [routes, N] (IS_PAIR fused MXFP8 quant output!)
    uint8_t* __restrict__ out_sc,                 // [routes, N/32] (IS_PAIR fused UE8M0 scale output!)
    int N, int K, int topk, float swiglu_limit, int bucket
) {
    const int n_tiles = d_num_tiles[bucket];
    if (n_tiles <= 0) return;
    const int t_base = d_num_tiles[3 + bucket];

    constexpr int BN       = IS_PAIR ? 64 : 128;
    constexpr int WM_WARPS = 2;                   // Same 2 M-warps for ALL BM in {32,64,128} & both Pair/Down!
    constexpr int WM_TILES = (BM / WM_WARPS) / 16;// 1 (BM=32), 2 (BM=64), 4 (BM=128)
    constexpr int WN_TILES = 4;                   // 32 cols/warp = EXACTLY 1 MXFP4 scale block per warp!

    union alignas(16) SmemOverlay {
        struct {
            uint32_t sA[2][BM][16];               // 0-padding XOR-swizzled ldmatrix.x4 tile!
            uint32_t sB0[2][BN][8];               // 0-padding XOR-swizzled LDS.32 tile!
            uint32_t sB1[IS_PAIR ? 2 : 1][IS_PAIR ? 64 : 1][IS_PAIR ? 8 : 1];
        } m;
        float s_ep[IS_PAIR ? 32 : 1][IS_PAIR ? 72 : 1]; // 9,216 B <= 12,288 B (0 extra SMEM!)
    };
    __shared__ SmemOverlay smem;
    __shared__ uint16_t sA_sc[2][BM];
    __shared__ uint16_t sB0_sc[2][BN];
    __shared__ uint16_t sB1_sc[IS_PAIR ? 2 : 1][IS_PAIR ? 64 : 1];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int      s_tidx;

    const int tid    = threadIdx.x;               // 0..255
    const int warp   = tid >> 5;                  // 0..7
    const int lane   = tid & 31;
    const int g      = lane >> 2;                 // 0..7
    const int t      = lane & 3;                  // 0..3
    const int la_row  = lane & 15;                // 0..15 (ldmatrix.x4)
    const int la_half = lane >> 4;                // 0..1  (ldmatrix.x4)
    const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;

    const bool is_up = IS_PAIR && (warp >= 4);
    const int  wm    = IS_PAIR ? ((warp & 3) >> 1) : (warp >> 2); // 0..1
    const int  wn    = IS_PAIR ? (warp & 1)        : (warp & 3);  // 0..1 (Pair) or 0..3 (Down)
    const int  m_base   = wm * (WM_TILES * 16);
    const int  n_base_w = wn * 32;
    const int  K_half   = K >> 1;
    const int  K_blk    = K >> 5;

    while (true) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr + bucket, 1);
        __syncthreads();
        const int tidx = s_tidx;
        if (tidx >= n_tiles) break;

        const int4 meta  = reinterpret_cast<const int4*>(tile_meta)[t_base + tidx];
        const int e      = meta.x;
        const int start  = meta.y;
        const int cnt    = meta.z;
        const int n_base = meta.w * BN;

        if (tid < BM) {
            if (tid < cnt) {
                s_xrow[tid] = IS_PAIR ? (sorted_slots[start + tid] / topk) : (start + tid);
            } else {
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        const size_t e_off = static_cast<size_t>(e) * N + n_base;
        const uint8_t* w0_e  = w0_ptr  + e_off * K_half;
        const uint8_t* sc0_e = sc0_ptr + e_off * K_blk;
        const uint8_t* w1_e  = IS_PAIR ? (w1_ptr  + e_off * K_half) : nullptr;
        const uint8_t* sc1_e = IS_PAIR ? (sc1_ptr + e_off * K_blk)  : nullptr;

        auto load_stage = [&](int st, int k0) {
            const int kb0 = k0 >> 5;
            constexpr int TOT_A_U4 = BM * 4;
#pragma unroll
            for (int idx = tid; idx < TOT_A_U4; idx += 256) {
                const int rm  = idx >> 2;
                const int c16 = idx & 3;
                const bool valid = (rm < cnt);
                cp_async16(&smem.m.sA[st][rm][swz_mxfp4_a(rm, c16)],
                           x_fp8 + static_cast<size_t>(s_xrow[rm]) * K + k0 + c16 * 16,
                           valid);
            }
            if constexpr (IS_PAIR) {
                if (tid < 128) {
                    const int rn  = tid >> 1;
                    const int c16 = tid & 1;
                    const bool valid = (n_base + rn < N);
                    cp_async16_cg_sz(&smem.m.sB0[st][rn][swz_mxfp4_b(rn, c16)],
                                     w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16,
                                     valid ? 16 : 0);
                } else {
                    const int tid1 = tid - 128;
                    const int rn   = tid1 >> 1;
                    const int c16  = tid1 & 1;
                    const bool valid = (n_base + rn < N);
                    cp_async16_cg_sz(&smem.m.sB1[st][rn][swz_mxfp4_b(rn, c16)],
                                     w1_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16,
                                     valid ? 16 : 0);
                }
            } else {
                const int rn  = tid >> 1;         // 0..127
                const int c16 = tid & 1;          // 0..1
                const bool valid = (n_base + rn < N);
                cp_async16_cg_sz(&smem.m.sB0[st][rn][swz_mxfp4_b(rn, c16)],
                                 w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16,
                                 valid ? 16 : 0);
            }
            if (tid < BM) {
                sA_sc[st][tid] = (tid < cnt)
                    ? __ldg(reinterpret_cast<const uint16_t*>(x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
            if (tid < BN) {
                const bool valid = (n_base + tid < N);
                sB0_sc[st][tid] = valid
                    ? __ldg(reinterpret_cast<const uint16_t*>(sc0_e + static_cast<size_t>(tid) * K_blk + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
                if constexpr (IS_PAIR) {
                    sB1_sc[st][tid] = valid
                        ? __ldg(reinterpret_cast<const uint16_t*>(sc1_e + static_cast<size_t>(tid) * K_blk + kb0))
                        : static_cast<uint16_t>(0x7F7Fu);
                }
            }
        };

        load_stage(0, 0);
        cp_async_commit_grp();
        cp_async_wait_grp<0>();
        __syncthreads();

        float acc[WM_TILES][WN_TILES][4];
#pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
#pragma unroll
            for (int nt = 0; nt < WN_TILES; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        for (int k0 = 0; k0 < K; k0 += 64) {
            const int st = (k0 >> 6) & 1;
            if (k0 + 64 < K) {
                load_stage(st ^ 1, k0 + 64);
                cp_async_commit_grp();
            }

            uint32_t sa_r[WM_TILES];
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                const int rm = m_base + mt * 16 + (t & 1) * 8 + g;
                sa_r[mt] = (t < 2) ? static_cast<uint32_t>(sA_sc[st][rm]) : 0x7F7F7F7Fu;
            }
            const uint32_t (*sB_cur)[8] = smem.m.sB0[st];
            const uint16_t*  sB_sc_cur  = sB0_sc[st];
            if constexpr (IS_PAIR) {
                if (is_up) {
                    sB_cur    = smem.m.sB1[st];
                    sB_sc_cur = sB1_sc[st];
                }
            }

            uint32_t sb_r[WN_TILES];
#pragma unroll
            for (int nt = 0; nt < WN_TILES; ++nt) {
                const int rn = n_base_w + nt * 8 + g;
                sb_r[nt] = (t == 0) ? static_cast<uint32_t>(sB_sc_cur[rn]) : 0x7F7F7F7Fu;
            }

            auto run_ks = [&]<int KS>() {
                uint32_t a0_r[WM_TILES], a1_r[WM_TILES], a2_r[WM_TILES], a3_r[WM_TILES];
                const int c16_a = KS * 2 + la_half;
#pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    const int r_ld = m_base + mt * 16 + la_row;
                    ldmatrix_x4(a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt],
                                &smem.m.sA[st][r_ld][swz_mxfp4_a(r_ld, c16_a)]);
                }
#pragma unroll
                for (int nt = 0; nt < WN_TILES; ++nt) {
                    const int rn = n_base_w + nt * 8 + g;
                    const int b_off = swz_mxfp4_b(rn, KS);
                    const uint32_t p0 = sB_cur[rn][b_off + (t >> 1)];
                    const uint32_t p1 = sB_cur[rn][b_off + 2 + (t >> 1)];
                    const uint32_t b0 = mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = mxfp4_unpack4_b8_sel(p1, perm_sel);
#pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        qmma_sf_16832_e4m3_e2m1<KS, 0, KS, 0>(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b0, b1, sa_r[mt], sb_r[nt]);
                    }
                }
            };
            run_ks.template operator()<0>();
            run_ks.template operator()<1>();

            if (k0 + 64 < K) {
                cp_async_wait_grp<0>();
                __syncthreads();
            }
        }

        if constexpr (IS_PAIR) {
            __syncthreads();                      // sA/sB dead -> safe to alias smem.s_ep!
            const bool fuse_quant = (out_fp8 != nullptr && out_sc != nullptr && ((N & 63) == 0));
            const int N_blk = N >> 5;
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                if (!is_up) {
#pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        const int c_ep = wn * 32 + nt * 8 + t * 2;
                        *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g][c_ep])     = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                        *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
                __syncthreads();
                if (is_up) {
                    const int r_base = m_base + mt * 16 + g;
                    if (fuse_quant) {
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r    = r_base + r_sub * 8;
                            const int r_ep = wm * 16 + g + r_sub * 8;
                            float f0[4], f1[4];
                            float amax = 0.0f;
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[r_ep][wn * 32 + nt * 8 + t * 2]);
                                const float u0 = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                const float u1 = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    ds_swiglu(gv.x, u0, swiglu_limit), ds_swiglu(gv.y, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                f0[nt] = __uint_as_float(bu << 16);
                                f1[nt] = __uint_as_float(bu & 0xffff0000u);
                                amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                            }
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                            const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

                            uint32_t q16[4];
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                __nv_fp8_e4m3 q0(fminf(fmaxf(f0[nt] * inv_sc, -448.0f), 448.0f));
                                __nv_fp8_e4m3 q1(fminf(fmaxf(f1[nt] * inv_sc, -448.0f), 448.0f));
                                q16[nt] = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q0)) |
                                          (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q1)) << 8);
                            }
                            const uint32_t pack01 = q16[0] | (q16[1] << 16);
                            const uint32_t pack23 = q16[2] | (q16[3] << 16);
                            const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                            const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                            const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                            const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                            const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                            const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                            const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                            const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                            if (r < cnt) {
                                uint2 out2;
                                if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                                else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                                else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                                else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                                const int col_blk = n_base + wn * 32;
                                *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(start + r) * N + col_blk + t * 8) = out2;
                                if (t == 0) out_sc[static_cast<size_t>(start + r) * N_blk + (col_blk >> 5)] = sc_u8;
                            }
                        }
                    } else {
                        const int r0 = r_base, r1 = r_base + 8;
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            const int col = n_base + wn * 32 + nt * 8 + t * 2;
                            if (col + 1 < N) {
                                if (r0 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[wm * 16 + g][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][0], swiglu_limit),
                                                              ds_swiglu(gv.y, acc[mt][nt][1], swiglu_limit));
                                }
                                if (r1 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[wm * 16 + g + 8][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][2], swiglu_limit),
                                                              ds_swiglu(gv.y, acc[mt][nt][3], swiglu_limit));
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Down projection coalesced BF16 epilogue (written in contiguous expert-sorted order!)
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                const int r0 = m_base + mt * 16 + g;
                const int r1 = r0 + 8;
#pragma unroll
                for (int nt = 0; nt < WN_TILES; ++nt) {
                    const int col = n_base + n_base_w + nt * 8 + t * 2;
                    if (col + 1 < N) {
                        if (r0 < cnt) {
                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                        }
                        if (r1 < cnt) {
                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Vectorized 4-lane sub-warp BF16 -> OCP MXFP4 (E2M1 x2 + 1x32 UE8M0) activation quantizer
__global__ void __launch_bounds__(256, 4) k_mxfp4_quant_bf16_to_e2m1_ue8m0(
    const __nv_bfloat16* __restrict__ x,          // [rows, K]
    uint8_t* __restrict__ out_fp4,                // [rows, K/2]
    uint8_t* __restrict__ out_sc,                 // [rows, K/32]
    int rows, int K
) {
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    const int K_blk  = K >> 5;
    if (blk_id >= rows * K_blk) return;

    const int r  = blk_id / K_blk;
    const int kb = blk_id - r * K_blk;
    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + base));

    const float v0 = __uint_as_float(xv.x << 16), v1 = __uint_as_float(xv.x & 0xffff0000u);
    const float v2 = __uint_as_float(xv.y << 16), v3 = __uint_as_float(xv.y & 0xffff0000u);
    const float v4 = __uint_as_float(xv.z << 16), v5 = __uint_as_float(xv.z & 0xffff0000u);
    const float v6 = __uint_as_float(xv.w << 16), v7 = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    const uint32_t pk =
         cvt_f32x2_e2m1x2_moe(v0 * inv_sc, v1 * inv_sc)        |
        (cvt_f32x2_e2m1x2_moe(v2 * inv_sc, v3 * inv_sc) <<  8) |
        (cvt_f32x2_e2m1x2_moe(v4 * inv_sc, v5 * inv_sc) << 16) |
        (cvt_f32x2_e2m1x2_moe(v6 * inv_sc, v7 * inv_sc) << 24);
    *reinterpret_cast<uint32_t*>(
        out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb) * 16ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) out_sc[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
}

// ============================================================================
// Wave 2A: Native Blackwell 492.7-TFLOPS MXFP4 x MXFP4 (m16n8k64.mxf4) MoE Prefill!
//   - BK = 128 elements (64 bytes/row) -> 2x Tensor Core throughput vs e4m3_e2m1!
//   - Direct ldmatrix.x4 on BOTH sA and sB (ZERO nibble unpacking, ZERO prmt/shfl!)
//   - Safe K % 128 == 64 tail handling for TP=4 Down (K = 576 = 4*128 + 64!)
//   - Fused SwiGLU -> MXFP4 (E2M1 + UE8M0) epilogue (4x less DRAM traffic than BF16!)
// ============================================================================
template <int BM, bool IS_PAIR>
__global__ void __launch_bounds__(256, (BM == 128) ? 2 : ((BM == 64) ? 3 : 4)) k_mxfp4_pf_k64_tc(
    const uint8_t* __restrict__ x_fp4,            // [M or routes, K/2] E2M1
    const uint8_t* __restrict__ x_sc,             // [M or routes, K/32] UE8M0
    const int32_t* __restrict__ sorted_slots,     // [routes] (IS_PAIR)
    const int32_t* __restrict__ tile_meta,        // [max_tiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [8]
    int32_t* __restrict__ d_tile_ctr,             // [4]
    const uint8_t* __restrict__ w0_ptr,           // [E, N, K/2]
    const uint8_t* __restrict__ sc0_ptr,          // [E, N, K/32]
    const uint8_t* __restrict__ w1_ptr,           // [E, N, K/2] (Up)
    const uint8_t* __restrict__ sc1_ptr,          // [E, N, K/32]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    uint8_t* __restrict__ out_fp4,                // [routes, N/2] (IS_PAIR fused MXFP4 output!)
    uint8_t* __restrict__ out_sc,                 // [routes, N/32] (IS_PAIR fused UE8M0 output!)
    int N, int K, int topk, float swiglu_limit, int bucket
) {
    const int n_tiles = d_num_tiles[bucket];
    if (n_tiles <= 0) return;
    const int t_base = d_num_tiles[3 + bucket];

    constexpr int BN       = IS_PAIR ? 64 : 128;
    constexpr int WM_WARPS = 2;
    constexpr int WM_TILES = (BM / WM_WARPS) / 16;// 1 (BM=32), 2 (BM=64), 4 (BM=128)
    constexpr int WN_TILES = 4;                   // 32 cols/warp = 1 exact UE8M0 block!

    union alignas(16) SmemOverlay {
        struct {
            uint32_t sA[2][BM][16];               // 64B/row = 128 E2M1 elems (0 bank conflicts!)
            uint32_t sB0[2][BN][16];              // 64B/row = 128 E2M1 elems (direct ldmatrix.x4!)
            uint32_t sB1[IS_PAIR ? 2 : 1][IS_PAIR ? 64 : 1][IS_PAIR ? 16 : 1];
        } m;
        float s_ep[IS_PAIR ? 32 : 1][IS_PAIR ? 72 : 1];
    };
    __shared__ SmemOverlay smem;
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint32_t sB0_sc[2][BN];
    __shared__ uint32_t sB1_sc[IS_PAIR ? 2 : 1][IS_PAIR ? 64 : 1];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int      s_tidx;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const bool is_up = IS_PAIR && (warp >= 4);
    const int  wm    = IS_PAIR ? ((warp & 3) >> 1) : (warp >> 2);
    const int  wn    = IS_PAIR ? (warp & 1)        : (warp & 3);
    const int  m_base   = wm * (WM_TILES * 16);
    const int  n_base_w = wn * 32;
    const int  K_half   = K >> 1;
    const int  K_blk    = K >> 5;

    while (true) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr + bucket, 1);
        __syncthreads();
        const int tidx = s_tidx;
        if (tidx >= n_tiles) break;

        const int4 meta   = reinterpret_cast<const int4*>(tile_meta)[t_base + tidx];
        const int e       = meta.x;
        const int start0  = meta.y;
        const int tot_cnt = meta.z;
        const int n_base  = meta.w * BN;
        const bool pin_w  = (BM >= 128) && (tot_cnt > BM);

        const size_t e_off = static_cast<size_t>(e) * N + n_base;
        const uint8_t* w0_e  = w0_ptr  + e_off * K_half;
        const uint8_t* sc0_e = sc0_ptr + e_off * K_blk;
        const uint8_t* w1_e  = IS_PAIR ? (w1_ptr  + e_off * K_half) : nullptr;
        const uint8_t* sc1_e = IS_PAIR ? (sc1_ptr + e_off * K_blk)  : nullptr;

        auto load_sc4_safe = [&](const uint8_t* row_sc, int kb0, int kb_rem) -> uint32_t {
            if (kb_rem >= 4) {
                if ((reinterpret_cast<uintptr_t>(row_sc + kb0) & 3u) == 0u) {
                    return __ldg(reinterpret_cast<const uint32_t*>(row_sc + kb0));
                }
                const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0));
                const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0 + 2));
                return lo | (hi << 16);
            }
            return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0)));
        };

        const int m_limit = (BM >= 128) ? tot_cnt : 1;
        for (int m_off = 0; m_off < m_limit; m_off += BM) {
        const int start = (BM >= 128) ? (start0 + m_off) : start0;
        const int cnt   = (BM >= 128) ? min(BM, tot_cnt - m_off) : tot_cnt;

        if (tid < BM) {
            s_xrow[tid] = (tid < cnt) ? (IS_PAIR ? (sorted_slots[start + tid] / topk) : (start + tid)) : 0;
        }
        __syncthreads();

        auto load_stage = [&](int st, int k0) {
            const int kb0    = k0 >> 5;
            const int kb_rem = min(4, K_blk - kb0); // 4 or 2 (for TP=4 Down K=576 tail!)
            constexpr int TOT_A_U4 = BM * 4;
#pragma unroll
            for (int idx = tid; idx < TOT_A_U4; idx += 256) {
                const int rm  = idx >> 2;
                const int c16 = idx & 3;
                const bool valid = (rm < cnt) && (c16 < kb_rem);
                cp_async16_l2_last(&smem.m.sA[st][rm][swz_mxfp4_a(rm, c16)],
                                   x_fp4 + static_cast<size_t>(s_xrow[rm]) * K_half + (k0 >> 1) + c16 * 16,
                                   valid);
            }
            if constexpr (IS_PAIR) {
                // 64 rows x 4 x 16B = 256 u4 for B0 + 256 u4 for B1 (1 u4/thread each!)
                const int rn  = tid >> 2;
                const int c16 = tid & 3;
                const bool valid = (n_base + rn < N) && (c16 < kb_rem);
                const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                const void* p1 = w1_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                if (pin_w) {
                    cp_async16_l2_last(&smem.m.sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid);
                    cp_async16_l2_last(&smem.m.sB1[st][rn][swz_mxfp4_a(rn, c16)], p1, valid);
                } else {
                    cp_async16_cg_l2_first(&smem.m.sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid ? 16 : 0);
                    cp_async16_cg_l2_first(&smem.m.sB1[st][rn][swz_mxfp4_a(rn, c16)], p1, valid ? 16 : 0);
                }
            } else {
                // 128 rows x 4 x 16B = 512 u4 for B0 (2 u4/thread!)
#pragma unroll
                for (int idx = tid; idx < 512; idx += 256) {
                    const int rn  = idx >> 2;
                    const int c16 = idx & 3;
                    const bool valid = (n_base + rn < N) && (c16 < kb_rem);
                    const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                    if (pin_w) cp_async16_l2_last(&smem.m.sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid);
                    else       cp_async16_cg_l2_first(&smem.m.sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid ? 16 : 0);
                }
            }
            if (tid < BM) {
                sA_sc[st][tid] = (tid < cnt)
                    ? load_sc4_safe(x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk, kb0, kb_rem)
                    : 0x7F7F7F7Fu;
            }
            if (tid < BN) {
                const bool valid = (n_base + tid < N);
                sB0_sc[st][tid] = valid ? load_sc4_safe(sc0_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                if constexpr (IS_PAIR) {
                    sB1_sc[st][tid] = valid ? load_sc4_safe(sc1_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                }
            }
        };

        load_stage(0, 0);
        cp_async_commit_grp();
        cp_async_wait_grp<0>();
        __syncthreads();

        float acc[WM_TILES][WN_TILES][4];
#pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt)
#pragma unroll
            for (int nt = 0; nt < WN_TILES; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }

        for (int k0 = 0; k0 < K; k0 += 128) {
            const int st = (k0 >> 7) & 1;
            const bool has_ks1 = (k0 + 64 < K);
            if (k0 + 128 < K) {
                load_stage(st ^ 1, k0 + 128);
                cp_async_commit_grp();
            }

            uint32_t sa_r[WM_TILES];
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                const int rm = m_base + mt * 16 + (t & 1) * 8 + g;
                sa_r[mt] = (t < 2) ? sA_sc[st][rm] : 0x7F7F7F7Fu;
            }
            const uint32_t (*sB_cur)[16] = smem.m.sB0[st];
            const uint32_t*  sB_sc_cur   = sB0_sc[st];
            if constexpr (IS_PAIR) {
                if (is_up) {
                    sB_cur    = smem.m.sB1[st];
                    sB_sc_cur = sB1_sc[st];
                }
            }

            uint32_t sb_r[WN_TILES];
#pragma unroll
            for (int nt = 0; nt < WN_TILES; ++nt) {
                const int rn = n_base_w + nt * 8 + g;
                sb_r[nt] = (t == 0) ? sB_sc_cur[rn] : 0x7F7F7F7Fu;
            }

            auto run_ks = [&](int ks_idx) {
                uint32_t a0_r[WM_TILES], a1_r[WM_TILES], a2_r[WM_TILES], a3_r[WM_TILES];
                const int c16_a = ks_idx * 2 + la_half;
#pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    const int r_ld = m_base + mt * 16 + la_row;
                    ldmatrix_x4(a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt],
                                &smem.m.sA[st][r_ld][swz_mxfp4_a(r_ld, c16_a)]);
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int br = n_base_w + np * 16 + lb_pair * 8 + lb_row;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &sB_cur[br][swz_mxfp4_a(br, ks_idx * 2 + lb_half)]);
#pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        if (ks_idx == 0) {
                            qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1], acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3],
                                a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b0, b1, sa_r[mt], sb_r[np * 2 + 0]);
                            qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1], acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3],
                                a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b2, b3, sa_r[mt], sb_r[np * 2 + 1]);
                        } else {
                            qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1], acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3],
                                a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b0, b1, sa_r[mt], sb_r[np * 2 + 0]);
                            qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1], acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3],
                                a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b2, b3, sa_r[mt], sb_r[np * 2 + 1]);
                        }
                    }
                }
            };
            run_ks(0);
            if (has_ks1) run_ks(1);

            if (k0 + 128 < K) {
                cp_async_wait_grp<0>();
                __syncthreads();
            }
        }

        if constexpr (IS_PAIR) {
            __syncthreads();
            const bool fuse_quant = (out_fp4 != nullptr && out_sc != nullptr && ((N & 63) == 0));
            const int N_blk  = N >> 5;
            const int N_half = N >> 1;
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                if (!is_up) {
#pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        const int c_ep = wn * 32 + nt * 8 + t * 2;
                        *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g][c_ep])     = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                        *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
                __syncthreads();
                if (is_up) {
                    const int r_base = m_base + mt * 16 + g;
                    if (fuse_quant) {
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r    = r_base + r_sub * 8;
                            const int r_ep = wm * 16 + g + r_sub * 8;
                            float f0[4], f1[4];
                            float amax = 0.0f;
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[r_ep][wn * 32 + nt * 8 + t * 2]);
                                const float u0 = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                const float u1 = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    ds_swiglu(gv.x, u0, swiglu_limit), ds_swiglu(gv.y, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                f0[nt] = __uint_as_float(bu << 16);
                                f1[nt] = __uint_as_float(bu & 0xffff0000u);
                                amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                            }
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                            const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
                            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

                            const uint32_t pack =
                                 cvt_f32x2_e2m1x2_moe(f0[0] * inv_sc, f1[0] * inv_sc)        |
                                (cvt_f32x2_e2m1x2_moe(f0[1] * inv_sc, f1[1] * inv_sc) <<  8) |
                                (cvt_f32x2_e2m1x2_moe(f0[2] * inv_sc, f1[2] * inv_sc) << 16) |
                                (cvt_f32x2_e2m1x2_moe(f0[3] * inv_sc, f1[3] * inv_sc) << 24);
                            const uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
                            const uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
                            const uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
                            const uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
                            if (r < cnt) {
                                const int sh = t << 3;
                                const uint32_t out4 =
                                     ((p0 >> sh) & 0xFFu)        |
                                    (((p1 >> sh) & 0xFFu) <<  8) |
                                    (((p2 >> sh) & 0xFFu) << 16) |
                                    (((p3 >> sh) & 0xFFu) << 24);
                                const int col_blk = n_base + wn * 32;
                                *reinterpret_cast<uint32_t*>(
                                    out_fp4 + static_cast<size_t>(start + r) * N_half + (col_blk >> 1) + t * 4) = out4;
                                if (t == 0) out_sc[static_cast<size_t>(start + r) * N_blk + (col_blk >> 5)] = sc_u8;
                            }
                        }
                    } else {
                        const int r0 = r_base, r1 = r_base + 8;
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            const int col = n_base + wn * 32 + nt * 8 + t * 2;
                            if (col + 1 < N) {
                                if (r0 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[wm * 16 + g][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][0], swiglu_limit),
                                                              ds_swiglu(gv.y, acc[mt][nt][1], swiglu_limit));
                                }
                                if (r1 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[wm * 16 + g + 8][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][2], swiglu_limit),
                                                              ds_swiglu(gv.y, acc[mt][nt][3], swiglu_limit));
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            const bool emit_fp8 = (out_fp4 != nullptr && out_sc != nullptr && ((N & 31) == 0));
            const int N_blk = N >> 5;
            if (emit_fp8) {
#pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    const int r_base = m_base + mt * 16 + g;
#pragma unroll
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int r = r_base + r_sub * 8;
                        float f0[4], f1[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            f0[nt] = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                            f1[nt] = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                            amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        uint32_t q16[4];
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            q16[nt] = cvt_f32x2_e4m3x2_moe(f0[nt] * inv_sc, f1[nt] * inv_sc);
                        }
                        const uint32_t pack01 = q16[0] | (q16[1] << 16);
                        const uint32_t pack23 = q16[2] | (q16[3] << 16);
                        const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                        const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                        const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                        const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                        const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                        const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                        const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                        const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                        const int col_blk = n_base + n_base_w;
                        if (r < cnt && col_blk + 31 < N) {
                            uint2 out2;
                            if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                            else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                            else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                            else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                            st_cs_u2_moe(out_fp4 + static_cast<size_t>(start + r) * N + col_blk + t * 8, out2);
                            if (t == 0) st_cs_u8_moe(out_sc + static_cast<size_t>(start + r) * N_blk + (col_blk >> 5), sc_u8);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    const int r0 = m_base + mt * 16 + g;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        const int col = n_base + n_base_w + nt * 8 + t * 2;
                        if (col + 1 < N) {
                            if (r0 < cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                    __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                            }
                            if (r1 < cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                    __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        }
    }
}

// ============================================================================
// Wave 2D: 512-Thread BM=256 Native MXFP4 Prefill TC Kernel (0 spills, L2-pinned x_fp4!)
//   - Covers exp_cnt = 129..256 in 1 single weight read (2x fewer DRAM weight reads!)
//   - Reads 20.97 MB x_fp4 directly with L2::evict_last (100% resident in GB10 24 MB L2!)
//   - Streams weights with L2::evict_first -> zero L2 thrashing!
// ============================================================================
template <bool IS_PAIR>
__global__ void __launch_bounds__(512, 1) k_mxfp4_pf_k64_bm256_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint8_t* __restrict__ w0_ptr,
    const uint8_t* __restrict__ sc0_ptr,
    const uint8_t* __restrict__ w1_ptr,
    const uint8_t* __restrict__ sc1_ptr,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int N, int K, int topk, float swiglu_limit, int bucket
) {
    const int n_tiles = d_num_tiles[bucket];
    if (n_tiles <= 0) return;
    const int t_base = d_num_tiles[3 + bucket];

    constexpr int BM       = 256;
    constexpr int BN       = IS_PAIR ? 64 : 128;
    constexpr int WM_TILES = 4;                   // 64 rows/warp x 4 M-warps = 256!
    constexpr int WN_TILES = 4;                   // 32 cols/warp!

    extern __shared__ uint8_t smem_mx256[];
    uint32_t (*sA)[BM][16]  = reinterpret_cast<uint32_t (*)[BM][16]>(smem_mx256);                          // 32,768 B
    uint32_t (*sB0)[BN][16] = reinterpret_cast<uint32_t (*)[BN][16]>(smem_mx256 + 32768);                  // 8,192 (Pair) or 16,384 (Down)
    uint32_t (*sB1)[64][16] = IS_PAIR ? reinterpret_cast<uint32_t (*)[64][16]>(smem_mx256 + 40960) : nullptr; // 8,192 B
    float    (*s_ep)[72]    = reinterpret_cast<float (*)[72]>(smem_mx256);                                 // 64*72*4 = 18,432 B <= 32,768 B!

    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint32_t sB0_sc[2][BN];
    __shared__ uint32_t sB1_sc[IS_PAIR ? 2 : 1][IS_PAIR ? 64 : 1];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int      s_tidx;

    const int tid    = threadIdx.x;               // 0..511
    const int warp   = tid >> 5;                  // 0..15
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const bool is_up = IS_PAIR && (warp >= 8);
    const int  wm    = IS_PAIR ? ((warp & 7) >> 1) : (warp >> 2); // 0..3
    const int  wn    = IS_PAIR ? (warp & 1)        : (warp & 3);  // 0..1 (Pair) or 0..3 (Down)
    const int  m_base   = wm * 64;
    const int  n_base_w = wn * 32;
    const int  K_half   = K >> 1;
    const int  K_blk    = K >> 5;

    auto load_sc4_safe = [&](const uint8_t* row_sc, int kb0, int kb_rem) -> uint32_t {
        if (kb_rem >= 4) {
            if ((reinterpret_cast<uintptr_t>(row_sc + kb0) & 3u) == 0u) {
                return __ldg(reinterpret_cast<const uint32_t*>(row_sc + kb0));
            }
            const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0));
            const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0 + 2));
            return lo | (hi << 16);
        }
        return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0)));
    };

    while (true) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr + bucket, 1);
        __syncthreads();
        const int tidx = s_tidx;
        if (tidx >= n_tiles) break;

        const int4 meta   = reinterpret_cast<const int4*>(tile_meta)[t_base + tidx];
        const int e       = meta.x;
        const int start0  = meta.y;
        const int tot_cnt = meta.z;
        const int n_base  = meta.w * BN;
        const bool pin_w  = (tot_cnt > BM);

        const size_t e_off = static_cast<size_t>(e) * N + n_base;
        const uint8_t* w0_e  = w0_ptr  + e_off * K_half;
        const uint8_t* sc0_e = sc0_ptr + e_off * K_blk;
        const uint8_t* w1_e  = IS_PAIR ? (w1_ptr  + e_off * K_half) : nullptr;
        const uint8_t* sc1_e = IS_PAIR ? (sc1_ptr + e_off * K_blk)  : nullptr;

        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
        const int start = start0 + m_off;
        const int cnt   = min(BM, tot_cnt - m_off);

        if (tid < BM) {
            s_xrow[tid] = (tid < cnt) ? (IS_PAIR ? (sorted_slots[start + tid] / topk) : (start + tid)) : 0;
        }
        __syncthreads();

        auto load_stage = [&](int st, int k0) {
            const int kb0    = k0 >> 5;
            const int kb_rem = min(4, K_blk - kb0);
#pragma unroll
            for (int idx = tid; idx < BM * 4; idx += 512) {
                const int rm  = idx >> 2;
                const int c16 = idx & 3;
                const bool valid = (rm < cnt) && (c16 < kb_rem);
                const void* xsrc = x_fp4 + static_cast<size_t>(s_xrow[rm]) * K_half + (k0 >> 1) + c16 * 16;
                cp_async16_l2_last(&sA[st][rm][swz_mxfp4_a(rm, c16)], xsrc, valid);
            }
            if constexpr (IS_PAIR) {
                if (tid < 256) {
                    const int rn  = tid >> 2;
                    const int c16 = tid & 3;
                    const bool valid = (n_base + rn < N) && (c16 < kb_rem);
                    const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                    if (pin_w) cp_async16_l2_last(&sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid);
                    else       cp_async16_cg_l2_first(&sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid ? 16 : 0);
                } else {
                    const int t2  = tid - 256;
                    const int rn  = t2 >> 2;
                    const int c16 = t2 & 3;
                    const bool valid = (n_base + rn < N) && (c16 < kb_rem);
                    const void* p1 = w1_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                    if (pin_w) cp_async16_l2_last(&sB1[st][rn][swz_mxfp4_a(rn, c16)], p1, valid);
                    else       cp_async16_cg_l2_first(&sB1[st][rn][swz_mxfp4_a(rn, c16)], p1, valid ? 16 : 0);
                }
            } else {
                const int rn  = tid >> 2;
                const int c16 = tid & 3;
                const bool valid = (n_base + rn < N) && (c16 < kb_rem);
                const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k0 >> 1) + c16 * 16;
                if (pin_w) cp_async16_l2_last(&sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid);
                else       cp_async16_cg_l2_first(&sB0[st][rn][swz_mxfp4_a(rn, c16)], p0, valid ? 16 : 0);
            }
            if (tid < BM) {
                sA_sc[st][tid] = (tid < cnt)
                    ? load_sc4_safe(x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk, kb0, kb_rem)
                    : 0x7F7F7F7Fu;
            }
            if (tid < BN) {
                const bool valid = (n_base + tid < N);
                sB0_sc[st][tid] = valid ? load_sc4_safe(sc0_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                if constexpr (IS_PAIR) {
                    sB1_sc[st][tid] = valid ? load_sc4_safe(sc1_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                }
            }
        };

        load_stage(0, 0);
        cp_async_commit_grp();
        cp_async_wait_grp<0>();
        __syncthreads();

        float acc[WM_TILES][WN_TILES][4];
#pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt)
#pragma unroll
            for (int nt = 0; nt < WN_TILES; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }

        const bool do_wm = (m_base < cnt);
        for (int k0 = 0; k0 < K; k0 += 128) {
            const int st = (k0 >> 7) & 1;
            const bool has_ks1 = (k0 + 64 < K);
            if (k0 + 128 < K) {
                load_stage(st ^ 1, k0 + 128);
                cp_async_commit_grp();
            }
            if (do_wm) {
                uint32_t sa_r[WM_TILES];
#pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    const int rm = m_base + mt * 16 + (t & 1) * 8 + g;
                    sa_r[mt] = (t < 2) ? sA_sc[st][rm] : 0x7F7F7F7Fu;
                }
                const uint32_t (*sB_cur)[16] = (IS_PAIR && is_up) ? sB1[st] : sB0[st];
                const uint32_t*  sB_sc_cur   = (IS_PAIR && is_up) ? sB1_sc[st] : sB0_sc[st];
                uint32_t sb_r[WN_TILES];
#pragma unroll
                for (int nt = 0; nt < WN_TILES; ++nt) {
                    const int rn = n_base_w + nt * 8 + g;
                    sb_r[nt] = (t == 0) ? sB_sc_cur[rn] : 0x7F7F7F7Fu;
                }
                auto run_ks = [&](int ks_idx) {
                    uint32_t a0_r[WM_TILES], a1_r[WM_TILES], a2_r[WM_TILES], a3_r[WM_TILES];
                    const int c16_a = ks_idx * 2 + la_half;
#pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        const int r_ld = m_base + mt * 16 + la_row;
                        ldmatrix_x4(a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt],
                                    &sA[st][r_ld][swz_mxfp4_a(r_ld, c16_a)]);
                    }
#pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        const int br = n_base_w + np * 16 + lb_pair * 8 + lb_row;
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &sB_cur[br][swz_mxfp4_a(br, ks_idx * 2 + lb_half)]);
#pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            if (ks_idx == 0) {
                                qmma_sf_16864_e2m1<0, 0, 0, 0>(acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1], acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3], a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b0, b1, sa_r[mt], sb_r[np * 2 + 0]);
                                qmma_sf_16864_e2m1<0, 0, 0, 0>(acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1], acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3], a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b2, b3, sa_r[mt], sb_r[np * 2 + 1]);
                            } else {
                                qmma_sf_16864_e2m1<2, 0, 2, 0>(acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1], acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3], a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b0, b1, sa_r[mt], sb_r[np * 2 + 0]);
                                qmma_sf_16864_e2m1<2, 0, 2, 0>(acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1], acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3], a0_r[mt], a1_r[mt], a2_r[mt], a3_r[mt], b2, b3, sa_r[mt], sb_r[np * 2 + 1]);
                            }
                        }
                    }
                };
                run_ks(0);
                if (has_ks1) run_ks(1);
            }
            if (k0 + 128 < K) {
                cp_async_wait_grp<0>();
                __syncthreads();
            }
        }

        if constexpr (IS_PAIR) {
            __syncthreads();
            const bool fuse_quant = (out_fp4 != nullptr && out_sc != nullptr && ((N & 63) == 0));
            const int N_blk  = N >> 5;
            const int N_half = N >> 1;
#pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                if (!is_up) {
#pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        const int c_ep = wn * 32 + nt * 8 + t * 2;
                        *reinterpret_cast<float2*>(&s_ep[wm * 16 + g    ][c_ep]) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                        *reinterpret_cast<float2*>(&s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
                __syncthreads();
                if (is_up && do_wm) {
                    const int r_base = m_base + mt * 16 + g;
                    if (fuse_quant) {
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r    = r_base + r_sub * 8;
                            const int r_ep = wm * 16 + g + r_sub * 8;
                            float f0[4], f1[4];
                            float amax = 0.0f;
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const float2 gv = *reinterpret_cast<const float2*>(&s_ep[r_ep][wn * 32 + nt * 8 + t * 2]);
                                const float u0 = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                const float u1 = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    ds_swiglu(gv.x, u0, swiglu_limit), ds_swiglu(gv.y, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                f0[nt] = __uint_as_float(bu << 16);
                                f1[nt] = __uint_as_float(bu & 0xffff0000u);
                                amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                            }
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                            const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
                            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                            const uint32_t pack =
                                 cvt_f32x2_e2m1x2_moe(f0[0] * inv_sc, f1[0] * inv_sc)        |
                                (cvt_f32x2_e2m1x2_moe(f0[1] * inv_sc, f1[1] * inv_sc) <<  8) |
                                (cvt_f32x2_e2m1x2_moe(f0[2] * inv_sc, f1[2] * inv_sc) << 16) |
                                (cvt_f32x2_e2m1x2_moe(f0[3] * inv_sc, f1[3] * inv_sc) << 24);
                            const uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
                            const uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
                            const uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
                            const uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
                            if (r < cnt) {
                                const int sh = t << 3;
                                const uint32_t out4 =
                                     ((p0 >> sh) & 0xFFu)        |
                                    (((p1 >> sh) & 0xFFu) <<  8) |
                                    (((p2 >> sh) & 0xFFu) << 16) |
                                    (((p3 >> sh) & 0xFFu) << 24);
                                const int col_blk = n_base + wn * 32;
                                *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(start + r) * N_half + (col_blk >> 1) + t * 4) = out4;
                                if (t == 0) out_sc[static_cast<size_t>(start + r) * N_blk + (col_blk >> 5)] = sc_u8;
                            }
                        }
                    } else {
                        const int r0 = r_base, r1 = r_base + 8;
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            const int col = n_base + wn * 32 + nt * 8 + t * 2;
                            if (col + 1 < N) {
                                if (r0 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&s_ep[wm * 16 + g][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][0], swiglu_limit), ds_swiglu(gv.y, acc[mt][nt][1], swiglu_limit));
                                }
                                if (r1 < cnt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&s_ep[wm * 16 + g + 8][wn * 32 + nt * 8 + t * 2]);
                                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                        __floats2bfloat162_rn(ds_swiglu(gv.x, acc[mt][nt][2], swiglu_limit), ds_swiglu(gv.y, acc[mt][nt][3], swiglu_limit));
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            const bool emit_fp8 = (out_fp4 != nullptr && out_sc != nullptr && ((N & 31) == 0));
            const int N_blk = N >> 5;
            const bool coal_sc4 = emit_fp8 && ((N & 127) == 0) && (n_base + 127 < N);
            if (coal_sc4) __syncthreads();
            uint8_t (*s_sc_ep)[4] = reinterpret_cast<uint8_t (*)[4]>(smem_mx256);
            if (do_wm) {
                if (emit_fp8) {
#pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        const int r_base = m_base + mt * 16 + g;
#pragma unroll
                        for (int r_sub = 0; r_sub < 2; ++r_sub) {
                            const int r = r_base + r_sub * 8;
                            float f0[4], f1[4];
                            float amax = 0.0f;
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                f0[nt] = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                f1[nt] = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                            }
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                            const uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                            uint32_t q16[4];
#pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                q16[nt] = cvt_f32x2_e4m3x2_moe(f0[nt] * inv_sc, f1[nt] * inv_sc);
                            }
                            const uint32_t pack01 = q16[0] | (q16[1] << 16);
                            const uint32_t pack23 = q16[2] | (q16[3] << 16);
                            const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                            const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                            const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                            const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                            const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                            const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                            const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                            const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                            const int col_blk = n_base + n_base_w;
                            if (r < cnt && col_blk + 31 < N) {
                                uint2 out2;
                                if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                                else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                                else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                                else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                                st_cs_u2_moe(out_fp4 + static_cast<size_t>(start + r) * N + col_blk + t * 8, out2);
                                if (t == 0) {
                                    if (coal_sc4) s_sc_ep[r][wn] = sc_u8;
                                    else st_cs_u8_moe(out_sc + static_cast<size_t>(start + r) * N_blk + (col_blk >> 5), sc_u8);
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        const int r0 = m_base + mt * 16 + g;
                        const int r1 = r0 + 8;
#pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            const int col = n_base + n_base_w + nt * 8 + t * 2;
                            if (col + 1 < N) {
                                if (r0 < cnt) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                                if (r1 < cnt) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (coal_sc4 && tid < cnt) {
                const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(s_sc_ep[tid]);
                void* p = out_sc + static_cast<size_t>(start + tid) * N_blk + (n_base >> 5);
                asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(sc4));
            }
            if (coal_sc4) __syncthreads();
        }
        }
    }
}

static inline void launch_mxfp4_quant(
    const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc, int rows, int K, cudaStream_t s
) {
    const size_t tot_threads = static_cast<size_t>(rows) * static_cast<size_t>(K >> 5) * 4ULL;
    const int grid = static_cast<int>((tot_threads + 255ULL) / 256ULL);
    if (grid > 0) k_mxfp4_quant_bf16_to_e4m3_ue8m0<<<grid, 256, 0, s>>>(x, out_fp8, out_sc, rows, K);
}

} // namespace

bool MoeWorkspace::init(int max_m, int i_rank) {
    destroy();
    max_M = max_m;
    I_rank = i_rank;
    ensure_router_scratch(static_cast<size_t>(max_M) * E_max); // PR #49 (credit @Blackwellboy): pre-size before CUDA Graph capture
    {
        const char* e = std::getenv("DS41J_WHOLE_TILE");
        int v[2] = {1, 1};
        for (int i = 0; e && i < 2 && e[i]; ++i) v[i] = e[i] != '0';
        CUDA_CHECK(cudaMemcpyToSymbol(c_whole_tile, v, sizeof(v)));
    }
    const size_t max_routes = static_cast<size_t>(max_M) * topk_max;
    const size_t dec_routes = static_cast<size_t>(kMaxVerifyRows) * topk_max; // 48 * 6 = 288 (saves ~560 MiB/GPU @ M=8192!)
    const size_t max_tiles = (static_cast<size_t>(E_max) + max_routes / 32 + 64) * ((std::max(kHiddenSize, i_rank) + 63) / 64);

    CUDA_CHECK(cudaMalloc(&d_topk_ids, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_wts, max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp_exp,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_cnt,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_slots, dec_routes * 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp1_exp,  dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp1_slot, dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_grps,  2 * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_x_rot_h2,    dec_routes * (kHiddenSize / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sc,    dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sum,   dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_h2,  dec_routes * (I_rank / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sc,  dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sum, dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_raw,     max_routes * I_rank * sizeof(__nv_bfloat16)));
    const size_t dn_bf16_bytes = max_routes * kHiddenSize * sizeof(__nv_bfloat16);
    const size_t dn_fp8_bytes  = std::max<size_t>(
        dec_routes * kHiddenSize * sizeof(__nv_bfloat16),
        ((max_routes * kHiddenSize + 255ULL) & ~255ULL) + max_routes * (kHiddenSize >> 5) + 512ULL);
    // The FP8 size only fits when every prefill path writes MXFP8 Down. With DS41J_PF_JANGHT_FP4=0 or DS41J_PF_MXFP4_K64=0,
    // or when I_rank isn't a multiple of 128 (JANGT/JANGH on TP=4: 576), Down writes BF16, which is twice as large.
    const bool dn_always_fp8 = pf_down_fp8_active() && pf_janght_fp4_active() && pf_mxfp4_k64_active() && (I_rank & 127) == 0;
    CUDA_CHECK(cudaMalloc(&d_down_slot,   dn_always_fp8 ? dn_fp8_bytes : dn_bf16_bytes));

    CUDA_CHECK(cudaMalloc(&d_pf_x_fp8,    max_routes * kHiddenSize));
    CUDA_CHECK(cudaMalloc(&d_pf_x_sc,     max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_fp8,  max_routes * I_rank));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_sc,   max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mxfp4_x_sc,   static_cast<size_t>(max_M) * (kHiddenSize >> 5)));
    CUDA_CHECK(cudaMalloc(&d_mxfp4_mid_sc, max_routes * (I_rank >> 5)));
    CUDA_CHECK(cudaMalloc(&d_exp_counts,     E_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_exp_offs,       (E_max + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sorted_slots,   max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_inv_sorted_pos, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_meta,      max_tiles * 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles,   8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_ctr,    4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_g,   dec_routes * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_u,   dec_routes * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_dn,  dec_routes * 4 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_sh_g,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_u,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * kHiddenSize * sizeof(__nv_bfloat16)));
    return true;
}

void MoeWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_ids); freep(d_topk_wts);
    freep(d_grp_exp); freep(d_grp_cnt); freep(d_grp_slots);
    freep(d_grp1_exp); freep(d_grp1_slot); freep(d_num_grps);
    freep(d_x_rot_h2); freep(d_x_rot_sc); freep(d_x_rot_sum);
    freep(d_mid_rot_h2); freep(d_mid_rot_sc); freep(d_mid_rot_sum);
    freep(d_mid_raw); freep(d_down_slot);
    freep(d_pf_x_fp8); freep(d_pf_x_sc); freep(d_pf_mid_fp8); freep(d_pf_mid_sc);
    freep(d_mxfp4_x_sc); freep(d_mxfp4_mid_sc);
    freep(d_exp_counts); freep(d_exp_offs); freep(d_sorted_slots); freep(d_inv_sorted_pos);
    freep(d_tile_meta); freep(d_num_tiles); freep(d_tile_ctr);
    freep(d_pf_xout_g); freep(d_pf_xout_u); freep(d_pf_xout_dn);
    freep(d_sh_g); freep(d_sh_u); freep(d_sh_out);
    freep(d_stage_a); freep(d_stage_b);
    stage_cap_bytes = 0;
    stage_probed = false;
}

void MoeWorkspace::ensure_host_stage(size_t bytes_per_buf) {
    if (stage_probed || bytes_per_buf <= stage_cap_bytes) return;
    stage_probed = true;
    // Check free VRAM so we never risk OOM on tightly packed 1x RTX PRO 6000!
    size_t vfree = 0, vtot = 0;
    cudaMemGetInfo(&vfree, &vtot);
    const size_t max_each = (vfree > static_cast<size_t>(256ULL * 1024ULL * 1024ULL))
        ? ((vfree - static_cast<size_t>(256ULL * 1024ULL * 1024ULL)) / 2ULL) : 0ULL;
    const size_t cap_limit = static_cast<size_t>(128ULL * 1024ULL * 1024ULL);
    const size_t want = std::min<size_t>(bytes_per_buf, std::min<size_t>(max_each, cap_limit));
    if (want < 16ULL * 1024ULL * 1024ULL) return;
    if (d_stage_a) { cudaFree(d_stage_a); d_stage_a = nullptr; }
    if (d_stage_b) { cudaFree(d_stage_b); d_stage_b = nullptr; }
    if (cudaMalloc(&d_stage_a, want) == cudaSuccess && cudaMalloc(&d_stage_b, want) == cudaSuccess) {
        stage_cap_bytes = want;
    } else {
        if (d_stage_a) { cudaFree(d_stage_a); d_stage_a = nullptr; }
        if (d_stage_b) { cudaFree(d_stage_b); d_stage_b = nullptr; }
        stage_cap_bytes = 0;
    }
}

void moe_router_1214(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate_w,
    const float* gate_bias,
    const float* gate_bias_vl,
    const uint8_t* row_image_mask,
    int32_t* out_ids,
    float* out_wts,
    int M, int E, int topk, float routed_scale,
    cudaStream_t s,
    cublasLtHandle_t lt,
    const int8_t* gate_w_i8,
    const float*  gate_s_i8,
    const float*  bias_first,
    const int32_t* row_pos
) {
    if (M <= 0) return;
    const bool try_spark_sk4 = (exact_batch_mode() && M <= kMaxVerifyRows && E <= 384 && gate_w_i8 != nullptr && gate_s_i8 != nullptr && ((E & 7) == 0));
    auto& rscr = ensure_router_scratch(static_cast<size_t>(M) * E * (try_spark_sk4 ? 8ULL : 1ULL));
    float* d_logits = rscr.d_logits;
    int sk_splits = 1;
    const float* d_rtr_xs = nullptr;
    bool fused_topk_done = false;
    if (exact_batch_mode() && M <= kMaxVerifyRows && gate_w_i8 != nullptr && gate_s_i8 != nullptr &&
        spark_router_logits_i8(x, gate_w_i8, gate_s_i8, d_logits, M, E, s,
                               try_spark_sk4 ? &sk_splits : nullptr,
                               try_spark_sk4 ? &d_rtr_xs : nullptr,
                               gate_bias, gate_bias_vl, row_image_mask,
                               out_ids, out_wts, topk, routed_scale,
                               rscr.d_done_cnt, &fused_topk_done)) {
        if (fused_topk_done) return;
        // Spark UMA Exact Integer Split-K=4 pre-swizzled 512B INT8 Tensor Core Router (0-ULP M=1..32!)
    } else if (exact_batch_mode() || lt == nullptr) {
        const bool wide_sm = (current_device_sm_count() >= 128);
        for (int off = 0; off < M; off += 16) {
            const int cur = std::min(16, M - off);
            const __nv_bfloat16* xm = x + static_cast<size_t>(off) * kHiddenSize;
            float* lm = d_logits + static_cast<size_t>(off) * E;
            if (wide_sm) {
                if (cur == 1)      k_moe_router_gemv_coop<1><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 2) k_moe_router_gemv_coop<2><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 4) k_moe_router_gemv_coop<4><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 8) k_moe_router_gemv_coop<8><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else               k_moe_router_gemv_coop<16><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
            } else {
                const int grid = (E + 7) / 8; // 48 CTAs on 48-SM GB10
                if (cur == 1)      k_moe_router_gemv_mr<1,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 2) k_moe_router_gemv_mr<2,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 4) k_moe_router_gemv_mr<4,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 8) k_moe_router_gemv_mr<8,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else               k_moe_router_gemv_mr<16, 8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
            }
        }
    } else {
        // Canonical REDUCTION_SCHEME_NONE cuBLASLt BF16 Tensor Core Router GEMM (~100 TFLOPS on GB10, 0-ULP batch-invariant!)
        bf16_linear_f32(lt, x, gate_w, d_logits, M, E, kHiddenSize, s);
    }
    if (E <= 384 && topk <= 8 && M <= kMaxVerifyRows) {
        // Zero-stack 4-warp register Top-K (6 barriers total, 0 local memory -> ~2 us!)
        const bool i32_sk = ((sk_splits == 4 || sk_splits == 8) && d_rtr_xs != nullptr);
        k_moe_router_topk_fast<<<M, 128, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale, sk_splits,
            i32_sk ? gate_s_i8 : nullptr,
            i32_sk ? d_rtr_xs  : nullptr, bias_first, row_pos);
    } else if (E <= 384 && topk <= 8) {
        k_moe_router_topk_from_logits<<<(M + 7) / 8, 256, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale, bias_first, row_pos);
    } else {
        k_moe_router_topk_coop<<<M, 256, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale, bias_first, row_pos);
    }
}

void mxfp4_quant_linear_raw(
    const __nv_bfloat16* x, uint8_t* out_fp4, uint8_t* out_sc_lin, int M, int K, cudaStream_t s
) {
    if (M <= 0 || K <= 0) return;
    const size_t tot_threads = static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * 4ULL;
    const int grid = static_cast<int>((tot_threads + 255ULL) / 256ULL);
    if (grid > 0) k_mxfp4_quant_bf16_to_e2m1_ue8m0<<<grid, 256, 0, s>>>(x, out_fp4, out_sc_lin, M, K);
}

void jangt_pf_prep_x_fp4(
    const __nv_bfloat16* x, const float* su, uint8_t* out_fp4, uint8_t* out_sc,
    int M, int K, cudaStream_t s
) {
    if (M <= 0 || K <= 0 || (K & 127) != 0) return;
    const size_t tot_warps = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
    const int prep_grid = static_cast<int>((tot_warps + 7ULL) / 8ULL);
    if (prep_grid > 0) {
        k_pf_prep_jangt_fp4<<<prep_grid, 256, 0, s>>>(
            x, su, nullptr, nullptr, nullptr, nullptr,
            out_fp4, out_sc, K, M, 0, 1, /*per_sorted_route=*/false, /*x_is_sorted_in=*/false);
    }
}

bool pf_mxfp4_k64_active() noexcept {
    static int mode = []() {
        const char* e = std::getenv("DS41J_PF_MXFP4_K64");
        if (e && *e) return std::atoi(e);
        return (current_device_sm_count() <= 64) ? 1 : 0;
    }();
    return mode != 0;
}

bool pf_janght_fp4_active() noexcept {
    static int mode = []() {
        const char* e = std::getenv("DS41J_PF_JANGHT_FP4");
        if (e && *e) return std::atoi(e);
        return (current_device_sm_count() <= 64) ? 1 : 0;
    }();
    return mode != 0;
}

bool pf_down_writes_fp8(const ExpertProjWeights& gate, const ExpertProjWeights& down) noexcept {
    if (!pf_down_fp8_active() || (down.N & 31) != 0) return false;
    if (gate.scheme == ExpertScheme::Mxfp4) return pf_mxfp4_k64_active() && ((gate.K & 63) == 0) && ((down.K & 63) == 0);
    return pf_janght_fp4_active() && ((gate.K & 127) == 0) && ((down.K & 127) == 0);
}

void swiglu_limit_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out,
                       int M, int I, float limit, cudaStream_t s) {
    const size_t n = static_cast<size_t>(M) * I;
    k_swiglu_limit_bf16<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(g, u, out, n, limit);
}

namespace {
struct PrepAhead { const MoeWorkspace* ws = nullptr; const __nv_bfloat16* x = nullptr; int M = 0; cudaEvent_t go = nullptr, done = nullptr; cudaStream_t side = nullptr; };
PrepAhead g_prep;
}  // namespace

void janght_moe_prep_ahead(MoeWorkspace& ws, const __nv_bfloat16* x, const ExpertProjWeights& gate,
                           const ExpertProjWeights& up, int M, cudaStream_t main) {
    static const bool en = []() { const char* e = std::getenv("DS41J_PREP_AHEAD"); return e == nullptr || std::atoi(e) != 0; }();
    g_prep.ws = nullptr;
    if (!en || M <= 0 || M > kMaxVerifyRows || !exact_batch_mode() || gate.is_host_mapped || up.is_host_mapped ||
        current_device_sm_count() > 64) return;
    if (gate.scheme == ExpertScheme::Mxfp4) {
        if (g_prep.side == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&g_prep.side, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.go, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.done, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(g_prep.go, main));
        CUDA_CHECK(cudaStreamWaitEvent(g_prep.side, g_prep.go, 0));
        launch_mxfp4_quant(x, ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, M, gate.K, g_prep.side);
        CUDA_CHECK(cudaEventRecord(g_prep.done, g_prep.side));
        g_prep.ws = &ws; g_prep.x = x; g_prep.M = M;
        return;
    }
    if (gate.scheme != ExpertScheme::Jangt) return;
    const bool per_route = (gate.n_out > 0 && gate.jt_ocol != nullptr) || gate.jt_cs != nullptr;
    if (per_route) return;
    if (g_prep.side == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&g_prep.side, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.go, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(g_prep.go, main));
    CUDA_CHECK(cudaStreamWaitEvent(g_prep.side, g_prep.go, 0));
    const auto c = get_jangt_consts(gate.bits_x2);
    launch_jangt_prep_x_h2_spark(
        x, gate.jt_su, nullptr, nullptr, nullptr, nullptr, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, nullptr, nullptr,
        c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1, gate.K, M, 1, 0, false, false, g_prep.side);
    CUDA_CHECK(cudaEventRecord(g_prep.done, g_prep.side));
    g_prep.ws = &ws; g_prep.x = x; g_prep.M = M;
}

void janght_moe_routed_forward(
    MoeWorkspace& ws,
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_wts,
    const ExpertProjWeights& gate,
    const ExpertProjWeights& up,
    const ExpertProjWeights& down,
    __nv_bfloat16* y_out,
    int M, int topk, float swiglu_limit,
    bool add_to_y,
    cudaStream_t s,
    cudaEvent_t wait_before_combine,
    cudaEvent_t half0_done_ev,
    const float* row_cap,
    bool x_mxfp4_prequant,
    const comm::RsFp8DirectSlot* rs_h0,
    const comm::RsFp8DirectSlot* rs_h1
) {
    if (M <= 0) return;
    auto launch_combine_mxfp8 = [&](const uint8_t* fp8_p, const uint8_t* sc_p,
                                    const int32_t* inv_p, const float* wts_p, __nv_bfloat16* dst_p,
                                    int cur_M, int H, const comm::RsFp8DirectSlot* rs_slot) {
        const bool can_320 = ((H % 5120) == 0);
        const bool do_rs   = (can_320 && rs_slot != nullptr && rs_slot->active && !add_to_y &&
                              (rs_slot->world == 2 || rs_slot->world == 4) &&
                              rs_slot->cur_e * static_cast<size_t>(rs_slot->world) == static_cast<size_t>(cur_M) * static_cast<size_t>(H));
        if (can_320) {
            dim3 g(H / 5120, cur_M, 1);
            k_moe_combine_mxfp8_rs<<<g, 320, 0, s>>>(
                fp8_p, sc_p, inv_p, wts_p, dst_p, cur_M, H, topk, add_to_y,
                do_rs ? rs_slot->world : 0, do_rs ? rs_slot->rank : 0,
                do_rs ? rs_slot->send_cw : nullptr, do_rs ? rs_slot->send_ccw : nullptr,
                do_rs ? rs_slot->cur_e : 0ULL, do_rs ? rs_slot->s_pack : 0ULL, do_rs ? rs_slot->s0_bytes : 0ULL);
        } else {
            dim3 g(((H >> 3) + 255) / 256, cur_M, 1);
            k_moe_combine_mxfp8<<<g, 256, 0, s>>>(fp8_p, sc_p, inv_p, wts_p, dst_p, cur_M, H, topk, add_to_y);
        }
    };
    const int routes = M * topk;
    const bool prepped = g_prep.ws == &ws && g_prep.x == x && g_prep.M == M;
    if (prepped) CUDA_CHECK(cudaStreamWaitEvent(s, g_prep.done, 0));   // also keeps every other path behind the side stream
    g_prep.ws = nullptr;

    // ========================================================================
    // Native OCP MXFP4 (E2M1 x2 + 1x32 UE8M0) Routed MoE Dispatch
    //   - 100% 0-ULP bit-identical QMMA.SF across M=1, M=2..48, and Prefill M>16!
    // ========================================================================
    if (gate.scheme == ExpertScheme::Mxfp4) {
        const int sms = current_device_sm_count();
        if (exact_batch_mode() && M <= kMaxVerifyRows) {
            static const int pf_batch_min_m = []() {
                const char* e = std::getenv("DS41J_MOE_PF_BATCH_MIN_M");
                if (e && *e) return std::atoi(e);
                return 0;
            }();
            // Wave 3D/4B: Opt-in k_mxfp4_pf_tc via DS41J_MOE_PF_BATCH_MIN_M (k_mxfp4_pair_swiglu_qfp8_grp<32> +
            // k_mxfp4_down_tc<0, 32> natively handle ALL M=2..256 and are 1.6x faster at M=97..256!)
            if (pf_batch_min_m > 0 && M >= pf_batch_min_m && row_cap == nullptr &&
                ((gate.N & 63) == 0) && ((gate.K & 63) == 0) && ((down.K & 63) == 0)) {
                const int gu_nb = (gate.N + 63) / 64;
                const int dn_nb = (down.N + 127) / 128;
                k_pf_sort_and_tile_bucketed<<<1, 256, 0, s>>>(
                    topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots, ws.d_inv_sorted_pos,
                    ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, gu_nb, gu_nb, gu_nb,
                    64, 128, 0);
                if (!prepped) {
                    launch_mxfp4_quant(x, ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, M, gate.K, s);
                }
                k_mxfp4_pf_tc<32, true><<<sms * 4, 256, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, topk, swiglu_limit, 0);
                if (routes > 32) {
                    k_mxfp4_pf_tc<64, true><<<sms * 3, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, topk, swiglu_limit, 1);
                }
                if (routes > 64) {
                    k_mxfp4_pf_tc<128, true><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, topk, swiglu_limit, 2);
                }
                k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(
                    ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, 0, down.E, dn_nb, dn_nb, dn_nb,
                    64, 128, 0);
                k_mxfp4_pf_tc<32, false><<<sms * 4, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                    ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 0);
                if (routes > 32) {
                    k_mxfp4_pf_tc<64, false><<<sms * 3, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 1);
                }
                if (routes > 64) {
                    k_mxfp4_pf_tc<128, false><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 2);
                }
                if (wait_before_combine != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
                }
                dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
                k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, topk, add_to_y);
                return;
            }
            static const bool use_dyn_moe = []() {
                const char* e = std::getenv("DS41J_MOE_DYNAMIC");
                return (e == nullptr) || (std::atoi(e) != 0);
            }();
            const bool direct_m1 = (M == 1 && row_cap == nullptr);
            const bool use_grp_fused = (!direct_m1 && ((gate.N & 63) == 0));
            static const bool use_dn128_env = []() {
                const char* e = std::getenv("DS41J_MXFP4_DN128");
                return (e == nullptr) || (std::atoi(e) != 0);
            }();
            const bool use_dn128 = (use_grp_fused && use_dn128_env && down.K == 576 && ((down.N & 127) == 0));
            static const bool use_gu_l1 = []() {
                const char* e = std::getenv("DS41J_MXFP4_GU_L1");
                return (e == nullptr) || (std::atoi(e) != 0);
            }();
            static const int dn_mode = []() {
                const char* e = std::getenv("DS41J_MXFP4_DN_MODE");
                return e ? std::atoi(e) : 2;
            }();
            static const int g16_max_m = []() {
                const char* e = std::getenv("DS41J_MXFP4_G16_MAX_M");
                return (e && *e) ? std::atoi(e) : 64;
            }();
            const bool gu_l1_ok = use_gu_l1 && ((gate.N & 63) == 0) && ((gate.K & 255) == 0);
            const bool dn_l1_ok = use_dn128 && dn_mode == 2 && ((down.N & 255) == 0);
            const bool grp_use_16 = (!use_grp_fused) || (M <= g16_max_m && gu_l1_ok && dn_l1_ok);
            if (!direct_m1) {
                if (!grp_use_16) {
                    k_group_decode_experts_spark<32><<<1, 256, 0, s>>>(
                        topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes,
                        const_cast<float*>(topk_wts), row_cap, topk);
                } else {
                    k_group_decode_experts_spark<16><<<1, 256, 0, s>>>(
                        topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes,
                        const_cast<float*>(topk_wts), row_cap, topk);
                }
            }
            if (!prepped) {
                launch_mxfp4_quant(x, ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, M, gate.K, s);
            }
            if (direct_m1 && ((gate.N & 31) == 0) && ((down.N & 15) == 0)) {
                // Wave 3G: Zero-intermediate 2-kernel M==1 MXFP4 MoE (Pair+SwiGLU+MXFP8Quant -> Down+Combine -> -80 launches!)
                const dim3 gu_grid(static_cast<unsigned>(gate.N >> 5), static_cast<unsigned>(routes), 1u);
                k_mxfp4_pair_swiglu_qfp8_m1<<<gu_grid, 256, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, topk_ids,
                    gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, routes, swiglu_limit);
                if (wait_before_combine != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
                }
                k_mxfp4_down_combine_m1<<<static_cast<unsigned>(down.N >> 4), 64, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, topk_ids, topk_wts,
                    down.mxfp4_weight, down.mxfp4_scales, y_out, down.N, down.K, topk, add_to_y);
                return;
            }
            if (use_grp_fused) {
                static const bool prof_dec_moe = (std::getenv("DS41J_PROFILE_MOE") != nullptr && std::atoi(std::getenv("DS41J_PROFILE_MOE")) >= 2);
                static int prof_dec_cnt = 0;
                const bool do_pdec = prof_dec_moe && M >= 32 && (prof_dec_cnt < 12);
                cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
                if (do_pdec) {
                    CUDA_CHECK(cudaEventCreate(&pe0)); CUDA_CHECK(cudaEventCreate(&pe1));
                    CUDA_CHECK(cudaEventCreate(&pe2)); CUDA_CHECK(cudaEventCreate(&pe3));
                    CUDA_CHECK(cudaEventRecord(pe0, s));
                }
                // Wave 3M/4H/4J: Zero-Barrier L1-Direct BN_SUPER*32 Pair+SwiGLU+MXFP8Quant + BN_SUPER*64 K=576 L1-Direct Down!
                int32_t* gu_ctr = use_dyn_moe ? (ws.d_tile_ctr + 0) : nullptr;
                if (gu_l1_ok) {
                    const int gu_grid = std::min(routes * (gate.N >> 5), sms * 3);
                    k_mxfp4_pair_swiglu_qfp8_grp_l1<32, 1><<<gu_grid, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                        ws.d_num_grps, gu_ctr, gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, topk, swiglu_limit, grp_use_16 ? 16 : 32);
                } else {
                    const int gu_grid = std::min(routes * (gate.N >> 6), sms * 2);
                    k_mxfp4_pair_swiglu_qfp8_grp<32><<<gu_grid, 512, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                        ws.d_num_grps, gu_ctr, gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, gate.N, gate.K, topk, swiglu_limit);
                }
                if (do_pdec) CUDA_CHECK(cudaEventRecord(pe1, s));
                int32_t* dn_ctr = use_dyn_moe ? (ws.d_tile_ctr + 1) : nullptr;
                if (dn_l1_ok) {
                    if (grp_use_16) {
                        const int dn_grid = std::min(routes * (down.N >> 6), sms * 4);
                        k_mxfp4_down_tc_bn64_k576_l1<16><<<dn_grid, 256, 0, s>>>(
                            ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                            ws.d_num_grps, dn_ctr, down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N);
                    } else {
                        const int dn_grid = std::min(routes * (down.N >> 6), sms * 3);
                        k_mxfp4_down_tc_bn64_k576_l1<32><<<dn_grid, 256, 0, s>>>(
                            ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                            ws.d_num_grps, dn_ctr, down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N);
                    }
                } else if (use_dn128 && dn_mode == 1) {
                    const int dn_grid = std::min(routes * (down.N >> 7), sms * 2);
                    k_mxfp4_down_tc_bn128_k576<32><<<dn_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                        ws.d_num_grps, dn_ctr, down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N);
                } else {
                    const int dn_grid = std::min(routes * (down.N >> 6), sms * 4);
                    k_mxfp4_down_tc<0, 32><<<dn_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                        ws.d_num_grps, dn_ctr, down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N, down.K, routes);
                }
                if (do_pdec) CUDA_CHECK(cudaEventRecord(pe2, s));
                if (wait_before_combine != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
                }
                dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
                k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
                if (do_pdec) {
                    CUDA_CHECK(cudaEventRecord(pe3, s));
                    CUDA_CHECK(cudaEventSynchronize(pe3));
                    int32_t h_ng = 0;
                    CUDA_CHECK(cudaMemcpy(&h_ng, ws.d_num_grps, sizeof(int32_t), cudaMemcpyDeviceToHost));
                    float t_gu = 0.0f, t_dn = 0.0f, t_cb = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&t_gu, pe0, pe1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_dn, pe1, pe2));
                    CUDA_CHECK(cudaEventElapsedTime(&t_cb, pe2, pe3));
                    const double gu_mb = static_cast<double>(h_ng) * (2.0 * gate.N * gate.K * 0.53125) / 1e6;
                    const double dn_mb = static_cast<double>(h_ng) * (1.0 * down.N * down.K * 0.53125) / 1e6;
                    std::printf("[PROF-DEC-MOE MXFP4 M=%d I=%d n_grp=%d] tot=%.3fms | gu=%.3f (%.0f GB/s) dn=%.3f (%.0f GB/s) cb=%.3f\n",
                                M, gate.N, h_ng, t_gu + t_dn + t_cb,
                                t_gu, (t_gu > 0.0f) ? (gu_mb / t_gu) : 0.0,
                                t_dn, (t_dn > 0.0f) ? (dn_mb / t_dn) : 0.0, t_cb);
                    std::fflush(stdout);
                    ++prof_dec_cnt;
                    cudaEventDestroy(pe0); cudaEventDestroy(pe1); cudaEventDestroy(pe2); cudaEventDestroy(pe3);
                }
                return;
            }
            if (direct_m1) {
                const dim3 gu_grid(static_cast<unsigned>(gate.N >> 3), static_cast<unsigned>(routes), 1u);
                k_mxfp4_pair_swiglu_tc<1><<<gu_grid, 64, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, topk_ids, nullptr, nullptr, nullptr, nullptr, nullptr,
                    gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_mid_raw, gate.N, gate.K, routes, topk, swiglu_limit);
            } else {
                int32_t* gu_ctr = use_dyn_moe ? (ws.d_tile_ctr + 0) : nullptr;
                const int gu_grid = std::min(routes * (gate.N >> 3), sms * 12);
                k_mxfp4_pair_swiglu_tc<0><<<gu_grid, 64, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                    ws.d_num_grps, gu_ctr, gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_mid_raw, gate.N, gate.K, routes, topk, swiglu_limit);
            }
            launch_mxfp4_quant(ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, routes, down.K, s);
            if (direct_m1) {
                const dim3 dn_grid(static_cast<unsigned>(down.N >> 4), static_cast<unsigned>(routes), 1u);
                k_mxfp4_down_tc<1, 16><<<dn_grid, 64, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, topk_ids, nullptr, nullptr, nullptr, nullptr, nullptr,
                    down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N, down.K, routes);
            } else {
                int32_t* dn_ctr = use_dyn_moe ? (ws.d_tile_ctr + 1) : nullptr;
                const int dn_grid = std::min(routes * (down.N >> 6), sms * 4);
                k_mxfp4_down_tc<0, 16><<<dn_grid, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                    ws.d_num_grps, dn_ctr, down.mxfp4_weight, down.mxfp4_scales, ws.d_down_slot, down.N, down.K, routes);
            }
            if (wait_before_combine != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
            }
            dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
            k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
            return;
        }

        // Prefill path v3 (M > 16):
        //   - On DGX Spark UMA (`pf_mxfp4_k64_active()`): 492.7-TFLOPS MXFP4 x MXFP4 (`m16n8k64.mxf4`)
        //     with direct ldmatrix.x4 on BOTH sA & sB and fused SwiGLU->MXFP4 epilogue!
        //   - On RTX PRO 6000 (or DS41J_PF_MXFP4_K64=0): canonical MXFP8 x MXFP4 (`m16n8k32.e4m3.e2m1`)!
        const int gu_nb = (gate.N + 63) / 64;
        const int dn_nb = (down.N + 127) / 128;
        const bool use_k64 = pf_mxfp4_k64_active() && ((gate.K & 63) == 0) && ((down.K & 63) == 0);
        const bool fuse_mid_quant = ((gate.N & 63) == 0);
        const bool use_mx_bm256 = (use_k64 && sms <= 64 && routes >= 4096);
        const int mx_b1_bm = use_mx_bm256 ? 128 : 64;
        const int mx_b2_bm = use_mx_bm256 ? 256 : 128;
        const int mx_gu_cap = use_mx_bm256 ? ((routes >= 32768) ? 2048 : ((routes >= 16384) ? 1024 : 512)) : 0;
        const int mx_dn_cap = use_mx_bm256 ? 256 : 0;
        uint8_t* gu_out_mid = fuse_mid_quant ? ws.d_pf_mid_fp8   : nullptr;
        uint8_t* gu_out_sc  = fuse_mid_quant ? ws.d_mxfp4_mid_sc : nullptr;
        static const bool prof_moe = (std::getenv("DS41J_PROFILE_MOE") != nullptr && std::atoi(std::getenv("DS41J_PROFILE_MOE")) != 0);
        static int prof_moe_cnt = 0;
        const bool pm = prof_moe && (M >= 16384) && (++prof_moe_cnt <= 2);
        cudaEvent_t me0 = nullptr, me1 = nullptr, me2 = nullptr, me3 = nullptr, me4 = nullptr;
        if (pm) {
            cudaEventCreate(&me0); cudaEventCreate(&me1); cudaEventCreate(&me2);
            cudaEventCreate(&me3); cudaEventCreate(&me4);
            cudaEventRecord(me0, s);
        }
        k_pf_sort_and_tile_bucketed<<<1, 256, 0, s>>>(
            topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots, ws.d_inv_sorted_pos,
            ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, gu_nb, gu_nb, gu_nb,
            mx_b1_bm, mx_b2_bm, mx_gu_cap);
        if (use_k64) {
            if (!x_mxfp4_prequant) {
                mxfp4_quant_linear_raw(x, ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, M, gate.K, s);
            }
            if (pm) cudaEventRecord(me1, s);
            k_mxfp4_pf_k64_tc<32, true><<<sms * 4, 256, 0, s>>>(
                ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 0);
            if (routes > 32) {
                if (use_mx_bm256) {
                    k_mxfp4_pf_k64_tc<128, true><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 1);
                } else {
                    k_mxfp4_pf_k64_tc<64, true><<<sms * 3, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 1);
                }
            }
            if (routes > mx_b1_bm) {
                if (use_mx_bm256) {
                    constexpr int kMx256Smem = 49152;
                    static std::once_flag mx256_gu_once[16];
                    int dev = 0; cudaGetDevice(&dev);
                    const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
                    std::call_once(mx256_gu_once[dslot], [] {
                        CUDA_CHECK(cudaFuncSetAttribute(k_mxfp4_pf_k64_bm256_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMx256Smem));
                    });
                    k_mxfp4_pf_k64_bm256_tc<true><<<sms, 512, kMx256Smem, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 2);
                } else {
                    k_mxfp4_pf_k64_tc<128, true><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                        ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 2);
                }
            }
            if (!fuse_mid_quant) {
                mxfp4_quant_linear_raw(ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, routes, down.K, s);
            }
            if (pm) cudaEventRecord(me2, s);
            const bool use_dn_fp8 = pf_down_writes_fp8(gate, down);
            uint8_t* dn_fp8_ptr = use_dn_fp8 ? reinterpret_cast<uint8_t*>(ws.d_down_slot) : nullptr;
            uint8_t* dn_sc_ptr  = use_dn_fp8 ? (dn_fp8_ptr + ((static_cast<size_t>(routes) * down.N + 255ULL) & ~255ULL)) : nullptr;
            // Wave 2H/2K: BM=256 (max_chunk=2048 @ 32K, pin_w=true) Down on large chunks -> zero redundant W_down reads!
            const int dn_b1 = use_mx_bm256 ? 128 : 64;
            const int dn_b2 = use_mx_bm256 ? 256 : 128;
            const int dn_cap = use_mx_bm256 ? ((routes >= 32768) ? 2048 : ((routes >= 16384) ? 1024 : 512)) : mx_dn_cap;
            k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(
                ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, 0, down.E, dn_nb, dn_nb, dn_nb,
                dn_b1, dn_b2, dn_cap);
            k_mxfp4_pf_k64_tc<32, false><<<sms * 4, 256, 0, s>>>(
                ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                ws.d_down_slot, dn_fp8_ptr, dn_sc_ptr, down.N, down.K, topk, 0.0f, 0);
            if (routes > 32) {
                if (use_mx_bm256) {
                    k_mxfp4_pf_k64_tc<128, false><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, dn_fp8_ptr, dn_sc_ptr, down.N, down.K, topk, 0.0f, 1);
                } else {
                    k_mxfp4_pf_k64_tc<64, false><<<sms * 3, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, dn_fp8_ptr, dn_sc_ptr, down.N, down.K, topk, 0.0f, 1);
                }
            }
            if (routes > dn_b1) {
                if (use_mx_bm256) {
                    constexpr int kMx256Smem = 49152;
                    static std::once_flag mx256_dn_once[16];
                    int dev = 0; cudaGetDevice(&dev);
                    const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
                    std::call_once(mx256_dn_once[dslot], [] {
                        CUDA_CHECK(cudaFuncSetAttribute(k_mxfp4_pf_k64_bm256_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMx256Smem));
                    });
                    k_mxfp4_pf_k64_bm256_tc<false><<<sms, 512, kMx256Smem, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, dn_fp8_ptr, dn_sc_ptr, down.N, down.K, topk, 0.0f, 2);
                } else {
                    k_mxfp4_pf_k64_tc<128, false><<<sms * 2, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                        down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                        ws.d_down_slot, dn_fp8_ptr, dn_sc_ptr, down.N, down.K, topk, 0.0f, 2);
                }
            }
            if (wait_before_combine != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
            }
            if (pm) cudaEventRecord(me3, s);
            if (use_dn_fp8) {
                if (half0_done_ev != nullptr && (M & 1) == 0 && M >= 2) {
                    const int M_h = M >> 1;
                    launch_combine_mxfp8(dn_fp8_ptr, dn_sc_ptr, ws.d_inv_sorted_pos, topk_wts, y_out, M_h, down.N, rs_h0);
                    CUDA_CHECK(cudaEventRecord(half0_done_ev, s));
                    launch_combine_mxfp8(dn_fp8_ptr, dn_sc_ptr,
                                         ws.d_inv_sorted_pos + static_cast<size_t>(M_h) * topk,
                                         topk_wts + static_cast<size_t>(M_h) * topk,
                                         y_out + static_cast<size_t>(M_h) * down.N,
                                         M_h, down.N, rs_h1);
                } else {
                    launch_combine_mxfp8(dn_fp8_ptr, dn_sc_ptr, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, rs_h0);
                }
                if (pm) {
                    cudaEventRecord(me4, s);
                    cudaEventSynchronize(me4);
                    float ms01=0, ms12=0, ms23=0, ms34=0;
                    cudaEventElapsedTime(&ms01, me0, me1);
                    cudaEventElapsedTime(&ms12, me1, me2);
                    cudaEventElapsedTime(&ms23, me2, me3);
                    cudaEventElapsedTime(&ms34, me3, me4);
                    std::fprintf(stderr, "[PROF-MOE-MXFP4 M=%d I=%d] tot=%.2fms | sort+q=%.2f gu=%.2f dn=%.2f comb=%.2f\n",
                                 M, gate.N, ms01+ms12+ms23+ms34, ms01, ms12, ms23, ms34);
                    cudaEventDestroy(me0); cudaEventDestroy(me1); cudaEventDestroy(me2);
                    cudaEventDestroy(me3); cudaEventDestroy(me4);
                }
                return;
            }
            if (pm) { cudaEventDestroy(me0); cudaEventDestroy(me1); cudaEventDestroy(me2); cudaEventDestroy(me3); cudaEventDestroy(me4); }
        } else {
            if (!x_mxfp4_prequant) {
                launch_mxfp4_quant(x, ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, M, gate.K, s);
            }

            k_mxfp4_pf_tc<32, true><<<sms * 4, 256, 0, s>>>(
                ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 0);
            if (routes > 32) {
                k_mxfp4_pf_tc<64, true><<<sms * 3, 256, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 1);
            }
            if (routes > 64) {
                k_mxfp4_pf_tc<128, true><<<sms * 2, 256, 0, s>>>(
                    ws.d_pf_x_fp8, ws.d_mxfp4_x_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    gate.mxfp4_weight, gate.mxfp4_scales, up.mxfp4_weight, up.mxfp4_scales,
                    ws.d_mid_raw, gu_out_mid, gu_out_sc, gate.N, gate.K, topk, swiglu_limit, 2);
            }

            k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(
                ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, 0, down.E, dn_nb, dn_nb, dn_nb);
            if (!fuse_mid_quant) {
                launch_mxfp4_quant(ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, routes, down.K, s);
            }

            k_mxfp4_pf_tc<32, false><<<sms * 4, 256, 0, s>>>(
                ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 0);
            if (routes > 32) {
                k_mxfp4_pf_tc<64, false><<<sms * 3, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                    ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 1);
            }
            if (routes > 64) {
                k_mxfp4_pf_tc<128, false><<<sms * 2, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down.mxfp4_weight, down.mxfp4_scales, nullptr, nullptr,
                    ws.d_down_slot, nullptr, nullptr, down.N, down.K, topk, 0.0f, 2);
            }
        }

        if (wait_before_combine != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
        }
        if (half0_done_ev != nullptr && (M & 1) == 0 && M >= 2) {
            const int M_h = M >> 1;
            dim3 cgrid_h(((down.N >> 3) + 255) / 256, M_h, 1);
            k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
                ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M_h, down.N, topk, add_to_y);
            CUDA_CHECK(cudaEventRecord(half0_done_ev, s));
            k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
                ws.d_down_slot,
                ws.d_inv_sorted_pos + static_cast<size_t>(M_h) * topk,
                topk_wts + static_cast<size_t>(M_h) * topk,
                y_out + static_cast<size_t>(M_h) * down.N,
                M_h, down.N, topk, add_to_y);
        } else {
            dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
            k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(
                ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, topk, add_to_y);
        }
        return;
    }

    const bool gu_has_outliers = (gate.n_out > 0 && gate.jt_ocol != nullptr);
    const bool gu_has_cs       = (gate.jt_cs != nullptr);
    const bool gu_per_route    = (gu_has_outliers || gu_has_cs);

    // ========================================================================
    // Wave 2A-Final: Hybrid Blackwell MoE Decode & Verify (M = 1..16, or <=48 exact):
    //   - Single-hit experts (M==1 or grp1 in M=2..48):
    //       Gate+Up: 20+ warps/SM factored gemv1 (0 __hfma2, FP32 FMA!)
    //       Down:    Zero-sA Zero-barrier 4x-MLP uint4 Blackwell FP16 TC!
    //   - Multi-hit experts (cnt in [2..16]):
    //       Gate+Up: BN=16 2-warp Blackwell FP16 TC (mma.m16n8k16.f16!)
    //       Down:    BN=32 4-warp 4x-MLP uint4 Blackwell FP16 TC!
    // ========================================================================
    if (exact_batch_mode() && M <= kMaxVerifyRows) {
        const int sms = current_device_sm_count();
        const int max_dec_routes = kMaxVerifyRows * ws.topk_max;
        const bool any_host = (gate.is_host_mapped || up.is_host_mapped || down.is_host_mapped);
        static const bool spark_grouped_en = []() {
            const char* e = std::getenv("DS41J_SPARK_MOE_GROUPED");
            return (e != nullptr) && (std::atoi(e) != 0);
        }();
        static const bool use_dyn_moe = []() {
            const char* e = std::getenv("DS41J_MOE_DYNAMIC");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        // Wave D1: Unified 250+ GB/s whole-tile uint4 burst Spark MoE Decode for ALL 40 layers on BOTH 1x (I=2304) & 2x (I=1152)!
        const bool spark_layer_ok = (gate.bits_x2 >= 2);
        if (spark_grouped_en && sms <= 64 && !any_host && M <= (row_cap ? kMaxVerifyRows : 48) && routes <= (row_cap ? 576 : 288) && spark_layer_ok) {  // a trimmed row must not depend on the width of the step
            int32_t* gu_ctr = use_dyn_moe ? (ws.d_tile_ctr + 0) : nullptr;
            int32_t* dn_ctr = use_dyn_moe ? (ws.d_tile_ctr + 1) : nullptr;
            k_group_decode_experts_spark<16><<<1, 256, 0, s>>>(
                topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes,
                const_cast<float*>(topk_wts), row_cap, topk);
            const auto gu_c = get_jangt_consts(gate.bits_x2);
            const int x_rot_rows = gu_per_route ? routes : M;
            const bool pre_gu_out = gu_has_outliers && gu_per_route && (gate.n_out <= 4) && (up.n_out <= 4) &&
                                    (ws.d_pf_xout_g != nullptr) && (ws.d_pf_xout_u != nullptr);
            if (!prepped) launch_jangt_prep_x_h2_spark(
                x, gate.jt_su, gate.jt_cs, gate.jt_ocol, pre_gu_out ? up.jt_ocol : nullptr, topk_ids,
                ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum,
                pre_gu_out ? ws.d_pf_xout_g : nullptr, pre_gu_out ? ws.d_pf_xout_u : nullptr,
                gu_c.inv_sd0, gu_c.inv_sd1, -gu_c.mu0 * gu_c.inv_sd0, -gu_c.mu1 * gu_c.inv_sd1,
                gate.K, x_rot_rows, topk, gate.n_out, gu_per_route, /*x_is_per_route=*/false, s);
            const int gu_cta_mult = (gate.bits_x2 <= 3) ? 10 : ((gate.bits_x2 <= 4) ? 8 : 6);
            const int gu_grid = use_dyn_moe ? (sms * gu_cta_mult)
                                            : std::min(sms * gu_cta_mult, std::max(sms * 4, (routes * ((gate.N + 1) >> 1) + 1) >> 1));
            if (gu_has_outliers) {
                dispatch_jangt_pair_grouped<true>(
                    gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    pre_gu_out ? ws.d_pf_xout_g : nullptr, pre_gu_out ? ws.d_pf_xout_u : nullptr,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, gu_ctr,
                    gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_grouped<false>(
                    gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    nullptr, nullptr,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, gu_ctr,
                    gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            }
            if (down.scheme == ExpertScheme::Jangt) {
                const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
                const int dn_cta_mult = (down.bits_x2 <= 3) ? (dn_has_outliers ? 10 : 12) : ((down.bits_x2 <= 4) ? 8 : 6);
                const int dn_grid = use_dyn_moe ? (sms * dn_cta_mult)
                                                : std::min(sms * dn_cta_mult, std::max(sms * 4, (routes * ((down.N + 7) >> 3) + 1) >> 1));
                const auto dn_c = get_jangt_consts(down.bits_x2);
                const bool pre_dn_out = dn_has_outliers && (down.n_out <= 4) && (ws.d_pf_xout_dn != nullptr);
                launch_jangt_prep_x_h2_spark(
                    ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, nullptr, topk_ids,
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum,
                    pre_dn_out ? ws.d_pf_xout_dn : nullptr, nullptr,
                    dn_c.inv_sd0, dn_c.inv_sd1, -dn_c.mu0 * dn_c.inv_sd0, -dn_c.mu1 * dn_c.inv_sd1,
                    down.K, routes, topk, down.n_out, /*per_route=*/true, /*x_is_per_route=*/true, s);
                if (dn_has_outliers) {
                    dispatch_jangt_down_grouped<true>(
                        down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        pre_dn_out ? ws.d_pf_xout_dn : nullptr,
                        ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr, down, ws.d_down_slot);
                } else {
                    dispatch_jangt_down_grouped<false>(
                        down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr,
                        ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr, down, ws.d_down_slot);
                }
            } else if (down.scheme == ExpertScheme::Jangh) {
                const int jh_cta_mult = (down.jh_bits == 2) ? 10 : 8;
                const int dn_grid = use_dyn_moe ? (sms * jh_cta_mult)
                                                : std::min(sms * jh_cta_mult, std::max(sms * 4, (routes * ((down.N + 7) >> 3) + 1) >> 1));
                if (down.K <= 1152) {
                    k_jangh_prep_x_h2_spark<4><<<routes, 288, 0, s>>>(
                        ws.d_mid_raw, topk_ids, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
                } else {
                    k_jangh_prep_x_h2_spark<8><<<routes, 288, 0, s>>>(
                        ws.d_mid_raw, topk_ids, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
                }
                if (down.jh_bits == 2) {
                    k_jangh_down_grouped<2><<<dn_grid, 64, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else if (down.jh_bits == 3) {
                    k_jangh_down_grouped<3><<<dn_grid, 64, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else if (down.jh_bits == 4) {
                    k_jangh_down_grouped<4><<<dn_grid, 64, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else {
                    die("Unsupported JANGH bits=%d", down.jh_bits);
                }
            }
            if (wait_before_combine != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
            }
            dim3 cgrid((kHiddenSize / 8 + 255) / 256, M, 1);
            k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
            return;
        }
        const bool spark_uma_tc = (sms <= 64 && !any_host);
        const bool direct_m1 = (M == 1 && !any_host && row_cap == nullptr);
        int32_t* tc_gu_ctr = (spark_uma_tc && use_dyn_moe && !direct_m1) ? (ws.d_tile_ctr + 0) : nullptr;
        int32_t* tc_dn_ctr = (spark_uma_tc && use_dyn_moe && !direct_m1) ? (ws.d_tile_ctr + 1) : nullptr;

        if (!direct_m1) {
            if (spark_uma_tc) {
                k_group_decode_experts_spark<16><<<1, 256, 0, s>>>(
                    topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes,
                    const_cast<float*>(topk_wts), row_cap, topk);
            } else {
                k_group_decode_experts<<<1, 256, 0, s>>>(
                    topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                    ws.d_grp1_exp, ws.d_grp1_slot, ws.d_num_grps, routes, /*split_single=*/false);
            }
        }

        // 1. Zero-SMEM H128 rotation + factored (inv_sd0, inv_sd1) pre-scale + exact bias
        const auto gu_c = get_jangt_consts(gate.bits_x2);
        const int x_rot_rows = gu_per_route ? routes : M;
        if (spark_uma_tc) {
            if (!prepped) {
                launch_jangt_prep_x_h2_spark(
                    x, gate.jt_su, gate.jt_cs, gate.jt_ocol, nullptr, topk_ids,
                    ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, nullptr, nullptr,
                    gu_c.inv_sd0, gu_c.inv_sd1, -gu_c.mu0 * gu_c.inv_sd0, -gu_c.mu1 * gu_c.inv_sd1,
                    gate.K, x_rot_rows, topk, gate.n_out, gu_per_route, /*x_is_per_route=*/false, s);
            }
        } else {
            k_jangt_prep_x_h2<<<x_rot_rows, 256, 0, s>>>(
                x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids,
                ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum,
                gu_c.mu0, gu_c.mu1, gu_c.inv_sd0, gu_c.inv_sd1,
                gate.K, x_rot_rows, topk, gate.n_out,
                gu_per_route, /*x_is_per_route=*/false);
        }

        // 2. Fused Gate + Up + SwiGLU(limit=10.0)
        int g_sc = 0, u_sc = 0;
        const size_t gu_exp_words = static_cast<size_t>(gate.N) * static_cast<size_t>(gate.W);
        if (!direct_m1 && (gate.is_host_mapped || up.is_host_mapped) && (gu_exp_words & 3ULL) == 0) {
            ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
            if (ws.stage_cap_bytes >= gu_exp_words * 4ULL) {
                const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (gu_exp_words * 4ULL)));
                const int st_grid = std::min(sms * 4, 768);
                if (gate.is_host_mapped && ws.d_stage_a) {
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        gate.jt_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, gu_exp_words, cap);
                    g_sc = cap;
                }
                if (up.is_host_mapped && ws.d_stage_b) {
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        up.jt_packed, ws.d_stage_b, ws.d_grp_exp, ws.d_num_grps, gu_exp_words, cap);
                    u_sc = cap;
                }
            }
        }
        const size_t gu_smem = 2ULL * 8ULL * static_cast<size_t>(gate.W) * sizeof(uint32_t);
        if (direct_m1) {
            const dim3 s1_grid(static_cast<unsigned>(gate.N >> 3), static_cast<unsigned>(routes), 1u);
            if (gu_has_outliers) {
                dispatch_jangt_pair_tc_s1<true>(
                    gate.bits_x2, s1_grid, gu_smem, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    topk_ids, gate, up, ws.d_mid_raw, routes, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_tc_s1<false>(
                    gate.bits_x2, s1_grid, gu_smem, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    topk_ids, gate, up, ws.d_mid_raw, routes, swiglu_limit, gu_per_route);
            }
        } else {
            // Wave D9: 64-word L1::no_allocate ld_stream_u2 ring (16.4 KiB -> 5 CTAs/SM for ALL 5 rates!)
            const int tc_grid = std::min(routes * (gate.N >> 4), sms * 5);
            if (gu_has_outliers) {
                dispatch_jangt_pair_tc<true>(
                    gate.bits_x2, tc_grid, 0, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, tc_gu_ctr,
                    gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_tc<false>(
                    gate.bits_x2, tc_grid, 0, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, tc_gu_ctr,
                    gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            }
        }

        // 3. Down projection Blackwell FP16 TC (Mode==1: 64t high-occ direct dim3; Mode==0: 128t exact resident wave + dyn ctr!)
        if (down.scheme == ExpertScheme::Jangt) {
            const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
            int d_sc = 0;
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
            if (!direct_m1 && down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
                ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
                if (ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
                    const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL)));
                    const int st_grid = std::min(sms * 4, 768);
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        down.jt_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, dn_exp_words, cap);
                    d_sc = cap;
                }
            }
            const auto dn_c = get_jangt_consts(down.bits_x2);
            if (spark_uma_tc) {
                launch_jangt_prep_x_h2_spark(
                    ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, nullptr, topk_ids,
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, nullptr, nullptr,
                    dn_c.inv_sd0, dn_c.inv_sd1, -dn_c.mu0 * dn_c.inv_sd0, -dn_c.mu1 * dn_c.inv_sd1,
                    down.K, routes, topk, down.n_out, /*per_route=*/true, /*x_is_per_route=*/true, s);
            } else {
                k_jangt_prep_x_h2<<<routes, 256, 0, s>>>(
                    ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids,
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum,
                    dn_c.mu0, dn_c.mu1, dn_c.inv_sd0, dn_c.inv_sd1,
                    down.K, routes, topk, down.n_out,
                    /*per_route=*/true, /*x_is_per_route=*/true);
            }
            if (direct_m1) {
                const size_t dn_smem = 2ULL * 8ULL * static_cast<size_t>(down.W) * sizeof(uint32_t);
                const dim3 dn_grid(static_cast<unsigned>(down.N >> 4), static_cast<unsigned>(routes), 1u);
                if (dn_has_outliers) {
                    dispatch_jangt_down_tc<true, 1>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        topk_ids, nullptr, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
                } else {
                    dispatch_jangt_down_tc<false, 1>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        topk_ids, nullptr, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
                }
            } else {
                const size_t dn_smem = 4ULL * 8ULL * static_cast<size_t>(down.W) * sizeof(uint32_t);
                const int max_res = spark_uma_tc ? std::min(4, std::max(1, static_cast<int>(98304ULL / (dn_smem + 9216ULL)))) : 4;
                const dim3 dn_grid(static_cast<unsigned>(std::min(routes * (down.N >> 5), sms * max_res)), 1u, 1u);
                if (dn_has_outliers) {
                    dispatch_jangt_down_tc<true, 0>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, tc_dn_ctr,
                        down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
                } else {
                    dispatch_jangt_down_tc<false, 0>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, tc_dn_ctr,
                        down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
                }
            }
        } else if (down.scheme == ExpertScheme::Jangh) {
            int d_sc = 0;
            const int row_words = (down.K >> 5) * down.jh_bits;
            const int row_stride = row_words + (((row_words & 7) == 0) ? 4 : 0);
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(row_words);
            if (!direct_m1 && down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
                ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
                if (ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
                    const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL)));
                    const int st_grid = std::min(sms * 4, 768);
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        down.tq2_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, dn_exp_words, cap);
                    d_sc = cap;
                }
            }
            if (spark_uma_tc) {
                if (down.K <= 1152) {
                    k_jangh_prep_x_h2_spark<4><<<routes, 288, 0, s>>>(
                        ws.d_mid_raw, topk_ids, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
                } else {
                    k_jangh_prep_x_h2_spark<8><<<routes, 288, 0, s>>>(
                        ws.d_mid_raw, topk_ids, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
                }
            } else {
                k_jangh_prep_x_h2<<<routes, 256, 0, s>>>(
                    ws.d_mid_raw, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
            }
            if (direct_m1) {
                const size_t dn_smem = 2ULL * 8ULL * static_cast<size_t>(row_stride) * sizeof(uint32_t);
                const dim3 dn_grid(static_cast<unsigned>(down.N >> 4), static_cast<unsigned>(routes), 1u);
                dispatch_jangh_down_tc<1>(
                    down.jh_bits, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc,
                    topk_ids, nullptr, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
            } else {
                const size_t dn_smem = 4ULL * 8ULL * static_cast<size_t>(row_stride) * sizeof(uint32_t);
                const int max_res = spark_uma_tc ? std::min(4, std::max(1, static_cast<int>(98304ULL / (dn_smem + 9216ULL)))) : 4;
                const dim3 dn_grid(static_cast<unsigned>(std::min(routes * (down.N >> 5), sms * max_res)), 1u, 1u);
                dispatch_jangh_down_tc<0>(
                    down.jh_bits, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc,
                    nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, tc_dn_ctr,
                    down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
            }
        } else {
            die("Unsupported down expert scheme=%d", static_cast<int>(down.scheme));
        }

        // 4. Deterministic ascending-ID weighted combine
        if (wait_before_combine != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
        }
        dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
        return;
    }

    // ========================================================================
    // Wave 2A / P2 Prefill Path (M > 16):
    //   - On DGX Spark UMA (`pf_janght_fp4_active()`): 492.7-TFLOPS MXFP4 (m16n8k64.mxf4)
    //     + zero-SMEM single-pass H128/H32 MXFP4 prep + 4 KiB E2M1 Trellis/JANGH LUT!
    //   - On RTX PRO 6000 (or DS41J_PF_JANGHT_FP4=0): canonical FP8 m16n8k32.e4m3 TC!
    // ========================================================================
    const bool use_jt_fp4 = pf_janght_fp4_active() && ((gate.K & 127) == 0) && ((down.K & 127) == 0);
    static const bool prof_jt = (std::getenv("DS41J_PROFILE_MOE") != nullptr && std::atoi(std::getenv("DS41J_PROFILE_MOE")) != 0);
    static int prof_jt_cnt = 0;
    const bool pjt = prof_jt && (M >= 8192) && (++prof_jt_cnt <= 2);
    cudaEvent_t je0=nullptr, je1=nullptr, je2=nullptr, je3=nullptr, je4=nullptr, je5=nullptr;
    if (pjt) {
        cudaEventCreate(&je0); cudaEventCreate(&je1); cudaEventCreate(&je2);
        cudaEventCreate(&je3); cudaEventCreate(&je4); cudaEventCreate(&je5);
        cudaEventRecord(je0, s);
    }
    const bool use_jt_bm256 = use_jt_fp4 && (routes >= 4096);
    const int  jt_b2_cap = use_jt_bm256 ? ((routes >= 32768) ? 2048 : ((routes >= 16384) ? 1024 : 512)) : 0;
    const int  jt_b1_bm = use_jt_bm256 ? 128 : 64;
    const int  jt_b2_bm = use_jt_bm256 ? 256 : 128;
    const bool fuse_gu_h32_fp4 = (use_jt_fp4 && down.scheme == ExpertScheme::Jangh && ((gate.N & 31) == 0));
    const int gu_nb0 = (!fuse_gu_h32_fp4 && pf_b0_n64_enabled()) ? ((gate.N + 63) / 64) : ((gate.N + 127) / 128);
    const int gu_nb1 = use_jt_bm256 ? ((gate.N + 63) / 64)
                                    : ((gate.bits_x2 <= (use_jt_fp4 ? 4 : 5)) ? ((gate.N + 127) / 128) : ((gate.N + 63) / 64));
    const int gu_nb2 = (gate.N + 63) / 64;
    k_pf_sort_and_tile_bucketed<<<1, 256, 0, s>>>(
        topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots, ws.d_inv_sorted_pos,
        ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, gu_nb0, gu_nb1, gu_nb2,
        jt_b1_bm, jt_b2_bm, jt_b2_cap);

    uint8_t* x_fp4_data_ptr = ws.d_pf_x_fp8;
    uint8_t* x_fp4_sc_ptr = nullptr;
    bool gu_x_is_sorted = gu_per_route;
    if (use_jt_fp4) {
        if (x_mxfp4_prequant && !gu_per_route) {
            x_fp4_data_ptr = ws.d_pf_x_fp8;
            x_fp4_sc_ptr   = ws.d_mxfp4_x_sc;
        } else {
            const int prep_rows = gu_per_route ? routes : M;
            const size_t fp4_bytes = (static_cast<size_t>(prep_rows) * static_cast<size_t>(gate.K >> 1) + 15ULL) & ~15ULL;
            x_fp4_sc_ptr = ws.d_pf_x_fp8 + fp4_bytes; // Fits inside ws.d_pf_x_fp8 (17/32 < 1) -> 0 extra VRAM!
            const size_t tot_warps = static_cast<size_t>(prep_rows) * static_cast<size_t>(gate.K >> 7);
            const int prep_grid = static_cast<int>((tot_warps + 7ULL) / 8ULL);
            k_pf_prep_jangt_fp4<<<prep_grid, 256, 0, s>>>(
                x, gate.jt_su, gu_per_route ? gate.jt_cs : nullptr, gu_per_route ? gate.jt_ocol : nullptr,
                gu_per_route ? topk_ids : nullptr, gu_per_route ? ws.d_sorted_slots : nullptr,
                ws.d_pf_x_fp8, x_fp4_sc_ptr, gate.K, prep_rows, gu_per_route ? gate.n_out : 0,
                gu_per_route ? topk : 1, /*per_sorted_route=*/gu_per_route, /*x_is_sorted_in=*/false);
        }
        // Keep compact [M, K/2] x_fp4 (20.97 MB @ M=8192 <= 24 MB GB10 L2!) L2-pinned via L2::evict_last!
    } else if (gu_per_route) {
        k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids, ws.d_sorted_slots,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, routes, gate.n_out, topk,
            /*per_sorted_route=*/true, /*x_is_sorted_in=*/false);
    } else {
        k_pf_prep_jangt_fp8<<<M, 256, 0, s>>>(
            x, gate.jt_su, nullptr, nullptr, nullptr, nullptr,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, M, 0, 1,
            /*per_sorted_route=*/false, /*x_is_sorted_in=*/false);
    }

    auto call_gu_pf = [&](const uint32_t* g_ov, int g_eb, const uint32_t* u_ov, int u_eb) {
        if (use_jt_fp4) {
            dispatch_jangt_pf_fp4_bucketed<true>(
                gate.bits_x2, routes, s, x_fp4_data_ptr, x_fp4_sc_ptr, x,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_x_is_sorted,
                g_ov, g_eb, u_ov, u_eb, use_jt_bm256,
                fuse_gu_h32_fp4 ? ws.d_pf_mid_fp8 : nullptr,
                fuse_gu_h32_fp4 ? ws.d_mxfp4_mid_sc : nullptr);
        } else {
            dispatch_jangt_pf_tc_bucketed<true>(
                gate.bits_x2, routes, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route,
                g_ov, g_eb, u_ov, u_eb);
        }
    };

    // Fused Gate+Up+SwiGLU Blackwell TC prefill (with 54 GB/s PCIe DMA chunking for HostMapped layers!)
    if (pjt) cudaEventRecord(je1, s);
    const size_t gu_exp_words = static_cast<size_t>(gate.N) * static_cast<size_t>(gate.W);
    if ((gate.is_host_mapped || up.is_host_mapped)) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
    if ((gate.is_host_mapped || up.is_host_mapped) && ws.stage_cap_bytes >= gu_exp_words * 4ULL && ws.d_stage_a && ws.d_stage_b) {
        const int e_chunk = std::max(1, std::min(gate.E, static_cast<int>(ws.stage_cap_bytes / (gu_exp_words * 4ULL))));
        for (int e0 = 0; e0 < gate.E; e0 += e_chunk) {
            const int ec = std::min(e_chunk, gate.E - e0);
            const size_t cbytes = static_cast<size_t>(ec) * gu_exp_words * 4ULL;
            if (gate.is_host_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, gate.jt_packed + static_cast<size_t>(e0) * gu_exp_words, cbytes, cudaMemcpyHostToDevice, s));
            }
            if (up.is_host_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_b, up.jt_packed + static_cast<size_t>(e0) * gu_exp_words, cbytes, cudaMemcpyHostToDevice, s));
            }
            k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, gu_nb0, gu_nb1, gu_nb2, jt_b1_bm, jt_b2_bm, jt_b2_cap);
            call_gu_pf(gate.is_host_mapped ? ws.d_stage_a : nullptr, gate.is_host_mapped ? e0 : 0,
                       up.is_host_mapped   ? ws.d_stage_b : nullptr, up.is_host_mapped   ? e0 : 0);
        }
    } else {
        call_gu_pf(nullptr, 0, nullptr, 0);
    }
    if (pjt) cudaEventRecord(je2, s);

    // Rebuild 3-bucket tile_meta for Down (MXFP8 Down requires BN=128 across all 3 buckets so WN_COLS % 32 == 0!)
    const bool use_jt_dn_fp8 = pf_down_writes_fp8(gate, down);
    uint8_t* jt_dn_fp8_ptr = use_jt_dn_fp8 ? reinterpret_cast<uint8_t*>(ws.d_down_slot) : nullptr;
    uint8_t* jt_dn_sc_ptr  = use_jt_dn_fp8 ? (jt_dn_fp8_ptr + ((static_cast<size_t>(routes) * down.N + 255ULL) & ~255ULL)) : nullptr;
    const int dn_nb  = (down.N + 127) / 128;
    const int dn_nb0 = (down.scheme == ExpertScheme::Jangt && !use_jt_dn_fp8 && pf_b0_n64_enabled()) ? ((down.N + 63) / 64) : dn_nb;
    k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(
        ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, 0, down.E, dn_nb0, dn_nb, dn_nb,
        jt_b1_bm, jt_b2_bm, jt_b2_cap);

    if (down.scheme == ExpertScheme::Jangt) {
        if (use_jt_fp4) {
            const size_t tot_warps = static_cast<size_t>(routes) * static_cast<size_t>(down.K >> 7);
            const int prep_grid = static_cast<int>((tot_warps + 7ULL) / 8ULL);
            k_pf_prep_jangt_fp4<<<prep_grid, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, down.K, routes, down.n_out, 1,
                /*per_sorted_route=*/true, /*x_is_sorted_in=*/true);
        } else if (down.K <= 640 && down.n_out <= 8) {
            k_pf_prep_jangt_fp8_fast<5><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out);
        } else if (down.K <= 1152 && down.n_out <= 8) {
            k_pf_prep_jangt_fp8_fast<9><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out);
        } else if (down.K <= 2304 && down.n_out <= 8) {
            k_pf_prep_jangt_fp8_fast2w<<<(routes + 3) / 4, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out);
        } else {
            k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out, 1,
                /*per_sorted_route=*/true, /*x_is_sorted_in=*/true);
        }
        if (pjt) cudaEventRecord(je3, s);
        auto call_dn_pf = [&](const uint32_t* d_ov, int d_eb) {
            if (use_jt_fp4) {
                dispatch_jangt_pf_fp4_bucketed<false>(
                    down.bits_x2, routes, s, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_mid_raw,
                    ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true, d_ov, d_eb,
                    nullptr, 0, use_jt_bm256, jt_dn_fp8_ptr, jt_dn_sc_ptr);
            } else {
                dispatch_jangt_pf_tc_bucketed<false>(
                    down.bits_x2, routes, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
                    ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true, d_ov, d_eb);
            }
        };
        const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
        if (down.is_host_mapped) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
        if (down.is_host_mapped && ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
            const int e_chunk = std::max(1, std::min(down.E, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL))));
            for (int e0 = 0; e0 < down.E; e0 += e_chunk) {
                const int ec = std::min(e_chunk, down.E - e0);
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, down.jt_packed + static_cast<size_t>(e0) * dn_exp_words,
                                           static_cast<size_t>(ec) * dn_exp_words * 4ULL, cudaMemcpyHostToDevice, s));
                k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, dn_nb0, dn_nb, dn_nb, jt_b1_bm, jt_b2_bm, jt_b2_cap);
                call_dn_pf(ws.d_stage_a, e0);
            }
        } else {
            call_dn_pf(nullptr, 0);
        }
        if (pjt) cudaEventRecord(je4, s);
    } else if (down.scheme == ExpertScheme::Jangh) {
        const int sms_jh = current_device_sm_count();
        const int pf_grid = sms_jh * 2;
        if (use_jt_fp4) {
            if (!fuse_gu_h32_fp4) {
                const size_t tot_warps = static_cast<size_t>(routes) * static_cast<size_t>(down.K >> 5);
                const int prep_grid = static_cast<int>((tot_warps + 7ULL) / 8ULL);
                k_pf_prep_jangh_fp4<<<prep_grid, 256, 0, s>>>(
                    ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, down.K, routes);
            }
        } else if (down.K <= 640) {
            k_pf_prep_jangh_fp8_fast<20><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        } else if (down.K <= 1152) {
            k_pf_prep_jangh_fp8_fast<36><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        } else if (down.K <= 2304) {
            k_pf_prep_jangh_fp8_fast2w<<<(routes + 3) / 4, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        } else {
            k_pf_prep_jangh_fp8<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        }
        auto launch_jh_pf_b = [&](const uint32_t* pk_ptr, int e_base, int bm, int bucket) {
            if (use_jt_fp4) {
                if (bm == 256) {
                    constexpr int kJhSmem = 49152;
                    static std::once_flag jh256_once[16];
                    int dev = 0; cudaGetDevice(&dev);
                    const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
                    std::call_once(jh256_once[dslot], [] {
                        CUDA_CHECK(cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem));
                        CUDA_CHECK(cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem));
                        CUDA_CHECK(cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem));
                    });
                    if (down.jh_bits == 2)      k_jangh_pf_fp4_bm256_tc<2><<<sms_jh, 512, kJhSmem, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 3) k_jangh_pf_fp4_bm256_tc<3><<<sms_jh, 512, kJhSmem, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 4) k_jangh_pf_fp4_bm256_tc<4><<<sms_jh, 512, kJhSmem, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                } else if (bm == 32) {
                    if (down.jh_bits == 2)      k_jangh_pf_fp4_tc<2, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 3) k_jangh_pf_fp4_tc<3, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 4) k_jangh_pf_fp4_tc<4, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                } else if (bm == 64) {
                    if (down.jh_bits == 2)      k_jangh_pf_fp4_tc<2, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 3) k_jangh_pf_fp4_tc<3, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 4) k_jangh_pf_fp4_tc<4, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                } else {
                    if (down.jh_bits == 2)      k_jangh_pf_fp4_tc<2, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 3) k_jangh_pf_fp4_tc<3, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                    else if (down.jh_bits == 4) k_jangh_pf_fp4_tc<4, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_mxfp4_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket, jt_dn_fp8_ptr, jt_dn_sc_ptr);
                }
                return;
            }
            if (bm == 32) {
                if (down.jh_bits == 2)      k_jangh_pf_e4m3_tc<2, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 3) k_jangh_pf_e4m3_tc<3, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 4) k_jangh_pf_e4m3_tc<4, 32><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
            } else if (bm == 64) {
                if (down.jh_bits == 2)      k_jangh_pf_e4m3_tc<2, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 3) k_jangh_pf_e4m3_tc<3, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 4) k_jangh_pf_e4m3_tc<4, 64><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
            } else {
                if (down.jh_bits == 2)      k_jangh_pf_e4m3_tc<2, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 3) k_jangh_pf_e4m3_tc<3, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
                else if (down.jh_bits == 4) k_jangh_pf_e4m3_tc<4, 128><<<pf_grid, 256, 0, s>>>(ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K, e_base, bucket);
            }
        };
        auto launch_jh_pf = [&](const uint32_t* pk_ptr, int e_base) {
            launch_jh_pf_b(pk_ptr, e_base, 32, 0);
            if (routes > 32) launch_jh_pf_b(pk_ptr, e_base, use_jt_bm256 ? 128 : 64, 1);
            if (routes > (use_jt_bm256 ? 128 : 64)) launch_jh_pf_b(pk_ptr, e_base, use_jt_bm256 ? 256 : 128, 2);
        };
        const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>((down.K >> 5) * down.jh_bits);
        if (down.is_host_mapped) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
        if (down.is_host_mapped && ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
            const int e_chunk = std::max(1, std::min(down.E, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL))));
            for (int e0 = 0; e0 < down.E; e0 += e_chunk) {
                const int ec = std::min(e_chunk, down.E - e0);
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, down.tq2_packed + static_cast<size_t>(e0) * dn_exp_words,
                                           static_cast<size_t>(ec) * dn_exp_words * 4ULL, cudaMemcpyHostToDevice, s));
                k_pf_build_tiles_bucketed<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, dn_nb, dn_nb, dn_nb, jt_b1_bm, jt_b2_bm, jt_b2_cap);
                launch_jh_pf(ws.d_stage_a, e0);
            }
        } else {
            launch_jh_pf(down.tq2_packed, 0);
        }
        if (pjt) { cudaEventRecord(je3, s); cudaEventRecord(je4, s); }
    }

    // 5. Combine (reads contiguous expert-sorted d_down_slot via ws.d_inv_sorted_pos in exact ascending k order!)
    if (wait_before_combine != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
    }
    auto finish_pjt = [&]() {
        if (!pjt) return;
        cudaEventRecord(je5, s);
        cudaEventSynchronize(je5);
        float ms01=0, ms12=0, ms23=0, ms34=0, ms45=0;
        cudaEventElapsedTime(&ms01, je0, je1);
        cudaEventElapsedTime(&ms12, je1, je2);
        cudaEventElapsedTime(&ms23, je2, je3);
        cudaEventElapsedTime(&ms34, je3, je4);
        cudaEventElapsedTime(&ms45, je4, je5);
        std::fprintf(stderr,
            "[PROF-MOE-JANGT M=%d I=%d g_out=%d g_cs=%d d_out=%d d_cs=%d] tot=%.2fms | sort+px=%.2f gu=%.2f pmid=%.2f dn=%.2f comb=%.2f\n",
            M, gate.N, gate.n_out, gate.jt_cs != nullptr ? 1 : 0, down.n_out, down.jt_cs != nullptr ? 1 : 0,
            ms01+ms12+ms23+ms34+ms45, ms01, ms12, ms23, ms34, ms45);
        cudaEventDestroy(je0); cudaEventDestroy(je1); cudaEventDestroy(je2);
        cudaEventDestroy(je3); cudaEventDestroy(je4); cudaEventDestroy(je5);
    };
    if (use_jt_dn_fp8) {
        if (half0_done_ev != nullptr && (M & 1) == 0 && M >= 2) {
            const int M_h = M >> 1;
            launch_combine_mxfp8(jt_dn_fp8_ptr, jt_dn_sc_ptr, ws.d_inv_sorted_pos, topk_wts, y_out, M_h, down.N, rs_h0);
            CUDA_CHECK(cudaEventRecord(half0_done_ev, s));
            launch_combine_mxfp8(jt_dn_fp8_ptr, jt_dn_sc_ptr,
                                 ws.d_inv_sorted_pos + static_cast<size_t>(M_h) * topk,
                                 topk_wts + static_cast<size_t>(M_h) * topk,
                                 y_out + static_cast<size_t>(M_h) * down.N,
                                 M_h, down.N, rs_h1);
        } else {
            launch_combine_mxfp8(jt_dn_fp8_ptr, jt_dn_sc_ptr, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, rs_h0);
        }
        finish_pjt();
        return;
    }
    if (half0_done_ev != nullptr && (M & 1) == 0 && M >= 2) {
        const int M_h = M >> 1;
        dim3 cgrid_h(((down.N >> 3) + 255) / 256, M_h, 1);
        k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
            ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M_h, down.N, topk, add_to_y);
        CUDA_CHECK(cudaEventRecord(half0_done_ev, s));
        k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
            ws.d_down_slot,
            ws.d_inv_sorted_pos + static_cast<size_t>(M_h) * topk,
            topk_wts + static_cast<size_t>(M_h) * topk,
            y_out + static_cast<size_t>(M_h) * down.N,
            M_h, down.N, topk, add_to_y);
    } else {
        dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, topk, add_to_y);
    }
    finish_pjt();
}

} // namespace ds41j::kernels
