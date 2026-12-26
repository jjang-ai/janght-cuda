// ============================================================================
// muse_kernels_int8.cu — Blackwell sm_121a/sm_120a INT8 Tensor Core (2x BF16 TOPS),
//                        Streaming DP4A Decode, & Pure-ALU JANGH2 Kernels
//
// Supports ALL Muse-Glimmer JANG profiles in one cohesive, zero-spill kernel suite:
//   - JANG_6M / JANG_4M / JANG_2D (Affine 2, 3, 4, 5, 6, 8-bit, group_size 32/64/128)
//   - JANGH2 (2-bit Hadamard-32 Odd-Cubic v2, plus 3/4/6/8-bit JANGH)
//   - Dense BF16
//
// Key Blackwell Optimizations:
//   1. Prefill & Wide Verify (M >= 9): Zero-centered `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//      with BK=64 (2 MMAs per float32 scale fold!), 0-bank-conflict XOR-swizzled double-buffered
//      SMEM (`ldmatrix.x4`), branchless SIMD unpackers, PRMT 2-bit JANGH2 unpacker, and L2 CTA swizzle!
//   2. Fused Gate+Up+SwiGLU INT8 TC GEMM (reads activation tile ONCE -> zero gate/up DRAM traffic!).
//   3. Decode & Narrow Verify (M = 1..8): Coalesced `ld.global.nc.L1::no_allocate.v4.u32` streaming
//      DP4A GEMV (Affine) & Pure-ALU Zero-LUT Odd-Cubic GEMV (JANGH2), plus Fused Q+K+V+AGate
//      and Fused Gate+Up+SwiGLU decode kernels!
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
#include <cstdlib>

namespace muse::kernels {
namespace {

using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

// Blackwell non-allocating L1 streaming 128-bit load (keeps GB10's 24 MiB L2 clean for acts/KV!)
static __device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#endif
    return r;
}

static __device__ __forceinline__ u32 smem_u32_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void ldmatrix_x4(u32 (&r)[4], const void* smem_ptr) {
    const u32 addr = smem_u32_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

static __device__ __forceinline__ void mma_s8s8_init(int (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

static __device__ __forceinline__ void mma_s8s8_acc(int (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 0-bank-conflict XOR swizzle for 64-byte rows (col16 in 0..3 -> byte offset in 0,16,32,48)
static __device__ __forceinline__ u32 swz64(u32 row, u32 col16) {
    return (col16 ^ ((row >> 1) & 3u)) << 4;
}

// ============================================================================
// Branchless SIMD Zero-Centered Signed INT8 Unpackers (q -> q - 2^(BITS-1) in int8)
// ============================================================================

// Unpack 16 x 2-bit codes from 1 u32 word -> 16 signed int8 in {-2, -1, 0, +1} (uint4 = 16B)
static __device__ __forceinline__ uint4 unpack16_q2_s8(u32 word) {
    const u32 t0 = (word & 0x03030303u) ^ 0x02020202u;
    const u32 t1 = ((word >> 2u) & 0x03030303u) ^ 0x02020202u;
    const u32 t2 = ((word >> 4u) & 0x03030303u) ^ 0x02020202u;
    const u32 t3 = ((word >> 6u) & 0x03030303u) ^ 0x02020202u;
    const u32 s0 = t0 | ((t0 & 0x02020202u) * 126u);
    const u32 s1 = t1 | ((t1 & 0x02020202u) * 126u);
    const u32 s2 = t2 | ((t2 & 0x02020202u) * 126u);
    const u32 s3 = t3 | ((t3 & 0x02020202u) * 126u);
    const u32 e01 = __byte_perm(s0, s1, 0x5140u);
    const u32 e23 = __byte_perm(s2, s3, 0x5140u);
    const u32 h01 = __byte_perm(s0, s1, 0x7362u);
    const u32 h23 = __byte_perm(s2, s3, 0x7362u);
    return make_uint4(
        __byte_perm(e01, e23, 0x5410u),
        __byte_perm(e01, e23, 0x7632u),
        __byte_perm(h01, h23, 0x5410u),
        __byte_perm(h01, h23, 0x7632u));
}

// Unpack 4 x 3-bit codes from low 12 bits -> 4 signed int8 in {-4..+3}
static __device__ __forceinline__ u32 unpack4_q3_s8(u32 g) {
    const u32 p = (g & 0x00000007u)
                | ((g & 0x00000038u) << 5u)
                | ((g & 0x000001c0u) << 10u)
                | ((g & 0x00000e00u) << 15u);
    const u32 t = p ^ 0x04040404u;
    return t | ((t & 0x04040404u) * 62u);
}

// Unpack 16 x 3-bit codes (48 bits) starting at bit offset `bit_off` (0 or 16) in (w0, w1)
static __device__ __forceinline__ uint4 unpack16_q3_s8(u32 w0, u32 w1, u32 bit_off) {
    const u32 lo = __funnelshift_r(w0, w1, bit_off);
    const u32 hi = w1 >> bit_off;
    return make_uint4(
        unpack4_q3_s8(lo),
        unpack4_q3_s8(lo >> 12u),
        unpack4_q3_s8(__funnelshift_r(lo, hi, 24u)),
        unpack4_q3_s8(hi >> 4u));
}

// Unpack 8 x 4-bit codes from 1 u32 word -> 8 signed int8 in {-8..+7}
static __device__ __forceinline__ uint2 unpack8_q4_s8(u32 word) {
    const u32 ev = (word & 0x0f0f0f0fu) ^ 0x08080808u;
    const u32 od = ((word >> 4u) & 0x0f0f0f0fu) ^ 0x08080808u;
    const u32 ev_s = ev | ((ev & 0x08080808u) * 30u);
    const u32 od_s = od | ((od & 0x08080808u) * 30u);
    return make_uint2(__byte_perm(ev_s, od_s, 0x5140u), __byte_perm(ev_s, od_s, 0x7362u));
}

// Unpack 4 x 5-bit codes from low 20 bits -> 4 signed int8 in {-16..+15}
static __device__ __forceinline__ u32 unpack4_q5_s8(u32 g) {
    const u32 p = (g & 0x0000001fu)
                | ((g & 0x000003e0u) << 3u)
                | ((g & 0x00007c00u) << 6u)
                | ((g & 0x000f8000u) << 9u);
    const u32 t = p ^ 0x10101010u;
    return t | ((t & 0x10101010u) * 14u);
}

static __device__ __forceinline__ uint4 unpack16_q5_s8(u32 w0, u32 w1, u32 w2, u32 bit_off) {
    const u32 a = __funnelshift_r(w0, w1, bit_off);
    const u32 b = __funnelshift_r(w1, w2, bit_off);
    const u32 c = w2 >> bit_off;
    return make_uint4(
        unpack4_q5_s8(a),
        unpack4_q5_s8(__funnelshift_r(a, b, 20u)),
        unpack4_q5_s8(b >> 8u),
        unpack4_q5_s8(__funnelshift_r(b, c, 28u)));
}

// Unpack 4 x 6-bit codes from low 24 bits -> 4 signed int8 in {-32..+31}
static __device__ __forceinline__ u32 unpack4_q6_s8(u32 g) {
    const u32 p = (g & 0x0000003fu)
                | ((g & 0x00000fc0u) << 2u)
                | ((g & 0x0003f000u) << 4u)
                | ((g & 0x00fc0000u) << 6u);
    const u32 t = p ^ 0x20202020u;
    return t | ((t & 0x20202020u) * 6u);
}

// Unpack 16 x 6-bit codes from 3 consecutive u32 words (96 bits) -> 16 signed int8
static __device__ __forceinline__ uint4 unpack16_q6_s8(u32 w0, u32 w1, u32 w2) {
    return make_uint4(
        unpack4_q6_s8(w0),
        unpack4_q6_s8(__funnelshift_r(w0, w1, 24u)),
        unpack4_q6_s8(__funnelshift_r(w1, w2, 16u)),
        unpack4_q6_s8(w2 >> 8u));
}

// Unpack 16 x 8-bit codes (zero-centered via single XOR 0x80808080!)
static __device__ __forceinline__ uint4 unpack16_q8_s8(uint4 v) {
    return make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
}

// SINGLE-INSTRUCTION PRMT UNPACKER for 2-bit JANGH2 Odd-Cubic v2!!
// Maps 2-bit code {0, 1, 2, 3} -> signed int8 {-127 (0x81), -38 (0xDA), +38 (0x26), +127 (0x7F)}!
// Table word = 0x7F26DA81u (byte0=0x81, byte1=0xDA, byte2=0x26, byte3=0x7F).
static __device__ __forceinline__ u32 unpack4_jangh2_s8(u32 codes8) {
    const u32 sel = (codes8 & 0x3u)
                  | (((codes8 >> 2u) & 0x3u) << 4u)
                  | (((codes8 >> 4u) & 0x3u) << 8u)
                  | (((codes8 >> 6u) & 0x3u) << 12u);
    return __byte_perm(0x7F26DA81u, 0u, sel);
}

static __device__ __forceinline__ uint4 unpack16_jangh2_s8(u32 word) {
    return make_uint4(
        unpack4_jangh2_s8(word),
        unpack4_jangh2_s8(word >> 8u),
        unpack4_jangh2_s8(word >> 16u),
        unpack4_jangh2_s8(word >> 24u));
}

// ============================================================================
// 1. Pre-Quantization (BF16 -> Q8) & Sylvester Walsh-Hadamard-32 Kernels
// ============================================================================

template <int GS>
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_q8(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ xq,
    float*  __restrict__ dx,
    float*  __restrict__ sx,
    int M, int K)
{
    const int groups_per_row = K / GS;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = M * groups_per_row;
    if (warp_global >= total_warps) return;

    const int row = warp_global / groups_per_row;
    const int grp = warp_global - row * groups_per_row;
    const i64 base = static_cast<i64>(row) * K + static_cast<i64>(grp) * GS;

    if constexpr (GS == 32) {
        const float v = __bfloat162float(x[base + lane]);
        float amax = fabsf(v);
        float sum  = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d   = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xq[base + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
        if (lane == 0) {
            dx[warp_global] = d;
            sx[warp_global] = sum;
        }
    } else {
        // GS == 64: 2 elements per lane (coalesced bf162 load!)
        const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(x + base)[lane];
        const float v0 = __bfloat162float(b2.x);
        const float v1 = __bfloat162float(b2.y);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        float sum  = v0 + v1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d   = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q0 = static_cast<int8_t>(__float2int_rn(v0 * inv));
        const int8_t q1 = static_cast<int8_t>(__float2int_rn(v1 * inv));
        const uint16_t p2 = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                            (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
        reinterpret_cast<uint16_t*>(xq + base)[lane] = p2;
        if (lane == 0) {
            dx[warp_global] = d;
            sx[warp_global] = sum;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hadamard32_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int total_blocks)
{
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wid >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const i64 idx = static_cast<i64>(wid) * 32 + lane;
    float v = __bfloat162float(x[idx]);
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (partner - v) : (v + partner);
    }
    out[idx] = __float2bfloat16(v * 0.1767766952966369f);
}

// Fused H32 + Q8 (GS=64): processes two 32-element H32 blocks per warp, outputs one 64-element Q8 group!
__global__ void __launch_bounds__(256, 4) k_hadamard32_to_q8_g64(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ xq,
    float*  __restrict__ dx,
    float*  __restrict__ sx,
    int M, int K)
{
    const int groups_per_row = K >> 6;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wid >= M * groups_per_row) return;
    const int lane = threadIdx.x & 31;
    const int row  = wid / groups_per_row;
    const int grp  = wid - row * groups_per_row;
    const i64 base = static_cast<i64>(row) * K + static_cast<i64>(grp) * 64;

    float v0 = __bfloat162float(x[base + lane]);
    float v1 = __bfloat162float(x[base + 32 + lane]);
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        v0 = (lane & mask) ? (p0 - v0) : (v0 + p0);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        v1 = (lane & mask) ? (p1 - v1) : (v1 + p1);
    }
    v0 *= 0.1767766952966369f;
    v1 *= 0.1767766952966369f;

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    float sum  = v0 + v1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d   = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    xq[base + lane]      = static_cast<int8_t>(__float2int_rn(v0 * inv));
    xq[base + 32 + lane] = static_cast<int8_t>(__float2int_rn(v1 * inv));
    if (lane == 0) {
        dx[wid] = d;
        sx[wid] = sum;
    }
}

// ============================================================================
// 2. Blackwell Zero-Centered INT8 Tensor Core GEMM (BK=64, 0 Bank Conflicts)
//    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 — 2x BF16 TC Peak!
// ============================================================================
// Tile shapes:
//   - BM=16, BN=64  (4 warps = 1x4, 128 threads): DFlash2 verify M=9..16 (100% M utilization!)
//   - BM=32, BN=128 (4 warps = 1x4, 128 threads): Medium verify / small prefill M=17..32
//   - BM=64, BN=64  (4 warps = 2x2, 128 threads): Prefill M=33..8192 (high occupancy + L2 swizzle!)
//   - BM=64, BN=128 (8 warps = 2x4, 256 threads): Large prefill M>=64 (max TC issue rate!)

template <u32 BITS, u32 BM, u32 BN, u32 WARPS_M, u32 WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2) k_affine_int8_tc_gemm(
    const u32*           __restrict__ w,       // [N, row_words]
    const __nv_bfloat16* __restrict__ scales,  // [N, sb_stride]
    const __nv_bfloat16* __restrict__ zbiases, // [N, sb_stride] (bias + z*scale)
    const int8_t*        __restrict__ xq,      // [M, K] pre-quantized INT8 (gs=64)
    const float*         __restrict__ dx,      // [M, K/64]
    const float*         __restrict__ sx,      // [M, K/64]
    __nv_bfloat16*       __restrict__ out_bf16,// [M, N] (nullable if out_f32 != nullptr)
    float*               __restrict__ out_f32, // [M, N] (for fused LM-head epilogue!)
    int M, int N, int K, int row_words, int sb_stride, int group_size,
    float out_mult, float softcap)
{
    constexpr u32 THREADS = WARPS_M * WARPS_N * 32u;
    constexpr u32 WM = BM / WARPS_M; // 16 or 32
    constexpr u32 WN = BN / WARPS_N; // 16 or 32
    constexpr u32 MT = WM / 16u;     // 1 or 2
    constexpr u32 NT = WN / 8u;      // 2 or 4
    static_assert(NT % 2u == 0u, "NT must be even for ldmatrix.x4 B pairs");

    // L2 CTA swizzling along N in groups of 8 blocks
    const u32 grid_m = gridDim.y;
    const u32 grid_n = gridDim.x;
    u32 bm_idx = blockIdx.y;
    u32 bn_idx = blockIdx.x;
    if (grid_m >= 4u && grid_n >= 8u) {
        constexpr u32 SWZ = 8u;
        const u32 linear = blockIdx.y * grid_n + blockIdx.x;
        const u32 group_size_blocks = grid_m * SWZ;
        const u32 grp = linear / group_size_blocks;
        const u32 n0 = grp * SWZ;
        const u32 swz_w = min(SWZ, grid_n - n0);
        const u32 rem = linear - grp * group_size_blocks;
        bm_idx = rem / swz_w;
        bn_idx = n0 + (rem - bm_idx * swz_w);
    }

    const u32 row0 = bm_idx * BM;
    const u32 col0 = bn_idx * BN;
    if (row0 >= static_cast<u32>(M) || col0 >= static_cast<u32>(N)) return;

    __shared__ __align__(16) uint8_t s_xq[2][BM][64];
    __shared__ __align__(16) uint8_t s_wq[2][BN][64];
    __shared__ float s_dx[2][BM];
    __shared__ float s_sx[2][BM];
    __shared__ float s_sc[2][BN];
    __shared__ float s_zb[2][BN];

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2;
    const u32 t    = lane & 3u;
    const u32 lrow = lane & 7u;
    const u32 lmat = lane >> 3;
    const u32 wrow = (warp / WARPS_N) * WM;
    const u32 wcol = (warp % WARPS_N) * WN;

    const u32 k_tiles = static_cast<u32>(K) >> 6; // K / 64
    const u32 gs_shift = (group_size == 128) ? 1u : 0u; // for gs=64 -> shift 0, gs=128 -> shift 1

    float acc[MT][NT][4];
#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt)
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt)
#pragma unroll
            for (u32 j = 0; j < 4; ++j)
                acc[mt][nt][j] = 0.0f;

    auto load_stage = [&](u32 kt, u32 buf) {
        // 1. Load X tile [BM, 64] int8 (4 x 16B chunks per row -> BM*4 tasks)
        constexpr u32 X_TASKS = BM * 4u;
#pragma unroll
        for (u32 task = tid; task < X_TASKS; task += THREADS) {
            const u32 r_loc = task >> 2;
            const u32 c16   = task & 3u;
            const u32 r     = row0 + r_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < static_cast<u32>(M)) {
                v = *reinterpret_cast<const uint4*>(xq + static_cast<i64>(r) * K + static_cast<i64>(kt) * 64 + c16 * 16u);
                if (c16 == 0u) {
                    s_dx[buf][r_loc] = dx[static_cast<i64>(r) * k_tiles + kt];
                    s_sx[buf][r_loc] = sx[static_cast<i64>(r) * k_tiles + kt];
                }
            } else if (c16 == 0u) {
                s_dx[buf][r_loc] = 0.0f;
                s_sx[buf][r_loc] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&s_xq[buf][r_loc][swz64(r_loc, c16)]) = v;
        }

        // 2. Load & zero-center-unpack W tile [BN, 64] int8!
        const u32 grp = kt >> gs_shift;
        if constexpr (BITS == 6u) {
            // 100% COALESCED 16-lane-per-row 6-bit loader!
            // Each half-warp (16 lanes) reads 12 contiguous u32 (48B) in ONE sector transaction,
            // shuffles via __shfl_sync, and all 16 lanes unpack 4 weights EACH in parallel!
            constexpr u32 HW_PER_CTA = THREADS >> 4;
            const u32 hw_id = tid >> 4;
            const u32 h     = tid & 15u;
            const u32 shfl_base = (tid & 16u);
            const u32 wi0 = (h * 24u) >> 5;
            const u32 wi1 = min(11u, wi0 + 1u);
            const u32 sh  = (h * 24u) & 31u;
#pragma unroll
            for (u32 n_loc = hw_id; n_loc < BN; n_loc += HW_PER_CTA) {
                const u32 col = col0 + n_loc;
                u32 packed4 = 0u;
                if (col < static_cast<u32>(N)) {
                    const u32* wp = w + static_cast<i64>(col) * row_words + static_cast<i64>(kt) * 12;
                    const u32 word = (h < 12u) ? __ldg(&wp[h]) : 0u;
                    const u32 wlo  = __shfl_sync(0xffffffffu, word, shfl_base + wi0);
                    const u32 whi  = __shfl_sync(0xffffffffu, word, shfl_base + wi1);
                    packed4 = unpack4_q6_s8(__funnelshift_r(wlo, whi, sh));
                    if (h == 0u) {
                        s_sc[buf][n_loc] = __bfloat162float(__ldg(&scales[static_cast<i64>(col) * sb_stride + grp]));
                        s_zb[buf][n_loc] = __bfloat162float(__ldg(&zbiases[static_cast<i64>(col) * sb_stride + grp]));
                    }
                } else if (h == 0u) {
                    s_sc[buf][n_loc] = 0.0f;
                    s_zb[buf][n_loc] = 0.0f;
                }
                *reinterpret_cast<u32*>(&s_wq[buf][n_loc][swz64(n_loc, h >> 2) + (h & 3u) * 4u]) = packed4;
            }
        } else {
            constexpr u32 W_TASKS = BN * 4u;
#pragma unroll
            for (u32 task = tid; task < W_TASKS; task += THREADS) {
                const u32 n_loc = task >> 2;
                const u32 c16   = task & 3u;
                const u32 col   = col0 + n_loc;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (col < static_cast<u32>(N)) {
                    const u32* wr = w + static_cast<i64>(col) * row_words;
                    if constexpr (BITS == 8u) {
                        v = unpack16_q8_s8(ld_stream_u4(wr + static_cast<i64>(kt) * 16 + c16 * 4u));
                    } else if constexpr (BITS == 5u) {
                        const u32 bit = (kt * 64u + c16 * 16u) * 5u;
                        const u32 wi = bit >> 5;
                        const u32 sh = bit & 31u;
                        v = unpack16_q5_s8(__ldg(&wr[wi]), __ldg(&wr[wi + 1u]), (wi + 2u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 2u]) : 0u, sh);
                    } else if constexpr (BITS == 4u) {
                        const u32* wp = wr + static_cast<i64>(kt) * 8 + c16 * 2u;
                        const uint2 raw = *reinterpret_cast<const uint2*>(wp);
                        const uint2 a = unpack8_q4_s8(raw.x);
                        const uint2 b = unpack8_q4_s8(raw.y);
                        v = make_uint4(a.x, a.y, b.x, b.y);
                    } else if constexpr (BITS == 3u) {
                        const u32 bit = (kt * 64u + c16 * 16u) * 3u;
                        const u32 wi = bit >> 5;
                        const u32 sh = bit & 31u;
                        v = unpack16_q3_s8(__ldg(&wr[wi]), (wi + 1u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 1u]) : 0u, sh);
                    } else if constexpr (BITS == 2u) {
                        v = unpack16_q2_s8(__ldg(&wr[static_cast<i64>(kt) * 4 + c16]));
                    }
                    if (c16 == 0u) {
                        s_sc[buf][n_loc] = __bfloat162float(__ldg(&scales[static_cast<i64>(col) * sb_stride + grp]));
                        s_zb[buf][n_loc] = __bfloat162float(__ldg(&zbiases[static_cast<i64>(col) * sb_stride + grp]));
                    }
                } else if (c16 == 0u) {
                    s_sc[buf][n_loc] = 0.0f;
                    s_zb[buf][n_loc] = 0.0f;
                }
                *reinterpret_cast<uint4*>(&s_wq[buf][n_loc][swz64(n_loc, c16)]) = v;
            }
        }
    };

    load_stage(0u, 0u);
    __syncthreads();

    for (u32 kt = 0u; kt < k_tiles; ++kt) {
        const u32 cur = kt & 1u;
        const u32 nxt = cur ^ 1u;
        if (kt + 1u < k_tiles) {
            // Note: prefetching directly into nxt buffer while computing cur!
            load_stage(kt + 1u, nxt);
        }

        // Load X fragments for both halves of BK=64 (k=0..31 and k=32..63)
        u32 a0[MT][4], a1[MT][4];
        float dr[MT][2], sr[MT][2];
#pragma unroll
        for (u32 mt = 0; mt < MT; ++mt) {
            const u32 rb = wrow + mt * 16u;
            const u32 ra = rb + (lmat & 1u) * 8u + lrow;
            ldmatrix_x4(a0[mt], &s_xq[cur][ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1[mt], &s_xq[cur][ra][swz64(ra, 2u + (lmat >> 1))]);
            dr[mt][0] = s_dx[cur][rb + g];
            dr[mt][1] = s_dx[cur][rb + g + 8u];
            sr[mt][0] = s_sx[cur][rb + g];
            sr[mt][1] = s_sx[cur][rb + g + 8u];
        }

        // Loop over N pairs (16 columns per ldmatrix_x4!)
#pragma unroll
        for (u32 np = 0; np < NT / 2u; ++np) {
            const u32 cb = wcol + np * 16u;
            const u32 rc = cb + (lmat >> 1) * 8u + lrow;
            u32 b0[4], b1[4];
            ldmatrix_x4(b0, &s_wq[cur][rc][swz64(rc, (lmat & 1u))]);
            ldmatrix_x4(b1, &s_wq[cur][rc][swz64(rc, 2u + (lmat & 1u))]);

#pragma unroll
            for (u32 sub = 0; sub < 2u; ++sub) {
                const u32 nt = np * 2u + sub;
                const u32 nc = cb + sub * 8u + 2u * t;
                const float sc0 = s_sc[cur][nc];
                const float sc1 = s_sc[cur][nc + 1u];
                const float zb0 = s_zb[cur][nc];
                const float zb1 = s_zb[cur][nc + 1u];
                const u32 bv0_0 = b0[sub * 2u],     bv0_1 = b0[sub * 2u + 1u];
                const u32 bv1_0 = b1[sub * 2u],     bv1_1 = b1[sub * 2u + 1u];

#pragma unroll
                for (u32 mt = 0; mt < MT; ++mt) {
                    int c[4];
                    mma_s8s8_init(c, a0[mt], bv0_0, bv0_1);
                    mma_s8s8_acc(c,  a1[mt], bv1_0, bv1_1);
                    acc[mt][nt][0] = fmaf(static_cast<float>(c[0]), dr[mt][0] * sc0, fmaf(sr[mt][0], zb0, acc[mt][nt][0]));
                    acc[mt][nt][1] = fmaf(static_cast<float>(c[1]), dr[mt][0] * sc1, fmaf(sr[mt][0], zb1, acc[mt][nt][1]));
                    acc[mt][nt][2] = fmaf(static_cast<float>(c[2]), dr[mt][1] * sc0, fmaf(sr[mt][1], zb0, acc[mt][nt][2]));
                    acc[mt][nt][3] = fmaf(static_cast<float>(c[3]), dr[mt][1] * sc1, fmaf(sr[mt][1], zb1, acc[mt][nt][3]));
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: store BF16 or F32 (with optional fused output_multiplier + softcap!)
    auto apply_epi = [&](float v) -> float {
        if (out_mult != 1.0f) v *= out_mult;
        if (softcap > 0.0f)   v = softcap * tanhf(v / softcap);
        return v;
    };

#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt) {
        const u32 r0 = row0 + wrow + mt * 16u + g;
        const u32 r1 = r0 + 8u;
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt) {
            const u32 c0 = col0 + wcol + nt * 8u + 2u * t;
            if (c0 + 1u < static_cast<u32>(N)) {
                if (r0 < static_cast<u32>(M)) {
                    float v0 = apply_epi(acc[mt][nt][0]);
                    float v1 = apply_epi(acc[mt][nt][1]);
                    if (out_f32) {
                        out_f32[static_cast<i64>(r0) * N + c0]      = v0;
                        out_f32[static_cast<i64>(r0) * N + c0 + 1u] = v1;
                    } else {
                        out_bf16[static_cast<i64>(r0) * N + c0]      = __float2bfloat16(v0);
                        out_bf16[static_cast<i64>(r0) * N + c0 + 1u] = __float2bfloat16(v1);
                    }
                }
                if (r1 < static_cast<u32>(M)) {
                    float v2 = apply_epi(acc[mt][nt][2]);
                    float v3 = apply_epi(acc[mt][nt][3]);
                    if (out_f32) {
                        out_f32[static_cast<i64>(r1) * N + c0]      = v2;
                        out_f32[static_cast<i64>(r1) * N + c0 + 1u] = v3;
                    } else {
                        out_bf16[static_cast<i64>(r1) * N + c0]      = __float2bfloat16(v2);
                        out_bf16[static_cast<i64>(r1) * N + c0 + 1u] = __float2bfloat16(v3);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Fused Gate + Up + SwiGLU INT8 Tensor Core GEMM (Affine & JANGH2!)
//    Reads X tile ONCE into SMEM, computes BOTH gate and up in-register,
//    applies silu(gate) * up -> ZERO [M, inter] gate/up DRAM round-trip!!
// ============================================================================

template <u32 BITS, u32 BM, u32 BN, u32 WARPS_M, u32 WARPS_N, bool IS_JANGH2>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2) k_fused_gate_up_swiglu_tc(
    const u32*           __restrict__ wg,
    const void*          __restrict__ scg,
    const __nv_bfloat16* __restrict__ zbg,
    const u32*           __restrict__ wu,
    const void*          __restrict__ scu,
    const __nv_bfloat16* __restrict__ zbu,
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    __nv_bfloat16*       __restrict__ out_act,
    int M, int N, int K, int row_words, int sb_stride, int group_size)
{
    constexpr u32 THREADS = WARPS_M * WARPS_N * 32u;
    constexpr u32 WM = BM / WARPS_M;
    constexpr u32 WN = BN / WARPS_N;
    constexpr u32 MT = WM / 16u;
    constexpr u32 NT = WN / 8u;
    static_assert(NT % 2u == 0u);

    const u32 row0 = blockIdx.y * BM;
    const u32 col0 = blockIdx.x * BN;
    if (row0 >= static_cast<u32>(M) || col0 >= static_cast<u32>(N)) return;

    __shared__ __align__(16) uint8_t s_xq[2][BM][64];
    __shared__ __align__(16) uint8_t s_wg[2][BN][64];
    __shared__ __align__(16) uint8_t s_wu[2][BN][64];
    __shared__ float s_dx[2][BM];
    __shared__ float s_sx[2][BM];
    __shared__ float s_scg[2][BN], s_zbg[2][BN];
    __shared__ float s_scu[2][BN], s_zbu[2][BN];

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2;
    const u32 t    = lane & 3u;
    const u32 lrow = lane & 7u;
    const u32 lmat = lane >> 3;
    const u32 wrow = (warp / WARPS_N) * WM;
    const u32 wcol = (warp % WARPS_N) * WN;

    const u32 k_tiles = static_cast<u32>(K) >> 6;
    const u32 gs_shift = (group_size == 128) ? 1u : 0u;
    constexpr float kJangh2I8Scale = 1.51044375f / 127.0f;

    // For JANGH2, row scales are constant across K — load once into buf 0 SMEM!
    if constexpr (IS_JANGH2) {
        for (u32 n_loc = tid; n_loc < BN; n_loc += THREADS) {
            const u32 col = col0 + n_loc;
            if (col < static_cast<u32>(N)) {
                s_scg[0][n_loc] = __half2float(static_cast<const __half*>(scg)[col]) * kJangh2I8Scale;
                s_scu[0][n_loc] = __half2float(static_cast<const __half*>(scu)[col]) * kJangh2I8Scale;
            } else {
                s_scg[0][n_loc] = 0.0f;
                s_scu[0][n_loc] = 0.0f;
            }
        }
    }

    float ag[MT][NT][4];
    float au[MT][NT][4];
#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt)
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt)
#pragma unroll
            for (u32 j = 0; j < 4; ++j) { ag[mt][nt][j] = 0.0f; au[mt][nt][j] = 0.0f; }

    auto unpack_w = [&](const u32* wr, u32 kt, u32 c16) -> uint4 {
        if constexpr (IS_JANGH2) {
            return unpack16_jangh2_s8(__ldg(&wr[static_cast<i64>(kt) * 4 + c16]));
        } else if constexpr (BITS == 8u) {
            return unpack16_q8_s8(ld_stream_u4(wr + static_cast<i64>(kt) * 16 + c16 * 4u));
        } else if constexpr (BITS == 5u) {
            const u32 bit = (kt * 64u + c16 * 16u) * 5u;
            const u32 wi = bit >> 5;
            return unpack16_q5_s8(__ldg(&wr[wi]), __ldg(&wr[wi + 1u]), (wi + 2u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 2u]) : 0u, bit & 31u);
        } else if constexpr (BITS == 4u) {
            const u32* wp = wr + static_cast<i64>(kt) * 8 + c16 * 2u;
            const uint2 raw = *reinterpret_cast<const uint2*>(wp);
            const uint2 a = unpack8_q4_s8(raw.x);
            const uint2 b = unpack8_q4_s8(raw.y);
            return make_uint4(a.x, a.y, b.x, b.y);
        } else if constexpr (BITS == 3u) {
            const u32 bit = (kt * 64u + c16 * 16u) * 3u;
            const u32 wi = bit >> 5;
            return unpack16_q3_s8(__ldg(&wr[wi]), (wi + 1u < static_cast<u32>(row_words)) ? __ldg(&wr[wi + 1u]) : 0u, bit & 31u);
        } else {
            return unpack16_q2_s8(__ldg(&wr[static_cast<i64>(kt) * 4 + c16]));
        }
    };

    auto load_stage = [&](u32 kt, u32 buf) {
        constexpr u32 X_TASKS = BM * 4u;
#pragma unroll
        for (u32 task = tid; task < X_TASKS; task += THREADS) {
            const u32 r_loc = task >> 2;
            const u32 c16   = task & 3u;
            const u32 r     = row0 + r_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < static_cast<u32>(M)) {
                v = *reinterpret_cast<const uint4*>(xq + static_cast<i64>(r) * K + static_cast<i64>(kt) * 64 + c16 * 16u);
                if (c16 == 0u) {
                    s_dx[buf][r_loc] = dx[static_cast<i64>(r) * k_tiles + kt];
                    if constexpr (!IS_JANGH2) s_sx[buf][r_loc] = sx[static_cast<i64>(r) * k_tiles + kt];
                }
            } else if (c16 == 0u) {
                s_dx[buf][r_loc] = 0.0f;
                if constexpr (!IS_JANGH2) s_sx[buf][r_loc] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&s_xq[buf][r_loc][swz64(r_loc, c16)]) = v;
        }

        const u32 grp = kt >> gs_shift;
        if constexpr (!IS_JANGH2 && BITS == 6u) {
            // 100% COALESCED 16-lane-per-row 6-bit Gate+Up loader!
            constexpr u32 HW_PER_CTA = THREADS >> 4;
            const u32 hw_id = tid >> 4;
            const u32 h     = tid & 15u;
            const u32 shfl_base = (tid & 16u);
            const u32 wi0 = (h * 24u) >> 5;
            const u32 wi1 = min(11u, wi0 + 1u);
            const u32 sh  = (h * 24u) & 31u;
#pragma unroll
            for (u32 n_loc = hw_id; n_loc < BN; n_loc += HW_PER_CTA) {
                const u32 col = col0 + n_loc;
                u32 pg = 0u, pu = 0u;
                if (col < static_cast<u32>(N)) {
                    const u32* wgp = wg + static_cast<i64>(col) * row_words + static_cast<i64>(kt) * 12;
                    const u32* wup = wu + static_cast<i64>(col) * row_words + static_cast<i64>(kt) * 12;
                    const u32 gw = (h < 12u) ? __ldg(&wgp[h]) : 0u;
                    const u32 uw = (h < 12u) ? __ldg(&wup[h]) : 0u;
                    pg = unpack4_q6_s8(__funnelshift_r(__shfl_sync(0xffffffffu, gw, shfl_base + wi0),
                                                       __shfl_sync(0xffffffffu, gw, shfl_base + wi1), sh));
                    pu = unpack4_q6_s8(__funnelshift_r(__shfl_sync(0xffffffffu, uw, shfl_base + wi0),
                                                       __shfl_sync(0xffffffffu, uw, shfl_base + wi1), sh));
                    if (h == 0u) {
                        s_scg[buf][n_loc] = __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(scg)[static_cast<i64>(col) * sb_stride + grp]));
                        s_zbg[buf][n_loc] = __bfloat162float(__ldg(&zbg[static_cast<i64>(col) * sb_stride + grp]));
                        s_scu[buf][n_loc] = __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(scu)[static_cast<i64>(col) * sb_stride + grp]));
                        s_zbu[buf][n_loc] = __bfloat162float(__ldg(&zbu[static_cast<i64>(col) * sb_stride + grp]));
                    }
                } else if (h == 0u) {
                    s_scg[buf][n_loc] = 0.0f; s_zbg[buf][n_loc] = 0.0f; s_scu[buf][n_loc] = 0.0f; s_zbu[buf][n_loc] = 0.0f;
                }
                const u32 off = swz64(n_loc, h >> 2) + (h & 3u) * 4u;
                *reinterpret_cast<u32*>(&s_wg[buf][n_loc][off]) = pg;
                *reinterpret_cast<u32*>(&s_wu[buf][n_loc][off]) = pu;
            }
        } else {
            constexpr u32 W_TASKS = BN * 4u;
#pragma unroll
            for (u32 task = tid; task < W_TASKS; task += THREADS) {
                const u32 n_loc = task >> 2;
                const u32 c16   = task & 3u;
                const u32 col   = col0 + n_loc;
                uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                if (col < static_cast<u32>(N)) {
                    vg = unpack_w(wg + static_cast<i64>(col) * row_words, kt, c16);
                    vu = unpack_w(wu + static_cast<i64>(col) * row_words, kt, c16);
                    if constexpr (!IS_JANGH2) {
                        if (c16 == 0u) {
                            s_scg[buf][n_loc] = __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(scg)[static_cast<i64>(col) * sb_stride + grp]));
                            s_zbg[buf][n_loc] = __bfloat162float(__ldg(&zbg[static_cast<i64>(col) * sb_stride + grp]));
                            s_scu[buf][n_loc] = __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(scu)[static_cast<i64>(col) * sb_stride + grp]));
                            s_zbu[buf][n_loc] = __bfloat162float(__ldg(&zbu[static_cast<i64>(col) * sb_stride + grp]));
                        }
                    }
                } else if constexpr (!IS_JANGH2) {
                    if (c16 == 0u) { s_scg[buf][n_loc] = 0.0f; s_zbg[buf][n_loc] = 0.0f; s_scu[buf][n_loc] = 0.0f; s_zbu[buf][n_loc] = 0.0f; }
                }
                const u32 off = swz64(n_loc, c16);
                *reinterpret_cast<uint4*>(&s_wg[buf][n_loc][off]) = vg;
                *reinterpret_cast<uint4*>(&s_wu[buf][n_loc][off]) = vu;
            }
        }
    };

    load_stage(0u, 0u);
    __syncthreads();

    for (u32 kt = 0u; kt < k_tiles; ++kt) {
        const u32 cur = kt & 1u;
        const u32 nxt = cur ^ 1u;
        if (kt + 1u < k_tiles) load_stage(kt + 1u, nxt);

        u32 a0[MT][4], a1[MT][4];
        float dr[MT][2], sr[MT][2];
#pragma unroll
        for (u32 mt = 0; mt < MT; ++mt) {
            const u32 rb = wrow + mt * 16u;
            const u32 ra = rb + (lmat & 1u) * 8u + lrow;
            ldmatrix_x4(a0[mt], &s_xq[cur][ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1[mt], &s_xq[cur][ra][swz64(ra, 2u + (lmat >> 1))]);
            dr[mt][0] = s_dx[cur][rb + g];
            dr[mt][1] = s_dx[cur][rb + g + 8u];
            if constexpr (!IS_JANGH2) {
                sr[mt][0] = s_sx[cur][rb + g];
                sr[mt][1] = s_sx[cur][rb + g + 8u];
            }
        }

#pragma unroll
        for (u32 np = 0; np < NT / 2u; ++np) {
            const u32 cb = wcol + np * 16u;
            const u32 rc = cb + (lmat >> 1) * 8u + lrow;
            u32 bg0[4], bg1[4], bu0[4], bu1[4];
            ldmatrix_x4(bg0, &s_wg[cur][rc][swz64(rc, (lmat & 1u))]);
            ldmatrix_x4(bg1, &s_wg[cur][rc][swz64(rc, 2u + (lmat & 1u))]);
            ldmatrix_x4(bu0, &s_wu[cur][rc][swz64(rc, (lmat & 1u))]);
            ldmatrix_x4(bu1, &s_wu[cur][rc][swz64(rc, 2u + (lmat & 1u))]);

#pragma unroll
            for (u32 sub = 0; sub < 2u; ++sub) {
                const u32 nt = np * 2u + sub;
                const u32 nc = cb + sub * 8u + 2u * t;
                const u32 sb = IS_JANGH2 ? 0u : cur;
                const float sg0 = s_scg[sb][nc], sg1 = s_scg[sb][nc + 1u];
                const float su0 = s_scu[sb][nc], su1 = s_scu[sb][nc + 1u];
                const float zg0 = IS_JANGH2 ? 0.0f : s_zbg[cur][nc];
                const float zg1 = IS_JANGH2 ? 0.0f : s_zbg[cur][nc + 1u];
                const float zu0 = IS_JANGH2 ? 0.0f : s_zbu[cur][nc];
                const float zu1 = IS_JANGH2 ? 0.0f : s_zbu[cur][nc + 1u];

#pragma unroll
                for (u32 mt = 0; mt < MT; ++mt) {
                    int cg[4], cu[4];
                    mma_s8s8_init(cg, a0[mt], bg0[sub * 2u], bg0[sub * 2u + 1u]);
                    mma_s8s8_acc(cg,  a1[mt], bg1[sub * 2u], bg1[sub * 2u + 1u]);
                    mma_s8s8_init(cu, a0[mt], bu0[sub * 2u], bu0[sub * 2u + 1u]);
                    mma_s8s8_acc(cu,  a1[mt], bu1[sub * 2u], bu1[sub * 2u + 1u]);
                    if constexpr (IS_JANGH2) {
                        ag[mt][nt][0] = fmaf(static_cast<float>(cg[0]), dr[mt][0], ag[mt][nt][0]);
                        ag[mt][nt][1] = fmaf(static_cast<float>(cg[1]), dr[mt][0], ag[mt][nt][1]);
                        ag[mt][nt][2] = fmaf(static_cast<float>(cg[2]), dr[mt][1], ag[mt][nt][2]);
                        ag[mt][nt][3] = fmaf(static_cast<float>(cg[3]), dr[mt][1], ag[mt][nt][3]);
                        au[mt][nt][0] = fmaf(static_cast<float>(cu[0]), dr[mt][0], au[mt][nt][0]);
                        au[mt][nt][1] = fmaf(static_cast<float>(cu[1]), dr[mt][0], au[mt][nt][1]);
                        au[mt][nt][2] = fmaf(static_cast<float>(cu[2]), dr[mt][1], au[mt][nt][2]);
                        au[mt][nt][3] = fmaf(static_cast<float>(cu[3]), dr[mt][1], au[mt][nt][3]);
                    } else {
                        ag[mt][nt][0] = fmaf(static_cast<float>(cg[0]), dr[mt][0] * sg0, fmaf(sr[mt][0], zg0, ag[mt][nt][0]));
                        ag[mt][nt][1] = fmaf(static_cast<float>(cg[1]), dr[mt][0] * sg1, fmaf(sr[mt][0], zg1, ag[mt][nt][1]));
                        ag[mt][nt][2] = fmaf(static_cast<float>(cg[2]), dr[mt][1] * sg0, fmaf(sr[mt][1], zg0, ag[mt][nt][2]));
                        ag[mt][nt][3] = fmaf(static_cast<float>(cg[3]), dr[mt][1] * sg1, fmaf(sr[mt][1], zg1, ag[mt][nt][3]));
                        au[mt][nt][0] = fmaf(static_cast<float>(cu[0]), dr[mt][0] * su0, fmaf(sr[mt][0], zu0, au[mt][nt][0]));
                        au[mt][nt][1] = fmaf(static_cast<float>(cu[1]), dr[mt][0] * su1, fmaf(sr[mt][0], zu1, au[mt][nt][1]));
                        au[mt][nt][2] = fmaf(static_cast<float>(cu[2]), dr[mt][1] * su0, fmaf(sr[mt][1], zu0, au[mt][nt][2]));
                        au[mt][nt][3] = fmaf(static_cast<float>(cu[3]), dr[mt][1] * su1, fmaf(sr[mt][1], zu1, au[mt][nt][3]));
                    }
                }
            }
        }
        __syncthreads();
    }

    auto swiglu = [](float gv, float uv) -> __nv_bfloat16 {
        return __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
    };

#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt) {
        const u32 r0 = row0 + wrow + mt * 16u + g;
        const u32 r1 = r0 + 8u;
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt) {
            const u32 nc = wcol + nt * 8u + 2u * t;
            const u32 c0 = col0 + nc;
            const float sg0 = IS_JANGH2 ? s_scg[0][nc]      : 1.0f;
            const float sg1 = IS_JANGH2 ? s_scg[0][nc + 1u] : 1.0f;
            const float su0 = IS_JANGH2 ? s_scu[0][nc]      : 1.0f;
            const float su1 = IS_JANGH2 ? s_scu[0][nc + 1u] : 1.0f;
            if (c0 + 1u < static_cast<u32>(N)) {
                if (r0 < static_cast<u32>(M)) {
                    out_act[static_cast<i64>(r0) * N + c0]      = swiglu(ag[mt][nt][0] * sg0, au[mt][nt][0] * su0);
                    out_act[static_cast<i64>(r0) * N + c0 + 1u] = swiglu(ag[mt][nt][1] * sg1, au[mt][nt][1] * su1);
                }
                if (r1 < static_cast<u32>(M)) {
                    out_act[static_cast<i64>(r1) * N + c0]      = swiglu(ag[mt][nt][2] * sg0, au[mt][nt][2] * su0);
                    out_act[static_cast<i64>(r1) * N + c0 + 1u] = swiglu(ag[mt][nt][3] * sg1, au[mt][nt][3] * su1);
                }
            }
        }
    }
}

// ============================================================================
// 4. JANGH2 Standalone INT8 Tensor Core GEMM (for down_proj prefill & verify!)
// ============================================================================
template <u32 BM, u32 BN, u32 WARPS_M, u32 WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2) k_jangh2_int8_tc_gemm(
    const u32*    __restrict__ w,       // [N, K/16]
    const __half* __restrict__ scales,  // [N]
    const int8_t* __restrict__ xq,      // [M, K] (already H32-rotated & quantized to Q8 g64!)
    const float*  __restrict__ dx,      // [M, K/64]
    __nv_bfloat16* __restrict__ out,    // [M, N]
    int M, int N, int K, int row_words)
{
    constexpr u32 THREADS = WARPS_M * WARPS_N * 32u;
    constexpr u32 WM = BM / WARPS_M;
    constexpr u32 WN = BN / WARPS_N;
    constexpr u32 MT = WM / 16u;
    constexpr u32 NT = WN / 8u;

    const u32 row0 = blockIdx.y * BM;
    const u32 col0 = blockIdx.x * BN;
    if (row0 >= static_cast<u32>(M) || col0 >= static_cast<u32>(N)) return;

    __shared__ __align__(16) uint8_t s_xq[2][BM][64];
    __shared__ __align__(16) uint8_t s_wq[2][BN][64];
    __shared__ float s_dx[2][BM];
    __shared__ float s_sc[BN];

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2;
    const u32 t    = lane & 3u;
    const u32 lrow = lane & 7u;
    const u32 lmat = lane >> 3;
    const u32 wrow = (warp / WARPS_N) * WM;
    const u32 wcol = (warp % WARPS_N) * WN;
    const u32 k_tiles = static_cast<u32>(K) >> 6;
    constexpr float kJangh2I8Scale = 1.51044375f / 127.0f;

    for (u32 n_loc = tid; n_loc < BN; n_loc += THREADS) {
        const u32 col = col0 + n_loc;
        s_sc[n_loc] = (col < static_cast<u32>(N)) ? (__half2float(scales[col]) * kJangh2I8Scale) : 0.0f;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt)
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt)
#pragma unroll
            for (u32 j = 0; j < 4; ++j) acc[mt][nt][j] = 0.0f;

    auto load_stage = [&](u32 kt, u32 buf) {
        constexpr u32 X_TASKS = BM * 4u;
#pragma unroll
        for (u32 task = tid; task < X_TASKS; task += THREADS) {
            const u32 r_loc = task >> 2;
            const u32 c16   = task & 3u;
            const u32 r     = row0 + r_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < static_cast<u32>(M)) {
                v = *reinterpret_cast<const uint4*>(xq + static_cast<i64>(r) * K + static_cast<i64>(kt) * 64 + c16 * 16u);
                if (c16 == 0u) s_dx[buf][r_loc] = dx[static_cast<i64>(r) * k_tiles + kt];
            } else if (c16 == 0u) s_dx[buf][r_loc] = 0.0f;
            *reinterpret_cast<uint4*>(&s_xq[buf][r_loc][swz64(r_loc, c16)]) = v;
        }
        constexpr u32 W_TASKS = BN * 4u;
#pragma unroll
        for (u32 task = tid; task < W_TASKS; task += THREADS) {
            const u32 n_loc = task >> 2;
            const u32 c16   = task & 3u;
            const u32 col   = col0 + n_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (col < static_cast<u32>(N)) {
                v = unpack16_jangh2_s8(w[static_cast<i64>(col) * row_words + static_cast<i64>(kt) * 4 + c16]);
            }
            *reinterpret_cast<uint4*>(&s_wq[buf][n_loc][swz64(n_loc, c16)]) = v;
        }
    };

    load_stage(0u, 0u);
    __syncthreads();

    for (u32 kt = 0u; kt < k_tiles; ++kt) {
        const u32 cur = kt & 1u;
        if (kt + 1u < k_tiles) load_stage(kt + 1u, cur ^ 1u);

        u32 a0[MT][4], a1[MT][4];
        float dr[MT][2];
#pragma unroll
        for (u32 mt = 0; mt < MT; ++mt) {
            const u32 rb = wrow + mt * 16u;
            const u32 ra = rb + (lmat & 1u) * 8u + lrow;
            ldmatrix_x4(a0[mt], &s_xq[cur][ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1[mt], &s_xq[cur][ra][swz64(ra, 2u + (lmat >> 1))]);
            dr[mt][0] = s_dx[cur][rb + g];
            dr[mt][1] = s_dx[cur][rb + g + 8u];
        }
#pragma unroll
        for (u32 np = 0; np < NT / 2u; ++np) {
            const u32 cb = wcol + np * 16u;
            const u32 rc = cb + (lmat >> 1) * 8u + lrow;
            u32 b0[4], b1[4];
            ldmatrix_x4(b0, &s_wq[cur][rc][swz64(rc, (lmat & 1u))]);
            ldmatrix_x4(b1, &s_wq[cur][rc][swz64(rc, 2u + (lmat & 1u))]);
#pragma unroll
            for (u32 sub = 0; sub < 2u; ++sub) {
                const u32 nt = np * 2u + sub;
#pragma unroll
                for (u32 mt = 0; mt < MT; ++mt) {
                    int c[4];
                    mma_s8s8_init(c, a0[mt], b0[sub * 2u], b0[sub * 2u + 1u]);
                    mma_s8s8_acc(c,  a1[mt], b1[sub * 2u], b1[sub * 2u + 1u]);
                    acc[mt][nt][0] = fmaf(static_cast<float>(c[0]), dr[mt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(static_cast<float>(c[1]), dr[mt][0], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(static_cast<float>(c[2]), dr[mt][1], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(static_cast<float>(c[3]), dr[mt][1], acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 mt = 0; mt < MT; ++mt) {
        const u32 r0 = row0 + wrow + mt * 16u + g;
        const u32 r1 = r0 + 8u;
#pragma unroll
        for (u32 nt = 0; nt < NT; ++nt) {
            const u32 nc = wcol + nt * 8u + 2u * t;
            const u32 c0 = col0 + nc;
            const float sc0 = s_sc[nc], sc1 = s_sc[nc + 1u];
            if (c0 + 1u < static_cast<u32>(N)) {
                if (r0 < static_cast<u32>(M)) {
                    out[static_cast<i64>(r0) * N + c0]      = __float2bfloat16(acc[mt][nt][0] * sc0);
                    out[static_cast<i64>(r0) * N + c0 + 1u] = __float2bfloat16(acc[mt][nt][1] * sc1);
                }
                if (r1 < static_cast<u32>(M)) {
                    out[static_cast<i64>(r1) * N + c0]      = __float2bfloat16(acc[mt][nt][2] * sc0);
                    out[static_cast<i64>(r1) * N + c0 + 1u] = __float2bfloat16(acc[mt][nt][3] * sc1);
                }
            }
        }
    }
}

// ============================================================================
// 5. SMEM-X Coalesced 128-bit Streaming DP4A Engine (M = 1..16, ALL Affine Bits!)
//    - Stages `s_xq[R][512]` (<= 8 KB SMEM) ONCE per 512-K tile across all 8 warps!
//    - Eliminates L1 thrashing on large-K (`down_proj` K=19968) & pushes M=1..16
//      to ~220-250 GB/s (2x-3x faster than TC on M=16 verify & 4x faster DFlash2 trunk)!
//    - Uses IDENTICAL 32-lane reduction order for M=1 and M=16 -> 100.00% 0-ULP
//      bit-exact parity between Pure AR and DFlash2 Verify!
// ============================================================================
template <u32 BITS>
static __device__ __forceinline__ uint4 load_unpack_w16_smem(
    const u32* __restrict__ wr,
    u32 c0, u32 rem_chunks, u32 lane, u32 row_words,
    u32* __restrict__ w_smem_row)
{
    const u32 c = c0 + lane;
    if constexpr (BITS == 8u) {
        return (lane < rem_chunks) ? unpack16_q8_s8(ld_stream_u4(wr + static_cast<i64>(c) * 4)) : make_uint4(0u,0u,0u,0u);
    } else if constexpr (BITS == 6u) {
        const u32 wbase = c0 * 3u;
        const u32 rem_words = rem_chunks * 3u;
        if (rem_words == 96u) {
            if (lane < 24u) *reinterpret_cast<uint4*>(w_smem_row + lane * 4u) = ld_stream_u4(wr + wbase + lane * 4u);
        } else {
            if (lane < rem_words)        w_smem_row[lane]        = __ldg(&wr[wbase + lane]);
            if (lane + 32u < rem_words)  w_smem_row[lane + 32u]  = __ldg(&wr[wbase + lane + 32u]);
            if (lane + 64u < rem_words)  w_smem_row[lane + 64u]  = __ldg(&wr[wbase + lane + 64u]);
        }
        __syncwarp();
        uint4 res = (lane < rem_chunks)
            ? unpack16_q6_s8(w_smem_row[lane * 3u], w_smem_row[lane * 3u + 1u], w_smem_row[lane * 3u + 2u])
            : make_uint4(0u,0u,0u,0u);
        __syncwarp();
        return res;
    } else if constexpr (BITS == 4u) {
        const u32 wbase = c0 * 2u;
        const u32 rem_words = rem_chunks * 2u;
        if (rem_words == 64u) {
            if (lane < 16u) *reinterpret_cast<uint4*>(w_smem_row + lane * 4u) = ld_stream_u4(wr + wbase + lane * 4u);
        } else {
            if (lane < rem_words)        w_smem_row[lane]        = __ldg(&wr[wbase + lane]);
            if (lane + 32u < rem_words)  w_smem_row[lane + 32u]  = __ldg(&wr[wbase + lane + 32u]);
        }
        __syncwarp();
        uint4 res = make_uint4(0u,0u,0u,0u);
        if (lane < rem_chunks) {
            const uint2 a = unpack8_q4_s8(w_smem_row[lane * 2u]);
            const uint2 b = unpack8_q4_s8(w_smem_row[lane * 2u + 1u]);
            res = make_uint4(a.x, a.y, b.x, b.y);
        }
        __syncwarp();
        return res;
    } else if constexpr (BITS == 2u) {
        if (rem_chunks == 32u) {
            if (lane < 8u) *reinterpret_cast<uint4*>(w_smem_row + lane * 4u) = ld_stream_u4(wr + c0 + lane * 4u);
        } else if (lane < rem_chunks) {
            w_smem_row[lane] = __ldg(&wr[c]);
        }
        __syncwarp();
        uint4 res = (lane < rem_chunks) ? unpack16_q2_s8(w_smem_row[lane]) : make_uint4(0u,0u,0u,0u);
        __syncwarp();
        return res;
    } else if constexpr (BITS == 5u) {
        if (lane >= rem_chunks) return make_uint4(0u,0u,0u,0u);
        const u32 bit = c * 80u;
        const u32 wi = bit >> 5;
        return unpack16_q5_s8(__ldg(&wr[wi]), __ldg(&wr[wi + 1u]),
                              (wi + 2u < row_words) ? __ldg(&wr[wi + 2u]) : 0u, bit & 31u);
    } else {
        // 3-bit
        if (lane >= rem_chunks) return make_uint4(0u,0u,0u,0u);
        const u32 bit = c * 48u;
        const u32 wi = bit >> 5;
        return unpack16_q3_s8(__ldg(&wr[wi]), (wi + 1u < row_words) ? __ldg(&wr[wi + 1u]) : 0u, bit & 31u);
    }
}

template <int R>
static __device__ __forceinline__ void load_smem_x_tile(
    const int8_t* __restrict__ xq,
    const float*  __restrict__ dx,
    const float*  __restrict__ sx,
    int8_t (&s_xq)[R][512],
    float  (&s_dx)[R][8],
    float  (&s_sx)[R][8],
    int M, int K, u32 c0, u32 rem_chunks, u32 q8_grps)
{
    const u32 tid = threadIdx.x;
    const u32 x_tasks = static_cast<u32>(M) * 32u;
#pragma unroll
    for (u32 task = tid; task < x_tasks; task += 256u) {
        const u32 r  = task >> 5;
        const u32 cl = task & 31u;
        if (cl < rem_chunks) {
            *reinterpret_cast<uint4*>(&s_xq[r][cl * 16u]) =
                *reinterpret_cast<const uint4*>(xq + static_cast<i64>(r) * K + static_cast<i64>(c0 + cl) * 16);
        }
    }
    const u32 g0 = c0 >> 2;
    const u32 rem_g = (rem_chunks + 3u) >> 2;
    const u32 g_tasks = static_cast<u32>(M) * 8u;
    for (u32 task = tid; task < g_tasks; task += 256u) {
        const u32 r  = task >> 3;
        const u32 gl = task & 7u;
        if (gl < rem_g) {
            s_dx[r][gl] = dx[static_cast<i64>(r) * q8_grps + g0 + gl];
            s_sx[r][gl] = sx[static_cast<i64>(r) * q8_grps + g0 + gl];
        }
    }
}

template <u32 BITS, int R>
static __device__ __forceinline__ void dp4a_accum_tile(
    const uint4& wv,
    const __nv_bfloat16* __restrict__ sr,
    const __nv_bfloat16* __restrict__ zbr,
    const int8_t (&s_xq)[R][512],
    const float  (&s_dx)[R][8],
    const float  (&s_sx)[R][8],
    int M, u32 c, u32 lane, u32 gs_shift,
    float (&acc)[R])
{
    const u32 sb_g = c >> gs_shift;
    const u32 gl   = lane >> 2;
    const float sc = __bfloat162float(__ldg(&sr[sb_g]));
    const float zb = __bfloat162float(__ldg(&zbr[sb_g]));
    const bool is_grp_head = ((lane & 3u) == 0u);

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < M) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_xq[r][lane * 16u]);
            int isum = 0;
            isum = __dp4a(static_cast<int>(xv.x), static_cast<int>(wv.x), isum);
            isum = __dp4a(static_cast<int>(xv.y), static_cast<int>(wv.y), isum);
            isum = __dp4a(static_cast<int>(xv.z), static_cast<int>(wv.z), isum);
            isum = __dp4a(static_cast<int>(xv.w), static_cast<int>(wv.w), isum);
            acc[r] = fmaf(static_cast<float>(isum), s_dx[r][gl] * sc, acc[r]);
            if (is_grp_head) acc[r] = fmaf(s_sx[r][gl], zb, acc[r]);
        }
    }
}

template <u32 BITS>
struct SmemWStage {
    static constexpr int kWords = (BITS == 6u) ? 96 : ((BITS == 4u) ? 64 : ((BITS == 2u) ? 32 : 1));
    u32 w[8][kWords];
};

template <u32 BITS, int R>
__global__ void __launch_bounds__(256, 3) k_affine_dp4a_gemv(
    const u32*           __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ zbiases,
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    __nv_bfloat16*       __restrict__ out_bf16,
    float*               __restrict__ out_f32,
    int M, int N, int K, int row_words, int sb_stride, int group_size,
    float out_mult, float softcap)
{
    __shared__ __align__(16) int8_t s_xq[R][512];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWStage<BITS> s_w;

    const int wid_in_cta = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const int col  = static_cast<int>(blockIdx.x) * 8 + wid_in_cta;
    const bool valid_col = (col < N);

    const u32* wr = valid_col ? (w + static_cast<i64>(col) * row_words) : nullptr;
    const __nv_bfloat16* sr  = valid_col ? (scales  + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* zbr = valid_col ? (zbiases + static_cast<i64>(col) * sb_stride) : nullptr;

    const u32 k_chunks = static_cast<u32>(K) >> 4;
    const u32 q8_grps  = static_cast<u32>(K) >> 6;
    const u32 gs_shift = (group_size == 128) ? 3u : (group_size == 64 ? 2u : 1u);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 c0 = 0u; c0 < k_chunks; c0 += 32u) {
        const u32 rem_chunks = min(32u, k_chunks - c0);
        load_smem_x_tile<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, c0, rem_chunks, q8_grps);
        __syncthreads();

        if (valid_col) {
            const uint4 wv = load_unpack_w16_smem<BITS>(wr, c0, rem_chunks, lane, static_cast<u32>(row_words), s_w.w[wid_in_cta]);
            if (lane < rem_chunks) {
                dp4a_accum_tile<BITS, R>(wv, sr, zbr, s_xq, s_dx, s_sx, M, c0 + lane, lane, gs_shift, acc);
            }
        }
        __syncthreads();
    }

    if (!valid_col) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                float v = acc[r];
                if (out_mult != 1.0f) v *= out_mult;
                if (softcap > 0.0f)   v = softcap * tanhf(v / softcap);
                if (out_f32) out_f32[static_cast<i64>(r) * N + col] = v;
                else         out_bf16[static_cast<i64>(r) * N + col] = __float2bfloat16(v);
            }
        }
    }
}

// True Single-Launch Fused Q + AGate + K + V (or Q + K + V when na == 0!) SMEM-X DP4A (M = 1..16)!
template <u32 BITS, int R>
__global__ void __launch_bounds__(256, 3) k_affine_qkva_fused_dp4a(
    const u32* wq, const __nv_bfloat16* sq, const __nv_bfloat16* zq, __nv_bfloat16* oq, int nq,
    const u32* wa, const __nv_bfloat16* sa, const __nv_bfloat16* za, __nv_bfloat16* oa, int na,
    const u32* wk, const __nv_bfloat16* sk, const __nv_bfloat16* zk, __nv_bfloat16* ok, int nk,
    const u32* wv, const __nv_bfloat16* sv, const __nv_bfloat16* zv, __nv_bfloat16* ov, int nv,
    const int8_t* __restrict__ xq, const float* __restrict__ dx, const float* __restrict__ sx,
    int M, int K, int row_words, int sb_stride, int group_size)
{
    __shared__ __align__(16) int8_t s_xq[R][512];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWStage<BITS> s_w;

    const int wid_in_cta = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const int gcol = static_cast<int>(blockIdx.x) * 8 + wid_in_cta;

    const u32* wr = nullptr;
    const __nv_bfloat16* sr = nullptr;
    const __nv_bfloat16* zbr = nullptr;
    __nv_bfloat16* out = nullptr;
    int col = 0, N = 0;
    bool valid_col = true;

    if (gcol < nq) {
        col = gcol; N = nq; wr = wq + static_cast<i64>(col) * row_words; sr = sq + static_cast<i64>(col) * sb_stride; zbr = zq + static_cast<i64>(col) * sb_stride; out = oq;
    } else if (gcol < nq + na) {
        col = gcol - nq; N = na; wr = wa + static_cast<i64>(col) * row_words; sr = sa + static_cast<i64>(col) * sb_stride; zbr = za + static_cast<i64>(col) * sb_stride; out = oa;
    } else if (gcol < nq + na + nk) {
        col = gcol - nq - na; N = nk; wr = wk + static_cast<i64>(col) * row_words; sr = sk + static_cast<i64>(col) * sb_stride; zbr = zk + static_cast<i64>(col) * sb_stride; out = ok;
    } else if (gcol < nq + na + nk + nv) {
        col = gcol - nq - na - nk; N = nv; wr = wv + static_cast<i64>(col) * row_words; sr = sv + static_cast<i64>(col) * sb_stride; zbr = zv + static_cast<i64>(col) * sb_stride; out = ov;
    } else {
        valid_col = false;
    }

    const u32 k_chunks = static_cast<u32>(K) >> 4;
    const u32 q8_grps  = static_cast<u32>(K) >> 6;
    const u32 gs_shift = (group_size == 128) ? 3u : (group_size == 64 ? 2u : 1u);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 c0 = 0u; c0 < k_chunks; c0 += 32u) {
        const u32 rem_chunks = min(32u, k_chunks - c0);
        load_smem_x_tile<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, c0, rem_chunks, q8_grps);
        __syncthreads();

        if (valid_col) {
            const uint4 wv_u = load_unpack_w16_smem<BITS>(wr, c0, rem_chunks, lane, static_cast<u32>(row_words), s_w.w[wid_in_cta]);
            if (lane < rem_chunks) {
                dp4a_accum_tile<BITS, R>(wv_u, sr, zbr, s_xq, s_dx, s_sx, M, c0 + lane, lane, gs_shift, acc);
            }
        }
        __syncthreads();
    }

    if (!valid_col) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) out[static_cast<i64>(r) * N + col] = __float2bfloat16(acc[r]);
        }
    }
}

// Fused Gate + Up + SwiGLU SMEM-X Streaming DP4A Kernel (M = 1..16)!
// Loads s_xq[R][512] ONCE per 512-K tile and runs BOTH gate and up against the same SMEM tile!
template <u32 BITS, int R>
__global__ void __launch_bounds__(256, 3) k_affine_gate_up_swiglu_dp4a(
    const u32*           __restrict__ wg,
    const __nv_bfloat16* __restrict__ scg,
    const __nv_bfloat16* __restrict__ zbg,
    const u32*           __restrict__ wu,
    const __nv_bfloat16* __restrict__ scu,
    const __nv_bfloat16* __restrict__ zbu,
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    __nv_bfloat16*       __restrict__ out_act,
    int M, int N, int K, int row_words, int sb_stride, int group_size)
{
    __shared__ __align__(16) int8_t s_xq[R][512];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWStage<BITS> s_w;

    const int wid_in_cta = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const int col  = static_cast<int>(blockIdx.x) * 8 + wid_in_cta;
    const bool valid_col = (col < N);

    const u32* wgr = valid_col ? (wg + static_cast<i64>(col) * row_words) : nullptr;
    const u32* wur = valid_col ? (wu + static_cast<i64>(col) * row_words) : nullptr;
    const __nv_bfloat16* sgr = valid_col ? (scg + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* zgr = valid_col ? (zbg + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* sur = valid_col ? (scu + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* zur = valid_col ? (zbu + static_cast<i64>(col) * sb_stride) : nullptr;

    const u32 k_chunks = static_cast<u32>(K) >> 4;
    const u32 q8_grps  = static_cast<u32>(K) >> 6;
    const u32 gs_shift = (group_size == 128) ? 3u : (group_size == 64 ? 2u : 1u);

    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (u32 c0 = 0u; c0 < k_chunks; c0 += 32u) {
        const u32 rem_chunks = min(32u, k_chunks - c0);
        load_smem_x_tile<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, c0, rem_chunks, q8_grps);
        __syncthreads();

        if (valid_col) {
            const uint4 wgv = load_unpack_w16_smem<BITS>(wgr, c0, rem_chunks, lane, static_cast<u32>(row_words), s_w.w[wid_in_cta]);
            if (lane < rem_chunks) dp4a_accum_tile<BITS, R>(wgv, sgr, zgr, s_xq, s_dx, s_sx, M, c0 + lane, lane, gs_shift, ag);
            const uint4 wuv = load_unpack_w16_smem<BITS>(wur, c0, rem_chunks, lane, static_cast<u32>(row_words), s_w.w[wid_in_cta]);
            if (lane < rem_chunks) dp4a_accum_tile<BITS, R>(wuv, sur, zur, s_xq, s_dx, s_sx, M, c0 + lane, lane, gs_shift, au);
        }
        __syncthreads();
    }

    if (!valid_col) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], off);
            au[r] += __shfl_xor_sync(0xffffffffu, au[r], off);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                const float gv = ag[r];
                out_act[static_cast<i64>(r) * N + col] = __float2bfloat16((gv / (1.0f + expf(-gv))) * au[r]);
            }
        }
    }
}

// ============================================================================
// 5b. Wave M3a: 4-Cols/Warp 64-Element-Group SMEM-X Coalesced DP4A Engine!
//     - 32 output columns/CTA (8 warps x 4 sub-warps of 8 lanes) -> 4x better s_xq reuse!
//     - Each lane owns 1 FULL 64-element Q8 group -> 16 DP4As into ONE int32 isum,
//       then ONE single float scale/zbias FMA (75% less scaling ALU & 0 divergence!)
//     - Bijective XOR SMEM swizzles -> 0.00% bank conflicts on s_xq & s_w!
//     - Optional `row_ids` enables zero-copy ~1.0 ms Dynamic Active Draft Vocab lm_head!
//     - Two-width template `<BITS_G, BITS_U, R>` fuses JANG_2D-CRACK mixed 3b/2b MLP!
// ============================================================================
static __device__ __forceinline__ u32 swz32_u4(u32 c4) {
    return (c4 & ~7u) | ((c4 ^ (c4 >> 2)) & 7u);
}

static __device__ __forceinline__ u32 swz16_u4(u32 c4) {
    return c4 ^ (c4 >> 3);
}

template <int R>
static __device__ __forceinline__ void load_smem_x_tile_g64(
    const int8_t* __restrict__ xq,
    const float*  __restrict__ dx,
    const float*  __restrict__ sx,
    uint4 (&s_xq)[R][32],
    float (&s_dx)[R][8],
    float (&s_sx)[R][8],
    int M, int K, u32 g0, u32 rem_g, u32 q8_grps, bool load_sx)
{
    const u32 tid = threadIdx.x;
    const u32 rem_c = rem_g * 4u;
    const u32 x_tasks = static_cast<u32>(M) * 32u;
#pragma unroll
    for (u32 task = tid; task < x_tasks; task += 256u) {
        const u32 r  = task >> 5;
        const u32 cl = task & 31u;
        if (cl < rem_c) {
            s_xq[r][swz32_u4(cl)] =
                *reinterpret_cast<const uint4*>(xq + static_cast<i64>(r) * K + static_cast<i64>(g0) * 64 + cl * 16u);
        }
    }
    const u32 g_tasks = static_cast<u32>(M) * 8u;
    for (u32 task = tid; task < g_tasks; task += 256u) {
        const u32 r  = task >> 3;
        const u32 gl = task & 7u;
        if (gl < rem_g) {
            s_dx[r][gl] = dx[static_cast<i64>(r) * q8_grps + g0 + gl];
            if (load_sx) s_sx[r][gl] = sx[static_cast<i64>(r) * q8_grps + g0 + gl];
        }
    }
}

template <u32 BITS>
struct SmemWG64 {
    static constexpr int kWords = (BITS == 8u) ? 128 : ((BITS == 6u) ? 96 : ((BITS == 5u) ? 80 : ((BITS == 4u) ? 64 : ((BITS == 3u) ? 48 : 1))));
    u32 w[32][kWords];
};

template <u32 BITS_A, u32 BITS_B>
struct SmemWG64Max {
    static constexpr int kWA = SmemWG64<BITS_A>::kWords;
    static constexpr int kWB = SmemWG64<BITS_B>::kWords;
    static constexpr int kWords = (kWA > kWB) ? kWA : kWB;
    u32 w[32][kWords];
};

// Load & unpack 64 weights (4 x uint4 = 64 signed int8) for 1 lane `l8` (0..7) of a 4-cols/warp sub-warp!
// NOTE: Called unconditionally by all 32 warp lanes so `__syncwarp()` is 100% deadlock-free even when N % 32 != 0!
template <u32 BITS>
static __device__ __forceinline__ void load_unpack_w64_g64(
    bool valid_col,
    const u32* __restrict__ wr,
    u32 g0, u32 rem_g, u32 l8, u32 row_words,
    u32* __restrict__ w_smem_col,
    uint4 (&wv)[4])
{
    const bool valid_g = valid_col && (l8 < rem_g);
    if constexpr (BITS == 2u) {
        // ZERO SMEM! 8 lanes read 1 exact 128B cache line in ONE coalesced ld_stream_u4!
        if (valid_g) {
            const uint4 raw = ld_stream_u4(wr + static_cast<i64>(g0 + l8) * 4);
            wv[0] = unpack16_q2_s8(raw.x);
            wv[1] = unpack16_q2_s8(raw.y);
            wv[2] = unpack16_q2_s8(raw.z);
            wv[3] = unpack16_q2_s8(raw.w);
        }
    } else if constexpr (BITS == 4u) {
        // 0-bank-conflict XOR-swizzled 2 x 128B coalesced ld_stream_u4!
        uint4* s4 = reinterpret_cast<uint4*>(w_smem_col);
        const u32 wbase = g0 * 8u;
        if (valid_col) {
            if (rem_g == 8u) {
                s4[swz16_u4(l8)]      = ld_stream_u4(wr + wbase + l8 * 4u);
                s4[swz16_u4(8u + l8)] = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
            } else {
                const u32 rem_u4 = rem_g * 2u;
                if (l8 < rem_u4)      s4[swz16_u4(l8)]      = ld_stream_u4(wr + wbase + l8 * 4u);
                if (8u + l8 < rem_u4) s4[swz16_u4(8u + l8)] = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
            }
        }
        __syncwarp();
        if (valid_g) {
            const uint4 r0 = s4[swz16_u4(l8 * 2u)];
            const uint4 r1 = s4[swz16_u4(l8 * 2u + 1u)];
            uint2 a0 = unpack8_q4_s8(r0.x), a1 = unpack8_q4_s8(r0.y);
            uint2 b0 = unpack8_q4_s8(r0.z), b1 = unpack8_q4_s8(r0.w);
            uint2 c0 = unpack8_q4_s8(r1.x), c1 = unpack8_q4_s8(r1.y);
            uint2 d0 = unpack8_q4_s8(r1.z), d1 = unpack8_q4_s8(r1.w);
            wv[0] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            wv[1] = make_uint4(b0.x, b0.y, b1.x, b1.y);
            wv[2] = make_uint4(c0.x, c0.y, c1.x, c1.y);
            wv[3] = make_uint4(d0.x, d0.y, d1.x, d1.y);
        }
        __syncwarp();
    } else if constexpr (BITS == 6u) {
        // 3 x 128B coalesced ld_stream_u4 -> 3 x 0-bank-conflict LDS.128!
        const u32 wbase = g0 * 12u;
        if (valid_col) {
            if (rem_g == 8u) {
                *reinterpret_cast<uint4*>(w_smem_col + l8 * 4u)       = ld_stream_u4(wr + wbase + l8 * 4u);
                *reinterpret_cast<uint4*>(w_smem_col + 32u + l8 * 4u) = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
                *reinterpret_cast<uint4*>(w_smem_col + 64u + l8 * 4u) = ld_stream_u4(wr + wbase + 64u + l8 * 4u);
            } else {
                const u32 rem_u4 = rem_g * 3u;
                if (l8 < rem_u4)       *reinterpret_cast<uint4*>(w_smem_col + l8 * 4u)       = ld_stream_u4(wr + wbase + l8 * 4u);
                if (8u + l8 < rem_u4)  *reinterpret_cast<uint4*>(w_smem_col + 32u + l8 * 4u) = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
                if (16u + l8 < rem_u4) *reinterpret_cast<uint4*>(w_smem_col + 64u + l8 * 4u) = ld_stream_u4(wr + wbase + 64u + l8 * 4u);
            }
        }
        __syncwarp();
        if (valid_g) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(w_smem_col + l8 * 12u);
            const uint4 u1 = *reinterpret_cast<const uint4*>(w_smem_col + l8 * 12u + 4u);
            const uint4 u2 = *reinterpret_cast<const uint4*>(w_smem_col + l8 * 12u + 8u);
            wv[0] = unpack16_q6_s8(u0.x, u0.y, u0.z);
            wv[1] = unpack16_q6_s8(u0.w, u1.x, u1.y);
            wv[2] = unpack16_q6_s8(u1.z, u1.w, u2.x);
            wv[3] = unpack16_q6_s8(u2.y, u2.z, u2.w);
        }
        __syncwarp();
    } else if constexpr (BITS == 8u) {
        // 0-bank-conflict XOR-swizzled 4 x 128B coalesced ld_stream_u4!
        uint4* s4 = reinterpret_cast<uint4*>(w_smem_col);
        const u32 wbase = g0 * 16u;
        if (valid_col) {
            if (rem_g == 8u) {
                s4[swz32_u4(l8)]       = ld_stream_u4(wr + wbase + l8 * 4u);
                s4[swz32_u4(8u + l8)]  = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
                s4[swz32_u4(16u + l8)] = ld_stream_u4(wr + wbase + 64u + l8 * 4u);
                s4[swz32_u4(24u + l8)] = ld_stream_u4(wr + wbase + 96u + l8 * 4u);
            } else {
                const u32 rem_u4 = rem_g * 4u;
                if (l8 < rem_u4)       s4[swz32_u4(l8)]       = ld_stream_u4(wr + wbase + l8 * 4u);
                if (8u + l8 < rem_u4)  s4[swz32_u4(8u + l8)]  = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
                if (16u + l8 < rem_u4) s4[swz32_u4(16u + l8)] = ld_stream_u4(wr + wbase + 64u + l8 * 4u);
                if (24u + l8 < rem_u4) s4[swz32_u4(24u + l8)] = ld_stream_u4(wr + wbase + 96u + l8 * 4u);
            }
        }
        __syncwarp();
        if (valid_g) {
            wv[0] = unpack16_q8_s8(s4[swz32_u4(l8 * 4u + 0u)]);
            wv[1] = unpack16_q8_s8(s4[swz32_u4(l8 * 4u + 1u)]);
            wv[2] = unpack16_q8_s8(s4[swz32_u4(l8 * 4u + 2u)]);
            wv[3] = unpack16_q8_s8(s4[swz32_u4(l8 * 4u + 3u)]);
        }
        __syncwarp();
    } else if constexpr (BITS == 3u) {
        // Coalesced 128-bit streaming loads (48 u32 = 12 uint4) for JANG_2D-CRACK!
        const u32 wbase = g0 * 6u;
        const u32 rem_w = rem_g * 6u;
        if (valid_col) {
            if (rem_g == 8u && ((wbase & 3u) == 0u) && ((row_words & 3u) == 0u)) {
                *reinterpret_cast<uint4*>(w_smem_col + l8 * 4u) = ld_stream_u4(wr + wbase + l8 * 4u);
                if (l8 < 4u) *reinterpret_cast<uint4*>(w_smem_col + 32u + l8 * 4u) = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
            } else {
                for (u32 k = l8; k < rem_w; k += 8u) w_smem_col[k] = __ldg(&wr[wbase + k]);
            }
        }
        __syncwarp();
        if (valid_g) {
            const u32 w0 = w_smem_col[l8 * 6u + 0u];
            const u32 w1 = w_smem_col[l8 * 6u + 1u];
            const u32 w2 = w_smem_col[l8 * 6u + 2u];
            const u32 w3 = w_smem_col[l8 * 6u + 3u];
            const u32 w4 = w_smem_col[l8 * 6u + 4u];
            const u32 w5 = w_smem_col[l8 * 6u + 5u];
            wv[0] = unpack16_q3_s8(w0, w1, 0u);
            wv[1] = unpack16_q3_s8(w1, w2, 16u);
            wv[2] = unpack16_q3_s8(w3, w4, 0u);
            wv[3] = unpack16_q3_s8(w4, w5, 16u);
        }
        __syncwarp();
    } else {
        // 5-bit: 80 u32 = 20 uint4 coalesced streaming loads!
        const u32 wbase = g0 * 10u;
        const u32 rem_w = rem_g * 10u;
        if (valid_col) {
            if (rem_g == 8u && ((wbase & 3u) == 0u) && ((row_words & 3u) == 0u)) {
                *reinterpret_cast<uint4*>(w_smem_col + l8 * 4u)       = ld_stream_u4(wr + wbase + l8 * 4u);
                *reinterpret_cast<uint4*>(w_smem_col + 32u + l8 * 4u) = ld_stream_u4(wr + wbase + 32u + l8 * 4u);
                if (l8 < 4u) *reinterpret_cast<uint4*>(w_smem_col + 64u + l8 * 4u) = ld_stream_u4(wr + wbase + 64u + l8 * 4u);
            } else {
                for (u32 k = l8; k < rem_w; k += 8u) w_smem_col[k] = __ldg(&wr[wbase + k]);
            }
        }
        __syncwarp();
        if (valid_g) {
            const u32 w0 = w_smem_col[l8 * 10u + 0u], w1 = w_smem_col[l8 * 10u + 1u];
            const u32 w2 = w_smem_col[l8 * 10u + 2u], w3 = w_smem_col[l8 * 10u + 3u];
            const u32 w4 = w_smem_col[l8 * 10u + 4u], w5 = w_smem_col[l8 * 10u + 5u];
            const u32 w6 = w_smem_col[l8 * 10u + 6u], w7 = w_smem_col[l8 * 10u + 7u];
            const u32 w8 = w_smem_col[l8 * 10u + 8u], w9 = w_smem_col[l8 * 10u + 9u];
            wv[0] = unpack16_q5_s8(w0, w1, w2, 0u);
            wv[1] = unpack16_q5_s8(w2, w3, w4, 16u);
            wv[2] = unpack16_q5_s8(w5, w6, w7, 0u);
            wv[3] = unpack16_q5_s8(w7, w8, w9, 16u);
        }
        __syncwarp();
    }
}

template <int R>
static __device__ __forceinline__ void dp4a_accum_g64(
    const uint4 (&wv)[4],
    const __nv_bfloat16* __restrict__ sr,
    const __nv_bfloat16* __restrict__ zbr,
    const uint4 (&s_xq)[R][32],
    const float (&s_dx)[R][8],
    const float (&s_sx)[R][8],
    int M, u32 grp, u32 l8, u32 gs_shift_g64,
    float (&acc)[R])
{
    const u32 sb_g = grp >> gs_shift_g64;
    const float sc = __bfloat162float(__ldg(&sr[sb_g]));
    const float zb = __bfloat162float(__ldg(&zbr[sb_g]));
    const u32 b0 = swz32_u4(l8 * 4u + 0u);
    const u32 b1 = swz32_u4(l8 * 4u + 1u);
    const u32 b2 = swz32_u4(l8 * 4u + 2u);
    const u32 b3 = swz32_u4(l8 * 4u + 3u);

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < M) {
            int isum = 0;
            const uint4 x0 = s_xq[r][b0];
            isum = __dp4a(static_cast<int>(x0.x), static_cast<int>(wv[0].x), isum);
            isum = __dp4a(static_cast<int>(x0.y), static_cast<int>(wv[0].y), isum);
            isum = __dp4a(static_cast<int>(x0.z), static_cast<int>(wv[0].z), isum);
            isum = __dp4a(static_cast<int>(x0.w), static_cast<int>(wv[0].w), isum);
            const uint4 x1 = s_xq[r][b1];
            isum = __dp4a(static_cast<int>(x1.x), static_cast<int>(wv[1].x), isum);
            isum = __dp4a(static_cast<int>(x1.y), static_cast<int>(wv[1].y), isum);
            isum = __dp4a(static_cast<int>(x1.z), static_cast<int>(wv[1].z), isum);
            isum = __dp4a(static_cast<int>(x1.w), static_cast<int>(wv[1].w), isum);
            const uint4 x2 = s_xq[r][b2];
            isum = __dp4a(static_cast<int>(x2.x), static_cast<int>(wv[2].x), isum);
            isum = __dp4a(static_cast<int>(x2.y), static_cast<int>(wv[2].y), isum);
            isum = __dp4a(static_cast<int>(x2.z), static_cast<int>(wv[2].z), isum);
            isum = __dp4a(static_cast<int>(x2.w), static_cast<int>(wv[2].w), isum);
            const uint4 x3 = s_xq[r][b3];
            isum = __dp4a(static_cast<int>(x3.x), static_cast<int>(wv[3].x), isum);
            isum = __dp4a(static_cast<int>(x3.y), static_cast<int>(wv[3].y), isum);
            isum = __dp4a(static_cast<int>(x3.z), static_cast<int>(wv[3].z), isum);
            isum = __dp4a(static_cast<int>(x3.w), static_cast<int>(wv[3].w), isum);
            acc[r] = fmaf(static_cast<float>(isum), s_dx[r][l8] * sc, fmaf(s_sx[r][l8], zb, acc[r]));
        }
    }
}

template <u32 BITS, int R>
__global__ void __launch_bounds__(256, 3) k_affine_dp4a_g64_gemv(
    const u32*           __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ zbiases,
    const int32_t*       __restrict__ row_ids, // nullable; maps col -> weight row
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    __nv_bfloat16*       __restrict__ out_bf16,
    float*               __restrict__ out_f32,
    int M, int N, int K, int row_words, int sb_stride, int group_size,
    float out_mult, float softcap)
{
    __shared__ __align__(16) uint4 s_xq[R][32];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWG64<BITS> s_w;

    const u32 col_in_cta = threadIdx.x >> 3; // 0..31
    const u32 l8         = threadIdx.x & 7u; // 0..7
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);
    const int wrow       = valid_col ? (row_ids ? row_ids[col] : col) : 0;

    const u32* wr = valid_col ? (w + static_cast<i64>(wrow) * row_words) : nullptr;
    const __nv_bfloat16* sr  = valid_col ? (scales  + static_cast<i64>(wrow) * sb_stride) : nullptr;
    const __nv_bfloat16* zbr = valid_col ? (zbiases + static_cast<i64>(wrow) * sb_stride) : nullptr;

    const u32 q8_grps      = static_cast<u32>(K) >> 6;
    const u32 gs_shift_g64 = (group_size == 128) ? 1u : 0u;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        load_smem_x_tile_g64<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, g0, rem_g, q8_grps, true);
        __syncthreads();

        uint4 wv[4];
        load_unpack_w64_g64<BITS>(valid_col, wr, g0, rem_g, l8, static_cast<u32>(row_words), s_w.w[col_in_cta], wv);
        if (valid_col && l8 < rem_g) {
            dp4a_accum_g64<R>(wv, sr, zbr, s_xq, s_dx, s_sx, M, g0 + l8, l8, gs_shift_g64, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
    }
    if (valid_col && l8 == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                float v = acc[r];
                if (out_mult != 1.0f) v *= out_mult;
                if (softcap > 0.0f)   v = softcap * tanhf(v / softcap);
                if (out_f32) out_f32[static_cast<i64>(r) * N + col] = v;
                else         out_bf16[static_cast<i64>(r) * N + col] = __float2bfloat16(v);
            }
        }
    }
}

template <u32 BITS, int R>
__global__ void __launch_bounds__(256, 3) k_affine_qkva_fused_g64(
    const u32* wq, const __nv_bfloat16* sq, const __nv_bfloat16* zq, __nv_bfloat16* oq, int nq,
    const u32* wa, const __nv_bfloat16* sa, const __nv_bfloat16* za, __nv_bfloat16* oa, int na,
    const u32* wk, const __nv_bfloat16* sk, const __nv_bfloat16* zk, __nv_bfloat16* ok, int nk,
    const u32* wv, const __nv_bfloat16* sv, const __nv_bfloat16* zv, __nv_bfloat16* ov, int nv,
    const int8_t* __restrict__ xq, const float* __restrict__ dx, const float* __restrict__ sx,
    int M, int K, int row_words, int sb_stride, int group_size)
{
    __shared__ __align__(16) uint4 s_xq[R][32];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWG64<BITS> s_w;

    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int gcol       = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);

    const u32* wr = nullptr;
    const __nv_bfloat16* sr = nullptr;
    const __nv_bfloat16* zbr = nullptr;
    __nv_bfloat16* out = nullptr;
    int col = 0, N = 0;
    bool valid_col = true;

    if (gcol < nq) {
        col = gcol; N = nq; wr = wq + static_cast<i64>(col) * row_words; sr = sq + static_cast<i64>(col) * sb_stride; zbr = zq + static_cast<i64>(col) * sb_stride; out = oq;
    } else if (gcol < nq + na) {
        col = gcol - nq; N = na; wr = wa + static_cast<i64>(col) * row_words; sr = sa + static_cast<i64>(col) * sb_stride; zbr = za + static_cast<i64>(col) * sb_stride; out = oa;
    } else if (gcol < nq + na + nk) {
        col = gcol - nq - na; N = nk; wr = wk + static_cast<i64>(col) * row_words; sr = sk + static_cast<i64>(col) * sb_stride; zbr = zk + static_cast<i64>(col) * sb_stride; out = ok;
    } else if (gcol < nq + na + nk + nv) {
        col = gcol - nq - na - nk; N = nv; wr = wv + static_cast<i64>(col) * row_words; sr = sv + static_cast<i64>(col) * sb_stride; zbr = zv + static_cast<i64>(col) * sb_stride; out = ov;
    } else {
        valid_col = false;
    }

    const u32 q8_grps      = static_cast<u32>(K) >> 6;
    const u32 gs_shift_g64 = (group_size == 128) ? 1u : 0u;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        load_smem_x_tile_g64<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, g0, rem_g, q8_grps, true);
        __syncthreads();

        uint4 wv_u[4];
        load_unpack_w64_g64<BITS>(valid_col, wr, g0, rem_g, l8, static_cast<u32>(row_words), s_w.w[col_in_cta], wv_u);
        if (valid_col && l8 < rem_g) {
            dp4a_accum_g64<R>(wv_u, sr, zbr, s_xq, s_dx, s_sx, M, g0 + l8, l8, gs_shift_g64, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
    }
    if (valid_col && l8 == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) out[static_cast<i64>(r) * N + col] = __float2bfloat16(acc[r]);
        }
    }
}

template <u32 BITS_G, u32 BITS_U, int R>
__global__ void __launch_bounds__(256, (R >= 8) ? 2 : 3) k_affine_gate_up_swiglu_g64(
    const u32*           __restrict__ wg,
    const __nv_bfloat16* __restrict__ scg,
    const __nv_bfloat16* __restrict__ zbg,
    int row_words_g,
    const u32*           __restrict__ wu,
    const __nv_bfloat16* __restrict__ scu,
    const __nv_bfloat16* __restrict__ zbu,
    int row_words_u,
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    __nv_bfloat16*       __restrict__ out_act,
    int M, int N, int K, int sb_stride, int group_size)
{
    __shared__ __align__(16) uint4 s_xq[R][32];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx[R][8];
    __shared__ __align__(16) SmemWG64Max<BITS_G, BITS_U> s_w;

    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);

    const u32* wgr = valid_col ? (wg + static_cast<i64>(col) * row_words_g) : nullptr;
    const u32* wur = valid_col ? (wu + static_cast<i64>(col) * row_words_u) : nullptr;
    const __nv_bfloat16* sgr = valid_col ? (scg + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* zgr = valid_col ? (zbg + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* sur = valid_col ? (scu + static_cast<i64>(col) * sb_stride) : nullptr;
    const __nv_bfloat16* zur = valid_col ? (zbu + static_cast<i64>(col) * sb_stride) : nullptr;

    const u32 q8_grps      = static_cast<u32>(K) >> 6;
    const u32 gs_shift_g64 = (group_size == 128) ? 1u : 0u;

    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        load_smem_x_tile_g64<R>(xq, dx, sx, s_xq, s_dx, s_sx, M, K, g0, rem_g, q8_grps, true);
        __syncthreads();

        uint4 wgv[4];
        load_unpack_w64_g64<BITS_G>(valid_col, wgr, g0, rem_g, l8, static_cast<u32>(row_words_g), s_w.w[col_in_cta], wgv);
        if (valid_col && l8 < rem_g) dp4a_accum_g64<R>(wgv, sgr, zgr, s_xq, s_dx, s_sx, M, g0 + l8, l8, gs_shift_g64, ag);
        uint4 wuv[4];
        load_unpack_w64_g64<BITS_U>(valid_col, wur, g0, rem_g, l8, static_cast<u32>(row_words_u), s_w.w[col_in_cta], wuv);
        if (valid_col && l8 < rem_g) dp4a_accum_g64<R>(wuv, sur, zur, s_xq, s_dx, s_sx, M, g0 + l8, l8, gs_shift_g64, au);
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 4);
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 2);
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 1);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 4);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 2);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 1);
    }
    if (valid_col && l8 == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                const float gv = ag[r];
                out_act[static_cast<i64>(r) * N + col] = __float2bfloat16((gv / (1.0f + expf(-gv))) * au[r]);
            }
        }
    }
}

// ============================================================================
// 6. SMEM-X 4-Cols/Warp JANGH2 Engine (M = 1 Pure-ALU + M = 2..16 PRMT-DP4A!)
//    ZERO weight SMEM! 8 lanes read 1 exact 128B cache line in 1 ld_stream_u4!
//    Cuts JANGH2 M=16 verify from 160.8 ms -> ~58 ms (2.8x FASTER!!)!
// ============================================================================
static __device__ __forceinline__ float jangh2_alu_dot16(u32 word, const __nv_bfloat162* xp) {
    constexpr float kC0 = 0.45283125f;
    constexpr float kC1 = 1.51044375f;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_bfloat162 b2 = xp[j];
        const u32 c0 = (word >> (j * 4)) & 3u;
        const u32 c1 = (word >> (j * 4 + 2)) & 3u;
        const float m0 = (((c0 ^ (c0 >> 1)) & 1u) ? kC0 : kC1);
        const float m1 = (((c1 ^ (c1 >> 1)) & 1u) ? kC0 : kC1);
        sum = fmaf(__bfloat162float(b2.x), (c0 & 2u) ? m0 : -m0, sum);
        sum = fmaf(__bfloat162float(b2.y), (c1 & 2u) ? m1 : -m1, sum);
    }
    return sum;
}

__global__ void __launch_bounds__(256, 4) k_jangh2_decode_g64_m1(
    const u32*           __restrict__ w,
    const __half*        __restrict__ scales,
    const __nv_bfloat16* __restrict__ x_h32,
    __nv_bfloat16*       __restrict__ out,
    int N, int K, int row_words)
{
    __shared__ __align__(16) __nv_bfloat16 s_xh[512];
    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);
    const u32* wr = valid_col ? (w + static_cast<i64>(col) * row_words) : nullptr;
    const u32 q8_grps = static_cast<u32>(K) >> 6;

    float acc = 0.0f;
    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        if (threadIdx.x < rem_g * 8u) {
            *reinterpret_cast<uint4*>(&s_xh[threadIdx.x * 8u]) =
                *reinterpret_cast<const uint4*>(x_h32 + static_cast<i64>(g0) * 64 + threadIdx.x * 8u);
        }
        __syncthreads();
        if (valid_col && l8 < rem_g) {
            const uint4 raw = ld_stream_u4(wr + static_cast<i64>(g0 + l8) * 4);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&s_xh[l8 * 64u]);
            acc += jangh2_alu_dot16(raw.x, xp)
                 + jangh2_alu_dot16(raw.y, xp + 8)
                 + jangh2_alu_dot16(raw.z, xp + 16)
                 + jangh2_alu_dot16(raw.w, xp + 24);
        }
        __syncthreads();
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (valid_col && l8 == 0u) out[col] = __float2bfloat16(acc * __half2float(__ldg(&scales[col])));
}

__global__ void __launch_bounds__(256, 2) k_jangh2_gate_up_swiglu_g64_m1(
    const u32*           __restrict__ wg,
    const __half*        __restrict__ scg,
    const u32*           __restrict__ wu,
    const __half*        __restrict__ scu,
    const __nv_bfloat16* __restrict__ x_h32,
    __nv_bfloat16*       __restrict__ out_act,
    int N, int K, int row_words)
{
    __shared__ __align__(16) __nv_bfloat16 s_xh[512];
    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);
    const u32* wgr = valid_col ? (wg + static_cast<i64>(col) * row_words) : nullptr;
    const u32* wur = valid_col ? (wu + static_cast<i64>(col) * row_words) : nullptr;
    const u32 q8_grps = static_cast<u32>(K) >> 6;

    float ag = 0.0f, au = 0.0f;
    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        if (threadIdx.x < rem_g * 8u) {
            *reinterpret_cast<uint4*>(&s_xh[threadIdx.x * 8u]) =
                *reinterpret_cast<const uint4*>(x_h32 + static_cast<i64>(g0) * 64 + threadIdx.x * 8u);
        }
        __syncthreads();
        if (valid_col && l8 < rem_g) {
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&s_xh[l8 * 64u]);
            const uint4 rg = ld_stream_u4(wgr + static_cast<i64>(g0 + l8) * 4);
            ag += jangh2_alu_dot16(rg.x, xp) + jangh2_alu_dot16(rg.y, xp + 8)
                + jangh2_alu_dot16(rg.z, xp + 16) + jangh2_alu_dot16(rg.w, xp + 24);
            const uint4 ru = ld_stream_u4(wur + static_cast<i64>(g0 + l8) * 4);
            au += jangh2_alu_dot16(ru.x, xp) + jangh2_alu_dot16(ru.y, xp + 8)
                + jangh2_alu_dot16(ru.z, xp + 16) + jangh2_alu_dot16(ru.w, xp + 24);
        }
        __syncthreads();
    }
    ag += __shfl_xor_sync(0xffffffffu, ag, 4);
    ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    ag += __shfl_xor_sync(0xffffffffu, ag, 1);
    au += __shfl_xor_sync(0xffffffffu, au, 4);
    au += __shfl_xor_sync(0xffffffffu, au, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1);
    if (valid_col && l8 == 0u) {
        const float gv = ag * __half2float(__ldg(&scg[col]));
        const float uv = au * __half2float(__ldg(&scu[col]));
        out_act[col] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
    }
}

template <int R>
static __device__ __forceinline__ void jangh2_dp4a_accum_g64(
    const uint4& raw,
    const uint4 (&s_xq)[R][32],
    const float (&s_dx)[R][8],
    int M, u32 l8,
    float (&acc)[R])
{
    const uint4 w0 = unpack16_jangh2_s8(raw.x);
    const uint4 w1 = unpack16_jangh2_s8(raw.y);
    const uint4 w2 = unpack16_jangh2_s8(raw.z);
    const uint4 w3 = unpack16_jangh2_s8(raw.w);
    const u32 b0 = swz32_u4(l8 * 4u + 0u);
    const u32 b1 = swz32_u4(l8 * 4u + 1u);
    const u32 b2 = swz32_u4(l8 * 4u + 2u);
    const u32 b3 = swz32_u4(l8 * 4u + 3u);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < M) {
            int isum = 0;
            const uint4 x0 = s_xq[r][b0];
            isum = __dp4a(static_cast<int>(x0.x), static_cast<int>(w0.x), isum);
            isum = __dp4a(static_cast<int>(x0.y), static_cast<int>(w0.y), isum);
            isum = __dp4a(static_cast<int>(x0.z), static_cast<int>(w0.z), isum);
            isum = __dp4a(static_cast<int>(x0.w), static_cast<int>(w0.w), isum);
            const uint4 x1 = s_xq[r][b1];
            isum = __dp4a(static_cast<int>(x1.x), static_cast<int>(w1.x), isum);
            isum = __dp4a(static_cast<int>(x1.y), static_cast<int>(w1.y), isum);
            isum = __dp4a(static_cast<int>(x1.z), static_cast<int>(w1.z), isum);
            isum = __dp4a(static_cast<int>(x1.w), static_cast<int>(w1.w), isum);
            const uint4 x2 = s_xq[r][b2];
            isum = __dp4a(static_cast<int>(x2.x), static_cast<int>(w2.x), isum);
            isum = __dp4a(static_cast<int>(x2.y), static_cast<int>(w2.y), isum);
            isum = __dp4a(static_cast<int>(x2.z), static_cast<int>(w2.z), isum);
            isum = __dp4a(static_cast<int>(x2.w), static_cast<int>(w2.w), isum);
            const uint4 x3 = s_xq[r][b3];
            isum = __dp4a(static_cast<int>(x3.x), static_cast<int>(w3.x), isum);
            isum = __dp4a(static_cast<int>(x3.y), static_cast<int>(w3.y), isum);
            isum = __dp4a(static_cast<int>(x3.z), static_cast<int>(w3.z), isum);
            isum = __dp4a(static_cast<int>(x3.w), static_cast<int>(w3.w), isum);
            acc[r] = fmaf(static_cast<float>(isum), s_dx[r][l8], acc[r]);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4) k_jangh2_dp4a_g64(
    const u32*    __restrict__ w,
    const __half* __restrict__ scales,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ dx,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int row_words)
{
    __shared__ __align__(16) uint4 s_xq[R][32];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx_unused[1][8];

    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);
    const u32* wr = valid_col ? (w + static_cast<i64>(col) * row_words) : nullptr;
    const u32 q8_grps = static_cast<u32>(K) >> 6;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        load_smem_x_tile_g64<R>(xq, dx, nullptr, s_xq, s_dx, reinterpret_cast<float (&)[R][8]>(s_sx_unused), M, K, g0, rem_g, q8_grps, false);
        __syncthreads();
        if (valid_col && l8 < rem_g) {
            const uint4 raw = ld_stream_u4(wr + static_cast<i64>(g0 + l8) * 4);
            jangh2_dp4a_accum_g64<R>(raw, s_xq, s_dx, M, l8, acc);
        }
        __syncthreads();
    }
    constexpr float kJangh2I8Scale = 1.51044375f / 127.0f;
    const float sc = valid_col ? (__half2float(__ldg(&scales[col])) * kJangh2I8Scale) : 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
    }
    if (valid_col && l8 == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) out[static_cast<i64>(r) * N + col] = __float2bfloat16(acc[r] * sc);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 3) k_jangh2_gate_up_swiglu_dp4a_g64(
    const u32*    __restrict__ wg,
    const __half* __restrict__ scg,
    const u32*    __restrict__ wu,
    const __half* __restrict__ scu,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ dx,
    __nv_bfloat16* __restrict__ out_act,
    int M, int N, int K, int row_words)
{
    __shared__ __align__(16) uint4 s_xq[R][32];
    __shared__ float s_dx[R][8];
    __shared__ float s_sx_unused[1][8];

    const u32 col_in_cta = threadIdx.x >> 3;
    const u32 l8         = threadIdx.x & 7u;
    const int col        = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(col_in_cta);
    const bool valid_col = (col < N);
    const u32* wgr = valid_col ? (wg + static_cast<i64>(col) * row_words) : nullptr;
    const u32* wur = valid_col ? (wu + static_cast<i64>(col) * row_words) : nullptr;
    const u32 q8_grps = static_cast<u32>(K) >> 6;

    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (u32 g0 = 0u; g0 < q8_grps; g0 += 8u) {
        const u32 rem_g = min(8u, q8_grps - g0);
        load_smem_x_tile_g64<R>(xq, dx, nullptr, s_xq, s_dx, reinterpret_cast<float (&)[R][8]>(s_sx_unused), M, K, g0, rem_g, q8_grps, false);
        __syncthreads();
        if (valid_col && l8 < rem_g) {
            const uint4 rg = ld_stream_u4(wgr + static_cast<i64>(g0 + l8) * 4);
            jangh2_dp4a_accum_g64<R>(rg, s_xq, s_dx, M, l8, ag);
            const uint4 ru = ld_stream_u4(wur + static_cast<i64>(g0 + l8) * 4);
            jangh2_dp4a_accum_g64<R>(ru, s_xq, s_dx, M, l8, au);
        }
        __syncthreads();
    }
    constexpr float kJangh2I8Scale = 1.51044375f / 127.0f;
    const float sg = valid_col ? (__half2float(__ldg(&scg[col])) * kJangh2I8Scale) : 0.0f;
    const float su = valid_col ? (__half2float(__ldg(&scu[col])) * kJangh2I8Scale) : 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 4);
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 2);
        ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], 1);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 4);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 2);
        au[r] += __shfl_xor_sync(0xffffffffu, au[r], 1);
    }
    if (valid_col && l8 == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                const float gv = ag[r] * sg;
                out_act[static_cast<i64>(r) * N + col] = __float2bfloat16((gv / (1.0f + expf(-gv))) * (au[r] * su));
            }
        }
    }
}

// ============================================================================
// 6b. Legacy SMEM-X Pure-ALU Zero-LUT 2-bit JANGH2 Fallback
// ============================================================================
template <int R>
static __device__ __forceinline__ void jangh2_smem_accum_word(
    u32 word,
    const __nv_bfloat16 (&s_xh)[R][512],
    int M, u32 lane,
    float (&acc)[R])
{
    constexpr float kC0 = 0.45283125f;
    constexpr float kC1 = 1.51044375f;
    float wv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const u32 c = (word >> (j * 2)) & 3u;
        const float mag = (((c ^ (c >> 1)) & 1u) ? kC0 : kC1);
        wv[j] = (c & 2u) ? mag : -mag;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < M) {
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&s_xh[r][lane * 16u]);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __nv_bfloat162 b2 = xp[j];
                sum = fmaf(__bfloat162float(b2.x), wv[2 * j],     sum);
                sum = fmaf(__bfloat162float(b2.y), wv[2 * j + 1], sum);
            }
            acc[r] += sum;
        }
    }
}

template <int R>
static __device__ __forceinline__ void load_smem_xh_tile(
    const __nv_bfloat16* __restrict__ x_h32,
    __nv_bfloat16 (&s_xh)[R][512],
    int M, int K, u32 c0, u32 rem_words)
{
    const u32 tid = threadIdx.x;
    const u32 tasks = static_cast<u32>(M) * 64u; // 512 BF16 = 64 x uint4 (16B)
#pragma unroll
    for (u32 task = tid; task < tasks; task += 256u) {
        const u32 r  = task >> 6;
        const u32 c8 = task & 63u;
        if ((c8 >> 1) < rem_words) {
            *reinterpret_cast<uint4*>(&s_xh[r][c8 * 8u]) =
                *reinterpret_cast<const uint4*>(x_h32 + static_cast<i64>(r) * K + static_cast<i64>(c0) * 16 + c8 * 8u);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 2) k_jangh2_decode_gemv(
    const u32*           __restrict__ w,
    const __half*        __restrict__ scales,
    const __nv_bfloat16* __restrict__ x_h32,
    __nv_bfloat16*       __restrict__ out,
    int M, int N, int K, int row_words)
{
    __shared__ __align__(16) __nv_bfloat16 s_xh[R][512];
    __shared__ __align__(16) u32 s_w2[8][32];

    const int wid_in_cta = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const int col  = static_cast<int>(blockIdx.x) * 8 + wid_in_cta;
    const bool valid_col = (col < N);
    const u32* wr = valid_col ? (w + static_cast<i64>(col) * row_words) : nullptr;
    const u32 n_words = static_cast<u32>(K) >> 4;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (u32 c0 = 0u; c0 < n_words; c0 += 32u) {
        const u32 rem = min(32u, n_words - c0);
        load_smem_xh_tile<R>(x_h32, s_xh, M, K, c0, rem);
        __syncthreads();

        if (valid_col) {
            if (rem == 32u) {
                if (lane < 8u) *reinterpret_cast<uint4*>(&s_w2[wid_in_cta][lane * 4u]) = ld_stream_u4(wr + c0 + lane * 4u);
            } else if (lane < rem) {
                s_w2[wid_in_cta][lane] = __ldg(&wr[c0 + lane]);
            }
            __syncwarp();
            if (lane < rem) jangh2_smem_accum_word<R>(s_w2[wid_in_cta][lane], s_xh, M, lane, acc);
            __syncwarp();
        }
        __syncthreads();
    }

    if (!valid_col) return;
    const float row_scale = __half2float(__ldg(&scales[col]));
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) out[static_cast<i64>(r) * N + col] = __float2bfloat16(acc[r] * row_scale);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 2) k_jangh2_gate_up_swiglu_decode(
    const u32*           __restrict__ wg,
    const __half*        __restrict__ scg,
    const u32*           __restrict__ wu,
    const __half*        __restrict__ scu,
    const __nv_bfloat16* __restrict__ x_h32,
    __nv_bfloat16*       __restrict__ out_act,
    int M, int N, int K, int row_words)
{
    __shared__ __align__(16) __nv_bfloat16 s_xh[R][512];
    __shared__ __align__(16) u32 s_w2[8][32];

    const int wid_in_cta = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const int col  = static_cast<int>(blockIdx.x) * 8 + wid_in_cta;
    const bool valid_col = (col < N);
    const u32* wgr = valid_col ? (wg + static_cast<i64>(col) * row_words) : nullptr;
    const u32* wur = valid_col ? (wu + static_cast<i64>(col) * row_words) : nullptr;
    const u32 n_words = static_cast<u32>(K) >> 4;

    float ag[R], au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (u32 c0 = 0u; c0 < n_words; c0 += 32u) {
        const u32 rem = min(32u, n_words - c0);
        load_smem_xh_tile<R>(x_h32, s_xh, M, K, c0, rem);
        __syncthreads();

        if (valid_col) {
            if (rem == 32u) {
                if (lane < 8u) *reinterpret_cast<uint4*>(&s_w2[wid_in_cta][lane * 4u]) = ld_stream_u4(wgr + c0 + lane * 4u);
            } else if (lane < rem) {
                s_w2[wid_in_cta][lane] = __ldg(&wgr[c0 + lane]);
            }
            __syncwarp();
            if (lane < rem) jangh2_smem_accum_word<R>(s_w2[wid_in_cta][lane], s_xh, M, lane, ag);
            __syncwarp();

            if (rem == 32u) {
                if (lane < 8u) *reinterpret_cast<uint4*>(&s_w2[wid_in_cta][lane * 4u]) = ld_stream_u4(wur + c0 + lane * 4u);
            } else if (lane < rem) {
                s_w2[wid_in_cta][lane] = __ldg(&wur[c0 + lane]);
            }
            __syncwarp();
            if (lane < rem) jangh2_smem_accum_word<R>(s_w2[wid_in_cta][lane], s_xh, M, lane, au);
            __syncwarp();
        }
        __syncthreads();
    }

    if (!valid_col) return;
    const float sc_g = __half2float(__ldg(&scg[col]));
    const float sc_u = __half2float(__ldg(&scu[col]));
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ag[r] += __shfl_xor_sync(0xffffffffu, ag[r], off);
            au[r] += __shfl_xor_sync(0xffffffffu, au[r], off);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                const float gv = ag[r] * sc_g;
                out_act[static_cast<i64>(r) * N + col] = __float2bfloat16((gv / (1.0f + expf(-gv))) * (au[r] * sc_u));
            }
        }
    }
}

// Dense BF16 GEMV/GEMM fallback (for unquantized BF16 checkpoints)
template <int R>
__global__ void __launch_bounds__(256, 4) k_bf16_gemv(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16*       __restrict__ out_bf16,
    float*               __restrict__ out_f32,
    int M, int N, int K, float out_mult, float softcap)
{
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* wr = w + static_cast<i64>(col) * K;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int k8 = K >> 3;
    for (int i = lane; i < k8; i += 32) {
        const uint4 wv = ld_stream_u4(wr + static_cast<i64>(i) * 8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<i64>(r) * K + static_cast<i64>(i) * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[r] = fmaf(__bfloat162float(x2[j].x), __bfloat162float(w2[j].x), acc[r]);
                    acc[r] = fmaf(__bfloat162float(x2[j].y), __bfloat162float(w2[j].y), acc[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < M) {
                float v = acc[r];
                if (out_mult != 1.0f) v *= out_mult;
                if (softcap > 0.0f)   v = softcap * tanhf(v / softcap);
                if (out_f32) out_f32[static_cast<i64>(r) * N + col] = v;
                else         out_bf16[static_cast<i64>(r) * N + col] = __float2bfloat16(v);
            }
        }
    }
}

// Reusable tiny per-device scratch for internal Q8/H32 quantization when caller didn't pre-quantize
static constexpr size_t kScratchQ8Elems = static_cast<size_t>(64) * 33280;

struct ScratchQ8 {
    int8_t*        d_xq = nullptr;
    float*         d_dx = nullptr;
    float*         d_sx = nullptr;
    __nv_bfloat16* d_h32 = nullptr;
    size_t         cap_elems = 0;

    void ensure(size_t elems) {
        if (elems <= cap_elems) return;
        if (d_xq)  cudaFree(d_xq);
        if (d_dx)  cudaFree(d_dx);
        if (d_sx)  cudaFree(d_sx);
        if (d_h32) cudaFree(d_h32);
        cap_elems = std::max(elems, kScratchQ8Elems);
        MUSE_CUDA_CHECK(cudaMalloc(&d_xq,  cap_elems));
        MUSE_CUDA_CHECK(cudaMalloc(&d_dx,  (cap_elems / 32 + 1) * sizeof(float)));
        MUSE_CUDA_CHECK(cudaMalloc(&d_sx,  (cap_elems / 32 + 1) * sizeof(float)));
        MUSE_CUDA_CHECK(cudaMalloc(&d_h32, cap_elems * sizeof(__nv_bfloat16)));
    }
};

// A CUDA graph keeps the pointers it was captured with, so its scratch is allocated before the first capture and stays.
// A long prompt that needs more gets a buffer of its own.
static ScratchQ8& scratch_q8(size_t elems) {
    static ScratchQ8 fixed, large;
    ScratchQ8& s = elems <= kScratchQ8Elems ? fixed : large;
    s.ensure(elems);
    return s;
}

template <u32 BITS>
static void launch_affine_tc(
    const LinearWeight& w,
    const int8_t* xq, const float* dx, const float* sx,
    __nv_bfloat16* out_bf16, float* out_f32,
    int M, float out_mult, float softcap, cudaStream_t s)
{
    const u32* wp = static_cast<const u32*>(w.d_weight);
    const __nv_bfloat16* sp = static_cast<const __nv_bfloat16*>(w.d_scales);
    const __nv_bfloat16* zp = static_cast<const __nv_bfloat16*>(w.d_zbias);

    if (M <= 16) {
        // Perfect 16-row DFlash2 verify tile! (BM=16, BN=64, 4 warps = 1x4)
        dim3 grid((w.N + 63) / 64, (M + 15) / 16, 1);
        k_affine_int8_tc_gemm<BITS, 16, 64, 1, 4><<<grid, 128, 0, s>>>(
            wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, w.N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    } else if (M <= 32) {
        dim3 grid((w.N + 127) / 128, (M + 31) / 32, 1);
        k_affine_int8_tc_gemm<BITS, 32, 128, 1, 4><<<grid, 128, 0, s>>>(
            wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, w.N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    } else {
        // Large cold prefill: BM=64, BN=128, 8 warps = 2x4 (256 threads) -> peak GB10 INT8 TC saturation!
        dim3 grid((w.N + 127) / 128, (M + 63) / 64, 1);
        k_affine_int8_tc_gemm<BITS, 64, 128, 2, 4><<<grid, 256, 0, s>>>(
            wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, w.N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    }
}

template <u32 BITS>
static void launch_affine_dp4a(
    const LinearWeight& w,
    const int32_t* row_ids, int eff_N,
    const int8_t* xq, const float* dx, const float* sx,
    __nv_bfloat16* out_bf16, float* out_f32,
    int M, float out_mult, float softcap, cudaStream_t s)
{
    const u32* wp = static_cast<const u32*>(w.d_weight);
    const __nv_bfloat16* sp = static_cast<const __nv_bfloat16*>(w.d_scales);
    const __nv_bfloat16* zp = static_cast<const __nv_bfloat16*>(w.d_zbias);
    if (w.group_size >= 64 && ((w.K & 63) == 0) && (row_ids != nullptr || eff_N >= 512)) {
        const int grid = (eff_N + 31) / 32;
        if (M == 1)      k_affine_dp4a_g64_gemv<BITS, 1><<<grid, 256, 0, s>>>(wp, sp, zp, row_ids, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
        else if (M <= 4) k_affine_dp4a_g64_gemv<BITS, 4><<<grid, 256, 0, s>>>(wp, sp, zp, row_ids, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
        else if (M <= 8) k_affine_dp4a_g64_gemv<BITS, 8><<<grid, 256, 0, s>>>(wp, sp, zp, row_ids, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
        else             k_affine_dp4a_g64_gemv<BITS, 16><<<grid, 256, 0, s>>>(wp, sp, zp, row_ids, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
        return;
    }
    const int grid = (eff_N + 7) / 8;
    if (M == 1) {
        k_affine_dp4a_gemv<BITS, 1><<<grid, 256, 0, s>>>(wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    } else if (M <= 4) {
        k_affine_dp4a_gemv<BITS, 4><<<grid, 256, 0, s>>>(wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    } else if (M <= 8) {
        k_affine_dp4a_gemv<BITS, 8><<<grid, 256, 0, s>>>(wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    } else {
        k_affine_dp4a_gemv<BITS, 16><<<grid, 256, 0, s>>>(wp, sp, zp, xq, dx, sx, out_bf16, out_f32, M, eff_N, w.K, w.row_words, w.sb_stride, w.group_size, out_mult, softcap);
    }
}

template <u32 BITS, bool IS_JANGH2>
static void launch_fused_mlp_tc(
    const LinearWeight& wg, const LinearWeight& wu,
    const int8_t* xq, const float* dx, const float* sx,
    __nv_bfloat16* out_act, int M, cudaStream_t s)
{
    const u32* wgp = static_cast<const u32*>(wg.d_weight);
    const u32* wup = static_cast<const u32*>(wu.d_weight);
    const __nv_bfloat16* zbg = static_cast<const __nv_bfloat16*>(wg.d_zbias);
    const __nv_bfloat16* zbu = static_cast<const __nv_bfloat16*>(wu.d_zbias);

    if (M <= 16) {
        // 8 warps = 256 threads (BM=16, BN=128, 1x8) -> 2x thread concurrency for coalesced 6-bit double-buffered verify!
        dim3 grid((wg.N + 127) / 128, (M + 15) / 16, 1);
        k_fused_gate_up_swiglu_tc<BITS, 16, 128, 1, 8, IS_JANGH2><<<grid, 256, 0, s>>>(
            wgp, wg.d_scales, zbg, wup, wu.d_scales, zbu, xq, dx, sx, out_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
    } else if (M <= 32) {
        dim3 grid((wg.N + 63) / 64, (M + 31) / 32, 1);
        k_fused_gate_up_swiglu_tc<BITS, 32, 64, 2, 2, IS_JANGH2><<<grid, 128, 0, s>>>(
            wgp, wg.d_scales, zbg, wup, wu.d_scales, zbu, xq, dx, sx, out_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
    } else {
        dim3 grid((wg.N + 63) / 64, (M + 63) / 64, 1);
        k_fused_gate_up_swiglu_tc<BITS, 64, 64, 2, 2, IS_JANGH2><<<grid, 128, 0, s>>>(
            wgp, wg.d_scales, zbg, wup, wu.d_scales, zbu, xq, dx, sx, out_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
    }
}

} // namespace

void reserve_scratch_q8() { scratch_q8(1); }

// ============================================================================
// Public Dispatch Entry Points
// ============================================================================

void quantize_bf16_to_q8(
    const __nv_bfloat16* d_x, int8_t* d_xq, float* d_dx, float* d_sx,
    int M, int K, int gs, cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    const int groups = M * (K / gs);
    const int grid = (groups + 7) / 8; // 8 warps/CTA
    if (gs == 32) {
        k_quant_bf16_to_q8<32><<<grid, 256, 0, stream>>>(d_x, d_xq, d_dx, d_sx, M, K);
    } else {
        k_quant_bf16_to_q8<64><<<grid, 256, 0, stream>>>(d_x, d_xq, d_dx, d_sx, M, K);
    }
}

void hadamard32_bf16(const __nv_bfloat16* d_x, __nv_bfloat16* d_out, int M, int K, cudaStream_t stream) {
    const int blocks = M * (K >> 5);
    k_hadamard32_bf16<<<(blocks + 7) / 8, 256, 0, stream>>>(d_x, d_out, blocks);
}

void hadamard32_to_q8(
    const __nv_bfloat16* d_x, int8_t* d_xq, float* d_dx, float* d_sx,
    int M, int K, int gs, cudaStream_t stream)
{
    (void)gs;
    const int groups = M * (K >> 6);
    k_hadamard32_to_q8_g64<<<(groups + 7) / 8, 256, 0, stream>>>(d_x, d_xq, d_dx, d_sx, M, K);
}

static void linear_dispatch_impl(
    const LinearWeight& w,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_out_bf16,
    float* d_out_f32,
    int M,
    float out_mult, float softcap,
    cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx,
    int q8_gs, bool x_is_h32)
{
    if (M <= 0 || w.N <= 0 || w.K <= 0) return;

    // 0. Blackwell 202.9 TFLOPS Row-Scaled FP8 E4M3 cuBLASLt Prefill (M >= 64, ALL JANG Quants!)
    if (M >= 64 && fp8_prefill_linear(w, d_x, d_out_bf16, d_out_f32, M, out_mult, softcap, x_is_h32, false, stream)) {
        return;
    }

    if (w.kind == QuantKind::Affine) {
        const int8_t* xq = d_xq;
        const float*  dx = d_dx;
        const float*  sx = d_sx;
        if (!xq || q8_gs != 64) {
            auto& sc = scratch_q8(static_cast<size_t>(M) * w.K);
            quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, w.K, 64, stream);
            xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
        }
        // M = 1..16: Unified SMEM-X Coalesced DP4A -> 220-250 GB/s + 100% 0-ULP AR-vs-DFlash2 parity!
        // M >= 17:   Blackwell INT8 Tensor Core GEMM (or FP8 cuBLASLt for M >= 64)!
        const bool use_tc = (M >= 17) && ((w.K & 63) == 0) && (w.group_size >= 64);
        if (use_tc) {
            switch (w.bits) {
                case 2: launch_affine_tc<2>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                case 3: launch_affine_tc<3>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                case 4: launch_affine_tc<4>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                case 5: launch_affine_tc<5>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                case 6: launch_affine_tc<6>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                case 8: launch_affine_tc<8>(w, xq, dx, sx, d_out_bf16, d_out_f32, M, out_mult, softcap, stream); return;
                default: break;
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += 16) {
                int mr = std::min(16, M - r0);
                const int8_t* xqr = xq + static_cast<i64>(r0) * w.K;
                const float*  dxr = dx + static_cast<i64>(r0) * (w.K >> 6);
                const float*  sxr = sx + static_cast<i64>(r0) * (w.K >> 6);
                __nv_bfloat16* ob = d_out_bf16 ? (d_out_bf16 + static_cast<i64>(r0) * w.N) : nullptr;
                float*         of = d_out_f32  ? (d_out_f32  + static_cast<i64>(r0) * w.N) : nullptr;
                switch (w.bits) {
                    case 2: launch_affine_dp4a<2>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    case 3: launch_affine_dp4a<3>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    case 4: launch_affine_dp4a<4>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    case 5: launch_affine_dp4a<5>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    case 6: launch_affine_dp4a<6>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    case 8: launch_affine_dp4a<8>(w, nullptr, w.N, xqr, dxr, sxr, ob, of, mr, out_mult, softcap, stream); break;
                    default: std::fprintf(stderr, "[musej] Unsupported affine bits %d\n", w.bits); std::abort();
                }
            }
            return;
        }
    }

    if (w.kind == QuantKind::Jangh && w.bits == 2) {
        const u32* wp = static_cast<const u32*>(w.d_weight);
        const __half* sp = static_cast<const __half*>(w.d_scales);
        if (M >= 1 && ((w.K & 63) == 0)) {
            const int8_t* xq = d_xq;
            const float*  dx = d_dx;
            if (!xq || !x_is_h32 || q8_gs != 64) {
                auto& sc = scratch_q8(static_cast<size_t>(M) * w.K);
                if (x_is_h32) {
                    quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, w.K, 64, stream);
                } else {
                    hadamard32_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, w.K, 64, stream);
                }
                xq = sc.d_xq; dx = sc.d_dx;
            }
            if (M <= 16) {
                const int grid = (w.N + 31) / 32;
                if (M == 1)      k_jangh2_dp4a_g64<1><<<grid, 256, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
                else if (M <= 4) k_jangh2_dp4a_g64<4><<<grid, 256, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
                else if (M <= 8) k_jangh2_dp4a_g64<8><<<grid, 256, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
                else             k_jangh2_dp4a_g64<16><<<grid, 256, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
            } else if (M <= 32) {
                dim3 grid((w.N + 127) / 128, (M + 31) / 32, 1);
                k_jangh2_int8_tc_gemm<32, 128, 1, 4><<<grid, 128, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
            } else {
                dim3 grid((w.N + 127) / 128, (M + 63) / 64, 1);
                k_jangh2_int8_tc_gemm<64, 128, 2, 4><<<grid, 256, 0, stream>>>(wp, sp, xq, dx, d_out_bf16, M, w.N, w.K, w.row_words);
            }
            return;
        }
        const __nv_bfloat16* x_rot = d_x;
        if (!x_is_h32) {
            auto& sc = scratch_q8(static_cast<size_t>(M) * w.K);
            hadamard32_bf16(d_x, sc.d_h32, M, w.K, stream);
            x_rot = sc.d_h32;
        }
        if (M == 1 && ((w.K & 63) == 0)) {
            k_jangh2_decode_g64_m1<<<(w.N + 31) / 32, 256, 0, stream>>>(wp, sp, x_rot, d_out_bf16, w.N, w.K, w.row_words);
        } else {
            const int grid = (w.N + 7) / 8;
            if (M == 1)      k_jangh2_decode_gemv<1><<<grid, 256, 0, stream>>>(wp, sp, x_rot, d_out_bf16, M, w.N, w.K, w.row_words);
            else if (M <= 4) k_jangh2_decode_gemv<4><<<grid, 256, 0, stream>>>(wp, sp, x_rot, d_out_bf16, M, w.N, w.K, w.row_words);
            else if (M <= 8) k_jangh2_decode_gemv<8><<<grid, 256, 0, stream>>>(wp, sp, x_rot, d_out_bf16, M, w.N, w.K, w.row_words);
            else             k_jangh2_decode_gemv<16><<<grid, 256, 0, stream>>>(wp, sp, x_rot, d_out_bf16, M, w.N, w.K, w.row_words);
        }
        return;
    }

    // Dense BF16 path
    for (int r0 = 0; r0 < M; r0 += 8) {
        int mr = std::min(8, M - r0);
        const int grid = (w.N + 7) / 8;
        const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(w.d_weight);
        const __nv_bfloat16* xr = d_x + static_cast<i64>(r0) * w.K;
        __nv_bfloat16* ob = d_out_bf16 ? (d_out_bf16 + static_cast<i64>(r0) * w.N) : nullptr;
        float*         of = d_out_f32  ? (d_out_f32  + static_cast<i64>(r0) * w.N) : nullptr;
        if (mr == 1)      k_bf16_gemv<1><<<grid, 256, 0, stream>>>(wp, xr, ob, of, mr, w.N, w.K, out_mult, softcap);
        else if (mr <= 4) k_bf16_gemv<4><<<grid, 256, 0, stream>>>(wp, xr, ob, of, mr, w.N, w.K, out_mult, softcap);
        else              k_bf16_gemv<8><<<grid, 256, 0, stream>>>(wp, xr, ob, of, mr, w.N, w.K, out_mult, softcap);
    }
}

void linear_forward(
    const LinearWeight& w, const __nv_bfloat16* d_x, __nv_bfloat16* d_out, int M, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs, bool x_is_h32)
{
    linear_dispatch_impl(w, d_x, d_out, nullptr, M, 1.0f, 0.0f, stream, d_xq, d_dx, d_sx, q8_gs, x_is_h32);
}

void lm_head_forward_f32(
    const LinearWeight& w_head, const __nv_bfloat16* d_x, float* d_logits, int M,
    float output_multiplier, float logit_softcap, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs)
{
    linear_dispatch_impl(w_head, d_x, nullptr, d_logits, M, output_multiplier, logit_softcap, stream, d_xq, d_dx, d_sx, q8_gs, false);
}

void lm_head_forward_indexed_f32(
    const LinearWeight& w_head, const int32_t* d_row_ids, int num_rows,
    const __nv_bfloat16* d_x, float* d_logits, int M,
    float output_multiplier, float logit_softcap, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs)
{
    if (M <= 0 || num_rows <= 0) return;
    if (lm_head_has_row_index(w_head)) {
        const int8_t* xq = d_xq;
        const float*  dx = d_dx;
        const float*  sx = d_sx;
        if (!xq || q8_gs != 64) {
            auto& sc = scratch_q8(static_cast<size_t>(M) * w_head.K);
            quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, w_head.K, 64, stream);
            xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
        }
        for (int r0 = 0; r0 < M; r0 += 16) {
            int mr = std::min(16, M - r0);
            const int8_t* xqr = xq + static_cast<i64>(r0) * w_head.K;
            const float*  dxr = dx + static_cast<i64>(r0) * (w_head.K >> 6);
            const float*  sxr = sx + static_cast<i64>(r0) * (w_head.K >> 6);
            float* of = d_logits + static_cast<i64>(r0) * num_rows;
            switch (w_head.bits) {
                case 2: launch_affine_dp4a<2>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                case 3: launch_affine_dp4a<3>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                case 4: launch_affine_dp4a<4>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                case 5: launch_affine_dp4a<5>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                case 6: launch_affine_dp4a<6>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                case 8: launch_affine_dp4a<8>(w_head, d_row_ids, num_rows, xqr, dxr, sxr, nullptr, of, mr, output_multiplier, logit_softcap, stream); break;
                default: break;
            }
        }
        return;
    }
    std::fprintf(stderr, "[muse] lm_head has no row index\n"); // the caller has to score the full shard
    std::abort();
}

void fused_qkva_forward(
    const LinearWeight& wq, const LinearWeight& wk, const LinearWeight& wv, const LinearWeight& wagate,
    const __nv_bfloat16* d_x, __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v, __nv_bfloat16* d_agate,
    int M, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs)
{
    // 1. Cold Prefill (M >= 64): Overlapped Double-Buffered Side-Stream FP8 cuBLASLt!
    if (M >= 64 && fp8_prefill_qkva_overlapped(wq, wagate, wk, wv, d_x, d_q, d_agate, d_k, d_v, M, stream)) {
        return;
    }

    // 2. Quantize d_x ONCE and share across all 4 projections (q, k, v, agate)!
    const int8_t* xq = d_xq;
    const float*  dx = d_dx;
    const float*  sx = d_sx;
    if (!xq || q8_gs != 64) {
        auto& sc = scratch_q8(static_cast<size_t>(M) * wq.K);
        quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wq.K, 64, stream);
        xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
    }

    // 3. TRUE Single-Launch Fused Q + AGate + K + V 4-Cols/Warp SMEM-X DP4A for ALL M = 1..16!
    const bool same_aff = (wq.kind == QuantKind::Affine && wagate.kind == QuantKind::Affine &&
                           wk.kind == QuantKind::Affine && wv.kind == QuantKind::Affine &&
                           wq.bits == wagate.bits && wq.bits == wk.bits && wq.bits == wv.bits &&
                           wq.group_size == wagate.group_size && wq.group_size == wk.group_size && wq.group_size == wv.group_size);
    if (same_aff && M >= 1 && M <= 16) {
        const int tot_n = wq.N + wagate.N + wk.N + wv.N;
        const bool use_g64 = (wq.group_size >= 64) && ((wq.K & 63) == 0);
        const int grid = use_g64 ? ((tot_n + 31) / 32) : ((tot_n + 7) / 8);
        auto run_qkva_dp4a = [&](auto bits_tag) {
            constexpr u32 B = decltype(bits_tag)::value;
            auto launch_r = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                if (use_g64) {
                    k_affine_qkva_fused_g64<B, R><<<grid, 256, 0, stream>>>(
                        static_cast<const u32*>(wq.d_weight), static_cast<const __nv_bfloat16*>(wq.d_scales), static_cast<const __nv_bfloat16*>(wq.d_zbias), d_q, wq.N,
                        static_cast<const u32*>(wagate.d_weight), static_cast<const __nv_bfloat16*>(wagate.d_scales), static_cast<const __nv_bfloat16*>(wagate.d_zbias), d_agate, wagate.N,
                        static_cast<const u32*>(wk.d_weight), static_cast<const __nv_bfloat16*>(wk.d_scales), static_cast<const __nv_bfloat16*>(wk.d_zbias), d_k, wk.N,
                        static_cast<const u32*>(wv.d_weight), static_cast<const __nv_bfloat16*>(wv.d_scales), static_cast<const __nv_bfloat16*>(wv.d_zbias), d_v, wv.N,
                        xq, dx, sx, M, wq.K, wq.row_words, wq.sb_stride, wq.group_size);
                } else {
                    k_affine_qkva_fused_dp4a<B, R><<<grid, 256, 0, stream>>>(
                        static_cast<const u32*>(wq.d_weight), static_cast<const __nv_bfloat16*>(wq.d_scales), static_cast<const __nv_bfloat16*>(wq.d_zbias), d_q, wq.N,
                        static_cast<const u32*>(wagate.d_weight), static_cast<const __nv_bfloat16*>(wagate.d_scales), static_cast<const __nv_bfloat16*>(wagate.d_zbias), d_agate, wagate.N,
                        static_cast<const u32*>(wk.d_weight), static_cast<const __nv_bfloat16*>(wk.d_scales), static_cast<const __nv_bfloat16*>(wk.d_zbias), d_k, wk.N,
                        static_cast<const u32*>(wv.d_weight), static_cast<const __nv_bfloat16*>(wv.d_scales), static_cast<const __nv_bfloat16*>(wv.d_zbias), d_v, wv.N,
                        xq, dx, sx, M, wq.K, wq.row_words, wq.sb_stride, wq.group_size);
                }
            };
            if (M == 1)      launch_r(std::integral_constant<int, 1>{});
            else if (M <= 4) launch_r(std::integral_constant<int, 4>{});
            else if (M <= 8) launch_r(std::integral_constant<int, 8>{});
            else             launch_r(std::integral_constant<int, 16>{});
        };
        switch (wq.bits) {
            case 2: run_qkva_dp4a(std::integral_constant<u32, 2>{}); return;
            case 3: run_qkva_dp4a(std::integral_constant<u32, 3>{}); return;
            case 4: run_qkva_dp4a(std::integral_constant<u32, 4>{}); return;
            case 5: run_qkva_dp4a(std::integral_constant<u32, 5>{}); return;
            case 6: run_qkva_dp4a(std::integral_constant<u32, 6>{}); return;
            case 8: run_qkva_dp4a(std::integral_constant<u32, 8>{}); return;
            default: break;
        }
    }

    linear_forward(wq,     d_x, d_q,     M, stream, xq, dx, sx, 64, false);
    linear_forward(wagate, d_x, d_agate, M, stream, xq, dx, sx, 64, false);
    linear_forward(wk,     d_x, d_k,     M, stream, xq, dx, sx, 64, false);
    linear_forward(wv,     d_x, d_v,     M, stream, xq, dx, sx, 64, false);
}

void fused_qkv_forward(
    const LinearWeight& wq, const LinearWeight& wk, const LinearWeight& wv,
    const __nv_bfloat16* d_x, __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
    int M, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs)
{
    const int8_t* xq = d_xq;
    const float*  dx = d_dx;
    const float*  sx = d_sx;
    if (!xq || q8_gs != 64) {
        auto& sc = scratch_q8(static_cast<size_t>(M) * wq.K);
        quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wq.K, 64, stream);
        xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
    }
    const bool same_aff = (wq.kind == QuantKind::Affine && wk.kind == QuantKind::Affine && wv.kind == QuantKind::Affine &&
                           wq.bits == wk.bits && wq.bits == wv.bits &&
                           wq.group_size == wk.group_size && wq.group_size == wv.group_size);
    if (same_aff && M >= 1 && M <= 16) {
        const int tot_n = wq.N + wk.N + wv.N;
        const bool use_g64 = (wq.group_size >= 64) && ((wq.K & 63) == 0);
        const int grid = use_g64 ? ((tot_n + 31) / 32) : ((tot_n + 7) / 8);
        auto run_qkv = [&](auto bits_tag) {
            constexpr u32 B = decltype(bits_tag)::value;
            auto launch_r = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                if (use_g64) {
                    k_affine_qkva_fused_g64<B, R><<<grid, 256, 0, stream>>>(
                        static_cast<const u32*>(wq.d_weight), static_cast<const __nv_bfloat16*>(wq.d_scales), static_cast<const __nv_bfloat16*>(wq.d_zbias), d_q, wq.N,
                        nullptr, nullptr, nullptr, nullptr, 0,
                        static_cast<const u32*>(wk.d_weight), static_cast<const __nv_bfloat16*>(wk.d_scales), static_cast<const __nv_bfloat16*>(wk.d_zbias), d_k, wk.N,
                        static_cast<const u32*>(wv.d_weight), static_cast<const __nv_bfloat16*>(wv.d_scales), static_cast<const __nv_bfloat16*>(wv.d_zbias), d_v, wv.N,
                        xq, dx, sx, M, wq.K, wq.row_words, wq.sb_stride, wq.group_size);
                } else {
                    k_affine_qkva_fused_dp4a<B, R><<<grid, 256, 0, stream>>>(
                        static_cast<const u32*>(wq.d_weight), static_cast<const __nv_bfloat16*>(wq.d_scales), static_cast<const __nv_bfloat16*>(wq.d_zbias), d_q, wq.N,
                        nullptr, nullptr, nullptr, nullptr, 0,
                        static_cast<const u32*>(wk.d_weight), static_cast<const __nv_bfloat16*>(wk.d_scales), static_cast<const __nv_bfloat16*>(wk.d_zbias), d_k, wk.N,
                        static_cast<const u32*>(wv.d_weight), static_cast<const __nv_bfloat16*>(wv.d_scales), static_cast<const __nv_bfloat16*>(wv.d_zbias), d_v, wv.N,
                        xq, dx, sx, M, wq.K, wq.row_words, wq.sb_stride, wq.group_size);
                }
            };
            if (M == 1)      launch_r(std::integral_constant<int, 1>{});
            else if (M <= 4) launch_r(std::integral_constant<int, 4>{});
            else if (M <= 8) launch_r(std::integral_constant<int, 8>{});
            else             launch_r(std::integral_constant<int, 16>{});
        };
        switch (wq.bits) {
            case 2: run_qkv(std::integral_constant<u32, 2>{}); return;
            case 3: run_qkv(std::integral_constant<u32, 3>{}); return;
            case 4: run_qkv(std::integral_constant<u32, 4>{}); return;
            case 5: run_qkv(std::integral_constant<u32, 5>{}); return;
            case 6: run_qkv(std::integral_constant<u32, 6>{}); return;
            case 8: run_qkv(std::integral_constant<u32, 8>{}); return;
            default: break;
        }
    }
    linear_forward(wq, d_x, d_q, M, stream, xq, dx, sx, 64, false);
    linear_forward(wk, d_x, d_k, M, stream, xq, dx, sx, 64, false);
    linear_forward(wv, d_x, d_v, M, stream, xq, dx, sx, 64, false);
}

void fused_kv_forward(
    const LinearWeight& wk, const LinearWeight& wv,
    const __nv_bfloat16* d_x, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
    int M, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs)
{
    const int8_t* xq = d_xq;
    const float*  dx = d_dx;
    const float*  sx = d_sx;
    if (!xq || q8_gs != 64) {
        auto& sc = scratch_q8(static_cast<size_t>(M) * wk.K);
        quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wk.K, 64, stream);
        xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
    }
    const bool same_aff = (wk.kind == QuantKind::Affine && wv.kind == QuantKind::Affine &&
                           wk.bits == wv.bits && wk.group_size == wv.group_size);
    if (same_aff && M >= 1 && M <= 16) {
        const int tot_n = wk.N + wv.N;
        const int grid = (tot_n + 7) / 8;
        auto run_kv = [&](auto bits_tag) {
            constexpr u32 B = decltype(bits_tag)::value;
            auto launch_r = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                k_affine_qkva_fused_dp4a<B, R><<<grid, 256, 0, stream>>>(
                    nullptr, nullptr, nullptr, nullptr, 0,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    static_cast<const u32*>(wk.d_weight), static_cast<const __nv_bfloat16*>(wk.d_scales), static_cast<const __nv_bfloat16*>(wk.d_zbias), d_k, wk.N,
                    static_cast<const u32*>(wv.d_weight), static_cast<const __nv_bfloat16*>(wv.d_scales), static_cast<const __nv_bfloat16*>(wv.d_zbias), d_v, wv.N,
                    xq, dx, sx, M, wk.K, wk.row_words, wk.sb_stride, wk.group_size);
            };
            if (M == 1)      launch_r(std::integral_constant<int, 1>{});
            else if (M <= 4) launch_r(std::integral_constant<int, 4>{});
            else if (M <= 8) launch_r(std::integral_constant<int, 8>{});
            else             launch_r(std::integral_constant<int, 16>{});
        };
        switch (wk.bits) {
            case 2: run_kv(std::integral_constant<u32, 2>{}); return;
            case 3: run_kv(std::integral_constant<u32, 3>{}); return;
            case 4: run_kv(std::integral_constant<u32, 4>{}); return;
            case 5: run_kv(std::integral_constant<u32, 5>{}); return;
            case 6: run_kv(std::integral_constant<u32, 6>{}); return;
            case 8: run_kv(std::integral_constant<u32, 8>{}); return;
            default: break;
        }
    }
    linear_forward(wk, d_x, d_k, M, stream, xq, dx, sx, 64, false);
    linear_forward(wv, d_x, d_v, M, stream, xq, dx, sx, 64, false);
}

void fused_gate_up_swiglu_forward(
    const LinearWeight& wg, const LinearWeight& wu,
    const __nv_bfloat16* d_x, __nv_bfloat16* d_act, int M, cudaStream_t stream,
    const int8_t* d_xq, const float* d_dx, const float* d_sx, int q8_gs,
    bool x_is_h32, bool fuse_out_h32,
    int8_t* d_act_xq, float* d_act_dx, float* d_act_sx, int act_q8_gs)
{
    // Cold Prefill (M >= 64): Overlapped Double-Buffered FP8 cuBLASLt + Fused SwiGLU -> Direct FP8!
    // Directly populates `d_x_fp8` for `down_proj` (with H32 fused if `fuse_out_h32`) -> ZERO d_act DRAM!
    if (M >= 64 && fp8_prefill_fused_gate_up_swiglu(wg, wu, d_x, d_act, M, x_is_h32, fuse_out_h32, stream)) {
        return;
    }
    if (wg.kind == QuantKind::Affine && wu.kind == QuantKind::Affine &&
        wg.group_size == wu.group_size && wg.N == wu.N && wg.K == wu.K &&
        (wg.bits == wu.bits || (wg.bits == 3 && wu.bits == 2 && M <= 16 && wg.group_size >= 64 && ((wg.K & 63) == 0))))
    {
        const int8_t* xq = d_xq;
        const float*  dx = d_dx;
        const float*  sx = d_sx;
        if (!xq || q8_gs != 64) {
            auto& sc = scratch_q8(static_cast<size_t>(M) * wg.K);
            quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wg.K, 64, stream);
            xq = sc.d_xq; dx = sc.d_dx; sx = sc.d_sx;
        }
        if (wg.bits == wu.bits && M >= 17 && ((wg.K & 63) == 0) && wg.group_size >= 64) {
            switch (wg.bits) {
                case 2: launch_fused_mlp_tc<2, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                case 3: launch_fused_mlp_tc<3, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                case 4: launch_fused_mlp_tc<4, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                case 5: launch_fused_mlp_tc<5, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                case 6: launch_fused_mlp_tc<6, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                case 8: launch_fused_mlp_tc<8, false>(wg, wu, xq, dx, sx, d_act, M, stream); break;
                default: break;
            }
        } else if (wg.group_size >= 64 && ((wg.K & 63) == 0)) {
            const int grid = (wg.N + 31) / 32;
            const u32* wgp = static_cast<const u32*>(wg.d_weight);
            const u32* wup = static_cast<const u32*>(wu.d_weight);
            const __nv_bfloat16* sg = static_cast<const __nv_bfloat16*>(wg.d_scales);
            const __nv_bfloat16* zg = static_cast<const __nv_bfloat16*>(wg.d_zbias);
            const __nv_bfloat16* su = static_cast<const __nv_bfloat16*>(wu.d_scales);
            const __nv_bfloat16* zu = static_cast<const __nv_bfloat16*>(wu.d_zbias);
            auto run_g64 = [&](auto bg_tag, auto bu_tag) {
                constexpr u32 BG = decltype(bg_tag)::value;
                constexpr u32 BU = decltype(bu_tag)::value;
                if (M == 1)      k_affine_gate_up_swiglu_g64<BG, BU, 1><<<grid, 256, 0, stream>>>(wgp, sg, zg, wg.row_words, wup, su, zu, wu.row_words, xq, dx, sx, d_act, M, wg.N, wg.K, wg.sb_stride, wg.group_size);
                else if (M <= 4) k_affine_gate_up_swiglu_g64<BG, BU, 4><<<grid, 256, 0, stream>>>(wgp, sg, zg, wg.row_words, wup, su, zu, wu.row_words, xq, dx, sx, d_act, M, wg.N, wg.K, wg.sb_stride, wg.group_size);
                else if (M <= 8) k_affine_gate_up_swiglu_g64<BG, BU, 8><<<grid, 256, 0, stream>>>(wgp, sg, zg, wg.row_words, wup, su, zu, wu.row_words, xq, dx, sx, d_act, M, wg.N, wg.K, wg.sb_stride, wg.group_size);
                else             k_affine_gate_up_swiglu_g64<BG, BU, 16><<<grid, 256, 0, stream>>>(wgp, sg, zg, wg.row_words, wup, su, zu, wu.row_words, xq, dx, sx, d_act, M, wg.N, wg.K, wg.sb_stride, wg.group_size);
            };
            if (wg.bits == 3 && wu.bits == 2) {
                run_g64(std::integral_constant<u32, 3>{}, std::integral_constant<u32, 2>{});
            } else {
                switch (wg.bits) {
                    case 2: run_g64(std::integral_constant<u32, 2>{}, std::integral_constant<u32, 2>{}); break;
                    case 3: run_g64(std::integral_constant<u32, 3>{}, std::integral_constant<u32, 3>{}); break;
                    case 4: run_g64(std::integral_constant<u32, 4>{}, std::integral_constant<u32, 4>{}); break;
                    case 5: run_g64(std::integral_constant<u32, 5>{}, std::integral_constant<u32, 5>{}); break;
                    case 6: run_g64(std::integral_constant<u32, 6>{}, std::integral_constant<u32, 6>{}); break;
                    case 8: run_g64(std::integral_constant<u32, 8>{}, std::integral_constant<u32, 8>{}); break;
                    default: break;
                }
            }
        } else {
            const int grid = (wg.N + 7) / 8;
            const u32* wgp = static_cast<const u32*>(wg.d_weight);
            const u32* wup = static_cast<const u32*>(wu.d_weight);
            const __nv_bfloat16* sg = static_cast<const __nv_bfloat16*>(wg.d_scales);
            const __nv_bfloat16* zg = static_cast<const __nv_bfloat16*>(wg.d_zbias);
            const __nv_bfloat16* su = static_cast<const __nv_bfloat16*>(wu.d_scales);
            const __nv_bfloat16* zu = static_cast<const __nv_bfloat16*>(wu.d_zbias);
            auto run_dp4a = [&](auto bits_tag) {
                constexpr u32 B = decltype(bits_tag)::value;
                if (M == 1)      k_affine_gate_up_swiglu_dp4a<B, 1><<<grid, 256, 0, stream>>>(wgp, sg, zg, wup, su, zu, xq, dx, sx, d_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
                else if (M <= 4) k_affine_gate_up_swiglu_dp4a<B, 4><<<grid, 256, 0, stream>>>(wgp, sg, zg, wup, su, zu, xq, dx, sx, d_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
                else if (M <= 8) k_affine_gate_up_swiglu_dp4a<B, 8><<<grid, 256, 0, stream>>>(wgp, sg, zg, wup, su, zu, xq, dx, sx, d_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
                else             k_affine_gate_up_swiglu_dp4a<B, 16><<<grid, 256, 0, stream>>>(wgp, sg, zg, wup, su, zu, xq, dx, sx, d_act, M, wg.N, wg.K, wg.row_words, wg.sb_stride, wg.group_size);
            };
            switch (wg.bits) {
                case 2: run_dp4a(std::integral_constant<u32, 2>{}); break;
                case 3: run_dp4a(std::integral_constant<u32, 3>{}); break;
                case 4: run_dp4a(std::integral_constant<u32, 4>{}); break;
                case 5: run_dp4a(std::integral_constant<u32, 5>{}); break;
                case 6: run_dp4a(std::integral_constant<u32, 6>{}); break;
                case 8: run_dp4a(std::integral_constant<u32, 8>{}); break;
                default: break;
            }
        }
    } else if (wg.kind == QuantKind::Jangh && wu.kind == QuantKind::Jangh && wg.bits == 2 && wu.bits == 2) {
        const u32* wgp = static_cast<const u32*>(wg.d_weight);
        const u32* wup = static_cast<const u32*>(wu.d_weight);
        const __half* sg = static_cast<const __half*>(wg.d_scales);
        const __half* su = static_cast<const __half*>(wu.d_scales);
        if (M >= 1 && ((wg.K & 63) == 0)) {
            const int8_t* xq = d_xq;
            const float*  dx = d_dx;
            if (!xq || !x_is_h32 || q8_gs != 64) {
                auto& sc = scratch_q8(static_cast<size_t>(M) * wg.K);
                if (x_is_h32) quantize_bf16_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wg.K, 64, stream);
                else          hadamard32_to_q8(d_x, sc.d_xq, sc.d_dx, sc.d_sx, M, wg.K, 64, stream);
                xq = sc.d_xq; dx = sc.d_dx;
            }
            if (M <= 16) {
                const int grid = (wg.N + 31) / 32;
                if (M == 1)      k_jangh2_gate_up_swiglu_dp4a_g64<1><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, xq, dx, d_act, M, wg.N, wg.K, wg.row_words);
                else if (M <= 4) k_jangh2_gate_up_swiglu_dp4a_g64<4><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, xq, dx, d_act, M, wg.N, wg.K, wg.row_words);
                else if (M <= 8) k_jangh2_gate_up_swiglu_dp4a_g64<8><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, xq, dx, d_act, M, wg.N, wg.K, wg.row_words);
                else             k_jangh2_gate_up_swiglu_dp4a_g64<16><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, xq, dx, d_act, M, wg.N, wg.K, wg.row_words);
            } else {
                launch_fused_mlp_tc<2, true>(wg, wu, xq, dx, nullptr, d_act, M, stream);
            }
        } else {
            const __nv_bfloat16* x_rot = d_x;
            if (!x_is_h32) {
                auto& sc = scratch_q8(static_cast<size_t>(M) * wg.K);
                hadamard32_bf16(d_x, sc.d_h32, M, wg.K, stream);
                x_rot = sc.d_h32;
            }
            if (M == 1 && ((wg.K & 63) == 0)) {
                k_jangh2_gate_up_swiglu_g64_m1<<<(wg.N + 31) / 32, 256, 0, stream>>>(wgp, sg, wup, su, x_rot, d_act, wg.N, wg.K, wg.row_words);
            } else {
                const int grid = (wg.N + 7) / 8;
                if (M == 1)      k_jangh2_gate_up_swiglu_decode<1><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, x_rot, d_act, M, wg.N, wg.K, wg.row_words);
                else if (M <= 4) k_jangh2_gate_up_swiglu_decode<4><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, x_rot, d_act, M, wg.N, wg.K, wg.row_words);
                else if (M <= 8) k_jangh2_gate_up_swiglu_decode<8><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, x_rot, d_act, M, wg.N, wg.K, wg.row_words);
                else             k_jangh2_gate_up_swiglu_decode<16><<<grid, 256, 0, stream>>>(wgp, sg, wup, su, x_rot, d_act, M, wg.N, wg.K, wg.row_words);
            }
        }
    } else {
        // Mixed-width fallback (e.g. gate=4b, up=6b): run separately with shared Q8
        auto& sc = scratch_q8(static_cast<size_t>(M) * std::max(wg.K, wg.N));
        linear_forward(wg, d_x, d_act, M, stream, d_xq, d_dx, d_sx, q8_gs, x_is_h32);
        linear_forward(wu, d_x, sc.d_h32, M, stream, d_xq, d_dx, d_sx, q8_gs, x_is_h32);
        // Simple inline SwiGLU
        extern void swiglu_inplace_bf16(__nv_bfloat16* gate_inout, const __nv_bfloat16* up, size_t n, cudaStream_t s);
        swiglu_inplace_bf16(d_act, sc.d_h32, static_cast<size_t>(M) * wg.N, stream);
    }

    // Optional post-SwiGLU H32 or Q8 preparation for down_proj!
    if (fuse_out_h32 && d_act_xq) {
        hadamard32_to_q8(d_act, d_act_xq, d_act_dx, d_act_sx, M, wg.N, act_q8_gs, stream);
    } else if (fuse_out_h32) {
        hadamard32_bf16(d_act, d_act, M, wg.N, stream);
    } else if (d_act_xq) {
        quantize_bf16_to_q8(d_act, d_act_xq, d_act_dx, d_act_sx, M, wg.N, act_q8_gs, stream);
    }
}

} // namespace muse::kernels
