// The logits of a row must not depend on how many rows are verified together: a draft step of 2 to 16 rows has to pick the
// same words as one-token steps. Every row of launch_bf16_linear_f32_out has to equal the same row launched alone.
//   python3 tests/run_on_cpu.py tests/test_lm_head_rows.cpp
#include "cuda_on_cpu.h"

// Just enough cuBLAS for the kernels of more than 16 rows. It adds in another order than the kernels, as the real one may.
enum { CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
static int cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
template <class... A> static int cublasGemmStridedBatchedEx(A...) { return 0; }
static int cublasGemmEx(cublasHandle_t, int, int, int N, int M, int K, const void*, const void* w, int, int, const void* x, int, int, const void*, void* y, int type, int, int, int) {
    const auto* wb = static_cast<const __nv_bfloat16*>(w); const auto* xb = static_cast<const __nv_bfloat16*>(x);
    for (int m = 0; m < M && type == CUDA_R_32F; ++m)
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += __bfloat162float(xb[m * K + k]) * __bfloat162float(wb[n * K + k]);
            static_cast<float*>(y)[m * N + n] = s;
        }
    return 0;
}

#define asm                      // ld_cs_u4 loads with PTX: a plain load here
#define volatile(...) v = *p
#include "kernels/hy41_bf16_gemm.cu"
#undef asm
#undef volatile
using namespace hy41;

static uint32_t seed = 1;
static __nv_bfloat16 rnd() { seed = seed * 1664525u + 1013904223u; return __float2bfloat16_rn((static_cast<int>(seed >> 16) - 32768) / 32768.0f); }

int main() {
    constexpr int N = 61, K = 1024;
    std::vector<uint4> x(16 * K / 8), w(N * K / 8);      // uint4 = 8 BF16
    for (auto* v : {&x, &w})
        for (size_t i = 0; i < v->size() * 8; ++i) reinterpret_cast<__nv_bfloat16*>(v->data())[i] = rnd();
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.data());
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w.data());
    int bad = 0;
    for (int M = 2; M <= 16; ++M) {
        std::vector<float> all(M * N, 0.0f), one(N);
        kernels::launch_bf16_linear_f32_out(xb, wb, all.data(), M, N, K, nullptr, nullptr);
        int wrong = 0;
        for (int m = 0; m < M; ++m) {
            kernels::launch_bf16_linear_f32_out(xb + m * K, wb, one.data(), 1, N, K, nullptr, nullptr);
            wrong += std::memcmp(one.data(), &all[m * N], N * sizeof(float)) != 0;
        }
        if (wrong) { std::printf("WRONG: %d rows together: %d differ from the same row alone\n", M, wrong); ++bad; }
    }
    std::printf(bad ? "%d WRONG\n" : "ALL RIGHT\n", bad);
    return bad != 0;
}
