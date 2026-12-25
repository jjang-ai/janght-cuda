// JANGHT LatentMoE kernels for Hy4.1-flash, on random weights (no model needed):
//   1. M = 1 against a CPU FP64 oracle, at 1x/2x/4x widths and several formats
//   2. M = 2..64 equal to M = 1 bit for bit, row by row (greedy verify depends on it)
//   3. the same from a captured CUDA Graph, which is how the engine runs it
//   4. prefill (M > 64) against the exact path: a 4-bit approximation, so cosine only
//   5. time per layer next to the NVFP4 kernels
// Exits non-zero on the first kind of failure it finds, after printing all of them.
//
//   ./test_janght_moe [--quick]     --quick: 1x width, 3-bit only

#include "hy41_janght.h"
#include "hy41_kernels.h"
#include "hy41_weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hy41;

namespace {

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2); } } while (0)

constexpr int kExperts = 64;                              // experts with weights
constexpr int kFirst   = kNumRoutedExperts - kExperts;    // the last ones, so high ids are used
constexpr int kMaxM    = 4096;

int g_failures = 0;

struct Case {
    int  tp;
    int  gu_x2;      // gate/up rate
    bool dn_jangh;
    int  dn_rate;    // bits_x2, or JANGH bits
    int  n_out;      // outlier columns on all three
    bool cs;         // per-expert column scales on all three
};

template <typename T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Host copy of one projection plus its device view
struct Proj {
    std::vector<uint32_t> packed;
    std::vector<float>    scale, su, cs;
    std::vector<__half>   scale_h, wout;
    std::vector<int32_t>  ocol;
    ExpertProjWeights     w;
    std::vector<void*>    own;

    template <typename T> const T* put(const std::vector<T>& v, size_t per_expert) {
        T* p = upload(v);
        own.push_back(p);
        return p - static_cast<ptrdiff_t>(kFirst) * static_cast<ptrdiff_t>(per_expert); // indexed by expert id
    }
    void release() { for (void* p : own) cudaFree(p); own.clear(); }
};

void make_proj(Proj& p, std::mt19937& rng, int N, int K, bool jangh, int rate, int n_out, bool cs, const Proj* share) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ExpertProjWeights& w = p.w;
    w.scheme = jangh ? ExpertScheme::Jangh : ExpertScheme::Jangt;
    w.E = kNumRoutedExperts; w.N = N; w.K = K;
    const int W = static_cast<int>(jangh ? jangh_words_for_k(K, rate) : jangt_words_for_k(K, rate));
    p.packed.resize(static_cast<size_t>(kExperts) * N * W);
    for (auto& v : p.packed) v = rng();
    p.scale.resize(static_cast<size_t>(kExperts) * N);
    p.scale_h.resize(p.scale.size());
    for (size_t i = 0; i < p.scale.size(); ++i) {
        p.scale[i]   = 0.02f + 0.01f * std::fabs(nd(rng));
        p.scale_h[i] = __float2half(p.scale[i]);
    }
    if (jangh) {
        w.jh_bits = rate; w.W = W;
        w.tq2_packed = p.put(p.packed, static_cast<size_t>(N) * W);
        w.tq2_scales = p.put(p.scale_h, N);
        return;
    }
    w.bits_x2 = rate; w.W = W; w.n_out = n_out;
    if (share) {
        p.su = share->su; p.cs = share->cs; p.ocol = share->ocol;
    } else {
        p.su.resize(K);
        for (auto& v : p.su) v = (rng() & 1u) ? 1.0f : -1.0f;
        if (cs) {
            p.cs.resize(static_cast<size_t>(kExperts) * K);
            for (auto& v : p.cs) v = 0.8f + 0.2f * std::fabs(nd(rng));
        }
        if (n_out) {
            p.ocol.resize(static_cast<size_t>(kExperts) * n_out);
            for (int e = 0; e < kExperts; ++e)
                for (int j = 0; j < n_out; ++j) p.ocol[e * n_out + j] = (j == 1 && e % 3 == 0) ? -1 : (e * 17 + j * 97) % K;
        }
    }
    w.jt_packed = p.put(p.packed, static_cast<size_t>(N) * W);
    w.jt_scale  = p.put(p.scale, N);
    w.jt_su     = upload(p.su);
    p.own.push_back(const_cast<float*>(w.jt_su));
    if (!p.cs.empty()) w.jt_cs = p.put(p.cs, K);
    if (n_out) {
        p.wout.resize(static_cast<size_t>(kExperts) * N * n_out);
        for (auto& v : p.wout) v = __float2half(0.05f * nd(rng));
        w.jt_ocol = p.put(p.ocol, n_out);
        w.jt_wout = p.put(p.wout, static_cast<size_t>(N) * n_out);
    }
}

void fwht(std::vector<double>& v, int blk) {
    const double inv = 1.0 / std::sqrt(static_cast<double>(blk));
    for (size_t base = 0; base < v.size(); base += blk) {
        for (int len = 1; len < blk; len <<= 1)
            for (int i = 0; i < blk; i += len << 1)
                for (int j = 0; j < len; ++j) {
                    const double a = v[base + i + j], b = v[base + i + j + len];
                    v[base + i + j] = a + b;
                    v[base + i + j + len] = a - b;
                }
        for (int i = 0; i < blk; ++i) v[base + i] *= inv;
    }
}

// Rows [0, rows) of expert `e` times x, in FP64
std::vector<double> cpu_expert(const Proj& p, int e, const std::vector<double>& x, int rows) {
    const ExpertProjWeights& w = p.w;
    const int K = w.K;
    std::vector<double> xr(x), y(rows), wt(K);
    if (w.scheme == ExpertScheme::Jangh) {
        float lv[16];
        fill_jangh_levels(w.jh_bits, lv);
        fwht(xr, 32);
        for (int n = 0; n < rows; ++n) {
            const uint32_t* r = &p.packed[(static_cast<size_t>(e) * w.N + n) * w.W];
            double dot = 0.0;
            for (int k = 0; k < K; ++k) {
                const uint32_t bit = static_cast<uint32_t>(k * w.jh_bits), sh = bit & 31u;
                uint32_t q = r[bit >> 5] >> sh;
                if (sh + w.jh_bits > 32u) q |= r[(bit >> 5) + 1] << (32u - sh);
                dot += xr[k] * lv[q & ((1u << w.jh_bits) - 1u)];
            }
            y[n] = dot * __half2float(p.scale_h[static_cast<size_t>(e) * w.N + n]);
        }
        return y;
    }
    const JangtRateInfo& ri = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(w.bits_x2))];
    float mu0, mu1, is0, is1;
    std::memcpy(&mu0, &ri.mu0_bits, 4); std::memcpy(&mu1, &ri.mu1_bits, 4);
    std::memcpy(&is0, &ri.inv_sd0_bits, 4); std::memcpy(&is1, &ri.inv_sd1_bits, 4);
    const int32_t* oc = w.n_out ? &p.ocol[static_cast<size_t>(e) * w.n_out] : nullptr;
    for (int k = 0; k < K; ++k) xr[k] *= p.su[k] * (p.cs.empty() ? 1.0 : static_cast<double>(p.cs[static_cast<size_t>(e) * K + k]));
    for (int j = 0; j < w.n_out; ++j) if (oc[j] >= 0) xr[oc[j]] = 0.0;
    fwht(xr, 128);
    for (int n = 0; n < rows; ++n) {
        const uint32_t* r = &p.packed[(static_cast<size_t>(e) * w.N + n) * w.W];
        double dot = 0.0;
        for (int t = 0; t < K / 2; ++t) {
            const uint32_t bit = jangt_pair_bit(static_cast<uint32_t>(t), ri.bits_x2), sh = bit & 31u;
            uint32_t st = r[bit >> 5] >> sh;
            if (sh + 12u > 32u) st |= r[(bit >> 5) + 1] << (32u - sh);
            const uint32_t pat = (((st & 4095u) * ri.mult) & kJangtMask) | kJangtOrb;
            __half2 h;
            std::memcpy(static_cast<void*>(&h), &pat, 4);
            const float2 f = __half22float2(h);
            dot += xr[2 * t] * (static_cast<double>(f.x) - mu0) * is0 + xr[2 * t + 1] * (static_cast<double>(f.y) - mu1) * is1;
        }
        y[n] = dot * p.scale[static_cast<size_t>(e) * w.N + n];
        for (int j = 0; j < w.n_out; ++j)
            if (oc[j] >= 0) y[n] += x[oc[j]] * __half2float(p.wout[(static_cast<size_t>(e) * w.N + n) * w.n_out + j]);
    }
    return y;
}

double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return ab / std::sqrt(aa * bb + 1e-300);
}

void report(const char* what, bool ok, const char* detail) {
    std::printf("    %-34s %s  %s\n", what, ok ? "PASS" : "FAIL", detail);
    if (!ok) ++g_failures;
}

template <typename F> double time_ms(F&& run, int iters) {
    for (int i = 0; i < 3; ++i) run();
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) run();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}

// Inputs for kMaxM rows; every row picks 16 different experts
struct Inputs {
    std::vector<__nv_bfloat16> x;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    int32_t* d_ids = nullptr;
    float*   d_wts = nullptr;
};

Inputs make_inputs(std::mt19937& rng) {
    Inputs in;
    std::normal_distribution<float> nd(0.0f, 0.25f);
    in.x.resize(static_cast<size_t>(kMaxM) * kLatentDim);
    for (auto& v : in.x) v = __float2bfloat16(nd(rng));
    std::vector<int32_t> perm(kExperts);
    for (int e = 0; e < kExperts; ++e) perm[e] = kFirst + e;
    for (int m = 0; m < kMaxM; ++m) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < kTopK; ++k) {
            in.ids.push_back(perm[k]);
            in.wts.push_back(0.02f + 0.1f * static_cast<float>(rng() % 1000) / 1000.0f);
        }
    }
    in.d_x = upload(in.x); in.d_ids = upload(in.ids); in.d_wts = upload(in.wts);
    CK(cudaMalloc(&in.d_y, in.x.size() * 2));
    return in;
}

void run_case(const Case& c, Inputs& in) {
    const int loc = kMoeInter / c.tp;
    std::printf("  %dx  gate/up %.1f bit, down %s %.1f bit, outliers %d, column scales %s\n", c.tp, c.gu_x2 * 0.5,
                c.dn_jangh ? "JANGH" : "JANGT", c.dn_jangh ? c.dn_rate : c.dn_rate * 0.5, c.n_out, c.cs ? "yes" : "no");
    std::mt19937 rng(static_cast<uint32_t>(c.tp * 1000 + c.gu_x2 * 10 + c.dn_rate));
    Proj g, u, d;
    make_proj(g, rng, loc, kLatentDim, false, c.gu_x2, c.n_out, c.cs, nullptr);
    make_proj(u, rng, loc, kLatentDim, false, c.gu_x2, c.n_out, c.cs, &g);
    make_proj(d, rng, kLatentDim, loc, c.dn_jangh, c.dn_rate, c.dn_jangh ? 0 : c.n_out, c.cs && !c.dn_jangh, nullptr);
    kernels::JanghtMoeScratch sc;
    sc.init(kMaxM, loc);

    auto launch = [&](int m0, int M) {
        const size_t o = static_cast<size_t>(m0);
        kernels::launch_janght_latent_moe(in.d_x + o * kLatentDim, in.d_ids + o * kTopK, in.d_wts + o * kTopK,
                                          g.w, u.w, d.w, in.d_y + o * kLatentDim, sc, M, kSwigluLimit, nullptr);
    };
    auto fetch = [&](int M) {
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> y(static_cast<size_t>(M) * kLatentDim);
        CK(cudaMemcpy(y.data(), in.d_y, y.size() * 2, cudaMemcpyDeviceToHost));
        return y;
    };
    auto clear = [&]() { CK(cudaMemset(in.d_y, 0xFF, static_cast<size_t>(kMaxM) * kLatentDim * 2)); };
    auto diffs = [&](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, int M) {
        const uint16_t* pa = reinterpret_cast<const uint16_t*>(a.data());
        const uint16_t* pb = reinterpret_cast<const uint16_t*>(b.data());
        int n = 0;
        for (size_t i = 0; i < static_cast<size_t>(M) * kLatentDim; ++i) n += pa[i] != pb[i];
        return n;
    };
    char msg[160];

    // Every row on its own is the reference for the rest
    constexpr int kRef = 256;
    clear();
    for (int m = 0; m < kRef; ++m) launch(m, 1);
    const std::vector<__nv_bfloat16> ref = fetch(kRef);

    // 1. row 0 against FP64
    {
        std::vector<double> x(kLatentDim), cpu(kLatentDim, 0.0), gpu(kLatentDim);
        for (int k = 0; k < kLatentDim; ++k) x[k] = __bfloat162float(in.x[k]);
        for (int k = 0; k < kTopK; ++k) {
            const int e = in.ids[k] - kFirst;
            std::vector<double> gv = cpu_expert(g, e, x, loc), uv = cpu_expert(u, e, x, loc), mid(loc);
            for (int n = 0; n < loc; ++n) {
                const double a = std::min<double>(gv[n], kSwigluLimit);
                const double b = std::max<double>(-kSwigluLimit, std::min<double>(uv[n], kSwigluLimit));
                mid[n] = a / (1.0 + std::exp(-a)) * b;
            }
            const std::vector<double> y = cpu_expert(d, e, mid, kLatentDim);
            for (int n = 0; n < kLatentDim; ++n) cpu[n] += y[n] * in.wts[k];
        }
        double err = 0.0, mag = 0.0;
        for (int n = 0; n < kLatentDim; ++n) {
            gpu[n] = __bfloat162float(ref[n]);
            err += (gpu[n] - cpu[n]) * (gpu[n] - cpu[n]);
            mag += cpu[n] * cpu[n];
        }
        const double cos = cosine(gpu, cpu), rel = std::sqrt(err / (mag + 1e-300));
        std::snprintf(msg, sizeof msg, "cosine %.6f, relative error %.4f", cos, rel);
        report("1 row against CPU FP64", cos > 0.9995 && rel < 0.03, msg);
    }

    // 2. grouped steps
    int bad = 0, first = 0;
    for (int M : {2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 24, 32, 33, 48, 64}) {
        clear();
        launch(0, M);
        const int n = diffs(fetch(M), ref, M);
        if (n && !first) first = M;
        bad += n;
    }
    std::snprintf(msg, sizeof msg, bad ? "%d values differ, first at %d rows" : "%d values differ", bad, first);
    report("2 to 64 rows equal 1 row", bad == 0, msg);

    // 3. captured graph
    for (int M : {1, 6}) {
        cudaStream_t s;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamCreate(&s));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        kernels::launch_janght_latent_moe(in.d_x, in.d_ids, in.d_wts, g.w, u.w, d.w, in.d_y, sc, M, kSwigluLimit, s);
        CK(cudaStreamEndCapture(s, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        int n = 0;
        for (int rep = 0; rep < 3; ++rep) {
            clear();
            CK(cudaGraphLaunch(exec, s));
            CK(cudaStreamSynchronize(s));
            n += diffs(fetch(M), ref, M);
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(s);
        std::snprintf(msg, sizeof msg, "%d rows, 3 launches, %d values differ", M, n);
        report("CUDA Graph", n == 0, msg);
    }

    // 4. prefill, first kRef rows
    for (int M : {65, 200, 256, 1024, kMaxM}) {
        clear();
        launch(0, M);
        const int rows = std::min(M, kRef);
        const std::vector<__nv_bfloat16> y = fetch(rows);
        double worst = 1.0, sum = 0.0;
        for (int m = 0; m < rows; ++m) {
            std::vector<double> a(kLatentDim), b(kLatentDim);
            for (int n = 0; n < kLatentDim; ++n) {
                a[n] = __bfloat162float(y[static_cast<size_t>(m) * kLatentDim + n]);
                b[n] = __bfloat162float(ref[static_cast<size_t>(m) * kLatentDim + n]);
            }
            const double cs = cosine(a, b);
            sum += cs;
            if (!(cs >= worst)) worst = cs; // also catches NaN
        }
        std::snprintf(msg, sizeof msg, "%4d rows, cosine to exact: mean %.5f, worst %.5f", M, sum / rows, worst);
        report("prefill", worst > 0.95, msg);
    }

    // 5. time
    std::printf("    ms per layer:");
    for (int M : {1, 2, 4, 6, 8, 1024, kMaxM})
        std::printf("  M=%d %.4f", M, time_ms([&]() { launch(0, M); }, M <= 64 ? 200 : 10));
    std::printf("\n");
    sc.destroy();
    g.release(); u.release(); d.release();
}

// NVFP4 at the same shapes on the same routes, for the time only (weights are random bytes)
void time_nvfp4(int tp, Inputs& in) {
    const int loc = kMoeInter / tp;
    const size_t routes = static_cast<size_t>(kMaxM) * kTopK, act_k = std::max(kLatentDim, loc);
    kernels::Nvfp4MoeScratch sc;
    std::vector<void*> own;
    auto alloc = [&](auto*& p, size_t n) { CK(cudaMalloc(&p, n * sizeof(*p))); own.push_back(p); };
    alloc(sc.d_mid, routes * loc);
    alloc(sc.d_exp_counts, kNumRoutedExperts);
    alloc(sc.d_exp_offsets, kNumRoutedExperts + 1);
    alloc(sc.d_sorted_pairs, routes);
    alloc(sc.d_active_exps, kNumRoutedExperts);
    alloc(sc.d_num_active, 1);
    alloc(sc.d_act_fp4, routes * (act_k / 2));
    alloc(sc.d_act_sf, routes * (act_k / 16));
    alloc(sc.d_act_row_s2, routes);
    alloc(sc.d_out_f32, static_cast<size_t>(kMaxM) * kLatentDim);
    alloc(sc.d_pair_out, static_cast<size_t>(64) * kTopK * kLatentDim);
    auto weights = [&](size_t per_expert, bool scales) {
        std::vector<uint8_t> h(per_expert * kExperts);
        std::mt19937 rng(5);
        for (auto& v : h) v = scales ? 0x40 : static_cast<uint8_t>(rng());
        uint8_t* p = upload(h);
        own.push_back(p);
        return p - static_cast<ptrdiff_t>(kFirst) * static_cast<ptrdiff_t>(per_expert);
    };
    const uint8_t* gu_w = weights(static_cast<size_t>(2) * loc * (kLatentDim / 2), false);
    const uint8_t* gu_s = weights(static_cast<size_t>(2) * loc * (kLatentDim / 16), true);
    const uint8_t* dn_w = weights(static_cast<size_t>(kLatentDim) * (loc / 2), false);
    const uint8_t* dn_s = weights(static_cast<size_t>(kLatentDim) * (loc / 16), true);
    float* s2 = upload(std::vector<float>(kNumRoutedExperts, 0.01f));
    own.push_back(s2);
    std::printf("  %dx  NVFP4\n    ms per layer:", tp);
    for (int M : {1, 2, 4, 6, 8, 1024, kMaxM})
        std::printf("  M=%d %.4f", M, time_ms([&]() {
            kernels::launch_nvfp4_latent_moe(in.d_x, in.d_ids, in.d_wts, gu_w, gu_s, s2, s2, dn_w, dn_s, s2,
                                             in.d_y, sc, M, loc, kSwigluLimit, nullptr);
        }, M <= 64 ? 200 : 10));
    std::printf("\n");
    CK(cudaDeviceSynchronize());
    for (void* p : own) cudaFree(p);
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);
    std::mt19937 rng(41);
    Inputs in = make_inputs(rng);

    std::vector<Case> cases = {{1, 6, false, 6, 0, false}};
    if (!quick) {
        cases.insert(cases.end(), {
            {2, 6, false, 6, 0, false}, {4, 6, false, 6, 0, false},
            {1, 5, false, 5, 0, false}, {1, 4, false, 4, 0, false}, {1, 3, false, 3, 0, false}, {1, 2, false, 2, 0, false},
            {2, 5, false, 3, 0, false}, {4, 3, false, 5, 0, false}, {4, 2, false, 2, 0, false},
            {1, 6, false, 6, 4, true},  {2, 3, false, 5, 4, true},  {4, 4, false, 4, 8, true},
            {1, 6, true, 4, 0, false},  {2, 6, true, 3, 0, false},  {4, 4, true, 2, 0, false},
        });
    }
    for (const Case& c : cases) run_case(c, in);
    for (int tp : {1, 2, 4}) if (tp == 1 || !quick) time_nvfp4(tp, in);
    std::printf("%s\n", g_failures ? "FAILED" : "ALL PASS");
    return g_failures ? 1 : 0;
}
