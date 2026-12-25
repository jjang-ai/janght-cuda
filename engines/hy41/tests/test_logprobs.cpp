// CPU checks of hy41_logprobs.h against direct FP64 sums over the whole vocabulary
#include "hy41_logprobs.h"

#include <cstdio>
#include <random>
#include <unistd.h>

using namespace hy41;

static int fails = 0;
static void near(const char* what, double got, double want, double tol) {
    const bool ok = std::fabs(got - want) <= tol;
    std::printf("%-44s %s  %.6g (expected %.6g)\n", what, ok ? "PASS" : "FAIL", got, want);
    fails += !ok;
}

int main() {
    constexpr int V = 5000;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> a(V), b(V);
    for (int i = 0; i < V; ++i) { a[i] = 3.0f * nd(rng) + 200.0f; b[i] = a[i] + 0.2f * nd(rng) - 350.0f; }
    auto probs = [](const std::vector<float>& x) {
        const double mx = *std::max_element(x.begin(), x.end());
        std::vector<double> p;
        double s = 0.0;
        for (float v : x) { p.push_back(std::exp(v - mx)); s += p.back(); }
        for (double& v : p) v /= s;
        return p;
    };
    const std::vector<double> pa = probs(a), pb = probs(b);
    const LpPosition r = lp_summarize(a.data(), V, 123);
    near("target log-probability", r.target_lp, std::log(pa[123]), 1e-5);
    near("top token", r.top_id[0], static_cast<double>(std::max_element(a.begin(), a.end()) - a.begin()), 0);
    std::vector<double> s = pa;
    std::sort(s.rbegin(), s.rend());
    near("log-probability of the 256th", r.top_lp[kLpTop - 1], std::log(s[kLpTop - 1]), 1e-5);
    near("probability left over", r.rest, std::accumulate(s.begin() + kLpTop, s.end(), 0.0), 1e-5);

    double full = 0.0;
    for (int i = 0; i < V; ++i) full += pa[i] * std::log(pa[i] / pb[i]);
    const double kl = lp_kl(r, b.data(), V);
    near("KL of a pack with itself", lp_kl(r, a.data(), V), 0.0, 1e-5);
    near("KL close to the full one", kl, full, 0.1 * full);
    near("KL not above the full one", std::max(kl - full, 0.0), 0.0, 1e-6);

    // Three documents of different length: mean is per token, error is per document
    const LpMean m = lp_mean({10.0, 40.0, 30.0}, {10.0, 20.0, 10.0});
    near("mean", m.mean, 2.0, 1e-12);
    near("standard error", m.stderr_, std::sqrt(200.0 * 1.5) / 40.0, 1e-12);

    LpDoc d;
    d.context = 1;
    d.tokens = {5, 6, 7, 8};
    d.pos = {r, r};
    std::vector<LpDoc> back;
    const std::string path = "/tmp/hy41_test_logprobs.hylp";
    const bool io = lp_write(path, {d, d}) && lp_read(path, back) && back.size() == 2 && back[1].tokens == d.tokens &&
                    back[1].context == 1 && back[1].pos.size() == 2 && back[1].pos[1].target_lp == r.target_lp;
    near("file round trip", io, 1, 0);
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    std::fseek(f, 0, SEEK_END);
    const long len = std::ftell(f);
    std::fclose(f);
    if (truncate(path.c_str(), len - 4) != 0) ++fails;
    near("cut-off file refused", lp_read(path, back), 0, 0);
    std::remove(path.c_str());
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
