#pragma once
// ============================================================================
// hy41_logprobs.h — word probabilities on fixed text, and how far one pack's differ from another's
//
// A reference file holds, for every scored position, the kLpTop most likely tokens with their
// log-probabilities, the probability left over, and the log-probability of the token that really
// followed. A second pack reads the same tokens and is compared at each position.
//
// KL uses the reference's top tokens plus one bucket for all the others, so it is a slight
// underestimate of the full KL. No CUDA here: tests/test_logprobs.cpp runs on any machine.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace hy41 {

inline constexpr int      kLpTop   = 256;
inline constexpr uint64_t kLpMagic = 0x3130504C31345948ULL; // "HY41LP01"

struct LpPosition {
    int32_t top_id[kLpTop];
    float   top_lp[kLpTop]; // natural log, descending
    float   rest;           // probability of every other token
    float   target_lp;      // log-probability of the token that followed
};

struct LpDoc {
    int32_t context = 0;            // tokens read before the first scored prediction
    std::vector<int32_t> tokens;
    std::vector<LpPosition> pos;    // tokens.size() - 1 - context entries
};

// Log of the summed exponentials
inline double lp_logz(const float* logits, int vocab) {
    const float mx = *std::max_element(logits, logits + vocab);
    double s = 0.0;
    for (int i = 0; i < vocab; ++i) s += std::exp(static_cast<double>(logits[i]) - mx);
    return mx + std::log(s);
}

inline LpPosition lp_summarize(const float* logits, int vocab, int32_t target) {
    LpPosition p{};
    std::vector<int32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + kLpTop, idx.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    const double z = lp_logz(logits, vocab);
    double in = 0.0;
    for (int i = 0; i < kLpTop; ++i) {
        const double lp = logits[idx[i]] - z;
        p.top_id[i] = idx[i];
        p.top_lp[i] = static_cast<float>(lp);
        in += std::exp(lp);
    }
    p.rest = static_cast<float>(std::max(0.0, 1.0 - in));
    p.target_lp = static_cast<float>(logits[target] - z);
    return p;
}

// KL(reference || these logits), in nats
inline double lp_kl(const LpPosition& ref, const float* logits, int vocab) {
    const double z = lp_logz(logits, vocab);
    double kl = 0.0, in = 0.0;
    for (int i = 0; i < kLpTop; ++i) {
        const double lq = logits[ref.top_id[i]] - z;
        kl += std::exp(static_cast<double>(ref.top_lp[i])) * (ref.top_lp[i] - lq);
        in += std::exp(lq);
    }
    if (ref.rest > 1e-6f) kl += ref.rest * std::log(ref.rest / std::max(1.0 - in, 1e-9));
    return kl;
}

struct LpMean {
    double mean = 0.0, stderr_ = 0.0;
};

// Mean over all positions; the error treats each document as one sample, since positions
// inside a document are not independent
inline LpMean lp_mean(const std::vector<double>& sum, const std::vector<double>& count) {
    LpMean m;
    const double n = std::accumulate(count.begin(), count.end(), 0.0);
    if (n <= 0.0) return m;
    m.mean = std::accumulate(sum.begin(), sum.end(), 0.0) / n;
    const size_t docs = sum.size();
    if (docs < 2) { m.stderr_ = NAN; return m; }
    double s = 0.0;
    for (size_t d = 0; d < docs; ++d) s += (sum[d] - m.mean * count[d]) * (sum[d] - m.mean * count[d]);
    m.stderr_ = std::sqrt(s * static_cast<double>(docs) / static_cast<double>(docs - 1)) / n;
    return m;
}

inline bool lp_write(const std::string& path, const std::vector<LpDoc>& docs) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "wb"), std::fclose);
    if (!f) return false;
    auto put = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f.get()) == n; };
    const uint32_t head[2] = {static_cast<uint32_t>(docs.size()), static_cast<uint32_t>(kLpTop)};
    bool ok = put(&kLpMagic, 8) && put(head, sizeof head);
    for (const LpDoc& d : docs) {
        const int32_t h[2] = {static_cast<int32_t>(d.tokens.size()), d.context};
        ok = ok && put(h, sizeof h) && put(d.tokens.data(), d.tokens.size() * 4) &&
             put(d.pos.data(), d.pos.size() * sizeof(LpPosition));
    }
    return ok && std::fflush(f.get()) == 0;
}

inline bool lp_read(const std::string& path, std::vector<LpDoc>& docs) {
    docs.clear();
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!f) return false;
    auto get = [&](void* p, size_t n) { return std::fread(p, 1, n, f.get()) == n; };
    uint64_t magic = 0;
    uint32_t head[2] = {};
    if (!get(&magic, 8) || magic != kLpMagic || !get(head, sizeof head) || head[1] != static_cast<uint32_t>(kLpTop)) return false;
    for (uint32_t i = 0; i < head[0]; ++i) {
        int32_t h[2];
        if (!get(h, sizeof h) || h[0] < 2 || h[0] > (1 << 20) || h[1] < 0 || h[1] > h[0] - 2) return false;
        LpDoc d;
        d.context = h[1];
        d.tokens.resize(static_cast<size_t>(h[0]));
        d.pos.resize(static_cast<size_t>(h[0] - 1 - h[1]));
        if (!get(d.tokens.data(), d.tokens.size() * 4) || !get(d.pos.data(), d.pos.size() * sizeof(LpPosition))) return false;
        docs.push_back(std::move(d));
    }
    return true;
}

} // namespace hy41
