#pragma once
// ============================================================================
// hy41_sampling.h — temperature / top-k / top-p sampling and speculative acceptance (host side)
//
// A drafted token x ~ q is kept with probability min(1, p(x) / q(x)); a refused one is replaced by
// a draw from max(0, p - q), renormalized. The output then follows p, the same distribution as
// plain sampling, provided p and q are the ones really in use, filters included.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace hy41 {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float rand_u01(uint64_t& rng) {
    return static_cast<float>((splitmix64(rng) >> 40) * (1.0 / 16777216.0));
}

// The distribution tokens are drawn from: softmax at `temperature` (> 0), cut to top_k / top_p
inline void sampling_probs(const float* logits, int vocab, float temperature, int top_k, float top_p, float* probs) {
    const float inv_t = 1.0f / temperature;
    const float mx = *std::max_element(logits, logits + vocab);
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        probs[i] = std::exp((logits[i] - mx) * inv_t);
        sum += probs[i];
    }
    const float inv_s = static_cast<float>(1.0 / sum);
    for (int i = 0; i < vocab; ++i) probs[i] *= inv_s;

    const bool cut_k = top_k > 0 && top_k < vocab;
    if (!cut_k && top_p >= 0.9999f) return;
    std::vector<int32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    const int keep = cut_k ? top_k : std::min(vocab, 256);
    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(),
                      [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
    std::vector<float> kept;
    float cum = 0.0f;
    for (int i = 0; i < keep; ++i) {
        kept.push_back(probs[idx[i]]);
        cum += kept.back();
        if (cum >= top_p) break;
    }
    std::fill(probs, probs + vocab, 0.0f);
    for (size_t i = 0; i < kept.size(); ++i) probs[idx[i]] = kept[i] / cum;
}

// Draws from non-negative weights that sum to `total`
template <typename Weight>
inline int32_t draw_token(Weight&& weight, int vocab, double total, uint64_t& rng) {
    const double u = rand_u01(rng) * total;
    double c = 0.0;
    int32_t last = 0;
    for (int i = 0; i < vocab; ++i) {
        const double w = weight(i);
        if (w <= 0.0) continue;
        c += w;
        last = i;
        if (u < c) break;
    }
    return last;
}

inline int32_t draw_token(const float* probs, int vocab, uint64_t& rng) {
    return draw_token([&](int i) { return static_cast<double>(probs[i]); }, vocab, 1.0, rng);
}

// True when the drafted token stands; otherwise `out` is its replacement
inline bool accept_draft(const float* p, const float* q, int vocab, int32_t drafted, uint64_t& rng, int32_t& out) {
    out = drafted;
    if (rand_u01(rng) * q[drafted] < p[drafted]) return true;
    auto rest = [&](int i) { return std::max(0.0, static_cast<double>(p[i]) - q[i]); };
    double total = 0.0;
    for (int i = 0; i < vocab; ++i) total += rest(i);
    // p and q equal up to rounding: nothing is left to redraw from
    out = total > 0.0 ? draw_token(rest, vocab, total, rng) : draw_token(p, vocab, rng);
    return false;
}

// repetition_penalty (words of the prompt and the reply), then presence_penalty and frequency_penalty (words of the reply only).
// Works on raw logits, before the temperature, the filters and any logit mask.
class TokenPenalties {
public:
    TokenPenalties(float repetition, float presence, float frequency, const std::vector<int32_t>& prompt)
        : repetition_(repetition), presence_(presence), frequency_(frequency) {
        if (repetition_ != 1.0f) for (int32_t t : prompt) said_[t]; // 0 times in the reply
    }
    void note(int32_t tok) { ++said_[tok]; }
    void apply(float* logits, int vocab) const {
        for (const auto& [tok, times] : said_) {
            if (tok < 0 || tok >= vocab) continue;
            float& l = logits[tok];
            if (repetition_ != 1.0f) l = l > 0.0f ? l / repetition_ : l * repetition_;
            if (times > 0) l -= presence_ + frequency_ * static_cast<float>(times);
        }
    }
private:
    float repetition_, presence_, frequency_;
    std::unordered_map<int32_t, int> said_; // word -> times in the reply
};

} // namespace hy41
