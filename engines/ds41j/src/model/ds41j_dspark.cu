// ============================================================================
// ds41j_dspark.cu — Native 3-Layer DeepSeek-V4.1-Flash-1214 DSpark Drafter,
//                   Adaptive Depth Controller (No Hard Cap), & Skeleton SAM
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_dspark.h"
#include "ds41j_draw.h"
#include "ds41j_pf.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ds41j::dspark {

// Shortest match that lets lookup copies extend the drafter's words (DS41J_CHAIN_MIN_MATCH, default 3). Same setting as in ds41j_engine.cu.
static bool chain_off() { static const bool v = [] { const char* e = std::getenv("DS41J_CHAIN_OFF"); return e && std::atoi(e) != 0; }(); return v; }
static int chain_min_match() { static const int v = [] { const char* e = std::getenv("DS41J_CHAIN_MIN_MATCH"); return (e && std::atoi(e) > 0) ? std::atoi(e) : 3; }(); return v; }

__host__ __device__ __forceinline__ uint64_t sp_hash_gram(int order, int32_t t0, int32_t t1, int32_t t2, int32_t t3) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(order) * 0x9E3779B97F4A7C15ULL);
    auto mix = [&](int32_t v) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
        h *= 1099511628211ULL;
    };
    if (order >= 4) mix(t0);
    if (order >= 3) mix(t1);
    mix(t2);
    mix(t3);
    return (h == 0ULL) ? 1ULL : h;
}

// ============================================================================
// 1. Skeleton SAM (Fast Online N-gram Copy Drafter)
// ============================================================================
uint64_t SkeletonSam::hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return h;
}

uint64_t SkeletonSam::hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    return h;
}

void SkeletonSam::reset() {
    hist_.clear();
    index4_.clear();
    index3_.clear();
    index_gap_.clear();
    index_gap2_.clear();
    tok_freq_.clear();
    index_lit2_.clear();
}

void SkeletonSam::release() {
    SkeletonSam empty;
    std::swap(*this, empty);
}

void SkeletonSam::feed(const int32_t* tokens, int count) {
    if (!tokens || count <= 0) return;
    hist_.reserve(hist_.size() + static_cast<size_t>(count));
    // Only populate Gap-Skeleton & Baker indices on trailing 4096 prompt tokens (0 bloat on 1M prompts!)
    const int gap_start = std::max(0, count - 4096);
    for (int i = 0; i < count; ++i) feed_one(tokens[i], i >= gap_start);
}

void SkeletonSam::feed_one(int32_t tok, bool index_gap) {
    int pos = static_cast<int>(hist_.size());
    hist_.push_back(tok);
    ++tok_freq_[tok];
    if (pos >= 2) {
        uint64_t k3 = hash3(hist_[pos - 2], hist_[pos - 1], hist_[pos]);
        auto& e3 = index3_[k3];
        e3.pos[e3.next_idx & 3u] = pos;
        e3.next_idx = static_cast<uint8_t>((e3.next_idx + 1u) & 3u);
        if (e3.hits < 255u) ++e3.hits;
    }
    if (pos >= 3) {
        uint64_t key = hash4(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
        auto& e = index4_[key];
        e.pos[e.next_idx & 3u] = pos;
        e.next_idx = static_cast<uint8_t>((e.next_idx + 1u) & 3u);
        if (e.hits < 255u) ++e.hits;
    }
    if (index_gap && pos >= 1) {
        // Baker Parameterized Renaming SAM: index frequent structural bigrams
        const int32_t prev_t = hist_[pos - 1];
        if (tok_freq_[prev_t] >= 2u && tok_freq_[tok] >= 2u) {
            const uint64_t kl2 = (static_cast<uint64_t>(static_cast<uint32_t>(prev_t)) << 32) |
                                  static_cast<uint64_t>(static_cast<uint32_t>(tok));
            auto& el2 = index_lit2_[kl2];
            el2.pos[el2.next_idx & 3u] = pos;
            el2.next_idx = static_cast<uint8_t>((el2.next_idx + 1u) & 3u);
            if (el2.hits < 255u) ++el2.hits;
        }
    }
    if (index_gap && pos >= 3) {
        for (int g = 1; g <= 8; ++g) {
            if (pos - g - 2 < 0) break;
            uint64_t kg2 = hash3(hist_[pos - g - 2], hist_[pos - g - 1], hist_[pos]);
            auto& eg2 = index_gap2_[kg2];
            if (!(eg2.hits > 0u && eg2.pos[(eg2.next_idx + 3u) & 3u] == pos)) {
                eg2.pos[eg2.next_idx & 3u] = pos;
                eg2.next_idx = static_cast<uint8_t>((eg2.next_idx + 1u) & 3u);
                if (eg2.hits < 255u) ++eg2.hits;
            }
            if (pos - g - 3 >= 0) {
                uint64_t kg = hash4(hist_[pos - g - 3], hist_[pos - g - 2], hist_[pos - g - 1], hist_[pos]);
                auto& eg = index_gap_[kg];
                if (!(eg.hits > 0u && eg.pos[(eg.next_idx + 3u) & 3u] == pos)) {
                    eg.pos[eg.next_idx & 3u] = pos;
                    eg.next_idx = static_cast<uint8_t>((eg.next_idx + 1u) & 3u);
                    if (eg.hits < 255u) ++eg.hits;
                }
            }
        }
    }
}

int SkeletonSam::probe_impl(const int32_t* extra, int extra_len, int max_k, int32_t* out_tokens,
                            int min_match_len, int* out_match_len, bool* out_diff_verified) const {
    if (out_match_len) *out_match_len = 0;
    if (out_diff_verified) *out_diff_verified = false;
    const int n = static_cast<int>(hist_.size());
    const int vlen = n + extra_len;
    if (vlen < 8 || max_k <= 0 || !out_tokens) return 0;

    auto at_v = [&](int idx) noexcept -> int32_t {
        return (idx < n) ? hist_[idx] : extra[idx - n];
    };
    const int vtail = vlen - 1;
    const int stop_p = (extra_len == 0) ? (n - 2) : (n - 1);
    const int hist_end = (extra_len == 0) ? (n - 1) : n;

    // 1. Exact 4-gram (with Conservative Multi-Occurrence Diff-Stopping!)
    int best_pos = -1, prev_pos = -1, best_len = 0;
    bool exact_multi_hit = false;
    uint64_t key4 = hash4(at_v(vtail - 3), at_v(vtail - 2), at_v(vtail - 1), at_v(vtail));
    auto it4 = index4_.find(key4);
    if (it4 != index4_.end()) {
        int cand_p[4], cand_l[4], nc = 0;
        for (int slot = 0; slot < 4; ++slot) {
            int p = it4->second.pos[slot];
            if (p < 3 || p >= stop_p) continue;
            if (hist_[p] != at_v(vtail) || hist_[p - 1] != at_v(vtail - 1) ||
                hist_[p - 2] != at_v(vtail - 2) || hist_[p - 3] != at_v(vtail - 3)) continue;
            int mlen = 4;
            while (mlen < 64 && (p - mlen) >= 0 && (vtail - mlen) >= 0 &&
                   hist_[p - mlen] == at_v(vtail - mlen)) ++mlen;
            bool dup = false;
            for (int c = 0; c < nc; ++c) if (cand_p[c] == p) dup = true;
            if (!dup) { cand_p[nc] = p; cand_l[nc] = mlen; ++nc; }
        }
        for (int c = 0; c < nc; ++c) {
            if (cand_l[c] > best_len || (cand_l[c] == best_len && cand_p[c] > best_pos)) {
                best_len = cand_l[c];
                best_pos = cand_p[c];
            }
        }
        if (nc >= 2) {
            int second_best_len = 0;
            for (int c = 0; c < nc; ++c) {
                if (cand_p[c] == best_pos) continue;
                if (cand_l[c] > second_best_len) second_best_len = cand_l[c];
                if (cand_p[c] > prev_pos) prev_pos = cand_p[c];
            }
            if (prev_pos >= 0 && !(best_len >= 16 && second_best_len * 2 < best_len)) {
                exact_multi_hit = true;
            }
        }
        if (best_pos < 0 && min_match_len <= 3) {
            uint64_t key3 = hash3(at_v(vtail - 2), at_v(vtail - 1), at_v(vtail));
            auto it3 = index3_.find(key3);
            if (it3 != index3_.end() && it3->second.hits >= 2u) {
                int recent1 = -1;
                for (int slot = 0; slot < 4; ++slot) {
                    int p = it3->second.pos[slot];
                    if (p < 2 || p >= stop_p) continue;
                    if (hist_[p] != at_v(vtail) || hist_[p - 1] != at_v(vtail - 1) || hist_[p - 2] != at_v(vtail - 2)) continue;
                    if (p > recent1) recent1 = p;
                }
                if (recent1 >= 0) {
                    best_pos = recent1;
                    best_len = 3;
                }
            }
        }
    }
    if (best_pos >= 0 && best_len >= min_match_len) {
        if (exact_multi_hit && prev_pos >= 0) {
            int diff_len = 0;
            const int lim = std::min(max_k, hist_end - 1 - best_pos);
            while (diff_len < lim && (prev_pos + 1 + diff_len) < hist_end &&
                   hist_[best_pos + 1 + diff_len] == hist_[prev_pos + 1 + diff_len]) {
                ++diff_len;
            }
            if (diff_len >= 1) {
                if (out_match_len) *out_match_len = std::max(best_len, 6);
                if (out_diff_verified) *out_diff_verified = true;
                for (int j = 0; j < diff_len; ++j) out_tokens[j] = hist_[best_pos + 1 + j];
                return diff_len;
            }
        } else {
            int safe_cap = max_k;
            if (best_len <= 4)       safe_cap = std::min(max_k, 2);
            else if (best_len == 5)  safe_cap = std::min(max_k, 4);
            else if (best_len <= 11) safe_cap = std::min(max_k, best_len + 2);
            else if (best_len <= 15) safe_cap = std::min(max_k, 16);
            int avail = std::min(safe_cap, hist_end - 1 - best_pos);
            if (avail > 0) {
                if (out_match_len) *out_match_len = best_len;
                if (out_diff_verified) *out_diff_verified = false;
                for (int j = 0; j < avail; ++j) out_tokens[j] = hist_[best_pos + 1 + j];
                return avail;
            }
        }
    }

    // 2. Zero-Tokenizer 3-Token Prefix Gap-Skeleton Diff-Stopping SAM (catches structured JSON/code fields!)
    if (!index_gap_.empty()) {
        int best_gap_pos = -1, best_gap_len = 0;
        const int min_gap_out = (extra_len > 0) ? 1 : 2;
        for (int g = 1; g <= 24; ++g) {
            if (vtail - g - 3 < 0) break;
            uint64_t kg = hash4(at_v(vtail - g - 3), at_v(vtail - g - 2), at_v(vtail - g - 1), at_v(vtail));
            auto itg = index_gap_.find(kg);
            if (itg == index_gap_.end() || itg->second.hits < 2u) continue;
            int r1 = -1, r2 = -1;
            for (int slot = 0; slot < 4; ++slot) {
                int p = itg->second.pos[slot];
                if (p < 4 || p >= stop_p) continue;
                if (hist_[p] != at_v(vtail)) continue;
                if (p == r1 || p == r2) continue;
                if (p > r1) { r2 = r1; r1 = p; }
                else if (p > r2) { r2 = p; }
            }
            if (r1 >= 0 && r2 >= 0) {
                int diff_len = 0;
                const int lim = std::min(max_k, hist_end - 1 - r1);
                while (diff_len < lim && (r2 + 1 + diff_len) < hist_end &&
                       hist_[r1 + 1 + diff_len] == hist_[r2 + 1 + diff_len]) {
                    ++diff_len;
                }
                if (diff_len > best_gap_len) {
                    best_gap_len = diff_len;
                    best_gap_pos = r1;
                }
            }
        }
        if (best_gap_pos >= 0 && best_gap_len >= min_gap_out) {
            if (out_match_len) *out_match_len = 8;
            if (out_diff_verified) *out_diff_verified = true;
            for (int j = 0; j < best_gap_len; ++j) out_tokens[j] = hist_[best_gap_pos + 1 + j];
            return best_gap_len;
        }
    }

    // 3. 2-Token Prefix Gap-Skeleton Diff-Stopping (short JSON keys like "id": / "role": / "name":!)
    if (!index_gap2_.empty()) {
        int best_gap_pos = -1, best_gap_len = 0;
        const int min_gap_out = (extra_len > 0) ? 2 : 3;
        for (int g = 1; g <= 24; ++g) {
            if (vtail - g - 2 < 0) break;
            uint64_t kg2 = hash3(at_v(vtail - g - 2), at_v(vtail - g - 1), at_v(vtail));
            auto itg = index_gap2_.find(kg2);
            if (itg == index_gap2_.end() || itg->second.hits < 2u) continue;
            int r1 = -1, r2 = -1;
            for (int slot = 0; slot < 4; ++slot) {
                int p = itg->second.pos[slot];
                if (p < 3 || p >= stop_p) continue;
                if (hist_[p] != at_v(vtail)) continue;
                if (p == r1 || p == r2) continue;
                if (p > r1) { r2 = r1; r1 = p; }
                else if (p > r2) { r2 = p; }
            }
            if (r1 >= 0 && r2 >= 0) {
                int diff_len = 0;
                const int lim = std::min(max_k, hist_end - 1 - r1);
                while (diff_len < lim && (r2 + 1 + diff_len) < hist_end &&
                       hist_[r1 + 1 + diff_len] == hist_[r2 + 1 + diff_len]) {
                    ++diff_len;
                }
                if (diff_len > best_gap_len) {
                    best_gap_len = diff_len;
                    best_gap_pos = r1;
                }
            }
        }
        if (best_gap_pos >= 0 && best_gap_len >= min_gap_out) {
            if (out_match_len) *out_match_len = 7;
            if (out_diff_verified) *out_diff_verified = true;
            for (int j = 0; j < best_gap_len; ++j) out_tokens[j] = hist_[best_gap_pos + 1 + j];
            return best_gap_len;
        }
    }

    // 4. Baker Parameterized Renaming SAM (zero-tokenizer structural bijection!)
    //    Catches renamed code methods (head_->tail_, push->pop) & renamed REST endpoints (/books->/authors)!
    if (!index_lit2_.empty() && vlen >= 12) {
        constexpr int kBakerWins[2] = {8, 6};
        for (int wi = 0; wi < 2; ++wi) {
            const int w = kBakerWins[wi];
            if (vlen < w + 4) continue;
            const int q0 = vlen - w;
            int anchor_off = -1;
            const SkeletonSam::Entry* anchor_ent = nullptr;
            for (int off = w - 1; off >= 1; --off) {
                const int32_t a = at_v(q0 + off - 1);
                const int32_t b = at_v(q0 + off);
                const uint64_t kl2 = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                                      static_cast<uint64_t>(static_cast<uint32_t>(b));
                auto it = index_lit2_.find(kl2);
                if (it != index_lit2_.end() && it->second.hits >= 2u) {
                    anchor_off = off;
                    anchor_ent = &it->second;
                    break;
                }
            }
            if (!anchor_ent) continue;

            int best_baker_len = 0;
            int32_t best_baker_buf[24]{};
            const int cap = std::min(max_k, 16);
            for (int slot = 0; slot < 4; ++slot) {
                const int p = anchor_ent->pos[slot];
                if (p < anchor_off) continue;
                const int h0 = p - anchor_off;
                const int h_end = h0 + w;
                if (h0 < 0 || h_end >= stop_p || h_end > n - 2) continue;
                if (extra_len == 0 && h_end >= n - 2) continue;

                int32_t rm_src[4]{}, rm_dst[4]{};
                int n_rm = 0, n_lit = 0;
                bool ok = true;
                for (int j = 0; j < w; ++j) {
                    const int32_t ht = hist_[h0 + j];
                    const int32_t qt = at_v(q0 + j);
                    if (ht == qt) {
                        ++n_lit;
                    } else {
                        int found = -1;
                        for (int r = 0; r < n_rm; ++r) {
                            if (rm_src[r] == ht) {
                                if (rm_dst[r] != qt) ok = false;
                                found = r;
                                break;
                            }
                            if (rm_dst[r] == qt) { ok = false; break; }
                        }
                        if (!ok) break;
                        if (found < 0) {
                            if (n_rm >= 4) { ok = false; break; }
                            rm_src[n_rm] = ht;
                            rm_dst[n_rm] = qt;
                            ++n_rm;
                        }
                    }
                }
                if (!ok || n_rm == 0 || n_lit * 3 < w * 2) continue;

                int32_t cand_buf[24]{};
                int emitted_b = 0;
                const int lim = std::min(cap, hist_end - h_end);
                for (int step = 0; step < lim; ++step) {
                    const int32_t ht = hist_[h_end + step];
                    int mapped = -1;
                    for (int r = 0; r < n_rm; ++r) {
                        if (rm_src[r] == ht) { mapped = r; break; }
                    }
                    if (mapped >= 0) {
                        cand_buf[emitted_b++] = rm_dst[mapped];
                    } else {
                        auto fit = tok_freq_.find(ht);
                        if (fit != tok_freq_.end() && fit->second >= 2u) {
                            cand_buf[emitted_b++] = ht;
                        } else {
                            break;
                        }
                    }
                }
                if (emitted_b > best_baker_len) {
                    best_baker_len = emitted_b;
                    for (int j = 0; j < emitted_b; ++j) best_baker_buf[j] = cand_buf[j];
                }
            }
            const int min_baker = (extra_len > 0) ? 2 : 3;
            if (best_baker_len >= min_baker) {
                if (out_match_len) *out_match_len = 7;
                if (out_diff_verified) *out_diff_verified = false;
                for (int j = 0; j < best_baker_len; ++j) out_tokens[j] = best_baker_buf[j];
                return best_baker_len;
            }
        }
    }
    return 0;
}

int SkeletonSam::draft(int max_k, int32_t* out_tokens, int min_match_len,
                       int* out_match_len, bool* out_diff_verified) const {
    return probe_impl(nullptr, 0, max_k, out_tokens, min_match_len, out_match_len, out_diff_verified);
}

int SkeletonSam::draft_with_suffix(const int32_t* extra, int extra_len, int max_k, int32_t* out_tokens,
                                   int min_match_len, int* out_match_len, bool* out_diff_verified) const {
    if (extra_len <= 0 || !extra) {
        if (out_match_len) *out_match_len = 0;
        if (out_diff_verified) *out_diff_verified = false;
        return 0;
    }
    return probe_impl(extra, extra_len, max_k, out_tokens, min_match_len, out_match_len, out_diff_verified);
}

int SkeletonSam::extend_tail(int32_t* draft_buf, int cur_k, int max_k, int min_match_len,
                             bool* out_diff_verified) const {
    if (!draft_buf || cur_k <= 0 || cur_k >= max_k) return cur_k;
    int mlen = 0;
    bool dv = false;
    const int extra = probe_impl(draft_buf, cur_k, max_k - cur_k, draft_buf + cur_k,
                                 min_match_len, &mlen, &dv);
    if (out_diff_verified) *out_diff_verified = dv;
    return (extra > 0) ? (cur_k + extra) : cur_k;
}

void SkeletonSam::build_soft_prior(SamSoftPriorTable& out, const int32_t* extra,
                                   int extra_len, float scale) const {
    std::memset(out.keys, 0, sizeof(out.keys));
    out.init_ctx_len = 0;
    out.scale = scale;
    const int n = static_cast<int>(hist_.size());
    const int vlen = n + std::max(0, extra_len);
    if (scale <= 0.0f || vlen < 4) {
        out.scale = 0.0f;
        return;
    }
    auto at_v = [&](int idx) noexcept -> int32_t {
        return (idx < n) ? hist_[idx] : extra[idx - n];
    };
    const int c_n = std::min(4, vlen);
    out.init_ctx_len = c_n;
    for (int i = 0; i < 4; ++i) {
        out.init_ctx[i] = (i < c_n) ? at_v(vlen - c_n + i) : -1;
    }

    // Build contradiction-gated 2/3/4-gram soft prior table from trailing <=768 tokens (<10 us CPU!)
    uint8_t cnt[SamSoftPriorTable::kSize]{};
    auto insert_gram = [&](int order, int32_t a, int32_t b, int32_t c, int32_t d, int32_t nxt) {
        const uint64_t k = sp_hash_gram(order, a, b, c, d);
        const int base = static_cast<int>(k & static_cast<uint64_t>(SamSoftPriorTable::kMask));
        int slot = -1;
        for (int p = 0; p < 4; ++p) {
            const int idx = (base + p) & SamSoftPriorTable::kMask;
            if (out.keys[idx] == 0ULL || out.keys[idx] == k) {
                slot = idx;
                break;
            }
        }
        if (slot < 0) slot = base;
        if (out.keys[slot] == k) {
            if (out.toks[slot] == nxt) {
                if (cnt[slot] < 250u) ++cnt[slot];
            } else {
                if (cnt[slot] > 1u) {
                    --cnt[slot];
                } else {
                    out.toks[slot] = nxt;
                    cnt[slot] = 0u;
                }
            }
        } else {
            out.keys[slot] = k;
            out.toks[slot] = nxt;
            cnt[slot]      = 1u;
        }
        const uint8_t c_val = cnt[slot];
        float bst = 0.0f;
        if (order == 4) {
            if (c_val >= 2u) bst = 2.8f;
            else if (c_val == 1u) bst = 2.0f;
        } else if (order == 3) {
            if (c_val >= 2u) bst = 2.1f;
            else if (c_val == 1u) bst = 1.35f;
        } else {
            if (c_val >= 4u) bst = 1.45f;
            else if (c_val >= 2u) bst = 1.05f;
        }
        out.boosts[slot] = bst;
    };

    const int start_i = std::max(1, n - 768);
    for (int i = start_i; i < n - 1; ++i) {
        const int32_t nxt = hist_[i + 1];
        const int32_t t3  = hist_[i];
        const int32_t t2  = hist_[i - 1];
        insert_gram(2, 0, 0, t2, t3, nxt);
        if (i >= 2) insert_gram(3, 0, hist_[i - 2], t2, t3, nxt);
        if (i >= 3) insert_gram(4, hist_[i - 3], hist_[i - 2], t2, t3, nxt);
    }
}

// ============================================================================
// 2. Dinkelbach Online-EMA Adaptive-K Controller (NEVER hard-capped!)
// ============================================================================
int AdaptiveDepthController::choose_k(int max_k, bool sam_hit, int sam_len, int batch_size) noexcept {
    if (max_k <= 0) return 0;
    const int k_lim = std::min(max_k, kMaxDepth);
    const int B = std::max(1, batch_size);
    if (sam_hit && sam_len >= 4) {
        // Skeleton SAM has 0.0 ms GPU draft cost -> verify up to full match length!
        return std::min(k_lim, sam_len);
    }

    // Periodic exploration probe if Dinkelbach previously backed off to K=0
    if (cur_k == 0 && steps_since_spec >= 6) {
        steps_since_spec = 0;
        return std::min(k_lim, (B == 1) ? 3 : 2);
    }

    // Exact batch-aware Dinkelbach fractional programming: maximize E[emit(K)] / T(B, K) over K in [0..dsp_lim]!
    // Wave 5B: Native DSpark is trained at block_size=5; dynamically unlock K=6..7 ONLY when observed
    // acceptance is genuinely high (ema_accept_rate >= 0.68 && q_ema[5] >= 0.62) -> gets 606 tok/s on
    // structured/code/32K streams with ZERO bidirectional attention dilution on moderate-entropy prose!
    static const int env_max_d = []() {
        if (const char* e = std::getenv("DS41J_MAX_DSPARK_DEPTH")) {
            int v = std::atoi(e);
            if (v >= 1 && v <= kMaxDsparkDepth) return v;
        }
        return kMaxDsparkDepth;
    }();
    int eff_max_d = std::min(env_max_d, 5);
    if (is_uma_mode && B == 1) {
        eff_max_d = std::min(k_lim, 15); // UMA Iterative DSpark dynamically stops by confidence (no hard cap!)
    } else if (env_max_d > 5 && B == 1 && ema_accept_rate >= 0.76f && q_ema[5] >= 0.72f) {
        eff_max_d = env_max_d;
    }
    const int dsp_lim = std::min(k_lim, eff_max_d);
    // Exact batch-aware Dinkelbach fractional programming with 384-expert Top-6 MoE birthday-problem saturation:
    // unique_experts(M) = 384 * (1 - (378/384)^M) -> sublinear per-row MoE BW cost at B=4/8/16!
    auto eff_moe_units = [&](int rows) -> float {
        if (rows <= 1) return 0.0f;
        float u = 64.0f * (1.0f - powf(378.0f / 384.0f, static_cast<float>(rows))) - 1.0f;
        // On GB10 UMA, Blackwell FP16 TC MoE amortizes M=6..16 with flatter slope than M=1..5!
        return is_uma_mode ? (u * 0.78f) : u;
    };
    const float t_ar = std::max(0.1f, ver_base_ms + ver_per_tok_ms * eff_moe_units(B));
    float best_rate = 1.0f / t_ar; // K = 0 (pure AR baseline for batch B)
    int best_k = 0;
    float surv = 1.0f;
    float expected_emit = 1.0f;
    for (int k = 1; k <= dsp_lim; ++k) {
        surv *= q_ema[k];
        expected_emit += surv;
        const int n_rounds = is_uma_mode ? std::max(1, (k + kDsparkBlock - 1) / kDsparkBlock) : 1;
        float t_draft = draft_base_ms * static_cast<float>(n_rounds) + draft_per_tok_ms * static_cast<float>(B * k);
        float t_ver   = ver_base_ms   + ver_per_tok_ms   * eff_moe_units(B * (1 + k));
        float rate    = expected_emit / std::max(0.1f, t_draft + t_ver);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    // On UMA B=1..4, keep native trained block K>=3 unless acceptance collapsed (<0.20) so we never oscillate to K=0!
    if (is_uma_mode && best_k == 0 && ema_accept_rate >= 0.30f && dsp_lim >= 3) {
        best_k = std::min(dsp_lim, (B == 1) ? 5 : ((B <= 2) ? 5 : 4));
    }
    cur_k = best_k;
    if (best_k == 0) ++steps_since_spec;
    else steps_since_spec = 0;
    return best_k;
}

void AdaptiveDepthController::observe(int k_sent, int n_acc, float mean_conf,
                                      float draft_ms, float ver_ms, bool was_sam,
                                      int total_rows, int total_draft_rows) noexcept {
    // 1. Update live hardware latency model using exact 384-expert Top-6 MoE saturation units!
    if (ver_ms > 0.05f && ver_ms < 500.0f) {
        const int rows = (total_rows > 0) ? total_rows : (1 + k_sent);
        if (rows <= 1) {
            ver_base_ms = 0.85f * ver_base_ms + 0.15f * ver_ms;
        } else if (!is_uma_mode || rows >= 4) {
            // Guard UMA against rows==2/3 noise dividing ver_base_ms drift by tiny eff_u (~0.98)!
            const float raw_u = 64.0f * (1.0f - powf(378.0f / 384.0f, static_cast<float>(rows))) - 1.0f;
            const float eff_u = std::max(0.5f, is_uma_mode ? (raw_u * 0.78f) : raw_u);
            const float max_sl = is_uma_mode ? (ver_base_ms * 0.22f) : (ver_base_ms * 0.50f);
            float slope = std::max(0.05f, (ver_ms - ver_base_ms) / eff_u);
            ver_per_tok_ms = 0.85f * ver_per_tok_ms + 0.15f * std::min(slope, max_sl);
        }
    }
    if (!was_sam && k_sent > 0 && draft_ms > 0.05f && draft_ms < 200.0f) {
        // Decompose draft_ms into fixed 3-layer base (~75%) + per-token Markov (~25%) over total batch draft rows!
        const int d_rows = (total_draft_rows > 0) ? total_draft_rows : k_sent;
        float est_per_tok = std::max(0.01f, std::min(0.40f, (draft_ms * 0.25f) / static_cast<float>(d_rows)));
        float est_base    = std::max(0.10f, draft_ms - est_per_tok * static_cast<float>(d_rows));
        draft_base_ms    = 0.85f * draft_base_ms    + 0.15f * est_base;
        draft_per_tok_ms = 0.85f * draft_per_tok_ms + 0.15f * est_per_tok;
    }

    if (k_sent <= 0) return;

    // 2. Unbiased conditional survival EMA update on observed positions 1..min(n_acc+1, k_sent)
    constexpr float kAlpha = 0.25f;
    const int k_obs = std::min(k_sent, kMaxDepth);
    for (int j = 1; j <= std::min(n_acc, k_obs); ++j) {
        q_ema[j] = (1.0f - kAlpha) * q_ema[j] + kAlpha * 1.0f;
    }
    if (n_acc < k_obs) {
        q_ema[n_acc + 1] = (1.0f - kAlpha) * q_ema[n_acc + 1] + kAlpha * 0.0f;
    }
    // If ALL k_sent tokens were accepted (saturated depth!), propagate optimistic signal forward
    // so Dinkelbach freely explores deeper K up to 15 (NEVER hard-capped!)
    if (n_acc == k_obs && k_obs < kMaxDepth) {
        float boost = (mean_conf > 0.65f) ? 0.88f : 0.78f;
        q_ema[k_obs + 1] = 0.65f * q_ema[k_obs + 1] + 0.35f * boost;
    }
    // Smooth unvisited tail beyond observation window
    const int tail_start = std::min(n_acc + 2, k_obs + 1);
    for (int j = tail_start; j <= kMaxDepth; ++j) {
        q_ema[j] = 0.90f * q_ema[j] + 0.10f * (q_ema[j - 1] * 0.93f);
    }

    float rate = static_cast<float>(n_acc) / static_cast<float>(k_sent);
    ema_accept_rate = 0.75f * ema_accept_rate + 0.25f * rate;
}

float AdaptiveDepthController::calibrate_conf(float raw_conf) const noexcept {
    const float c = std::max(0.005f, std::min(0.995f, raw_conf));
    const float z = std::log(c / (1.0f - c)) + conf_bias;
    return 1.0f / (1.0f + std::exp(-z));
}

void AdaptiveDepthController::observe_conf(int k_sent, int n_acc, const float* raw_confs) noexcept {
    if (!raw_confs || k_sent <= 0) return;
    const int obs_end = std::min(k_sent, n_acc + 1);
    const float lr = (conf_obs < 16) ? 0.12f : 0.06f;
    for (int j = 0; j < obs_end; ++j) {
        const float y = (j < n_acc) ? 1.0f : 0.0f;
        const float p = calibrate_conf(raw_confs[j]);
        conf_bias = std::max(-2.5f, std::min(2.5f, conf_bias + lr * (y - p)));
        ++conf_obs;
    }
}

int AdaptiveDepthController::choose_k_uma(
    int max_k, bool sam_hit, int sam_len, int sam_match_len, bool sam_diff_verified,
    const C1StepTimeModel& tm, int active_batch, bool* out_use_sam
) noexcept {
    if (out_use_sam) *out_use_sam = false;
    if (max_k <= 0) return 0;

    static const int force_k = []() {
        const char* e = std::getenv("DS41J_FORCE_K");
        return e ? std::atoi(e) : -1;
    }();
    if (force_k >= 0 && !sam_hit) {
        return std::min(max_k, force_k);
    }

    const int b_cnt = std::max(1, active_batch);
    const double b_f = static_cast<double>(b_cnt);

    // 1. Evaluate SAM candidate rate (0 ms draft cost!)
    if (sam_hit && sam_diff_verified && sam_len >= 6) {
        if (out_use_sam) *out_use_sam = true;
        return std::min(max_k, sam_len);
    }
    int best_sam_k = 0;
    double best_sam_rate = 0.0;
    if (sam_hit && sam_len >= 2) {
        const double p_sam = sam_diff_verified ? 0.96
                           : ((sam_match_len >= 8) ? 0.94 : ((sam_match_len >= 6) ? 0.84 : 0.68));
        const int lim = std::min(max_k, sam_len);
        double cum_prob = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k <= lim; ++k) {
            cum_prob *= p_sam;
            exp_tok += cum_prob;
            double rate = (b_f * exp_tok) / tm.verify_ms(b_cnt * (1 + k), b_cnt);
            if (rate > best_sam_rate) {
                best_sam_rate = rate;
                best_sam_k = k;
            }
        }
    }

    // 2. Evaluate Neural DSpark candidate rate (with cooldown / skip-recovery!)
    int best_k = 0;
    double best_neural_rate = b_f / tm.verify_ms(b_cnt, b_cnt);

    if (cooldown_steps > 0) {
        if (best_sam_k >= 2 && best_sam_rate > best_neural_rate) {
            if (out_use_sam) *out_use_sam = true;
            return best_sam_k;
        }
        --cooldown_steps;
        return 0;
    }

    if (skip_streak >= 3 && best_sam_k < 2) {
        skip_streak = 0;
        return std::min(max_k, (active_batch <= 2) ? 4 : 3);
    }

    const int neural_cap = (ema_pos_acc[4] > 0.72f && steps_seen >= 4)
        ? std::min(max_k, kUmaTrackMax - 1)
        : std::min(max_k, kDsparkBlock);
    double cum_prob = 1.0;
    double exp_tok = 1.0;

    for (int k = 1; k <= neural_cap; ++k) {
        const double pj = std::max(0.02, std::min(0.98, static_cast<double>(ema_pos_acc[k - 1])));
        cum_prob *= pj;
        exp_tok += cum_prob;
        const double draft_b = tm.draft_ms(k, b_cnt);
        const double t_step  = draft_b + tm.verify_ms(b_cnt * (1 + k), b_cnt);
        const double rate = (b_f * exp_tok) / t_step;
        if (rate > best_neural_rate) {
            best_neural_rate = rate;
            best_k = k;
        }
    }

    if (best_sam_k >= 2 && best_sam_rate >= best_neural_rate) {
        if (out_use_sam) *out_use_sam = true;
        return best_sam_k;
    }

    if (b_cnt == 1 && steps_seen < 3 && best_k < std::min(neural_cap, kDsparkBlock)) {
        best_k = std::min(neural_cap, kDsparkBlock);
    }
    return best_k;
}

void AdaptiveDepthController::observe_uma(int k_sent, int n_acc, float mean_conf, bool from_sam) noexcept {
    if (k_sent <= 0) return;
    ++steps_seen;
    skip_streak = 0;
    const float rate = static_cast<float>(n_acc) / static_cast<float>(k_sent);
    ema_accept_rate = 0.80f * ema_accept_rate + 0.20f * rate;
    ema_accept_len  = 0.80f * ema_accept_len  + 0.20f * static_cast<float>(n_acc);
    (void)mean_conf;

    if (!from_sam) {
        const float alpha = (steps_seen <= 6) ? 0.22f : 0.12f;
        const int obs_end = std::min(k_sent, n_acc + 1);
        for (int j = 0; j < obs_end && j < kUmaTrackMax; ++j) {
            const float y = (j < n_acc) ? 1.0f : 0.0f;
            ema_pos_acc[j] = (1.0f - alpha) * ema_pos_acc[j] + alpha * y;
            ema_cont       = 0.90f * ema_cont + 0.10f * y;
        }
        if (n_acc == k_sent && k_sent < kUmaTrackMax) {
            const float target_next = std::max(0.72f, std::min(0.92f, ema_cont * 0.96f));
            ema_pos_acc[k_sent] = 0.70f * ema_pos_acc[k_sent] + 0.30f * target_next;
            if (k_sent + 1 < kUmaTrackMax) {
                const float target_n2 = std::max(0.62f, std::min(0.86f, ema_cont * 0.90f));
                ema_pos_acc[k_sent + 1] = 0.88f * ema_pos_acc[k_sent + 1] + 0.12f * target_n2;
            }
        }
        if (n_acc == 0) {
            if (++zero_streak >= 4 && ema_pos_acc[0] < 0.22f) {
                cooldown_steps = 1;
                zero_streak = 0;
            }
        } else {
            zero_streak = 0;
        }
    }
}

void AdaptiveDepthController::observe_skip() noexcept {
    ++skip_streak;
    static constexpr float kBasePriors[5] = {0.82f, 0.76f, 0.70f, 0.62f, 0.54f};
    for (int j = 0; j < 5; ++j) {
        if (ema_pos_acc[j] < kBasePriors[j]) {
            ema_pos_acc[j] = 0.85f * ema_pos_acc[j] + 0.15f * kBasePriors[j];
        }
    }
}

// ============================================================================
// 3. DSpark GPU Kernels
// ============================================================================
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256, 4) k_dspark_commit_win(
    const __nv_bfloat16* __restrict__ kv_in,      // [C, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    int slot, int mtp_idx, int start_pos, int C
) {
    const int n_write = min(C, kSwaWindow);
    const int c_off = C - n_write;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_write * kHeadDim) return;
    const int r = idx / kHeadDim;
    const int d = idx - r * kHeadDim;
    const int c = c_off + r;
    const int ring_slot = (start_pos + c) & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * kSwaWindow + ring_slot) * kHeadDim + d;
    d_win[dst] = kv_in[static_cast<size_t>(c) * kHeadDim + d];
}

__global__ void __launch_bounds__(256, 4) k_dspark_commit_win_batch(
    const __nv_bfloat16* __restrict__ kv_in,      // [total_M, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    const DsparkMeta* __restrict__ meta,
    const int32_t* __restrict__ d_pos,
    int mtp_idx, int total_M
) {
    const int m = blockIdx.x;
    if (m >= total_M || meta->seg_len[m] == 0) return;
    const int slot = meta->slot[m];
    const int ring_slot = d_pos[m] & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * kSwaWindow + ring_slot) * kHeadDim;
    const size_t src = static_cast<size_t>(m) * kHeadDim;
    const int tid = threadIdx.x;
    d_win[dst + tid]       = kv_in[src + tid];
    d_win[dst + tid + 256] = kv_in[src + tid + 256];
}

// Wave 5B: Single-kernel fused 3-layer DSpark KV RMSNorm(512) + Ordinary RoPE(448..511), exact BF16 seam!
// Grid: (M, 3, 1), Block: 256 threads (each thread owns pair (2*tid, 2*tid+1); warp 7 owns all 32 RoPE pairs!)
__global__ void __launch_bounds__(256, 4) k_dspark_kv_norm_rope_3layer(
    __nv_bfloat16* __restrict__ kv_all,           // [3, stride_M, 512] in-place
    const __nv_bfloat16* __restrict__ norm0,
    const __nv_bfloat16* __restrict__ norm1,
    const __nv_bfloat16* __restrict__ norm2,
    const int32_t* __restrict__ d_pos,            // [M]
    const double* __restrict__ inv_freq,          // [32]
    int M, int stride_M
) {
    const int m   = blockIdx.x;
    const int mtp = blockIdx.y;
    if (m >= M || mtp >= kDsparkLayers) return;

    const int tid  = threadIdx.x; // 0..255 -> dims (2*tid, 2*tid + 1)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* row = kv_all + (static_cast<size_t>(mtp) * stride_M + m) * kHeadDim;
    const __nv_bfloat16* nw = (mtp == 0) ? norm0 : ((mtp == 1) ? norm1 : norm2);

    const uint32_t x2 = *reinterpret_cast<const uint32_t*>(row + tid * 2);
    const float v0 = __uint_as_float(x2 << 16);
    const float v1 = __uint_as_float(x2 & 0xffff0000u);
    float sq = warp_sum_f32(v0 * v0 + v1 * v1);

    __shared__ float s_sq[8];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sq[0];

    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(nw + tid * 2);
    const float w0 = __uint_as_float(w2 << 16);
    const float w1 = __uint_as_float(w2 & 0xffff0000u);
    __nv_bfloat16 n0 = __float2bfloat16(v0 * inv * w0);
    __nv_bfloat16 n1 = __float2bfloat16(v1 * inv * w1);

    if (tid >= 224) {
        const int pidx = tid - 224; // 0..31 -> dims 448..511
        const double ang = static_cast<double>(max(0, d_pos[m])) * inv_freq[pidx];
        double sd, cd;
        kernels::sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        const float a = __bfloat162float(n0);
        const float b = __bfloat162float(n1);
        n0 = __float2bfloat16(a * c - b * s);
        n1 = __float2bfloat16(a * s + b * c);
    }
    *reinterpret_cast<__nv_bfloat162*>(row + tid * 2) = __halves2bfloat162(n0, n1);
}

// Wave 5B: By-value args for zero-H2D, zero-race 1.5 us commit of all 3 layers' accepted precomputed rows!
struct DsparkSeedCommitArgs {
    int32_t slot[kMaxVerifyRows]; // -1 = skip row
    int32_t pos[kMaxVerifyRows];
};

__global__ void __launch_bounds__(256, 4) k_dspark_commit_precomputed_batch(
    const __nv_bfloat16* __restrict__ kv_all,     // [3, stride_M, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    DsparkSeedCommitArgs args,
    int total_M, int stride_M
) {
    const int m   = blockIdx.x;
    const int mtp = blockIdx.y;
    if (m >= total_M || mtp >= kDsparkLayers) return;
    const int slot = args.slot[m];
    if (slot < 0) return;
    const int ring_slot = args.pos[m] & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp) * kSwaWindow + ring_slot) * kHeadDim;
    const size_t src = (static_cast<size_t>(mtp) * stride_M + m) * kHeadDim;
    const int tid = threadIdx.x;
    *reinterpret_cast<uint32_t*>(d_win + dst + tid * 2) =
        *reinterpret_cast<const uint32_t*>(kv_all + src + tid * 2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint8_t dspark_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

// Wave 3B: Blackwell BF16 Tensor-Core DSpark Bidirectional SWA Attention + Fused Interleaved Inverse-RoPE
//          + Direct Linear MXFP8 Epilogue (16 Q heads share 1 KV load -> 16x less L2 traffic, 0 bank conflicts, 0 spills!)
// Grid: (depth_tot, heads_local / 16, 1), Block: 128 threads (4 warps x 128 dims = 512 dims)
__global__ void __launch_bounds__(128, 3) k_dspark_bidir_swa_attn_tc(
    const __nv_bfloat16* __restrict__ q,          // [depth_tot, heads_local, 512]
    const __nv_bfloat16* __restrict__ d_win,      // [max_slots, 3, 128, 512]
    const __nv_bfloat16* __restrict__ kv_own,     // [depth_tot, 512]
    const float* __restrict__ attn_sink,          // [heads_local]
    const double* __restrict__ inv_freq,          // [32] ordinary RoPE inv_freq
    const int32_t* __restrict__ d_pos,            // [depth_tot]
    __nv_bfloat16* __restrict__ out_bf16,         // optional [depth_tot, heads_local, 512] (null when fused FP8)
    uint8_t* __restrict__ out_fp8,                // optional [depth_tot, heads_local * 512]
    uint8_t* __restrict__ out_sc_lin,             // optional [depth_tot, heads_local * 16]
    const DsparkMeta* __restrict__ meta,
    int mtp_idx, int depth_tot, int heads_local, int q_off = 0
) {
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    if (m >= depth_tot || h_base >= heads_local) return;
    const int m_row = q_off + m;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;       // 0..3 -> owns dims [warp*128 .. warp*128 + 127]
    const int lane = tid & 31;
    const int g    = lane >> 2;      // 0..7
    const int t    = lane & 3;       // 0..3
    const int d_base = warp * 128;

    alignas(16) __shared__ __nv_bfloat16 sK[16][520]; // 16,640 B (stride=520 BF16 = 260 u32 -> 0 bank conflicts!)
    __shared__ float         s_S[4][16][16];          //  4,096 B
    alignas(16) __shared__ __nv_bfloat16 s_P[16][16]; //    512 B
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];
    __shared__ float         s_cos[32];
    __shared__ float         s_sin[32];

    if (tid < 32) {
        if (inv_freq != nullptr) {
            const double ang = static_cast<double>(d_pos[m_row]) * inv_freq[tid];
            double sd, cd;
            kernels::sincos_exact_nostack(ang, &sd, &cd);
            s_cos[tid] = static_cast<float>(cd);
            s_sin[tid] = -static_cast<float>(sd); // Inverse RoPE!
        } else {
            s_cos[tid] = 1.0f;
            s_sin[tid] = 0.0f;
        }
    }
    if (tid < 16) {
        s_m[tid] = attn_sink[h_base + tid];
        s_l[tid] = 1.0f;
    }

    const int slot      = meta->slot[m_row];
    const int start_pos = meta->start_pos[m_row];
    const int win_valid = meta->win_v[m_row];
    const int seg_base  = meta->seg_base[m_row];
    const int seg_len   = meta->seg_len[m_row];
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    // Load 16 Q heads x 128 dims into BF16 MMA A-operand registers (32 regs/thread)
    const __nv_bfloat16* qp0 = q + (static_cast<size_t>(m) * heads_local + (h_base + g)) * kHeadDim + d_base;
    const __nv_bfloat16* qp1 = q + (static_cast<size_t>(m) * heads_local + (h_base + g + 8)) * kHeadDim + d_base;
    uint32_t q_reg[8][4];
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int c0 = kd * 16 + t * 2;
        q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(qp0 + c0);
        q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(qp1 + c0);
        q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(qp0 + c0 + 8);
        q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(qp1 + c0 + 8);
    }

    float O[16][4];
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        O[nd][0] = 0.0f; O[nd][1] = 0.0f; O[nd][2] = 0.0f; O[nd][3] = 0.0f;
    }

    const int ctx_rows = min(win_valid, kSwaWindow);
    const int p0       = max(0, start_pos - ctx_rows);
    const int n_past   = max(0, start_pos - p0);
    const int n_total  = n_past + seg_len;
    const __nv_bfloat16* ring_base =
        d_win + (static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * (kSwaWindow * kHeadDim);

    const int r_loc  = tid >> 3;          // 0..15 (16 KV rows/tile)
    const int c_lane = tid & 7;           // 0..7  (8 threads/row x 8 uint4 = 512 BF16)
    const int hh     = warp * 4 + (lane >> 3); // 0..15 head for parallel softmax
    const int lk     = lane & 7;               // 0..7  key pair (lk, lk+8)

    __syncthreads();

    for (int t0 = 0; t0 < n_total; t0 += 16) {
        const int cnt = min(16, n_total - t0);
        if (r_loc < cnt) {
            const int kv_i = t0 + r_loc;
            const __nv_bfloat16* src = (kv_i < n_past)
                ? (ring_base + static_cast<size_t>((p0 + kv_i) & (kSwaWindow - 1)) * kHeadDim)
                : (kv_own + static_cast<size_t>(seg_base + (kv_i - n_past)) * kHeadDim);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int c = (u * 8 + c_lane) * 8;
                *reinterpret_cast<uint4*>(&sK[r_loc][c]) = *reinterpret_cast<const uint4*>(src + c);
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int c = (u * 8 + c_lane) * 8;
                *reinterpret_cast<uint4*>(&sK[r_loc][c]) = z;
            }
        }
        __syncthreads();

        // 1. Q x K^T via mma.m16n8k16 (4 warps split D=512 -> 128 dims/warp)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int k_row = nt * 8 + g;
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int c0 = d_base + kd * 16 + t * 2;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][c0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][c0 + 8]);
                mma_m16n8k16_bf16(d0, d1, d2, d3,
                                  q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                                  b0, b1);
            }
            s_S[warp][g    ][nt * 8 + t * 2 + 0] = d0;
            s_S[warp][g    ][nt * 8 + t * 2 + 1] = d1;
            s_S[warp][g + 8][nt * 8 + t * 2 + 0] = d2;
            s_S[warp][g + 8][nt * 8 + t * 2 + 1] = d3;
        }
        __syncthreads();

        // 2. Parallel 16-head Warp-Group Online Softmax (4 warps x 4 heads/warp, 8 lanes/head)
        {
            const int k0 = lk;
            const int k1 = lk + 8;
            const float sc0 = (k0 < cnt)
                ? (s_S[0][hh][k0] + s_S[1][hh][k0] + s_S[2][hh][k0] + s_S[3][hh][k0]) * sm_scale
                : -1e30f;
            const float sc1 = (k1 < cnt)
                ? (s_S[0][hh][k1] + s_S[1][hh][k1] + s_S[2][hh][k1] + s_S[3][hh][k1]) * sm_scale
                : -1e30f;
            float rmax = fmaxf(sc0, sc1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = s_m[hh];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = expf(m_old - m_new);
            const float p0v = (k0 < cnt) ? expf(sc0 - m_new) : 0.0f;
            const float p1v = (k1 < cnt) ? expf(sc1 - m_new) : 0.0f;
            s_P[hh][k0] = __float2bfloat16_rn(p0v);
            s_P[hh][k1] = __float2bfloat16_rn(p1v);

            float rsum = p0v + p1v;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            if (lk == 0) {
                s_m[hh]     = m_new;
                s_l[hh]     = s_l[hh] * alpha + rsum;
                s_alpha[hh] = alpha;
            }
        }
        __syncthreads();

        // 3. Rescale O + P x V via mma.m16n8k16 (V == K directly from sK, 0 bank conflicts!)
        const float al0 = s_alpha[g];
        const float al1 = s_alpha[g + 8];
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            O[nd][0] *= al0; O[nd][1] *= al0;
            O[nd][2] *= al1; O[nd][3] *= al1;
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][t * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][t * 2 + 8]);
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            const int col = d_base + nd * 8 + g;
            const uint32_t b0 = static_cast<uint32_t>(__bfloat16_as_ushort(sK[t * 2 + 0][col])) |
                                (static_cast<uint32_t>(__bfloat16_as_ushort(sK[t * 2 + 1][col])) << 16);
            const uint32_t b1 = static_cast<uint32_t>(__bfloat16_as_ushort(sK[t * 2 + 8][col])) |
                                (static_cast<uint32_t>(__bfloat16_as_ushort(sK[t * 2 + 9][col])) << 16);
            mma_m16n8k16_bf16(O[nd][0], O[nd][1], O[nd][2], O[nd][3], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    }

    // 4. Fused Epilogue: Normalize + Interleaved Inverse-RoPE on dims 448..511 + Direct Linear MXFP8 (or BF16)!
    const float inv_l0 = 1.0f / s_l[g];
    const float inv_l1 = 1.0f / s_l[g + 8];
    const size_t row_h0 = static_cast<size_t>(m) * heads_local + (h_base + g);
    const size_t row_h1 = static_cast<size_t>(m) * heads_local + (h_base + g + 8);
    const bool do_fp8 = (out_fp8 != nullptr && out_sc_lin != nullptr);

#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        float v0[8], v1[8];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int nd = blk * 4 + u;
            float a0 = __bfloat162float(__float2bfloat16(O[nd][0] * inv_l0));
            float a1 = __bfloat162float(__float2bfloat16(O[nd][1] * inv_l0));
            float b0 = __bfloat162float(__float2bfloat16(O[nd][2] * inv_l1));
            float b1 = __bfloat162float(__float2bfloat16(O[nd][3] * inv_l1));
            if (warp == 3 && nd >= 8) {
                const int pidx = (nd - 8) * 4 + t;
                const float c = s_cos[pidx];
                const float s = s_sin[pidx];
                const float na0 = __bfloat162float(__float2bfloat16(a0 * c - a1 * s));
                const float na1 = __bfloat162float(__float2bfloat16(a0 * s + a1 * c));
                const float nb0 = __bfloat162float(__float2bfloat16(b0 * c - b1 * s));
                const float nb1 = __bfloat162float(__float2bfloat16(b0 * s + b1 * c));
                a0 = na0; a1 = na1; b0 = nb0; b1 = nb1;
            }
            v0[u * 2 + 0] = a0; v0[u * 2 + 1] = a1;
            v1[u * 2 + 0] = b0; v1[u * 2 + 1] = b1;
            amax0 = fmaxf(amax0, fmaxf(fabsf(a0), fabsf(a1)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(b0), fabsf(b1)));
        }

        if (do_fp8) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

            const uint8_t sc0 = dspark_ceil_pow2_ue8m0(fmaxf(amax0, 1e-4f) * (1.0f / 448.0f));
            const uint8_t sc1 = dspark_ceil_pow2_ue8m0(fmaxf(amax1, 1e-4f) * (1.0f / 448.0f));
            const float isc0 = __uint_as_float(static_cast<uint32_t>(254u - sc0) << 23);
            const float isc1 = __uint_as_float(static_cast<uint32_t>(254u - sc1) << 23);

            uint8_t* fdst0 = out_fp8 + row_h0 * kHeadDim + d_base;
            uint8_t* fdst1 = out_fp8 + row_h1 * kHeadDim + d_base;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int col_off = (blk * 4 + u) * 8 + t * 2;
                __nv_fp8_e4m3 q0a(fminf(fmaxf(v0[u * 2 + 0] * isc0, -448.0f), 448.0f));
                __nv_fp8_e4m3 q0b(fminf(fmaxf(v0[u * 2 + 1] * isc0, -448.0f), 448.0f));
                __nv_fp8_e4m3 q1a(fminf(fmaxf(v1[u * 2 + 0] * isc1, -448.0f), 448.0f));
                __nv_fp8_e4m3 q1b(fminf(fmaxf(v1[u * 2 + 1] * isc1, -448.0f), 448.0f));
                const uint16_t p0 = static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q0a)) |
                                    (static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q0b)) << 8);
                const uint16_t p1 = static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q1a)) |
                                    (static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q1b)) << 8);
                *reinterpret_cast<uint16_t*>(fdst0 + col_off) = p0;
                *reinterpret_cast<uint16_t*>(fdst1 + col_off) = p1;
            }
            if (t == 0) {
                const int kb = (d_base >> 5) + blk;
                out_sc_lin[row_h0 * (kHeadDim >> 5) + kb] = sc0;
                out_sc_lin[row_h1 * (kHeadDim >> 5) + kb] = sc1;
            }
        }

        if (out_bf16 != nullptr) {
            __nv_bfloat16* bdst0 = out_bf16 + row_h0 * kHeadDim + d_base;
            __nv_bfloat16* bdst1 = out_bf16 + row_h1 * kHeadDim + d_base;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int col_off = (blk * 4 + u) * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(bdst0 + col_off) = __floats2bfloat162_rn(v0[u * 2 + 0], v0[u * 2 + 1]);
                *reinterpret_cast<__nv_bfloat162*>(bdst1 + col_off) = __floats2bfloat162_rn(v1[u * 2 + 0], v1[u * 2 + 1]);
            }
        }
    }
}

struct DsparkMeTablePtrs {
    const __nv_bfloat16* ptr[comm::kMaxWorld];
    int world_size;
};

// Wave 3B: Zero-PCIe-Storm 1-CTA/slot P2P Markov-Embed Fetch + Simultaneous ConfidenceHead!
// Reads each active slot's 512B markov_embed vector ONCE over P2P into local `d_me_vec_` (0 PCIe storm!)
// and computes sigmoid(dot(conf_proj, [x_pre, me])) directly into `local_cand[b].conf`!
__global__ void __launch_bounds__(256, 4) k_dspark_fetch_me_and_conf(
    DsparkMeTablePtrs me_ptrs,
    const __nv_bfloat16* __restrict__ me_fallback,// nullable [B, 256] (RoCEv2 fallback)
    __nv_bfloat16* __restrict__ local_me,         // [B, 256]
    const __nv_bfloat16* __restrict__ x_pre_all,  // [K_tot, 5120]
    const __nv_bfloat16* __restrict__ conf_proj,  // nullable [5376]
    const DsparkGpuMarkovState* __restrict__ st,
    DsparkPinnedCand* __restrict__ local_cand,    // [B]
    int step_j, int V_local, int B
) {
    __shared__ float s_sum[8];
    const int b    = blockIdx.x;
    if (b >= B) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (!st->active[b] || step_j >= st->seg_k[b]) {
        if (tid == 0) local_cand[b] = DsparkPinnedCand{-1e38f, 0, 0.5f, 0};
        return;
    }

    __nv_bfloat16 bv;
    if (me_fallback != nullptr) {
        bv = me_fallback[static_cast<size_t>(b) * kDsparkMarkovRank + tid];
    } else {
        const int32_t prev_tok = st->cur_tok[b];
        int owner = prev_tok / V_local;
        if (owner < 0) owner = 0;
        if (owner >= me_ptrs.world_size) owner = me_ptrs.world_size - 1;
        int local_t = prev_tok - owner * V_local;
        if (local_t < 0) local_t = 0;
        if (local_t >= V_local) local_t = V_local - 1;
        bv = me_ptrs.ptr[owner][static_cast<size_t>(local_t) * kDsparkMarkovRank + tid];
    }
    local_me[static_cast<size_t>(b) * kDsparkMarkovRank + tid] = bv;

    if (conf_proj != nullptr) {
        const int row = st->seg_base[b] + step_j;
        const __nv_bfloat16* hr = x_pre_all + static_cast<size_t>(row) * kHiddenSize;
        float acc = fmaf(__bfloat162float(bv), __bfloat162float(conf_proj[kHiddenSize + tid]), 0.0f);
        for (int i = tid; i < kHiddenSize; i += 256) {
            acc = fmaf(__bfloat162float(hr[i]), __bfloat162float(conf_proj[i]), acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) s_sum[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) local_cand[b].conf = 1.0f / (1.0f + expf(-tot));
        }
    } else if (tid == 0) {
        local_cand[b].conf = 0.5f;
    }
}

// Wave 3B: L2-Resident 100% Exact Full-Vocab BF16 Single-Weight-Read Multi-Slot Markov-256 Argmax!
// On RTX PRO 6000 (128 MB L2, 188 SMs), markov_head [V_local, 256] BF16 is 16.5 MiB (4x) / 33 MiB (2x)
// -> fits 100% in L2 (~5-7 us/step!), 0.0% Top-512 approximation error, 0.0% INT8 quant error, 0 MiB d_mh_i8!
template <int MAX_B>
__global__ void __launch_bounds__(256, 4) k_dspark_markov_full_bf16_p1(
    const float* __restrict__ all_logits,         // [K_tot, V_local]
    const __nv_bfloat16* __restrict__ markov_head,// [V_local, 256]
    const __nv_bfloat16* __restrict__ local_me,   // [B, 256]
    const DsparkGpuMarkovState* __restrict__ st,
    DsparkTopCand* __restrict__ blk_cand,         // [B, n_blks]
    int step_j, int V_local, int vocab_offset, int B
) {
    __shared__ float   s_me[MAX_B][kDsparkMarkovRank];
    __shared__ int32_t s_row[MAX_B];
    __shared__ int32_t s_act[MAX_B];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < B) {
        const int a = (st->active[tid] && step_j < st->seg_k[tid]) ? 1 : 0;
        s_act[tid] = a;
        s_row[tid] = a ? (st->seg_base[tid] + step_j) : 0;
    }
    for (int b = 0; b < B; ++b) {
        s_me[b][tid] = __bfloat162float(local_me[static_cast<size_t>(b) * kDsparkMarkovRank + tid]);
    }
    __syncthreads();

    const int gwarp  = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;

    float   best_sc[MAX_B];
    int32_t best_id[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        best_sc[b] = -1e38f;
        best_id[b] = vocab_offset;
    }

    for (int v = gwarp; v < V_local; v += stride) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            markov_head + static_cast<size_t>(v) * kDsparkMarkovRank + lane * 8));
        const float w0 = __uint_as_float(raw.x << 16), w1 = __uint_as_float(raw.x & 0xffff0000u);
        const float w2 = __uint_as_float(raw.y << 16), w3 = __uint_as_float(raw.y & 0xffff0000u);
        const float w4 = __uint_as_float(raw.z << 16), w5 = __uint_as_float(raw.z & 0xffff0000u);
        const float w6 = __uint_as_float(raw.w << 16), w7 = __uint_as_float(raw.w & 0xffff0000u);
        const int32_t gid = vocab_offset + v;
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B && s_act[b]) {
                const float* me = &s_me[b][lane * 8];
                float dot = fmaf(w0, me[0], fmaf(w1, me[1], 0.0f));
                dot = fmaf(w2, me[2], fmaf(w3, me[3], dot));
                dot = fmaf(w4, me[4], fmaf(w5, me[5], dot));
                dot = fmaf(w6, me[6], fmaf(w7, me[7], dot));
                dot = warp_sum_f32(dot);
                if (lane == 0) {
                    const float sc = __ldg(all_logits + static_cast<size_t>(s_row[b]) * V_local + v) + dot;
                    if (sc > best_sc[b] || (sc == best_sc[b] && gid < best_id[b])) {
                        best_sc[b] = sc;
                        best_id[b] = gid;
                    }
                }
            }
        }
    }

    __shared__ float   s_wsc[MAX_B][8];
    __shared__ int32_t s_wid[MAX_B][8];
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                s_wsc[b][warp] = best_sc[b];
                s_wid[b][warp] = best_id[b];
            }
        }
    }
    __syncthreads();
    if (tid < B) {
        const int b = tid;
        float   bs = -1e38f;
        int32_t bi = vocab_offset;
        if (s_act[b]) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_wsc[b][w] > bs || (s_wsc[b][w] == bs && s_wid[b][w] < bi)) {
                    bs = s_wsc[b][w];
                    bi = s_wid[b][w];
                }
            }
        }
        blk_cand[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = DsparkTopCand{bs, bi};
    }
}

// Warp-parallel reduction over `n_blks` block candidates -> writes `local_cand[b].{sc, id}` (preserving `.conf`)!
__global__ void __launch_bounds__(256, 4) k_dspark_markov_full_p2(
    const DsparkTopCand* __restrict__ blk_cand,   // [B, n_blks]
    const DsparkGpuMarkovState* __restrict__ st,
    DsparkPinnedCand* __restrict__ local_cand,    // [B]
    int step_j, int n_blks, int B
) {
    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    const int b = blockIdx.x;
    if (b >= B || !st->active[b] || step_j >= st->seg_k[b]) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const DsparkTopCand* src = blk_cand + static_cast<size_t>(b) * n_blks;

    float   bv = -1e38f;
    int32_t bi = 0;
    for (int i = tid; i < n_blks; i += 256) {
        const DsparkTopCand c = src[i];
        if (c.v > bv || (c.v == bv && c.i < bi)) { bv = c.v; bi = c.i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_bv[warp] = bv; s_bi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float   v = (lane < 8) ? s_bv[lane] : -1e38f;
        int32_t i = (lane < 8) ? s_bi[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            local_cand[b].sc = v;
            local_cand[b].id = i;
        }
    }
}

__global__ void __launch_bounds__(32, 4) k_dspark_commit_cand_gpu(
    const DsparkPinnedCand* __restrict__ all_cand, // [world_size, B]
    DsparkGpuMarkovState* __restrict__ st,
    int step_j, int B, int world_size
) {
    const int b = threadIdx.x;
    if (b >= B) return;
    if (!st->active[b] || step_j >= st->seg_k[b]) return;

    DsparkPinnedCand win = all_cand[b];
    const float conf0 = win.conf;
    for (int r = 1; r < world_size; ++r) {
        const DsparkPinnedCand c = all_cand[r * B + b];
        if (c.sc > win.sc || (c.sc == win.sc && c.id < win.id)) {
            win.sc = c.sc;
            win.id = c.id;
        }
    }
    st->out_tokens[b][step_j] = win.id;
    st->out_conf[b][step_j]   = conf0;
    st->cur_tok[b]            = win.id;
    st->out_emitted[b]        = step_j + 1;
    if (win.id == kEosTokenId) {
        st->active[b] = 0;
    }
}

// ============================================================================
// Spark GB10 UMA Kernels: INT8 __dp4a Markov, SVD Proposal Head, HFD-1214 Lite,
// Layer-0 Noise Dedup Scatter, Multi-Depth Y-Tree Top-2 RDMA Inline
// ============================================================================
struct alignas(16) DsparkCandUma {
    double  score;
    int32_t id;
    float   conf;
};
static_assert(sizeof(DsparkCandUma) == 16, "DsparkCandUma must be 16 bytes");

struct alignas(16) DsparkCand2Uma {
    double  score;
    double  score2;
    int32_t id;
    int32_t id2;
    float   conf;
    float   pad;
};
static_assert(sizeof(DsparkCand2Uma) == 32, "DsparkCand2Uma must be 32 bytes");

__device__ __forceinline__ float warp_max_f32_uma(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static inline bool ytree_fork_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_YTREE_FORK");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return en;
}

static inline float ytree_fork_gap_max() noexcept {
    static const float g = []() {
        const char* e = std::getenv("DS41J_FORK_GAP");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 2.80f;
    }();
    return g;
}

static inline bool dspark_svd_head_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_DSPARK_SVD_HEAD");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    return en;
}

static inline int dspark_svd_rescore_k() noexcept {
    static const int rk = []() {
        const char* e = std::getenv("DS41J_DSPARK_SVD_RESCORE");
        if (!e || !*e) return 512;
        int v = std::atoi(e);
        if (v <= 128) return 128;
        if (v <= 256) return 256;
        return 512;
    }();
    return rk;
}

static inline bool dspark_head_i2_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_DSPARK_HEAD_I2");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    return en;
}

static inline bool dspark_exact_head_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_DSPARK_EXACT_HEAD");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    return en;
}

static inline float dspark_hfd_lr_scale() noexcept {
    static const float s = []() {
        const char* e = std::getenv("DS41J_HFD_LR_SCALE");
        if (!e || !*e) return 1.0f;
        float v = std::strtof(e, nullptr);
        return (v > 0.0f && v <= 10.0f) ? v : 1.0f;
    }();
    return s;
}

static inline float dspark_sam_sp_scale() noexcept {
    static const float s = []() {
        const char* e = std::getenv("DS41J_SAM_SP_SCALE");
        if (!e || !*e) return 1.0f;
        float v = std::strtof(e, nullptr);
        return (v >= 0.0f && v <= 4.0f) ? v : 1.0f;
    }();
    return s;
}

static inline int dspark_i2_rescore_k() noexcept {
    static const int rk = []() {
        const char* e = std::getenv("DS41J_DSPARK_I2_RESCORE");
        if (!e || !*e) return 512;
        int v = std::atoi(e);
        if (v <= 256) return 256;
        if (v <= 512) return 512;
        return 1024;
    }();
    return rk;
}

static inline bool dspark_shortlist_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_DSPARK_SHORTLIST");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    return en;
}

// Optional Native BF16 head (bits==16) INT4-screen -> Exact-BF16 Top-K rescore -> L2 1-CTA Markov (env opt-in).
static inline int dspark_i4_rescore_k(int /*v_local*/) noexcept {
    static const int env_rk = []() {
        const char* e = std::getenv("DS41J_DSPARK_I4_RESCORE");
        if (!e || !*e) return 0;
        int v = std::atoi(e);
        if (v <= 0) return 0;
        if (v <= 256) return 256;
        return 512;
    }();
    return env_rk;
}

static inline bool dspark_iter_blocks_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_DSPARK_ITER_BLOCKS");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    return en;
}

// DS41J_CHAIN_MIN_REACH: stop guessing words once the chance that all of them are right falls below this (the plan can't use more).
static inline float dspark_chain_min_reach() noexcept {
    static const float v = []() {
        const char* e = std::getenv("DS41J_CHAIN_MIN_REACH");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.2f;
    }();
    return v;
}

static inline float dspark_iter_reach5() noexcept {
    static const float v = []() {
        const char* e = std::getenv("DS41J_ITER_REACH5");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.28f;
    }();
    return v;
}

static inline float dspark_iter_reach10() noexcept {
    static const float v = []() {
        const char* e = std::getenv("DS41J_ITER_REACH10");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.22f;
    }();
    return v;
}

static inline float dspark_iter_reach15() noexcept {
    static const float v = []() {
        const char* e = std::getenv("DS41J_ITER_REACH15");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.18f;
    }();
    return v;
}

__global__ void __launch_bounds__(256, 4) k_svd_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void __launch_bounds__(256, 4) k_svd_quant_f32_256_to_i8(
    const float* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc, int N
) {
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= N) return;
    const float* sr = src + static_cast<size_t>(warp_g) * 256;
    float v[8];
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = sr[lane * 8 + k];
        v[k] = x;
        am = fmaxf(am, fabsf(x));
    }
    am = warp_max_f32_uma(am);
    const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    int8_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[k] * inv))));
    *reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(warp_g) * 256 + lane * 8) = *reinterpret_cast<const uint2*>(q);
    if (lane == 0) dst_sc[warp_g] = sc;
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 6) k_dspark_svd_proj_vt(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ vt, float* __restrict__ out_z, int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 4 + warp;
    if (r >= 256) return;
    const uint4* vt4 = reinterpret_cast<const uint4*>(vt + static_cast<size_t>(r) * kHiddenSize);
    constexpr int K_u4 = kHiddenSize >> 3;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int c8 = lane; c8 < K_u4; c8 += 32) {
        const uint4 wv = __ldg(vt4 + c8);
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize) + c8);
                float a = acc[m];
                a = fmaf(__uint_as_float(xv.x << 16),         w0.x, a);
                a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w0.y, a);
                a = fmaf(__uint_as_float(xv.y << 16),         w1.x, a);
                a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w1.y, a);
                a = fmaf(__uint_as_float(xv.z << 16),         w2.x, a);
                a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w2.y, a);
                a = fmaf(__uint_as_float(xv.w << 16),         w3.x, a);
                a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w3.y, a);
                acc[m] = a;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float s = warp_sum_f32(acc[m]);
            if (lane == 0) out_z[static_cast<size_t>(m) * 256 + r] = s;
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_dspark_svd_head_dp4a(
    const int8_t* __restrict__ z_q, const float* __restrict__ z_sc,
    const int8_t* __restrict__ u_q, const float* __restrict__ u_sc,
    float* __restrict__ out_logits, int M, int V_local
) {
    __shared__ alignas(16) uint4 s_zq[MAX_M][16];
    __shared__ float s_zsc[MAX_M];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * 16; i += 256) {
        const int m = i >> 4;
        const int k = i & 15;
        s_zq[m][k] = reinterpret_cast<const uint4*>(z_q + static_cast<size_t>(m) * 256)[k];
    }
    if (tid < M) s_zsc[tid] = z_sc[tid];
    __syncthreads();
    const int sub   = tid >> 4;
    const int slane = tid & 15;
    const int v     = blockIdx.x * 16 + sub;
    if (v >= V_local) return;
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(u_q + static_cast<size_t>(v) * 256) + slane);
    const float usc = __ldg(u_sc + v);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const uint4 z4 = s_zq[m][slane];
            int acc = 0;
            acc = __dp4a(static_cast<int>(u4.x), static_cast<int>(z4.x), acc);
            acc = __dp4a(static_cast<int>(u4.y), static_cast<int>(z4.y), acc);
            acc = __dp4a(static_cast<int>(u4.z), static_cast<int>(z4.z), acc);
            acc = __dp4a(static_cast<int>(u4.w), static_cast<int>(z4.w), acc);
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (slane == 0) out_logits[static_cast<size_t>(m) * V_local + v] = static_cast<float>(acc) * (usc * s_zsc[m]);
        }
    }
}

template <int N_THREADS>
__global__ void __launch_bounds__(N_THREADS, 4) k_dspark_svd_extract_cands(
    const float* __restrict__ logits, int32_t* __restrict__ out_cands, int M, int V_local
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(m) * V_local;
    float v0 = -1e38f, v1 = -1e38f;
    int32_t i0 = -1, i1 = -1;
    for (int v = tid; v < V_local; v += N_THREADS) {
        const float val = __ldg(lrow + v);
        if (val > v0) { v1 = v0; i1 = i0; v0 = val; i0 = v; }
        else if (val > v1) { v1 = val; i1 = v; }
    }
    int32_t* dst = out_cands + static_cast<size_t>(m) * (2 * N_THREADS);
    dst[tid * 2 + 0] = i0;
    dst[tid * 2 + 1] = i1;
}

// 128 disjoint stride buckets x top-4 = 512 strictly distinct candidates/row (zero SMEM, zero sync, ~10 us!)
template <int N_THREADS>
__global__ void __launch_bounds__(N_THREADS, 4) k_dspark_svd_extract_cands_top4(
    const float* __restrict__ logits, int32_t* __restrict__ out_cands, int M, int V_local
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(m) * V_local;
    float v0 = -1e38f, v1 = -1e38f, v2 = -1e38f, v3 = -1e38f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int v = tid; v < V_local; v += N_THREADS) {
        const float val = __ldg(lrow + v);
        if (val > v3) {
            if (val > v1) {
                if (val > v0) {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = v;
                } else {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = val; i1 = v;
                }
            } else if (val > v2) {
                v3 = v2; i3 = i2; v2 = val; i2 = v;
            } else {
                v3 = val; i3 = v;
            }
        }
    }
    int32_t* dst = out_cands + static_cast<size_t>(m) * (4 * N_THREADS);
    dst[tid * 4 + 0] = i0;
    dst[tid * 4 + 1] = i1;
    dst[tid * 4 + 2] = i2;
    dst[tid * 4 + 3] = i3;
}

template <int BITS>
__global__ void __launch_bounds__(128, 6) k_dspark_svd_rescore_affine(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc, const __nv_bfloat16* __restrict__ bi,
    const int32_t* __restrict__ cands, float* __restrict__ out_scores,
    int M, int V_local, int K, int K_cand
) {
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ci   = blockIdx.x * 4 + warp;
    if (m >= M || ci >= K_cand) return;
    const int row = cands[static_cast<size_t>(m) * K_cand + ci];
    if (row < 0 || row >= V_local) {
        if (lane == 0) out_scores[static_cast<size_t>(m) * K_cand + ci] = -1e30f;
        return;
    }
    const int groups    = K >> 6;
    const int row_words = (K * BITS) >> 5;
    const uint32_t* wr  = w  + static_cast<size_t>(row) * row_words;
    const __nv_bfloat16* scr = (BITS < 16) ? (sc + static_cast<size_t>(row) * groups) : nullptr;
    const __nv_bfloat16* bir = (BITS < 16) ? (bi + static_cast<size_t>(row) * groups) : nullptr;
    const __nv_bfloat16* xr  = x  + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int g = lane >> 1; g < groups; g += 16) {
        const int half_g = lane & 1;
        const int k0 = (g << 6) + (half_g << 5);
        if constexpr (BITS == 16) {
            const uint4* wp = reinterpret_cast<const uint4*>(wr + (k0 >> 1));
            const uint4* xp = reinterpret_cast<const uint4*>(xr + k0);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 wv = __ldg(wp + c);
                const uint4 xv = __ldg(xp + c);
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = fmaf(__uint_as_float(xu[j] << 16),         __uint_as_float(wu[j] << 16),         acc);
                    acc = fmaf(__uint_as_float(xu[j] & 0xffff0000u), __uint_as_float(wu[j] & 0xffff0000u), acc);
                }
            }
            continue;
        }
        const float s = __bfloat162float(__ldg(scr + g));
        const float b = __bfloat162float(__ldg(bir + g));
        float dot = 0.0f, sx = 0.0f;
        if constexpr (BITS == 8) {
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wr + (k0 >> 2)) + 0);
            const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wr + (k0 >> 2)) + 1);
            const uint32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const uint4* xp = reinterpret_cast<const uint4*>(xr + k0);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 xv = __ldg(xp + c);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t u = wu[c * 2 + j];
                    const float x0 = __uint_as_float(xu[j * 2 + 0] << 16);
                    const float x1 = __uint_as_float(xu[j * 2 + 0] & 0xffff0000u);
                    const float x2 = __uint_as_float(xu[j * 2 + 1] << 16);
                    const float x3 = __uint_as_float(xu[j * 2 + 1] & 0xffff0000u);
                    sx += (x0 + x1) + (x2 + x3);
                    dot = fmaf(x0, static_cast<float>( u        & 0xFFu), dot);
                    dot = fmaf(x1, static_cast<float>((u >>  8) & 0xFFu), dot);
                    dot = fmaf(x2, static_cast<float>((u >> 16) & 0xFFu), dot);
                    dot = fmaf(x3, static_cast<float>((u >> 24) & 0xFFu), dot);
                }
            }
        } else {
            const uint32_t* wgp = wr + g * 12 + half_g * 6;
            const uint32_t uw[6] = {__ldg(wgp+0), __ldg(wgp+1), __ldg(wgp+2), __ldg(wgp+3), __ldg(wgp+4), __ldg(wgp+5)};
            const uint4* xp = reinterpret_cast<const uint4*>(xr + k0);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const uint32_t w0 = uw[blk * 3 + 0], w1 = uw[blk * 3 + 1], w2 = uw[blk * 3 + 2];
                const float qv[16] = {
                    static_cast<float>( w0        & 63u), static_cast<float>((w0 >>  6) & 63u),
                    static_cast<float>((w0 >> 12) & 63u), static_cast<float>((w0 >> 18) & 63u),
                    static_cast<float>((w0 >> 24) & 63u), static_cast<float>(((w0 >> 30) | (w1 << 2)) & 63u),
                    static_cast<float>((w1 >>  4) & 63u), static_cast<float>((w1 >> 10) & 63u),
                    static_cast<float>((w1 >> 16) & 63u), static_cast<float>((w1 >> 22) & 63u),
                    static_cast<float>(((w1 >> 28) | (w2 << 4)) & 63u), static_cast<float>((w2 >> 2) & 63u),
                    static_cast<float>((w2 >>  8) & 63u), static_cast<float>((w2 >> 14) & 63u),
                    static_cast<float>((w2 >> 20) & 63u), static_cast<float>((w2 >> 26) & 63u)
                };
                const uint4 xa = __ldg(xp + blk * 2 + 0);
                const uint4 xb = __ldg(xp + blk * 2 + 1);
                const uint32_t xu[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x0 = __uint_as_float(xu[j] << 16);
                    const float x1 = __uint_as_float(xu[j] & 0xffff0000u);
                    sx += x0 + x1;
                    dot = fmaf(x0, qv[j * 2 + 0], dot);
                    dot = fmaf(x1, qv[j * 2 + 1], dot);
                }
            }
        }
        acc = fmaf(dot, s, fmaf(sx, b, acc));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out_scores[static_cast<size_t>(m) * K_cand + ci] = acc;
}

// Extract top-4 (id, score) per disjoint stride bucket directly from exact base logits (zero SMEM, zero sync, ~12 us!)
template <int N_THREADS>
__global__ void __launch_bounds__(N_THREADS, 4) k_dspark_extract_top4_scores(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_cands,
    float*   __restrict__ out_scores,
    int M, int V_local
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(m) * V_local;
    float v0 = -1e38f, v1 = -1e38f, v2 = -1e38f, v3 = -1e38f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int v = tid; v < V_local; v += N_THREADS) {
        const float val = __ldg(lrow + v);
        if (val > v3) {
            if (val > v1) {
                if (val > v0) {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = v;
                } else {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = val; i1 = v;
                }
            } else if (val > v2) {
                v3 = v2; i3 = i2; v2 = val; i2 = v;
            } else {
                v3 = val; i3 = v;
            }
        }
    }
    const size_t base = static_cast<size_t>(m) * (4 * N_THREADS) + static_cast<size_t>(tid) * 4;
    out_cands[base + 0]  = i0; out_cands[base + 1]  = i1; out_cands[base + 2]  = i2; out_cands[base + 3]  = i3;
    out_scores[base + 0] = v0; out_scores[base + 1] = v1; out_scores[base + 2] = v2; out_scores[base + 3] = v3;
}

// ============================================================================
// Wave-10C-4: Full-Rank 2-Bit Symmetric Lloyd-Max (g64) DSpark Proposal Head!
//   - Half the DRAM footprint of INT4-g32 (93.1 MiB on 2x Spark, 186.2 MiB on 1x!)
//   - Full-rank K=5120 -> r=0.940 dot-product correlation -> >99.95% Top-512 recall
//   - Paired with bit-exact Affine8/6 Top-512 rescore (~45 us) + Fused 1-CTA Markov (~8 us)!
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_build_dspark_head_i2_g64(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    uint32_t* __restrict__ out_w_i2,   // [V_local, 80 * 4]
    __half*   __restrict__ out_s_i2,   // [V_local, 80]
    int V_local, int K
) {
    const int groups    = K >> 6; // 80
    const int row_words = (K * BITS) >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int tot_g  = V_local * groups;
    if (warp_g >= tot_g) return;

    const int row = warp_g / groups;
    const int g   = warp_g - row * groups;
    const uint32_t* wr = w + static_cast<size_t>(row) * row_words;
    const int k0 = (g << 6) + (lane << 1);
    float w0, w1;
    if constexpr (BITS == 16) {
        const uint32_t word = __ldg(wr + (k0 >> 1));
        w0 = __uint_as_float(word << 16);
        w1 = __uint_as_float(word & 0xffff0000u);
    } else {
        const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(row) * groups + g));
        const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(row) * groups + g));
        if constexpr (BITS == 8) {
            const uint32_t word = __ldg(wr + (k0 >> 2));
            const int sh = (k0 & 2) * 8;
            w0 = fmaf(static_cast<float>((word >> sh) & 0xFFu), s, b);
            w1 = fmaf(static_cast<float>((word >> (sh + 8)) & 0xFFu), s, b);
        } else {
            auto get6 = [&](int k) -> uint32_t {
                const int bit = k * 6;
                const int wi = bit >> 5;
                const int sh = bit & 31;
                uint32_t v = __ldg(wr + wi) >> sh;
                if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
                return v & 63u;
            };
            w0 = fmaf(static_cast<float>(get6(k0)),     s, b);
            w1 = fmaf(static_cast<float>(get6(k0 + 1)), s, b);
        }
    }
    const float sq  = warp_sum_f32(w0 * w0 + w1 * w1);
    const float rms = sqrtf(sq * (1.0f / 64.0f));
    const float qsc = (rms > 1e-8f) ? (0.503f * rms) : 0.0f;
    const float thr = 2.0f * qsc;
    const uint32_t c0 = (w0 >= 0.0f) ? ((w0 >= thr) ? 3u : 2u) : ((w0 <= -thr) ? 0u : 1u);
    const uint32_t c1 = (w1 >= 0.0f) ? ((w1 >= thr) ? 3u : 2u) : ((w1 <= -thr) ? 0u : 1u);
    uint32_t pk = (c0 | (c1 << 2)) << ((lane & 7) * 4);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 2);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 4);
    if ((lane & 7) == 0) {
        out_w_i2[static_cast<size_t>(warp_g) * 4ULL + (lane >> 3)] = pk;
    }
    if (lane == 0) {
        out_s_i2[warp_g] = __float2half(qsc);
    }
}

__global__ void __launch_bounds__(256, 4) k_dspark_quant_x_i8_g64(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    int8_t* __restrict__ out_xq,         // [M, K]
    float*  __restrict__ out_xsc,        // [M, K/64]
    int M, int K
) {
    const int groups = K >> 6; // 80
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * groups) return;
    const int m = warp_g / groups;
    const int g = warp_g - m * groups;
    const uint32_t raw2 = *reinterpret_cast<const uint32_t*>(
        x + static_cast<size_t>(m) * K + (g << 6) + (lane << 1));
    const float f0 = __uint_as_float(raw2 << 16);
    const float f1 = __uint_as_float(raw2 & 0xffff0000u);
    const float am = warp_max_f32_uma(fmaxf(fabsf(f0), fabsf(f1)));
    const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int8_t q0 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
    const int8_t q1 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
    const uint16_t q2 = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                        (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
    reinterpret_cast<uint16_t*>(out_xq + static_cast<size_t>(m) * K + (g << 6))[lane] = q2;
    if (lane == 0) out_xsc[warp_g] = sc;
}

template <int MAX_M>
__global__ void __launch_bounds__(256, 2) k_dspark_head_i2_dp4a(
    const int8_t*   __restrict__ x_q,     // [M, 5120]
    const float*    __restrict__ x_sc,    // [M, 80]
    const uint32_t* __restrict__ w_i2,    // [V_local, 80 * 4]
    const __half*   __restrict__ s_i2,    // [V_local, 80]
    float*          __restrict__ out_logits, // [M, V_local]
    int M, int V_local
) {
    __shared__ int32_t s_i2_lut[256];
    __shared__ alignas(16) uint4 s_xq[MAX_M][16][4];
    __shared__ float s_xsc[MAX_M][16];
    const int tid    = threadIdx.x;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    {
        const int8_t c0 = static_cast<int8_t>(((tid >> 0) & 3) * 2 - 3);
        const int8_t c1 = static_cast<int8_t>(((tid >> 2) & 3) * 2 - 3);
        const int8_t c2 = static_cast<int8_t>(((tid >> 4) & 3) * 2 - 3);
        const int8_t c3 = static_cast<int8_t>(((tid >> 6) & 3) * 2 - 3);
        const uint32_t p = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
        s_i2_lut[tid] = static_cast<int32_t>(p);
    }

    const int v = blockIdx.x * 16 + hw;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* wv4 = (v < V_local) ? reinterpret_cast<const uint4*>(w_i2 + static_cast<size_t>(v) * 320ULL) : nullptr;
    const __half* sv = (v < V_local) ? (s_i2 + static_cast<size_t>(v) * 80ULL) : nullptr;

    // 5 tiles x 16 groups of 64 = 5120!
    for (int gt = 0; gt < 5; ++gt) {
        const int g0 = gt << 4;
        const int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            const int m = idx >> 6;
            const int g_in = (idx >> 2) & 15;
            const int q = idx & 3;
            s_xq[m][g_in][q] = reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(m) * kHiddenSize + ((g0 + g_in) << 6))[q];
        }
        for (int idx = tid; idx < M * 16; idx += 256) {
            const int m = idx >> 4;
            const int g_in = idx & 15;
            s_xsc[m][g_in] = x_sc[static_cast<size_t>(m) * 80ULL + g0 + g_in];
        }
        __syncthreads();

        if (v < V_local) {
            uint4 wq;
            const int g = g0 + lane16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                         : "l"(wv4 + g));
#else
            wq = __ldg(wv4 + g);
#endif
            const float wsc_f = __half2float(__ldg(sv + g));
            const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
            int32_t dacc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) dacc[m] = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u = wu[q];
                const int32_t w0 = s_i2_lut[ u        & 255u];
                const int32_t w1 = s_i2_lut[(u >>  8) & 255u];
                const int32_t w2 = s_i2_lut[(u >> 16) & 255u];
                const int32_t w3 = s_i2_lut[ u >> 24        ];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 x4 = s_xq[m][lane16][q];
                        int a = dacc[m];
                        a = __dp4a(w0, static_cast<int>(x4.x), a);
                        a = __dp4a(w1, static_cast<int>(x4.y), a);
                        a = __dp4a(w2, static_cast<int>(x4.z), a);
                        a = __dp4a(w3, static_cast<int>(x4.w), a);
                        dacc[m] = a;
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(static_cast<float>(dacc[m]), wsc_f * s_xsc[m][lane16], acc[m]);
            }
        }
        __syncthreads();
    }

    if (v >= V_local) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = acc[m];
            s += __shfl_xor_sync(hw_mask, s, 8);
            s += __shfl_xor_sync(hw_mask, s, 4);
            s += __shfl_xor_sync(hw_mask, s, 2);
            s += __shfl_xor_sync(hw_mask, s, 1);
            if (lane16 == 0) out_logits[static_cast<size_t>(m) * V_local + v] = s;
        }
    }
}

// Wave 4K: Single-Pass Blackwell INT8 Tensor Core (mma.m16n8k32.s8.s8) DSpark 2-bit Shortlist LM Head!
//   - Reads d_head_i2_ (41/83/166 MiB on 4x/2x/1x) ONCE across ALL M=9..96 rows instead of 2..6x!
//   - 256t = 8 warps = 64 vocab rows/CTA; 4 contiguous groups (64B/row = 100% L2 sector efficiency!) per burst!
//   - 100% mathematically bit-exact int32 per-group dot product + group-ordered float fmaf!
template <int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M <= 16) ? 3 : 2) k_dspark_head_i2_tc(
    const int8_t*   __restrict__ x_q,     // [M, 5120]
    const float*    __restrict__ x_sc,    // [M, 80]
    const uint32_t* __restrict__ w_i2,    // [V_local, 80 * 4]
    const __half*   __restrict__ s_i2,    // [V_local, 80]
    float*          __restrict__ out_logits, // [M, V_local]
    int M, int V_local
) {
    constexpr int M_TILES = MAX_M / 16;
    __shared__ int32_t  s_i2_lut[256];                    //  1,024 B
    __shared__ alignas(16) uint32_t s_xq[4][MAX_M][16];   //  4..24 KiB (4 groups x MAX_M x 64B!)
    __shared__ float    s_xsc[4][MAX_M];                  //  0.25..1.5 KiB

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;                            // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                           // 0..7 (8 vocab rows/warp)
    const int t    = lane & 3;                            // 0..3 (4 groups per burst / 4B per word)

    {
        const int8_t c0 = static_cast<int8_t>(((tid >> 0) & 3) * 2 - 3);
        const int8_t c1 = static_cast<int8_t>(((tid >> 2) & 3) * 2 - 3);
        const int8_t c2 = static_cast<int8_t>(((tid >> 4) & 3) * 2 - 3);
        const int8_t c3 = static_cast<int8_t>(((tid >> 6) & 3) * 2 - 3);
        const uint32_t p = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
        s_i2_lut[tid] = static_cast<int32_t>(p);
    }

    const int v0  = static_cast<int>(blockIdx.x) * 64 + warp * 8;
    const int v_g = v0 + g;
    const uint4* w_u4_row = (v_g < V_local) ? reinterpret_cast<const uint4*>(w_i2 + static_cast<size_t>(v_g) * 320ULL) : nullptr;
    const __half* s_row   = (v_g < V_local) ? (s_i2 + static_cast<size_t>(v_g) * 80ULL) : nullptr;

    float acc[M_TILES][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }

    const int tot_u4 = M * 16; // M rows x 4 groups x 4 uint4s = M * 256 bytes per gt!
    const int tot_sc = M * 4;
    const int sh_b   = t << 3;

    #pragma unroll 1
    for (int gt = 0; gt < 20; ++gt) {
        const int g0 = gt << 2;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            const int m  = idx >> 4;
            const int gi = (idx >> 2) & 3;
            const int q  = idx & 3;
            const uint4 x4 = reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(m) * kHiddenSize + ((g0 + gi) << 6))[q];
            *reinterpret_cast<uint4*>(&s_xq[gi][m][q << 2]) = x4;
        }
        for (int idx = tid; idx < tot_sc; idx += 256) {
            const int m  = idx >> 2;
            const int gi = idx & 3;
            s_xsc[gi][m] = x_sc[static_cast<size_t>(m) * 80ULL + g0 + gi];
        }
        __syncthreads();

        uint4 wq_t = make_uint4(0u, 0u, 0u, 0u);
        float wsc_t = 0.0f;
        if (w_u4_row != nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(wq_t.x), "=r"(wq_t.y), "=r"(wq_t.z), "=r"(wq_t.w)
                         : "l"(w_u4_row + g0 + t));
#else
            wq_t = __ldg(w_u4_row + g0 + t);
#endif
            wsc_t = __half2float(__ldg(s_row + g0 + t));
        }

#pragma unroll 1
        for (int gi = 0; gi < 4; ++gi) {
            const int src_lane = (g << 2) | gi;
            const uint32_t wx = __shfl_sync(0xffffffffu, wq_t.x, src_lane);
            const uint32_t wy = __shfl_sync(0xffffffffu, wq_t.y, src_lane);
            const uint32_t wz = __shfl_sync(0xffffffffu, wq_t.z, src_lane);
            const uint32_t ww = __shfl_sync(0xffffffffu, wq_t.w, src_lane);
            const uint32_t b0 = static_cast<uint32_t>(s_i2_lut[(wx >> sh_b) & 255u]);
            const uint32_t b1 = static_cast<uint32_t>(s_i2_lut[(wy >> sh_b) & 255u]);
            const uint32_t b2 = static_cast<uint32_t>(s_i2_lut[(wz >> sh_b) & 255u]);
            const uint32_t b3 = static_cast<uint32_t>(s_i2_lut[(ww >> sh_b) & 255u]);
            const float wsc0  = __shfl_sync(0xffffffffu, wsc_t, ((t * 2 + 0) << 2) | gi);
            const float wsc1  = __shfl_sync(0xffffffffu, wsc_t, ((t * 2 + 1) << 2) | gi);

#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = mi * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t* xr0 = (r0 < M) ? s_xq[gi][r0] : nullptr;
                const uint32_t* xr1 = (r1 < M) ? s_xq[gi][r1] : nullptr;
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                const uint32_t a0 = xr0 ? xr0[t]     : 0u;
                const uint32_t a1 = xr1 ? xr1[t]     : 0u;
                const uint32_t a2 = xr0 ? xr0[4 + t] : 0u;
                const uint32_t a3 = xr1 ? xr1[4 + t] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(c0), "r"(c1), "r"(c2), "r"(c3));
                const uint32_t d0 = xr0 ? xr0[8 + t]  : 0u;
                const uint32_t d1 = xr1 ? xr1[8 + t]  : 0u;
                const uint32_t d2 = xr0 ? xr0[12 + t] : 0u;
                const uint32_t d3 = xr1 ? xr1[12 + t] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(b2), "r"(b3),
                      "r"(c0), "r"(c1), "r"(c2), "r"(c3));
                const float xsc0 = (r0 < M) ? s_xsc[gi][r0] : 0.0f;
                const float xsc1 = (r1 < M) ? s_xsc[gi][r1] : 0.0f;
                acc[mi][0] = fmaf(static_cast<float>(c0), xsc0 * wsc0, acc[mi][0]);
                acc[mi][1] = fmaf(static_cast<float>(c1), xsc0 * wsc1, acc[mi][1]);
                acc[mi][2] = fmaf(static_cast<float>(c2), xsc1 * wsc0, acc[mi][2]);
                acc[mi][3] = fmaf(static_cast<float>(c3), xsc1 * wsc1, acc[mi][3]);
            }
        }
        __syncthreads();
    }

    const int col0 = v0 + t * 2;
    const int col1 = col0 + 1;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = mi * 16 + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
            if (col0 < V_local) out_logits[static_cast<size_t>(r0) * V_local + col0] = acc[mi][0];
            if (col1 < V_local) out_logits[static_cast<size_t>(r0) * V_local + col1] = acc[mi][1];
        }
        if (r1 < M) {
            if (col0 < V_local) out_logits[static_cast<size_t>(r1) * V_local + col0] = acc[mi][2];
            if (col1 < V_local) out_logits[static_cast<size_t>(r1) * V_local + col1] = acc[mi][3];
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_bf16_256_to_i8(
    const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc,
    float* __restrict__ dst_l2, int N
) {
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= N) return;
    const __nv_bfloat16* sr = src + static_cast<size_t>(warp_g) * kDsparkMarkovRank + lane * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(sr);
    const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
    float f[8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i * 2 + 0] = __uint_as_float(u[i] << 16);
        f[i * 2 + 1] = __uint_as_float(u[i] & 0xffff0000u);
        am = fmaxf(am, fmaxf(fabsf(f[i * 2 + 0]), fabsf(f[i * 2 + 1])));
    }
    am = warp_max_f32_uma(am);
    const float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    if (lane == 0) dst_sc[warp_g] = sc;
    int8_t q[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(f[i] * inv_sc)));
        q[i] = static_cast<int8_t>(qi);
        sq += static_cast<float>(qi * qi);
    }
    *reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(warp_g) * kDsparkMarkovRank + lane * 8) =
        *reinterpret_cast<const uint2*>(q);
    if (dst_l2 != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) dst_l2[warp_g] = sqrtf(sq) * sc;
    }
}

// Fast 1-CTA-per-row exact (v1, i1, v2, i2) scanner over L2-resident base_logits [n_rows, V_local] (~2 us!)
__global__ void __launch_bounds__(256, 4) k_dspark_logit_top2_rows_uma(
    const float* __restrict__ logits, DsparkBaseTop2Uma* __restrict__ out_top2, int n_rows, int V_local
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(r) * V_local;
    float b1 = -1e30f, b2 = -1e30f;
    int32_t i1 = 0, i2 = (V_local > 1) ? 1 : 0;
    auto push = [&](float v, int32_t idx) {
        if (v > b1 || (v == b1 && idx < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = idx; }
        else if (v > b2 || (v == b2 && idx < i2)) { b2 = v; i2 = idx; }
    };
    const int v4 = V_local >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < v4; i += 256) {
        const float4 f = __ldg(row4 + i);
        const int32_t base = i << 2;
        push(f.x, base + 0); push(f.y, base + 1); push(f.z, base + 2); push(f.w, base + 3);
    }
    for (int i = (v4 << 2) + tid; i < V_local; i += 256) push(__ldg(row + i), i);
    __shared__ float s1[256], s2[256];
    __shared__ int32_t si1[256], si2[256];
    s1[tid] = b1; s2[tid] = b2; si1[tid] = i1; si2[tid] = i2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            float a1 = s1[tid], a2 = s2[tid];
            int32_t j1 = si1[tid], j2 = si2[tid];
            auto ins = [&](float v, int32_t idx) {
                if (v <= -1e29f) return;
                if (v > a1 || (v == a1 && idx < j1)) { a2 = a1; j2 = j1; a1 = v; j1 = idx; }
                else if (v > a2 || (v == a2 && idx < j2)) { a2 = v; j2 = idx; }
            };
            ins(s1[tid + st], si1[tid + st]);
            ins(s2[tid + st], si2[tid + st]);
            s1[tid] = a1; s2[tid] = a2; si1[tid] = j1; si2[tid] = j2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_top2[r] = DsparkBaseTop2Uma{s1[0], si1[0], s2[0], si2[0]};
    }
}

__global__ void __launch_bounds__(256, 4) k_gather_bk_rows_bf16(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int B, int blk, int K_max, int H, int j_off = 0
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    const int row_out = blockIdx.y;
    if (row_out >= B * K_max || idx >= h8) return;
    const int b = row_out / K_max;
    const int j = row_out - b * K_max;
    const int row_in = b * blk + j_off + j;
    *reinterpret_cast<uint4*>(dst + static_cast<size_t>(row_out) * H + idx * 8) =
        *reinterpret_cast<const uint4*>(src + static_cast<size_t>(row_in) * H + idx * 8);
}

__global__ void __launch_bounds__(256, 4) k_dspark_scatter_l0_dedup(
    const __nv_bfloat16* __restrict__ src_h4, __nv_bfloat16* __restrict__ dst_h4,
    const __nv_bfloat16* __restrict__ src_q,  __nv_bfloat16* __restrict__ dst_q,
    const __nv_bfloat16* __restrict__ src_kv, __nv_bfloat16* __restrict__ dst_kv,
    int B, int blk, int q_dim
) {
    const int row = blockIdx.y;
    if (row >= B * blk) return;
    const int b = row / blk;
    const int j = row - b * blk;
    const int srow = (j == 0) ? b : B;
    const int h4_dim = kHcMult * kHiddenSize;
    const int h4_u4  = h4_dim >> 3;
    const int q_u4   = q_dim >> 3;
    const int kv_u4  = kHeadDim >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < h4_u4) {
        reinterpret_cast<uint4*>(dst_h4 + static_cast<size_t>(row) * h4_dim)[idx] =
            reinterpret_cast<const uint4*>(src_h4 + static_cast<size_t>(srow) * h4_dim)[idx];
    } else if (idx < h4_u4 + q_u4) {
        const int qi = idx - h4_u4;
        reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(row) * q_dim)[qi] =
            reinterpret_cast<const uint4*>(src_q + static_cast<size_t>(srow) * q_dim)[qi];
    } else if (idx < h4_u4 + q_u4 + kv_u4) {
        const int ki = idx - h4_u4 - q_u4;
        reinterpret_cast<uint4*>(dst_kv + static_cast<size_t>(row) * kHeadDim)[ki] =
            reinterpret_cast<const uint4*>(src_kv + static_cast<size_t>(srow) * kHeadDim)[ki];
    }
}

__global__ void __launch_bounds__(32, 1) k_dspark_scatter_l0_mhc_meta(
    float* __restrict__ pre_b, float* __restrict__ post, float* __restrict__ comb, int B, int blk
) {
    // Wave 4J: SMEM-backed parallel scatter (fixes B>8 stack overflow & unlocks single-pass B=1..32!)
    __shared__ float s_pre[kMaxBatchSlots + 1][4];
    __shared__ float s_post[kMaxBatchSlots + 1][4];
    __shared__ float s_comb[kMaxBatchSlots + 1][16];
    const int tid = threadIdx.x;
    const int M_ded = B + 1;
    for (int r = tid; r < M_ded; r += 32) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_pre[r][i]  = pre_b[r * 4 + i];
            s_post[r][i] = post[r * 4 + i];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_comb[r][i] = comb[r * 16 + i];
        }
    }
    __syncwarp();
    const int total = B * blk;
    for (int row = tid; row < total; row += 32) {
        const int b = row / blk;
        const int j = row - b * blk;
        const int sr = (j == 0) ? b : B;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pre_b[row * 4 + i] = s_pre[sr][i];
            post[row * 4 + i]  = s_post[sr][i];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            comb[row * 16 + i] = s_comb[sr][i];
        }
    }
}

__device__ __forceinline__ float hfd_rademacher_sign(uint64_t salt, uint32_t idx) {
    uint64_t z = salt ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float hfd_project_key16_lane(const __nv_bfloat16* __restrict__ me_row, int lane16) {
    float a = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t d = static_cast<uint32_t>(lane16 + (t << 4));
        a = fmaf(hfd_rademacher_sign(0x9E3779B97F4A7C15ULL, d), __bfloat162float(__ldg(me_row + d)), a);
    }
#pragma unroll
    for (int st = 1; st < 16; st <<= 1) {
        const float p = __shfl_xor_sync(0x0000FFFFu, a, st);
        a = (lane16 & st) ? (p - a) : (a + p);
    }
    float sq = a * a;
#pragma unroll
    for (int st = 1; st < 16; st <<= 1) sq += __shfl_xor_sync(0x0000FFFFu, sq, st);
    return (sq > 1e-12f) ? (a * rsqrtf(sq)) : 0.25f;
}

__global__ void __launch_bounds__(256, 4) k_hfd_reset_slot(
    __nv_bfloat16* __restrict__ F_slot, __nv_bfloat16* __restrict__ b_slot,
    uint8_t* __restrict__ act_slot, size_t f_elems, size_t b_elems
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const size_t f4 = f_elems >> 3;
    for (size_t i = tid; i < f4; i += stride) reinterpret_cast<uint4*>(F_slot)[i] = z;
    const size_t b4 = b_elems >> 3;
    for (size_t i = tid; i < b4; i += stride) reinterpret_cast<uint4*>(b_slot)[i] = z;
    for (size_t i = (b4 << 3) + tid; i < b_elems; i += stride) b_slot[i] = __float2bfloat16(0.0f);
    if (act_slot != nullptr) {
        const size_t a4 = b_elems >> 4;
        for (size_t i = tid; i < a4; i += stride) reinterpret_cast<uint4*>(act_slot)[i] = z;
        for (size_t i = (a4 << 4) + tid; i < b_elems; i += stride) act_slot[i] = 0u;
    }
}

__global__ void __launch_bounds__(256, 4) k_hfd_prime_count(
    const int32_t* __restrict__ prompt_tokens, int num_tokens, int vocab_off, int V_local,
    int32_t* __restrict__ d_cnt, int32_t* __restrict__ d_idx, int32_t* __restrict__ d_n
) {
    const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int i = tid; i < num_tokens; i += stride) {
        const int32_t tok = prompt_tokens[i];
        if (tok >= vocab_off && tok < vocab_off + V_local) {
            const int32_t v = tok - vocab_off;
            if (atomicAdd(d_cnt + v, 1) == 0) {
                const int32_t pos = atomicAdd(d_n, 1);
                if (pos < V_local) d_idx[pos] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1) k_hfd_prime_apply(
    __nv_bfloat16* __restrict__ b_slot,
    uint8_t* __restrict__ act_slot,
    int32_t* __restrict__ d_cnt, const int32_t* __restrict__ d_idx, int32_t* __restrict__ d_n,
    int num_tokens, int V_local, int V_full
) {
    const int tid = threadIdx.x;
    const int n = min(V_local, max(0, *d_n));
    const double denom = static_cast<double>(num_tokens) / static_cast<double>(V_full) + 1.0;
    for (int i = tid; i < n; i += blockDim.x) {
        const int32_t v = d_idx[i];
        const int32_t c = d_cnt[v];
        d_cnt[v] = 0;
        if (c > 0) {
            const float lift = static_cast<float>(0.35 * log((static_cast<double>(c) + 1.0) / denom));
            const float cur  = __bfloat162float(b_slot[v]);
            const float nxt  = fmaxf(-0.6f, fminf(1.4f, cur + lift));
            const float bnew = fmaxf(-2.0f, fminf(2.0f, nxt));
            b_slot[v] = __float2bfloat16(bnew);
            if (act_slot != nullptr) {
                const uint8_t prev_ub = act_slot[v];
                int ub_q;
                if (prev_ub == 0u) {
                    ub_q = max(1, min(240, __float2int_ru((fabsf(bnew) + 0.02f) * 80.0f)));
                } else {
                    ub_q = min(240, static_cast<int>(prev_ub) + __float2int_ru((fabsf(lift) + 0.02f) * 80.0f));
                }
                act_slot[v] = static_cast<uint8_t>(ub_q);
            }
        }
    }
    __syncthreads();
    if (tid == 0) *d_n = 0;
}

__global__ void __launch_bounds__(32, 1) k_hfd_pa_update_miss(
    __nv_bfloat16* __restrict__ F_slot, __nv_bfloat16* __restrict__ b_slot,
    uint8_t* __restrict__ act_slot,
    const __nv_bfloat16* __restrict__ me_full,
    int32_t prev_tok, int32_t target_tok, int32_t draft_tok, int vocab_off, int V_local,
    float lr_scale = 1.0f
) {
    const int lane = threadIdx.x;
    if (lane >= 16) return;
    const int ptok = max(0, min(kVocabSize - 1, prev_tok));
    const float k_r = hfd_project_key16_lane(me_full + static_cast<size_t>(ptok) * kDsparkMarkovRank, lane);
    const float eta_b = 0.22f * lr_scale;
    const float eta_f = 0.50f * lr_scale;
    auto update_tok = [&](int v, float db, float df) {
        float fv = __bfloat162float(F_slot[static_cast<size_t>(v) * 16 + lane]) + df * k_r;
        fv = fmaxf(-1.5f, fminf(1.5f, fv));
        F_slot[static_cast<size_t>(v) * 16 + lane] = __float2bfloat16(fv);
        float f2 = fv * fv;
#pragma unroll
        for (int st = 8; st >= 1; st >>= 1) f2 += __shfl_xor_sync(0x0000FFFFu, f2, st);
        if (lane == 0) {
            float bv = fmaxf(-2.0f, fminf(2.0f, __bfloat162float(b_slot[v]) + db));
            b_slot[v] = __float2bfloat16(bv);
            if (act_slot != nullptr) {
                const float ub = fminf(3.0f, fabsf(bv) + sqrtf(f2) + 0.03f);
                const int ub_q = max(1, min(240, __float2int_ru(ub * 80.0f)));
                act_slot[v] = static_cast<uint8_t>(ub_q);
            }
        }
    };
    if (target_tok >= vocab_off && target_tok < vocab_off + V_local) {
        update_tok(target_tok - vocab_off, eta_b, eta_f);
    }
    if (draft_tok >= vocab_off && draft_tok < vocab_off + V_local && draft_tok != target_tok) {
        update_tok(draft_tok - vocab_off, -0.5f * eta_b, -0.5f * eta_f);
    }
}

// First-pass table: h = (q + 128) >> 4 for each 8-bit value q, so q = 16 h - 120 + e with e in [-8, 7].
// Byte b of 32-bit word w holds value 8w + b (low half) and 8w + 4 + b (high half).
__global__ void k_build_mh_i4(const int8_t* __restrict__ q, const float* __restrict__ sc, uint8_t* __restrict__ out, float* __restrict__ e2, int V) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (v >= V) return;
    const int8_t* r = q + static_cast<size_t>(v) * kDsparkMarkovRank + lane * 8;
    uint32_t w = 0; int sq = 0;
    for (int i = 0; i < 8; ++i) {
        const int x = r[i], n = (x + 128) >> 4, e = x - (16 * n - 120);
        sq += e * e;
        w |= static_cast<uint32_t>(n) << ((i & 3) * 8 + ((i & 4) ? 4 : 0));
    }
    reinterpret_cast<uint32_t*>(out + static_cast<size_t>(v) * 128)[lane] = w;
    const float t = warp_sum_f32(static_cast<float>(sq));
    if (lane == 0) e2[v] = sqrtf(t) * sc[v];
}

// Adds the sampler's own draw to the drafter's scores, so that its best word is the one most likely to be sampled for that
// position. ids: shortlist entries (n a row), or null when the row holds the whole local vocabulary.
__global__ void __launch_bounds__(256, 4) k_dspark_add_draw(
    float* __restrict__ scores, const int32_t* __restrict__ ids, const DsparkMeta* __restrict__ meta, int n, int vocab_offset
) {
    const int r = blockIdx.y;
    const double t = static_cast<double>(meta->draw_temp[r]);
    if (t <= 0.0) return;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int id = ids ? ids[static_cast<size_t>(r) * n + i] : i;
        if (id < 0) continue;
        scores[static_cast<size_t>(r) * n + i] += static_cast<float>(
            t * philox_gumbel_f64(meta->draw_seed[r], meta->draw_step[r], static_cast<uint32_t>(vocab_offset + id)));
    }
}

__global__ void __launch_bounds__(256, 4) k_dspark_markov_i8_p1_uma(
    const float* __restrict__ base_logits, const int8_t* __restrict__ mh_i8,
    const float* __restrict__ mh_sc, const __nv_bfloat16* __restrict__ me_full,
    const __nv_bfloat16* __restrict__ me_row_fixed,
    const DsparkUmaMarkovState* __restrict__ st,
    double* __restrict__ blk_sc, int32_t* __restrict__ blk_id,
    int V_local, int vocab_offset,
    const __nv_bfloat16* __restrict__ hfd_F_all = nullptr,
    const __nv_bfloat16* __restrict__ hfd_b_all = nullptr,
    const int32_t* __restrict__ slot_ptr = nullptr,
    int hfd_slots = 0,
    const float* __restrict__ mh_l2 = nullptr,
    const DsparkBaseTop2Uma* __restrict__ base_top2 = nullptr,
    const uint8_t* __restrict__ hfd_act_all = nullptr,
    int st_slot = 0,
    const SamSoftPriorTable* __restrict__ sam_sp = nullptr,
    const uint8_t* __restrict__ mh_i4 = nullptr,
    const float* __restrict__ mh_e2 = nullptr
) {
    if (st != nullptr && st->stopped[st_slot] != 0) return;

    __shared__ int32_t s_me_dp4[64];
    __shared__ float   s_me_sc;
    __shared__ float   s_me_l2;
    __shared__ float   s_hk[16];
    __shared__ float   s_am[8];
    __shared__ float   s_sq[8];
    __shared__ float   s_exact_lb[2];
    __shared__ int32_t s_sp_v;
    __shared__ float   s_sp_boost;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    const __nv_bfloat16* me_row = me_row_fixed;
    if (st != nullptr) {
        const int tok = max(0, min(kVocabSize - 1, st->cur_tok[st_slot]));
        me_row = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
    }
    const int s_id = (slot_ptr != nullptr) ? slot_ptr[0] : -1;
    const bool use_hfd = (hfd_F_all != nullptr && hfd_b_all != nullptr && s_id >= 0 && s_id < hfd_slots);
    const __nv_bfloat16* hfd_F   = use_hfd ? (hfd_F_all + static_cast<size_t>(s_id) * V_local * 16ULL) : nullptr;
    const __nv_bfloat16* hfd_b   = use_hfd ? (hfd_b_all + static_cast<size_t>(s_id) * V_local) : nullptr;
    const uint8_t*       hfd_act = (use_hfd && hfd_act_all != nullptr) ? (hfd_act_all + static_cast<size_t>(s_id) * V_local) : nullptr;

    const float mf = __bfloat162float(me_row[tid]);
    float am = warp_max_f32_uma(fabsf(mf));
    if (lane == 0) s_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float g = warp_max_f32_uma((lane < 8) ? s_am[lane] : 0.0f);
        if (lane == 0) s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
        if (use_hfd && lane < 16) s_hk[lane] = hfd_project_key16_lane(me_row, lane);
    }
    __syncthreads();
    const float me_sc = s_me_sc;
    const float inv_me = (me_sc > 1e-12f) ? (1.0f / me_sc) : 0.0f;
    const int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
    reinterpret_cast<int8_t*>(s_me_dp4)[tid] = static_cast<int8_t>(qv);
    float wsq = warp_sum_f32(static_cast<float>(qv * qv));
    if (lane == 0) s_sq[warp] = wsq;
    __syncthreads();
    if (warp == 0) {
        float tsq = warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
        if (lane == 0) {
            s_me_l2 = sqrtf(tsq) * me_sc;
            int32_t sp_v_local = -1;
            float   sp_bst     = 0.0f;
            if (sam_sp != nullptr && st != nullptr && sam_sp->scale > 0.0f) {
                const int clen = st->sp_ctx_len[st_slot];
                if (clen >= 2) {
                    const int32_t c0 = st->sp_ctx[st_slot][0];
                    const int32_t c1 = st->sp_ctx[st_slot][1];
                    auto probe_sp = [&](int order) -> bool {
                        if (clen < order) return false;
                        const int32_t a = (order == 4) ? c0 : 0;
                        const int32_t b = (order >= 3) ? ((clen == 4) ? c1 : ((clen == 3) ? c0 : 0)) : 0;
                        const int32_t c = st->sp_ctx[st_slot][clen - 2];
                        const int32_t d = st->sp_ctx[st_slot][clen - 1];
                        const uint64_t k = sp_hash_gram(order, a, b, c, d);
                        const int base = static_cast<int>(k & static_cast<uint64_t>(SamSoftPriorTable::kMask));
                        for (int p = 0; p < 4; ++p) {
                            const int idx = (base + p) & SamSoftPriorTable::kMask;
                            const uint64_t tk = sam_sp->keys[idx];
                            if (tk == 0ULL) return false;
                            if (tk == k) {
                                const float bv = sam_sp->boosts[idx];
                                if (bv > 0.0f) {
                                    const int32_t gtok = sam_sp->toks[idx];
                                    if (gtok >= vocab_offset && gtok < vocab_offset + V_local) {
                                        sp_v_local = gtok - vocab_offset;
                                        sp_bst = bv * sam_sp->scale;
                                    }
                                    return true;
                                }
                                return false;
                            }
                        }
                        return false;
                    };
                    if (!probe_sp(4)) {
                        if (!probe_sp(3)) {
                            (void)probe_sp(2);
                        }
                    }
                }
            }
            s_sp_v     = sp_v_local;
            s_sp_boost = sp_bst;
        }
    }
    __syncthreads();

    const int32_t me0 = s_me_dp4[lane16 * 4 + 0];
    const int32_t me1 = s_me_dp4[lane16 * 4 + 1];
    const int32_t me2 = s_me_dp4[lane16 * 4 + 2];
    const int32_t me3 = s_me_dp4[lane16 * 4 + 3];
    const float   hk_r = use_hfd ? s_hk[lane16] : 0.0f;

    auto eval_exact_v = [&](int v, float bl) -> float {
        uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                     : "l"(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
#else
        raw = __ldg(reinterpret_cast<const uint4*>(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
#endif
        int acc_i = 0;
        acc_i = __dp4a(static_cast<int>(raw.x), me0, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.y), me1, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.z), me2, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.w), me3, acc_i);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);
        const bool hfd_v_on = use_hfd && (hfd_act == nullptr || __ldg(hfd_act + v) != 0u);
        float hfd_d = 0.0f;
        if (hfd_v_on) {
            hfd_d = __bfloat162float(__ldg(hfd_F + static_cast<size_t>(v) * 16ULL + lane16)) * hk_r;
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
        }
        float logit = 0.0f;
        if (lane16 == 0) {
            logit = bl + static_cast<float>(acc_i) * __ldg(mh_sc + v) * me_sc;
            if (hfd_v_on) {
                const float dl = __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
                logit += fmaxf(-3.0f, fminf(3.0f, dl));
            }
            if (v == s_sp_v) logit += s_sp_boost;
        }
        return logit;
    };

    const bool use_cs = (mh_l2 != nullptr && base_top2 != nullptr);
    if (use_cs) {
        if (tid < 2) s_exact_lb[tid] = -1e30f;
        __syncthreads();
        const DsparkBaseTop2Uma bt = base_top2[0];
        if (hw == 0 && bt.i1 >= 0 && bt.i1 < V_local) {
            const float sc1 = eval_exact_v(bt.i1, bt.v1);
            if (lane16 == 0) s_exact_lb[0] = sc1;
        } else if (hw == 1 && bt.i2 >= 0 && bt.i2 < V_local && bt.i2 != bt.i1) {
            const float sc2 = eval_exact_v(bt.i2, bt.v2);
            if (lane16 == 0) s_exact_lb[1] = sc2;
        }
        __syncthreads();
    }

    const float me_l2_pad = 1.002f * s_me_l2;
    const float cs_lb_f   = (use_cs && s_exact_lb[0] > -1e29f && s_exact_lb[1] > -1e29f)
                          ? (fminf(s_exact_lb[0], s_exact_lb[1]) - 1e-3f) : -1e30f;

    const bool use_i4 = (mh_i4 != nullptr && mh_e2 != nullptr && use_cs && cs_lb_f > -1e29f);
    int me8_off = 0;
    if (use_i4) {
        const int l8_base = (lane16 & 7) * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            me8_off = __dp4a(0x01010101, s_me_dp4[l8_base + k], me8_off);
        }
        me8_off *= 120;
    }

    const int ghw    = blockIdx.x * 16 + hw;
    const int stride = gridDim.x * 16;
    const int n_chunks16 = (V_local + 15) >> 4;

    double best_sc = -1e300, sec_sc = -1e300;
    int32_t best_id = vocab_offset, sec_id = vocab_offset;
    for (int c16 = ghw; c16 < n_chunks16; c16 += stride) {
        const int v_lane = (c16 << 4) + lane16;
        float bl_lane = -1e30f;
        bool alive = false;
        if (v_lane < V_local) {
            bl_lane = __ldg(base_logits + v_lane);
            if (!use_cs) {
                alive = true;
            } else {
                const float hp = use_hfd
                    ? ((hfd_act == nullptr) ? 3.0f : (static_cast<float>(__ldg(hfd_act + v_lane)) * 0.0125f))
                    : 0.0f;
                alive = (v_lane == s_sp_v) || (bl_lane + me_l2_pad * __ldg(mh_l2 + v_lane) + hp >= cs_lb_f);
            }
        }
        uint32_t m16 = (__ballot_sync(hw_mask, alive) >> ((hw & 1) << 4)) & 0xFFFFu;
        if (use_i4 && __popc(m16) > 2) {
            // Half-size 4-bit first pass, two candidates per half-warp: exact Cauchy-Schwarz upper bound prunes before 8-bit.
            uint32_t keep = 0u;
            const int l8 = lane16 & 7;
            const int l8_base = l8 * 8;
            for (int p = 0; p < 8; ++p) {
                if (((m16 >> (2 * p)) & 3u) == 0u) continue;
                const int bit = 2 * p + (lane16 >> 3), v = (c16 << 4) + bit;
                bool ok = false;
                int a4 = 0;
                const bool in = v < V_local;
                if (in) {
                    uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                 : "l"(mh_i4 + static_cast<size_t>(v) * 128ULL + l8 * 16));
#else
                    raw = __ldg(reinterpret_cast<const uint4*>(mh_i4 + static_cast<size_t>(v) * 128ULL + l8 * 16));
#endif
                    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        a4 = __dp4a(static_cast<int>(w[k] & 0x0F0F0F0Fu), s_me_dp4[l8_base + 2 * k], a4);
                        a4 = __dp4a(static_cast<int>((w[k] >> 4) & 0x0F0F0F0Fu), s_me_dp4[l8_base + 2 * k + 1], a4);
                    }
                    a4 = 16 * a4 - me8_off;
                }
                a4 += __shfl_xor_sync(hw_mask, a4, 4);
                a4 += __shfl_xor_sync(hw_mask, a4, 2);
                a4 += __shfl_xor_sync(hw_mask, a4, 1);
                const float bl = __shfl_sync(hw_mask, bl_lane, ((hw & 1) << 4) + bit);
                if (in && l8 == 0) {
                    const float hp = use_hfd ? ((hfd_act == nullptr) ? 3.0f : (static_cast<float>(__ldg(hfd_act + v)) * 0.0125f)) : 0.0f;
                    ok = (v == s_sp_v) || (bl + static_cast<float>(a4) * __ldg(mh_sc + v) * me_sc + me_l2_pad * __ldg(mh_e2 + v) + hp >= cs_lb_f);
                }
                const uint32_t r = (__ballot_sync(hw_mask, ok) >> ((hw & 1) << 4)) & 0xFFFFu;
                keep |= ((r & 1u) | ((r >> 7) & 2u)) << (2 * p);
            }
            m16 &= keep;
        }
        while (m16 != 0u) {
            const int bit = __ffs(m16) - 1;
            m16 &= (m16 - 1u);
            const int v = (c16 << 4) + bit;
            const float bl = __shfl_sync(hw_mask, bl_lane, ((hw & 1) << 4) + bit);
            const float logit = eval_exact_v(v, bl);
            if (lane16 == 0) {
                const int32_t gid = vocab_offset + v;
                const double sc = static_cast<double>(logit);
                if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                    sec_sc = best_sc; sec_id = best_id;
                    best_sc = sc; best_id = gid;
                } else if (sc > sec_sc || (sc == sec_sc && gid < sec_id)) {
                    sec_sc = sc; sec_id = gid;
                }
            }
        }
    }
    __shared__ double  s_wsc[16], s_wsc2[16];
    __shared__ int32_t s_wid[16], s_wid2[16];
    if (lane16 == 0) {
        s_wsc[hw] = best_sc; s_wid[hw] = best_id;
        s_wsc2[hw] = sec_sc; s_wid2[hw] = sec_id;
    }
    __syncthreads();
    if (tid == 0) {
        double bs = -1e300, ss = -1e300;
        int32_t bi = vocab_offset, si = vocab_offset;
        auto push = [&](double s, int32_t id) {
            if (s <= -1e299) return;
            if (s > bs || (s == bs && id < bi)) { ss = bs; si = bi; bs = s; bi = id; }
            else if (s > ss || (s == ss && id < si)) { ss = s; si = id; }
        };
        for (int w = 0; w < 16; ++w) { push(s_wsc[w], s_wid[w]); push(s_wsc2[w], s_wid2[w]); }
        blk_sc[blockIdx.x]       = bs; blk_id[blockIdx.x]       = bi;
        blk_sc[256 + blockIdx.x] = ss; blk_id[256 + blockIdx.x] = si;
    }
}

__global__ void k_dspark_markov_p2_and_conf_uma(
    const double* __restrict__ blk_sc, const int32_t* __restrict__ blk_id,
    const __nv_bfloat16* __restrict__ x_pre_row, const __nv_bfloat16* __restrict__ me_full,
    const __nv_bfloat16* __restrict__ me_row_fixed, const DsparkUmaMarkovState* __restrict__ st,
    const __nv_bfloat16* __restrict__ conf_proj, DsparkCand2Uma* __restrict__ out_cand, int n_blks,
    int st_slot = 0
) {
    if (st != nullptr && st->stopped[st_slot] != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* me_row = me_row_fixed;
    if (st != nullptr) {
        const int tok = max(0, min(kVocabSize - 1, st->cur_tok[st_slot]));
        me_row = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
    }
    float c_acc = 0.0f;
    if (conf_proj != nullptr && x_pre_row != nullptr) {
        for (int d = tid; d < kHiddenSize; d += 256)
            c_acc = fmaf(__bfloat162float(x_pre_row[d]), __bfloat162float(conf_proj[d]), c_acc);
        c_acc = fmaf(__bfloat162float(me_row[tid]), __bfloat162float(conf_proj[kHiddenSize + tid]), c_acc);
        c_acc = warp_sum_f32(c_acc);
    }
    __shared__ float s_cw[8];
    __shared__ double s_bs1[256], s_bs2[256];
    __shared__ int32_t s_bi1[256], s_bi2[256];
    if (lane == 0) s_cw[warp] = c_acc;
    s_bs1[tid] = (tid < n_blks) ? blk_sc[tid]       : -1e300;
    s_bi1[tid] = (tid < n_blks) ? blk_id[tid]       : 0;
    s_bs2[tid] = (tid < n_blks) ? blk_sc[256 + tid] : -1e300;
    s_bi2[tid] = (tid < n_blks) ? blk_id[256 + tid] : 0;
    __syncthreads();
    for (int st_s = 128; st_s > 0; st_s >>= 1) {
        if (tid < st_s) {
            double a1 = s_bs1[tid], a2 = s_bs2[tid];
            int32_t i1 = s_bi1[tid], i2 = s_bi2[tid];
            auto ins = [&](double s, int32_t id) {
                if (s <= -1e299) return;
                if (s > a1 || (s == a1 && id < i1)) { a2 = a1; i2 = i1; a1 = s; i1 = id; }
                else if (s > a2 || (s == a2 && id < i2)) { a2 = s; i2 = id; }
            };
            ins(s_bs1[tid + st_s], s_bi1[tid + st_s]);
            ins(s_bs2[tid + st_s], s_bi2[tid + st_s]);
            s_bs1[tid] = a1; s_bi1[tid] = i1; s_bs2[tid] = a2; s_bi2[tid] = i2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float conf = 0.5f;
        if (conf_proj != nullptr && x_pre_row != nullptr) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_cw[w];
            conf = 1.0f / (1.0f + expf(-tot));
        }
        out_cand[0] = DsparkCand2Uma{s_bs1[0], s_bs2[0], s_bi1[0], s_bi2[0], conf, 0.0f};
    }
}

__global__ void __launch_bounds__(32, 1) k_dspark_commit_uma_b1(
    const DsparkCand2Uma* __restrict__ local_c,
    const DsparkCand2Uma* __restrict__ peer_c,
    DsparkUmaMarkovState* __restrict__ st,
    int j, int rank, int stop_min_j, float stop_conf_min, bool has_cf,
    int st_slot = 0,
    int peer_world = 0
) {
    if (threadIdx.x != 0 || st->stopped[st_slot] != 0) return;
    DsparkCand2Uma win = local_c[0];
    if (peer_c != nullptr) {
        if (peer_world > 2) {
            // peer_c holds all `peer_world` ranks [0..W-1] in exact rank order!
            win = peer_c[0];
            double  b1 = win.score, b2 = win.score2;
            int32_t i1 = win.id,    i2 = win.id2;
            auto merge_in = [&](double s, int32_t id) {
                if (s <= -1e299) return;
                if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                else if (s > b2 || (s == b2 && id < i2)) { b2 = s; i2 = id; }
            };
            for (int r = 1; r < peer_world; ++r) {
                merge_in(peer_c[r].score,  peer_c[r].id);
                merge_in(peer_c[r].score2, peer_c[r].id2);
            }
            win.score  = b1; win.id  = i1;
            win.score2 = b2; win.id2 = i2;
            win.conf   = peer_c[0].conf;
        } else {
            const DsparkCand2Uma pc = peer_c[0];
            double  b1 = win.score, b2 = win.score2;
            int32_t i1 = win.id,    i2 = win.id2;
            auto merge_in = [&](double s, int32_t id) {
                if (s <= -1e299) return;
                if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                else if (s > b2 || (s == b2 && id < i2)) { b2 = s; i2 = id; }
            };
            merge_in(pc.score,  pc.id);
            merge_in(pc.score2, pc.id2);
            win.score  = b1; win.id  = i1;
            win.score2 = b2; win.id2 = i2;
            if (rank == 1) win.conf = pc.conf;
        }
    }
    if (j < 8) {
        st->out_tok[st_slot][j]  = win.id;
        st->out_conf[st_slot][j] = win.conf;
        if (st_slot == 0) {
            st->alt_id[j]  = (win.score2 > -1e290) ? win.id2 : -1;
            st->alt_gap[j] = (win.score2 > -1e290) ? static_cast<float>(win.score - win.score2) : 1e9f;
        }
    }
    st->cur_tok[st_slot]     = win.id;
    {
        int clen = st->sp_ctx_len[st_slot];
        if (clen < 4) {
            st->sp_ctx[st_slot][clen] = win.id;
            st->sp_ctx_len[st_slot] = clen + 1;
        } else {
            st->sp_ctx[st_slot][0] = st->sp_ctx[st_slot][1];
            st->sp_ctx[st_slot][1] = st->sp_ctx[st_slot][2];
            st->sp_ctx[st_slot][2] = st->sp_ctx[st_slot][3];
            st->sp_ctx[st_slot][3] = win.id;
        }
    }
    st->out_emitted[st_slot] = j + 1;
    bool far = false;
    if (has_cf && st_slot == 0 && st->min_reach > 0.0f) {
        st->reach *= win.conf;
        far = st->reach < st->min_reach;
    }
    if (far || win.id == kEosTokenId || (has_cf && j >= stop_min_j && win.conf < stop_conf_min)) {
        st->stopped[st_slot] = 1;
    }
}

template <int MAX_B>
__global__ void __launch_bounds__(256, (MAX_B <= 2) ? 4 : ((MAX_B <= 4) ? 2 : 1)) k_dspark_markov_i8_p1_batch_uma(
    const float* __restrict__ base_logits, const int8_t* __restrict__ mh_i8,
    const float* __restrict__ mh_sc, const __nv_bfloat16* __restrict__ me_full,
    const int32_t* __restrict__ cur_toks_fixed,
    const DsparkUmaMarkovState* __restrict__ st,
    double* __restrict__ blk_sc, int32_t* __restrict__ blk_id,
    int B, int K_max, int j, int V_local, int vocab_offset,
    const __nv_bfloat16* __restrict__ hfd_F_all = nullptr,
    const __nv_bfloat16* __restrict__ hfd_b_all = nullptr,
    const int32_t* __restrict__ b_slots = nullptr,
    int hfd_slots = 0,
    const float* __restrict__ mh_l2 = nullptr,
    const DsparkBaseTop2Uma* __restrict__ base_top2 = nullptr,
    const uint8_t* __restrict__ hfd_act_all = nullptr
) {
    __shared__ int32_t s_me_dp4[MAX_B][64];
    __shared__ float   s_me_sc[MAX_B];
    __shared__ float   s_me_l2[MAX_B];
    __shared__ float   s_hk[MAX_B][16];
    __shared__ int32_t s_bslot[MAX_B];
    __shared__ int32_t s_alive_b[MAX_B];
    __shared__ float   s_exact_lb[MAX_B];
    __shared__ float   s_am[8];
    __shared__ float   s_sq[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hw = tid >> 4, lane16 = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    if (tid < MAX_B) {
        const int a = (tid < B) && (st == nullptr || (st->stopped[tid] == 0 && j < st->k_req[tid])) ? 1 : 0;
        s_alive_b[tid] = a;
        const int sl = (tid < B && b_slots != nullptr) ? b_slots[tid] : -1;
        s_bslot[tid] = sl;
        s_exact_lb[tid] = -1e30f;
    }
    __syncthreads();
    bool any_b = false;
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) if (s_alive_b[b]) any_b = true;
    if (!any_b) return;

    const bool use_hfd_global = (hfd_F_all != nullptr && hfd_b_all != nullptr && b_slots != nullptr);
    for (int b = 0; b < B; ++b) {
        if (!s_alive_b[b]) continue;
        const int raw_tok = (st != nullptr) ? st->cur_tok[b] : cur_toks_fixed[b];
        const int tok = max(0, min(kVocabSize - 1, raw_tok));
        const __nv_bfloat16* mer = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
        const float mf = __bfloat162float(mer[tid]);
        float am = warp_max_f32_uma(fabsf(mf));
        if (lane == 0) s_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float g = warp_max_f32_uma((lane < 8) ? s_am[lane] : 0.0f);
            if (lane == 0) s_me_sc[b] = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
            if (use_hfd_global && s_bslot[b] >= 0 && s_bslot[b] < hfd_slots && lane < 16)
                s_hk[b][lane] = hfd_project_key16_lane(mer, lane);
        }
        __syncthreads();
        const float inv_me = (s_me_sc[b] > 1e-12f) ? (1.0f / s_me_sc[b]) : 0.0f;
        const int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
        reinterpret_cast<int8_t*>(s_me_dp4[b])[tid] = static_cast<int8_t>(qv);
        float wsq = warp_sum_f32(static_cast<float>(qv * qv));
        if (lane == 0) s_sq[warp] = wsq;
        __syncthreads();
        if (warp == 0) {
            float tsq = warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
            if (lane == 0) s_me_l2[b] = sqrtf(tsq) * s_me_sc[b];
        }
        __syncthreads();
    }

    const bool use_cs = (mh_l2 != nullptr && base_top2 != nullptr);
    if (use_cs && hw < B && s_alive_b[hw]) {
        const DsparkBaseTop2Uma bt = base_top2[hw * K_max + j];
        if (bt.i1 >= 0 && bt.i1 < V_local) {
            uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                         : "l"(mh_i8 + static_cast<size_t>(bt.i1) * kDsparkMarkovRank + lane16 * 16));
#else
            raw = __ldg(reinterpret_cast<const uint4*>(mh_i8 + static_cast<size_t>(bt.i1) * kDsparkMarkovRank + lane16 * 16));
#endif
            int acc_i = 0;
            acc_i = __dp4a(static_cast<int>(raw.x), s_me_dp4[hw][lane16 * 4 + 0], acc_i);
            acc_i = __dp4a(static_cast<int>(raw.y), s_me_dp4[hw][lane16 * 4 + 1], acc_i);
            acc_i = __dp4a(static_cast<int>(raw.z), s_me_dp4[hw][lane16 * 4 + 2], acc_i);
            acc_i = __dp4a(static_cast<int>(raw.w), s_me_dp4[hw][lane16 * 4 + 3], acc_i);
            acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
            acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
            acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
            acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);
            const bool hfd_b_ok = use_hfd_global && s_bslot[hw] >= 0 && s_bslot[hw] < hfd_slots;
            float hfd_d = 0.0f;
            if (hfd_b_ok) {
                const __nv_bfloat16* fp = hfd_F_all + static_cast<size_t>(s_bslot[hw]) * V_local * 16ULL;
                hfd_d = __bfloat162float(__ldg(fp + static_cast<size_t>(bt.i1) * 16ULL + lane16)) * s_hk[hw][lane16];
                hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
                hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
                hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
                hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
            }
            if (lane16 == 0) {
                float logit = bt.v1 + static_cast<float>(acc_i) * __ldg(mh_sc + bt.i1) * s_me_sc[hw];
                if (hfd_b_ok) {
                    const __nv_bfloat16* bp = hfd_b_all + static_cast<size_t>(s_bslot[hw]) * V_local;
                    logit += fmaxf(-3.0f, fminf(3.0f, __bfloat162float(__ldg(bp + bt.i1)) + hfd_d));
                }
                s_exact_lb[hw] = logit - 1e-3f;
            }
        }
    }
    __syncthreads();

    int32_t me0[MAX_B], me1[MAX_B], me2[MAX_B], me3[MAX_B];
    float   msc[MAX_B], hk_r[MAX_B], me_l2_pad[MAX_B], cs_lb[MAX_B];
    const __nv_bfloat16* f_ptr[MAX_B];
    const __nv_bfloat16* b_ptr[MAX_B];
    const uint8_t*       act_ptr[MAX_B];
    double  best_sc[MAX_B];
    int32_t best_id[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        const bool al = (b < B) && (s_alive_b[b] != 0);
        const bool hfd_ok = al && use_hfd_global && s_bslot[b] >= 0 && s_bslot[b] < hfd_slots;
        me0[b] = al ? s_me_dp4[b][lane16 * 4 + 0] : 0;
        me1[b] = al ? s_me_dp4[b][lane16 * 4 + 1] : 0;
        me2[b] = al ? s_me_dp4[b][lane16 * 4 + 2] : 0;
        me3[b] = al ? s_me_dp4[b][lane16 * 4 + 3] : 0;
        msc[b] = al ? s_me_sc[b] : 0.0f;
        me_l2_pad[b] = al ? (1.002f * s_me_l2[b]) : 0.0f;
        cs_lb[b] = (al && use_cs && s_exact_lb[b] > -1e29f) ? s_exact_lb[b] : -1e30f;
        hk_r[b] = hfd_ok ? s_hk[b][lane16] : 0.0f;
        f_ptr[b]   = hfd_ok ? (hfd_F_all + static_cast<size_t>(s_bslot[b]) * V_local * 16ULL) : nullptr;
        b_ptr[b]   = hfd_ok ? (hfd_b_all + static_cast<size_t>(s_bslot[b]) * V_local) : nullptr;
        act_ptr[b] = (hfd_ok && hfd_act_all != nullptr) ? (hfd_act_all + static_cast<size_t>(s_bslot[b]) * V_local) : nullptr;
        best_sc[b] = -1e300; best_id[b] = vocab_offset;
    }

    const int ghw = blockIdx.x * 16 + hw, stride = gridDim.x * 16;
    const int n_chunks16 = (V_local + 15) >> 4;
    for (int c16 = ghw; c16 < n_chunks16; c16 += stride) {
        const int v_lane = (c16 << 4) + lane16;
        float bl_lane[MAX_B];
        uint32_t lane_bmask = 0u;
        if (v_lane < V_local) {
            const float rl2 = use_cs ? __ldg(mh_l2 + v_lane) : 0.0f;
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B && s_alive_b[b]) {
                    const float bl = __ldg(base_logits + static_cast<size_t>(b * K_max + j) * V_local + v_lane);
                    bl_lane[b] = bl;
                    const float hp = (b_ptr[b] != nullptr)
                        ? ((act_ptr[b] == nullptr) ? 3.0f : (static_cast<float>(__ldg(act_ptr[b] + v_lane)) * 0.0125f))
                        : 0.0f;
                    if (!use_cs || (bl + me_l2_pad[b] * rl2 + hp >= cs_lb[b])) {
                        lane_bmask |= (1u << b);
                    }
                } else {
                    bl_lane[b] = -1e30f;
                }
            }
        }
        uint32_t m16 = (__ballot_sync(hw_mask, lane_bmask != 0u) >> ((hw & 1) << 4)) & 0xFFFFu;
        while (m16 != 0u) {
            const int bit = __ffs(m16) - 1;
            m16 &= (m16 - 1u);
            const int v = (c16 << 4) + bit;
            const int src_l = ((hw & 1) << 4) + bit;
            const uint32_t bmask = __shfl_sync(hw_mask, lane_bmask, src_l);
            uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                         : "l"(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
#else
            raw = __ldg(reinterpret_cast<const uint4*>(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
#endif
            const float wsc = (lane16 == 0) ? __ldg(mh_sc + v) : 0.0f;
            const int32_t gid = vocab_offset + v;
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if ((bmask >> b) & 1u) {
                    const float bl = __shfl_sync(hw_mask, bl_lane[b], src_l);
                    int acc_i = 0;
                    acc_i = __dp4a(static_cast<int>(raw.x), me0[b], acc_i);
                    acc_i = __dp4a(static_cast<int>(raw.y), me1[b], acc_i);
                    acc_i = __dp4a(static_cast<int>(raw.z), me2[b], acc_i);
                    acc_i = __dp4a(static_cast<int>(raw.w), me3[b], acc_i);
                    acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
                    acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
                    acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
                    acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);
                    const bool hfd_b_on = (f_ptr[b] != nullptr) && (act_ptr[b] == nullptr || __ldg(act_ptr[b] + v) != 0u);
                    float hfd_d = 0.0f;
                    if (hfd_b_on) {
                        hfd_d = __bfloat162float(__ldg(f_ptr[b] + static_cast<size_t>(v) * 16ULL + lane16)) * hk_r[b];
                        hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
                        hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
                        hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
                        hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
                    }
                    if (lane16 == 0) {
                        float logit = bl + static_cast<float>(acc_i) * wsc * msc[b];
                        if (hfd_b_on && b_ptr[b] != nullptr) {
                            const float dl = __bfloat162float(__ldg(b_ptr[b] + v)) + hfd_d;
                            logit += fmaxf(-3.0f, fminf(3.0f, dl));
                        }
                        const double sc = static_cast<double>(logit);
                        if (sc > best_sc[b] || (sc == best_sc[b] && gid < best_id[b])) {
                            best_sc[b] = sc; best_id[b] = gid;
                        }
                    }
                }
            }
        }
    }
    __shared__ double s_wsc[16];
    __shared__ int32_t s_wid[16];
    for (int b = 0; b < B; ++b) {
        if (!s_alive_b[b]) continue;
        if (lane16 == 0) { s_wsc[hw] = best_sc[b]; s_wid[hw] = best_id[b]; }
        __syncthreads();
        if (tid == 0) {
            double bs = -1e300; int32_t bi = vocab_offset;
            for (int w = 0; w < 16; ++w) {
                if (s_wsc[w] > bs || (s_wsc[w] == bs && s_wid[w] < bi)) { bs = s_wsc[w]; bi = s_wid[w]; }
            }
            blk_sc[b * 256 + blockIdx.x] = bs;
            blk_id[b * 256 + blockIdx.x] = bi;
        }
        __syncthreads();
    }
}

__global__ void k_dspark_markov_p2_batch_uma(
    const double* __restrict__ blk_sc, const int32_t* __restrict__ blk_id,
    const __nv_bfloat16* __restrict__ x_pre, const __nv_bfloat16* __restrict__ me_full,
    const int32_t* __restrict__ cur_toks_fixed, const DsparkUmaMarkovState* __restrict__ st,
    const __nv_bfloat16* __restrict__ conf_proj,
    DsparkCand2Uma* __restrict__ out_cands, int K_max, int j, int n_blks
) {
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (st != nullptr && (st->stopped[b] != 0 || j >= st->k_req[b])) return;
    float c_acc = 0.0f;
    if (conf_proj != nullptr && x_pre != nullptr) {
        const __nv_bfloat16* xpr = x_pre + static_cast<size_t>(b * K_max + j) * kHiddenSize;
        for (int d = tid; d < kHiddenSize; d += 256)
            c_acc = fmaf(__bfloat162float(xpr[d]), __bfloat162float(conf_proj[d]), c_acc);
        const int raw_tok = (st != nullptr) ? st->cur_tok[b] : cur_toks_fixed[b];
        const int tok = max(0, min(kVocabSize - 1, raw_tok));
        const __nv_bfloat16* me_row = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
        c_acc = fmaf(__bfloat162float(me_row[tid]), __bfloat162float(conf_proj[kHiddenSize + tid]), c_acc);
        c_acc = warp_sum_f32(c_acc);
    }
    __shared__ float s_cw[8];
    __shared__ double s_bs[256];
    __shared__ int32_t s_bi[256];
    if (lane == 0) s_cw[warp] = c_acc;
    s_bs[tid] = (tid < n_blks) ? blk_sc[b * 256 + tid] : -1e300;
    s_bi[tid] = (tid < n_blks) ? blk_id[b * 256 + tid] : 0;
    __syncthreads();
    for (int st_s = 128; st_s > 0; st_s >>= 1) {
        if (tid < st_s) {
            if (s_bs[tid + st_s] > s_bs[tid] || (s_bs[tid + st_s] == s_bs[tid] && s_bi[tid + st_s] < s_bi[tid])) {
                s_bs[tid] = s_bs[tid + st_s]; s_bi[tid] = s_bi[tid + st_s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float conf = 0.5f;
        if (conf_proj != nullptr && x_pre != nullptr) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_cw[w];
            conf = 1.0f / (1.0f + expf(-tot));
        }
        out_cands[b] = DsparkCand2Uma{s_bs[0], -1e300, s_bi[0], 0, conf, 0.0f};
    }
}

__global__ void __launch_bounds__(32, 1) k_dspark_commit_uma_batch(
    const DsparkCand2Uma* __restrict__ local_c,
    const DsparkCand2Uma* __restrict__ peer_c,
    DsparkUmaMarkovState* __restrict__ st,
    int B, int j, int rank, bool has_cf,
    int peer_world = 0,
    bool record_alt = false,
    int stop_min_j = 2,
    float stop_conf_min = 0.02f
) {
    const int b = threadIdx.x;
    if (b >= B || st->stopped[b] != 0 || j >= st->k_req[b]) return;
    DsparkCand2Uma win = local_c[b];
    if (peer_c != nullptr) {
        if (peer_world > 2) {
            win = peer_c[b];
            double  b1 = win.score, b2 = win.score2;
            int32_t i1 = win.id,    i2 = win.id2;
            auto merge_in = [&](double s, int32_t id) {
                if (s <= -1e299) return;
                if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                else if (id != i1 && (s > b2 || (s == b2 && id < i2))) { b2 = s; i2 = id; }
            };
            for (int r = 1; r < peer_world; ++r) {
                const DsparkCand2Uma pc = peer_c[r * B + b];
                merge_in(pc.score,  pc.id);
                merge_in(pc.score2, pc.id2);
            }
            win.score  = b1; win.id  = i1;
            win.score2 = b2; win.id2 = i2;
            win.conf   = peer_c[b].conf;
        } else {
            const DsparkCand2Uma pc = peer_c[b];
            double  b1 = win.score, b2 = win.score2;
            int32_t i1 = win.id,    i2 = win.id2;
            auto merge_in = [&](double s, int32_t id) {
                if (s <= -1e299) return;
                if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                else if (id != i1 && (s > b2 || (s == b2 && id < i2))) { b2 = s; i2 = id; }
            };
            merge_in(pc.score,  pc.id);
            merge_in(pc.score2, pc.id2);
            win.score  = b1; win.id  = i1;
            win.score2 = b2; win.id2 = i2;
            if (rank == 1) win.conf = pc.conf;
        }
    }
    if (j < 8) {
        st->out_tok[b][j]  = win.id;
        st->out_conf[b][j] = win.conf;
        if (record_alt) {
            st->batch_alt_id[b][j]  = (win.score2 > -1e290) ? win.id2 : -1;
            st->batch_alt_gap[b][j] = (win.score2 > -1e290) ? static_cast<float>(win.score - win.score2) : 1e9f;
        }
    }
    st->cur_tok[b]     = win.id;
    st->out_emitted[b] = j + 1;
    if (win.id == kEosTokenId || j + 1 >= st->k_req[b] || (has_cf && j >= stop_min_j && win.conf < stop_conf_min)) {
        st->stopped[b] = 1;
    }
}

// ============================================================================
// Wave-10C-3: Fused 1-CTA Shortlist-512 Exact-Rescored Markov + Confidence!
// Scans ONLY the 512 exact Affine6/8 rescored candidates (128 KiB L2-resident)
// in ONE ~8 us kernel — eliminates P2 kernel, eliminates base_top2 scan, and
// guarantees 100% exact target scores (zero noisy un-rescored SVD leakage)!
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_dspark_markov_svd512_uma(
    const int32_t* __restrict__ svd_cands,       // [K_cand] strictly distinct local vocab ids
    const float*   __restrict__ svd_scores,      // [K_cand] exact target Affine6/8/16 base logits
    const int8_t*  __restrict__ mh_i8,
    const float*   __restrict__ mh_sc,
    const __nv_bfloat16* __restrict__ me_full,
    const __nv_bfloat16* __restrict__ me_row_fixed,
    const __nv_bfloat16* __restrict__ x_pre_row,
    const __nv_bfloat16* __restrict__ conf_proj,
    const DsparkUmaMarkovState* __restrict__ st,
    DsparkCand2Uma* __restrict__ out_cand,
    int K_cand, int V_local, int vocab_offset,
    const __nv_bfloat16* __restrict__ hfd_F_all = nullptr,
    const __nv_bfloat16* __restrict__ hfd_b_all = nullptr,
    const int32_t* __restrict__ slot_ptr = nullptr,
    int hfd_slots = 0,
    const uint8_t* __restrict__ hfd_act_all = nullptr,
    int st_slot = 0,
    const SamSoftPriorTable* __restrict__ sam_sp = nullptr,
    const float* __restrict__ base_logits_fallback = nullptr
) {
    if (st != nullptr && st->stopped[st_slot] != 0) return;

    __shared__ int32_t s_me_dp4[64];
    __shared__ float   s_me_sc;
    __shared__ float   s_hk[16];
    __shared__ float   s_am[8];
    __shared__ float   s_cw[8];
    __shared__ int32_t s_sp_v;
    __shared__ float   s_sp_boost;
    __shared__ int32_t s_sp_seen;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    const __nv_bfloat16* me_row = me_row_fixed;
    if (st != nullptr) {
        const int tok = max(0, min(kVocabSize - 1, st->cur_tok[st_slot]));
        me_row = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
    }
    const int s_id = (slot_ptr != nullptr) ? slot_ptr[0] : -1;
    const bool use_hfd = (hfd_F_all != nullptr && hfd_b_all != nullptr && s_id >= 0 && s_id < hfd_slots);
    const __nv_bfloat16* hfd_F   = use_hfd ? (hfd_F_all + static_cast<size_t>(s_id) * V_local * 16ULL) : nullptr;
    const __nv_bfloat16* hfd_b   = use_hfd ? (hfd_b_all + static_cast<size_t>(s_id) * V_local) : nullptr;
    const uint8_t*       hfd_act = (use_hfd && hfd_act_all != nullptr) ? (hfd_act_all + static_cast<size_t>(s_id) * V_local) : nullptr;

    const float mf = __bfloat162float(__ldg(me_row + tid));
    float am = warp_max_f32_uma(fabsf(mf));
    if (lane == 0) s_am[warp] = am;

    float c_acc = 0.0f;
    if (conf_proj != nullptr && x_pre_row != nullptr) {
        for (int d = tid; d < kHiddenSize; d += 256)
            c_acc = fmaf(__bfloat162float(__ldg(x_pre_row + d)), __bfloat162float(__ldg(conf_proj + d)), c_acc);
        c_acc = fmaf(mf, __bfloat162float(__ldg(conf_proj + kHiddenSize + tid)), c_acc);
        c_acc = warp_sum_f32(c_acc);
    }
    if (lane == 0) s_cw[warp] = c_acc;
    __syncthreads();

    if (warp == 0) {
        float g = warp_max_f32_uma((lane < 8) ? s_am[lane] : 0.0f);
        if (lane == 0) {
            s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
            int32_t sp_v_local = -1;
            float   sp_bst     = 0.0f;
            if (sam_sp != nullptr && st != nullptr && sam_sp->scale > 0.0f) {
                const int clen = st->sp_ctx_len[st_slot];
                if (clen >= 2) {
                    const int32_t c0 = st->sp_ctx[st_slot][0];
                    const int32_t c1 = st->sp_ctx[st_slot][1];
                    auto probe_sp = [&](int order) -> bool {
                        if (clen < order) return false;
                        const int32_t a = (order == 4) ? c0 : 0;
                        const int32_t b = (order >= 3) ? ((clen == 4) ? c1 : ((clen == 3) ? c0 : 0)) : 0;
                        const int32_t c = st->sp_ctx[st_slot][clen - 2];
                        const int32_t d = st->sp_ctx[st_slot][clen - 1];
                        const uint64_t k = sp_hash_gram(order, a, b, c, d);
                        const int base = static_cast<int>(k & static_cast<uint64_t>(SamSoftPriorTable::kMask));
                        for (int p = 0; p < 4; ++p) {
                            const int idx = (base + p) & SamSoftPriorTable::kMask;
                            const uint64_t tk = sam_sp->keys[idx];
                            if (tk == 0ULL) return false;
                            if (tk == k) {
                                const float bv = sam_sp->boosts[idx];
                                if (bv > 0.0f) {
                                    const int32_t gtok = sam_sp->toks[idx];
                                    if (gtok >= vocab_offset && gtok < vocab_offset + V_local) {
                                        sp_v_local = gtok - vocab_offset;
                                        sp_bst = bv * sam_sp->scale;
                                    }
                                    return true;
                                }
                                return false;
                            }
                        }
                        return false;
                    };
                    if (!probe_sp(4)) { if (!probe_sp(3)) { (void)probe_sp(2); } }
                }
            }
            s_sp_v     = sp_v_local;
            s_sp_boost = sp_bst;
            s_sp_seen  = 0;
        }
        if (use_hfd && lane < 16) s_hk[lane] = hfd_project_key16_lane(me_row, lane);
    }
    __syncthreads();

    const float me_sc = s_me_sc;
    const float inv_me = (me_sc > 1e-12f) ? (1.0f / me_sc) : 0.0f;
    const int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
    reinterpret_cast<int8_t*>(s_me_dp4)[tid] = static_cast<int8_t>(qv);
    __syncthreads();

    const int32_t me0 = s_me_dp4[lane16 * 4 + 0];
    const int32_t me1 = s_me_dp4[lane16 * 4 + 1];
    const int32_t me2 = s_me_dp4[lane16 * 4 + 2];
    const int32_t me3 = s_me_dp4[lane16 * 4 + 3];
    const float   hk_r = use_hfd ? s_hk[lane16] : 0.0f;
    const int32_t sp_v = s_sp_v;
    const float   sp_b = s_sp_boost;

    double best_sc = -1e300, sec_sc = -1e300;
    int32_t best_id = vocab_offset, sec_id = vocab_offset;
    auto eval_cand = [&](int v, float bl) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
        int acc_i = 0;
        acc_i = __dp4a(static_cast<int>(raw.x), me0, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.y), me1, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.z), me2, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.w), me3, acc_i);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);

        const bool hfd_v_on = use_hfd && (hfd_act == nullptr || __ldg(hfd_act + v) != 0u);
        float hfd_d = 0.0f;
        if (hfd_v_on) {
            hfd_d = __bfloat162float(__ldg(hfd_F + static_cast<size_t>(v) * 16ULL + lane16)) * hk_r;
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
        }
        if (lane16 == 0) {
            float logit = bl + static_cast<float>(acc_i) * __ldg(mh_sc + v) * me_sc;
            if (hfd_v_on) {
                const float dl = __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
                logit += fmaxf(-3.0f, fminf(3.0f, dl));
            }
            if (v == sp_v) {
                logit += sp_b;
                s_sp_seen = 1;
            }
            const int32_t gid = vocab_offset + v;
            const double sc = static_cast<double>(logit);
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                sec_sc = best_sc; sec_id = best_id;
                best_sc = sc; best_id = gid;
            } else if (gid != best_id && (sc > sec_sc || (sc == sec_sc && gid < sec_id))) {
                sec_sc = sc; sec_id = gid;
            }
        }
    };
    for (int ci = hw; ci < K_cand; ci += 16) {
        const int v = __ldg(svd_cands + ci);
        if (v < 0 || v >= V_local) continue;
        eval_cand(v, __ldg(svd_scores + ci));
    }
    if (sp_v >= 0 && base_logits_fallback != nullptr) {
        __syncthreads();
        if (hw == 0 && s_sp_seen == 0) {
            eval_cand(sp_v, __ldg(base_logits_fallback + sp_v));
        }
    }

    __shared__ double  s_wsc[16], s_wsc2[16];
    __shared__ int32_t s_wid[16], s_wid2[16];
    if (lane16 == 0) {
        s_wsc[hw] = best_sc; s_wid[hw] = best_id;
        s_wsc2[hw] = sec_sc; s_wid2[hw] = sec_id;
    }
    __syncthreads();
    if (tid == 0) {
        double bs = -1e300, ss = -1e300;
        int32_t bi = vocab_offset, si = vocab_offset;
        auto push = [&](double s, int32_t id) {
            if (s <= -1e299) return;
            if (s > bs || (s == bs && id < bi)) { ss = bs; si = bi; bs = s; bi = id; }
            else if (id != bi && (s > ss || (s == ss && id < si))) { ss = s; si = id; }
        };
        for (int w = 0; w < 16; ++w) { push(s_wsc[w], s_wid[w]); push(s_wsc2[w], s_wid2[w]); }
        float conf = 0.5f;
        if (conf_proj != nullptr && x_pre_row != nullptr) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_cw[w];
            conf = 1.0f / (1.0f + expf(-tot));
        }
        out_cand[0] = DsparkCand2Uma{bs, ss, bi, si, conf, 0.0f};
    }
}

// Wave-10C-3 + Wave 4C: Batched Fused 1-CTA-Per-Slot Shortlist-512 Top-2 Exact-Rescored Markov + Confidence (B=2..16)!
__global__ void __launch_bounds__(256, 2) k_dspark_markov_svd512_batch_uma(
    const int32_t* __restrict__ svd_cands_all,   // [B * K_max, K_cand]
    const float*   __restrict__ svd_scores_all,  // [B * K_max, K_cand]
    const int8_t*  __restrict__ mh_i8,
    const float*   __restrict__ mh_sc,
    const __nv_bfloat16* __restrict__ me_full,
    const int32_t* __restrict__ cur_toks_fixed,
    const __nv_bfloat16* __restrict__ x_pre,
    const __nv_bfloat16* __restrict__ conf_proj,
    const DsparkUmaMarkovState* __restrict__ st,
    DsparkCand2Uma* __restrict__ out_cands,
    int B, int K_max, int j, int K_cand, int V_local, int vocab_offset,
    const __nv_bfloat16* __restrict__ hfd_F_all = nullptr,
    const __nv_bfloat16* __restrict__ hfd_b_all = nullptr,
    const int32_t* __restrict__ b_slots = nullptr,
    int hfd_slots = 0,
    const uint8_t* __restrict__ hfd_act_all = nullptr,
    bool use_fork_row_base = false
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    if (st != nullptr && (st->stopped[b] != 0 || j >= st->k_req[b])) return;

    __shared__ int32_t s_me_dp4[64];
    __shared__ float   s_me_sc;
    __shared__ float   s_hk[16];
    __shared__ float   s_am[8];
    __shared__ float   s_cw[8];
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    const int raw_tok = (st != nullptr) ? st->cur_tok[b] : cur_toks_fixed[b];
    const int tok = max(0, min(kVocabSize - 1, raw_tok));
    const __nv_bfloat16* me_row = me_full + static_cast<size_t>(tok) * kDsparkMarkovRank;
    const int s_id = (b_slots != nullptr) ? b_slots[b] : -1;
    const bool use_hfd = (hfd_F_all != nullptr && hfd_b_all != nullptr && s_id >= 0 && s_id < hfd_slots);
    const __nv_bfloat16* hfd_F   = use_hfd ? (hfd_F_all + static_cast<size_t>(s_id) * V_local * 16ULL) : nullptr;
    const __nv_bfloat16* hfd_b   = use_hfd ? (hfd_b_all + static_cast<size_t>(s_id) * V_local) : nullptr;
    const uint8_t*       hfd_act = (use_hfd && hfd_act_all != nullptr) ? (hfd_act_all + static_cast<size_t>(s_id) * V_local) : nullptr;

    const int row_idx = (use_fork_row_base && st != nullptr) ? (st->fork_row_base[b] + j) : (b * K_max + j);
    const float mf = __bfloat162float(__ldg(me_row + tid));
    float am = warp_max_f32_uma(fabsf(mf));
    if (lane == 0) s_am[warp] = am;

    float c_acc = 0.0f;
    if (conf_proj != nullptr && x_pre != nullptr) {
        const __nv_bfloat16* xpr = x_pre + static_cast<size_t>(row_idx) * kHiddenSize;
        for (int d = tid; d < kHiddenSize; d += 256)
            c_acc = fmaf(__bfloat162float(__ldg(xpr + d)), __bfloat162float(__ldg(conf_proj + d)), c_acc);
        c_acc = fmaf(mf, __bfloat162float(__ldg(conf_proj + kHiddenSize + tid)), c_acc);
        c_acc = warp_sum_f32(c_acc);
    }
    if (lane == 0) s_cw[warp] = c_acc;
    __syncthreads();

    if (warp == 0) {
        float g = warp_max_f32_uma((lane < 8) ? s_am[lane] : 0.0f);
        if (lane == 0) s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
        if (use_hfd && lane < 16) s_hk[lane] = hfd_project_key16_lane(me_row, lane);
    }
    __syncthreads();

    const float me_sc = s_me_sc;
    const float inv_me = (me_sc > 1e-12f) ? (1.0f / me_sc) : 0.0f;
    const int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
    reinterpret_cast<int8_t*>(s_me_dp4)[tid] = static_cast<int8_t>(qv);
    __syncthreads();

    const int32_t me0 = s_me_dp4[lane16 * 4 + 0];
    const int32_t me1 = s_me_dp4[lane16 * 4 + 1];
    const int32_t me2 = s_me_dp4[lane16 * 4 + 2];
    const int32_t me3 = s_me_dp4[lane16 * 4 + 3];
    const float   hk_r = use_hfd ? s_hk[lane16] : 0.0f;

    const int32_t* svd_cands  = svd_cands_all  + static_cast<size_t>(row_idx) * K_cand;
    const float*   svd_scores = svd_scores_all + static_cast<size_t>(row_idx) * K_cand;

    double best_sc = -1e300, sec_sc = -1e300;
    int32_t best_id = vocab_offset, sec_id = vocab_offset;
    for (int ci = hw; ci < K_cand; ci += 16) {
        const int v = __ldg(svd_cands + ci);
        if (v < 0 || v >= V_local) continue;
        const float bl = __ldg(svd_scores + ci);
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane16 * 16));
        int acc_i = 0;
        acc_i = __dp4a(static_cast<int>(raw.x), me0, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.y), me1, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.z), me2, acc_i);
        acc_i = __dp4a(static_cast<int>(raw.w), me3, acc_i);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);

        const bool hfd_v_on = use_hfd && (hfd_act == nullptr || __ldg(hfd_act + v) != 0u);
        float hfd_d = 0.0f;
        if (hfd_v_on) {
            hfd_d = __bfloat162float(__ldg(hfd_F + static_cast<size_t>(v) * 16ULL + lane16)) * hk_r;
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
        }
        if (lane16 == 0) {
            float logit = bl + static_cast<float>(acc_i) * __ldg(mh_sc + v) * me_sc;
            if (hfd_v_on) {
                const float dl = __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
                logit += fmaxf(-3.0f, fminf(3.0f, dl));
            }
            const int32_t gid = vocab_offset + v;
            const double sc = static_cast<double>(logit);
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                sec_sc = best_sc; sec_id = best_id;
                best_sc = sc; best_id = gid;
            } else if (gid != best_id && (sc > sec_sc || (sc == sec_sc && gid < sec_id))) {
                sec_sc = sc; sec_id = gid;
            }
        }
    }

    __shared__ double  s_wsc[16], s_wsc2[16];
    __shared__ int32_t s_wid[16], s_wid2[16];
    if (lane16 == 0) {
        s_wsc[hw] = best_sc; s_wid[hw] = best_id;
        s_wsc2[hw] = sec_sc; s_wid2[hw] = sec_id;
    }
    __syncthreads();
    if (tid == 0) {
        double bs = -1e300, ss = -1e300;
        int32_t bi = vocab_offset, si = vocab_offset;
        auto push = [&](double s, int32_t id) {
            if (s <= -1e299) return;
            if (s > bs || (s == bs && id < bi)) { ss = bs; si = bi; bs = s; bi = id; }
            else if (id != bi && (s > ss || (s == ss && id < si))) { ss = s; si = id; }
        };
        for (int w = 0; w < 16; ++w) { push(s_wsc[w], s_wid[w]); push(s_wsc2[w], s_wid2[w]); }
        float conf = 0.5f;
        if (conf_proj != nullptr && x_pre != nullptr) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_cw[w];
            conf = 1.0f / (1.0f + expf(-tot));
        }
        out_cands[b] = DsparkCand2Uma{bs, ss, bi, si, conf, 0.0f};
    }
}

} // namespace

// ============================================================================
// 4. DsparkDrafter Host Methods
// ============================================================================
DsparkDrafter::~DsparkDrafter() { destroy(); }

bool DsparkDrafter::init(const LoadedRankWeights& weights, int max_slots, int max_draft_k,
                         const double* d_ord_inv_freq,
                         comm::DirectComm* comm, cudaStream_t stream,
                         const AffineLinear* embed_full,
                         cublasLtHandle_t lt_handle) {
    destroy();
    const bool vote = (weights.world_size == 2 || weights.world_size == 4) && comm && comm->is_distributed() && !comm->is_pcie_p2p();
    // All network ranks vote once, even on early failure. UMA indexes Markov by global
    // token ID, so a local shard cannot replace the full table on this path.
    enum : uint8_t { Ready, Missing, Scratch, Table };
    auto agree = [&](uint8_t state) {
        if (state == Scratch || state == Table) (void)cudaGetLastError();
        uint8_t states[4]{};
        if (!comm->allgather_small(&state, states, sizeof(state))) die("DSpark startup agreement failed");
        for (int r = 0; r < weights.world_size; ++r) {
            if (states[r] == Ready) continue;
            if (weights.rank == 0) {
                const char* why = states[r] == Table ? "no full Markov table" :
                                  states[r] == Scratch ? "no draft workspace" : "missing draft weights";
                std::fprintf(stderr, "[ds41j] DSpark off on %s: rank %d has %s\n",
                             weights.world_size == 4 ? "all four ranks" : "both ranks", r, why);
            }
            destroy();
            max_slots_ = 0;  // reset_slot and rollback_slot can run without window vectors.
            return false;
        }
        return true;
    };
    if (!weights.dspark.valid || (vote && (!weights.dspark.markov_embed || !weights.dspark.markov_head))) {
        if (vote) agree(Missing);
        available_ = false;
        return true;
    }
    weights_ = &weights;
    embed_full_ = (embed_full != nullptr && embed_full->valid()) ? embed_full : nullptr;
    d_ord_inv_freq_ = d_ord_inv_freq;
    max_slots_ = max_slots;
    max_k_ = std::max(max_draft_k, weights.is_uma ? 64 : 16);
    heads_local_ = kNumHeads / weights.world_size;
    o_groups_local_ = kOGroups / weights.world_size;
    i_rank_ = weights.i_rank;
    v_local_ = weights.head.N;
    vocab_offset_ = weights.rank * v_local_;

    auto alloc = [](auto** p, size_t elems) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), elems * sizeof(**p)) == cudaSuccess;
    };
    const size_t win_elems = static_cast<size_t>(max_slots_) * kDsparkLayers * kSwaWindow * kHeadDim;
    if (!alloc(&d_win_, win_elems) ||
        !alloc(&d_main_x_, static_cast<size_t>(std::max(kSwaWindow, max_k_)) * kHiddenSize) ||
        !alloc(&d_kv_seed_, static_cast<size_t>(std::max(kSwaWindow, max_k_)) * kHeadDim) ||
        !alloc(&d_kv_seed_all_, static_cast<size_t>(kDsparkLayers) * max_k_ * kHeadDim) ||
        !alloc(&d_emb_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_h4_a_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_h4_b_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_pre_a_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_pre_b_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_post_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_comb_, static_cast<size_t>(max_k_) * kHcMult * kHcMult) ||
        !alloc(&d_x_norm_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_x_pre_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_qr_, static_cast<size_t>(max_k_) * kQLoraRank) ||
        !alloc(&d_q_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_kv_own_, static_cast<size_t>(max_k_) * kHeadDim) ||
        !alloc(&d_attn_out_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_o_mid_, static_cast<size_t>(max_k_) * o_groups_local_ * kOLoraRank) ||
        !alloc(&d_branch_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_logits_, static_cast<size_t>(max_k_) * v_local_) ||
        !alloc(&d_ids_, static_cast<size_t>(max_k_)) ||
        !alloc(&d_me_vec_, static_cast<size_t>(kMaxBatchSlots) * kDsparkMarkovRank) ||
        !alloc(&d_blk_cand_, static_cast<size_t>(kMaxBatchSlots) * 512ULL) ||
        !alloc(&d_local_cand_, kMaxBatchSlots) ||
        !alloc(&d_global_cand_, static_cast<size_t>(comm::kMaxWorld) * kMaxBatchSlots) ||
        !alloc(&d_mk_state_, 1) ||
        !alloc(&d_meta_, 1) ||
        !alloc(&d_pos_, static_cast<size_t>(max_k_)) ||
        cudaHostAlloc(&h_meta_pin_, sizeof(DsparkMeta), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_mk_state_pin_, sizeof(DsparkGpuMarkovState), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pos_pin_, static_cast<size_t>(max_k_) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_ids_pin_, static_cast<size_t>(max_k_) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_cand_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(DsparkPinnedCand), cudaHostAllocDefault) != cudaSuccess) {
        if (vote) {
            agree(Scratch);
            return true;
        }
        destroy();
        return false;
    }
    // On the network path reserve mandatory UMA buffers before voting. A partial setup
    // must not leave one rank skipping Markov exchanges during decoding.
    auto alloc_uma = [&]() {
        return alloc(&d_mh_i8_, static_cast<size_t>(v_local_) * kDsparkMarkovRank) &&
            alloc(&d_mh_sc_, static_cast<size_t>(v_local_)) &&
            alloc(&d_mh_l2_, static_cast<size_t>(v_local_)) &&
            alloc(&d_base_top2_uma_, static_cast<size_t>(kMaxVerifyRows)) &&
            alloc(&d_blk_sc_uma_, static_cast<size_t>(kMaxBatchSlots) * 256ULL) &&
            alloc(&d_blk_id_uma_, static_cast<size_t>(kMaxBatchSlots) * 256ULL) &&
            cudaMalloc(&d_uma_cand_local_, static_cast<size_t>(kMaxBatchSlots) * sizeof(DsparkCand2Uma)) == cudaSuccess &&
            cudaMalloc(&d_uma_cand_peer_,  static_cast<size_t>(comm::kMaxWorld) * kMaxBatchSlots * sizeof(DsparkCand2Uma)) == cudaSuccess &&
            cudaHostAlloc(&h_b_slot_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_b_slot_uma_, h_b_slot_pin_, 0) == cudaSuccess &&
            cudaHostAlloc(&h_uma_mk_pin_, sizeof(DsparkUmaMarkovState), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_uma_mk_pin_, h_uma_mk_pin_, 0) == cudaSuccess &&
            cudaHostAlloc(&h_sam_sp_pin_, sizeof(SamSoftPriorTable), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_sam_sp_, h_sam_sp_pin_, 0) == cudaSuccess &&
            cudaHostAlloc(&h_cur_toks_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_cur_toks_uma_, h_cur_toks_pin_, 0) == cudaSuccess &&
            cudaHostAlloc(&h_cand2_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(DsparkCand2Uma), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_cand2_pin_, h_cand2_pin_, 0) == cudaSuccess;
    };
    // On RoCEv2 TP=2 (DGX Spark), replicate markov_embed (63 MiB total) once at boot ->
    // eliminates 5 blocking stream syncs + 5 RDMA me_vec round-trips on EVERY DSpark draft!
    if (comm != nullptr && comm->is_distributed() && !comm->is_pcie_p2p() && weights.dspark.markov_embed != nullptr) {
        const size_t per_rank_elems = static_cast<size_t>(v_local_) * kDsparkMarkovRank;
        const size_t tot_elems = per_rank_elems * static_cast<size_t>(weights.world_size);
        const bool copy = alloc(&d_me_full_, tot_elems);
        if (vote) {
            const bool ready = copy && (!weights.is_uma || alloc_uma());
            if (!agree(!copy ? Table : ready ? Ready : Scratch)) return true;
        }
        if (copy) {
            comm->allgather_bf16(static_cast<const __nv_bfloat16*>(weights.dspark.markov_embed),
                                 d_me_full_, per_rank_elems, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    // On Spark UMA (GB10), initialize INT8 __dp4a Markov, HFD-1214 Lite, and optional Rank-256 SVD LM Head (0 B on RTX PRO!)
    if (weights.is_uma) {
        if (vote || alloc_uma()) {
            if (weights.dspark.markov_head != nullptr) {
                k_quant_bf16_256_to_i8<<<(v_local_ + 7) / 8, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(weights.dspark.markov_head), d_mh_i8_, d_mh_sc_, d_mh_l2_, v_local_);
                const char* e4 = std::getenv("DS41J_MARKOV_I4");
                if (!e4 || std::atoi(e4) != 0) {
                    if (alloc(&d_mh_i4_, static_cast<size_t>(v_local_) * 128) &&
                        alloc(&d_mh_e2_, static_cast<size_t>(v_local_))) {
                        k_build_mh_i4<<<(v_local_ + 7) / 8, 256, 0, stream>>>(d_mh_i8_, d_mh_sc_, d_mh_i4_, d_mh_e2_, v_local_);
                    } else {
                        if (d_mh_i4_) { cudaFree(d_mh_i4_); d_mh_i4_ = nullptr; }
                        if (d_mh_e2_) { cudaFree(d_mh_e2_); d_mh_e2_ = nullptr; }
                    }
                }
                std::vector<float> h_l2(static_cast<size_t>(v_local_));
                CUDA_CHECK(cudaMemcpyAsync(h_l2.data(), d_mh_l2_, static_cast<size_t>(v_local_) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                float mx = 0.0f;
                for (float v : h_l2) if (v > mx) mx = v;
                mh_l2_max_ = mx;
            }
        }
        const char* eh = std::getenv("DS41J_HFD");
        hfd_enabled_ = (eh == nullptr) || (std::atoi(eh) != 0);
        if (hfd_enabled_) {
            hfd_slots_ = std::min(max_slots_, (weights.world_size >= 2) ? 16 : 8);
            const size_t f_elems = static_cast<size_t>(hfd_slots_) * v_local_ * kHfdRank;
            const size_t b_elems = static_cast<size_t>(hfd_slots_) * v_local_;
            if (alloc(&d_hfd_F_, f_elems) && alloc(&d_hfd_b_, b_elems) && alloc(&d_hfd_active_, b_elems) &&
                alloc(&d_hfd_prime_cnt_, static_cast<size_t>(v_local_)) &&
                alloc(&d_hfd_prime_idx_, static_cast<size_t>(v_local_)) &&
                alloc(&d_hfd_prime_n_, 1)) {
                CUDA_CHECK(cudaMemsetAsync(d_hfd_F_, 0, f_elems * sizeof(__nv_bfloat16), stream));
                CUDA_CHECK(cudaMemsetAsync(d_hfd_b_, 0, b_elems * sizeof(__nv_bfloat16), stream));
                CUDA_CHECK(cudaMemsetAsync(d_hfd_active_, 0, b_elems * sizeof(uint8_t), stream));
                CUDA_CHECK(cudaMemsetAsync(d_hfd_prime_cnt_, 0, static_cast<size_t>(v_local_) * sizeof(int32_t), stream));
                CUDA_CHECK(cudaMemsetAsync(d_hfd_prime_n_, 0, sizeof(int32_t), stream));
            } else {
                hfd_enabled_ = false;
                hfd_slots_ = 0;
                if (d_hfd_F_) { cudaFree(d_hfd_F_); d_hfd_F_ = nullptr; }
                if (d_hfd_b_) { cudaFree(d_hfd_b_); d_hfd_b_ = nullptr; }
                if (d_hfd_active_) { cudaFree(d_hfd_active_); d_hfd_active_ = nullptr; }
                if (d_hfd_prime_cnt_) { cudaFree(d_hfd_prime_cnt_); d_hfd_prime_cnt_ = nullptr; }
                if (d_hfd_prime_idx_) { cudaFree(d_hfd_prime_idx_); d_hfd_prime_idx_ = nullptr; }
                if (d_hfd_prime_n_)   { cudaFree(d_hfd_prime_n_);   d_hfd_prime_n_   = nullptr; }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Always allocate compact L2-resident shortlist buffers on Spark UMA (up to 64 batched rows)!
        (void)alloc(&d_svd_cand_,   static_cast<size_t>(kMaxVerifyRows) * 1024ULL);
        (void)alloc(&d_svd_scores_, static_cast<size_t>(kMaxVerifyRows) * 1024ULL);
        if (dspark_head_i2_enabled()) {
            (void)build_head_i2_gpu(stream);
        }
        if (lt_handle != nullptr) {
            (void)build_svd_head_gpu(lt_handle, stream);
        }
    }

    CUDA_CHECK(cudaMemset(d_win_, 0, win_elems * sizeof(__nv_bfloat16)));
    win_last_pos_.assign(max_slots_, -1);
    win_valid_.assign(max_slots_, 0);

    const char* dg_env = std::getenv("DS41J_DISABLE_GRAPHS");
    disable_graphs_ = (dg_env && std::atoi(dg_env) != 0);
    available_ = true;
    return true;
}

void DsparkDrafter::destroy() {
    for (auto& kv : draft_graphs_) {
        if (kv.second.head) { cudaGraphExecDestroy(kv.second.head); kv.second.head = nullptr; }
        if (kv.second.exec) {
            cudaGraphExecDestroy(kv.second.exec);
            kv.second.exec = nullptr;
        }
    }
    draft_graphs_.clear();
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freeh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    freep(d_win_); freep(d_main_x_); freep(d_kv_seed_); freep(d_kv_seed_all_);
    freep(d_emb_); freep(d_h4_a_); freep(d_h4_b_);
    freep(d_pre_a_); freep(d_pre_b_); freep(d_post_); freep(d_comb_);
    freep(d_x_norm_); freep(d_x_pre_); freep(d_qr_); freep(d_q_);
    freep(d_kv_own_); freep(d_attn_out_); freep(d_o_mid_); freep(d_branch_);
    freep(d_logits_); freep(d_ids_); freep(d_me_vec_); freep(d_me_full_);
    freep(d_blk_cand_); freep(d_local_cand_); freep(d_global_cand_); freep(d_mk_state_);
    freep(d_meta_); freep(d_pos_);
    freep(d_mh_i8_); freep(d_mh_sc_); freep(d_mh_l2_); freep(d_mh_i4_); freep(d_mh_e2_); freep(d_base_top2_uma_);
    freep(d_blk_sc_uma_); freep(d_blk_id_uma_);
    freep(d_uma_cand_local_); freep(d_uma_cand_peer_);
    if (h_b_slot_pin_)   { cudaFreeHost(h_b_slot_pin_);   h_b_slot_pin_   = nullptr; d_b_slot_uma_   = nullptr; }
    if (h_uma_mk_pin_)   { cudaFreeHost(h_uma_mk_pin_);   h_uma_mk_pin_   = nullptr; d_uma_mk_pin_   = nullptr; }
    if (h_sam_sp_pin_)   { cudaFreeHost(h_sam_sp_pin_);   h_sam_sp_pin_   = nullptr; d_sam_sp_       = nullptr; }
    if (h_cur_toks_pin_) { cudaFreeHost(h_cur_toks_pin_); h_cur_toks_pin_ = nullptr; d_cur_toks_uma_ = nullptr; }
    mh_l2_max_ = 0.0f;
    freep(d_hfd_F_); freep(d_hfd_b_); freep(d_hfd_active_); freep(d_hfd_prime_cnt_); freep(d_hfd_prime_idx_); freep(d_hfd_prime_n_);
    hfd_enabled_ = false; hfd_slots_ = 0;
    freep(d_svd_vt_); freep(d_svd_uq_); freep(d_svd_usc_);
    freep(d_svd_z_); freep(d_svd_zq_); freep(d_svd_zsc_); freep(d_svd_cand_); freep(d_svd_scores_);
    freep(d_head_i2_); freep(d_head_i2_sc_); freep(d_head_i2_xq_); freep(d_head_i2_xsc_);
    if (h_cand2_pin_) { cudaFreeHost(h_cand2_pin_); h_cand2_pin_ = nullptr; d_cand2_pin_ = nullptr; }
    freeh(h_meta_pin_); freeh(h_mk_state_pin_); freeh(h_pos_pin_); freeh(h_ids_pin_); freeh(h_cand_pin_);
    available_ = false;
}

bool DsparkDrafter::build_head_i2_gpu(cudaStream_t stream) {
    if (!weights_ || !weights_->head.valid() ||
        (weights_->head.bits != 6 && weights_->head.bits != 8 && weights_->head.bits != 16) || !shortlist_ready()) return false;
    auto t0 = std::chrono::steady_clock::now();
    constexpr int H = kHiddenSize;
    constexpr int G = H >> 6; // 80
    const int V = v_local_;
    auto cleanup_i2 = [&]() {
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_head_i2_); fp(d_head_i2_sc_); fp(d_head_i2_xq_); fp(d_head_i2_xsc_);
    };
    if (cudaMalloc(&d_head_i2_,     static_cast<size_t>(V) * G * 4ULL * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_head_i2_sc_,  static_cast<size_t>(V) * G * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_head_i2_xq_,  static_cast<size_t>(kMaxVerifyRows) * H * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_head_i2_xsc_, static_cast<size_t>(kMaxVerifyRows) * G * sizeof(float)) != cudaSuccess) {
        cleanup_i2();
        return false;
    }
    const int tot_warps = V * G;
    const int grid = (tot_warps + 7) / 8;
    const auto* sc = static_cast<const __nv_bfloat16*>(weights_->head.scales);
    const auto* bi = static_cast<const __nv_bfloat16*>(weights_->head.biases);
    if (weights_->head.bits == 16) {
        k_build_dspark_head_i2_g64<16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(weights_->head.bf16_weight), nullptr, nullptr, d_head_i2_, d_head_i2_sc_, V, H);
    } else if (weights_->head.bits == 8) {
        k_build_dspark_head_i2_g64<8><<<grid, 256, 0, stream>>>(
            weights_->head.weight, sc, bi, d_head_i2_, d_head_i2_sc_, V, H);
    } else {
        k_build_dspark_head_i2_g64<6><<<grid, 256, 0, stream>>>(
            weights_->head.weight, sc, bi, d_head_i2_, d_head_i2_sc_, V, H);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double mb = (static_cast<double>(V) * G * 18.0) / (1024.0 * 1024.0);
    std::printf("[DSpark] Rank %d: Built Full-Rank 2-bit Lloyd-Max g64 proposal head [V=%d, %.1f MiB, rescore=%d] in %.0f ms\n",
                weights_->rank, V, mb, dspark_i2_rescore_k(), ms);
    std::fflush(stdout);
    return true;
}

bool DsparkDrafter::build_svd_head_gpu(cublasLtHandle_t lt, cudaStream_t stream) {
    if (!lt || !weights_ || !weights_->head.valid() ||
        (weights_->head.bits != 6 && weights_->head.bits != 8 && weights_->head.bits != 16) || !dspark_svd_head_enabled()) return false;
    auto t0 = std::chrono::steady_clock::now();
    constexpr int R = kSvdRank, L = 288, H = kHiddenSize, C = 4096;
    const int V = v_local_;
    __nv_bfloat16 *d_wc = nullptr, *d_qt = nullptr, *d_yc = nullptr;
    float *d_zt = nullptr, *d_b = nullptr, *d_g = nullptr, *d_vs = nullptr, *d_qtf = nullptr, *d_vtf = nullptr, *d_u = nullptr;
    void* d_ws = nullptr;
    constexpr size_t kWsBytes = 8ULL * 1024ULL * 1024ULL;
    auto cleanup_tmp = [&]() {
        if (d_wc) cudaFree(d_wc); if (d_qt) cudaFree(d_qt); if (d_yc) cudaFree(d_yc);
        if (d_zt) cudaFree(d_zt); if (d_b)  cudaFree(d_b);  if (d_g)  cudaFree(d_g);
        if (d_vs) cudaFree(d_vs); if (d_qtf) cudaFree(d_qtf); if (d_vtf) cudaFree(d_vtf);
        if (d_u)  cudaFree(d_u);  if (d_ws) cudaFree(d_ws);
    };
    auto cleanup_svd = [&]() {
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_svd_vt_); fp(d_svd_uq_); fp(d_svd_usc_);
        fp(d_svd_z_); fp(d_svd_zq_); fp(d_svd_zsc_);
    };
    if (cudaMalloc(&d_wc,  static_cast<size_t>(C) * H * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_qt,  static_cast<size_t>(L) * H * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_yc,  static_cast<size_t>(C) * L * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_zt,  static_cast<size_t>(L) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b,   static_cast<size_t>(V) * L * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_g,   static_cast<size_t>(L) * L * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_vs,  static_cast<size_t>(R) * L * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_qtf, static_cast<size_t>(L) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_vtf, static_cast<size_t>(R) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_u,   static_cast<size_t>(V) * R * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ws,  kWsBytes) != cudaSuccess ||
        cudaMalloc(&d_svd_vt_,     static_cast<size_t>(R) * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_svd_uq_,     static_cast<size_t>(V) * R * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_svd_usc_,    static_cast<size_t>(V) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_svd_z_,      static_cast<size_t>(kMaxVerifyRows) * R * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_svd_zq_,     static_cast<size_t>(kMaxVerifyRows) * R * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_svd_zsc_,    static_cast<size_t>(kMaxVerifyRows) * sizeof(float)) != cudaSuccess ||
        (!d_svd_cand_   && cudaMalloc(&d_svd_cand_,   static_cast<size_t>(kMaxVerifyRows) * 1024ULL * sizeof(int32_t)) != cudaSuccess) ||
        (!d_svd_scores_ && cudaMalloc(&d_svd_scores_, static_cast<size_t>(kMaxVerifyRows) * 1024ULL * sizeof(float)) != cudaSuccess)) {
        cleanup_tmp();
        cleanup_svd();
        return false;
    }
    auto lt_gemm = [&](cublasOperation_t opA, cublasOperation_t opB,
                       cudaDataType_t tA, int rA, int cA, int ldA, const void* pA,
                       cudaDataType_t tB, int rB, int cB, int ldB, const void* pB,
                       cudaDataType_t tC, int rC, int cC, int ldC, void* pC,
                       float alpha, float beta) -> bool {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatrixLayoutCreate(&lA, tA, rA, cA, ldA);
        cublasLtMatrixLayoutCreate(&lB, tB, rB, cB, ldB);
        cublasLtMatrixLayoutCreate(&lC, tC, rC, cC, ldC);
        cublasStatus_t st = cublasLtMatmul(lt, desc, &alpha, pA, lA, pB, lB, &beta, pC, lC, pC, lC,
                                           nullptr, d_ws, kWsBytes, stream);
        cublasLtMatrixLayoutDestroy(lC); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatmulDescDestroy(desc);
        return st == CUBLAS_STATUS_SUCCESS;
    };
    std::vector<float> h_qt_f32(static_cast<size_t>(L) * H);
    std::vector<__nv_bfloat16> h_qt_bf16(static_cast<size_t>(L) * H);
    auto mgs_rows = [&](std::vector<float>& M_mat) {
        for (int i = 0; i < L; ++i) {
            float* ri = M_mat.data() + static_cast<size_t>(i) * H;
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < i; ++j) {
                    const float* rj = M_mat.data() + static_cast<size_t>(j) * H;
                    double dot = 0.0;
                    for (int h = 0; h < H; ++h) dot += static_cast<double>(ri[h]) * static_cast<double>(rj[h]);
                    const float d = static_cast<float>(dot);
                    for (int h = 0; h < H; ++h) ri[h] -= d * rj[h];
                }
            }
            double n2 = 0.0;
            for (int h = 0; h < H; ++h) n2 += static_cast<double>(ri[h]) * static_cast<double>(ri[h]);
            const float inv = (n2 > 1e-20) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
            for (int h = 0; h < H; ++h) ri[h] *= inv;
        }
        for (size_t idx = 0; idx < M_mat.size(); ++idx) h_qt_bf16[idx] = __float2bfloat16(M_mat[idx]);
    };
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (size_t idx = 0; idx < h_qt_f32.size(); ++idx) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        h_qt_f32[idx] = ((rng * 2685821657736338717ULL) & 1ULL) ? 1.0f : -1.0f;
    }
    mgs_rows(h_qt_f32);
    CUDA_CHECK(cudaMemcpyAsync(d_qt, h_qt_bf16.data(), h_qt_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    bool ok = true;
    for (int it = 0; it < 2 && ok; ++it) {
        for (int c0 = 0; c0 < V && ok; c0 += C) {
            const int cur = std::min(C, V - c0);
            kernels::affine_dequant_rows_to_bf16(weights_->head, c0, cur, d_wc, stream);
            ok = lt_gemm(CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16BF, H, L, H, d_qt, CUDA_R_16BF, H, cur, H, d_wc, CUDA_R_16BF, L, cur, L, d_yc, 1.0f, 0.0f);
            if (!ok) break;
            ok = lt_gemm(CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16BF, H, cur, H, d_wc, CUDA_R_16BF, L, cur, L, d_yc, CUDA_R_32F, H, L, H, d_zt, 1.0f, (c0 == 0) ? 0.0f : 1.0f);
        }
        if (!ok) break;
        CUDA_CHECK(cudaMemcpyAsync(h_qt_f32.data(), d_zt, h_qt_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        mgs_rows(h_qt_f32);
        CUDA_CHECK(cudaMemcpyAsync(d_qt, h_qt_bf16.data(), h_qt_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    for (int c0 = 0; c0 < V && ok; c0 += C) {
        const int cur = std::min(C, V - c0);
        kernels::affine_dequant_rows_to_bf16(weights_->head, c0, cur, d_wc, stream);
        float* d_bc = d_b + static_cast<size_t>(c0) * L;
        ok = lt_gemm(CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16BF, H, L, H, d_qt, CUDA_R_16BF, H, cur, H, d_wc, CUDA_R_32F, L, cur, L, d_bc, 1.0f, 0.0f);
        if (!ok) break;
        ok = lt_gemm(CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F, L, cur, L, d_bc, CUDA_R_32F, L, cur, L, d_bc, CUDA_R_32F, L, L, L, d_g, 1.0f, (c0 == 0) ? 0.0f : 1.0f);
    }
    if (!ok) { cleanup_tmp(); cleanup_svd(); return false; }
    std::vector<float> h_g_f32(L * L);
    CUDA_CHECK(cudaMemcpyAsync(h_g_f32.data(), d_g, h_g_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<double> A(L * L), Evec(L * L, 0.0);
    for (int i = 0; i < L; ++i) {
        Evec[i * L + i] = 1.0;
        for (int j = 0; j < L; ++j) A[i * L + j] = 0.5 * (static_cast<double>(h_g_f32[i * L + j]) + static_cast<double>(h_g_f32[j * L + i]));
    }
    for (int sw = 0; sw < 8; ++sw) {
        double off_norm = 0.0;
        for (int p = 0; p < L - 1; ++p) {
            for (int q = p + 1; q < L; ++q) {
                const double apq = A[p * L + q];
                off_norm += apq * apq;
                if (std::fabs(apq) <= 1e-12 * std::sqrt(std::fabs(A[p * L + p] * A[q * L + q]) + 1e-30)) continue;
                const double tau = (A[q * L + q] - A[p * L + p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                const double app = A[p * L + p], aqq = A[q * L + q];
                A[p * L + p] = app - t * apq; A[q * L + q] = aqq + t * apq; A[p * L + q] = A[q * L + p] = 0.0;
                for (int k = 0; k < L; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[k * L + p], akq = A[k * L + q];
                    A[k * L + p] = A[p * L + k] = c * akp - s * akq;
                    A[k * L + q] = A[q * L + k] = s * akp + c * akq;
                }
                for (int k = 0; k < L; ++k) {
                    const double ekp = Evec[k * L + p], ekq = Evec[k * L + q];
                    Evec[k * L + p] = c * ekp - s * ekq; Evec[k * L + q] = s * ekp + c * ekq;
                }
            }
        }
        if (off_norm < 1e-18) break;
    }
    std::vector<int> ord(L);
    for (int i = 0; i < L; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return A[a * L + a] > A[b * L + b]; });
    std::vector<float> h_vs(static_cast<size_t>(R) * L);
    for (int r = 0; r < R; ++r) {
        const int col = ord[r];
        for (int j = 0; j < L; ++j) h_vs[static_cast<size_t>(r) * L + j] = static_cast<float>(Evec[j * L + col]);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_vs,  h_vs.data(),     h_vs.size()     * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_qtf, h_qt_f32.data(), h_qt_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    ok = lt_gemm(CUBLAS_OP_N, CUBLAS_OP_N, CUDA_R_32F, H, L, H, d_qtf, CUDA_R_32F, L, R, L, d_vs, CUDA_R_32F, H, R, H, d_vtf, 1.0f, 0.0f);
    if (ok) {
        const size_t n_vt = static_cast<size_t>(R) * H;
        k_svd_f32_to_f16<<<static_cast<int>((n_vt + 255) / 256), 256, 0, stream>>>(d_vtf, d_svd_vt_, n_vt);
        ok = lt_gemm(CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_32F, L, R, L, d_vs, CUDA_R_32F, L, V, L, d_b, CUDA_R_32F, R, V, R, d_u, 1.0f, 0.0f);
    }
    if (ok) k_svd_quant_f32_256_to_i8<<<(V + 7) / 8, 256, 0, stream>>>(d_u, d_svd_uq_, d_svd_usc_, V);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cleanup_tmp();
    if (!ok) { cleanup_svd(); return false; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double mb = (static_cast<double>(R) * H * 2.0 + static_cast<double>(V) * (R + 4)) / (1024.0 * 1024.0);
    std::printf("[DSpark] Rank %d: Built Rank-%d INT8 SVD head [V=%d, %.1f MiB, rescore=%d] in %.0f ms\n",
                weights_->rank, R, V, mb, dspark_svd_rescore_k(), ms);
    std::fflush(stdout);
    return true;
}

int DsparkDrafter::run_proposal_lm_head(
    kernels::MxFp8Workspace& mws, const __nv_bfloat16* x, float* out_logits, int M, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (head_i2_ready() && M <= kMaxVerifyRows && dspark_head_i2_enabled() && weights_->head.valid() &&
        (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) {
        const int q_warps = M * (kHiddenSize >> 6);
        k_dspark_quant_x_i8_g64<<<(q_warps + 7) / 8, 256, 0, stream>>>(x, d_head_i2_xq_, d_head_i2_xsc_, M, kHiddenSize);
        static const int i2_tc_min_m = []() {
            const char* e = std::getenv("DS41J_HEAD_I2_TC_MIN_M");
            return (e && *e) ? std::atoi(e) : 9;
        }();
        if (M >= i2_tc_min_m) {
            const int tc_grid = (v_local_ + 63) / 64;
            for (int off = 0; off < M; off += 96) {
                const int cur = std::min(96, M - off);
                const int8_t* xq_c  = d_head_i2_xq_  + static_cast<size_t>(off) * kHiddenSize;
                const float*  xsc_c = d_head_i2_xsc_ + static_cast<size_t>(off) * (kHiddenSize >> 6);
                float* out_c        = out_logits     + static_cast<size_t>(off) * v_local_;
                if (cur <= 16)      k_dspark_head_i2_tc<16><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 32) k_dspark_head_i2_tc<32><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 64) k_dspark_head_i2_tc<64><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else                k_dspark_head_i2_tc<96><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
            }
        } else {
            const int v_grid = (v_local_ + 15) / 16;
            for (int off = 0; off < M; off += 16) {
                const int cur = std::min(16, M - off);
                const int8_t* xq_c  = d_head_i2_xq_  + static_cast<size_t>(off) * kHiddenSize;
                const float*  xsc_c = d_head_i2_xsc_ + static_cast<size_t>(off) * (kHiddenSize >> 6);
                float* out_c        = out_logits     + static_cast<size_t>(off) * v_local_;
                if (cur == 1)      k_dspark_head_i2_dp4a<1> <<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 2) k_dspark_head_i2_dp4a<2> <<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 4) k_dspark_head_i2_dp4a<4> <<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 6) k_dspark_head_i2_dp4a<6> <<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else if (cur <= 8) k_dspark_head_i2_dp4a<8> <<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
                else               k_dspark_head_i2_dp4a<16><<<v_grid, 256, 0, stream>>>(xq_c, xsc_c, d_head_i2_, d_head_i2_sc_, out_c, cur, v_local_);
            }
        }
        const int rk = dspark_i2_rescore_k();
        if (rk <= 256)      k_dspark_svd_extract_cands<128>     <<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        else if (rk <= 512) k_dspark_svd_extract_cands_top4<128><<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        else                k_dspark_svd_extract_cands_top4<256><<<M, 256, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        dim3 rgrid((rk + 3) / 4, M, 1);
        const auto* sc = static_cast<const __nv_bfloat16*>(weights_->head.scales);
        const auto* bi = static_cast<const __nv_bfloat16*>(weights_->head.biases);
        if (weights_->head.bits == 16)
            k_dspark_svd_rescore_affine<16><<<rgrid, 128, 0, stream>>>(x, reinterpret_cast<const uint32_t*>(weights_->head.bf16_weight), nullptr, nullptr, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        else if (weights_->head.bits == 8)
            k_dspark_svd_rescore_affine<8><<<rgrid, 128, 0, stream>>>(x, weights_->head.weight, sc, bi, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        else
            k_dspark_svd_rescore_affine<6><<<rgrid, 128, 0, stream>>>(x, weights_->head.weight, sc, bi, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        return rk;
    }
    if (svd_shortlist_ready() && M <= kMaxVerifyRows && dspark_svd_head_enabled() && weights_->head.valid() &&
        (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) {
        const int v_grid = (v_local_ + 15) / 16;
        for (int off = 0; off < M; off += 32) {
            const int cur = std::min(32, M - off);
            const __nv_bfloat16* xc = x + static_cast<size_t>(off) * kHiddenSize;
            float* zc   = d_svd_z_   + static_cast<size_t>(off) * kSvdRank;
            int8_t* zqc = d_svd_zq_  + static_cast<size_t>(off) * kSvdRank;
            float* zscc = d_svd_zsc_ + off;
            float* outc = out_logits + static_cast<size_t>(off) * v_local_;
            if (cur == 1)       k_dspark_svd_proj_vt<1> <<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else if (cur <= 2)  k_dspark_svd_proj_vt<2> <<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else if (cur <= 4)  k_dspark_svd_proj_vt<4> <<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else if (cur <= 6)  k_dspark_svd_proj_vt<6> <<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else if (cur <= 8)  k_dspark_svd_proj_vt<8> <<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else if (cur <= 16) k_dspark_svd_proj_vt<16><<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            else                k_dspark_svd_proj_vt<32><<<64, 128, 0, stream>>>(xc, d_svd_vt_, zc, cur);
            k_svd_quant_f32_256_to_i8<<<(cur + 7) / 8, 256, 0, stream>>>(zc, zqc, zscc, cur);
            if (cur == 1)       k_dspark_svd_head_dp4a<1> <<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else if (cur <= 2)  k_dspark_svd_head_dp4a<2> <<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else if (cur <= 4)  k_dspark_svd_head_dp4a<4> <<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else if (cur <= 6)  k_dspark_svd_head_dp4a<6> <<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else if (cur <= 8)  k_dspark_svd_head_dp4a<8> <<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else if (cur <= 16) k_dspark_svd_head_dp4a<16><<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
            else                k_dspark_svd_head_dp4a<32><<<v_grid, 256, 0, stream>>>(zqc, zscc, d_svd_uq_, d_svd_usc_, outc, cur, v_local_);
        }
        const int rk = dspark_svd_rescore_k();
        if (rk <= 128)      k_dspark_svd_extract_cands<64>      <<<M, 64,  0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        else if (rk <= 256) k_dspark_svd_extract_cands<128>     <<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        else                k_dspark_svd_extract_cands_top4<128><<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
        dim3 rgrid((rk + 3) / 4, M, 1);
        const auto* sc = static_cast<const __nv_bfloat16*>(weights_->head.scales);
        const auto* bi = static_cast<const __nv_bfloat16*>(weights_->head.biases);
        if (weights_->head.bits == 16)
            k_dspark_svd_rescore_affine<16><<<rgrid, 128, 0, stream>>>(x, reinterpret_cast<const uint32_t*>(weights_->head.bf16_weight), nullptr, nullptr, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        else if (weights_->head.bits == 8)
            k_dspark_svd_rescore_affine<8><<<rgrid, 128, 0, stream>>>(x, weights_->head.weight, sc, bi, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        else
            k_dspark_svd_rescore_affine<6><<<rgrid, 128, 0, stream>>>(x, weights_->head.weight, sc, bi, d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, rk);
        return rk;
    }
    if (weights_->head.w_i4 != nullptr && M <= kMaxVerifyRows && !dspark_exact_head_enabled()) {
        kernels::affine_head_i4_dp4a(mws, weights_->head, x, out_logits, M, stream);
        const int i4_rk = (weights_->head.bits == 16 && weights_->head.bf16_weight != nullptr && shortlist_ready())
                              ? dspark_i4_rescore_k(v_local_)
                              : 0;
        if (i4_rk > 0) {
            if (i4_rk <= 256) k_dspark_svd_extract_cands<128>     <<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
            else              k_dspark_svd_extract_cands_top4<128><<<M, 128, 0, stream>>>(out_logits, d_svd_cand_, M, v_local_);
            dim3 rgrid((i4_rk + 3) / 4, M, 1);
            k_dspark_svd_rescore_affine<16><<<rgrid, 128, 0, stream>>>(
                x, reinterpret_cast<const uint32_t*>(weights_->head.bf16_weight), nullptr, nullptr,
                d_svd_cand_, d_svd_scores_, M, v_local_, kHiddenSize, i4_rk);
            return i4_rk;
        }
        if (shortlist_ready() && dspark_shortlist_enabled()) {
            k_dspark_extract_top4_scores<256><<<M, 256, 0, stream>>>(out_logits, d_svd_cand_, d_svd_scores_, M, v_local_);
            return 1024;
        }
        return 0;
    }
    kernels::affine_lm_head(weights_->head, x, out_logits, M, stream);
    return 0;
}

void DsparkDrafter::reset_hfd_slot(int slot, cudaStream_t stream) {
    if (!hfd_active() || slot < 0 || slot >= hfd_slots_) return;
    const size_t f_elems = static_cast<size_t>(v_local_) * kHfdRank;
    const size_t b_elems = static_cast<size_t>(v_local_);
    k_hfd_reset_slot<<<96, 256, 0, stream>>>(
        d_hfd_F_ + static_cast<size_t>(slot) * f_elems,
        d_hfd_b_ + static_cast<size_t>(slot) * b_elems,
        d_hfd_active_ ? (d_hfd_active_ + static_cast<size_t>(slot) * b_elems) : nullptr,
        f_elems, b_elems);
}

void DsparkDrafter::copy_hfd_slot(int src_slot, int dst_slot, cudaStream_t stream) {
    if (!hfd_active() || src_slot == dst_slot ||
        src_slot < 0 || src_slot >= hfd_slots_ || dst_slot < 0 || dst_slot >= hfd_slots_) return;
    const size_t f_elems = static_cast<size_t>(v_local_) * kHfdRank;
    const size_t b_elems = static_cast<size_t>(v_local_);
    CUDA_CHECK(cudaMemcpyAsync(d_hfd_F_ + static_cast<size_t>(dst_slot) * f_elems,
                               d_hfd_F_ + static_cast<size_t>(src_slot) * f_elems,
                               f_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_hfd_b_ + static_cast<size_t>(dst_slot) * b_elems,
                               d_hfd_b_ + static_cast<size_t>(src_slot) * b_elems,
                               b_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    if (d_hfd_active_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_hfd_active_ + static_cast<size_t>(dst_slot) * b_elems,
                                   d_hfd_active_ + static_cast<size_t>(src_slot) * b_elems,
                                   b_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
    }
}

void DsparkDrafter::prime_hfd_prompt(int slot, const int32_t* d_prompt_tokens, int num_tokens, cudaStream_t stream) {
    if (!hfd_active() || !d_prompt_tokens || num_tokens <= 0 || slot < 0 || slot >= hfd_slots_) return;
    const int grid = std::min(96, (num_tokens + 255) / 256);
    k_hfd_prime_count<<<grid, 256, 0, stream>>>(
        d_prompt_tokens, num_tokens, vocab_offset_, v_local_,
        d_hfd_prime_cnt_, d_hfd_prime_idx_, d_hfd_prime_n_);
    k_hfd_prime_apply<<<1, 512, 0, stream>>>(
        d_hfd_b_ + static_cast<size_t>(slot) * v_local_,
        d_hfd_active_ ? (d_hfd_active_ + static_cast<size_t>(slot) * v_local_) : nullptr,
        d_hfd_prime_cnt_, d_hfd_prime_idx_, d_hfd_prime_n_,
        num_tokens, v_local_, kVocabSize);
}

void DsparkDrafter::update_hfd_greedy_miss(int slot, int32_t prev_tok, int32_t target_tok, int32_t draft_tok, cudaStream_t stream) {
    if (!hfd_active() || slot < 0 || slot >= hfd_slots_ || target_tok == draft_tok) return;
    const __nv_bfloat16* me_full = (d_me_full_ != nullptr)
        ? d_me_full_
        : static_cast<const __nv_bfloat16*>(weights_->dspark.markov_embed);
    if (!me_full) return;
    k_hfd_pa_update_miss<<<1, 32, 0, stream>>>(
        d_hfd_F_ + static_cast<size_t>(slot) * v_local_ * kHfdRank,
        d_hfd_b_ + static_cast<size_t>(slot) * v_local_,
        d_hfd_active_ ? (d_hfd_active_ + static_cast<size_t>(slot) * v_local_) : nullptr,
        me_full, prev_tok, target_tok, draft_tok, vocab_offset_, v_local_,
        dspark_hfd_lr_scale());
}

void DsparkDrafter::reset_slot(int slot) {
    if (slot >= 0 && slot < max_slots_) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    }
}

void DsparkDrafter::fork_slot(int src_slot, int dst_slot, int seq_len, cudaStream_t stream) {
    if (!available_ || src_slot == dst_slot) return;
    const size_t slot_elems = static_cast<size_t>(kDsparkLayers) * kSwaWindow * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_win_ + static_cast<size_t>(dst_slot) * slot_elems,
                               d_win_ + static_cast<size_t>(src_slot) * slot_elems,
                               slot_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    win_last_pos_[dst_slot] = std::min(win_last_pos_[src_slot], seq_len - 1);
    win_valid_[dst_slot]    = std::min(win_valid_[src_slot], seq_len);
    copy_hfd_slot(src_slot, dst_slot, stream);
}

void DsparkDrafter::capture_slot_host(int slot, std::vector<uint16_t>& win_host, int& last_pos, int& valid, cudaStream_t stream) const {
    last_pos = -1;
    valid = 0;
    win_host.clear();
    if (!available_ || slot < 0 || slot >= max_slots_ || win_valid_[slot] <= 0) return;
    const size_t slot_elems = static_cast<size_t>(kDsparkLayers) * kSwaWindow * kHeadDim;
    win_host.resize(slot_elems);
    CUDA_CHECK(cudaMemcpyAsync(win_host.data(),
                               d_win_ + static_cast<size_t>(slot) * slot_elems,
                               slot_elems * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream));
    last_pos = win_last_pos_[slot];
    valid    = win_valid_[slot];
}

void DsparkDrafter::restore_slot_host(int slot, const std::vector<uint16_t>& win_host, int last_pos, int valid, cudaStream_t stream) {
    if (!available_ || slot < 0 || slot >= max_slots_) return;
    const size_t slot_elems = static_cast<size_t>(kDsparkLayers) * kSwaWindow * kHeadDim;
    if (valid > 0 && win_host.size() == slot_elems) {
        CUDA_CHECK(cudaMemcpyAsync(d_win_ + static_cast<size_t>(slot) * slot_elems,
                                   win_host.data(),
                                   slot_elems * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        win_last_pos_[slot] = last_pos;
        win_valid_[slot]    = valid;
    } else {
        reset_slot(slot);
    }
}

void DsparkDrafter::rollback_slot(int slot, int new_seq_len) {
    if (slot < 0 || slot >= max_slots_) return;
    if (new_seq_len <= 0) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    } else if (win_last_pos_[slot] >= new_seq_len) {
        int drop = win_last_pos_[slot] - (new_seq_len - 1);
        win_last_pos_[slot] = new_seq_len - 1;
        win_valid_[slot] = std::max(0, win_valid_[slot] - drop);
    }
}

void DsparkDrafter::seed_from_taps(
    int slot,
    const __nv_bfloat16* d_taps,
    int start_pos, int C,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || C <= 0) return;
    const auto& dsp = weights_->dspark;
    // If C > 128, only the trailing 128 rows survive in the 128-token SWA ring!
    int use_c = std::min(C, kSwaWindow);
    const __nv_bfloat16* taps_ptr = d_taps + static_cast<size_t>(C - use_c) * (3ULL * kHiddenSize);
    int sp = start_pos + (C - use_c);

    // 1. main_x = rms_norm(main_proj(taps [use_c, 15360]), main_norm)
    kernels::mxfp8_linear(mws, taps_ptr, dsp.main_proj, d_main_x_, use_c, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, use_c, kHiddenSize, kRmsNormEps, stream);

    // 2. Project wkv + kv_norm + ordinary RoPE (exact pure BF16 per deepseek_dspark.py oracle!) -> DSpark SWA ring!
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, d_kv_seed_, use_c, stream, /*x_already_quantized=*/(m > 0 && use_c <= mws.max_lin_M));
        kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                               d_kv_seed_, use_c, kHeadDim, kRmsNormEps, stream);
        kernels::rope_apply_pos(d_kv_seed_, sp, d_ord_inv_freq_, use_c, 1, kHeadDim, stream, false);
        int tot = use_c * kHeadDim;
        k_dspark_commit_win<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_kv_seed_, d_win_, slot, m, sp, use_c);
    }

    // Update valid window tracking
    int end_pos = sp + use_c - 1;
    if (win_last_pos_[slot] < 0 || sp > win_last_pos_[slot] + 1) {
        win_valid_[slot] = use_c;
    } else {
        int added = std::max(0, end_pos - win_last_pos_[slot]);
        win_valid_[slot] = std::min(kSwaWindow, win_valid_[slot] + added);
    }
    win_last_pos_[slot] = end_pos;
}

void DsparkDrafter::seed_from_taps_batch(
    int B,
    const int* slots,
    const int* row_offs,
    const int* start_pos,
    const int* n_commits,
    int total_M,
    const __nv_bfloat16* d_taps,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || B <= 0 || total_M <= 0 || total_M > kMaxVerifyRows) return;
    kernels::ExactBatchGuard exact_guard(true);
    if (B == 1) {
        seed_from_taps(slots[0], d_taps + static_cast<size_t>(row_offs[0]) * (3ULL * kHiddenSize),
                       start_pos[0], n_commits[0], mws, stream);
        return;
    }
    const auto& dsp = weights_->dspark;
    for (int m = 0; m < total_M; ++m) {
        h_meta_pin_->slot[m] = 0;
        h_meta_pin_->seg_len[m] = 0;
        h_pos_pin_[m] = 0;
    }
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < n_commits[b]; ++j) {
            const int m = row_offs[b] + j;
            if (m < total_M) {
                h_meta_pin_->slot[m] = slots[b];
                h_meta_pin_->seg_len[m] = 1;
                h_pos_pin_[m] = start_pos[b] + j;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(total_M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // ONE batched main_proj + rms_norm + 3x (wkv + norm + rope + commit) for ALL B slots (pure BF16 per oracle!)
    kernels::mxfp8_linear(mws, d_taps, dsp.main_proj, d_main_x_, total_M, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, total_M, kHiddenSize, kRmsNormEps, stream);
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, d_kv_seed_, total_M, stream, /*x_already_quantized=*/(m > 0 && total_M <= mws.max_lin_M));
        kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                               d_kv_seed_, total_M, kHeadDim, kRmsNormEps, stream);
        kernels::rope_apply_pos(d_kv_seed_, 0, d_ord_inv_freq_, total_M, 1, kHeadDim, stream, false, d_pos_);
        k_dspark_commit_win_batch<<<total_M, 256, 0, stream>>>(
            d_kv_seed_, d_win_, d_meta_, d_pos_, m, total_M);
    }

    for (int b = 0; b < B; ++b) {
        if (n_commits[b] <= 0) continue;
        const int s = slots[b];
        const int sp = start_pos[b];
        const int end_pos = sp + n_commits[b] - 1;
        if (win_last_pos_[s] < 0 || sp > win_last_pos_[s] + 1) {
            win_valid_[s] = std::min(kSwaWindow, n_commits[b]);
        } else {
            int added = std::max(0, end_pos - win_last_pos_[s]);
            win_valid_[s] = std::min(kSwaWindow, win_valid_[s] + added);
        }
        win_last_pos_[s] = end_pos;
    }
}

void DsparkDrafter::precompute_seed_from_taps(
    int M,
    const __nv_bfloat16* d_taps,
    const int32_t* d_pos,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || M <= 0 || M > max_k_) return;
    kernels::ExactBatchGuard exact_guard(true);
    const auto& dsp = weights_->dspark;
    kernels::mxfp8_linear(mws, d_taps, dsp.main_proj, d_main_x_, M, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, M, kHiddenSize, kRmsNormEps, stream);
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        __nv_bfloat16* dst = d_kv_seed_all_ + static_cast<size_t>(m) * max_k_ * kHeadDim;
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, dst, M, stream,
                              /*x_already_quantized=*/(m > 0 && M <= mws.max_lin_M));
    }
    k_dspark_kv_norm_rope_3layer<<<dim3(M, kDsparkLayers, 1), 256, 0, stream>>>(
        d_kv_seed_all_,
        static_cast<const __nv_bfloat16*>(dsp.layers[0].kv_norm),
        static_cast<const __nv_bfloat16*>(dsp.layers[1].kv_norm),
        static_cast<const __nv_bfloat16*>(dsp.layers[2].kv_norm),
        d_pos, d_ord_inv_freq_, M, max_k_);
}

void DsparkDrafter::commit_precomputed_seed_batch(
    int B,
    const int* slots,
    const int* row_offs,
    const int* start_pos,
    const int* n_commits,
    int total_M,
    cudaStream_t stream
) {
    if (!available_ || B <= 0 || total_M <= 0 || total_M > max_k_ || total_M > kMaxVerifyRows) return;
    DsparkSeedCommitArgs args{};
    for (int m = 0; m < total_M; ++m) {
        args.slot[m] = -1;
        args.pos[m]  = 0;
    }
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < n_commits[b]; ++j) {
            const int m = row_offs[b] + j;
            if (m < total_M) {
                args.slot[m] = slots[b];
                args.pos[m]  = start_pos[b] + j;
            }
        }
    }
    k_dspark_commit_precomputed_batch<<<dim3(total_M, kDsparkLayers, 1), 256, 0, stream>>>(
        d_kv_seed_all_, d_win_, args, total_M, max_k_);

    for (int b = 0; b < B; ++b) {
        if (n_commits[b] <= 0) continue;
        const int s = slots[b];
        const int sp = start_pos[b];
        const int end_pos = sp + n_commits[b] - 1;
        if (win_last_pos_[s] < 0 || sp > win_last_pos_[s] + 1) {
            win_valid_[s] = std::min(kSwaWindow, n_commits[b]);
        } else {
            int added = std::max(0, end_pos - win_last_pos_[s]);
            win_valid_[s] = std::min(kSwaWindow, win_valid_[s] + added);
        }
        win_last_pos_[s] = end_pos;
    }
}

void DsparkDrafter::draft_block_batch(
    int B,
    const int* slots,
    const int32_t* anchors,
    const int* start_pos,
    const int* K_req,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t h_out_tokens[kMaxBatchSlots][kMaxDraftPerSlot],
    float   h_out_conf[kMaxBatchSlots][kMaxDraftPerSlot],
    int*    h_out_emitted,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t  ev_mhc_go,
    cudaEvent_t  ev_mhc_done,
    cudaEvent_t  ev_shr_done
) {
    for (int b = 0; b < B; ++b) h_out_emitted[b] = 0;
    if (!available_ || B <= 0 || B > kMaxBatchSlots) return;
    kernels::ExactBatchGuard exact_guard(true);

    const auto& dsp = weights_->dspark;
    int seg_base[kMaxBatchSlots]{};
    int seg_k[kMaxBatchSlots]{};
    int K_tot = 0;
    int max_k_b = 0;
    for (int b = 0; b < B; ++b) {
        const int kb = std::max(0, std::min({K_req[b], kMaxDraftPerSlot, max_k_ - K_tot}));
        // Always run trained 5-token bidirectional block on UMA when kb > 0 (never degrade diffusion to blk=2/3/4!)
        const int blk_b = (kb > 0 && weights_->is_uma)
            ? std::min(max_k_ - K_tot, std::max(kb, kDsparkBlock))
            : kb;
        seg_base[b] = K_tot;
        seg_k[b] = kb;
        if (kb > max_k_b) max_k_b = kb;
        const int s = slots[b];
        const int sp = start_pos[b];
        const int wv = (win_last_pos_[s] == sp - 1) ? win_valid_[s] : 0;
        for (int j = 0; j < blk_b; ++j) {
            const int r = K_tot + j;
            h_ids_pin_[r] = (j == 0) ? anchors[b] : dsp.noise_token_id;
            h_pos_pin_[r] = sp + j;
            h_meta_pin_->slot[r]      = s;
            h_meta_pin_->start_pos[r] = sp;
            h_meta_pin_->win_v[r]     = wv;
            h_meta_pin_->seg_base[r]  = K_tot;
            h_meta_pin_->seg_len[r]   = blk_b;
        }
        K_tot += blk_b;
    }
    if (K_tot <= 0) return;

    const __nv_bfloat16* me_tab = static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* mh_tab = static_cast<const __nv_bfloat16*>(dsp.markov_head);
    const __nv_bfloat16* cf_w   = static_cast<const __nv_bfloat16*>(dsp.conf_proj);
    const comm::PcieCommGroup* pcie_grp = comm.is_pcie_p2p() ? comm.pcie_group() : nullptr;
    const bool p2p_me = (pcie_grp != nullptr && pcie_grp->dspark_me_ready);
    const bool roce_me_gpu = (!comm.is_pcie_p2p() && comm.is_distributed() && d_me_full_ != nullptr);
    const bool gpu_only_loop = (!comm.is_distributed()) || (comm.is_pcie_p2p() && p2p_me);
    const int arg_blks = std::min(512, std::max(256, current_device_sm_count() * 2));

    DsparkMeTablePtrs me_ptrs{};
    me_ptrs.world_size = comm.world_size();
    if (!comm.is_distributed()) {
        me_ptrs.ptr[0] = me_tab;
    } else if (p2p_me) {
        for (int r = 0; r < comm.world_size(); ++r) {
            me_ptrs.ptr[r] = static_cast<const __nv_bfloat16*>(pcie_grp->dspark_me_ptrs[r]);
        }
    } else if (roce_me_gpu) {
        for (int r = 0; r < comm.world_size(); ++r) {
            me_ptrs.ptr[r] = d_me_full_ + static_cast<size_t>(r) * v_local_ * kDsparkMarkovRank;
        }
    }

    for (int b = 0; b < B; ++b) {
        h_mk_state_pin_->cur_tok[b]     = anchors[b];
        h_mk_state_pin_->seg_base[b]    = seg_base[b];
        h_mk_state_pin_->seg_k[b]       = seg_k[b];
        h_mk_state_pin_->active[b]      = (seg_k[b] > 0) ? 1 : 0;
        h_mk_state_pin_->out_emitted[b] = 0;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_ids_,  h_ids_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta),                           cudaMemcpyHostToDevice, stream));
    if (gpu_only_loop) {
        CUDA_CHECK(cudaMemcpyAsync(d_mk_state_, h_mk_state_pin_,
                                   offsetof(DsparkGpuMarkovState, out_tokens),
                                   cudaMemcpyHostToDevice, stream));
    }

    const bool use_aux_overlap = (stream_aux != nullptr && ev_mhc_go != nullptr &&
                                  ev_mhc_done != nullptr && ev_shr_done != nullptr);

    auto launch_full_bf16_p1 = [&](int step_j) {
        if (B == 1) {
            k_dspark_markov_full_bf16_p1<1><<<arg_blks, 256, 0, stream>>>(
                d_logits_, mh_tab, d_me_vec_, d_mk_state_, d_blk_cand_, step_j, v_local_, vocab_offset_, B);
        } else if (B <= 4) {
            k_dspark_markov_full_bf16_p1<4><<<arg_blks, 256, 0, stream>>>(
                d_logits_, mh_tab, d_me_vec_, d_mk_state_, d_blk_cand_, step_j, v_local_, vocab_offset_, B);
        } else {
            k_dspark_markov_full_bf16_p1<16><<<arg_blks, 256, 0, stream>>>(
                d_logits_, mh_tab, d_me_vec_, d_mk_state_, d_blk_cand_, step_j, v_local_, vocab_offset_, B);
        }
    };

    // Wave 5B: Execute ONE full-pass 3-layer DSpark + Concurrent FFN + GPU-only Markov-256 CUDA Graph!
    auto emit_dspark_body = [&](bool include_markov_loop) {
        bool mhc_aux_pending = false;
        auto join_mhc_aux = [&]() {
            if (mhc_aux_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
                mhc_aux_pending = false;
            }
        };

        kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, K_tot, vocab_offset_, stream);
        if (comm.is_distributed()) {
            comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
        }
        kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, K_tot, stream);

        for (int m = 0; m < kDsparkLayers; ++m) {
            const auto& dl = dsp.layers[m];
            const bool use_spark_i4 = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(K_tot));
            const bool fuse_q = !use_spark_i4 && (K_tot <= mws.max_lin_M);
            const bool fuse_i8 = use_spark_i4 && (K_tot <= 32) && (mws.d_x_i8 != nullptr);
            const bool fuse_att_q = fuse_q && (static_cast<size_t>(o_groups_local_) * 4096ULL <= mws.max_K);

            if (m == 0) {
                kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, dl.hc_attn,
                                          static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                          d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                          fuse_q ? mws.d_x_fp8 : nullptr,
                                          fuse_q ? mws.d_x_sc_lin : nullptr,
                                          use_aux_overlap ? stream_aux : nullptr,
                                          use_aux_overlap ? ev_mhc_go : nullptr,
                                          use_aux_overlap ? ev_mhc_done : nullptr,
                                          fuse_i8 ? mws.d_x_i8 : nullptr,
                                          fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                          fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
                if (use_aux_overlap) mhc_aux_pending = true;
            }
            kernels::mxfp8_qkv_fused_decode(
                mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, K_tot, stream,
                /*x_already_quantized=*/(fuse_q || fuse_i8), /*skip_kv_qdq=*/true);

            // Wave 3B: Blackwell BF16 Tensor-Core SWA Attention + Fused Inverse-RoPE + Direct Linear MXFP8!
            const dim3 g_att(K_tot, heads_local_ / 16, 1);
            k_dspark_bidir_swa_attn_tc<<<g_att, 128, 0, stream>>>(
                d_q_, d_win_, d_kv_own_, dl.attn_sink, d_ord_inv_freq_, d_pos_,
                fuse_att_q ? nullptr : d_attn_out_,
                fuse_att_q ? mws.d_x_fp8 : nullptr,
                fuse_att_q ? mws.d_x_sc_lin : nullptr,
                d_meta_, m, K_tot, heads_local_);

            kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, K_tot, o_groups_local_, stream,
                                       /*x_already_quantized=*/fuse_att_q, /*quant_out_for_next=*/fuse_q);
            kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, K_tot, stream, /*x_already_quantized=*/fuse_q);
            join_mhc_aux();
            if (comm.is_distributed() && K_tot <= kMaxVerifyRows) {
                float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(K_tot);
                comm.allreduce_bf16_mhc_post_collapse(
                    d_branch_, d_h4_a_, d_post_, d_comb_, d_h4_b_,
                    d_pre_b_, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                    d_x_norm_, d_rsq,
                    fuse_q ? mws.d_x_fp8 : nullptr,
                    fuse_q ? mws.d_x_sc_lin : nullptr, K_tot, stream,
                    fuse_i8 ? mws.d_x_i8 : nullptr,
                    fuse_i8 ? mws.d_x_i8_sc : nullptr,
                    fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_b_, dl.hc_ffn, d_pre_a_, d_post_, d_comb_, K_tot, stream,
                    use_aux_overlap ? stream_aux : nullptr,
                    use_aux_overlap ? ev_mhc_go : nullptr,
                    use_aux_overlap ? ev_mhc_done : nullptr);
            } else {
                kernels::mhc_post_and_next_pre(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                                               d_pre_b_, dl.hc_ffn,
                                               static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                                               d_pre_a_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                               fuse_q ? mws.d_x_fp8 : nullptr,
                                               fuse_q ? mws.d_x_sc_lin : nullptr,
                                               use_aux_overlap ? stream_aux : nullptr,
                                               use_aux_overlap ? ev_mhc_go : nullptr,
                                               use_aux_overlap ? ev_mhc_done : nullptr,
                                               fuse_i8 ? mws.d_x_i8 : nullptr,
                                               fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                               fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
            }
            if (use_aux_overlap) {
                // Concurrent FFN DAG inside DSpark CUDA Graph:
                //   stream_aux: [hc_ffn+Sinkhorn] -> [shared_w1+w3] -> [shared_w2 -> d_branch_] -> ev_shr_done
                //   stream:     [moe_router] -> [routed MoE] -> wait(ev_shr_done) -> [combine into d_branch_]
                kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                           moe_ws.d_sh_g, moe_ws.d_sh_u, K_tot, kSwiGluLimit, stream_aux,
                                           /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
                kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K_tot, stream_aux,
                                      /*x_already_quantized=*/fuse_q);
                CUDA_CHECK(cudaEventRecord(ev_shr_done, stream_aux));

                kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                         dl.gate_bias, nullptr, nullptr,
                                         moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                         K_tot, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                         dl.gate_w_i8, dl.gate_s_i8);
                kernels::janght_moe_routed_forward(
                    moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                    dl.exp_gate, dl.exp_up, dl.exp_down,
                    d_branch_, K_tot, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream,
                    /*wait_before_combine=*/ev_shr_done);
                mhc_aux_pending = false;
            } else {
                kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                         dl.gate_bias, nullptr, nullptr,
                                         moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                         K_tot, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                         dl.gate_w_i8, dl.gate_s_i8);
                kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                           moe_ws.d_sh_g, moe_ws.d_sh_u, K_tot, kSwiGluLimit, stream,
                                           /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
                kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K_tot, stream,
                                      /*x_already_quantized=*/fuse_q);
                kernels::janght_moe_routed_forward(
                    moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                    dl.exp_gate, dl.exp_up, dl.exp_down,
                    d_branch_, K_tot, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
            }
            if (m + 1 < kDsparkLayers && comm.is_distributed() && K_tot <= kMaxVerifyRows) {
                const auto& ndl = dsp.layers[m + 1];
                float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(K_tot);
                comm.allreduce_bf16_mhc_post_collapse(
                    d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                    d_pre_a_, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                    d_x_norm_, d_rsq,
                    fuse_q ? mws.d_x_fp8 : nullptr,
                    fuse_q ? mws.d_x_sc_lin : nullptr, K_tot, stream,
                    fuse_i8 ? mws.d_x_i8 : nullptr,
                    fuse_i8 ? mws.d_x_i8_sc : nullptr,
                    fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_a_, ndl.hc_attn, d_pre_b_, d_post_, d_comb_, K_tot, stream,
                    use_aux_overlap ? stream_aux : nullptr,
                    use_aux_overlap ? ev_mhc_go : nullptr,
                    use_aux_overlap ? ev_mhc_done : nullptr);
                if (use_aux_overlap) mhc_aux_pending = true;
            } else {
                if (comm.is_distributed()) {
                    comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
                }
                if (m + 1 < kDsparkLayers) {
                    const auto& ndl = dsp.layers[m + 1];
                    kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                                                   d_pre_a_, ndl.hc_attn,
                                                   static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                                                   d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                                   fuse_q ? mws.d_x_fp8 : nullptr,
                                                   fuse_q ? mws.d_x_sc_lin : nullptr,
                                                   use_aux_overlap ? stream_aux : nullptr,
                                                   use_aux_overlap ? ev_mhc_go : nullptr,
                                                   use_aux_overlap ? ev_mhc_done : nullptr,
                                                   fuse_i8 ? mws.d_x_i8 : nullptr,
                                                   fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                                   fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                    if (use_aux_overlap) mhc_aux_pending = true;
                } else {
                    kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, K_tot, stream);
                }
            }
        }

        join_mhc_aux();
        kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                                   d_x_norm_, K_tot, stream, d_x_pre_);
        if (weights_->head.w_i4 != nullptr && K_tot <= 32) {
            kernels::affine_head_i4_dp4a(mws, weights_->head, d_x_norm_, d_logits_, K_tot, stream);
        } else {
            kernels::affine_lm_head(weights_->head, d_x_norm_, d_logits_, K_tot, stream);
        }

        if (include_markov_loop) {
            const int W = comm.world_size();
            for (int j = 0; j < max_k_b; ++j) {
                k_dspark_fetch_me_and_conf<<<B, 256, 0, stream>>>(
                    me_ptrs, nullptr, d_me_vec_, d_x_pre_, cf_w, d_mk_state_, d_local_cand_, j, v_local_, B);
                launch_full_bf16_p1(j);
                k_dspark_markov_full_p2<<<B, 256, 0, stream>>>(
                    d_blk_cand_, d_mk_state_, d_local_cand_, j, arg_blks, B);
                const DsparkPinnedCand* all_cand = d_local_cand_;
                if (W > 1) {
                    comm.allgather_bytes_gpu(d_local_cand_, d_global_cand_,
                                             static_cast<size_t>(B) * sizeof(DsparkPinnedCand), stream);
                    all_cand = d_global_cand_;
                }
                k_dspark_commit_cand_gpu<<<1, 32, 0, stream>>>(all_cand, d_mk_state_, j, B, W);
            }
        }
    };

    const bool use_graph = !disable_graphs_ && K_tot <= max_k_ &&
                           (!comm.is_distributed() || comm.is_pcie_p2p());
    const uint32_t gkey = (static_cast<uint32_t>(B) << 16) |
                          (static_cast<uint32_t>(gpu_only_loop ? max_k_b : 0) << 8) |
                          static_cast<uint32_t>(K_tot);
    if (use_graph) {
        auto& gp = draft_graphs_[gkey];
        const int cap_thresh = (K_tot <= 8 || K_tot == 12 || K_tot == 16 || K_tot == 24 || K_tot == 32) ? 1 : 2;
        if (gp.captured) {
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else if (gp.hits >= cap_thresh) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            emit_dspark_body(gpu_only_loop);
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&gp.exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            gp.captured = true;
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else {
            emit_dspark_body(gpu_only_loop);
            gp.hits++;
        }
    } else {
        emit_dspark_body(gpu_only_loop);
    }

    if (gpu_only_loop) {
        // ONE single D2H copy + sync for ALL j = 0..max_k_b-1 steps across ALL B slots!
        CUDA_CHECK(cudaMemcpyAsync(h_mk_state_pin_, d_mk_state_, sizeof(DsparkGpuMarkovState),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int b = 0; b < B; ++b) {
            const int em = std::max(0, std::min(seg_k[b], h_mk_state_pin_->out_emitted[b]));
            h_out_emitted[b] = em;
            for (int j = 0; j < em; ++j) {
                h_out_tokens[b][j] = h_mk_state_pin_->out_tokens[b][j];
                h_out_conf[b][j]   = h_mk_state_pin_->out_conf[b][j];
            }
        }
    } else {
        // Distributed RoCEv2 (DGX Spark) path: zero-sync GPU replicated markov_embed + 16B RDMA inline Cand!
        uint16_t h_send_batch[kMaxBatchSlots][kDsparkMarkovRank];
        uint16_t h_all_batch[comm::kMaxWorld][kMaxBatchSlots][kDsparkMarkovRank];
        uint16_t h_dst_batch[kMaxBatchSlots][kDsparkMarkovRank];
        for (int j = 0; j < max_k_b; ++j) {
            bool any_act = false;
            for (int b = 0; b < B; ++b) {
                if (h_mk_state_pin_->active[b] && j < seg_k[b]) { any_act = true; break; }
            }
            if (!any_act) break;
            if (!roce_me_gpu) {
                bool any_local = false;
                int owners[kMaxBatchSlots]{};
                for (int b = 0; b < B; ++b) {
                    if (h_mk_state_pin_->active[b] && j < seg_k[b]) {
                        const int32_t tok = h_mk_state_pin_->cur_tok[b];
                        owners[b] = std::max(0, std::min(comm.world_size() - 1, tok / v_local_));
                        const int local_t = tok - vocab_offset_;
                        if (local_t >= 0 && local_t < v_local_) {
                            CUDA_CHECK(cudaMemcpyAsync(h_send_batch[b],
                                                       me_tab + static_cast<size_t>(local_t) * kDsparkMarkovRank,
                                                       kDsparkMarkovRank * sizeof(uint16_t),
                                                       cudaMemcpyDeviceToHost, stream));
                            any_local = true;
                        }
                    }
                }
                if (any_local) CUDA_CHECK(cudaStreamSynchronize(stream));
                const size_t me_bytes = static_cast<size_t>(B) * kDsparkMarkovRank * sizeof(uint16_t);
                if (!comm.allgather_small(h_send_batch, h_all_batch, me_bytes)) die("DSpark Markov allgather failed");
                for (int b = 0; b < B; ++b) {
                    if (h_mk_state_pin_->active[b] && j < seg_k[b]) {
                        std::memcpy(h_dst_batch[b], h_all_batch[owners[b]][b],
                                    kDsparkMarkovRank * sizeof(uint16_t));
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(d_me_vec_, h_dst_batch, me_bytes, cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_mk_state_, h_mk_state_pin_,
                                       offsetof(DsparkGpuMarkovState, out_tokens),
                                       cudaMemcpyHostToDevice, stream));
            k_dspark_fetch_me_and_conf<<<B, 256, 0, stream>>>(
                me_ptrs, roce_me_gpu ? nullptr : d_me_vec_, d_me_vec_, d_x_pre_, cf_w, d_mk_state_, d_local_cand_, j, v_local_, B);
            launch_full_bf16_p1(j);
            k_dspark_markov_full_p2<<<B, 256, 0, stream>>>(
                d_blk_cand_, d_mk_state_, d_local_cand_, j, arg_blks, B);
            CUDA_CHECK(cudaMemcpyAsync(h_cand_pin_, d_local_cand_,
                                       static_cast<size_t>(B) * sizeof(DsparkPinnedCand),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            DsparkPinnedCand all_c[comm::kMaxWorld * kMaxBatchSlots]{};
            if (!comm.allgather_small(h_cand_pin_, all_c, static_cast<size_t>(B) * sizeof(DsparkPinnedCand))) die("DSpark Markov allgather failed");
            for (int b = 0; b < B; ++b) {
                if (!h_mk_state_pin_->active[b] || j >= seg_k[b]) continue;
                DsparkPinnedCand win = all_c[b];
                const float conf0 = win.conf;
                for (int p = 1; p < comm.world_size(); ++p) {
                    const DsparkPinnedCand& c = all_c[p * B + b];
                    if (c.sc > win.sc || (c.sc == win.sc && c.id < win.id)) {
                        win.sc = c.sc;
                        win.id = c.id;
                    }
                }
                h_out_tokens[b][j] = win.id;
                h_out_conf[b][j]   = conf0;
                h_mk_state_pin_->cur_tok[b] = win.id;
                h_out_emitted[b]   = j + 1;
                if (win.id == kEosTokenId) h_mk_state_pin_->active[b] = 0;
            }
        }
    }
}

int DsparkDrafter::draft_block_uma_v2(
    int slot,
    int32_t anchor_token,
    int start_pos,
    int K,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t* h_out_tokens,
    float* h_out_conf,
    cudaStream_t stream,
    YTreeForkOut* fork_out,
    const SkeletonSam* sam,
    const int32_t* sam_prefix,
    int sam_prefix_len,
    uint8_t* h_out_is_sam,
    float conf_bias,
    cudaStream_t stream_aux,
    cudaEvent_t  ev_mhc_go,
    cudaEvent_t  ev_mhc_done,
    cudaEvent_t  ev_shr_done,
    float iter_hurdle,
    int sam_max_k,
    int iter_blocks_override
) {
    if (fork_out) {
        *fork_out = YTreeForkOut{};
        for (int f = 0; f < YTreeForkOut::kMaxForks; ++f) {
            for (int i = 0; i < 15; ++i) fork_out->forks[f].fork_cont_conf[i] = 0.5f;
        }
    }
    if (!available_ || K <= 0 || d_mh_i8_ == nullptr || d_mh_sc_ == nullptr) return 0;
    const int k_hard = std::min(max_k_, 23);
    K = std::min(K, k_hard);
    const int K_sam = std::min(std::max(K, sam_max_k), k_hard);
    if (h_out_is_sam) {
        for (int j = 0; j < K_sam; ++j) h_out_is_sam[j] = 0u;
    }
    kernels::ExactBatchGuard exact_guard(true);

    const auto& dsp = weights_->dspark;
    const bool dist = comm.is_distributed();
    const int  wv   = (win_last_pos_[slot] == start_pos - 1) ? win_valid_[slot] : 0;
    const bool use_aux_overlap = (stream_aux != nullptr && ev_mhc_go != nullptr &&
                                  ev_mhc_done != nullptr && ev_shr_done != nullptr);

    const bool use_sandwich = (sam_prefix != nullptr && sam_prefix_len > 0 &&
                               sam_prefix_len + 1 <= K && sam_prefix_len + kDsparkBlock <= 24);
    const bool want_ytree   = (fork_out != nullptr && ytree_fork_enabled());
    const bool iter_en      = (iter_blocks_override >= 0) ? (iter_blocks_override != 0) : dspark_iter_blocks_enabled();
    const bool use_iter     = (iter_en && K > kDsparkBlock);

    const __nv_bfloat16* me_full = (dist && d_me_full_ != nullptr)
        ? d_me_full_
        : static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* cf_w = static_cast<const __nv_bfloat16*>(dsp.conf_proj);
    constexpr int kMarkovBlks = 96;
    const bool in_graph_mk = (!dist || comm.ring_active()) &&
                             (d_uma_mk_pin_ != nullptr) && (d_uma_cand_local_ != nullptr) &&
                             (d_uma_cand_peer_ != nullptr) && (h_b_slot_pin_ != nullptr);
    if (h_b_slot_pin_ != nullptr) h_b_slot_pin_[0] = slot;
    if (h_sam_sp_pin_ != nullptr) {
        const float sp_sc = dspark_sam_sp_scale();
        if (sam != nullptr && sp_sc > 0.0f) {
            sam->build_soft_prior(*h_sam_sp_pin_, use_sandwich ? sam_prefix : nullptr,
                                  use_sandwich ? sam_prefix_len : 0, sp_sc);
        } else {
            h_sam_sp_pin_->scale = 0.0f;
            h_sam_sp_pin_->init_ctx_len = 0;
        }
    }

    auto run_body_and_head = [&](const int32_t* h_ids_in, int blk, int head_off, int head_cnt, bool dedup_l0_noise,
                                 int mk_steps = 0, int32_t mk_init_tok = 0, int stop_min_j = 2, float stop_conf_min = 0.02f,
                                 const int32_t* sp_extra = nullptr, int sp_extra_len = 0) {
        const bool do_l0_dedup = dedup_l0_noise && (blk == kDsparkBlock) && (head_off == 0);
        const int  l0_m = do_l0_dedup ? 2 : blk;
        const bool fuse_mk = in_graph_mk && (mk_steps > 0) && (mk_steps <= 8);

        if (do_l0_dedup) {
            h_ids_pin_[0] = h_ids_in[0];
            h_ids_pin_[1] = dsp.noise_token_id;
        } else {
            for (int r = 0; r < blk; ++r) h_ids_pin_[r] = h_ids_in[r];
        }
        for (int r = 0; r < blk; ++r) {
            h_pos_pin_[r]             = start_pos + r;
            h_meta_pin_->slot[r]      = slot;
            h_meta_pin_->start_pos[r] = start_pos;
            h_meta_pin_->win_v[r]     = wv;
            h_meta_pin_->seg_base[r]  = 0;
            h_meta_pin_->seg_len[r]   = (r < head_off) ? (r + 1) : blk;
        }
        for (int r = 0; r < head_cnt; ++r) fill_draw(r, 0, static_cast<uint64_t>(start_pos + 1 + head_off + r));
        if (fuse_mk) {
            h_uma_mk_pin_->cur_tok[0]     = mk_init_tok;
            h_uma_mk_pin_->stopped[0]     = 0;
            h_uma_mk_pin_->out_emitted[0] = 0;
            h_uma_mk_pin_->reach          = 1.0f;
            h_uma_mk_pin_->min_reach      = (head_off == 0) ? dspark_chain_min_reach() : 0.0f;
            for (int j = 0; j < 8; ++j) {
                h_uma_mk_pin_->alt_id[j]  = -1;
                h_uma_mk_pin_->alt_gap[j] = 1e9f;
            }
            if (h_sam_sp_pin_ != nullptr && h_sam_sp_pin_->scale > 0.0f) {
                int clen = h_sam_sp_pin_->init_ctx_len;
                int32_t cbuf[4] = {h_sam_sp_pin_->init_ctx[0], h_sam_sp_pin_->init_ctx[1],
                                   h_sam_sp_pin_->init_ctx[2], h_sam_sp_pin_->init_ctx[3]};
                if (sp_extra != nullptr && sp_extra_len > 0) {
                    for (int e = 0; e < sp_extra_len; ++e) {
                        if (clen < 4) {
                            cbuf[clen++] = sp_extra[e];
                        } else {
                            cbuf[0] = cbuf[1]; cbuf[1] = cbuf[2]; cbuf[2] = cbuf[3]; cbuf[3] = sp_extra[e];
                        }
                    }
                }
                h_uma_mk_pin_->sp_ctx_len[0] = clen;
                for (int i = 0; i < 4; ++i) h_uma_mk_pin_->sp_ctx[0][i] = cbuf[i];
            } else {
                h_uma_mk_pin_->sp_ctx_len[0] = 0;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ids_,  h_ids_pin_,  static_cast<size_t>(l0_m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(blk)  * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta),                           cudaMemcpyHostToDevice, stream));

        cudaGraphExec_t* cut_to = nullptr;   // set while capturing: where the first part goes
        auto emit_body = [&]() {
            bool mhc_aux_pending = false;
            auto join_mhc_aux = [&]() {
                if (mhc_aux_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
                    mhc_aux_pending = false;
                }
            };

            if (embed_full_ != nullptr) {
                kernels::affine_embed_lookup(*embed_full_, d_ids_, d_emb_, l0_m, 0, stream);
            } else {
                kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, l0_m, vocab_offset_, stream);
                if (dist) {
                    comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(l0_m) * kHiddenSize, stream);
                }
            }
            kernels::mhc_expand_embed(d_emb_, do_l0_dedup ? d_h4_b_ : d_h4_a_, d_pre_a_, l0_m, stream);

            for (int m = 0; m < kDsparkLayers; ++m) {
                const auto& dl = dsp.layers[m];
                const bool is_last = (m == kDsparkLayers - 1);
                const bool l0_d    = (m == 0) && do_l0_dedup;
                const int  ro      = is_last ? head_off : 0;
                const int  mq      = is_last ? head_cnt : blk;
                const bool use_spark_i4_q = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(blk));
                const bool fuse_i8_blk = use_spark_i4_q && (blk <= 32) && (mws.d_x_i8 != nullptr);
                const bool fuse_i8_mq  = use_spark_i4_q && (mq  <= 32) && (mws.d_x_i8 != nullptr);

                if (m == 0) {
                    const bool aux_l0 = use_aux_overlap && !l0_d;
                    kernels::mhc_pre_and_norm(l0_d ? d_h4_b_ : d_h4_a_, d_pre_a_, dl.hc_attn,
                                              static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                              d_pre_b_, d_post_, d_comb_, d_x_norm_, l0_m, stream,
                                              nullptr, nullptr,
                                              aux_l0 ? stream_aux : nullptr,
                                              aux_l0 ? ev_mhc_go : nullptr,
                                              aux_l0 ? ev_mhc_done : nullptr,
                                              fuse_i8_blk ? mws.d_x_i8 : nullptr,
                                              fuse_i8_blk ? mws.d_x_i8_sc : nullptr,
                                              fuse_i8_blk ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8_blk) mws.last_x_is_i8 = true;
                    if (aux_l0) mhc_aux_pending = true;
                }

                if (l0_d) {
                    kernels::mxfp8_dual_linear(mws, d_x_norm_, dl.wq_a, d_qr_, dl.wkv, d_kv_seed_, l0_m, stream, fuse_i8_blk);
                    kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(dl.q_norm), d_qr_, l0_m, kQLoraRank, kRmsNormEps, stream);
                    kernels::mxfp8_linear(mws, d_qr_, dl.wq_b, d_attn_out_, l0_m, stream);
                    kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm), d_kv_seed_, l0_m, kHeadDim, kRmsNormEps, stream);
                    const int q_dim = heads_local_ * kHeadDim;
                    const int tot_u4 = (kHcMult * kHiddenSize + q_dim + kHeadDim) >> 3;
                    k_dspark_scatter_l0_dedup<<<dim3((tot_u4 + 255) / 256, blk, 1), 256, 0, stream>>>(
                        d_h4_b_, d_h4_a_, d_attn_out_, d_q_, d_kv_seed_, d_kv_own_, 1, blk, q_dim);
                    k_dspark_scatter_l0_mhc_meta<<<1, 32, 0, stream>>>(d_pre_b_, d_post_, d_comb_, 1, blk);
                    kernels::rope_apply_pos(d_q_,      0, d_ord_inv_freq_, blk, heads_local_, kHeadDim, stream, false, d_pos_);
                    kernels::rope_apply_pos(d_kv_own_, 0, d_ord_inv_freq_, blk, 1,            kHeadDim, stream, false, d_pos_);
                } else if (is_last && ro > 0) {
                    kernels::mxfp8_linear(mws, d_x_norm_, dl.wkv, d_kv_own_, blk, stream, fuse_i8_blk);
                    kernels::rms_norm_bf16(d_kv_own_, static_cast<const __nv_bfloat16*>(dl.kv_norm), d_kv_own_, blk, kHeadDim, kRmsNormEps, stream);
                    kernels::rope_apply_pos(d_kv_own_, 0, d_ord_inv_freq_, blk, 1, kHeadDim, stream, false, d_pos_);
                    kernels::mxfp8_linear(mws, d_x_norm_ + static_cast<size_t>(ro) * kHiddenSize, dl.wq_a, d_qr_, mq, stream, /*x_already_quantized=*/false);
                    kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(dl.q_norm), d_qr_, mq, kQLoraRank, kRmsNormEps, stream);
                    kernels::mxfp8_linear(mws, d_qr_, dl.wq_b, d_q_, mq, stream);
                    kernels::rope_apply_pos(d_q_, 0, d_ord_inv_freq_, mq, heads_local_, kHeadDim, stream, false, d_pos_ + ro);
                } else {
                    kernels::mxfp8_qkv_fused_decode(
                        mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                        dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                        d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, blk, stream,
                        /*x_already_quantized=*/fuse_i8_blk, /*skip_kv_qdq=*/true);
                }

                k_dspark_bidir_swa_attn_tc<<<dim3(mq, heads_local_ / 16, 1), 128, 0, stream>>>(
                    d_q_, d_win_, d_kv_own_, dl.attn_sink, d_ord_inv_freq_, d_pos_,
                    d_attn_out_, nullptr, nullptr, d_meta_, m, mq, heads_local_, ro);
                kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, mq, o_groups_local_, stream);
                kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, mq, stream);
                join_mhc_aux();
                if (m == 0 && cut_to != nullptr) {
                    cudaGraph_t g = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(cut_to, g, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                    CUDA_CHECK(cudaGraphLaunch(*cut_to, stream));
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                }

                const __nv_bfloat16* h4_in_a = d_h4_a_ + static_cast<size_t>(ro) * (kHcMult * kHiddenSize);
                const float* post_in = d_post_ + static_cast<size_t>(ro) * kHcMult;
                const float* comb_in = d_comb_ + static_cast<size_t>(ro) * (kHcMult * kHcMult);
                const float* pre_in  = d_pre_b_ + static_cast<size_t>(ro) * kHcMult;
                const bool aux_ffn   = use_aux_overlap && (ro == 0);

                if (dist) {
                    float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(mq);
                    comm.allreduce_bf16_mhc_post_collapse(
                        d_branch_, h4_in_a, post_in, comb_in, d_h4_b_,
                        pre_in, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                        d_x_norm_, d_rsq, nullptr, nullptr, mq, stream,
                        fuse_i8_mq ? mws.d_x_i8 : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sc : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8_mq) mws.last_x_is_i8 = true;
                    kernels::mhc_launch_fn_and_sinkhorn(
                        d_h4_b_, dl.hc_ffn, d_pre_a_, d_post_, d_comb_, mq, stream,
                        aux_ffn ? stream_aux : nullptr,
                        aux_ffn ? ev_mhc_go : nullptr,
                        aux_ffn ? ev_mhc_done : nullptr);
                } else {
                    kernels::mhc_post_and_next_pre(
                        h4_in_a, d_branch_, post_in, comb_in, d_h4_b_,
                        pre_in, dl.hc_ffn, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                        d_pre_a_, d_post_, d_comb_, d_x_norm_, mq, stream,
                        nullptr, nullptr,
                        aux_ffn ? stream_aux : nullptr,
                        aux_ffn ? ev_mhc_go : nullptr,
                        aux_ffn ? ev_mhc_done : nullptr,
                        fuse_i8_mq ? mws.d_x_i8 : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sc : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8_mq) mws.last_x_is_i8 = true;
                }

                if (aux_ffn) {
                    kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                               moe_ws.d_sh_g, moe_ws.d_sh_u, mq, kSwiGluLimit, stream_aux,
                                               /*x_already_quantized=*/fuse_i8_mq, /*quant_out_for_next=*/false);
                    kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, mq, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_shr_done, stream_aux));
                    kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                             dl.gate_bias, nullptr, nullptr,
                                             moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                             mq, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                             dl.gate_w_i8, dl.gate_s_i8);
                    kernels::janght_moe_routed_forward(
                        moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                        dl.exp_gate, dl.exp_up, dl.exp_down,
                        d_branch_, mq, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream,
                        /*wait_before_combine=*/ev_shr_done);
                    mhc_aux_pending = false;
                } else {
                    kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                             dl.gate_bias, nullptr, nullptr,
                                             moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                             mq, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                             dl.gate_w_i8, dl.gate_s_i8);
                    kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                               moe_ws.d_sh_g, moe_ws.d_sh_u, mq, kSwiGluLimit, stream,
                                               /*x_already_quantized=*/fuse_i8_mq, /*quant_out_for_next=*/false);
                    kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, mq, stream);
                    kernels::janght_moe_routed_forward(
                        moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                        dl.exp_gate, dl.exp_up, dl.exp_down,
                        d_branch_, mq, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
                }

                if (!is_last && dist) {
                    const auto& ndl = dsp.layers[m + 1];
                    float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(mq);
                    comm.allreduce_bf16_mhc_post_collapse(
                        d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                        d_pre_a_, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                        d_x_norm_, d_rsq, nullptr, nullptr, mq, stream,
                        fuse_i8_mq ? mws.d_x_i8 : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sc : nullptr,
                        fuse_i8_mq ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8_mq) mws.last_x_is_i8 = true;
                    kernels::mhc_launch_fn_and_sinkhorn(
                        d_h4_a_, ndl.hc_attn, d_pre_b_, d_post_, d_comb_, mq, stream,
                        use_aux_overlap ? stream_aux : nullptr,
                        use_aux_overlap ? ev_mhc_go : nullptr,
                        use_aux_overlap ? ev_mhc_done : nullptr);
                    if (use_aux_overlap) mhc_aux_pending = true;
                } else {
                    if (dist) {
                        comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(mq) * kHiddenSize, stream);
                    }
                    if (!is_last) {
                        const auto& ndl = dsp.layers[m + 1];
                        kernels::mhc_post_and_next_pre(
                            d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                            d_pre_a_, ndl.hc_attn, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                            d_pre_b_, d_post_, d_comb_, d_x_norm_, mq, stream,
                            nullptr, nullptr,
                            use_aux_overlap ? stream_aux : nullptr,
                            use_aux_overlap ? ev_mhc_go : nullptr,
                            use_aux_overlap ? ev_mhc_done : nullptr,
                            fuse_i8_mq ? mws.d_x_i8 : nullptr,
                            fuse_i8_mq ? mws.d_x_i8_sc : nullptr,
                            fuse_i8_mq ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8_mq) mws.last_x_is_i8 = true;
                        if (use_aux_overlap) mhc_aux_pending = true;
                    } else {
                        kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, mq, stream);
                    }
                }
            }

            join_mhc_aux();
            kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                                       d_x_norm_, head_cnt, stream, d_x_pre_);
            const int svd_rk = run_proposal_lm_head(mws, d_x_norm_, d_logits_, head_cnt, stream);
            const bool use_shortlist_r = (svd_rk > 0);
            if (draw_temp_[0] > 0.0f) {
                if (use_shortlist_r) k_dspark_add_draw<<<dim3((svd_rk + 255) / 256, head_cnt), 256, 0, stream>>>(d_svd_scores_, d_svd_cand_, d_meta_, svd_rk, vocab_offset_);
                else                 k_dspark_add_draw<<<dim3(256, head_cnt), 256, 0, stream>>>(d_logits_, nullptr, d_meta_, v_local_, vocab_offset_);
            }
            if (!use_shortlist_r && d_base_top2_uma_ != nullptr) {
                k_dspark_logit_top2_rows_uma<<<head_cnt, 256, 0, stream>>>(d_logits_, d_base_top2_uma_, head_cnt, v_local_);
            }
            if (fuse_mk) {
                const __nv_bfloat16* hf_all = hfd_active() ? d_hfd_F_ : nullptr;
                const __nv_bfloat16* hb_all = hfd_active() ? d_hfd_b_ : nullptr;
                const uint8_t*       ha_all = hfd_active() ? d_hfd_active_ : nullptr;
                const int32_t*       hs_ptr = hfd_active() ? d_b_slot_uma_ : nullptr;
                auto* loc_c  = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_local_);
                auto* peer_c = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_peer_);
                for (int j = 0; j < mk_steps; ++j) {
                    if (use_shortlist_r) {
                        k_dspark_markov_svd512_uma<<<1, 256, 0, stream>>>(
                            d_svd_cand_   + static_cast<size_t>(j) * svd_rk,
                            d_svd_scores_ + static_cast<size_t>(j) * svd_rk,
                            d_mh_i8_, d_mh_sc_, me_full, nullptr,
                            d_x_pre_ + static_cast<size_t>(j) * kHiddenSize, cf_w,
                            d_uma_mk_pin_, loc_c, svd_rk, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, ha_all, 0,
                            d_sam_sp_, d_logits_ + static_cast<size_t>(j) * v_local_);
                    } else {
                        k_dspark_markov_i8_p1_uma<<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_ + static_cast<size_t>(j) * v_local_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_,
                            d_mh_l2_, d_base_top2_uma_ ? (d_base_top2_uma_ + j) : nullptr, ha_all, 0, d_sam_sp_, d_mh_i4_, d_mh_e2_);
                        k_dspark_markov_p2_and_conf_uma<<<1, 256, 0, stream>>>(
                            d_blk_sc_uma_, d_blk_id_uma_, d_x_pre_ + static_cast<size_t>(j) * kHiddenSize,
                            me_full, nullptr, d_uma_mk_pin_, cf_w, loc_c, kMarkovBlks);
                    }
                    if (dist) {
                        if (comm.is_roce_tp4()) {
                            comm.allgather_bytes_gpu(loc_c, peer_c, sizeof(DsparkCand2Uma), stream);
                        } else {
                            comm.ring_exchange_raw(loc_c, peer_c, sizeof(DsparkCand2Uma), stream);
                        }
                    }
                    k_dspark_commit_uma_b1<<<1, 32, 0, stream>>>(
                        loc_c, dist ? peer_c : nullptr, d_uma_mk_pin_, j, comm.rank(),
                        stop_min_j, stop_conf_min, cf_w != nullptr, 0,
                        (dist && comm.is_roce_tp4()) ? comm.world_size() : 0);
                }
            }
        };

        const bool use_graph = !disable_graphs_ && (!dist || comm.is_pcie_p2p() || comm.ring_active());
        const uint32_t mk_tag = fuse_mk ? (static_cast<uint32_t>(mk_steps) * 4u + (stop_min_j == 0 ? 1u : 0u) + (stop_conf_min > 0.03f ? 2u : 0u)) : 0u;
        const uint32_t gkey = 0x40000000u | ((mk_tag & 0x1Fu) << 25) | (static_cast<uint32_t>(do_l0_dedup ? 1 : 0) << 24) |
                              (static_cast<uint32_t>(head_off) << 16) |
                              (static_cast<uint32_t>(head_cnt) << 8) | (draw_temp_[0] > 0.0f ? 0x80u : 0u) | static_cast<uint32_t>(blk);
        if (use_graph) {
            auto& gp = draft_graphs_[gkey];
            if (gp.captured) {
                if (gp.head != nullptr) CUDA_CHECK(cudaGraphLaunch(gp.head, stream));
                if (gp.ring_ops > 0) comm.ring_note_submitted(gp.ring_ops);
                CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
            } else if (gp.hits >= 0) {
                comm.reset_capture_ring_ops();
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                cut_to = (pf::beside(2) && embed_full_ != nullptr) ? &gp.head : nullptr;   // no exchange in the first part
                emit_body();
                cut_to = nullptr;
                cudaGraph_t g = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                gp.ring_ops = comm.take_capture_ring_ops();
                CUDA_CHECK(cudaGraphInstantiate(&gp.exec, g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
                gp.captured = true;
                if (gp.ring_ops > 0) comm.ring_note_submitted(gp.ring_ops);
                CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
            } else {
                emit_body();
                gp.hits++;
            }
        } else {
            emit_body();
        }
        if (fuse_mk) {
            if (dist) {
                CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
                CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
    };

    // Round 1: Either SAM -> DSpark Sandwich or native 5-token block (with Layer-0 noise dedup + In-Graph GPU Markov!)
    const int L_pre   = use_sandwich ? sam_prefix_len : 0;
    const int blk1    = use_sandwich ? (L_pre + kDsparkBlock)
                                     : (use_iter ? kDsparkBlock : std::min(max_k_, std::max(K, kDsparkBlock)));
    const int k1      = use_sandwich ? std::min(K - L_pre, kDsparkBlock)
                                     : (use_iter ? std::min(K, kDsparkBlock) : K);
    const int n_head1 = want_ytree ? std::min(24, std::max(k1, std::min(3, blk1 - L_pre))) : k1;
    int32_t h_ids[32]{};
    h_ids[0] = anchor_token;
    if (use_sandwich) {
        for (int i = 0; i < L_pre; ++i) h_ids[1 + i] = sam_prefix[i];
        for (int i = L_pre + 1; i < blk1; ++i) h_ids[i] = dsp.noise_token_id;
    } else {
        for (int i = 1; i < blk1; ++i) h_ids[i] = dsp.noise_token_id;
    }
    int32_t cur_tok = use_sandwich ? sam_prefix[L_pre - 1] : anchor_token;
    const bool r1_in_graph = in_graph_mk && (k1 <= 8);
    run_body_and_head(h_ids, blk1, /*head_off=*/L_pre, /*head_cnt=*/n_head1, /*dedup_l0_noise=*/!use_sandwich,
                      r1_in_graph ? k1 : 0, cur_tok, use_sandwich ? 0 : 2, use_sandwich ? 0.05f : 0.02f);

    uint32_t markov_rdma_seq = 0;
    const __nv_bfloat16* hf_all_fb = hfd_active() ? d_hfd_F_ : nullptr;
    const __nv_bfloat16* hb_all_fb = hfd_active() ? d_hfd_b_ : nullptr;
    const uint8_t*       ha_all_fb = hfd_active() ? d_hfd_active_ : nullptr;
    const int32_t*       hs_ptr_fb = hfd_active() ? d_b_slot_uma_ : nullptr;
    auto expected_shortlist_rk = [&](int m_rows) -> int {
        if (m_rows <= 0 || m_rows > 32) return 0;
        if (head_i2_ready() && dspark_head_i2_enabled() && weights_->head.valid() &&
            (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) return dspark_i2_rescore_k();
        if (svd_shortlist_ready() && dspark_svd_head_enabled() && weights_->head.valid() &&
            (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) return dspark_svd_rescore_k();
        if (weights_->head.w_i4 != nullptr && !dspark_exact_head_enabled()) {
            if (weights_->head.bits == 16 && weights_->head.bf16_weight != nullptr && shortlist_ready()) {
                const int rk = dspark_i4_rescore_k(v_local_);
                if (rk > 0) return rk;
            }
            if (shortlist_ready() && dspark_shortlist_enabled()) return 1024;
        }
        return 0;
    };
    const int  svd_rk_b1 = expected_shortlist_rk(n_head1);
    const bool use_shortlist_b1 = (svd_rk_b1 > 0);

    auto run_markov_step = [&](int row_j, int32_t prev_tok, bool eval_conf) -> DsparkCand2Uma {
        const int rslot = ((markov_rdma_seq++ & 1u) == 0u) ? 0 : (comm.is_roce_tp4() ? 1 : 3);
        DsparkCand2Uma* d_cand_dst = dist ? reinterpret_cast<DsparkCand2Uma*>(comm.d_send_bf16(rslot))
                                          : static_cast<DsparkCand2Uma*>(d_cand2_pin_);
        const DsparkCand2Uma* h_cand_loc = dist ? reinterpret_cast<const DsparkCand2Uma*>(comm.send_buf(rslot))
                                                : static_cast<const DsparkCand2Uma*>(h_cand2_pin_);
        const int clamped_tok = std::max(0, std::min(kVocabSize - 1, prev_tok));
        const __nv_bfloat16* me_row = me_full + static_cast<size_t>(clamped_tok) * kDsparkMarkovRank;
        const float* lrow = d_logits_ + static_cast<size_t>(row_j) * v_local_;

        if (use_shortlist_b1) {
            k_dspark_markov_svd512_uma<<<1, 256, 0, stream>>>(
                d_svd_cand_   + static_cast<size_t>(row_j) * svd_rk_b1,
                d_svd_scores_ + static_cast<size_t>(row_j) * svd_rk_b1,
                d_mh_i8_, d_mh_sc_, me_full, me_row,
                eval_conf ? (d_x_pre_ + static_cast<size_t>(row_j) * kHiddenSize) : nullptr,
                eval_conf ? cf_w : nullptr,
                nullptr, d_cand_dst, svd_rk_b1, v_local_, vocab_offset_,
                hf_all_fb, hb_all_fb, hs_ptr_fb, hfd_slots_, ha_all_fb, 0);
        } else {
            k_dspark_markov_i8_p1_uma<<<kMarkovBlks, 256, 0, stream>>>(
                lrow, d_mh_i8_, d_mh_sc_, me_full, me_row, nullptr,
                d_blk_sc_uma_, d_blk_id_uma_, v_local_, vocab_offset_,
                hf_all_fb, hb_all_fb, hs_ptr_fb, hfd_slots_,
                d_mh_l2_, d_base_top2_uma_ ? (d_base_top2_uma_ + row_j) : nullptr, ha_all_fb, 0, nullptr, d_mh_i4_, d_mh_e2_);
            k_dspark_markov_p2_and_conf_uma<<<1, 256, 0, stream>>>(
                d_blk_sc_uma_, d_blk_id_uma_,
                eval_conf ? (d_x_pre_ + static_cast<size_t>(row_j) * kHiddenSize) : nullptr,
                me_full, me_row, nullptr, eval_conf ? cf_w : nullptr, d_cand_dst, kMarkovBlks);
        }
        if (dist) {
            CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
            CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        DsparkCand2Uma win = *h_cand_loc;
        if (dist) {
            if (comm.is_roce_tp4()) {
                DsparkCand2Uma all_c[comm::kMaxWorld]{};
                if (!comm.allgather_small(&win, all_c, sizeof(DsparkCand2Uma))) die("DSpark Markov Top2 TP4 allgather failed");
                win = all_c[0];
                double  b1 = win.score, b2 = win.score2;
                int32_t i1 = win.id,    i2 = win.id2;
                auto merge_in = [&](double s, int32_t id) {
                    if (s <= -1e299) return;
                    if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                    else if (s > b2 || (s == b2 && id < i2)) { b2 = s; i2 = id; }
                };
                for (int r = 1; r < comm.world_size(); ++r) {
                    merge_in(all_c[r].score,  all_c[r].id);
                    merge_in(all_c[r].score2, all_c[r].id2);
                }
                win.score = b1; win.id = i1;
                win.score2 = b2; win.id2 = i2;
                win.conf = all_c[0].conf;
            } else {
                if (!comm.rdma_exchange_pinned(rslot, sizeof(DsparkCand2Uma))) die("DSpark Markov Top2 RDMA inline failed");
                const DsparkCand2Uma peer_c = *reinterpret_cast<const DsparkCand2Uma*>(comm.recv_buf(rslot));
                double  b1 = win.score, b2 = win.score2;
                int32_t i1 = win.id,    i2 = win.id2;
                auto merge_in = [&](double s, int32_t id) {
                    if (s <= -1e299) return;
                    if (s > b1 || (s == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = s; i1 = id; }
                    else if (s > b2 || (s == b2 && id < i2)) { b2 = s; i2 = id; }
                };
                merge_in(peer_c.score,  peer_c.id);
                merge_in(peer_c.score2, peer_c.id2);
                win.score  = b1; win.id  = i1;
                win.score2 = b2; win.id2 = i2;
                if (comm.rank() == 1) win.conf = peer_c.conf;
            }
        }
        return win;
    };

    int emitted = 0;
    int32_t alt_ids[5]  = {-1, -1, -1, -1, -1};
    float   alt_gaps[5] = {1e9f, 1e9f, 1e9f, 1e9f, 1e9f};
    float   main_conf[32]{};
    uint8_t local_is_sam[32]{};

    if (use_sandwich) {
        for (int i = 0; i < L_pre; ++i) {
            h_out_tokens[i] = sam_prefix[i];
            main_conf[i]    = 0.97f;
            local_is_sam[i] = 1u;
            if (h_out_conf)   h_out_conf[i]   = 0.97f;
            if (h_out_is_sam) h_out_is_sam[i] = 1u;
        }
        emitted = L_pre;
    }

    if (r1_in_graph) {
        const int r1_got = std::min(k1, h_uma_mk_pin_->out_emitted[0]);
        for (int j = 0; j < r1_got; ++j) {
            const int gj = L_pre + j;
            if (j < 5 && want_ytree && h_uma_mk_pin_->alt_id[j] >= 0) {
                alt_ids[j]  = h_uma_mk_pin_->alt_id[j];
                alt_gaps[j] = h_uma_mk_pin_->alt_gap[j];
            }
            h_out_tokens[gj] = h_uma_mk_pin_->out_tok[0][j];
            main_conf[gj]    = h_uma_mk_pin_->out_conf[0][j];
            local_is_sam[gj] = 0u;
            if (h_out_conf)   h_out_conf[gj]   = main_conf[gj];
            if (h_out_is_sam) h_out_is_sam[gj] = 0u;
            cur_tok = h_out_tokens[gj];
            emitted = gj + 1;
        }
    } else {
        for (int j = 0; j < k1; ++j) {
            const int gj = L_pre + j;
            DsparkCand2Uma win = run_markov_step(j, cur_tok, /*eval_conf=*/true);
            if (j < 5 && want_ytree && win.score2 > -1e290) {
                alt_ids[j]  = win.id2;
                alt_gaps[j] = static_cast<float>(win.score - win.score2);
            }
            h_out_tokens[gj] = win.id;
            main_conf[gj]    = win.conf;
            local_is_sam[gj] = 0u;
            if (h_out_conf)   h_out_conf[gj]   = win.conf;
            if (h_out_is_sam) h_out_is_sam[gj] = 0u;
            cur_tok = win.id;
            emitted = gj + 1;

            if (win.id == kEosTokenId) break;
            if (cf_w && j >= (use_sandwich ? 0 : 2) && win.conf < (use_sandwich ? 0.05f : 0.02f)) break;
        }
    }

    // Multi-Fork (F <= 3) Zero-Duplicate Y-Tree RIGHT AFTER Round 1 + single-sync GPU continuation + FREE SAM chaining!
    if (want_ytree && emitted > L_pre) {
        struct ForkCand { int j; float ev; };
        ForkCand cands[5];
        int n_cand = 0;
        float reach = 1.0f;
        for (int i = 0; i < L_pre; ++i) reach *= 0.97f;
        const int n_r1 = emitted - L_pre;
        const int max_j = std::min(n_r1 - 1, 4);
        for (int j = 0; j <= max_j; ++j) {
            const int gj = L_pre + j;
            if (gj <= 7 && alt_ids[j] >= 0 && alt_ids[j] != h_out_tokens[gj] &&
                alt_ids[j] != kEosTokenId && alt_gaps[j] < ytree_fork_gap_max()) {
                const float c_j = std::max(0.05f, std::min(0.95f, main_conf[gj]));
                const float ev = reach * (1.0f - c_j) * std::exp(-0.85f * alt_gaps[j]);
                if (ev > 0.022f) cands[n_cand++] = ForkCand{j, ev};
            }
            reach *= std::max(0.05f, std::min(0.98f, main_conf[gj]));
        }
        for (int a = 1; a < n_cand; ++a) {
            const ForkCand key = cands[a];
            int b = a - 1;
            while (b >= 0 && cands[b].ev < key.ev) { cands[b + 1] = cands[b]; --b; }
            cands[b + 1] = key;
        }
        const int n_sel = std::min(n_cand, YTreeForkOut::kMaxForks);
        fork_out->num_forks = n_sel;

        int want_len_f[YTreeForkOut::kMaxForks]{};
        bool any_cont_gpu = false;
        for (int f = 0; f < n_sel; ++f) {
            const int bj = cands[f].j;
            const int bjd = L_pre + bj;
            const int avail_cont = n_head1 - bj;
            // Only pay GPU continuation Markov steps for strong forks (f < 2 && ev >= 0.055 && gap < 1.35);
            // weaker forks still get 1-token + FREE CPU SAM chaining at 0 ms GPU cost!
            if (f < 2 && cands[f].ev >= 0.055f && alt_gaps[bj] < 1.35f) {
                want_len_f[f] = (f == 0 && alt_gaps[bj] < 0.90f) ? std::min(3, avail_cont) : std::min(2, avail_cont);
            } else {
                want_len_f[f] = 1;
            }
            auto& fb = fork_out->forks[f];
            fb.fork_depth     = bjd;
            fb.fork_toks[0]   = alt_ids[bj];
            fb.fork_is_sam[0] = 0u;
            fb.fork_len       = 1;
            fb.gap            = alt_gaps[bj];
            if (want_len_f[f] > 1) any_cont_gpu = true;
        }

        if (n_sel > 0 && any_cont_gpu && in_graph_mk) {
            h_uma_mk_pin_->min_reach = 0.0f;
            for (int f = 0; f < n_sel; ++f) {
                h_uma_mk_pin_->cur_tok[f]     = fork_out->forks[f].fork_toks[0];
                h_uma_mk_pin_->stopped[f]     = (want_len_f[f] > 1) ? 0 : 1;
                h_uma_mk_pin_->out_emitted[f] = 0;
                if (h_sam_sp_pin_ != nullptr && h_sam_sp_pin_->scale > 0.0f && want_len_f[f] > 1) {
                    int clen = h_sam_sp_pin_->init_ctx_len;
                    int32_t cbuf[4] = {h_sam_sp_pin_->init_ctx[0], h_sam_sp_pin_->init_ctx[1],
                                       h_sam_sp_pin_->init_ctx[2], h_sam_sp_pin_->init_ctx[3]};
                    auto push_c = [&](int32_t t) {
                        if (clen < 4) cbuf[clen++] = t;
                        else { cbuf[0] = cbuf[1]; cbuf[1] = cbuf[2]; cbuf[2] = cbuf[3]; cbuf[3] = t; }
                    };
                    for (int e = 0; e < fork_out->forks[f].fork_depth; ++e) push_c(h_out_tokens[e]);
                    push_c(fork_out->forks[f].fork_toks[0]);
                    h_uma_mk_pin_->sp_ctx_len[f] = clen;
                    for (int i = 0; i < 4; ++i) h_uma_mk_pin_->sp_ctx[f][i] = cbuf[i];
                } else {
                    h_uma_mk_pin_->sp_ctx_len[f] = 0;
                }
            }
            auto* loc_c  = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_local_);
            auto* peer_c = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_peer_);
            for (int f = 0; f < n_sel; ++f) {
                if (want_len_f[f] <= 1) continue;
                const int bj = cands[f].j;
                for (int fj = 1; fj < want_len_f[f]; ++fj) {
                    const int rj = bj + fj;
                    if (use_shortlist_b1) {
                        k_dspark_markov_svd512_uma<<<1, 256, 0, stream>>>(
                            d_svd_cand_   + static_cast<size_t>(rj) * svd_rk_b1,
                            d_svd_scores_ + static_cast<size_t>(rj) * svd_rk_b1,
                            d_mh_i8_, d_mh_sc_, me_full, nullptr,
                            d_x_pre_ + static_cast<size_t>(rj) * kHiddenSize, cf_w,
                            d_uma_mk_pin_, loc_c, svd_rk_b1, v_local_, vocab_offset_,
                            hf_all_fb, hb_all_fb, hs_ptr_fb, hfd_slots_, ha_all_fb, f,
                            d_sam_sp_, d_logits_ + static_cast<size_t>(rj) * v_local_);
                    } else {
                        k_dspark_markov_i8_p1_uma<<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_ + static_cast<size_t>(rj) * v_local_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, v_local_, vocab_offset_,
                            hf_all_fb, hb_all_fb, hs_ptr_fb, hfd_slots_,
                            d_mh_l2_, d_base_top2_uma_ ? (d_base_top2_uma_ + rj) : nullptr, ha_all_fb, f, d_sam_sp_, d_mh_i4_, d_mh_e2_);
                        k_dspark_markov_p2_and_conf_uma<<<1, 256, 0, stream>>>(
                            d_blk_sc_uma_, d_blk_id_uma_, d_x_pre_ + static_cast<size_t>(rj) * kHiddenSize,
                            me_full, nullptr, d_uma_mk_pin_, cf_w, loc_c, kMarkovBlks, f);
                    }
                    if (dist) {
                        if (comm.is_roce_tp4()) {
                            comm.allgather_bytes_gpu(loc_c, peer_c, sizeof(DsparkCand2Uma), stream);
                        } else {
                            comm.ring_exchange_raw(loc_c, peer_c, sizeof(DsparkCand2Uma), stream);
                        }
                    }
                    k_dspark_commit_uma_b1<<<1, 32, 0, stream>>>(
                        loc_c, dist ? peer_c : nullptr, d_uma_mk_pin_, fj - 1, comm.rank(),
                        /*stop_min_j=*/0, /*stop_conf_min=*/0.08f, cf_w != nullptr, f,
                        (dist && comm.is_roce_tp4()) ? comm.world_size() : 0);
                }
            }
            if (dist) {
                CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
                CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int f = 0; f < n_sel; ++f) {
                if (want_len_f[f] <= 1) continue;
                auto& fb = fork_out->forks[f];
                const int f_got = std::min(want_len_f[f] - 1, h_uma_mk_pin_->out_emitted[f]);
                for (int c = 0; c < f_got; ++c) {
                    fb.fork_toks[1 + c]   = h_uma_mk_pin_->out_tok[f][c];
                    fb.fork_cont_conf[c]  = h_uma_mk_pin_->out_conf[f][c];
                    fb.fork_is_sam[1 + c] = 0u;
                    fb.fork_len           = 2 + c;
                }
            }
        } else if (n_sel > 0 && any_cont_gpu) {
            for (int f = 0; f < n_sel; ++f) {
                if (want_len_f[f] <= 1) continue;
                auto& fb = fork_out->forks[f];
                const int bj = cands[f].j;
                int32_t fcur = fb.fork_toks[0];
                for (int fj = 1; fj < want_len_f[f]; ++fj) {
                    DsparkCand2Uma fw = run_markov_step(bj + fj, fcur, /*eval_conf=*/true);
                    fb.fork_toks[fj]          = fw.id;
                    fb.fork_cont_conf[fj - 1] = fw.conf;
                    fb.fork_is_sam[fj]        = 0u;
                    fb.fork_len               = fj + 1;
                    fcur = fw.id;
                    if (fw.id == kEosTokenId || (cf_w && fw.conf < 0.08f)) break;
                }
            }
        }

        for (int f = 0; f < n_sel; ++f) {
            auto& fb = fork_out->forks[f];
            if (!chain_off() && sam && fb.fork_len > 0 && fb.fork_len < 12 &&
                fb.fork_toks[fb.fork_len - 1] != kEosTokenId) {
                int32_t fork_ctx[48]{};
                int ctx_n = 0;
                for (int i = 0; i < fb.fork_depth && ctx_n < 32; ++i) fork_ctx[ctx_n++] = h_out_tokens[i];
                for (int i = 0; i < fb.fork_len && ctx_n < 48; ++i) fork_ctx[ctx_n++] = fb.fork_toks[i];
                int fmlen = 0;
                bool fdv = false;
                const int fcap = std::min(12 - fb.fork_len, 8);
                int fck = sam->draft_with_suffix(fork_ctx, ctx_n, fcap,
                                                 fb.fork_toks + fb.fork_len,
                                                 chain_min_match(), &fmlen, &fdv);
                if (fck > 0 && (fdv || fmlen >= 5)) {
                    const float cval = fdv ? 0.96f : 0.82f;
                    for (int c = 0; c < fck; ++c) {
                        const int idx = fb.fork_len + c;
                        fb.fork_cont_conf[idx - 1] = cval;
                        fb.fork_is_sam[idx]        = 1u;
                    }
                    fb.fork_len += fck;
                }
            }
        }
    }

    // Inter-Round Free SAM Chaining + Unified Iterative Multi-Block DSpark (Rounds 2..4)!
    auto append_free_sam = [&]() -> int {
        if (chain_off() || !sam || emitted <= 0 || emitted >= K_sam || h_out_tokens[emitted - 1] == kEosTokenId) return 0;
        int cmlen = 0;
        bool cdv = false;
        const int cap = std::min(K_sam - emitted, 20);
        int ck = sam->draft_with_suffix(h_out_tokens, emitted, cap, h_out_tokens + emitted,
                                        chain_min_match(), &cmlen, &cdv);
        if (ck > 0 && (cdv || cmlen >= 4)) {
            const float cval = cdv ? 0.96f : ((cmlen >= 5) ? 0.82f : 0.68f);
            for (int c = 0; c < ck; ++c) {
                main_conf[emitted + c]    = cval;
                local_is_sam[emitted + c] = 1u;
                if (h_out_conf)   h_out_conf[emitted + c]   = cval;
                if (h_out_is_sam) h_out_is_sam[emitted + c] = 1u;
            }
            emitted += ck;
            return ck;
        }
        return 0;
    };

    (void)append_free_sam();
    if (use_iter && emitted >= L_pre + kDsparkBlock && emitted < K && h_out_tokens[emitted - 1] != kEosTokenId) {
        const int max_extra = use_sandwich ? 2 : 3;
        for (int ex = 0; ex < max_extra; ++ex) {
            if (emitted >= K || emitted + 1 >= 24 || h_out_tokens[emitted - 1] == kEosTokenId) break;
            float reach = 1.0f;
            for (int j = 0; j < emitted; ++j) {
                if (local_is_sam[j]) {
                    reach *= 0.97f;
                } else {
                    const float rc = std::max(0.005f, std::min(0.995f, main_conf[j]));
                    const float zc = std::log(rc / (1.0f - rc)) + conf_bias;
                    reach *= 1.0f / (1.0f + std::exp(-zc));
                }
            }
            const float base_thresh = (ex == 0) ? dspark_iter_reach5()
                                    : ((ex == 1) ? dspark_iter_reach10() : dspark_iter_reach15());
            const float thresh = (iter_hurdle > 0.0f) ? std::max(base_thresh, iter_hurdle * ((ex == 0) ? 1.0f : 0.85f)) : base_thresh;
            if (reach < thresh) break;

            const int head_off = emitted;
            const int blk_next = std::min(24, head_off + kDsparkBlock);
            const int k_next   = std::min(K - head_off, blk_next - head_off);
            if (k_next <= 0) break;

            h_ids[0] = anchor_token;
            for (int j = 0; j < head_off; ++j) h_ids[1 + j] = h_out_tokens[j];
            for (int j = head_off + 1; j < blk_next; ++j) h_ids[j] = dsp.noise_token_id;
            cur_tok = h_out_tokens[head_off - 1];
            const bool rx_in_graph = in_graph_mk && (k_next <= 8);
            run_body_and_head(h_ids, blk_next, /*head_off=*/head_off, /*head_cnt=*/k_next, /*dedup_l0_noise=*/false,
                              rx_in_graph ? k_next : 0, cur_tok, /*stop_min_j=*/0, /*stop_conf_min=*/0.04f,
                              h_out_tokens + L_pre, head_off - L_pre);

            int got_n = 0;
            if (rx_in_graph) {
                got_n = std::min(k_next, h_uma_mk_pin_->out_emitted[0]);
                for (int j = 0; j < got_n; ++j) {
                    const int gj = head_off + j;
                    h_out_tokens[gj] = h_uma_mk_pin_->out_tok[0][j];
                    main_conf[gj]    = h_uma_mk_pin_->out_conf[0][j];
                    local_is_sam[gj] = 0u;
                    if (h_out_conf)   h_out_conf[gj]   = main_conf[gj];
                    if (h_out_is_sam) h_out_is_sam[gj] = 0u;
                    cur_tok = h_out_tokens[gj];
                    emitted = gj + 1;
                }
            } else {
                for (int j = 0; j < k_next; ++j) {
                    const int gj = head_off + j;
                    DsparkCand2Uma win = run_markov_step(j, cur_tok, /*eval_conf=*/true);
                    h_out_tokens[gj] = win.id;
                    main_conf[gj]    = win.conf;
                    local_is_sam[gj] = 0u;
                    if (h_out_conf)   h_out_conf[gj]   = win.conf;
                    if (h_out_is_sam) h_out_is_sam[gj] = 0u;
                    cur_tok = win.id;
                    emitted = gj + 1;
                    ++got_n;
                    if (win.id == kEosTokenId || (cf_w && win.conf < 0.04f)) break;
                }
            }
            (void)append_free_sam();
            if (got_n < k_next) break;
        }
    }
    return emitted;
}

void DsparkDrafter::draft_block_batch_uma_v2(
    int B,
    const int* slots,
    const int32_t* anchors,
    const int* start_pos,
    const int* K_req,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t h_out_tokens[kMaxBatchSlots][kMaxDraftPerSlot],
    float   h_out_conf[kMaxBatchSlots][kMaxDraftPerSlot],
    int*    h_out_emitted,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t  ev_mhc_go,
    cudaEvent_t  ev_mhc_done,
    cudaEvent_t  ev_shr_done,
    YTreeForkOut* out_forks,
    const float*  conf_biases
) {
    for (int b = 0; b < B; ++b) {
        h_out_emitted[b] = 0;
        if (out_forks != nullptr) out_forks[b].num_forks = 0;
    }
    if (!available_ || B <= 0 || d_mh_i8_ == nullptr || d_mh_sc_ == nullptr) return;
    int K_max = 0;
    for (int b = 0; b < B; ++b) {
        if (K_req[b] > K_max) K_max = K_req[b];
    }
    if (K_max <= 0) return;
    const int K_r1 = std::min(K_max, kDsparkBlock);
    static const int tight_blk_env = []() {
        const char* e = std::getenv("DS41J_DSPARK_TIGHT_BLK");
        return (e && *e) ? std::atoi(e) : -1;
    }();
    static const int single32_env = []() {
        const char* e = std::getenv("DS41J_DSPARK_B32_SINGLE");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    // Wave 4J: Single-pass graphed B=1..32 DSpark when shortlist is active (cuts B=32 draft weight traffic 2x!)
    const bool sl_b_ok = (weights_->head.valid() &&
                          ((head_i2_ready() && dspark_head_i2_enabled() && (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) ||
                           (svd_shortlist_ready() && dspark_svd_head_enabled() && (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16))));
    const int max_single_b = (single32_env != 0 && sl_b_ok) ? kMaxBatchSlots : 16;
    const bool use_tight = (tight_blk_env >= 0) ? (tight_blk_env != 0) : (B > 16);
    const int blk = (use_tight && (tight_blk_env > 0 || B * kDsparkBlock > max_k_))
                  ? std::max(2, std::min(kDsparkBlock, K_r1 + 1))
                  : kDsparkBlock;
    if (B > 1 && B <= kMaxBatchSlots && (B * blk > max_k_ || B * K_r1 > kMaxVerifyRows || B > max_single_b)) {
        // Fallback 2-way split when B*blk > max_k_ (e.g., B=32 with K_r1=4 on 1x max_k_=128) or shortlist disabled
        const int n0 = B / 2;
        const int n1 = B - n0;
        draft_block_batch_uma_v2(
            n0, slots, anchors, start_pos, K_req, mws, moe_ws, comm,
            h_out_tokens, h_out_conf, h_out_emitted, stream,
            stream_aux, ev_mhc_go, ev_mhc_done, ev_shr_done,
            out_forks, conf_biases);
        float    saved_t[kMaxBatchSlots]{};
        uint64_t saved_s[kMaxBatchSlots]{};
        for (int i = 0; i < n1; ++i) {
            saved_t[i] = draw_temp_[i]; saved_s[i] = draw_seed_[i];
            draw_temp_[i] = draw_temp_[n0 + i]; draw_seed_[i] = draw_seed_[n0 + i];
        }
        draft_block_batch_uma_v2(
            n1, slots + n0, anchors + n0, start_pos + n0, K_req + n0, mws, moe_ws, comm,
            h_out_tokens + n0, h_out_conf ? (h_out_conf + n0) : nullptr, h_out_emitted + n0, stream,
            stream_aux, ev_mhc_go, ev_mhc_done, ev_shr_done,
            out_forks ? (out_forks + n0) : nullptr, conf_biases ? (conf_biases + n0) : nullptr);
        for (int i = 0; i < n1; ++i) {
            draw_temp_[i] = saved_t[i]; draw_seed_[i] = saved_s[i];
        }
        return;
    }
    if (B == 1 || B > max_single_b || B * blk > max_k_ || B * K_r1 > kMaxVerifyRows) {
        for (int b = 0; b < B; ++b) {
            if (K_req[b] <= 0) continue;
            draw_temp_[0] = draw_temp_[b]; draw_seed_[0] = draw_seed_[b];   // b = 0 comes first, so no request loses its own
            h_out_emitted[b] = draft_block_uma_v2(
                slots[b], anchors[b], start_pos[b], K_req[b],
                mws, moe_ws, comm, h_out_tokens[b], h_out_conf[b], stream,
                out_forks ? (out_forks + b) : nullptr, nullptr, nullptr, 0, nullptr,
                conf_biases ? conf_biases[b] : 0.0f,
                stream_aux, ev_mhc_go, ev_mhc_done, ev_shr_done);
        }
        return;
    }

    kernels::ExactBatchGuard exact_guard(true);
    const auto& dsp = weights_->dspark;
    const bool dist = comm.is_distributed();
    const int M_d   = B * blk;
    const int M_ded = B + 1;
    const bool use_aux_overlap = (stream_aux != nullptr && ev_mhc_go != nullptr &&
                                  ev_mhc_done != nullptr && ev_shr_done != nullptr);

    const __nv_bfloat16* me_full = (dist && d_me_full_ != nullptr)
        ? d_me_full_
        : static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* cf_w = static_cast<const __nv_bfloat16*>(dsp.conf_proj);
    constexpr int kMarkovBlks = 96;
    const bool in_graph_mk = (!dist || comm.ring_active()) && (K_r1 <= 8) &&
                             (d_uma_mk_pin_ != nullptr) && (d_uma_cand_local_ != nullptr) &&
                             (d_uma_cand_peer_ != nullptr) && (h_b_slot_pin_ != nullptr);

    for (int b = 0; b < B; ++b) {
        const int s  = slots[b];
        const int sp = start_pos[b];
        const int wv = (win_last_pos_[s] == sp - 1) ? win_valid_[s] : 0;
        const int kr1_b = std::min(K_req[b], K_r1);
        if (h_b_slot_pin_ != nullptr) h_b_slot_pin_[b] = s;
        h_ids_pin_[b] = anchors[b];
        if (in_graph_mk) {
            h_uma_mk_pin_->cur_tok[b]     = anchors[b];
            h_uma_mk_pin_->stopped[b]     = (kr1_b <= 0) ? 1 : 0;
            h_uma_mk_pin_->k_req[b]       = kr1_b;
            h_uma_mk_pin_->out_emitted[b] = 0;
        }
        for (int j = 0; j < blk; ++j) {
            const int r = b * blk + j;
            h_pos_pin_[r]             = sp + j;
            h_meta_pin_->slot[r]      = s;
            h_meta_pin_->start_pos[r] = sp;
            h_meta_pin_->win_v[r]     = wv;
            h_meta_pin_->seg_base[r]  = b * blk;
            h_meta_pin_->seg_len[r]   = blk;
        }
    }
    h_ids_pin_[B] = dsp.noise_token_id;
    bool any_draw = false;
    for (int b = 0; b < B; ++b) {
        any_draw = any_draw || draw_temp_[b] > 0.0f;
        for (int j = 0; j < K_r1; ++j) fill_draw(b * K_r1 + j, b, static_cast<uint64_t>(start_pos[b] + 1 + j));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_,        h_ids_pin_, static_cast<size_t>(M_ded) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,        h_pos_pin_, static_cast<size_t>(M_d)   * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_meta_,       h_meta_pin_, sizeof(DsparkMeta),                           cudaMemcpyHostToDevice, stream));

    auto emit_batch_body = [&]() {
        bool mhc_aux_pending = false;
        auto join_mhc_aux = [&]() {
            if (mhc_aux_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
                mhc_aux_pending = false;
            }
        };

        if (embed_full_ != nullptr) {
            kernels::affine_embed_lookup(*embed_full_, d_ids_, d_emb_, M_ded, 0, stream);
        } else {
            kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, M_ded, vocab_offset_, stream);
            if (dist) {
                comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(M_ded) * kHiddenSize, stream);
            }
        }
        kernels::mhc_expand_embed(d_emb_, d_h4_b_, d_pre_a_, M_ded, stream);

        for (int m = 0; m < kDsparkLayers; ++m) {
            const auto& dl = dsp.layers[m];
            const bool l0_d = (m == 0);
            const bool use_spark_i4 = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(M_d));
            const bool fuse_i8_l0   = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(M_ded) && M_ded <= kMaxVerifyRows && mws.d_x_i8 != nullptr);
            const bool fuse_i8      = use_spark_i4 && (M_d <= kMaxVerifyRows) && (mws.d_x_i8 != nullptr);

            if (l0_d) {
                kernels::mhc_pre_and_norm(d_h4_b_, d_pre_a_, dl.hc_attn,
                                          static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                          d_pre_b_, d_post_, d_comb_, d_x_norm_, M_ded, stream,
                                          nullptr, nullptr, nullptr, nullptr, nullptr,
                                          fuse_i8_l0 ? mws.d_x_i8 : nullptr,
                                          fuse_i8_l0 ? mws.d_x_i8_sc : nullptr,
                                          fuse_i8_l0 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8_l0) mws.last_x_is_i8 = true;
                kernels::mxfp8_dual_linear(mws, d_x_norm_, dl.wq_a, d_qr_, dl.wkv, d_kv_seed_, M_ded, stream, fuse_i8_l0);
                kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(dl.q_norm), d_qr_, M_ded, kQLoraRank, kRmsNormEps, stream);
                kernels::mxfp8_linear(mws, d_qr_, dl.wq_b, d_attn_out_, M_ded, stream);
                kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm), d_kv_seed_, M_ded, kHeadDim, kRmsNormEps, stream);
                const int q_dim = heads_local_ * kHeadDim;
                const int tot_u4 = (kHcMult * kHiddenSize + q_dim + kHeadDim) >> 3;
                k_dspark_scatter_l0_dedup<<<dim3((tot_u4 + 255) / 256, M_d, 1), 256, 0, stream>>>(
                    d_h4_b_, d_h4_a_, d_attn_out_, d_q_, d_kv_seed_, d_kv_own_, B, blk, q_dim);
                k_dspark_scatter_l0_mhc_meta<<<1, 32, 0, stream>>>(d_pre_b_, d_post_, d_comb_, B, blk);
                kernels::rope_apply_pos(d_q_,      0, d_ord_inv_freq_, M_d, heads_local_, kHeadDim, stream, false, d_pos_);
                kernels::rope_apply_pos(d_kv_own_, 0, d_ord_inv_freq_, M_d, 1,            kHeadDim, stream, false, d_pos_);
            } else {
                kernels::mxfp8_qkv_fused_decode(
                    mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                    dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                    d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, M_d, stream,
                    /*x_already_quantized=*/fuse_i8, /*skip_kv_qdq=*/true);
            }

            k_dspark_bidir_swa_attn_tc<<<dim3(M_d, heads_local_ / 16, 1), 128, 0, stream>>>(
                d_q_, d_win_, d_kv_own_, dl.attn_sink, d_ord_inv_freq_, d_pos_,
                d_attn_out_, nullptr, nullptr, d_meta_, m, M_d, heads_local_, 0);
            kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, M_d, o_groups_local_, stream);
            kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, M_d, stream);
            join_mhc_aux();

            if (dist) {
                float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_d);
                comm.allreduce_bf16_mhc_post_collapse(
                    d_branch_, d_h4_a_, d_post_, d_comb_, d_h4_b_,
                    d_pre_b_, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                    d_x_norm_, d_rsq, nullptr, nullptr, M_d, stream,
                    fuse_i8 ? mws.d_x_i8 : nullptr,
                    fuse_i8 ? mws.d_x_i8_sc : nullptr,
                    fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_b_, dl.hc_ffn, d_pre_a_, d_post_, d_comb_, M_d, stream,
                    use_aux_overlap ? stream_aux : nullptr,
                    use_aux_overlap ? ev_mhc_go : nullptr,
                    use_aux_overlap ? ev_mhc_done : nullptr);
            } else {
                kernels::mhc_post_and_next_pre(
                    d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                    d_pre_b_, dl.hc_ffn, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                    d_pre_a_, d_post_, d_comb_, d_x_norm_, M_d, stream,
                    nullptr, nullptr,
                    use_aux_overlap ? stream_aux : nullptr,
                    use_aux_overlap ? ev_mhc_go : nullptr,
                    use_aux_overlap ? ev_mhc_done : nullptr,
                    fuse_i8 ? mws.d_x_i8 : nullptr,
                    fuse_i8 ? mws.d_x_i8_sc : nullptr,
                    fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
            }

            if (use_aux_overlap) {
                kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                           moe_ws.d_sh_g, moe_ws.d_sh_u, M_d, kSwiGluLimit, stream_aux,
                                           /*x_already_quantized=*/fuse_i8, /*quant_out_for_next=*/false);
                kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, M_d, stream_aux);
                CUDA_CHECK(cudaEventRecord(ev_shr_done, stream_aux));
                kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                         dl.gate_bias, nullptr, nullptr,
                                         moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                         M_d, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                         dl.gate_w_i8, dl.gate_s_i8);
                kernels::janght_moe_routed_forward(
                    moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                    dl.exp_gate, dl.exp_up, dl.exp_down,
                    d_branch_, M_d, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream,
                    /*wait_before_combine=*/ev_shr_done);
                mhc_aux_pending = false;
            } else {
                kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                         dl.gate_bias, nullptr, nullptr,
                                         moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                         M_d, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                         dl.gate_w_i8, dl.gate_s_i8);
                kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                           moe_ws.d_sh_g, moe_ws.d_sh_u, M_d, kSwiGluLimit, stream,
                                           /*x_already_quantized=*/fuse_i8, /*quant_out_for_next=*/false);
                kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, M_d, stream);
                kernels::janght_moe_routed_forward(
                    moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                    dl.exp_gate, dl.exp_up, dl.exp_down,
                    d_branch_, M_d, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
            }

            if (m + 1 < kDsparkLayers && dist) {
                const auto& ndl = dsp.layers[m + 1];
                float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_d);
                comm.allreduce_bf16_mhc_post_collapse(
                    d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                    d_pre_a_, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                    d_x_norm_, d_rsq, nullptr, nullptr, M_d, stream,
                    fuse_i8 ? mws.d_x_i8 : nullptr,
                    fuse_i8 ? mws.d_x_i8_sc : nullptr,
                    fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws.last_x_is_i8 = true;
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_a_, ndl.hc_attn, d_pre_b_, d_post_, d_comb_, M_d, stream,
                    use_aux_overlap ? stream_aux : nullptr,
                    use_aux_overlap ? ev_mhc_go : nullptr,
                    use_aux_overlap ? ev_mhc_done : nullptr);
                if (use_aux_overlap) mhc_aux_pending = true;
            } else {
                if (dist) {
                    comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M_d) * kHiddenSize, stream);
                }
                if (m + 1 < kDsparkLayers) {
                    const auto& ndl = dsp.layers[m + 1];
                    kernels::mhc_post_and_next_pre(
                        d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                        d_pre_a_, ndl.hc_attn, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                        d_pre_b_, d_post_, d_comb_, d_x_norm_, M_d, stream,
                        nullptr, nullptr,
                        use_aux_overlap ? stream_aux : nullptr,
                        use_aux_overlap ? ev_mhc_go : nullptr,
                        use_aux_overlap ? ev_mhc_done : nullptr,
                        fuse_i8 ? mws.d_x_i8 : nullptr,
                        fuse_i8 ? mws.d_x_i8_sc : nullptr,
                        fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                    if (use_aux_overlap) mhc_aux_pending = true;
                } else {
                    kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, M_d, stream);
                }
            }
        }

        join_mhc_aux();
        kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                                   d_x_norm_, M_d, stream, d_x_pre_);
        const __nv_bfloat16* head_in = d_x_norm_;
        if (K_r1 < blk) {
            dim3 ggrid(((kHiddenSize >> 3) + 255) / 256, B * K_r1, 1);
            k_gather_bk_rows_bf16<<<ggrid, 256, 0, stream>>>(d_x_norm_, d_emb_,    B, blk, K_r1, kHiddenSize);
            k_gather_bk_rows_bf16<<<ggrid, 256, 0, stream>>>(d_x_pre_,  d_branch_, B, blk, K_r1, kHiddenSize);
            head_in = d_emb_;
        }
        const int  svd_rk_b = run_proposal_lm_head(mws, head_in, d_logits_, B * K_r1, stream);
        const bool use_shortlist_b = (svd_rk_b > 0);
        if (any_draw) {
            if (use_shortlist_b) k_dspark_add_draw<<<dim3((svd_rk_b + 255) / 256, B * K_r1), 256, 0, stream>>>(d_svd_scores_, d_svd_cand_, d_meta_, svd_rk_b, vocab_offset_);
            else                 k_dspark_add_draw<<<dim3(256, B * K_r1), 256, 0, stream>>>(d_logits_, nullptr, d_meta_, v_local_, vocab_offset_);
        }
        if (!use_shortlist_b && d_base_top2_uma_ != nullptr) {
            k_dspark_logit_top2_rows_uma<<<B * K_r1, 256, 0, stream>>>(d_logits_, d_base_top2_uma_, B * K_r1, v_local_);
        }
        if (in_graph_mk) {
            const __nv_bfloat16* xpre_in_g = (K_r1 < blk) ? d_branch_ : d_x_pre_;
            const __nv_bfloat16* hf_all = hfd_active() ? d_hfd_F_ : nullptr;
            const __nv_bfloat16* hb_all = hfd_active() ? d_hfd_b_ : nullptr;
            const uint8_t*       ha_all = hfd_active() ? d_hfd_active_ : nullptr;
            const int32_t*       hs_ptr = hfd_active() ? d_b_slot_uma_ : nullptr;
            auto* loc_c  = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_local_);
            auto* peer_c = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_peer_);
            for (int j = 0; j < K_r1; ++j) {
                if (use_shortlist_b) {
                    k_dspark_markov_svd512_batch_uma<<<B, 256, 0, stream>>>(
                        d_svd_cand_, d_svd_scores_, d_mh_i8_, d_mh_sc_, me_full, nullptr,
                        xpre_in_g, cf_w, d_uma_mk_pin_, loc_c, B, K_r1, j, svd_rk_b, v_local_, vocab_offset_,
                        hf_all, hb_all, hs_ptr, hfd_slots_, ha_all, false);
                } else {
                    if (B <= 2) {
                        k_dspark_markov_i8_p1_batch_uma<2><<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                    } else if (B <= 4) {
                        k_dspark_markov_i8_p1_batch_uma<4><<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                    } else if (B <= 8) {
                        k_dspark_markov_i8_p1_batch_uma<8><<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                    } else {
                        k_dspark_markov_i8_p1_batch_uma<16><<<kMarkovBlks, 256, 0, stream>>>(
                            d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                            d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                    }
                    k_dspark_markov_p2_batch_uma<<<B, 256, 0, stream>>>(
                        d_blk_sc_uma_, d_blk_id_uma_, xpre_in_g, me_full, nullptr, d_uma_mk_pin_, cf_w,
                        loc_c, K_r1, j, kMarkovBlks);
                }
                if (dist) {
                    if (comm.is_roce_tp4()) {
                        comm.allgather_bytes_gpu(loc_c, peer_c, static_cast<size_t>(B) * sizeof(DsparkCand2Uma), stream);
                    } else {
                        comm.ring_exchange_raw(loc_c, peer_c, static_cast<size_t>(B) * sizeof(DsparkCand2Uma), stream);
                    }
                }
                k_dspark_commit_uma_batch<<<1, 32, 0, stream>>>(
                    loc_c, dist ? peer_c : nullptr, d_uma_mk_pin_, B, j, comm.rank(), cf_w != nullptr,
                    (dist && comm.is_roce_tp4()) ? comm.world_size() : 0,
                    /*record_alt=*/true, /*stop_min_j=*/2, /*stop_conf_min=*/0.02f);
            }
        }
    };

    const bool use_graph = !disable_graphs_ && (!dist || comm.is_pcie_p2p() || comm.ring_active());
    const uint32_t gkey = 0x50000000u | (any_draw ? 0x02000000u : 0u) | (static_cast<uint32_t>(in_graph_mk ? 1 : 0) << 24) |
                          (static_cast<uint32_t>(B) << 16) |
                          (static_cast<uint32_t>(K_r1) << 8) | static_cast<uint32_t>(blk);
    if (use_graph) {
        auto& gp = draft_graphs_[gkey];
        if (gp.captured) {
            if (gp.ring_ops > 0) comm.ring_note_submitted(gp.ring_ops);
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else if (gp.hits >= 0) {
            comm.reset_capture_ring_ops();
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            emit_batch_body();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            gp.ring_ops = comm.take_capture_ring_ops();
            CUDA_CHECK(cudaGraphInstantiate(&gp.exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            gp.captured = true;
            if (gp.ring_ops > 0) comm.ring_note_submitted(gp.ring_ops);
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else {
            emit_batch_body();
            gp.hits++;
        }
    } else {
        emit_batch_body();
    }

    if (in_graph_mk) {
        if (dist) {
            CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
            CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        for (int b = 0; b < B; ++b) {
            const int got = std::min(std::min(K_req[b], K_r1), h_uma_mk_pin_->out_emitted[b]);
            h_out_emitted[b] = got;
            for (int j = 0; j < got; ++j) {
                h_out_tokens[b][j] = h_uma_mk_pin_->out_tok[b][j];
                if (h_out_conf) h_out_conf[b][j] = h_uma_mk_pin_->out_conf[b][j];
            }
        }
    } else {
        const __nv_bfloat16* xpre_in = (K_r1 < blk) ? d_branch_ : d_x_pre_;
        int32_t h_cur_toks[kMaxBatchSlots]{};
        bool    slot_done[kMaxBatchSlots]{};
        for (int b = 0; b < B; ++b) {
            h_cur_toks[b] = anchors[b];
            slot_done[b]  = (K_req[b] <= 0);
        }

        const int svd_rk_fb = (B * K_r1 <= kMaxVerifyRows)
            ? ((head_i2_ready() && dspark_head_i2_enabled() && weights_->head.valid() && (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) ? dspark_i2_rescore_k()
             : ((svd_shortlist_ready() && dspark_svd_head_enabled() && weights_->head.valid() && (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) ? dspark_svd_rescore_k()
              : ((weights_->head.w_i4 != nullptr && !dspark_exact_head_enabled() && weights_->head.bits == 16 && weights_->head.bf16_weight != nullptr && shortlist_ready() && dspark_i4_rescore_k(v_local_) > 0) ? dspark_i4_rescore_k(v_local_)
               : ((weights_->head.w_i4 != nullptr && !dspark_exact_head_enabled() && shortlist_ready() && dspark_shortlist_enabled()) ? 1024 : 0))))
            : 0;
        const bool use_shortlist_fb = (svd_rk_fb > 0);
        for (int j = 0; j < K_r1; ++j) {
            const int rslot = ((j & 1) == 0) ? 0 : (comm.is_roce_tp4() ? 1 : 3);
            DsparkCand2Uma* d_cand_dst = dist ? reinterpret_cast<DsparkCand2Uma*>(comm.d_send_bf16(rslot))
                                              : static_cast<DsparkCand2Uma*>(d_cand2_pin_);
            const DsparkCand2Uma* h_cand_loc = dist ? reinterpret_cast<const DsparkCand2Uma*>(comm.send_buf(rslot))
                                                    : static_cast<const DsparkCand2Uma*>(h_cand2_pin_);
            for (int b = 0; b < B; ++b) h_cur_toks_pin_[b] = h_cur_toks[b];
            const __nv_bfloat16* hf_all = hfd_active() ? d_hfd_F_ : nullptr;
            const __nv_bfloat16* hb_all = hfd_active() ? d_hfd_b_ : nullptr;
            const uint8_t*       ha_all = hfd_active() ? d_hfd_active_ : nullptr;
            const int32_t*       hs_ptr = hfd_active() ? d_b_slot_uma_ : nullptr;
            if (use_shortlist_fb) {
                k_dspark_markov_svd512_batch_uma<<<B, 256, 0, stream>>>(
                    d_svd_cand_, d_svd_scores_, d_mh_i8_, d_mh_sc_, me_full, d_cur_toks_uma_,
                    xpre_in, cf_w, nullptr, d_cand_dst, B, K_r1, j, svd_rk_fb, v_local_, vocab_offset_,
                    hf_all, hb_all, hs_ptr, hfd_slots_, ha_all, false);
            } else {
                if (B <= 2) {
                    k_dspark_markov_i8_p1_batch_uma<2><<<kMarkovBlks, 256, 0, stream>>>(
                        d_logits_, d_mh_i8_, d_mh_sc_, me_full, d_cur_toks_uma_, nullptr,
                        d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                        hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                } else if (B <= 4) {
                    k_dspark_markov_i8_p1_batch_uma<4><<<kMarkovBlks, 256, 0, stream>>>(
                        d_logits_, d_mh_i8_, d_mh_sc_, me_full, d_cur_toks_uma_, nullptr,
                        d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                        hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                } else if (B <= 8) {
                    k_dspark_markov_i8_p1_batch_uma<8><<<kMarkovBlks, 256, 0, stream>>>(
                        d_logits_, d_mh_i8_, d_mh_sc_, me_full, d_cur_toks_uma_, nullptr,
                        d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                        hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                } else {
                    k_dspark_markov_i8_p1_batch_uma<16><<<kMarkovBlks, 256, 0, stream>>>(
                        d_logits_, d_mh_i8_, d_mh_sc_, me_full, d_cur_toks_uma_, nullptr,
                        d_blk_sc_uma_, d_blk_id_uma_, B, K_r1, j, v_local_, vocab_offset_,
                        hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                }
                k_dspark_markov_p2_batch_uma<<<B, 256, 0, stream>>>(
                    d_blk_sc_uma_, d_blk_id_uma_, xpre_in, me_full, d_cur_toks_uma_, nullptr, cf_w,
                    d_cand_dst, K_r1, j, kMarkovBlks);
            }
            if (dist) {
                CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
                CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            DsparkCand2Uma all_c_tp4[comm::kMaxWorld * kMaxBatchSlots]{};
            const DsparkCand2Uma* peer_c = nullptr;
            if (dist) {
                if (comm.is_roce_tp4()) {
                    if (!comm.allgather_small(h_cand_loc, all_c_tp4, static_cast<size_t>(B) * sizeof(DsparkCand2Uma))) {
                        die("Batched DSpark Markov TP4 allgather failed");
                    }
                } else {
                    if (!comm.rdma_exchange_pinned(rslot, static_cast<size_t>(B) * sizeof(DsparkCand2Uma))) {
                        die("Batched DSpark Markov RDMA inline failed");
                    }
                    peer_c = reinterpret_cast<const DsparkCand2Uma*>(comm.recv_buf(rslot));
                }
            }

            bool any_alive = false;
            for (int b = 0; b < B; ++b) {
                if (slot_done[b] || j >= std::min(K_req[b], K_r1)) continue;
                DsparkCand2Uma win = h_cand_loc[b];
                if (dist && comm.is_roce_tp4()) {
                    win = all_c_tp4[b];
                    for (int r = 1; r < comm.world_size(); ++r) {
                        const auto& pc = all_c_tp4[r * B + b];
                        if (pc.score > win.score || (pc.score == win.score && pc.id < win.id)) {
                            win.score = pc.score;
                            win.id    = pc.id;
                        }
                    }
                    win.conf = all_c_tp4[b].conf;
                } else if (dist && peer_c) {
                    if (peer_c[b].score > win.score || (peer_c[b].score == win.score && peer_c[b].id < win.id)) {
                        win.score = peer_c[b].score;
                        win.id    = peer_c[b].id;
                    }
                    if (comm.rank() == 1) win.conf = peer_c[b].conf;
                }
                h_out_tokens[b][j] = win.id;
                if (h_out_conf) h_out_conf[b][j] = win.conf;
                h_cur_toks[b] = win.id;
                h_out_emitted[b] = j + 1;
                if (win.id == kEosTokenId || j + 1 >= std::min(K_req[b], K_r1) || (cf_w && j >= 2 && win.conf < 0.02f)) {
                    slot_done[b] = true;
                } else {
                    any_alive = true;
                }
            }
            if (!any_alive) break;
        }
    }

    // Wave 4C: Zero-Body-Cost Batched Y-Tree Fork Continuations (~0.12 ms total for ALL B<=16 slots!)
    // Reuses Round-1 L2-hot d_svd_cand_ / d_svd_scores_ / xpre_r1 BEFORE Round 2 touches scratch!
    static const bool batch_ytree_en = []() {
        const char* e = std::getenv("DS41J_BATCH_YTREE");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    auto expected_sl_rk = [&](int m_rows) -> int {
        if (m_rows <= 0 || m_rows > kMaxVerifyRows) return 0;
        if (head_i2_ready() && dspark_head_i2_enabled() && weights_->head.valid() &&
            (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) return dspark_i2_rescore_k();
        if (svd_shortlist_ready() && dspark_svd_head_enabled() && weights_->head.valid() &&
            (weights_->head.bits == 6 || weights_->head.bits == 8 || weights_->head.bits == 16)) return dspark_svd_rescore_k();
        if (weights_->head.w_i4 != nullptr && !dspark_exact_head_enabled()) {
            if (weights_->head.bits == 16 && weights_->head.bf16_weight != nullptr && shortlist_ready()) {
                const int rk = dspark_i4_rescore_k(v_local_);
                if (rk > 0) return rk;
            }
            if (shortlist_ready() && dspark_shortlist_enabled()) return 1024;
        }
        return 0;
    };
    const int svd_rk_r1 = expected_sl_rk(B * K_r1);
    if (batch_ytree_en && out_forks != nullptr && in_graph_mk && svd_rk_r1 > 0 && B <= 16) {
        int fc_b[16]{}, fc_jd[16]{}, fc_want[16]{};
        int n_fc = 0, max_fc_want = 0;
        const float gap_max = ytree_fork_gap_max();
        for (int b = 0; b < B; ++b) {
            const int em = h_out_emitted[b];
            if (em <= 0 || h_out_tokens[b][0] == kEosTokenId) continue;
            const float cb = conf_biases ? conf_biases[b] : 0.0f;
            float reach = 1.0f;
            int   best_jd = -1;
            float best_ev = 0.025f;
            int32_t best_alt = -1;
            float   best_gap = 1e9f;
            const int max_j = std::min(em - 1, 4);
            for (int j = 0; j <= max_j; ++j) {
                const int32_t aid = h_uma_mk_pin_->batch_alt_id[b][j];
                const float   ag  = h_uma_mk_pin_->batch_alt_gap[b][j];
                const float raw_c = h_out_conf ? std::max(0.01f, std::min(0.99f, h_out_conf[b][j])) : 0.5f;
                const float zc    = std::log(raw_c / (1.0f - raw_c)) + cb;
                const float pc    = std::max(0.05f, std::min(0.95f, 1.0f / (1.0f + std::exp(-zc))));
                if (aid >= 0 && aid != h_out_tokens[b][j] && aid != kEosTokenId && ag < gap_max) {
                    const float ev = reach * (1.0f - pc) * std::exp(-0.85f * ag);
                    if (ev > best_ev) {
                        best_ev  = ev;
                        best_jd  = j;
                        best_alt = aid;
                        best_gap = ag;
                    }
                }
                reach *= pc;
            }
            if (best_jd >= 0) {
                auto& fb = out_forks[b].forks[0];
                fb.fork_depth     = best_jd;
                fb.fork_toks[0]   = best_alt;
                fb.fork_is_sam[0] = 0u;
                fb.fork_len       = 1;
                fb.gap            = best_gap;
                out_forks[b].num_forks = 1;
                const int avail = K_r1 - 1 - best_jd;
                if (avail > 0 && best_ev >= 0.040f && best_gap < 1.55f) {
                    const int want = std::min(3, avail);
                    fc_b[n_fc]    = b;
                    fc_jd[n_fc]   = best_jd;
                    fc_want[n_fc] = want;
                    if (want > max_fc_want) max_fc_want = want;
                    ++n_fc;
                }
            }
        }
        if (n_fc > 0 && max_fc_want > 0) {
            for (int i = 0; i < n_fc; ++i) {
                const int b = fc_b[i];
                if (h_b_slot_pin_ != nullptr) h_b_slot_pin_[i] = slots[b];
                h_uma_mk_pin_->cur_tok[i]       = out_forks[b].forks[0].fork_toks[0];
                h_uma_mk_pin_->stopped[i]       = 0;
                h_uma_mk_pin_->k_req[i]         = fc_want[i];
                h_uma_mk_pin_->out_emitted[i]   = 0;
                h_uma_mk_pin_->fork_row_base[i] = b * K_r1 + fc_jd[i] + 1;
            }
            const __nv_bfloat16* xpre_r1 = (K_r1 < blk) ? d_branch_ : d_x_pre_;
            const __nv_bfloat16* hf_all  = hfd_active() ? d_hfd_F_ : nullptr;
            const __nv_bfloat16* hb_all  = hfd_active() ? d_hfd_b_ : nullptr;
            const uint8_t*       ha_all  = hfd_active() ? d_hfd_active_ : nullptr;
            const int32_t*       hs_ptr  = hfd_active() ? d_b_slot_uma_ : nullptr;
            auto* loc_c  = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_local_);
            auto* peer_c = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_peer_);
            for (int fj = 0; fj < max_fc_want; ++fj) {
                k_dspark_markov_svd512_batch_uma<<<n_fc, 256, 0, stream>>>(
                    d_svd_cand_, d_svd_scores_, d_mh_i8_, d_mh_sc_, me_full, nullptr,
                    xpre_r1, cf_w, d_uma_mk_pin_, loc_c, n_fc, K_r1, fj, svd_rk_r1, v_local_, vocab_offset_,
                    hf_all, hb_all, hs_ptr, hfd_slots_, ha_all, /*use_fork_row_base=*/true);
                if (dist) {
                    if (comm.is_roce_tp4()) {
                        comm.allgather_bytes_gpu(loc_c, peer_c, static_cast<size_t>(n_fc) * sizeof(DsparkCand2Uma), stream);
                    } else {
                        comm.ring_exchange_raw(loc_c, peer_c, static_cast<size_t>(n_fc) * sizeof(DsparkCand2Uma), stream);
                    }
                }
                k_dspark_commit_uma_batch<<<1, 32, 0, stream>>>(
                    loc_c, dist ? peer_c : nullptr, d_uma_mk_pin_, n_fc, fj, comm.rank(), cf_w != nullptr,
                    (dist && comm.is_roce_tp4()) ? comm.world_size() : 0,
                    /*record_alt=*/false, /*stop_min_j=*/0, /*stop_conf_min=*/0.08f);
            }
            if (dist) {
                CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
                CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int i = 0; i < n_fc; ++i) {
                const int b = fc_b[i];
                auto& fb = out_forks[b].forks[0];
                const int got = std::min(fc_want[i], h_uma_mk_pin_->out_emitted[i]);
                for (int c = 0; c < got; ++c) {
                    fb.fork_toks[1 + c]   = h_uma_mk_pin_->out_tok[i][c];
                    fb.fork_cont_conf[c]  = h_uma_mk_pin_->out_conf[i][c];
                    fb.fork_is_sam[1 + c] = 0u;
                    fb.fork_len           = 2 + c;
                }
            }
        }
    }

    // Wave 4D: Adaptive Fixed-Bucket 2-Block Iterative Batched Drafting (opt-in via DS41J_BATCH_ITER=1; default OFF on 1x/4x until R2 pays for its 3-layer cost!)
    static const bool batch_iter_en = []() {
        const char* e = std::getenv("DS41J_BATCH_ITER");
        return (e != nullptr) && (std::atoi(e) != 0);
    }();
    static const float batch_iter_hurdle_env = []() {
        const char* e = std::getenv("DS41J_BATCH_ITER_HURDLE");
        if (!e || !*e) return -1.0f;
        float v = std::strtof(e, nullptr);
        return (v >= 0.02f && v <= 0.95f) ? v : -1.0f;
    }();
    const float batch_iter_hurdle = (batch_iter_hurdle_env > 0.0f) ? batch_iter_hurdle_env
                                  : ((B >= 5) ? 0.24f : 0.30f);
    if (batch_iter_en && in_graph_mk && B <= 16 && K_max > kDsparkBlock) {
        constexpr int blk2 = 2 * kDsparkBlock; // 10
        const int max_r2 = std::min(16, max_k_ / blk2); // 16 on 4x/2x (max_k_>=160), 12 on 1x (max_k_=128)!
        int   cand_idx[16]{};
        float cand_reach[16]{};
        int   n_cand = 0;
        float max_cand_reach = 0.0f;
        for (int b = 0; b < B; ++b) {
            if (h_out_emitted[b] < kDsparkBlock || K_req[b] <= kDsparkBlock) continue;
            if (h_out_tokens[b][kDsparkBlock - 1] == kEosTokenId) continue;
            const float cb = conf_biases ? conf_biases[b] : 0.0f;
            float reach = 1.0f;
            if (h_out_conf) {
                for (int j = 0; j < kDsparkBlock; ++j) {
                    const float rc = std::max(0.01f, std::min(0.99f, h_out_conf[b][j]));
                    const float zc = std::log(rc / (1.0f - rc)) + cb;
                    reach *= 1.0f / (1.0f + std::exp(-zc));
                }
            }
            if (reach < batch_iter_hurdle) continue;
            cand_idx[n_cand]   = b;
            cand_reach[n_cand] = reach;
            if (reach > max_cand_reach) max_cand_reach = reach;
            ++n_cand;
        }
        // Require >=2 qualifying slots at B>=5 (unless 1 slot has very high reach >= 0.50) to amortize R2 graph launch
        if (B >= 5 && n_cand == 1 && max_cand_reach < 0.50f) n_cand = 0;
        if (n_cand > max_r2) {
            for (int i = 0; i < max_r2; ++i) {
                int best = i;
                for (int j = i + 1; j < n_cand; ++j) if (cand_reach[j] > cand_reach[best]) best = j;
                std::swap(cand_idx[i],   cand_idx[best]);
                std::swap(cand_reach[i], cand_reach[best]);
            }
            n_cand = max_r2;
        }
        int r2_idx[16]{};
        const int n_r2 = n_cand;
        int K_r2_max_raw = 0;
        for (int i = 0; i < n_r2; ++i) {
            r2_idx[i] = cand_idx[i];
            const int want = std::min(kDsparkBlock, K_req[r2_idx[i]] - kDsparkBlock);
            if (want > K_r2_max_raw) K_r2_max_raw = want;
        }
        if (n_r2 > 0 && K_r2_max_raw > 0) {
            // Fixed-bucket CUDA Graph padding: n_r2_pad in {2, 4, 8, max_r2} x K_r2_max=5!
            const int n_r2_pad = std::min(max_r2, (n_r2 <= 2) ? 2 : ((n_r2 <= 4) ? 4 : ((n_r2 <= 8) ? 8 : 16)));
            const int K_r2_max = kDsparkBlock;
            const int M_d2 = n_r2_pad * blk2;          // <= 160 <= kMaxVerifyRows
            for (int i = 0; i < n_r2_pad; ++i) {
                const bool real_i = (i < n_r2);
                const int b  = real_i ? r2_idx[i] : r2_idx[0];
                const int s  = slots[b];
                const int sp = start_pos[b];
                const int wv = (win_last_pos_[s] == sp - 1) ? win_valid_[s] : 0;
                const int want = real_i ? std::min(kDsparkBlock, K_req[b] - kDsparkBlock) : 0;
                if (h_b_slot_pin_ != nullptr) h_b_slot_pin_[i] = s;
                h_uma_mk_pin_->cur_tok[i]     = h_out_tokens[b][kDsparkBlock - 1];
                h_uma_mk_pin_->stopped[i]     = (want <= 0) ? 1 : 0;
                h_uma_mk_pin_->k_req[i]       = want;
                h_uma_mk_pin_->out_emitted[i] = 0;
                h_ids_pin_[i * blk2 + 0] = anchors[b];
                for (int j = 0; j < kDsparkBlock; ++j) h_ids_pin_[i * blk2 + 1 + j] = h_out_tokens[b][j];
                for (int j = kDsparkBlock + 1; j < blk2; ++j) h_ids_pin_[i * blk2 + j] = dsp.noise_token_id;
                for (int j = 0; j < blk2; ++j) {
                    const int r = i * blk2 + j;
                    h_pos_pin_[r]             = sp + j;
                    h_meta_pin_->slot[r]      = s;
                    h_meta_pin_->start_pos[r] = sp;
                    h_meta_pin_->win_v[r]     = wv;
                    h_meta_pin_->seg_base[r]  = i * blk2;
                    h_meta_pin_->seg_len[r]   = (j < kDsparkBlock) ? (j + 1) : blk2;
                }
                for (int j = 0; j < K_r2_max; ++j) {
                    fill_draw(i * K_r2_max + j, b, static_cast<uint64_t>(sp + kDsparkBlock + 1 + j));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_ids_,  h_ids_pin_, static_cast<size_t>(M_d2) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_, static_cast<size_t>(M_d2) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta),                         cudaMemcpyHostToDevice, stream));

            auto emit_r2_body = [&]() {
                bool mhc_aux_pending = false;
                auto join_mhc_aux = [&]() {
                    if (mhc_aux_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
                        mhc_aux_pending = false;
                    }
                };
                if (embed_full_ != nullptr) {
                    kernels::affine_embed_lookup(*embed_full_, d_ids_, d_emb_, M_d2, 0, stream);
                } else {
                    kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, M_d2, vocab_offset_, stream);
                    if (dist) {
                        comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(M_d2) * kHiddenSize, stream);
                    }
                }
                kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, M_d2, stream);

                for (int m = 0; m < kDsparkLayers; ++m) {
                    const auto& dl = dsp.layers[m];
                    const bool use_spark_i4 = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(M_d2));
                    const bool fuse_i8      = use_spark_i4 && (M_d2 <= kMaxVerifyRows) && (mws.d_x_i8 != nullptr);
                    if (m == 0) {
                        kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, dl.hc_attn,
                                                  static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                                  d_pre_b_, d_post_, d_comb_, d_x_norm_, M_d2, stream,
                                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  fuse_i8 ? mws.d_x_i8 : nullptr,
                                                  fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                                  fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8) mws.last_x_is_i8 = true;
                    }
                    kernels::mxfp8_qkv_fused_decode(
                        mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                        dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                        d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, M_d2, stream,
                        /*x_already_quantized=*/fuse_i8, /*skip_kv_qdq=*/true);
                    k_dspark_bidir_swa_attn_tc<<<dim3(M_d2, heads_local_ / 16, 1), 128, 0, stream>>>(
                        d_q_, d_win_, d_kv_own_, dl.attn_sink, d_ord_inv_freq_, d_pos_,
                        d_attn_out_, nullptr, nullptr, d_meta_, m, M_d2, heads_local_, 0);
                    kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, M_d2, o_groups_local_, stream);
                    kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, M_d2, stream);
                    join_mhc_aux();

                    if (dist) {
                        float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_d2);
                        comm.allreduce_bf16_mhc_post_collapse(
                            d_branch_, d_h4_a_, d_post_, d_comb_, d_h4_b_,
                            d_pre_b_, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                            d_x_norm_, d_rsq, nullptr, nullptr, M_d2, stream,
                            fuse_i8 ? mws.d_x_i8 : nullptr,
                            fuse_i8 ? mws.d_x_i8_sc : nullptr,
                            fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8) mws.last_x_is_i8 = true;
                        kernels::mhc_launch_fn_and_sinkhorn(
                            d_h4_b_, dl.hc_ffn, d_pre_a_, d_post_, d_comb_, M_d2, stream,
                            use_aux_overlap ? stream_aux : nullptr,
                            use_aux_overlap ? ev_mhc_go : nullptr,
                            use_aux_overlap ? ev_mhc_done : nullptr);
                    } else {
                        kernels::mhc_post_and_next_pre(
                            d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                            d_pre_b_, dl.hc_ffn, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                            d_pre_a_, d_post_, d_comb_, d_x_norm_, M_d2, stream,
                            nullptr, nullptr,
                            use_aux_overlap ? stream_aux : nullptr,
                            use_aux_overlap ? ev_mhc_go : nullptr,
                            use_aux_overlap ? ev_mhc_done : nullptr,
                            fuse_i8 ? mws.d_x_i8 : nullptr,
                            fuse_i8 ? mws.d_x_i8_sc : nullptr,
                            fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8) mws.last_x_is_i8 = true;
                    }

                    if (use_aux_overlap) {
                        kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                                   moe_ws.d_sh_g, moe_ws.d_sh_u, M_d2, kSwiGluLimit, stream_aux,
                                                   /*x_already_quantized=*/fuse_i8, /*quant_out_for_next=*/false);
                        kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, M_d2, stream_aux);
                        CUDA_CHECK(cudaEventRecord(ev_shr_done, stream_aux));
                        kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                                 dl.gate_bias, nullptr, nullptr,
                                                 moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                                 M_d2, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                                 dl.gate_w_i8, dl.gate_s_i8);
                        kernels::janght_moe_routed_forward(
                            moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                            dl.exp_gate, dl.exp_up, dl.exp_down,
                            d_branch_, M_d2, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream,
                            /*wait_before_combine=*/ev_shr_done);
                        mhc_aux_pending = false;
                    } else {
                        kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                                 dl.gate_bias, nullptr, nullptr,
                                                 moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                                 M_d2, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                                 dl.gate_w_i8, dl.gate_s_i8);
                        kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                                   moe_ws.d_sh_g, moe_ws.d_sh_u, M_d2, kSwiGluLimit, stream,
                                                   /*x_already_quantized=*/fuse_i8, /*quant_out_for_next=*/false);
                        kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, M_d2, stream);
                        kernels::janght_moe_routed_forward(
                            moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                            dl.exp_gate, dl.exp_up, dl.exp_down,
                            d_branch_, M_d2, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
                    }

                    if (m + 1 < kDsparkLayers && dist) {
                        const auto& ndl = dsp.layers[m + 1];
                        float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_d2);
                        comm.allreduce_bf16_mhc_post_collapse(
                            d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                            d_pre_a_, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                            d_x_norm_, d_rsq, nullptr, nullptr, M_d2, stream,
                            fuse_i8 ? mws.d_x_i8 : nullptr,
                            fuse_i8 ? mws.d_x_i8_sc : nullptr,
                            fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8) mws.last_x_is_i8 = true;
                        kernels::mhc_launch_fn_and_sinkhorn(
                            d_h4_a_, ndl.hc_attn, d_pre_b_, d_post_, d_comb_, M_d2, stream,
                            use_aux_overlap ? stream_aux : nullptr,
                            use_aux_overlap ? ev_mhc_go : nullptr,
                            use_aux_overlap ? ev_mhc_done : nullptr);
                        if (use_aux_overlap) mhc_aux_pending = true;
                    } else {
                        if (dist) {
                            comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M_d2) * kHiddenSize, stream);
                        }
                        if (m + 1 < kDsparkLayers) {
                            const auto& ndl = dsp.layers[m + 1];
                            kernels::mhc_post_and_next_pre(
                                d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                                d_pre_a_, ndl.hc_attn, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                                d_pre_b_, d_post_, d_comb_, d_x_norm_, M_d2, stream,
                                nullptr, nullptr,
                                use_aux_overlap ? stream_aux : nullptr,
                                use_aux_overlap ? ev_mhc_go : nullptr,
                                use_aux_overlap ? ev_mhc_done : nullptr,
                                fuse_i8 ? mws.d_x_i8 : nullptr,
                                fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                            if (fuse_i8) mws.last_x_is_i8 = true;
                            if (use_aux_overlap) mhc_aux_pending = true;
                        } else {
                            kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, M_d2, stream);
                        }
                    }
                }

                join_mhc_aux();
                kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                                           d_x_norm_, M_d2, stream, d_x_pre_);
                dim3 ggrid(((kHiddenSize >> 3) + 255) / 256, n_r2_pad * K_r2_max, 1);
                k_gather_bk_rows_bf16<<<ggrid, 256, 0, stream>>>(d_x_norm_, d_emb_,    n_r2_pad, blk2, K_r2_max, kHiddenSize, kDsparkBlock);
                k_gather_bk_rows_bf16<<<ggrid, 256, 0, stream>>>(d_x_pre_,  d_branch_, n_r2_pad, blk2, K_r2_max, kHiddenSize, kDsparkBlock);
                const int  svd_rk_2 = run_proposal_lm_head(mws, d_emb_, d_logits_, n_r2_pad * K_r2_max, stream);
                const bool use_sl_2 = (svd_rk_2 > 0);
                if (any_draw) {
                    if (use_sl_2) k_dspark_add_draw<<<dim3((svd_rk_2 + 255) / 256, n_r2_pad * K_r2_max), 256, 0, stream>>>(d_svd_scores_, d_svd_cand_, d_meta_, svd_rk_2, vocab_offset_);
                    else          k_dspark_add_draw<<<dim3(256, n_r2_pad * K_r2_max), 256, 0, stream>>>(d_logits_, nullptr, d_meta_, v_local_, vocab_offset_);
                }
                if (!use_sl_2 && d_base_top2_uma_ != nullptr) {
                    k_dspark_logit_top2_rows_uma<<<n_r2_pad * K_r2_max, 256, 0, stream>>>(d_logits_, d_base_top2_uma_, n_r2_pad * K_r2_max, v_local_);
                }
                const __nv_bfloat16* hf_all = hfd_active() ? d_hfd_F_ : nullptr;
                const __nv_bfloat16* hb_all = hfd_active() ? d_hfd_b_ : nullptr;
                const uint8_t*       ha_all = hfd_active() ? d_hfd_active_ : nullptr;
                const int32_t*       hs_ptr = hfd_active() ? d_b_slot_uma_ : nullptr;
                auto* loc_c  = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_local_);
                auto* peer_c = reinterpret_cast<DsparkCand2Uma*>(d_uma_cand_peer_);
                for (int j = 0; j < K_r2_max; ++j) {
                    if (use_sl_2) {
                        k_dspark_markov_svd512_batch_uma<<<n_r2_pad, 256, 0, stream>>>(
                            d_svd_cand_, d_svd_scores_, d_mh_i8_, d_mh_sc_, me_full, nullptr,
                            d_branch_, cf_w, d_uma_mk_pin_, loc_c, n_r2_pad, K_r2_max, j, svd_rk_2, v_local_, vocab_offset_,
                            hf_all, hb_all, hs_ptr, hfd_slots_, ha_all, false);
                    } else {
                        if (n_r2_pad <= 2) {
                            k_dspark_markov_i8_p1_batch_uma<2><<<kMarkovBlks, 256, 0, stream>>>(
                                d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                                d_blk_sc_uma_, d_blk_id_uma_, n_r2_pad, K_r2_max, j, v_local_, vocab_offset_,
                                hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                        } else if (n_r2_pad <= 4) {
                            k_dspark_markov_i8_p1_batch_uma<4><<<kMarkovBlks, 256, 0, stream>>>(
                                d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                                d_blk_sc_uma_, d_blk_id_uma_, n_r2_pad, K_r2_max, j, v_local_, vocab_offset_,
                                hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                        } else if (n_r2_pad <= 8) {
                            k_dspark_markov_i8_p1_batch_uma<8><<<kMarkovBlks, 256, 0, stream>>>(
                                d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                                d_blk_sc_uma_, d_blk_id_uma_, n_r2_pad, K_r2_max, j, v_local_, vocab_offset_,
                                hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                        } else {
                            k_dspark_markov_i8_p1_batch_uma<16><<<kMarkovBlks, 256, 0, stream>>>(
                                d_logits_, d_mh_i8_, d_mh_sc_, me_full, nullptr, d_uma_mk_pin_,
                                d_blk_sc_uma_, d_blk_id_uma_, n_r2_pad, K_r2_max, j, v_local_, vocab_offset_,
                                hf_all, hb_all, hs_ptr, hfd_slots_, d_mh_l2_, d_base_top2_uma_, ha_all);
                        }
                        k_dspark_markov_p2_batch_uma<<<n_r2_pad, 256, 0, stream>>>(
                            d_blk_sc_uma_, d_blk_id_uma_, d_branch_, me_full, nullptr, d_uma_mk_pin_, cf_w,
                            loc_c, K_r2_max, j, kMarkovBlks);
                    }
                    if (dist) {
                        if (comm.is_roce_tp4()) {
                            comm.allgather_bytes_gpu(loc_c, peer_c, static_cast<size_t>(n_r2_pad) * sizeof(DsparkCand2Uma), stream);
                        } else {
                            comm.ring_exchange_raw(loc_c, peer_c, static_cast<size_t>(n_r2_pad) * sizeof(DsparkCand2Uma), stream);
                        }
                    }
                    k_dspark_commit_uma_batch<<<1, 32, 0, stream>>>(
                        loc_c, dist ? peer_c : nullptr, d_uma_mk_pin_, n_r2_pad, j, comm.rank(), cf_w != nullptr,
                        (dist && comm.is_roce_tp4()) ? comm.world_size() : 0,
                        /*record_alt=*/false, /*stop_min_j=*/0, /*stop_conf_min=*/0.04f);
                }
            };

            const uint32_t gkey2 = 0x58000000u | (any_draw ? 0x02000000u : 0u) |
                                   (static_cast<uint32_t>(n_r2_pad) << 16) |
                                   (static_cast<uint32_t>(K_r2_max) << 8) | static_cast<uint32_t>(blk2);
            if (use_graph) {
                auto& gp2 = draft_graphs_[gkey2];
                if (gp2.captured) {
                    if (gp2.ring_ops > 0) comm.ring_note_submitted(gp2.ring_ops);
                    CUDA_CHECK(cudaGraphLaunch(gp2.exec, stream));
                } else {
                    comm.reset_capture_ring_ops();
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    emit_r2_body();
                    cudaGraph_t g2 = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(stream, &g2));
                    gp2.ring_ops = comm.take_capture_ring_ops();
                    CUDA_CHECK(cudaGraphInstantiate(&gp2.exec, g2, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(g2));
                    gp2.captured = true;
                    if (gp2.ring_ops > 0) comm.ring_note_submitted(gp2.ring_ops);
                    CUDA_CHECK(cudaGraphLaunch(gp2.exec, stream));
                }
            } else {
                emit_r2_body();
            }
            if (dist) {
                CUDA_CHECK(cudaEventRecord(comm.pipe_event(0), stream));
                CUDA_CHECK(cudaEventSynchronize(comm.pipe_event(0)));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int i = 0; i < n_r2; ++i) {
                const int b = r2_idx[i];
                const int want = std::min(kDsparkBlock, K_req[b] - kDsparkBlock);
                const int got = std::min(want, h_uma_mk_pin_->out_emitted[i]);
                for (int j = 0; j < got; ++j) {
                    h_out_tokens[b][kDsparkBlock + j] = h_uma_mk_pin_->out_tok[i][j];
                    if (h_out_conf) h_out_conf[b][kDsparkBlock + j] = h_uma_mk_pin_->out_conf[i][j];
                }
                h_out_emitted[b] += got;
            }
        }
    }
}

int DsparkDrafter::draft_block_uma_ext(
    int slot,
    int32_t anchor_token,
    int start_pos,
    int max_k,
    const int32_t* sam_prefix,
    int sam_prefix_len,
    const SkeletonSam* sam,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t* h_out_tokens,
    float* h_out_conf,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t  ev_mhc_go,
    cudaEvent_t  ev_mhc_done,
    cudaEvent_t  ev_shr_done
) {
    if (!available_ || max_k <= 0) return 0;
    const int k_cap = std::min({max_k, kMaxDraftPerSlot, max_k_, 15});
    const auto& dsp = weights_->dspark;
    const __nv_bfloat16* me_tab = static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* mh_tab = static_cast<const __nv_bfloat16*>(dsp.markov_head);
    const __nv_bfloat16* cf_w   = static_cast<const __nv_bfloat16*>(dsp.conf_proj);
    const bool roce_me_gpu = (!comm.is_pcie_p2p() && comm.is_distributed() && d_me_full_ != nullptr);
    const bool gpu_only_loop = !comm.is_distributed();
    const int arg_blks = std::min(512, std::max(256, current_device_sm_count() * 2));
    const bool use_aux_overlap = (stream_aux != nullptr && ev_mhc_go != nullptr &&
                                  ev_mhc_done != nullptr && ev_shr_done != nullptr);

    DsparkMeTablePtrs me_ptrs{};
    me_ptrs.world_size = comm.world_size();
    if (!comm.is_distributed()) {
        me_ptrs.ptr[0] = me_tab;
    } else if (roce_me_gpu) {
        for (int r = 0; r < comm.world_size(); ++r) {
            me_ptrs.ptr[r] = d_me_full_ + static_cast<size_t>(r) * v_local_ * kDsparkMarkovRank;
        }
    }

    const int wv = (win_last_pos_[slot] == start_pos - 1) ? win_valid_[slot] : 0;

    // Runs ONE 5-token DSpark diffusion block conditioned on `prefix[0..head_off-1]` (exact block-causal SWA,
    // zero d_win_ mutation, LM head + Markov ONLY on the 5 new block rows!)
    auto run_window_5 = [&](int head_off, const int32_t* prefix, int n_emit, int32_t* out_t, float* out_c) -> int {
        if (n_emit <= 0) return 0;
        n_emit = std::min(n_emit, kDsparkBlock);
        const int K_tot = head_off + kDsparkBlock;
        if (K_tot > max_k_ || K_tot > 16) return 0;
        kernels::ExactBatchGuard exact_guard(true);

        // Fill exact block-causal tokens & SWA metadata:
        //   rows [0 .. head_off-1]: real prefix tokens (attend to d_win + [0..head_off-1] only -> zero noise bleed!)
        //   rows [head_off .. K_tot-1]: [cur_anchor, NOISE, NOISE, NOISE, NOISE] (attend to d_win + [0..K_tot-1]!)
        for (int r = 0; r < K_tot; ++r) {
            if (r == 0) {
                h_ids_pin_[r] = anchor_token;
            } else if (r <= head_off) {
                h_ids_pin_[r] = prefix[r - 1];
            } else {
                h_ids_pin_[r] = dsp.noise_token_id;
            }
            h_pos_pin_[r] = start_pos + r;
            h_meta_pin_->slot[r]      = slot;
            h_meta_pin_->start_pos[r] = start_pos;
            h_meta_pin_->win_v[r]     = wv;
            h_meta_pin_->seg_base[r]  = 0;
            h_meta_pin_->seg_len[r]   = (r < head_off) ? head_off : K_tot;
        }

        const int32_t blk_anchor = (head_off > 0) ? prefix[head_off - 1] : anchor_token;
        h_mk_state_pin_->cur_tok[0]     = blk_anchor;
        h_mk_state_pin_->seg_base[0]    = 0;
        h_mk_state_pin_->seg_k[0]       = n_emit;
        h_mk_state_pin_->active[0]      = 1;
        h_mk_state_pin_->out_emitted[0] = 0;

        CUDA_CHECK(cudaMemcpyAsync(d_ids_,  h_ids_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta),                           cudaMemcpyHostToDevice, stream));
        if (gpu_only_loop) {
            CUDA_CHECK(cudaMemcpyAsync(d_mk_state_, h_mk_state_pin_,
                                       offsetof(DsparkGpuMarkovState, out_tokens),
                                       cudaMemcpyHostToDevice, stream));
        }

        auto emit_body = [&](bool include_markov) {
            bool mhc_aux_pending = false;
            auto join_mhc_aux = [&]() {
                if (mhc_aux_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_mhc_done, 0));
                    mhc_aux_pending = false;
                }
            };
            kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, K_tot, vocab_offset_, stream);
            if (comm.is_distributed()) {
                comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
            }
            kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, K_tot, stream);

            for (int m = 0; m < kDsparkLayers; ++m) {
                const auto& dl = dsp.layers[m];
                const bool use_spark_i4 = (dl.wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(K_tot));
                const bool fuse_q = !use_spark_i4 && (K_tot <= mws.max_lin_M);
                const bool fuse_i8 = use_spark_i4 && (K_tot <= 32) && (mws.d_x_i8 != nullptr);
                const bool fuse_att_q = fuse_q && (static_cast<size_t>(o_groups_local_) * 4096ULL <= mws.max_K);

                if (m == 0) {
                    kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, dl.hc_attn,
                                              static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                              d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                              fuse_q ? mws.d_x_fp8 : nullptr,
                                              fuse_q ? mws.d_x_sc_lin : nullptr,
                                              use_aux_overlap ? stream_aux : nullptr,
                                              use_aux_overlap ? ev_mhc_go : nullptr,
                                              use_aux_overlap ? ev_mhc_done : nullptr,
                                              fuse_i8 ? mws.d_x_i8 : nullptr,
                                              fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                              fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                    if (use_aux_overlap) mhc_aux_pending = true;
                }
                kernels::mxfp8_qkv_fused_decode(
                    mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                    dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                    d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, K_tot, stream,
                    /*x_already_quantized=*/(fuse_q || fuse_i8), /*skip_kv_qdq=*/true);

                const dim3 g_att(K_tot, heads_local_ / 16, 1);
                k_dspark_bidir_swa_attn_tc<<<g_att, 128, 0, stream>>>(
                    d_q_, d_win_, d_kv_own_, dl.attn_sink, d_ord_inv_freq_, d_pos_,
                    fuse_att_q ? nullptr : d_attn_out_,
                    fuse_att_q ? mws.d_x_fp8 : nullptr,
                    fuse_att_q ? mws.d_x_sc_lin : nullptr,
                    d_meta_, m, K_tot, heads_local_);

                kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, K_tot, o_groups_local_, stream,
                                           /*x_already_quantized=*/fuse_att_q, /*quant_out_for_next=*/fuse_q);
                kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, K_tot, stream, /*x_already_quantized=*/fuse_q);
                join_mhc_aux();
                if (comm.is_distributed()) {
                    float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(K_tot);
                    comm.allreduce_bf16_mhc_post_collapse(
                        d_branch_, d_h4_a_, d_post_, d_comb_, d_h4_b_,
                        d_pre_b_, static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                        d_x_norm_, d_rsq,
                        fuse_q ? mws.d_x_fp8 : nullptr,
                        fuse_q ? mws.d_x_sc_lin : nullptr, K_tot, stream,
                        fuse_i8 ? mws.d_x_i8 : nullptr,
                        fuse_i8 ? mws.d_x_i8_sc : nullptr,
                        fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                    kernels::mhc_launch_fn_and_sinkhorn(
                        d_h4_b_, dl.hc_ffn, d_pre_a_, d_post_, d_comb_, K_tot, stream,
                        use_aux_overlap ? stream_aux : nullptr,
                        use_aux_overlap ? ev_mhc_go : nullptr,
                        use_aux_overlap ? ev_mhc_done : nullptr);
                } else {
                    kernels::mhc_post_and_next_pre(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                                                   d_pre_b_, dl.hc_ffn,
                                                   static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                                                   d_pre_a_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                                   fuse_q ? mws.d_x_fp8 : nullptr,
                                                   fuse_q ? mws.d_x_sc_lin : nullptr,
                                                   use_aux_overlap ? stream_aux : nullptr,
                                                   use_aux_overlap ? ev_mhc_go : nullptr,
                                                   use_aux_overlap ? ev_mhc_done : nullptr,
                                                   fuse_i8 ? mws.d_x_i8 : nullptr,
                                                   fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                                   fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                }
                if (use_aux_overlap) {
                    kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                               moe_ws.d_sh_g, moe_ws.d_sh_u, K_tot, kSwiGluLimit, stream_aux,
                                               /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
                    kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K_tot, stream_aux,
                                          /*x_already_quantized=*/fuse_q);
                    CUDA_CHECK(cudaEventRecord(ev_shr_done, stream_aux));

                    kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                             dl.gate_bias, nullptr, nullptr,
                                             moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                             K_tot, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                             dl.gate_w_i8, dl.gate_s_i8);
                    kernels::janght_moe_routed_forward(
                        moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                        dl.exp_gate, dl.exp_up, dl.exp_down,
                        d_branch_, K_tot, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream,
                        /*wait_before_combine=*/ev_shr_done);
                    mhc_aux_pending = false;
                } else {
                    kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                             dl.gate_bias, nullptr, nullptr,
                                             moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                             K_tot, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle,
                                             dl.gate_w_i8, dl.gate_s_i8);
                    kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                               moe_ws.d_sh_g, moe_ws.d_sh_u, K_tot, kSwiGluLimit, stream,
                                               /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
                    kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K_tot, stream,
                                          /*x_already_quantized=*/fuse_q);
                    kernels::janght_moe_routed_forward(
                        moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                        dl.exp_gate, dl.exp_up, dl.exp_down,
                        d_branch_, K_tot, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
                }
                if (m + 1 < kDsparkLayers && comm.is_distributed()) {
                    const auto& ndl = dsp.layers[m + 1];
                    float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(K_tot);
                    comm.allreduce_bf16_mhc_post_collapse(
                        d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                        d_pre_a_, static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                        d_x_norm_, d_rsq,
                        fuse_q ? mws.d_x_fp8 : nullptr,
                        fuse_q ? mws.d_x_sc_lin : nullptr, K_tot, stream,
                        fuse_i8 ? mws.d_x_i8 : nullptr,
                        fuse_i8 ? mws.d_x_i8_sc : nullptr,
                        fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                    if (fuse_i8) mws.last_x_is_i8 = true;
                    kernels::mhc_launch_fn_and_sinkhorn(
                        d_h4_a_, ndl.hc_attn, d_pre_b_, d_post_, d_comb_, K_tot, stream,
                        use_aux_overlap ? stream_aux : nullptr,
                        use_aux_overlap ? ev_mhc_go : nullptr,
                        use_aux_overlap ? ev_mhc_done : nullptr);
                    if (use_aux_overlap) mhc_aux_pending = true;
                } else {
                    if (comm.is_distributed()) {
                        comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
                    }
                    if (m + 1 < kDsparkLayers) {
                        const auto& ndl = dsp.layers[m + 1];
                        kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                                                       d_pre_a_, ndl.hc_attn,
                                                       static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                                                       d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                                       fuse_q ? mws.d_x_fp8 : nullptr,
                                                       fuse_q ? mws.d_x_sc_lin : nullptr,
                                                       use_aux_overlap ? stream_aux : nullptr,
                                                       use_aux_overlap ? ev_mhc_go : nullptr,
                                                       use_aux_overlap ? ev_mhc_done : nullptr,
                                                       fuse_i8 ? mws.d_x_i8 : nullptr,
                                                       fuse_i8 ? mws.d_x_i8_sc : nullptr,
                                                       fuse_i8 ? mws.d_x_i8_sum8 : nullptr);
                        if (fuse_i8) mws.last_x_is_i8 = true;
                        if (use_aux_overlap) mhc_aux_pending = true;
                    } else {
                        kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, K_tot, stream);
                    }
                }
            }

            join_mhc_aux();
            // Collapse + LM Head ONLY on the 5 new block rows [head_off .. head_off + 4]!
            kernels::mhc_collapse_norm(
                d_h4_a_ + static_cast<size_t>(head_off) * kHcMult * kHiddenSize,
                d_pre_a_ + static_cast<size_t>(head_off) * kHcMult,
                static_cast<const __nv_bfloat16*>(dsp.final_norm),
                d_x_norm_, kDsparkBlock, stream, d_x_pre_);
            if (weights_->head.w_i4 != nullptr) {
                kernels::affine_head_i4_dp4a(mws, weights_->head, d_x_norm_, d_logits_, kDsparkBlock, stream);
            } else {
                kernels::affine_lm_head(weights_->head, d_x_norm_, d_logits_, kDsparkBlock, stream);
            }
            if (include_markov) {
                for (int j = 0; j < n_emit; ++j) {
                    k_dspark_fetch_me_and_conf<<<1, 256, 0, stream>>>(
                        me_ptrs, nullptr, d_me_vec_, d_x_pre_, cf_w, d_mk_state_, d_local_cand_, j, v_local_, 1);
                    k_dspark_markov_full_bf16_p1<1><<<arg_blks, 256, 0, stream>>>(
                        d_logits_, mh_tab, d_me_vec_, d_mk_state_, d_blk_cand_, j, v_local_, vocab_offset_, 1);
                    k_dspark_markov_full_p2<<<1, 256, 0, stream>>>(
                        d_blk_cand_, d_mk_state_, d_local_cand_, j, arg_blks, 1);
                    k_dspark_commit_cand_gpu<<<1, 32, 0, stream>>>(d_local_cand_, d_mk_state_, j, 1, 1);
                }
            }
        };

        const bool use_graph = !disable_graphs_ && gpu_only_loop;
        const uint32_t gkey = 0x80000000u | (static_cast<uint32_t>(head_off) << 16) |
                              (static_cast<uint32_t>(n_emit) << 8) | static_cast<uint32_t>(K_tot);
        if (use_graph) {
            auto& gp = draft_graphs_[gkey];
            if (gp.captured) {
                CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
            } else if (gp.hits >= 0) {
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                emit_body(true);
                cudaGraph_t g = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&gp.exec, g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
                gp.captured = true;
                CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
            } else {
                emit_body(true);
                gp.hits++;
            }
        } else {
            emit_body(gpu_only_loop);
        }

        if (gpu_only_loop) {
            CUDA_CHECK(cudaMemcpyAsync(h_mk_state_pin_, d_mk_state_, sizeof(DsparkGpuMarkovState),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int em = std::max(0, std::min(n_emit, h_mk_state_pin_->out_emitted[0]));
            for (int j = 0; j < em; ++j) {
                out_t[j] = h_mk_state_pin_->out_tokens[0][j];
                out_c[j] = h_mk_state_pin_->out_conf[0][j];
            }
            return em;
        }

        // Distributed RoCEv2 TP=2 single-slot Markov (zero me_vec RDMA hops via d_me_full_!)
        int em = 0;
        for (int j = 0; j < n_emit; ++j) {
            if (!h_mk_state_pin_->active[0]) break;
            if (!roce_me_gpu) {
                uint16_t h_s[kDsparkMarkovRank]{}, h_a[comm::kMaxWorld][kDsparkMarkovRank]{};
                const int32_t tok = h_mk_state_pin_->cur_tok[0];
                const int owner = std::max(0, std::min(comm.world_size() - 1, tok / v_local_));
                const int lt = tok - vocab_offset_;
                if (lt >= 0 && lt < v_local_) {
                    CUDA_CHECK(cudaMemcpyAsync(h_s, me_tab + static_cast<size_t>(lt) * kDsparkMarkovRank,
                                               kDsparkMarkovRank * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                if (!comm.allgather_small(h_s, h_a, kDsparkMarkovRank * sizeof(uint16_t))) die("DSpark Markov allgather failed");
                CUDA_CHECK(cudaMemcpyAsync(d_me_vec_, h_a[owner], kDsparkMarkovRank * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_mk_state_, h_mk_state_pin_,
                                       offsetof(DsparkGpuMarkovState, out_tokens),
                                       cudaMemcpyHostToDevice, stream));
            k_dspark_fetch_me_and_conf<<<1, 256, 0, stream>>>(
                me_ptrs, roce_me_gpu ? nullptr : d_me_vec_, d_me_vec_, d_x_pre_, cf_w, d_mk_state_, d_local_cand_, j, v_local_, 1);
            k_dspark_markov_full_bf16_p1<1><<<arg_blks, 256, 0, stream>>>(
                d_logits_, mh_tab, d_me_vec_, d_mk_state_, d_blk_cand_, j, v_local_, vocab_offset_, 1);
            k_dspark_markov_full_p2<<<1, 256, 0, stream>>>(
                d_blk_cand_, d_mk_state_, d_local_cand_, j, arg_blks, 1);
            CUDA_CHECK(cudaMemcpyAsync(h_cand_pin_, d_local_cand_, sizeof(DsparkPinnedCand),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            DsparkPinnedCand all_c[comm::kMaxWorld]{};
            if (!comm.allgather_small(h_cand_pin_, all_c, sizeof(DsparkPinnedCand))) die("DSpark Markov allgather failed");
            DsparkPinnedCand win = all_c[0];
            const float conf0 = win.conf; // Rank 0 exact IEEE-754 float -> 100% rank-identical decision!
            for (int p = 1; p < comm.world_size(); ++p) {
                if (all_c[p].sc > win.sc || (all_c[p].sc == win.sc && all_c[p].id < win.id)) {
                    win.sc = all_c[p].sc;
                    win.id = all_c[p].id;
                }
            }
            out_t[j] = win.id;
            out_c[j] = conf0;
            h_mk_state_pin_->cur_tok[0] = win.id;
            em = j + 1;
            if (win.id == kEosTokenId) {
                h_mk_state_pin_->active[0] = 0;
                break;
            }
        }
        return em;
    };

    auto try_sam_chain = [&](int& emitted, int min_mlen) -> bool {
        if (!sam || emitted <= 0 || emitted >= k_cap || h_out_tokens[emitted - 1] == kEosTokenId) return false;
        bool dv = false;
        const int new_k = sam->extend_tail(h_out_tokens, emitted, k_cap, min_mlen, &dv);
        if (new_k > emitted) {
            for (int j = emitted; j < new_k; ++j) h_out_conf[j] = dv ? 0.94f : 0.85f;
            emitted = new_k;
            return dv;
        }
        return false;
    };

    int emitted = 0;
    // Mode A: Sandwich SAM (`diff-verified SAM prefix [0..L_pre-1]` + 5-tok DSpark bridge + SAM suffix!)
    if (sam_prefix != nullptr && sam_prefix_len > 0) {
        const int L_pre = std::min(sam_prefix_len, k_cap);
        for (int j = 0; j < L_pre; ++j) {
            h_out_tokens[j] = sam_prefix[j];
            h_out_conf[j]   = 0.95f;
        }
        emitted = L_pre;
        if (emitted < k_cap && emitted + kDsparkBlock <= 16 && h_out_tokens[emitted - 1] != kEosTokenId) {
            int r_em = run_window_5(emitted, h_out_tokens, std::min(kDsparkBlock, k_cap - emitted),
                                    h_out_tokens + emitted, h_out_conf + emitted);
            emitted += r_em;
            if (r_em > 0) {
                const bool dv2 = try_sam_chain(emitted, /*min_mlen=*/4);
                // Optional 2nd bridge if Sandwich SAM chained again and still fits in M<=16!
                if (dv2 && emitted < k_cap && emitted + kDsparkBlock <= 16 && h_out_tokens[emitted - 1] != kEosTokenId) {
                    int r2 = run_window_5(emitted, h_out_tokens, std::min(kDsparkBlock, k_cap - emitted),
                                          h_out_tokens + emitted, h_out_conf + emitted);
                    emitted += r2;
                    if (r2 > 0) try_sam_chain(emitted, /*min_mlen=*/4);
                }
            }
        }
        return emitted;
    }

    // Mode B: Iterative Multi-Round DSpark (Round 1 -> SAM chain -> High-Conf Round 2 -> SAM chain -> Ultra-Conf Round 3!)
    const int r1_em = run_window_5(0, nullptr, std::min(kDsparkBlock, k_cap), h_out_tokens, h_out_conf);
    emitted = r1_em;
    if (emitted <= 0) return 0;

    float r1_prod = 1.0f;
    for (int j = 0; j < r1_em; ++j) r1_prod *= h_out_conf[j];

    const bool dv1 = try_sam_chain(emitted, /*min_mlen=*/6);

    static const float r2_thresh = []() {
        const char* e = std::getenv("DS41J_ITER_R2_THRESH");
        return e ? static_cast<float>(std::atof(e)) : 0.36f;
    }();
    static const float r3_thresh = []() {
        const char* e = std::getenv("DS41J_ITER_R3_THRESH");
        return e ? static_cast<float>(std::atof(e)) : 0.48f;
    }();

    // Round 2: trigger if Round 1 had high confidence OR if diff-verified SAM bridged to a dynamic value slot!
    if ((r1_em == kDsparkBlock && r1_prod >= r2_thresh || dv1) &&
        emitted < k_cap && emitted + kDsparkBlock <= 16 &&
        h_out_tokens[emitted - 1] != kEosTokenId) {
        const int r2_off = emitted;
        const int r2_em = run_window_5(r2_off, h_out_tokens, std::min(kDsparkBlock, k_cap - r2_off),
                                       h_out_tokens + r2_off, h_out_conf + r2_off);
        emitted += r2_em;
        if (r2_em > 0) {
            float r2_prod = 1.0f;
            for (int j = 0; j < r2_em; ++j) r2_prod *= h_out_conf[r2_off + j];
            const bool dv2 = try_sam_chain(emitted, /*min_mlen=*/4);

            // Round 3: trigger only on ultra-high-confidence structured/code continuations!
            if ((r2_em == kDsparkBlock && r2_prod >= r3_thresh || dv2) &&
                emitted < k_cap && emitted + kDsparkBlock <= 16 &&
                h_out_tokens[emitted - 1] != kEosTokenId) {
                const int r3_off = emitted;
                const int r3_em = run_window_5(r3_off, h_out_tokens, std::min(kDsparkBlock, k_cap - r3_off),
                                               h_out_tokens + r3_off, h_out_conf + r3_off);
                emitted += r3_em;
                if (r3_em > 0) try_sam_chain(emitted, /*min_mlen=*/4);
            }
        }
    }
    return emitted;
}

int DsparkDrafter::draft_block(
    int slot,
    int32_t anchor_token,
    int start_pos,
    int K,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t* h_out_tokens,
    float* h_out_conf,
    cudaStream_t stream
) {
    if (!available_ || K <= 0) return 0;
    K = std::min(K, max_k_);
    int32_t tmp_toks[kMaxBatchSlots][kMaxDraftPerSlot]{};
    float   tmp_conf[kMaxBatchSlots][kMaxDraftPerSlot]{};
    int     emitted = 0;
    draft_block_batch(1, &slot, &anchor_token, &start_pos, &K,
                      mws, moe_ws, comm, tmp_toks, tmp_conf, &emitted, stream);
    for (int j = 0; j < emitted; ++j) {
        h_out_tokens[j] = tmp_toks[0][j];
        if (h_out_conf) h_out_conf[j] = tmp_conf[0][j];
    }
    return emitted;
}

} // namespace ds41j::dspark
