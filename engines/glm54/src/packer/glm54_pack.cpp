// ============================================================================
// glm54_pack.cpp — Multi-Threaded Single-Pass Streaming Packer for
//                  RadixArk/GLM-5.4-NVFP4 -> rank{0..W-1}.glm54 (TP in {1,2,4})
//
// Reads all 282 HuggingFace safetensors shards ONCE across N parallel threads
// and writes 4 KiB O_DIRECT-aligned rank slabs directly via pre-computed
// pwrite() offsets (< 6 GiB peak RAM for a 466 GB model!).
// ============================================================================

#include "glm54_config.h"
#include "glm54_pack.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glm54::packer {
namespace {

static size_t align_up(size_t v, size_t a) noexcept { return (v + a - 1) & ~(a - 1); }

static uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool pwrite_all(int fd, const void* buf, size_t n, uint64_t off) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

static inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Convert non-negative float in [0, 448] to FP8 E4M3FN byte (ue4m3)
static inline uint8_t f32_to_ue4m3(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu; // max finite E4M3FN = 448.0
    // Subnormal range: v < 2^-6 = 0.015625 -> m = round(v * 2^9) in [0..7]
    if (v < 0.015625f) {
        int m = static_cast<int>(std::nearbyintf(v * 512.0f));
        if (m < 0) m = 0;
        if (m > 7) return 0x08u; // smallest normal 2^-6
        return static_cast<uint8_t>(m);
    }
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    int exp_unbiased = static_cast<int>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    int e_fp8 = exp_unbiased + 7;
    if (e_fp8 <= 0) return 0x08u;
    if (e_fp8 >= 15) {
        // Only mantissa 0..6 are finite at e=15 (mant=7 is NaN!)
        int m = static_cast<int>((mant + (1u << 19)) >> 20);
        if (m > 6) m = 6;
        return static_cast<uint8_t>((15 << 3) | m);
    }
    // Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa
    uint32_t half = 1u << 19;
    uint32_t lsb = (mant >> 20) & 1u;
    uint32_t rounded = mant + half - 1u + lsb;
    int m = static_cast<int>(rounded >> 20);
    if (m >= 8) {
        m = 0;
        ++e_fp8;
        if (e_fp8 >= 15 && m > 6) return 0x7Eu;
        if (e_fp8 > 15) return 0x7Eu;
    }
    if (e_fp8 == 15 && m > 6) m = 6;
    return static_cast<uint8_t>((e_fp8 << 3) | m);
}

static inline float ue4m3_to_f32(uint8_t b) noexcept {
    int e = (b >> 3) & 0xF;
    int m = b & 0x7;
    if (e == 0) return static_cast<float>(m) * (1.0f / 512.0f);
    return (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
}

// Quantize float -> E2M1 nibble (exact round-to-nearest-even to {0, 0.5, 1, 1.5, 2, 3, 4, 6})
static inline uint8_t f32_to_e2m1(float x) noexcept {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = std::fabs(x);
    uint8_t mag = 0u;
    if      (a <= 0.25f) mag = 0u; // 0.0
    else if (a <  0.75f) mag = 1u; // 0.5
    else if (a <= 1.25f) mag = 2u; // 1.0
    else if (a <  1.75f) mag = 3u; // 1.5
    else if (a <= 2.50f) mag = 4u; // 2.0
    else if (a <  3.50f) mag = 5u; // 3.0
    else if (a <= 5.00f) mag = 6u; // 4.0
    else                 mag = 7u; // 6.0
    return sign | mag;
}

// Quantize BF16 matrix [rows, cols] (cols % 16 == 0) into stock ModelOpt NVFP4:
//   out_w: [rows, cols/2] U8 (lo = even col, hi = odd col)
//   out_s: [rows, cols/16] F8_E4M3 (ue4m3)
//   returns global weight_scale_2 = amax / (6.0 * 448.0)
static float quantize_bf16_to_nvfp4(
    const uint16_t* src, int rows, int cols,
    uint8_t* out_w, uint8_t* out_s)
{
    float amax = 0.0f;
    const size_t total = static_cast<size_t>(rows) * cols;
    for (size_t i = 0; i < total; ++i) {
        float v = std::fabs(bf16_to_f32(src[i]));
        if (v > amax) amax = v;
    }
    const float ws2 = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1e-6f;
    const int nblk = cols / 16;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = src + static_cast<size_t>(r) * cols;
        uint8_t* wrow = out_w + static_cast<size_t>(r) * (cols / 2);
        uint8_t* srow = out_s + static_cast<size_t>(r) * nblk;
        for (int b = 0; b < nblk; ++b) {
            float vals[16];
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                vals[i] = bf16_to_f32(row[b * 16 + i]);
                float a = std::fabs(vals[i]);
                if (a > bmax) bmax = a;
            }
            uint8_t sb = f32_to_ue4m3(bmax / (6.0f * ws2));
            srow[b] = sb;
            float sc = ue4m3_to_f32(sb) * ws2;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int i = 0; i < 8; ++i) {
                uint8_t lo = f32_to_e2m1(vals[2 * i] * inv);
                uint8_t hi = f32_to_e2m1(vals[2 * i + 1] * inv);
                wrow[b * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return ws2;
}

// ============================================================================
// Lightweight Safetensors Header & Index Parser (zero external deps!)
// ============================================================================

struct StTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end   = 0;
};

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

static bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            out.push_back(s[i++]);
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
}

static bool parse_json_int(const std::string& s, size_t& i, uint64_t& out) {
    skip_ws(s, i);
    if (i >= s.size() || (s[i] < '0' || s[i] > '9')) return false;
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    out = v;
    return true;
}

static void skip_json_val(const std::string& s, size_t& i);
static void skip_json_obj(const std::string& s, size_t& i) {
    int depth = 0;
    bool in_str = false;
    while (i < s.size()) {
        char c = s[i++];
        if (in_str) {
            if (c == '\\' && i < s.size()) ++i;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') { if (--depth == 0) break; }
        }
    }
}
static void skip_json_val(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '{' || s[i] == '[') { skip_json_obj(s, i); return; }
    if (s[i] == '"') { std::string tmp; parse_json_str(s, i, tmp); return; }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}

static bool parse_index_weight_map(
    const std::string& path,
    std::unordered_map<std::string, std::string>& weight_map,
    std::vector<std::string>& unique_shards)
{
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = s.find("\"weight_map\"");
    if (pos == std::string::npos) return false;
    pos = s.find('{', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    std::unordered_map<std::string, bool> seen;
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] == '}') break;
        if (s[pos] == ',') { ++pos; continue; }
        std::string k, v;
        if (!parse_json_str(s, pos, k)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
        if (!parse_json_str(s, pos, v)) return false;
        weight_map[k] = v;
        if (!seen[v]) { seen[v] = true; unique_shards.push_back(v); }
    }
    std::sort(unique_shards.begin(), unique_shards.end());
    return !weight_map.empty();
}

static bool read_safetensors_header(
    int fd,
    uint64_t& data_base,
    std::unordered_map<std::string, StTensorMeta>& metas)
{
    uint64_t hlen = 0;
    if (!pread_all(fd, &hlen, 8, 0) || hlen == 0 || hlen > (128ULL << 20)) return false;
    std::string hdr(hlen, '\0');
    if (!pread_all(fd, hdr.data(), hlen, 8)) return false;
    data_base = 8 + hlen;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return false;
    const uint64_t payload = static_cast<uint64_t>(st.st_size) - data_base;

    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') break;
        if (hdr[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_json_str(hdr, i, k)) return false;
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') return false;
        ++i;
        skip_ws(hdr, i);
        if (k == "__metadata__") {
            skip_json_val(hdr, i);
            continue;
        }
        if (i >= hdr.size() || hdr[i] != '{') return false;
        ++i;
        StTensorMeta m{};
        while (i < hdr.size()) {
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') { ++i; break; }
            if (hdr[i] == ',') { ++i; continue; }
            std::string fk;
            if (!parse_json_str(hdr, i, fk)) return false;
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ':') return false;
            ++i;
            skip_ws(hdr, i);
            if (fk == "dtype") {
                if (!parse_json_str(hdr, i, m.dtype)) return false;
            } else if (fk == "shape") {
                if (hdr[i] != '[') return false;
                ++i;
                while (i < hdr.size()) {
                    skip_ws(hdr, i);
                    if (hdr[i] == ']') { ++i; break; }
                    if (hdr[i] == ',') { ++i; continue; }
                    uint64_t d = 0;
                    if (!parse_json_int(hdr, i, d)) return false;
                    m.shape.push_back(static_cast<int64_t>(d));
                }
            } else if (fk == "data_offsets") {
                if (hdr[i] != '[') return false;
                ++i;
                if (!parse_json_int(hdr, i, m.off_begin)) return false;
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
                if (!parse_json_int(hdr, i, m.off_end)) return false;
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ']') ++i;
            } else {
                skip_json_val(hdr, i);
            }
        }
        if (m.off_end < m.off_begin || m.off_end > payload) {
            std::fprintf(stderr, "ERR: %s ends past the end of the file (incomplete download?)\n", k.c_str());
            return false;
        }
        metas.emplace(std::move(k), std::move(m));
    }
    return true;
}

// ============================================================================
// Rank File Manifest (Deterministic Pre-Computed 4KiB-Aligned Offsets)
// ============================================================================

struct RankPackFile {
    int      rank = 0;
    TpLayout tp{};
    int      fd   = -1;
    std::string path;
    std::vector<PackEntry> entries;
    std::unordered_map<std::string, size_t> name_to_idx;
    uint64_t data_offset = 0;
    uint64_t total_bytes = 0;
    uint32_t flags = 0;

    void add_entry(const std::string& name, uint64_t nbytes, TensorDtype dt,
                   uint32_t d0, uint32_t d1 = 0, uint32_t d2 = 0, uint32_t d3 = 0) {
        PackEntry e{};
        std::strncpy(e.name, name.c_str(), sizeof(e.name) - 1);
        e.nbytes = nbytes;
        e.dtype = static_cast<uint32_t>(dt);
        e.ndim = (d3 ? 4u : (d2 ? 3u : (d1 ? 2u : 1u)));
        e.shape[0] = d0; e.shape[1] = d1; e.shape[2] = d2; e.shape[3] = d3;
        name_to_idx[name] = entries.size();
        entries.push_back(e);
    }

    void finalize_layout() {
        const size_t table_bytes = entries.size() * sizeof(PackEntry);
        data_offset = align_up(sizeof(PackHeader) + table_bytes, kPackAlign);
        uint64_t cur = data_offset;
        for (auto& e : entries) {
            e.offset = cur;
            cur = align_up(cur + e.nbytes, kPackAlign);
        }
        total_bytes = cur;
    }

    const PackEntry* find(const std::string& name) const {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end()) return nullptr;
        return &entries[it->second];
    }
};

static void build_rank_manifest(RankPackFile& rf, bool include_mtp, bool mtp_nvfp4, bool include_vision) {
    const TpLayout& tp = rf.tp;
    rf.flags = 0u;
    if (include_mtp) {
        rf.flags |= kPackFlagHasMtp;
        if (mtp_nvfp4) rf.flags |= kPackFlagMtpNvfp4;
    }
    if (include_vision && rf.rank == 0) {
        rf.flags |= kPackFlagHasVision;
    }

    // Global tensors
    rf.add_entry("embed_tokens", static_cast<uint64_t>(tp.vocab_count) * kHiddenSize * 2, kDtypeBF16,
                 tp.vocab_count, kHiddenSize);
    rf.add_entry("final_norm", static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
    rf.add_entry("lm_head", static_cast<uint64_t>(tp.vocab_count) * kHiddenSize * 2, kDtypeBF16,
                 tp.vocab_count, kHiddenSize);
    rf.add_entry("loop_gate.0.w", static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
    rf.add_entry("loop_gate.1.w", static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
    rf.add_entry("loop_gate.b",   static_cast<uint64_t>(kLoopCycles) * 4, kDtypeFP32, kLoopCycles);

    auto add_layer_common = [&](const std::string& pfx, int L) {
        rf.add_entry(pfx + ".in_norm",   static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
        rf.add_entry(pfx + ".post_norm", static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
        rf.add_entry(pfx + ".qkv_a_w",   static_cast<uint64_t>(tp.qkv_a_count) * kHiddenSize * 2, kDtypeBF16,
                     tp.qkv_a_count, kHiddenSize);
        rf.add_entry(pfx + ".q_a_norm",  static_cast<uint64_t>(kQLoraRank) * 2, kDtypeBF16, kQLoraRank);
        rf.add_entry(pfx + ".kv_a_norm", static_cast<uint64_t>(kKvLoraRank) * 2, kDtypeBF16, kKvLoraRank);
        rf.add_entry(pfx + ".q_b_w",     static_cast<uint64_t>(tp.heads_count) * kQkHeadDim * kQLoraRank * 2, kDtypeBF16,
                     tp.heads_count * kQkHeadDim, kQLoraRank);
        rf.add_entry(pfx + ".w_uk",      static_cast<uint64_t>(tp.heads_count) * kQkNopeHeadDim * kKvLoraRank * 2, kDtypeBF16,
                     tp.heads_count, kQkNopeHeadDim, kKvLoraRank);
        rf.add_entry(pfx + ".w_uv",      static_cast<uint64_t>(tp.heads_count) * kVHeadDim * kKvLoraRank * 2, kDtypeBF16,
                     tp.heads_count, kVHeadDim, kKvLoraRank);
        rf.add_entry(pfx + ".o_proj_w",  static_cast<uint64_t>(kHiddenSize) * tp.heads_count * kVHeadDim * 2, kDtypeBF16,
                     kHiddenSize, tp.heads_count * kVHeadDim);
        if (is_full_indexer_layer(L)) {
            rf.add_entry(pfx + ".idx_wq_b",  static_cast<uint64_t>(kIndexNumHeads) * kIndexHeadDim * kQLoraRank * 2, kDtypeBF16,
                         kIndexNumHeads * kIndexHeadDim, kQLoraRank);
            rf.add_entry(pfx + ".idx_wk",    static_cast<uint64_t>(kIndexHeadDim) * kHiddenSize * 2, kDtypeBF16,
                         kIndexHeadDim, kHiddenSize);
            rf.add_entry(pfx + ".idx_kn_w",  static_cast<uint64_t>(kIndexHeadDim) * 4, kDtypeFP32, kIndexHeadDim);
            rf.add_entry(pfx + ".idx_kn_b",  static_cast<uint64_t>(kIndexHeadDim) * 4, kDtypeFP32, kIndexHeadDim);
            rf.add_entry(pfx + ".idx_wproj", static_cast<uint64_t>(kIndexNumHeads) * kHiddenSize * 2, kDtypeBF16,
                         kIndexNumHeads, kHiddenSize);
        }
    };

    auto add_moe_block = [&](const std::string& pfx, bool is_nvfp4) {
        rf.add_entry(pfx + ".router_w",     static_cast<uint64_t>(kNumRoutedExperts) * kHiddenSize * 2, kDtypeBF16,
                     kNumRoutedExperts, kHiddenSize);
        rf.add_entry(pfx + ".router_bias",  static_cast<uint64_t>(kNumRoutedExperts) * 4, kDtypeFP32, kNumRoutedExperts);
        rf.add_entry(pfx + ".sh_gate_up_w", static_cast<uint64_t>(2 * tp.moe_i_count) * kHiddenSize * 2, kDtypeBF16,
                     2 * tp.moe_i_count, kHiddenSize);
        rf.add_entry(pfx + ".sh_down_w",    static_cast<uint64_t>(kHiddenSize) * tp.moe_i_count * 2, kDtypeBF16,
                     kHiddenSize, tp.moe_i_count);
        if (is_nvfp4) {
            rf.add_entry(pfx + ".exp_gate_w",  static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * (kHiddenSize / 2),
                         kDtypeU8, kNumRoutedExperts, tp.moe_i_count, kHiddenSize / 2);
            rf.add_entry(pfx + ".exp_gate_s",  static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * (kHiddenSize / 16),
                         kDtypeFP8E4M3, kNumRoutedExperts, tp.moe_i_count, kHiddenSize / 16);
            rf.add_entry(pfx + ".exp_up_w",    static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * (kHiddenSize / 2),
                         kDtypeU8, kNumRoutedExperts, tp.moe_i_count, kHiddenSize / 2);
            rf.add_entry(pfx + ".exp_up_s",    static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * (kHiddenSize / 16),
                         kDtypeFP8E4M3, kNumRoutedExperts, tp.moe_i_count, kHiddenSize / 16);
            rf.add_entry(pfx + ".exp_dn_w",    static_cast<uint64_t>(kNumRoutedExperts) * kHiddenSize * (tp.moe_i_count / 2),
                         kDtypeU8, kNumRoutedExperts, kHiddenSize, tp.moe_i_count / 2);
            rf.add_entry(pfx + ".exp_dn_s",    static_cast<uint64_t>(kNumRoutedExperts) * kHiddenSize * (tp.moe_i_count / 16),
                         kDtypeFP8E4M3, kNumRoutedExperts, kHiddenSize, tp.moe_i_count / 16);
            rf.add_entry(pfx + ".exp_scales2", static_cast<uint64_t>(kNumRoutedExperts) * 6 * 4,
                         kDtypeFP32, kNumRoutedExperts, 6);
        } else {
            rf.add_entry(pfx + ".exp_gate_bf16", static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * kHiddenSize * 2,
                         kDtypeBF16, kNumRoutedExperts, tp.moe_i_count, kHiddenSize);
            rf.add_entry(pfx + ".exp_up_bf16",   static_cast<uint64_t>(kNumRoutedExperts) * tp.moe_i_count * kHiddenSize * 2,
                         kDtypeBF16, kNumRoutedExperts, tp.moe_i_count, kHiddenSize);
            rf.add_entry(pfx + ".exp_dn_bf16",   static_cast<uint64_t>(kNumRoutedExperts) * kHiddenSize * tp.moe_i_count * 2,
                         kDtypeBF16, kNumRoutedExperts, kHiddenSize, tp.moe_i_count);
        }
    };

    for (int L = 0; L < kNumPhysicalLayers; ++L) {
        std::string pfx = "L" + std::to_string(L);
        add_layer_common(pfx, L);
        if (is_dense_layer(L)) {
            rf.add_entry(pfx + ".dense_gate_up_w", static_cast<uint64_t>(2 * tp.dense_i_count) * kHiddenSize * 2,
                         kDtypeBF16, 2 * tp.dense_i_count, kHiddenSize);
            rf.add_entry(pfx + ".dense_down_w", static_cast<uint64_t>(kHiddenSize) * tp.dense_i_count * 2,
                         kDtypeBF16, kHiddenSize, tp.dense_i_count);
        } else {
            add_moe_block(pfx, true);
        }
    }

    if (include_mtp) {
        rf.add_entry("mtp.enorm",       static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
        rf.add_entry("mtp.hnorm",       static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
        rf.add_entry("mtp.shared_norm", static_cast<uint64_t>(kHiddenSize) * 2, kDtypeBF16, kHiddenSize);
        rf.add_entry("mtp.eh_proj_w",   static_cast<uint64_t>(tp.eh_count) * (2 * kHiddenSize) * 2, kDtypeBF16,
                     tp.eh_count, 2 * kHiddenSize);
        add_layer_common("mtp", kMtpLayerIdx);
        add_moe_block("mtp", mtp_nvfp4);
    }

    if (include_vision && rf.rank == 0) {
        const uint64_t patch_in = 3ULL * kVisTemporalPatch * kVisPatchSize * kVisPatchSize; // 1176
        rf.add_entry("vis.patch_w", static_cast<uint64_t>(kVisHiddenSize) * patch_in * 2, kDtypeBF16, kVisHiddenSize, patch_in);
        rf.add_entry("vis.patch_b", static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
        for (int b = 0; b < kVisDepth; ++b) {
            std::string bp = "vis.b" + std::to_string(b);
            rf.add_entry(bp + ".norm1",  static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
            rf.add_entry(bp + ".qkv_w",  static_cast<uint64_t>(3 * kVisHiddenSize) * kVisHiddenSize * 2, kDtypeBF16, 3 * kVisHiddenSize, kVisHiddenSize);
            rf.add_entry(bp + ".qkv_b",  static_cast<uint64_t>(3 * kVisHiddenSize) * 2, kDtypeBF16, 3 * kVisHiddenSize);
            rf.add_entry(bp + ".q_norm", static_cast<uint64_t>(kVisHeadDim) * 2, kDtypeBF16, kVisHeadDim);
            rf.add_entry(bp + ".k_norm", static_cast<uint64_t>(kVisHeadDim) * 2, kDtypeBF16, kVisHeadDim);
            rf.add_entry(bp + ".proj_w", static_cast<uint64_t>(kVisHiddenSize) * kVisHiddenSize * 2, kDtypeBF16, kVisHiddenSize, kVisHiddenSize);
            rf.add_entry(bp + ".proj_b", static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
            rf.add_entry(bp + ".norm2",  static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
            rf.add_entry(bp + ".gate_w", static_cast<uint64_t>(kVisInterSize) * kVisHiddenSize * 2, kDtypeBF16, kVisInterSize, kVisHiddenSize);
            rf.add_entry(bp + ".gate_b", static_cast<uint64_t>(kVisInterSize) * 2, kDtypeBF16, kVisInterSize);
            rf.add_entry(bp + ".up_w",   static_cast<uint64_t>(kVisInterSize) * kVisHiddenSize * 2, kDtypeBF16, kVisInterSize, kVisHiddenSize);
            rf.add_entry(bp + ".up_b",   static_cast<uint64_t>(kVisInterSize) * 2, kDtypeBF16, kVisInterSize);
            rf.add_entry(bp + ".down_w", static_cast<uint64_t>(kVisHiddenSize) * kVisInterSize * 2, kDtypeBF16, kVisHiddenSize, kVisInterSize);
            rf.add_entry(bp + ".down_b", static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
        }
        rf.add_entry("vis.post_norm", static_cast<uint64_t>(kVisHiddenSize) * 2, kDtypeBF16, kVisHiddenSize);
        rf.add_entry("vis.ds_w",      static_cast<uint64_t>(kVisOutHidden) * kVisHiddenSize * 4 * 2, kDtypeBF16, kVisOutHidden, kVisHiddenSize * 4);
        rf.add_entry("vis.ds_b",      static_cast<uint64_t>(kVisOutHidden) * 2, kDtypeBF16, kVisOutHidden);
        rf.add_entry("vis.m_proj_w",  static_cast<uint64_t>(kVisOutHidden) * kVisOutHidden * 2, kDtypeBF16, kVisOutHidden, kVisOutHidden);
        rf.add_entry("vis.m_norm_w",  static_cast<uint64_t>(kVisOutHidden) * 2, kDtypeBF16, kVisOutHidden);
        rf.add_entry("vis.m_norm_b",  static_cast<uint64_t>(kVisOutHidden) * 2, kDtypeBF16, kVisOutHidden);
        rf.add_entry("vis.m_gate_w",  static_cast<uint64_t>(kVisProjInter) * kVisOutHidden * 2, kDtypeBF16, kVisProjInter, kVisOutHidden);
        rf.add_entry("vis.m_up_w",    static_cast<uint64_t>(kVisProjInter) * kVisOutHidden * 2, kDtypeBF16, kVisProjInter, kVisOutHidden);
        rf.add_entry("vis.m_down_w",  static_cast<uint64_t>(kVisOutHidden) * kVisProjInter * 2, kDtypeBF16, kVisOutHidden, kVisProjInter);
    }

    rf.finalize_layout();
}

// Helper to write column-sliced 2D matrix [rows, full_cols] -> [rows, slice_cols] (elem_bytes per col element)
static bool write_col_slice(
    int dst_fd, uint64_t dst_off,
    const uint8_t* src, int rows, int full_cols, int col_start, int slice_cols, size_t elem_bytes)
{
    const size_t src_stride = static_cast<size_t>(full_cols) * elem_bytes;
    const size_t dst_stride = static_cast<size_t>(slice_cols) * elem_bytes;
    const size_t col_off    = static_cast<size_t>(col_start) * elem_bytes;
    std::vector<uint8_t> tmp(static_cast<size_t>(rows) * dst_stride);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(tmp.data() + static_cast<size_t>(r) * dst_stride,
                    src + static_cast<size_t>(r) * src_stride + col_off,
                    dst_stride);
    }
    return pwrite_all(dst_fd, tmp.data(), tmp.size(), dst_off);
}

static void convert_to_f32(const uint8_t* raw, const std::string& dtype, size_t count, std::vector<float>& out) {
    out.resize(count);
    if (dtype == "F32") {
        std::memcpy(out.data(), raw, count * 4);
    } else if (dtype == "BF16") {
        const auto* b = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(b[i]);
    } else {
        std::fill(out.begin(), out.end(), 0.0f);
    }
}

static bool dispatch_tensor(
    const std::string& name,
    const StTensorMeta& meta,
    const uint8_t* raw,
    std::vector<RankPackFile>& ranks,
    bool include_mtp,
    bool mtp_nvfp4,
    bool include_vision,
    std::atomic<uint64_t>& handled_count)
{
    auto write_replicated = [&](const std::string& key, const void* ptr, size_t nbytes, uint64_t sub_off = 0) -> bool {
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(key);
            if (!e) return false;
            if (!pwrite_all(rf.fd, ptr, nbytes, e->offset + sub_off)) return false;
        }
        return true;
    };

    // 1. Top-level global tensors
    if (name == "model.language_model.embed_tokens.weight" || name == "lm_head.weight") {
        const std::string dst = (name == "lm_head.weight") ? "lm_head" : "embed_tokens";
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(dst);
            if (!e) return false;
            const size_t row_bytes = static_cast<size_t>(kHiddenSize) * 2;
            const uint8_t* src = raw + static_cast<size_t>(rf.tp.vocab_start) * row_bytes;
            if (!pwrite_all(rf.fd, src, static_cast<size_t>(rf.tp.vocab_count) * row_bytes, e->offset)) return false;
        }
        ++handled_count;
        return true;
    }
    if (name == "model.language_model.norm.weight") {
        ++handled_count;
        return write_replicated("final_norm", raw, static_cast<size_t>(kHiddenSize) * 2);
    }
    if (name == "loop_region_gate_1_0.weight" || name == "loop_region_gate_1_1.weight") {
        const std::string key = (name.find("_1_0.") != std::string::npos) ? "loop_gate.0.w" : "loop_gate.1.w";
        ++handled_count;
        return write_replicated(key, raw, static_cast<size_t>(kHiddenSize) * 2);
    }
    if (name == "loop_region_gate_1_0.bias" || name == "loop_region_gate_1_1.bias") {
        const uint64_t sub = (name.find("_1_0.") != std::string::npos) ? 0ULL : 4ULL;
        std::vector<float> f;
        convert_to_f32(raw, meta.dtype, 1, f);
        ++handled_count;
        return write_replicated("loop_gate.b", f.data(), 4, sub);
    }

    // 2. Vision encoder tensors (Rank 0 only)
    if (name.rfind("model.visual.", 0) == 0) {
        ++handled_count;
        if (!include_vision) return true;
        RankPackFile* r0 = nullptr;
        for (auto& rf : ranks) if (rf.rank == 0) { r0 = &rf; break; }
        if (!r0) return true;

        std::string sub = name.substr(13); // after "model.visual."
        std::string dst;
        if      (sub == "patch_embed.proj.weight") dst = "vis.patch_w";
        else if (sub == "patch_embed.proj.bias")   dst = "vis.patch_b";
        else if (sub == "post_layernorm.weight")   dst = "vis.post_norm";
        else if (sub == "downsample.weight")       dst = "vis.ds_w";
        else if (sub == "downsample.bias")         dst = "vis.ds_b";
        else if (sub == "merger.proj.weight")      dst = "vis.m_proj_w";
        else if (sub == "merger.post_projection_norm.weight") dst = "vis.m_norm_w";
        else if (sub == "merger.post_projection_norm.bias")   dst = "vis.m_norm_b";
        else if (sub == "merger.gate_proj.weight") dst = "vis.m_gate_w";
        else if (sub == "merger.up_proj.weight")   dst = "vis.m_up_w";
        else if (sub == "merger.down_proj.weight") dst = "vis.m_down_w";
        else if (sub.rfind("blocks.", 0) == 0) {
            size_t dot = sub.find('.', 7);
            if (dot == std::string::npos) return false;
            std::string bid = sub.substr(7, dot - 7);
            std::string tail = sub.substr(dot + 1);
            std::string bp = "vis.b" + bid;
            if      (tail == "norm1.weight")          dst = bp + ".norm1";
            else if (tail == "attn.qkv.weight")       dst = bp + ".qkv_w";
            else if (tail == "attn.qkv.bias")         dst = bp + ".qkv_b";
            else if (tail == "attn.q_norm.weight")    dst = bp + ".q_norm";
            else if (tail == "attn.k_norm.weight")    dst = bp + ".k_norm";
            else if (tail == "attn.proj.weight")      dst = bp + ".proj_w";
            else if (tail == "attn.proj.bias")        dst = bp + ".proj_b";
            else if (tail == "norm2.weight")          dst = bp + ".norm2";
            else if (tail == "mlp.gate_proj.weight")  dst = bp + ".gate_w";
            else if (tail == "mlp.gate_proj.bias")    dst = bp + ".gate_b";
            else if (tail == "mlp.up_proj.weight")    dst = bp + ".up_w";
            else if (tail == "mlp.up_proj.bias")      dst = bp + ".up_b";
            else if (tail == "mlp.down_proj.weight")  dst = bp + ".down_w";
            else if (tail == "mlp.down_proj.bias")    dst = bp + ".down_b";
            else { std::fprintf(stderr, "WARN: unmapped visual key %s\n", name.c_str()); return true; }
        } else {
            std::fprintf(stderr, "WARN: unmapped visual key %s\n", name.c_str());
            return true;
        }
        const PackEntry* e = r0->find(dst);
        if (!e) { std::fprintf(stderr, "ERR: missing vis entry %s\n", dst.c_str()); return false; }
        const size_t nbytes = static_cast<size_t>(meta.off_end - meta.off_begin);
        if (nbytes != e->nbytes) {
            std::fprintf(stderr, "ERR: vis size mismatch %s (%zu vs %llu)\n",
                         dst.c_str(), nbytes, (unsigned long long)e->nbytes);
            return false;
        }
        return pwrite_all(r0->fd, raw, nbytes, e->offset);
    }

    // 3. Language model decoder layers (0..77) + MTP layer (78)
    const std::string l_prefix = "model.language_model.layers.";
    if (name.rfind(l_prefix, 0) != 0) {
        std::fprintf(stderr, "WARN: skipping unknown tensor %s\n", name.c_str());
        return true;
    }
    size_t pos = l_prefix.size();
    size_t dot = name.find('.', pos);
    if (dot == std::string::npos) return false;
    int L = std::atoi(name.substr(pos, dot - pos).c_str());
    std::string tail = name.substr(dot + 1);
    if (L == kMtpLayerIdx && !include_mtp) { ++handled_count; return true; }
    if (L < 0 || L > kMtpLayerIdx) return false;

    const std::string pfx = (L == kMtpLayerIdx) ? "mtp" : ("L" + std::to_string(L));

    // MTP-only special keys
    if (L == kMtpLayerIdx) {
        if (tail == "enorm.weight")           { ++handled_count; return write_replicated("mtp.enorm", raw, static_cast<size_t>(kHiddenSize) * 2); }
        if (tail == "hnorm.weight")           { ++handled_count; return write_replicated("mtp.hnorm", raw, static_cast<size_t>(kHiddenSize) * 2); }
        if (tail == "shared_head.norm.weight"){ ++handled_count; return write_replicated("mtp.shared_norm", raw, static_cast<size_t>(kHiddenSize) * 2); }
        if (tail == "eh_proj.weight") {
            const size_t row_bytes = static_cast<size_t>(2 * kHiddenSize) * 2;
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find("mtp.eh_proj_w");
                if (!e) return false;
                if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.eh_start) * row_bytes,
                                static_cast<size_t>(rf.tp.eh_count) * row_bytes, e->offset)) return false;
            }
            ++handled_count;
            return true;
        }
    }

    // Layer norms
    if (tail == "input_layernorm.weight") {
        ++handled_count;
        return write_replicated(pfx + ".in_norm", raw, static_cast<size_t>(kHiddenSize) * 2);
    }
    if (tail == "post_attention_layernorm.weight") {
        ++handled_count;
        return write_replicated(pfx + ".post_norm", raw, static_cast<size_t>(kHiddenSize) * 2);
    }

    // Fused TP row-sharded qkv_a_w: [q_a(0..2047); kv_a(2048..2623)]
    if (tail == "self_attn.q_a_proj.weight" || tail == "self_attn.kv_a_proj_with_mqa.weight") {
        const int src_gstart = (tail == "self_attn.q_a_proj.weight") ? 0 : kQLoraRank;
        const int src_rows   = (tail == "self_attn.q_a_proj.weight") ? kQLoraRank : kKvCompDim;
        const int src_gend   = src_gstart + src_rows;
        const size_t row_bytes = static_cast<size_t>(kHiddenSize) * 2;
        for (auto& rf : ranks) {
            const int r_lo = rf.tp.qkv_a_start;
            const int r_hi = r_lo + rf.tp.qkv_a_count;
            const int ov_lo = std::max(src_gstart, r_lo);
            const int ov_hi = std::min(src_gend, r_hi);
            if (ov_lo < ov_hi) {
                const PackEntry* e = rf.find(pfx + ".qkv_a_w");
                if (!e) return false;
                const uint8_t* sptr = raw + static_cast<size_t>(ov_lo - src_gstart) * row_bytes;
                const uint64_t doff = e->offset + static_cast<uint64_t>(ov_lo - r_lo) * row_bytes;
                if (!pwrite_all(rf.fd, sptr, static_cast<size_t>(ov_hi - ov_lo) * row_bytes, doff)) return false;
            }
        }
        ++handled_count;
        return true;
    }

    if (tail == "self_attn.q_a_layernorm.weight") {
        ++handled_count;
        return write_replicated(pfx + ".q_a_norm", raw, static_cast<size_t>(kQLoraRank) * 2);
    }
    if (tail == "self_attn.kv_a_layernorm.weight") {
        ++handled_count;
        return write_replicated(pfx + ".kv_a_norm", raw, static_cast<size_t>(kKvLoraRank) * 2);
    }
    if (tail == "self_attn.q_b_proj.weight") {
        const size_t head_bytes = static_cast<size_t>(kQkHeadDim) * kQLoraRank * 2;
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(pfx + ".q_b_w");
            if (!e) return false;
            if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.heads_start) * head_bytes,
                            static_cast<size_t>(rf.tp.heads_count) * head_bytes, e->offset)) return false;
        }
        ++handled_count;
        return true;
    }
    if (tail == "self_attn.kv_b_proj.weight") {
        // [64 heads, (192 nope + 256 v), 512] -> split per rank into w_uk[H_r, 192, 512] + w_uv[H_r, 256, 512]
        const size_t uk_hb = static_cast<size_t>(kQkNopeHeadDim) * kKvLoraRank * 2;
        const size_t uv_hb = static_cast<size_t>(kVHeadDim) * kKvLoraRank * 2;
        const size_t full_hb = uk_hb + uv_hb;
        for (auto& rf : ranks) {
            const PackEntry* e_uk = rf.find(pfx + ".w_uk");
            const PackEntry* e_uv = rf.find(pfx + ".w_uv");
            if (!e_uk || !e_uv) return false;
            std::vector<uint8_t> uk_buf(static_cast<size_t>(rf.tp.heads_count) * uk_hb);
            std::vector<uint8_t> uv_buf(static_cast<size_t>(rf.tp.heads_count) * uv_hb);
            for (int h = 0; h < rf.tp.heads_count; ++h) {
                const uint8_t* hsrc = raw + static_cast<size_t>(rf.tp.heads_start + h) * full_hb;
                std::memcpy(uk_buf.data() + static_cast<size_t>(h) * uk_hb, hsrc, uk_hb);
                std::memcpy(uv_buf.data() + static_cast<size_t>(h) * uv_hb, hsrc + uk_hb, uv_hb);
            }
            if (!pwrite_all(rf.fd, uk_buf.data(), uk_buf.size(), e_uk->offset)) return false;
            if (!pwrite_all(rf.fd, uv_buf.data(), uv_buf.size(), e_uv->offset)) return false;
        }
        ++handled_count;
        return true;
    }
    if (tail == "self_attn.o_proj.weight") {
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(pfx + ".o_proj_w");
            if (!e) return false;
            if (!write_col_slice(rf.fd, e->offset, raw, kHiddenSize, kNumHeads * kVHeadDim,
                                 rf.tp.heads_start * kVHeadDim, rf.tp.heads_count * kVHeadDim, 2)) return false;
        }
        ++handled_count;
        return true;
    }

    // Indexer tensors (only full indexer layers)
    if (tail == "self_attn.indexer.wq_b.weight") {
        ++handled_count;
        return write_replicated(pfx + ".idx_wq_b", raw, static_cast<size_t>(kIndexNumHeads) * kIndexHeadDim * kQLoraRank * 2);
    }
    if (tail == "self_attn.indexer.wk.weight") {
        ++handled_count;
        return write_replicated(pfx + ".idx_wk", raw, static_cast<size_t>(kIndexHeadDim) * kHiddenSize * 2);
    }
    if (tail == "self_attn.indexer.k_norm.weight" || tail == "self_attn.indexer.k_norm.bias") {
        std::vector<float> f;
        convert_to_f32(raw, meta.dtype, kIndexHeadDim, f);
        const std::string key = (tail.back() == 't') ? (pfx + ".idx_kn_w") : (pfx + ".idx_kn_b");
        ++handled_count;
        return write_replicated(key, f.data(), static_cast<size_t>(kIndexHeadDim) * 4);
    }
    if (tail == "self_attn.indexer.weights_proj.weight") {
        ++handled_count;
        return write_replicated(pfx + ".idx_wproj", raw, static_cast<size_t>(kIndexNumHeads) * kHiddenSize * 2);
    }

    // Dense MLP (layers 0..2)
    if (is_dense_layer(L)) {
        if (tail == "mlp.gate_proj.weight" || tail == "mlp.up_proj.weight") {
            const bool is_up = (tail == "mlp.up_proj.weight");
            const size_t row_bytes = static_cast<size_t>(kHiddenSize) * 2;
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(pfx + ".dense_gate_up_w");
                if (!e) return false;
                const uint64_t sub = is_up ? static_cast<uint64_t>(rf.tp.dense_i_count) * row_bytes : 0ULL;
                if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.dense_i_start) * row_bytes,
                                static_cast<size_t>(rf.tp.dense_i_count) * row_bytes, e->offset + sub)) return false;
            }
            ++handled_count;
            return true;
        }
        if (tail == "mlp.down_proj.weight") {
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(pfx + ".dense_down_w");
                if (!e) return false;
                if (!write_col_slice(rf.fd, e->offset, raw, kHiddenSize, kDenseInterSize,
                                     rf.tp.dense_i_start, rf.tp.dense_i_count, 2)) return false;
            }
            ++handled_count;
            return true;
        }
    }

    // Sparse MoE (layers 3..77 + MTP 78)
    if (tail == "mlp.gate.weight") {
        ++handled_count;
        return write_replicated(pfx + ".router_w", raw, static_cast<size_t>(kNumRoutedExperts) * kHiddenSize * 2);
    }
    if (tail == "mlp.gate.e_score_correction_bias") {
        std::vector<float> f;
        convert_to_f32(raw, meta.dtype, kNumRoutedExperts, f);
        ++handled_count;
        return write_replicated(pfx + ".router_bias", f.data(), static_cast<size_t>(kNumRoutedExperts) * 4);
    }
    if (tail == "mlp.shared_experts.gate_proj.weight" || tail == "mlp.shared_experts.up_proj.weight") {
        const bool is_up = (tail.find("up_proj") != std::string::npos);
        const size_t row_bytes = static_cast<size_t>(kHiddenSize) * 2;
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(pfx + ".sh_gate_up_w");
            if (!e) return false;
            const uint64_t sub = is_up ? static_cast<uint64_t>(rf.tp.moe_i_count) * row_bytes : 0ULL;
            if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.moe_i_start) * row_bytes,
                            static_cast<size_t>(rf.tp.moe_i_count) * row_bytes, e->offset + sub)) return false;
        }
        ++handled_count;
        return true;
    }
    if (tail == "mlp.shared_experts.down_proj.weight") {
        for (auto& rf : ranks) {
            const PackEntry* e = rf.find(pfx + ".sh_down_w");
            if (!e) return false;
            if (!write_col_slice(rf.fd, e->offset, raw, kHiddenSize, kMoeInterSize,
                                 rf.tp.moe_i_start, rf.tp.moe_i_count, 2)) return false;
        }
        ++handled_count;
        return true;
    }

    // Routed experts: mlp.experts.{E}.{gate_proj|up_proj|down_proj}.{weight|weight_scale|weight_scale_2|input_scale}
    const std::string epfx = "mlp.experts.";
    if (tail.rfind(epfx, 0) == 0) {
        size_t edot = tail.find('.', epfx.size());
        if (edot == std::string::npos) return false;
        int E = std::atoi(tail.substr(epfx.size(), edot - epfx.size()).c_str());
        if (E < 0 || E >= kNumRoutedExperts) return false;
        std::string etail = tail.substr(edot + 1);

        // MTP Layer 78 BF16 routed experts -> optional on-the-fly NVFP4 quantization!
        if (L == kMtpLayerIdx && meta.dtype == "BF16") {
            if (mtp_nvfp4) {
                const auto* bf = reinterpret_cast<const uint16_t*>(raw);
                if (etail == "gate_proj.weight" || etail == "up_proj.weight") {
                    const bool is_up = (etail[0] == 'u');
                    std::vector<uint8_t> qw(static_cast<size_t>(kMoeInterSize) * (kHiddenSize / 2));
                    std::vector<uint8_t> qs(static_cast<size_t>(kMoeInterSize) * (kHiddenSize / 16));
                    float ws2 = quantize_bf16_to_nvfp4(bf, kMoeInterSize, kHiddenSize, qw.data(), qs.data());
                    float pair_s2[2] = {ws2, 0.0f}; // input_scale = 0 -> dynamic per-row scale
                    const std::string kw = is_up ? "mtp.exp_up_w" : "mtp.exp_gate_w";
                    const std::string ks = is_up ? "mtp.exp_up_s" : "mtp.exp_gate_s";
                    const uint64_t s2_slot = is_up ? 2ULL : 0ULL;
                    for (auto& rf : ranks) {
                        const PackEntry* ew = rf.find(kw);
                        const PackEntry* es = rf.find(ks);
                        const PackEntry* e2 = rf.find("mtp.exp_scales2");
                        if (!ew || !es || !e2) return false;
                        const size_t w_rb = kHiddenSize / 2;
                        const size_t s_rb = kHiddenSize / 16;
                        const size_t exp_wb = static_cast<size_t>(rf.tp.moe_i_count) * w_rb;
                        const size_t exp_sb = static_cast<size_t>(rf.tp.moe_i_count) * s_rb;
                        if (!pwrite_all(rf.fd, qw.data() + static_cast<size_t>(rf.tp.moe_i_start) * w_rb,
                                        exp_wb, ew->offset + static_cast<uint64_t>(E) * exp_wb)) return false;
                        if (!pwrite_all(rf.fd, qs.data() + static_cast<size_t>(rf.tp.moe_i_start) * s_rb,
                                        exp_sb, es->offset + static_cast<uint64_t>(E) * exp_sb)) return false;
                        if (!pwrite_all(rf.fd, pair_s2, 8, e2->offset + (static_cast<uint64_t>(E) * 6 + s2_slot) * 4)) return false;
                    }
                    ++handled_count;
                    return true;
                }
                if (etail == "down_proj.weight") {
                    std::vector<uint8_t> qw(static_cast<size_t>(kHiddenSize) * (kMoeInterSize / 2));
                    std::vector<uint8_t> qs(static_cast<size_t>(kHiddenSize) * (kMoeInterSize / 16));
                    float ws2 = quantize_bf16_to_nvfp4(bf, kHiddenSize, kMoeInterSize, qw.data(), qs.data());
                    float pair_s2[2] = {ws2, 0.0f};
                    for (auto& rf : ranks) {
                        const PackEntry* ew = rf.find("mtp.exp_dn_w");
                        const PackEntry* es = rf.find("mtp.exp_dn_s");
                        const PackEntry* e2 = rf.find("mtp.exp_scales2");
                        if (!ew || !es || !e2) return false;
                        const uint64_t exp_wb = static_cast<uint64_t>(kHiddenSize) * (rf.tp.moe_i_count / 2);
                        const uint64_t exp_sb = static_cast<uint64_t>(kHiddenSize) * (rf.tp.moe_i_count / 16);
                        if (!write_col_slice(rf.fd, ew->offset + static_cast<uint64_t>(E) * exp_wb,
                                             qw.data(), kHiddenSize, kMoeInterSize / 2,
                                             rf.tp.moe_i_start / 2, rf.tp.moe_i_count / 2, 1)) return false;
                        if (!write_col_slice(rf.fd, es->offset + static_cast<uint64_t>(E) * exp_sb,
                                             qs.data(), kHiddenSize, kMoeInterSize / 16,
                                             rf.tp.moe_i_start / 16, rf.tp.moe_i_count / 16, 1)) return false;
                        if (!pwrite_all(rf.fd, pair_s2, 8, e2->offset + (static_cast<uint64_t>(E) * 6 + 4) * 4)) return false;
                    }
                    ++handled_count;
                    return true;
                }
            } else {
                // Keep MTP experts in exact BF16
                if (etail == "gate_proj.weight" || etail == "up_proj.weight") {
                    const std::string key = (etail[0] == 'u') ? "mtp.exp_up_bf16" : "mtp.exp_gate_bf16";
                    const size_t rb = static_cast<size_t>(kHiddenSize) * 2;
                    for (auto& rf : ranks) {
                        const PackEntry* e = rf.find(key);
                        if (!e) return false;
                        const uint64_t eb = static_cast<uint64_t>(rf.tp.moe_i_count) * rb;
                        if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.moe_i_start) * rb,
                                        eb, e->offset + static_cast<uint64_t>(E) * eb)) return false;
                    }
                    ++handled_count;
                    return true;
                }
                if (etail == "down_proj.weight") {
                    for (auto& rf : ranks) {
                        const PackEntry* e = rf.find("mtp.exp_dn_bf16");
                        if (!e) return false;
                        const uint64_t eb = static_cast<uint64_t>(kHiddenSize) * rf.tp.moe_i_count * 2;
                        if (!write_col_slice(rf.fd, e->offset + static_cast<uint64_t>(E) * eb,
                                             raw, kHiddenSize, kMoeInterSize,
                                             rf.tp.moe_i_start, rf.tp.moe_i_count, 2)) return false;
                    }
                    ++handled_count;
                    return true;
                }
            }
        }

        // Stock ModelOpt NVFP4 routed experts (layers 3..77)
        if (etail == "gate_proj.weight" || etail == "up_proj.weight") {
            const std::string key = (etail[0] == 'u') ? (pfx + ".exp_up_w") : (pfx + ".exp_gate_w");
            const size_t rb = kHiddenSize / 2;
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(key);
                if (!e) return false;
                const uint64_t eb = static_cast<uint64_t>(rf.tp.moe_i_count) * rb;
                if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.moe_i_start) * rb,
                                eb, e->offset + static_cast<uint64_t>(E) * eb)) return false;
            }
            ++handled_count;
            return true;
        }
        if (etail == "gate_proj.weight_scale" || etail == "up_proj.weight_scale") {
            const std::string key = (etail[0] == 'u') ? (pfx + ".exp_up_s") : (pfx + ".exp_gate_s");
            const size_t rb = kHiddenSize / 16;
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(key);
                if (!e) return false;
                const uint64_t eb = static_cast<uint64_t>(rf.tp.moe_i_count) * rb;
                if (!pwrite_all(rf.fd, raw + static_cast<size_t>(rf.tp.moe_i_start) * rb,
                                eb, e->offset + static_cast<uint64_t>(E) * eb)) return false;
            }
            ++handled_count;
            return true;
        }
        if (etail == "down_proj.weight") {
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(pfx + ".exp_dn_w");
                if (!e) return false;
                const uint64_t eb = static_cast<uint64_t>(kHiddenSize) * (rf.tp.moe_i_count / 2);
                if (!write_col_slice(rf.fd, e->offset + static_cast<uint64_t>(E) * eb,
                                     raw, kHiddenSize, kMoeInterSize / 2,
                                     rf.tp.moe_i_start / 2, rf.tp.moe_i_count / 2, 1)) return false;
            }
            ++handled_count;
            return true;
        }
        if (etail == "down_proj.weight_scale") {
            for (auto& rf : ranks) {
                const PackEntry* e = rf.find(pfx + ".exp_dn_s");
                if (!e) return false;
                const uint64_t eb = static_cast<uint64_t>(kHiddenSize) * (rf.tp.moe_i_count / 16);
                if (!write_col_slice(rf.fd, e->offset + static_cast<uint64_t>(E) * eb,
                                     raw, kHiddenSize, kMoeInterSize / 16,
                                     rf.tp.moe_i_start / 16, rf.tp.moe_i_count / 16, 1)) return false;
            }
            ++handled_count;
            return true;
        }
        int s2_idx = -1;
        if      (etail == "gate_proj.weight_scale_2") s2_idx = 0;
        else if (etail == "gate_proj.input_scale")    s2_idx = 1;
        else if (etail == "up_proj.weight_scale_2")   s2_idx = 2;
        else if (etail == "up_proj.input_scale")      s2_idx = 3;
        else if (etail == "down_proj.weight_scale_2") s2_idx = 4;
        else if (etail == "down_proj.input_scale")    s2_idx = 5;
        if (s2_idx >= 0) {
            std::vector<float> f;
            convert_to_f32(raw, meta.dtype, 1, f);
            ++handled_count;
            return write_replicated(pfx + ".exp_scales2", f.data(), 4,
                                    (static_cast<uint64_t>(E) * 6 + static_cast<uint64_t>(s2_idx)) * 4);
        }
    }

    std::fprintf(stderr, "WARN: unmapped layer key %s\n", name.c_str());
    return true;
}

// ============================================================================
// Sidecar Inferact/GLM-5.4-DFlash2 TP=1/2/4 Packer (--dflash2-dir <hf_dir>)
// ============================================================================
static int pack_dflash2_model(const std::string& df2_dir, const std::string& out_dir, int world_size, int single_rank) {
    auto t0 = std::chrono::steady_clock::now();
    const std::string st_path = df2_dir + "/model.safetensors";
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "Error: cannot open %s\n", st_path.c_str());
        return 1;
    }
    uint64_t data_base = 0;
    std::unordered_map<std::string, StTensorMeta> metas;
    if (!read_safetensors_header(fd, data_base, metas)) {
        ::close(fd);
        std::fprintf(stderr, "Error: failed reading safetensors header in %s\n", st_path.c_str());
        return 1;
    }
    struct stat st{};
    ::fstat(fd, &st);
    const size_t payload_bytes = static_cast<size_t>(st.st_size) - static_cast<size_t>(data_base);
    std::vector<uint8_t> raw_all(payload_bytes);
    if (!pread_all(fd, raw_all.data(), payload_bytes, data_base)) {
        ::close(fd);
        std::fprintf(stderr, "Error: failed reading payload of %s\n", st_path.c_str());
        return 1;
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);

    const int fc_loc   = kHiddenSize / world_size;                      // 1536 @ TP=4
    const int q_loc    = (kDf2QHeads * kDf2HeadDim) / world_size;       // 1536 @ TP=4
    const int kv_loc   = (kDf2KvHeads * kDf2HeadDim) / world_size;      //  192 @ TP=4
    const int i_loc    = kDf2InterSize / world_size;                    // 3072 @ TP=4

    auto get_tensor = [&](const std::string& name, const uint8_t*& out_ptr, size_t& out_bytes) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) {
            std::fprintf(stderr, "Error: missing DFlash2 tensor '%s'\n", name.c_str());
            return false;
        }
        out_ptr   = raw_all.data() + it->second.off_begin;
        out_bytes = static_cast<size_t>(it->second.off_end - it->second.off_begin);
        return true;
    };

    ::mkdir(out_dir.c_str(), 0755);
    const int r_lo = (single_rank >= 0) ? single_rank : 0;
    const int r_hi = (single_rank >= 0) ? (single_rank + 1) : world_size;

    for (int r = r_lo; r < r_hi; ++r) {
        struct DfEntry {
            PackEntry e{};
            std::vector<uint8_t> data;
        };
        std::vector<DfEntry> items;
        auto add_item = [&](const std::string& name, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t ndim,
                            const void* src, size_t nb) {
            DfEntry it{};
            std::snprintf(it.e.name, sizeof(it.e.name), "%s", name.c_str());
            it.e.dtype = kDtypeBF16;
            it.e.ndim  = ndim;
            it.e.shape[0] = d0; it.e.shape[1] = d1; it.e.shape[2] = d2; it.e.shape[3] = 0;
            it.e.nbytes = nb;
            it.data.resize(nb);
            std::memcpy(it.data.data(), src, nb);
            items.push_back(std::move(it));
        };
        auto slice_rows = [&](const std::string& dst_name, const std::string& src_name, int rows_loc, int cols) -> bool {
            const uint8_t* p = nullptr; size_t nb = 0;
            if (!get_tensor(src_name, p, nb)) return false;
            const size_t row_b = static_cast<size_t>(cols) * 2ULL;
            const size_t sh_b  = static_cast<size_t>(rows_loc) * row_b;
            add_item(dst_name, rows_loc, cols, 0, 2, p + static_cast<size_t>(r) * sh_b, sh_b);
            return true;
        };
        auto slice_cols = [&](const std::string& dst_name, const std::string& src_name, int rows, int cols_tot, int cols_loc) -> bool {
            const uint8_t* p = nullptr; size_t nb = 0;
            if (!get_tensor(src_name, p, nb)) return false;
            std::vector<uint8_t> tmp(static_cast<size_t>(rows) * cols_loc * 2ULL);
            const size_t src_stride = static_cast<size_t>(cols_tot) * 2ULL;
            const size_t dst_stride = static_cast<size_t>(cols_loc) * 2ULL;
            const size_t col_off    = static_cast<size_t>(r) * dst_stride;
            for (int row = 0; row < rows; ++row) {
                std::memcpy(tmp.data() + static_cast<size_t>(row) * dst_stride,
                            p + static_cast<size_t>(row) * src_stride + col_off, dst_stride);
            }
            add_item(dst_name, rows, cols_loc, 0, 2, tmp.data(), tmp.size());
            return true;
        };
        auto copy_rep = [&](const std::string& dst_name, const std::string& src_name,
                            uint32_t d0, uint32_t d1, uint32_t d2, uint32_t ndim) -> bool {
            const uint8_t* p = nullptr; size_t nb = 0;
            if (!get_tensor(src_name, p, nb)) return false;
            add_item(dst_name, d0, d1, d2, ndim, p, nb);
            return true;
        };
        auto fuse_two_row_shards = [&](const std::string& dst_name, const std::string& a_name,
                                       const std::string& b_name, int rows_loc, int cols) -> bool {
            const uint8_t *pa = nullptr, *pb = nullptr; size_t na = 0, nb = 0;
            if (!get_tensor(a_name, pa, na) || !get_tensor(b_name, pb, nb)) return false;
            const size_t sh_b = static_cast<size_t>(rows_loc) * static_cast<size_t>(cols) * 2ULL;
            std::vector<uint8_t> tmp(2ULL * sh_b);
            std::memcpy(tmp.data(),        pa + static_cast<size_t>(r) * sh_b, sh_b);
            std::memcpy(tmp.data() + sh_b, pb + static_cast<size_t>(r) * sh_b, sh_b);
            add_item(dst_name, 2 * rows_loc, cols, 0, 2, tmp.data(), tmp.size());
            return true;
        };

        if (!slice_rows("df2.fc_w",       "fc.weight",                               fc_loc, kDf2NumTaps * kHiddenSize) ||
            !copy_rep("df2.hidden_norm",  "hidden_norm.weight",                      kHiddenSize, 0, 0, 1) ||
            !copy_rep("df2.final_norm",   "norm.weight",                             kHiddenSize, 0, 0, 1) ||
            !copy_rep("df2.sel_proj_w",   "candidate_selector.hidden_projection.weight", kDf2SelRank, kHiddenSize, 0, 2) ||
            !copy_rep("df2.sel_pred_cb",  "candidate_selector.predecessor_codebook", kVocabSize, kDf2SelRank, 0, 2) ||
            !copy_rep("df2.sel_succ_cb",  "candidate_selector.successor_codebook",   kVocabSize, kDf2SelRank, 0, 2)) {
            return 1;
        }
        for (int i = 0; i < kDf2NumLayers; ++i) {
            const std::string hp = "layers." + std::to_string(i);
            const std::string dp = "df2.L" + std::to_string(i);
            if (!copy_rep(dp + ".in_norm",        hp + ".input_layernorm.weight",               kHiddenSize, 0, 0, 1) ||
                !copy_rep(dp + ".post_norm",      hp + ".post_attention_layernorm.weight",      kHiddenSize, 0, 0, 1) ||
                !copy_rep(dp + ".attn_conv_base", hp + ".attention_conv.base_kernel",           2, kDf2ConvTaps, kHiddenSize, 3) ||
                !copy_rep(dp + ".attn_conv_proj", hp + ".attention_conv.kernel_projection.weight", kDf2ConvProjDim, kHiddenSize, 0, 2) ||
                !copy_rep(dp + ".mlp_conv_base",  hp + ".mlp_conv.base_kernel",                 2, kDf2ConvTaps, kHiddenSize, 3) ||
                !copy_rep(dp + ".mlp_conv_proj",  hp + ".mlp_conv.kernel_projection.weight",    kDf2ConvProjDim, kHiddenSize, 0, 2) ||
                !copy_rep(dp + ".q_norm",         hp + ".self_attn.q_norm.weight",              kDf2HeadDim, 0, 0, 1) ||
                !copy_rep(dp + ".k_norm",         hp + ".self_attn.k_norm.weight",              kDf2HeadDim, 0, 0, 1) ||
                !slice_rows(dp + ".q_proj_w",     hp + ".self_attn.q_proj.weight",              q_loc, kHiddenSize) ||
                !fuse_two_row_shards(dp + ".kv_proj_w", hp + ".self_attn.k_proj.weight", hp + ".self_attn.v_proj.weight", kv_loc, kHiddenSize) ||
                !slice_cols(dp + ".o_proj_w",     hp + ".self_attn.o_proj.weight",              kHiddenSize, kDf2QHeads * kDf2HeadDim, q_loc) ||
                !fuse_two_row_shards(dp + ".gate_up_w", hp + ".mlp.gate_proj.weight", hp + ".mlp.up_proj.weight", i_loc, kHiddenSize) ||
                !slice_cols(dp + ".down_w",       hp + ".mlp.down_proj.weight",                 kHiddenSize, kDf2InterSize, i_loc)) {
                return 1;
            }
        }

        const uint64_t table_bytes = items.size() * sizeof(PackEntry);
        const uint64_t data_off    = align_up(sizeof(PackHeader) + table_bytes, kPackAlign);
        uint64_t cur = data_off;
        std::vector<PackEntry> table(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            items[i].e.offset = cur;
            table[i] = items[i].e;
            cur = align_up(cur + items[i].e.nbytes, kPackAlign);
        }

        const std::string opath = out_dir + "/dflash2_rank" + std::to_string(r) + ".glm54";
        int ofd = ::open(opath.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (ofd < 0 || ::ftruncate(ofd, static_cast<off_t>(cur)) != 0) {
            std::fprintf(stderr, "Error: cannot create %s\n", opath.c_str());
            if (ofd >= 0) ::close(ofd);
            return 1;
        }
        PackHeader hdr{};
        std::memcpy(hdr.magic, kPackMagic, 8);
        hdr.version      = kPackVersion;
        hdr.rank         = static_cast<uint32_t>(r);
        hdr.world_size   = static_cast<uint32_t>(world_size);
        hdr.flags        = kPackFlagDFlash2;
        hdr.num_entries  = static_cast<uint32_t>(items.size());
        hdr.table_offset = sizeof(PackHeader);
        hdr.data_offset  = data_off;
        hdr.total_bytes  = cur;
        if (!pwrite_all(ofd, table.data(), table_bytes, sizeof(PackHeader))) {
            ::close(ofd);
            return 1;
        }
        for (const auto& it : items) {
            if (!pwrite_all(ofd, it.data.data(), it.data.size(), it.e.offset)) {
                ::close(ofd);
                return 1;
            }
        }
        // The header goes last: without it the loader refuses a file that was cut short.
        if (::fsync(ofd) != 0 || !pwrite_all(ofd, &hdr, sizeof(hdr), 0) || ::fsync(ofd) != 0) {
            std::fprintf(stderr, "Error: writing %s\n", opath.c_str());
            ::close(ofd);
            return 1;
        }
        ::posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(ofd);
        std::printf("[glm54_pack] Wrote %s: %.2f MiB (%zu tensors)\n",
                    opath.c_str(), cur / (1024.0 * 1024.0), items.size());
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[glm54_pack] DFlash2 SUCCESS in %.2fs!\n", dt);
    return 0;
}

} // namespace
} // namespace glm54::packer

int main(int argc, char** argv) {
    using namespace glm54;
    using namespace glm54::packer;

    std::string model_dir;
    std::string dflash2_dir;
    std::string out_dir;
    int world_size = 4;
    int single_rank = -1; // -1 = emit all ranks [0..world_size-1]
    int threads = 8;
    bool include_mtp = true;
    bool mtp_nvfp4 = true;
    bool include_vision = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if      (a == "--model-dir")   model_dir = next();
        else if (a == "--dflash2-dir") dflash2_dir = next();
        else if (a == "--out-dir")     out_dir = next();
        else if (a == "--tp")          world_size = std::atoi(next().c_str());
        else if (a == "--rank")        single_rank = std::atoi(next().c_str());
        else if (a == "--threads")     threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--no-mtp")      include_mtp = false;
        else if (a == "--mtp-bf16")    mtp_nvfp4 = false;
        else if (a == "--mtp-nvfp4")   mtp_nvfp4 = true;
        else if (a == "--no-vision")   include_vision = false;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: glm54_pack (--model-dir <hf_dir> | --dflash2-dir <df2_dir>) --out-dir <pack_dir> "
                        "[--tp 4] [--rank -1] [--threads 8] [--mtp-nvfp4|--mtp-bf16|--no-mtp] [--no-vision]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Error: unknown option %s (see --help)\n", a.c_str());
            return 1;
        }
    }
    if (!dflash2_dir.empty()) {
        if (out_dir.empty() || (world_size != 1 && world_size != 2 && world_size != 4)) {
            std::fprintf(stderr, "Error: --dflash2-dir, --out-dir required and --tp must be 1, 2, or 4\n");
            return 1;
        }
        return pack_dflash2_model(dflash2_dir, out_dir, world_size, single_rank);
    }
    if (model_dir.empty() || out_dir.empty() || (world_size != 1 && world_size != 2 && world_size != 4)) {
        std::fprintf(stderr, "Error: --model-dir, --out-dir required and --tp must be 1, 2, or 4\n");
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, std::string> weight_map;
    std::vector<std::string> shards;
    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    if (!parse_index_weight_map(idx_path, weight_map, shards)) {
        std::fprintf(stderr, "Error: cannot parse %s\n", idx_path.c_str());
        return 1;
    }
    std::printf("[glm54_pack] Indexed %zu tensors across %zu shards (TP=%d, mtp=%s/%s, vision=%s, threads=%d)\n",
                weight_map.size(), shards.size(), world_size,
                include_mtp ? "on" : "off", mtp_nvfp4 ? "nvfp4" : "bf16",
                include_vision ? "on" : "off", threads);

    // Deterministic 32-byte model hash from index weight_map
    uint64_t h0 = 14695981039346656037ULL, h1 = 0x9e3779b97f4a7c15ULL;
    for (const auto& s : shards) {
        h0 = fnv1a_update(h0, s.data(), s.size());
        h1 = fnv1a_update(h1, s.data(), s.size()) ^ (h0 >> 13);
    }
    uint8_t model_hash[32]{};
    std::memcpy(model_hash, &h0, 8);
    std::memcpy(model_hash + 8, &h1, 8);
    uint64_t h2 = weight_map.size();
    std::memcpy(model_hash + 16, &h2, 8);

    ::mkdir(out_dir.c_str(), 0755);

    std::vector<RankPackFile> ranks;
    const int r_lo = (single_rank >= 0) ? single_rank : 0;
    const int r_hi = (single_rank >= 0) ? (single_rank + 1) : world_size;
    ranks.resize(static_cast<size_t>(r_hi - r_lo));
    std::vector<PackHeader> hdrs(ranks.size());
    for (int i = 0; i < r_hi - r_lo; ++i) {
        int r = r_lo + i;
        auto& rf = ranks[i];
        rf.rank = r;
        rf.tp = TpLayout::make(r, world_size);
        rf.path = out_dir + "/rank" + std::to_string(r) + ".glm54";
        build_rank_manifest(rf, include_mtp, mtp_nvfp4, include_vision);

        rf.fd = ::open(rf.path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (rf.fd < 0) {
            std::fprintf(stderr, "Error: cannot create %s\n", rf.path.c_str());
            return 1;
        }
        if (::ftruncate(rf.fd, static_cast<off_t>(rf.total_bytes)) != 0) {
            std::fprintf(stderr, "Error: ftruncate(%s, %llu) failed\n",
                         rf.path.c_str(), (unsigned long long)rf.total_bytes);
            return 1;
        }
        PackHeader& hdr = hdrs[i];
        std::memcpy(hdr.magic, kPackMagic, 8);
        hdr.version = kPackVersion;
        hdr.rank = static_cast<uint32_t>(r);
        hdr.world_size = static_cast<uint32_t>(world_size);
        hdr.flags = rf.flags;
        hdr.num_entries = static_cast<uint32_t>(rf.entries.size());
        hdr.table_offset = sizeof(PackHeader);
        hdr.data_offset = rf.data_offset;
        hdr.total_bytes = rf.total_bytes;
        std::memcpy(hdr.model_hash, model_hash, 32);

        if (!pwrite_all(rf.fd, rf.entries.data(), rf.entries.size() * sizeof(PackEntry), sizeof(PackHeader))) {
            std::fprintf(stderr, "Error: writing table to %s\n", rf.path.c_str());
            return 1;
        }
        std::printf("[glm54_pack] Pre-allocated %s: %.2f GiB (%zu tensors)\n",
                    rf.path.c_str(), rf.total_bytes / (1024.0 * 1024.0 * 1024.0), rf.entries.size());
    }
    std::fflush(stdout);

    std::atomic<size_t> next_shard{0};
    std::atomic<size_t> done_shards{0};
    std::atomic<uint64_t> handled_tensors{0};
    std::atomic<size_t> indexed_tensors{0};
    std::atomic<bool> failed{false};
    std::mutex log_mu;

    auto worker = [&]() {
        std::vector<uint8_t> buf;
        while (!failed.load(std::memory_order_relaxed)) {
            size_t si = next_shard.fetch_add(1);
            if (si >= shards.size()) break;
            const std::string spath = model_dir + "/" + shards[si];
            int fd = ::open(spath.c_str(), O_RDONLY);
            if (fd < 0) {
                std::lock_guard<std::mutex> lk(log_mu);
                std::fprintf(stderr, "Error: cannot open shard %s\n", spath.c_str());
                failed.store(true);
                return;
            }
            uint64_t data_base = 0;
            std::unordered_map<std::string, StTensorMeta> metas;
            if (!read_safetensors_header(fd, data_base, metas)) {
                ::close(fd);
                std::lock_guard<std::mutex> lk(log_mu);
                std::fprintf(stderr, "Error: bad safetensors header in %s\n", spath.c_str());
                failed.store(true);
                return;
            }
            // Read whole shard payload sequentially into thread buffer for peak NVMe throughput
            struct stat st{};
            ::fstat(fd, &st);
            const size_t payload_bytes = static_cast<size_t>(st.st_size) - static_cast<size_t>(data_base);
            buf.resize(payload_bytes);
            if (!pread_all(fd, buf.data(), payload_bytes, data_base)) {
                ::close(fd);
                std::lock_guard<std::mutex> lk(log_mu);
                std::fprintf(stderr, "Error: read failed on %s\n", spath.c_str());
                failed.store(true);
                return;
            }
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);

            for (const auto& kv : metas) {
                // Only the indexed shard may write or count this tensor.
                const auto owner = weight_map.find(kv.first);
                if (owner == weight_map.end() || owner->second != shards[si]) continue;
                ++indexed_tensors;
                const uint8_t* raw = buf.data() + kv.second.off_begin;
                if (!dispatch_tensor(kv.first, kv.second, raw, ranks, include_mtp, mtp_nvfp4, include_vision, handled_tensors)) {
                    std::lock_guard<std::mutex> lk(log_mu);
                    std::fprintf(stderr, "Error: failed packing tensor %s from %s\n", kv.first.c_str(), spath.c_str());
                    failed.store(true);
                    return;
                }
            }

            size_t d = done_shards.fetch_add(1) + 1;
            if (d % 20 == 0 || d == shards.size()) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard<std::mutex> lk(log_mu);
                std::printf("[glm54_pack] Shards %zu/%zu (%.1f%%) | tensors=%llu | %.1fs\n",
                            d, shards.size(), 100.0 * d / shards.size(),
                            (unsigned long long)handled_tensors.load(), dt);
                std::fflush(stdout);
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    if (!failed.load() && indexed_tensors.load() < weight_map.size()) {
        std::fprintf(stderr, "Error: the shards hold %zu of the %zu tensors in the index\n",
                     indexed_tensors.load(), weight_map.size());
        failed.store(true);
    }
    for (size_t i = 0; i < ranks.size(); ++i) {
        auto& rf = ranks[i];
        if (rf.fd >= 0) {
            // The header goes last: without it the loader refuses a file that was cut short.
            if (::fsync(rf.fd) != 0 ||
                (!failed.load() && (!pwrite_all(rf.fd, &hdrs[i], sizeof(PackHeader), 0) || ::fsync(rf.fd) != 0))) {
                std::fprintf(stderr, "Error: writing %s\n", rf.path.c_str());
                failed.store(true);
            }
            ::posix_fadvise(rf.fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(rf.fd);
        }
    }

    if (failed.load()) {
        std::fprintf(stderr, "[glm54_pack] FAILED!\n");
        return 1;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[glm54_pack] SUCCESS: packed %llu tensors across %zu rank file(s) in %.1fs!\n",
                (unsigned long long)handled_tensors.load(), ranks.size(), dt);
    return 0;
}
