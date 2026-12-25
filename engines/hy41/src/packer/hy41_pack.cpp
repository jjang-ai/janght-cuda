// ============================================================================
// hy41_pack.cpp — Multi-Threaded Single-Pass Streaming Packer for Hy4.1-flash
//
// Directly reads HuggingFace `lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4` (132 shards)
// and writes pre-sharded, pre-fused 4096B-aligned `rank{0..TP-1}.hy41` packs
// for TP=1, TP=2, or TP=4 with <2 GiB peak RAM using direct pwrite()!
//
// Routed experts can also be JANGHT (smaller than NVFP4, format in hy41_janght.h): from --model
// itself, or from a second directory given with --experts. Layers it covers use JANGHT, the rest
// keep their NVFP4 experts.
//
// Also streams the 4x 29.5 GiB Engram embedding tables directly into flat
// O_DIRECT-ready `engram_L{1,11,21,31}.bin` files (or skips if already present).
// ============================================================================

#include "hy41_config.h"
#include "hy41_janght.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace hy41;

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        u = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

static bool pwrite_exact(int fd, const void* buf, size_t n, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pwrite(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

static std::string read_whole_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return {};
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); return {}; }
    std::string s(static_cast<size_t>(st.st_size), '\0');
    if (!pread_exact(fd, s.data(), s.size(), 0)) s.clear();
    ::close(fd);
    return s;
}

// Lightweight exact parser for HuggingFace model.safetensors.index.json weight_map
static bool parse_weight_map(const std::string& json, std::unordered_map<std::string, std::string>& wm) {
    size_t pos = json.find("\"weight_map\"");
    if (pos == std::string::npos) return false;
    pos = json.find('{', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    const size_t n = json.size();
    auto skip_ws = [&]() {
        while (pos < n && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t' || json[pos] == ','))
            ++pos;
    };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= n || json[pos] != '"') return {};
        ++pos;
        size_t s = pos;
        while (pos < n && json[pos] != '"') {
            if (json[pos] == '\\') ++pos;
            ++pos;
        }
        std::string out = json.substr(s, pos - s);
        if (pos < n) ++pos;
        return out;
    };
    while (pos < n) {
        skip_ws();
        if (pos >= n || json[pos] == '}') break;
        std::string k = read_str();
        skip_ws();
        if (pos < n && json[pos] == ':') ++pos;
        std::string v = read_str();
        if (!k.empty() && !v.empty()) wm.emplace(std::move(k), std::move(v));
    }
    return !wm.empty();
}

// Parse engram_layer_head_vocab_sizes from config.json
static bool parse_engram_primes(
    const std::string& cfg_json,
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers>& primes)
{
    size_t base = cfg_json.find("\"engram_layer_head_vocab_sizes\"");
    if (base == std::string::npos) return false;
    const int one_based[4] = {2, 12, 22, 32};
    for (int s = 0; s < 4; ++s) {
        std::string key = "\"" + std::to_string(one_based[s]) + "\"";
        size_t p = cfg_json.find(key, base);
        if (p == std::string::npos) return false;
        p = cfg_json.find('[', p);
        if (p == std::string::npos) return false;
        int got = 0;
        while (p < cfg_json.size() && got < kEngramHeads) {
            if (cfg_json[p] >= '0' && cfg_json[p] <= '9') {
                char* end = nullptr;
                int64_t v = std::strtoll(cfg_json.c_str() + p, &end, 10);
                primes[s][got++] = v;
                p = static_cast<size_t>(end - cfg_json.c_str());
            } else {
                ++p;
            }
        }
        if (got != kEngramHeads) return false;
    }
    return true;
}

struct SafetensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_off = 0; // absolute byte offset inside shard file
    uint64_t nbytes   = 0;
};

static bool parse_safetensors_header(
    const std::string& path,
    std::unordered_map<std::string, SafetensorInfo>& out)
{
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (!pread_exact(fd, &hlen, 8, 0) || hlen == 0 || hlen > (128ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    bool ok = pread_exact(fd, hdr.data(), hdr.size(), 8);
    ::close(fd);
    if (!ok) return false;

    const uint64_t data_base = 8ULL + hlen;
    size_t pos = 0;
    const size_t n = hdr.size();
    auto skip_ws = [&]() {
        while (pos < n && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ','))
            ++pos;
    };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= n || hdr[pos] != '"') return {};
        ++pos;
        size_t s = pos;
        while (pos < n && hdr[pos] != '"') {
            if (hdr[pos] == '\\') ++pos;
            ++pos;
        }
        std::string r = hdr.substr(s, pos - s);
        if (pos < n) ++pos;
        return r;
    };
    auto skip_obj = [&]() {
        skip_ws();
        int depth = 0;
        bool in_str = false;
        while (pos < n) {
            char c = hdr[pos++];
            if (in_str) {
                if (c == '\\') ++pos;
                else if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                    --depth;
                    if (depth <= 0) break;
                }
            }
        }
    };

    pos = hdr.find('{');
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < n) {
        skip_ws();
        if (pos >= n || hdr[pos] == '}') break;
        std::string name = read_str();
        skip_ws();
        if (pos < n && hdr[pos] == ':') ++pos;
        skip_ws();
        if (name == "__metadata__") {
            skip_obj();
            continue;
        }
        if (pos >= n || hdr[pos] != '{') break;
        ++pos;
        SafetensorInfo info;
        while (pos < n) {
            skip_ws();
            if (pos >= n || hdr[pos] == '}') { ++pos; break; }
            std::string fk = read_str();
            skip_ws();
            if (pos < n && hdr[pos] == ':') ++pos;
            skip_ws();
            if (fk == "dtype") {
                info.dtype = read_str();
            } else if (fk == "shape") {
                if (pos < n && hdr[pos] == '[') ++pos;
                while (pos < n && hdr[pos] != ']') {
                    if (hdr[pos] >= '0' && hdr[pos] <= '9') {
                        char* end = nullptr;
                        info.shape.push_back(std::strtoull(hdr.c_str() + pos, &end, 10));
                        pos = static_cast<size_t>(end - hdr.c_str());
                    } else {
                        ++pos;
                    }
                }
                if (pos < n && hdr[pos] == ']') ++pos;
            } else if (fk == "data_offsets") {
                if (pos < n && hdr[pos] == '[') ++pos;
                uint64_t b0 = 0, b1 = 0;
                int idx = 0;
                while (pos < n && hdr[pos] != ']') {
                    if (hdr[pos] >= '0' && hdr[pos] <= '9') {
                        char* end = nullptr;
                        uint64_t v = std::strtoull(hdr.c_str() + pos, &end, 10);
                        if (idx == 0) b0 = v; else b1 = v;
                        ++idx;
                        pos = static_cast<size_t>(end - hdr.c_str());
                    } else {
                        ++pos;
                    }
                }
                if (pos < n && hdr[pos] == ']') ++pos;
                info.data_off = data_base + b0;
                info.nbytes = b1 - b0;
            } else {
                if (hdr[pos] == '"') read_str();
                else if (hdr[pos] == '{' || hdr[pos] == '[') skip_obj();
                else while (pos < n && hdr[pos] != ',' && hdr[pos] != '}') ++pos;
            }
        }
        out.emplace(std::move(name), std::move(info));
    }
    return !out.empty();
}

struct PackLayout {
    int rank = 0;
    int world = 1;
    std::vector<PackTensorDesc> descs;
    std::unordered_map<std::string, size_t> by_name;
    uint64_t cur_off = 0;

    void add(const std::string& name, TensorDtype dt,
             const std::vector<uint32_t>& shape, uint64_t align = 256)
    {
        PackTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.dtype = dt;
        d.ndim = static_cast<uint32_t>(shape.size());
        uint64_t elems = 1;
        uint32_t i = 0;
        for (uint32_t s : shape) {
            d.shape[i++] = s;
            elems *= s;
        }
        uint64_t esz = (dt == kDtypeF32 || dt == kDtypeI32 || dt == kDtypeU32) ? 4
                     : ((dt == kDtypeBF16 || dt == kDtypeF16) ? 2 : 1);
        d.nbytes = elems * esz;
        cur_off = align_up(cur_off, align);
        d.offset = cur_off;
        cur_off += d.nbytes;
        by_name[name] = descs.size();
        descs.push_back(d);
    }

    uint64_t off_of(const std::string& name) const {
        return descs.at(by_name.at(name)).offset;
    }
};

// JANGHT expert tensors found in the source checkpoint
struct JanghtTensor {
    std::string file;
    SafetensorInfo info;
    uint32_t width = 0; // words per row (packed) or outlier columns (jt_ocol, jt_wout)
};
struct JanghtLayer {
    bool present = false;
    JanghtTensor t[3][kJanghtFields];
    bool has(int proj, int field) const { return !t[proj][field].file.empty(); }
};
using JanghtLayers = std::array<JanghtLayer, kNumLayers>;

static bool read_janght_expert(int fd, const JanghtTensor& t, uint64_t e, std::vector<uint8_t>& buf, size_t bytes) {
    buf.resize(bytes);
    return pread_exact(fd, buf.data(), bytes, t.info.data_off + e * bytes);
}

// gate and up must agree on every field the kernels take from gate alone
static std::string check_janght_gate_up(const JanghtLayer& L, int layer) {
    std::vector<uint8_t> a, b;
    for (int f = 0; f < kJanghtFields; ++f) {
        if (!janght_shared_gate_up(f)) continue;
        const JanghtTensor& g = L.t[kProjGate][f];
        const JanghtTensor& u = L.t[kProjUp][f];
        if (g.file.empty() && u.file.empty()) continue;
        const size_t n = static_cast<size_t>(g.info.nbytes);
        bool same = !g.file.empty() && !u.file.empty() && g.info.nbytes == u.info.nbytes;
        if (same) {
            const int fg = ::open(g.file.c_str(), O_RDONLY), fu = ::open(u.file.c_str(), O_RDONLY);
            same = fg >= 0 && fu >= 0 && read_janght_expert(fg, g, 0, a, n) && read_janght_expert(fu, u, 0, b, n) && a == b;
            if (fg >= 0) ::close(fg);
            if (fu >= 0) ::close(fu);
        }
        if (!same)
            return "layer " + std::to_string(layer) + ": gate_proj and up_proj must have the same " +
                   kJanghtFieldInfo[f].suffix + " (the engine rotates one input for both)";
    }
    return {};
}

// Outlier tensors whose columns are all -1 change nothing but would put the layer on the slower
// outlier path, so they are left out of the pack. Returns false on a read error.
static bool drop_unused_outliers(JanghtLayer& L) {
    for (int proj = 0; proj < 3; ++proj) {
        if (!L.has(proj, kJtOcol)) continue;
        const JanghtTensor& t = L.t[proj][kJtOcol];
        std::vector<uint8_t> buf;
        const int fd = ::open(t.file.c_str(), O_RDONLY);
        const bool ok = fd >= 0 && read_janght_expert(fd, t, 0, buf, static_cast<size_t>(t.info.nbytes));
        if (fd >= 0) ::close(fd);
        if (!ok) return false;
        const int32_t* c = reinterpret_cast<const int32_t*>(buf.data());
        if (std::all_of(c, c + buf.size() / sizeof(int32_t), [](int32_t v) { return v < 0; }))
            L.t[proj][kJtOcol] = L.t[proj][kJtWout] = JanghtTensor{};
    }
    return true;
}

// Finds and checks every JANGHT expert tensor in `files`. Returns an error message, or nothing.
static std::string scan_janght(const std::vector<std::string>& files, JanghtLayers& out, int& n_layers) {
    for (const std::string& file : files) {
        std::unordered_map<std::string, SafetensorInfo> hdr;
        if (!parse_safetensors_header(file, hdr)) return "cannot read the header of " + file;
        for (const auto& [name, info] : hdr) {
            int layer = 0, proj = 0, field = 0;
            if (!parse_janght_name(name, layer, proj, field)) continue;
            if (layer < 1 || layer >= kNumLayers) return name + ": this layer has no routed experts";
            JanghtTensor& t = out[layer].t[proj][field];
            if (!t.file.empty()) return name + " appears twice";
            t.file = file;
            t.info = info;
            out[layer].present = true;

            const std::vector<uint64_t>& s = info.shape;
            const bool dn = (proj == kProjDown);
            const uint64_t n = dn ? kLatentDim : kMoeInter, k = dn ? kMoeInter : kLatentDim;
            if (info.dtype != kJanghtFieldInfo[field].dtype) return name + ": type " + info.dtype + ", expected " + kJanghtFieldInfo[field].dtype;
            bool ok = true;
            switch (field) {
                case kJtPacked:
                case kJhPacked:
                case kJtWout:   ok = s.size() == 3 && s[0] == kNumRoutedExperts && s[1] == n; if (ok) t.width = static_cast<uint32_t>(s[2]); break;
                case kJtScale:
                case kJhScales: ok = s.size() == 2 && s[0] == kNumRoutedExperts && s[1] == n; break;
                case kJtSu:     ok = s.size() == 1 && s[0] == k; break;
                case kJtCs:     ok = s.size() == 2 && s[0] == kNumRoutedExperts && s[1] == k; break;
                case kJtOcol:   ok = s.size() == 2 && s[0] == kNumRoutedExperts; if (ok) t.width = static_cast<uint32_t>(s[1]); break;
                default: break;
            }
            if (ok && field == kJtPacked) ok = jangt_rate_from_words(static_cast<uint32_t>(k), t.width) != 0;
            if (ok && field == kJhPacked) ok = dn && jangh_bits_from_words(static_cast<uint32_t>(k), t.width) != 0;
            if (ok && (field == kJtOcol || field == kJtWout)) ok = t.width >= 1 && t.width <= kJangtMaxOut;
            if (ok) {
                const JanghtSlice sl = janght_slice(proj, field, t.width, 1);
                ok = info.nbytes == sl.src_bytes * (janght_has_expert_dim(field) ? kNumRoutedExperts : 1ULL);
            }
            if (!ok) return name + ": unexpected shape for Hy4.1-flash";
        }
    }
    n_layers = 0;
    for (int i = 1; i < kNumLayers; ++i) {
        JanghtLayer& L = out[i];
        if (!L.present) continue;
        ++n_layers;
        for (int proj = 0; proj < 3; ++proj) {
            const std::string at = "layer " + std::to_string(i) + " " + kJanghtProjName[proj] + ": ";
            const bool jh = L.has(proj, kJhPacked);
            if (jh == L.has(proj, kJtPacked)) return at + "needs exactly one of jt_packed and tq2_packed";
            if (jh ? !L.has(proj, kJhScales) : (!L.has(proj, kJtScale) || !L.has(proj, kJtSu)))
                return at + "scale or sign tensor missing";
            if (L.has(proj, kJtOcol) != L.has(proj, kJtWout) || L.t[proj][kJtOcol].width != L.t[proj][kJtWout].width)
                return at + "jt_ocol and jt_wout must come together with the same outlier count";
        }
        if (L.t[kProjGate][kJtPacked].width != L.t[kProjUp][kJtPacked].width)
            return "layer " + std::to_string(i) + ": gate_proj and up_proj must use the same rate";
        if (const std::string bad = check_janght_gate_up(L, i); !bad.empty()) return bad;
        if (!drop_unused_outliers(L)) return "layer " + std::to_string(i) + ": cannot read jt_ocol";
    }
    return {};
}

static PackLayout build_layout(int rank, int world, bool has_dfly2, const JanghtLayers& janght) {
    PackLayout L;
    L.rank = rank;
    L.world = world;
    // Leave room for 4096B PackHeader + max tensor descriptor table, aligned to 4096B
    const uint64_t desc_bytes = static_cast<uint64_t>(kPackMaxTensors) * sizeof(PackTensorDesc);
    const uint64_t payload_start = align_up(sizeof(PackHeader) + desc_bytes, kPackAlign);
    L.cur_off = payload_start;

    const uint32_t vocab_loc = static_cast<uint32_t>(kVocab / world);

    // Global trunk
    L.add("embed_tokens", kDtypeBF16, {kVocab, kHidden}, 4096);
    L.add("lm_head", kDtypeBF16, {vocab_loc, kHidden}, 4096);
    L.add("final_norm", kDtypeBF16, {kHidden});
    L.add("hc_head.fn", kDtypeF32, {kHcMult, kHcMult * kHidden});
    L.add("hc_head.base", kDtypeF32, {kHcMult});
    L.add("hc_head.scale", kDtypeF32, {1});

    // Engram metadata (stored inside pack so loader doesn't need extra files)
    L.add("engram.lookup_table", kDtypeI32, {kVocab});
    L.add("engram.head_primes", kDtypeI32, {kNumEngramLayers, kEngramHeads});

    for (int i = 0; i < kNumLayers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        const bool dsa = is_dsa_layer(i);
        const uint32_t h_loc = static_cast<uint32_t>(num_heads_for_layer(i) / world);

        // iHC + norms
        L.add(p + "hc_attn.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_attn.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_attn.scale", kDtypeF32, {2});
        L.add(p + "hc_mlp.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_mlp.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_mlp.scale", kDtypeF32, {2});
        L.add(p + "input_norm", kDtypeBF16, {kHidden});
        L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});

        // Engram projections (layers 1, 11, 21, 31)
        if (engram_index_of_layer(i) >= 0) {
            L.add(p + "eng.head_norms", kDtypeBF16, {kEngramHeads, kEngramHeadDim});
            L.add(p + "eng.val_w", kDtypeBF16, {kHidden, kEngramDim}, 4096);
            L.add(p + "eng.val_b", kDtypeBF16, {kHidden});
            L.add(p + "eng.key_w", kDtypeBF16, {kHcMult, kHidden, kEngramDim}, 4096);
            L.add(p + "eng.key_b", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_key", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_query", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.pre_gamma", kDtypeBF16, {kHidden});
            L.add(p + "eng.per_hc_scales", kDtypeBF16, {kHcMult, kHidden});
        }

        // Attention
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        L.add(p + "attn.qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
        L.add(p + "attn.q_a_norm", kDtypeBF16, {kQLoraRank});
        L.add(p + "attn.q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
        L.add(p + "attn.kv_a_norm", kDtypeBF16, {kKvLoraRank});
        L.add(p + "attn.w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
        L.add(p + "attn.w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
        L.add(p + "attn.sinks", kDtypeBF16, {h_loc});
        L.add(p + "attn.o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
        L.add(p + "attn.post_proj_norm", kDtypeBF16, {kHidden});

        if (dsa) {
            L.add(p + "idx.q_proj", kDtypeBF16, {kIdxNumHeads * kIdxHeadDim, kQLoraRank}, 4096);
            L.add(p + "idx.head_w_proj", kDtypeBF16, {kIdxNumHeads, kHidden});
            L.add(p + "idx.tok_k_proj", kDtypeBF16, {kIdxHeadDim, kHidden});
            L.add(p + "idx.tok_k_norm", kDtypeBF16, {kIdxHeadDim});
            L.add(p + "idx.key_val_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_gate_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_norm_w", kDtypeF32, {kIdxHeadDim});
            L.add(p + "idx.intra_ape", kDtypeF32, {kIdxCompressRatio, kIdxHeadDim});
        }

        // MLP
        if (i == 0) {
            const uint32_t inter_loc = static_cast<uint32_t>(kDenseInter / world);
            L.add(p + "dense.gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "dense.dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "dense.post_fc2_norm", kDtypeBF16, {kHidden});
        } else {
            const uint32_t inter_loc = static_cast<uint32_t>(kMoeInter / world);
            L.add(p + "moe.router_w", kDtypeBF16, {kNumRoutedExperts, kHidden}, 4096);
            L.add(p + "moe.router_bias", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.lat_dn_w", kDtypeBF16, {kLatentDim, kHidden}, 4096);
            L.add(p + "moe.lat_up_w", kDtypeBF16, {kHidden, kLatentDim}, 4096);
            L.add(p + "moe.sh_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "moe.sh_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "moe.combine_norm", kDtypeBF16, {kHidden});

            if (janght[i].present) {
                for (int proj = 0; proj < 3; ++proj)
                    for (int f = 0; f < kJanghtFields; ++f) {
                        if (!janght[i].has(proj, f) || janght_pack_proj(proj, f) != proj) continue;
                        const JanghtSlice s = janght_slice(proj, f, janght[i].t[proj][f].width, world);
                        std::vector<uint32_t> shape;
                        if (janght_has_expert_dim(f)) shape.push_back(kNumRoutedExperts);
                        shape.push_back(s.dst_shape[0]);
                        if (s.dst_shape[1]) shape.push_back(s.dst_shape[1]);
                        L.add(janght_pack_name(i, proj, f), kJanghtFieldInfo[f].pack_dtype, shape, 4096);
                    }
                continue;
            }

            L.add(p + "moe.exp_gu_w", kDtypeU8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 2}, 4096);
            L.add(p + "moe.exp_gu_s", kDtypeFP8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 16}, 4096);
            L.add(p + "moe.exp_g_s2", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.exp_u_s2", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.exp_gu_in_gs", kDtypeF32, {kNumRoutedExperts});

            L.add(p + "moe.exp_dn_w", kDtypeU8, {kNumRoutedExperts, kLatentDim, inter_loc / 2}, 4096);
            L.add(p + "moe.exp_dn_s", kDtypeFP8, {kNumRoutedExperts, kLatentDim, inter_loc / 16}, 4096);
            L.add(p + "moe.exp_dn_s2", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.exp_dn_in_gs", kDtypeF32, {kNumRoutedExperts});
        }
    }

    if (has_dfly2) {
        L.add("dfly.enorm", kDtypeBF16, {kHidden});
        L.add("dfly.hnorm", kDtypeBF16, {kHidden});
        L.add("dfly.eh_proj", kDtypeBF16, {kHidden, 2 * kHidden}, 4096);
        L.add("dfly.gate", kDtypeBF16, {kHidden});
        L.add("dfly.gate1", kDtypeBF16, {kHidden});
        L.add("dfly.gate2", kDtypeBF16, {kHidden});
        L.add("dfly.final_norm", kDtypeBF16, {kHidden});

        const uint32_t h_loc = static_cast<uint32_t>(kDflyHeads / world);
        const uint32_t inter_loc = static_cast<uint32_t>(kDflyInter / world);
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        for (int i = 0; i < kDflyNumLayers; ++i) {
            const std::string p = "dfly.L" + std::to_string(i) + ".";
            L.add(p + "input_norm", kDtypeBF16, {kHidden});
            L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});
            L.add(p + "qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
            L.add(p + "q_a_norm", kDtypeBF16, {kQLoraRank});
            L.add(p + "q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
            L.add(p + "kv_a_norm", kDtypeBF16, {kKvLoraRank});
            L.add(p + "w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
            L.add(p + "w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
            L.add(p + "sinks", kDtypeBF16, {h_loc});
            L.add(p + "o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
            L.add(p + "post_proj_norm", kDtypeBF16, {kHidden});
            L.add(p + "mlp_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "mlp_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
        }

        // DFly2.1 logit_correction + confidence_head
        L.add("dfly.lc.hidden_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.embed_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.gu_w", kDtypeBF16, {2 * kDflyLcInter, 2 * kHidden}, 4096);
        L.add("dfly.lc.dn_w", kDtypeBF16, {kDflyLcRank, kDflyLcInter}, 4096);
        L.add("dfly.lc.out_w", kDtypeBF16, {vocab_loc, kDflyLcRank}, 4096);
        L.add("dfly.lc.slot_scale", kDtypeBF16, {kDflyMaxDraft});
        L.add("dfly.conf.w", kDtypeBF16, {kHidden + kDflyLcRank});
        L.add("dfly.conf.b", kDtypeBF16, {1});
    }

    L.cur_off = align_up(L.cur_off, kPackAlign);
    return L;
}

static void convert_to_f32(const std::string& dtype, const uint8_t* raw, size_t elems, float* dst) {
    if (dtype == "F32") {
        std::memcpy(dst, raw, elems * 4);
    } else if (dtype == "BF16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f16_to_f32(p[i]);
    }
}

static void convert_to_bf16(const std::string& dtype, const uint8_t* raw, size_t elems, uint16_t* dst) {
    if (dtype == "BF16") {
        std::memcpy(dst, raw, elems * 2);
    } else if (dtype == "F32") {
        const float* p = reinterpret_cast<const float*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rn(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rn(f16_to_f32(p[i]));
    }
}

// Write a tensor replicated across all TP ranks
static bool write_all_ranks(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off, const void* data, size_t nbytes)
{
    for (size_t r = 0; r < fds.size(); ++r) {
        if (!pwrite_exact(fds[r], data, nbytes, layouts[r].off_of(dst_name) + sub_off)) return false;
    }
    return true;
}

// Write a row-sharded (dim 0) matrix across all TP ranks
static bool write_row_sharded(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off,
    const uint8_t* src, uint64_t total_rows, uint64_t row_bytes)
{
    const size_t W = fds.size();
    const uint64_t rows_loc = total_rows / W;
    const size_t chunk = static_cast<size_t>(rows_loc * row_bytes);
    for (size_t r = 0; r < W; ++r) {
        if (!pwrite_exact(fds[r], src + r * chunk, chunk, layouts[r].off_of(dst_name) + sub_off))
            return false;
    }
    return true;
}

// Write a col-sharded (dim 1) matrix [rows, total_cols] across all TP ranks
static bool write_col_sharded(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off,
    const uint8_t* src, uint64_t rows, uint64_t total_col_bytes)
{
    const size_t W = fds.size();
    const uint64_t loc_col_bytes = total_col_bytes / W;
    std::vector<uint8_t> tmp(static_cast<size_t>(rows * loc_col_bytes));
    for (size_t r = 0; r < W; ++r) {
        const uint64_t src_col_off = r * loc_col_bytes;
        for (uint64_t row = 0; row < rows; ++row) {
            std::memcpy(tmp.data() + row * loc_col_bytes,
                        src + row * total_col_bytes + src_col_off,
                        static_cast<size_t>(loc_col_bytes));
        }
        if (!pwrite_exact(fds[r], tmp.data(), tmp.size(), layouts[r].off_of(dst_name) + sub_off))
            return false;
    }
    return true;
}

// Split kv_b_proj [H * (192 + 256), 512] BF16 -> W_UK [H_loc, 512, 192] & W_UV [H_loc, 256, 512]
static bool write_kv_b_split(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& uk_name, const std::string& uv_name,
    const uint16_t* src, int total_heads)
{
    const int W = static_cast<int>(fds.size());
    const int h_loc = total_heads / W;
    std::vector<uint16_t> w_uk(static_cast<size_t>(h_loc) * kKvLoraRank * kQkNopeDim);
    std::vector<uint16_t> w_uv(static_cast<size_t>(h_loc) * kVHeadDim * kKvLoraRank);

    for (int r = 0; r < W; ++r) {
        for (int lh = 0; lh < h_loc; ++lh) {
            const int h = r * h_loc + lh;
            const size_t h_base = static_cast<size_t>(h) * (kQkNopeDim + kVHeadDim);
            // K_nope: src[(h_base + d) * 512 + rank] -> w_uk[(lh * 512 + rank) * 192 + d]
            for (int d = 0; d < kQkNopeDim; ++d) {
                const uint16_t* row = src + (h_base + d) * kKvLoraRank;
                for (int rk = 0; rk < kKvLoraRank; ++rk) {
                    w_uk[(static_cast<size_t>(lh) * kKvLoraRank + rk) * kQkNopeDim + d] = row[rk];
                }
            }
            // V: src[(h_base + 192 + d) * 512 + rank] -> w_uv[(lh * 256 + d) * 512 + rank]
            std::memcpy(w_uv.data() + static_cast<size_t>(lh) * kVHeadDim * kKvLoraRank,
                        src + (h_base + kQkNopeDim) * kKvLoraRank,
                        static_cast<size_t>(kVHeadDim) * kKvLoraRank * 2);
        }
        if (!pwrite_exact(fds[r], w_uk.data(), w_uk.size() * 2, layouts[r].off_of(uk_name))) return false;
        if (!pwrite_exact(fds[r], w_uv.data(), w_uv.size() * 2, layouts[r].off_of(uv_name))) return false;
    }
    return true;
}

// Splits one JANGHT expert tensor across the ranks, one expert at a time
static bool write_janght_tensor(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    int layer, int proj, int field, const JanghtTensor& t)
{
    const int W = static_cast<int>(fds.size());
    const JanghtSlice s = janght_slice(proj, field, t.width, W);
    const std::string dst_name = janght_pack_name(layer, proj, field);
    const uint64_t n_exp = janght_has_expert_dim(field) ? kNumRoutedExperts : 1;
    std::vector<uint8_t> src, dst(s.dst_bytes);
    const int fd = ::open(t.file.c_str(), O_RDONLY);
    bool ok = fd >= 0;
    for (uint64_t e = 0; ok && e < n_exp; ++e) {
        ok = read_janght_expert(fd, t, e, src, s.src_bytes);
        for (int r = 0; ok && r < W; ++r) {
            janght_split(proj, field, t.width, r, W, src.data(), dst.data());
            ok = pwrite_exact(fds[r], dst.data(), dst.size(), layouts[r].off_of(dst_name) + e * s.dst_bytes);
        }
    }
    if (fd >= 0) ::close(fd);
    return ok;
}

static std::vector<std::string> list_safetensors(const std::string& dir) {
    std::vector<std::string> files;
    if (DIR* d = ::opendir(dir.c_str())) {
        while (const dirent* de = ::readdir(d)) {
            const std::string n = de->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(dir + "/" + n);
        }
        ::closedir(d);
    }
    std::sort(files.begin(), files.end());
    return files;
}

static bool extract_engram_stream(
    int src_fd, uint64_t src_off, uint64_t nbytes, const std::string& dst_path)
{
    int out_fd = ::open(dst_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (out_fd < 0) return false;
    const size_t kBuf = 32ULL << 20;
    std::vector<uint8_t> buf(kBuf);
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(kBuf, nbytes - done));
        if (!pread_exact(src_fd, buf.data(), chunk, src_off + done)) { ::close(out_fd); return false; }
        if (!pwrite_exact(out_fd, buf.data(), chunk, done)) { ::close(out_fd); return false; }
        done += chunk;
    }
    ::close(out_fd);
    return true;
}

static void usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hf_dir> --out <out_dir> --tp <1|2|4> [--threads 8] [--skip-engram] [--engram-dir <dir>]\n"
        "          [--experts <dir>]   JANGHT expert tensors that replace the NVFP4 experts of the layers they cover\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_dir;
    std::string engram_dir;
    std::string experts_dir;
    int tp = 4;
    int threads = 8;
    bool skip_engram = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc) engram_dir = argv[++i];
        else if (a == "--experts" && i + 1 < argc) experts_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc) tp = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--skip-engram") skip_engram = true;
        else { usage(argv[0]); return 1; }
    }
    if (model_dir.empty() || out_dir.empty() || (tp != 1 && tp != 2 && tp != 4)) {
        usage(argv[0]);
        return 1;
    }
    if (engram_dir.empty()) engram_dir = out_dir;

    const auto t0 = std::chrono::steady_clock::now();
    ::mkdir(out_dir.c_str(), 0755);
    ::mkdir(engram_dir.c_str(), 0755);

    std::string cfg_str = read_whole_file(model_dir + "/config.json");
    std::string idx_str = read_whole_file(model_dir + "/model.safetensors.index.json");
    if (cfg_str.empty() || idx_str.empty()) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed reading config.json or model.safetensors.index.json in %s\n",
                     model_dir.c_str());
        return 1;
    }

    std::unordered_map<std::string, std::string> weight_map;
    if (!parse_weight_map(idx_str, weight_map)) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing weight_map\n");
        return 1;
    }
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers> primes{};
    if (!parse_engram_primes(cfg_str, primes)) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing engram_layer_head_vocab_sizes\n");
        return 1;
    }

    bool has_dfly2 = weight_map.count("model.dfly_layers.0.input_layernorm.weight") > 0;
    std::fprintf(stderr, "[hy41_pack] Model: %s | TP=%d | DFly2.1=%s | threads=%d | skip_engram=%d\n",
                 model_dir.c_str(), tp, has_dfly2 ? "YES" : "NO", threads, skip_engram ? 1 : 0);

    // JANGHT experts: from --experts, else from the model itself when it carries them
    JanghtLayers janght;
    int janght_layers = 0;
    {
        std::vector<std::string> files;
        if (!experts_dir.empty()) {
            files = list_safetensors(experts_dir);
        } else {
            for (const auto& kv : weight_map) {
                int l = 0, pr = 0, f = 0;
                if (parse_janght_name(kv.first, l, pr, f)) files.push_back(model_dir + "/" + kv.second);
            }
            std::sort(files.begin(), files.end());
            files.erase(std::unique(files.begin(), files.end()), files.end());
        }
        std::string bad = scan_janght(files, janght, janght_layers);
        if (bad.empty() && !experts_dir.empty() && janght_layers == 0) bad = "no JANGHT expert tensors in " + experts_dir;
        // A layer without JANGHT needs all of its NVFP4 experts; the pack would otherwise hold silent zeros
        for (int i = 1; bad.empty() && i < kNumLayers; ++i) {
            if (janght[i].present) continue;
            for (int e = 0; bad.empty() && e < kNumRoutedExperts; ++e)
                for (const char* pr : kJanghtProjName) {
                    const std::string n = "model.layers." + std::to_string(i) + ".mlp.experts." + std::to_string(e) + "." + pr + ".weight_packed";
                    if (!weight_map.count(n)) { bad = "layer " + std::to_string(i) + " has neither JANGHT nor NVFP4 experts (" + n + ")"; break; }
                }
        }
        if (!bad.empty()) {
            std::fprintf(stderr, "[hy41_pack] ERROR: %s\n", bad.c_str());
            return 1;
        }
        if (janght_layers) std::fprintf(stderr, "[hy41_pack] JANGHT experts: %d of %d layers\n", janght_layers, kNumLayers - 1);
    }

    // Group tensors by shard file
    std::unordered_map<std::string, std::vector<std::string>> shard_tensors;
    for (const auto& kv : weight_map) {
        if (kv.first.rfind("vit.", 0) == 0) continue; // Vision tower skipped for LLM pack
        if (const size_t pe = kv.first.find(".mlp.experts."); pe != std::string::npos && kv.first.rfind("model.layers.", 0) == 0) {
            const int l = std::atoi(kv.first.c_str() + 13);
            if (l > 0 && l < kNumLayers && janght[l].present) continue; // NVFP4 experts replaced, JANGHT written below
        }
        shard_tensors[kv.second].push_back(kv.first);
    }
    std::vector<std::string> shards;
    shards.reserve(shard_tensors.size());
    for (const auto& kv : shard_tensors) shards.push_back(kv.first);
    std::sort(shards.begin(), shards.end());
    std::fprintf(stderr, "[hy41_pack] Scanning %zu safetensors shards...\n", shards.size());

    // Build exact per-rank layouts and pre-allocate output files
    std::vector<PackLayout> layouts(tp);
    std::vector<int> out_fds(tp, -1);
    for (int r = 0; r < tp; ++r) {
        layouts[r] = build_layout(r, tp, has_dfly2, janght);
        std::string ppath = out_dir + "/rank" + std::to_string(r) + ".hy41";
        out_fds[r] = ::open(ppath.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (out_fds[r] < 0) {
            std::fprintf(stderr, "[hy41_pack] ERROR: open(%s): %s\n", ppath.c_str(), std::strerror(errno));
            return 1;
        }
        if (::ftruncate(out_fds[r], static_cast<off_t>(layouts[r].cur_off)) != 0) {
            std::fprintf(stderr, "[hy41_pack] ERROR: ftruncate(%s): %s\n", ppath.c_str(), std::strerror(errno));
            return 1;
        }
        PackHeader hdr{};
        hdr.magic            = kPackMagic;
        hdr.version          = janght_layers ? kPackVersionJanght : kPackVersion;
        hdr.tp_rank          = static_cast<uint32_t>(r);
        hdr.tp_world         = static_cast<uint32_t>(tp);
        hdr.has_dfly2        = has_dfly2 ? 1u : 0u;
        hdr.num_tensors      = static_cast<uint32_t>(layouts[r].descs.size());
        hdr.payload_offset   = layouts[r].descs[0].offset;
        hdr.payload_bytes    = layouts[r].cur_off - hdr.payload_offset;
        hdr.total_file_bytes = layouts[r].cur_off;
        if (!pwrite_exact(out_fds[r], &hdr, sizeof(hdr), 0) ||
            !pwrite_exact(out_fds[r], layouts[r].descs.data(),
                          layouts[r].descs.size() * sizeof(PackTensorDesc), sizeof(hdr))) {
            std::fprintf(stderr, "[hy41_pack] ERROR: header write failed for rank %d\n", r);
            return 1;
        }
        // Write engram primes (I32[4, 16])
        int32_t primes_i32[kNumEngramLayers][kEngramHeads];
        for (int s = 0; s < kNumEngramLayers; ++s)
            for (int h = 0; h < kEngramHeads; ++h)
                primes_i32[s][h] = static_cast<int32_t>(primes[s][h]);
        pwrite_exact(out_fds[r], primes_i32, sizeof(primes_i32), layouts[r].off_of("engram.head_primes"));
    }
    std::fprintf(stderr, "[hy41_pack] Per-rank pack size: %.2f GiB (%zu tensors)\n",
                 layouts[0].cur_off / double(1ULL << 30), layouts[0].descs.size());

    std::atomic<size_t> next_shard{0};
    std::atomic<size_t> done_shards{0};
    std::atomic<uint64_t> tensors_packed{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;

    std::atomic<int> next_janght{0};
    auto janght_worker = [&]() {
        for (int j; !failed.load() && (j = next_janght.fetch_add(1)) < kNumLayers * 3 * kJanghtFields;) {
            const int layer = j / (3 * kJanghtFields), proj = (j / kJanghtFields) % 3, field = j % kJanghtFields;
            if (!janght[layer].has(proj, field) || janght_pack_proj(proj, field) != proj) continue;
            if (!write_janght_tensor(out_fds, layouts, layer, proj, field, janght[layer].t[proj][field])) {
                std::lock_guard<std::mutex> lk(err_mu);
                std::fprintf(stderr, "[hy41_pack] ERROR: failed packing %s\n", janght_pack_name(layer, proj, field).c_str());
                failed.store(true);
                return;
            }
            tensors_packed.fetch_add(1);
        }
    };

    auto worker = [&]() {
        std::vector<uint8_t> raw_buf;
        std::vector<float> f32_buf;
        std::vector<uint16_t> bf16_buf;

        while (!failed.load(std::memory_order_relaxed)) {
            size_t si = next_shard.fetch_add(1);
            if (si >= shards.size()) break;
            const std::string& sh = shards[si];
            const std::string sh_path = model_dir + "/" + sh;

            std::unordered_map<std::string, SafetensorInfo> hdr;
            if (!parse_safetensors_header(sh_path, hdr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing shard header %s\n", sh_path.c_str());
                failed.store(true);
                return;
            }
            int fd = ::open(sh_path.c_str(), O_RDONLY);
            if (fd < 0) {
                std::lock_guard<std::mutex> lk(err_mu);
                std::fprintf(stderr, "[hy41_pack] ERROR: open(%s)\n", sh_path.c_str());
                failed.store(true);
                return;
            }

            for (const std::string& name : shard_tensors[sh]) {
                auto it = hdr.find(name);
                if (it == hdr.end()) continue;
                const SafetensorInfo& ti = it->second;

                // Handle giant SSD-resident Engram tables via streaming copy!
                if (name.find(".engram_layer.multi_head_embedding.embedding.weight") != std::string::npos) {
                    int layer = std::atoi(name.c_str() + 13); // "model.layers."
                    if (!skip_engram) {
                        std::string dst = engram_dir + "/engram_L" + std::to_string(layer) + ".bin";
                        std::fprintf(stderr, "[hy41_pack] Streaming Engram L%d (%.2f GiB) -> %s\n",
                                     layer, ti.nbytes / double(1ULL << 30), dst.c_str());
                        if (!extract_engram_stream(fd, ti.data_off, ti.nbytes, dst)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            std::fprintf(stderr, "[hy41_pack] ERROR: streaming Engram L%d failed\n", layer);
                            failed.store(true);
                            ::close(fd);
                            return;
                        }
                    }
                    tensors_packed.fetch_add(1);
                    continue;
                }

                raw_buf.resize(static_cast<size_t>(ti.nbytes));
                if (!pread_exact(fd, raw_buf.data(), raw_buf.size(), ti.data_off)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    std::fprintf(stderr, "[hy41_pack] ERROR: pread %s from %s\n", name.c_str(), sh.c_str());
                    failed.store(true);
                    ::close(fd);
                    return;
                }

                auto as_bf16 = [&]() -> const uint16_t* {
                    size_t elems = (ti.dtype == "BF16" || ti.dtype == "F16") ? (ti.nbytes / 2) : (ti.nbytes / 4);
                    if (ti.dtype == "BF16") return reinterpret_cast<const uint16_t*>(raw_buf.data());
                    bf16_buf.resize(elems);
                    convert_to_bf16(ti.dtype, raw_buf.data(), elems, bf16_buf.data());
                    return bf16_buf.data();
                };
                auto as_f32 = [&]() -> const float* {
                    size_t elems = (ti.dtype == "F32") ? (ti.nbytes / 4) : (ti.nbytes / 2);
                    if (ti.dtype == "F32") return reinterpret_cast<const float*>(raw_buf.data());
                    f32_buf.resize(elems);
                    convert_to_f32(ti.dtype, raw_buf.data(), elems, f32_buf.data());
                    return f32_buf.data();
                };

                bool ok = true;

                // 1. Global trunk
                if (name == "model.embed_tokens.weight") {
                    ok = write_all_ranks(out_fds, layouts, "embed_tokens", 0, as_bf16(), size_t(kVocab) * kHidden * 2);
                } else if (name == "lm_head.weight") {
                    ok = write_row_sharded(out_fds, layouts, "lm_head", 0,
                                           reinterpret_cast<const uint8_t*>(as_bf16()), kVocab, kHidden * 2);
                } else if (name == "model.norm.weight") {
                    ok = write_all_ranks(out_fds, layouts, "final_norm", 0, as_bf16(), kHidden * 2);
                } else if (name == "model.hc_head.hc_head_fn") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.fn", 0, as_f32(), kHcMult * kHcMult * kHidden * 4);
                } else if (name == "model.hc_head.hc_head_base") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.base", 0, as_f32(), kHcMult * 4);
                } else if (name == "model.hc_head.hc_head_scale") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.scale", 0, as_f32(), 4);
                }
                // 2. Backbone layers 0..41
                else if (name.rfind("model.layers.", 0) == 0) {
                    size_t d1 = name.find('.', 13);
                    int layer = std::atoi(name.substr(13, d1 - 13).c_str());
                    std::string tail = name.substr(d1 + 1);
                    std::string p = "L" + std::to_string(layer) + ".";
                    const int H = num_heads_for_layer(layer);

                    // Fast path: NVFP4 routed experts (251,904 tensors!)
                    if (tail.rfind("mlp.experts.", 0) == 0) {
                        size_t d2 = tail.find('.', 12);
                        int exp = std::atoi(tail.substr(12, d2 - 12).c_str());
                        std::string et = tail.substr(d2 + 1);
                        const uint64_t inter_loc = static_cast<uint64_t>(kMoeInter / tp);

                        if (et == "gate_proj.weight_packed" || et == "up_proj.weight_packed") {
                            const bool is_up = (et[0] == 'u');
                            const uint64_t row_b = kLatentDim / 2;
                            const uint64_t exp_stride = (2 * inter_loc) * row_b;
                            const uint64_t sub = static_cast<uint64_t>(exp) * exp_stride + (is_up ? inter_loc * row_b : 0);
                            ok = write_row_sharded(out_fds, layouts, p + "moe.exp_gu_w", sub, raw_buf.data(), kMoeInter, row_b);
                        } else if (et == "gate_proj.weight_scale" || et == "up_proj.weight_scale") {
                            const bool is_up = (et[0] == 'u');
                            const uint64_t row_b = kLatentDim / 16;
                            const uint64_t exp_stride = (2 * inter_loc) * row_b;
                            const uint64_t sub = static_cast<uint64_t>(exp) * exp_stride + (is_up ? inter_loc * row_b : 0);
                            ok = write_row_sharded(out_fds, layouts, p + "moe.exp_gu_s", sub, raw_buf.data(), kMoeInter, row_b);
                        } else if (et == "gate_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_g_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "up_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_u_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "gate_proj.input_global_scale") {
                            float igs = as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_gu_in_gs", static_cast<uint64_t>(exp) * 4, &igs, 4);
                        } else if (et == "down_proj.weight_packed") {
                            const uint64_t exp_stride = static_cast<uint64_t>(kLatentDim) * (inter_loc / 2);
                            ok = write_col_sharded(out_fds, layouts, p + "moe.exp_dn_w",
                                                   static_cast<uint64_t>(exp) * exp_stride,
                                                   raw_buf.data(), kLatentDim, kMoeInter / 2);
                        } else if (et == "down_proj.weight_scale") {
                            const uint64_t exp_stride = static_cast<uint64_t>(kLatentDim) * (inter_loc / 16);
                            ok = write_col_sharded(out_fds, layouts, p + "moe.exp_dn_s",
                                                   static_cast<uint64_t>(exp) * exp_stride,
                                                   raw_buf.data(), kLatentDim, kMoeInter / 16);
                        } else if (et == "down_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_dn_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "down_proj.input_global_scale") {
                            float igs = as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_dn_in_gs", static_cast<uint64_t>(exp) * 4, &igs, 4);
                        }
                    }
                    // iHC & norms
                    else if (tail == "hc_attn_layer.hc_pre.hc_fn")    ok = write_all_ranks(out_fds, layouts, p + "hc_attn.fn", 0, as_f32(), 8 * 4 * kHidden * 4);
                    else if (tail == "hc_attn_layer.hc_pre.hc_base")  ok = write_all_ranks(out_fds, layouts, p + "hc_attn.base", 0, as_f32(), 8 * 4);
                    else if (tail == "hc_attn_layer.hc_pre.hc_scale") ok = write_all_ranks(out_fds, layouts, p + "hc_attn.scale", 0, as_f32(), 2 * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_fn")     ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.fn", 0, as_f32(), 8 * 4 * kHidden * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_base")   ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.base", 0, as_f32(), 8 * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_scale")  ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.scale", 0, as_f32(), 2 * 4);
                    else if (tail == "input_layernorm.weight")        ok = write_all_ranks(out_fds, layouts, p + "input_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "post_attention_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_attn_norm", 0, as_bf16(), kHidden * 2);
                    // Attention
                    else if (tail == "self_attn.q_a_proj.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.qkvl_w", 0, as_bf16(), size_t(kQLoraRank) * kHidden * 2);
                    } else if (tail == "self_attn.kv_a_proj_with_mqa.weight") {
                        uint64_t sub = uint64_t(kQLoraRank) * kHidden * 2;
                        ok = write_all_ranks(out_fds, layouts, p + "attn.qkvl_w", sub, as_bf16(), size_t(kKvLoraRank + kQkRopeDim) * kHidden * 2);
                    } else if (tail == "self_attn.linear_gate.weight") {
                        uint64_t sub = uint64_t(kQLoraRank + kKvLoraRank + kQkRopeDim) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "attn.qkvl_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H * kVHeadDim, kHidden * 2);
                    } else if (tail == "self_attn.q_a_layernorm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.q_a_norm", 0, as_bf16(), kQLoraRank * 2);
                    } else if (tail == "self_attn.q_b_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, p + "attn.q_b_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H * kQkHeadDim, kQLoraRank * 2);
                    } else if (tail == "self_attn.kv_a_layernorm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.kv_a_norm", 0, as_bf16(), kKvLoraRank * 2);
                    } else if (tail == "self_attn.kv_b_proj.weight") {
                        ok = write_kv_b_split(out_fds, layouts, p + "attn.w_uk", p + "attn.w_uv", as_bf16(), H);
                    } else if (tail == "self_attn.learnable_sink_param") {
                        ok = write_row_sharded(out_fds, layouts, p + "attn.sinks", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H, 2);
                    } else if (tail == "self_attn.o_proj.weight") {
                        ok = write_col_sharded(out_fds, layouts, p + "attn.o_proj_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, H * kVHeadDim * 2);
                    } else if (tail == "self_attn.post_proj_norm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.post_proj_norm", 0, as_bf16(), kHidden * 2);
                    }
                    // Compressed Indexer
                    else if (tail == "self_attn.compressed_indexer.query_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.q_proj", 0, as_bf16(), size_t(kIdxNumHeads * kIdxHeadDim) * kQLoraRank * 2);
                    else if (tail == "self_attn.compressed_indexer.head_weight_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.head_w_proj", 0, as_bf16(), size_t(kIdxNumHeads) * kHidden * 2);
                    else if (tail == "self_attn.compressed_indexer.token_key_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.tok_k_proj", 0, as_bf16(), size_t(kIdxHeadDim) * kHidden * 2);
                    else if (tail == "self_attn.compressed_indexer.token_key_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.tok_k_norm", 0, as_bf16(), kIdxHeadDim * 2);
                    else if (tail == "self_attn.compressed_indexer.key_value_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_val_w", 0, as_f32(), kIdxHeadDim * kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.key_gate_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_gate_w", 0, as_f32(), kIdxHeadDim * kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.key_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_norm_w", 0, as_f32(), kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.intra_group_ape")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.intra_ape", 0, as_f32(), kIdxCompressRatio * kIdxHeadDim * 4);
                    // Engram small weights
                    else if (tail.rfind("engram_layer.", 0) == 0) {
                        std::string eg = tail.substr(13);
                        if (eg == "lookup_table" && layer == kEngramLayerIds[0]) {
                            size_t n_in = ti.nbytes / 4;
                            const int32_t* src_i = reinterpret_cast<const int32_t*>(raw_buf.data());
                            int32_t pad_val = (kEngramPadId < static_cast<int>(n_in)) ? src_i[kEngramPadId] : 0;
                            std::vector<int32_t> padded(kVocab, pad_val);
                            std::memcpy(padded.data(), src_i, std::min<size_t>(n_in, kVocab) * 4);
                            ok = write_all_ranks(out_fds, layouts, "engram.lookup_table", 0, padded.data(), kVocab * 4);
                        } else if (eg.rfind("lookup_per_head_norms.", 0) == 0) {
                            int h = std::atoi(eg.c_str() + 22);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.head_norms", uint64_t(h) * kEngramHeadDim * 2, as_bf16(), kEngramHeadDim * 2);
                        } else if (eg == "value_proj.weight") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.val_w", 0, as_bf16(), size_t(kHidden) * kEngramDim * 2);
                        } else if (eg == "value_proj.bias") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.val_b", 0, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("key_projs.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 10);
                            if (eg.find(".weight") != std::string::npos)
                                ok = write_all_ranks(out_fds, layouts, p + "eng.key_w", uint64_t(c) * kHidden * kEngramDim * 2, as_bf16(), size_t(kHidden) * kEngramDim * 2);
                            else
                                ok = write_all_ranks(out_fds, layouts, p + "eng.key_b", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("norm_key.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 9);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.norm_key", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("norm_query.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 11);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.norm_query", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg == "unified_pre_gamma") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.pre_gamma", 0, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("unified_per_hc_scales.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 22);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.per_hc_scales", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        }
                    }
                    // Dense L0 MLP
                    else if (layer == 0 && tail == "mlp.gate_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, p + "dense.gu_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kDenseInter, kHidden * 2);
                    } else if (layer == 0 && tail == "mlp.up_proj.weight") {
                        uint64_t sub = uint64_t(kDenseInter / tp) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "dense.gu_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kDenseInter, kHidden * 2);
                    } else if (layer == 0 && tail == "mlp.down_proj.weight") {
                        ok = write_col_sharded(out_fds, layouts, p + "dense.dn_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDenseInter * 2);
                    } else if (layer == 0 && tail == "mlp.post_fc2_norm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "dense.post_fc2_norm", 0, as_bf16(), kHidden * 2);
                    }
                    // MoE non-expert weights
                    else if (tail == "mlp.gate.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.router_w", 0, as_bf16(), size_t(kNumRoutedExperts) * kHidden * 2);
                    else if (tail == "mlp.gate.e_score_correction_bias")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.router_bias", 0, as_f32(), kNumRoutedExperts * 4);
                    else if (tail == "mlp.routed_expert_down_proj.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.lat_dn_w", 0, as_bf16(), size_t(kLatentDim) * kHidden * 2);
                    else if (tail == "mlp.routed_expert_up_proj.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.lat_up_w", 0, as_bf16(), size_t(kHidden) * kLatentDim * 2);
                    else if (tail == "mlp.shared_experts.gate_proj.weight")
                        ok = write_row_sharded(out_fds, layouts, p + "moe.sh_gu_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kMoeInter, kHidden * 2);
                    else if (tail == "mlp.shared_experts.up_proj.weight") {
                        uint64_t sub = uint64_t(kMoeInter / tp) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "moe.sh_gu_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kMoeInter, kHidden * 2);
                    } else if (tail == "mlp.shared_experts.down_proj.weight")
                        ok = write_col_sharded(out_fds, layouts, p + "moe.sh_dn_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kMoeInter * 2);
                    else if (tail == "mlp.combine_output_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.combine_norm", 0, as_bf16(), kHidden * 2);
                }
                // 3. DFly2.1 layers
                else if (has_dfly2 && name.rfind("model.dfly_layers.", 0) == 0) {
                    std::string tail = name.substr(18);
                    if (tail == "mtp_fusion.enorm.weight")        ok = write_all_ranks(out_fds, layouts, "dfly.enorm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.hnorm.weight")   ok = write_all_ranks(out_fds, layouts, "dfly.hnorm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.eh_proj.weight") ok = write_all_ranks(out_fds, layouts, "dfly.eh_proj", 0, as_bf16(), size_t(kHidden) * 2 * kHidden * 2);
                    else if (tail == "mtp_fusion.gate")           ok = write_all_ranks(out_fds, layouts, "dfly.gate", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.gate1")          ok = write_all_ranks(out_fds, layouts, "dfly.gate1", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.gate2")          ok = write_all_ranks(out_fds, layouts, "dfly.gate2", 0, as_bf16(), kHidden * 2);
                    else if (tail == "final_norm.weight")         ok = write_all_ranks(out_fds, layouts, "dfly.final_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.hidden_norm.weight") ok = write_all_ranks(out_fds, layouts, "dfly.lc.hidden_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.embed_norm.weight")  ok = write_all_ranks(out_fds, layouts, "dfly.lc.embed_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.gate_proj.weight")   ok = write_all_ranks(out_fds, layouts, "dfly.lc.gu_w", 0, as_bf16(), size_t(kDflyLcInter) * 2 * kHidden * 2);
                    else if (tail == "logit_correction.up_proj.weight") {
                        uint64_t sub = uint64_t(kDflyLcInter) * 2 * kHidden * 2;
                        ok = write_all_ranks(out_fds, layouts, "dfly.lc.gu_w", sub, as_bf16(), size_t(kDflyLcInter) * 2 * kHidden * 2);
                    } else if (tail == "logit_correction.down_proj.weight") ok = write_all_ranks(out_fds, layouts, "dfly.lc.dn_w", 0, as_bf16(), size_t(kDflyLcRank) * kDflyLcInter * 2);
                    else if (tail == "logit_correction.out_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, "dfly.lc.out_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kVocab, kDflyLcRank * 2);
                    } else if (tail == "logit_correction.slot_scale")       ok = write_all_ranks(out_fds, layouts, "dfly.lc.slot_scale", 0, as_bf16(), kDflyMaxDraft * 2);
                    else if (tail == "confidence_head.proj.weight")         ok = write_all_ranks(out_fds, layouts, "dfly.conf.w", 0, as_bf16(), (kHidden + kDflyLcRank) * 2);
                    else if (tail == "confidence_head.proj.bias")           ok = write_all_ranks(out_fds, layouts, "dfly.conf.b", 0, as_bf16(), 2);
                    else if (tail[0] >= '0' && tail[0] <= '9') {
                        size_t d1 = tail.find('.');
                        int dl = std::atoi(tail.substr(0, d1).c_str());
                        std::string dt = tail.substr(d1 + 1);
                        std::string p = "dfly.L" + std::to_string(dl) + ".";
                        if (dt == "input_layernorm.weight")          ok = write_all_ranks(out_fds, layouts, p + "input_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "post_attention_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_attn_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "self_attn.q_a_proj.weight")  ok = write_all_ranks(out_fds, layouts, p + "qkvl_w", 0, as_bf16(), size_t(kQLoraRank) * kHidden * 2);
                        else if (dt == "self_attn.kv_a_proj_with_mqa.weight") {
                            uint64_t sub = uint64_t(kQLoraRank) * kHidden * 2;
                            ok = write_all_ranks(out_fds, layouts, p + "qkvl_w", sub, as_bf16(), size_t(kKvLoraRank + kQkRopeDim) * kHidden * 2);
                        } else if (dt == "self_attn.linear_gate.weight") {
                            uint64_t sub = uint64_t(kQLoraRank + kKvLoraRank + kQkRopeDim) * kHidden * 2;
                            ok = write_row_sharded(out_fds, layouts, p + "qkvl_w", sub,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads * kVHeadDim, kHidden * 2);
                        } else if (dt == "self_attn.q_a_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "q_a_norm", 0, as_bf16(), kQLoraRank * 2);
                        else if (dt == "self_attn.q_b_proj.weight")
                            ok = write_row_sharded(out_fds, layouts, p + "q_b_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads * kQkHeadDim, kQLoraRank * 2);
                        else if (dt == "self_attn.kv_a_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "kv_a_norm", 0, as_bf16(), kKvLoraRank * 2);
                        else if (dt == "self_attn.kv_b_proj.weight")
                            ok = write_kv_b_split(out_fds, layouts, p + "w_uk", p + "w_uv", as_bf16(), kDflyHeads);
                        else if (dt == "self_attn.learnable_sink_param")
                            ok = write_row_sharded(out_fds, layouts, p + "sinks", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads, 2);
                        else if (dt == "self_attn.o_proj.weight")
                            ok = write_col_sharded(out_fds, layouts, p + "o_proj_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDflyHeads * kVHeadDim * 2);
                        else if (dt == "self_attn.post_proj_norm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_proj_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "mlp.gate_proj.weight")
                            ok = write_row_sharded(out_fds, layouts, p + "mlp_gu_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyInter, kHidden * 2);
                        else if (dt == "mlp.up_proj.weight") {
                            uint64_t sub = uint64_t(kDflyInter / tp) * kHidden * 2;
                            ok = write_row_sharded(out_fds, layouts, p + "mlp_gu_w", sub,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyInter, kHidden * 2);
                        } else if (dt == "mlp.down_proj.weight")
                            ok = write_col_sharded(out_fds, layouts, p + "mlp_dn_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDflyInter * 2);
                    }
                }

                if (!ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    std::fprintf(stderr, "[hy41_pack] ERROR: failed packing tensor %s\n", name.c_str());
                    failed.store(true);
                    ::close(fd);
                    return;
                }
                tensors_packed.fetch_add(1);
            }
            ::close(fd);
            size_t d = done_shards.fetch_add(1) + 1;
            if (d % 16 == 0 || d == shards.size()) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[hy41_pack] Progress: %zu / %zu shards (%.1fs, %llu tensors)\n",
                             d, shards.size(), dt, static_cast<unsigned long long>(tensors_packed.load()));
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back([&]() { janght_worker(); worker(); });
    for (auto& th : pool) th.join();
    for (int fd : out_fds) if (fd >= 0) ::close(fd);

    if (failed.load()) {
        std::fprintf(stderr, "[hy41_pack] FAILED!\n");
        return 1;
    }

    // Copy tokenizer.json & config.json to out_dir for self-contained serving
    for (const char* fname : {"tokenizer.json", "config.json", "chat_template.jinja", "tokenizer_config.json"}) {
        std::string src = read_whole_file(model_dir + "/" + fname);
        if (!src.empty()) {
            int fd = ::open((out_dir + "/" + fname).c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if (fd >= 0) { pwrite_exact(fd, src.data(), src.size(), 0); ::close(fd); }
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[hy41_pack] SUCCESS! Packed TP=%d (%llu tensors) in %.1fs -> %s\n",
                 tp, static_cast<unsigned long long>(tensors_packed.load()), elapsed, out_dir.c_str());
    return 0;
}
