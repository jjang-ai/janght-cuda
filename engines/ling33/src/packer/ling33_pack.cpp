// ============================================================================
// ling33_pack.cpp — Single-Pass Streaming Safetensors -> rank{r}.ling33 Packer
//   Supports BOTH:
//     - dealignai/Ling-3.3-flash-UNCENSORED-JANGT1.5 (TP=1)
//     - dealignai/Ling-3.3-flash-UNCENSORED-JANGHT3.0 (TP=2)
//     - Bundled DSpark (dspark/dspark.safetensors, TP=1 & TP=2)
//
//   - Auto-dequants 8/6/4-bit affine (g64) and 8-bit affine (g32) non-expert tensors -> exact BF16
//   - Fuses KDA [q|k|v|f|g|b], MLA [q_a|kv_a|g], Dense/Shared [gate|up]
//   - Splits lossless BF16 kv_b_proj [16384,512] -> w_kc & w_vc [h_loc,128,512]
//   - Exact TP=2 H128/H32/u32 MoE down_proj sharding + lookahead halo + ocol remap
//   - Bounded RAM streaming (processes 1 layer at a time, writes 4096B aligned)
// ============================================================================

#include "ling33_config.h"
#include "../../include/ling33_json_fsm.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ling33;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "[ling33_pack] FATAL: %s\n", msg.c_str());
    std::exit(1);
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m |= 0x800000u;
        const int sh = 14 - e;
        const uint32_t half = (m >> sh) + ((m >> (sh - 1)) & 1u);
        return static_cast<uint16_t>(s | half);
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    // Rounding up can carry into the exponent, so add the two instead of joining the bits.
    const uint32_t h = (static_cast<uint32_t>(e) << 10) + ((m + 0x1000u) >> 13);
    return static_cast<uint16_t>(s | (h < 0x7C00u ? h : 0x7BFFu));
}

inline uint8_t f32_to_e4m3_cpu(float v) noexcept {
    const uint8_t s = (v < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(v);
    if (!(a > 0.0f)) return s;
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(a * 512.0f));
        if (m <= 0) return s;
        if (m >= 8) return static_cast<uint8_t>(s | 0x08u);
        return static_cast<uint8_t>(s | static_cast<uint8_t>(m));
    }
    int e_unb = 0;
    float frac = std::frexp(a, &e_unb) * 2.0f;
    --e_unb;
    int e = e_unb + 7;
    int m = static_cast<int>(std::nearbyint((frac - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e; }
    if (e >= 15 && m >= 7) { e = 15; m = 6; }
    return static_cast<uint8_t>(s | (e << 3) | m);
}

inline uint8_t ceil_pow2_ue8m0_cpu(float val) noexcept {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits;
    std::memcpy(&bits, &val, 4);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

inline size_t swz128x4_off_cpu(int r, int kb, int kb_pad) noexcept {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(kb_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

inline size_t align256_cpu(size_t x) noexcept { return (x + 255ULL) & ~255ULL; }

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct StEntry {
    std::string file;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_off = 0; // absolute byte offset in file
    uint64_t nbytes   = 0;
};

// Eight words per scale can mean either 32 bytes or 64 nibbles.
// The input width of the layer distinguishes the two layouts.
static int affine_bits(uint64_t cols, uint64_t words, uint64_t groups) {
    if (!groups || cols % groups) return 0;
    const auto gs = cols / groups;
    if ((gs == 32 || gs == 64) && words == cols / 4) return 8;
    if (gs == 64 && words == groups * 12) return 6;
    if (gs == 64 && words == groups * 8) return 4;
    return 0;
}

// Minimal safetensors header parser (handles nested {"dtype":..., "shape":[...], "data_offsets":[a,b]})
class SafetensorsIndex {
public:
    bool add_file(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (512ULL << 20)) {
            std::fclose(f);
            return false;
        }
        std::string hdr(static_cast<size_t>(hlen), '\0');
        if (std::fread(hdr.data(), 1, static_cast<size_t>(hlen), f) != static_cast<size_t>(hlen)) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);

        const uint64_t base = 8ULL + hlen;
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
        };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return "";
            ++pos;
            std::string s;
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) { ++pos; s.push_back(hdr[pos++]); }
                else s.push_back(hdr[pos++]);
            }
            if (pos < hdr.size() && hdr[pos] == '"') ++pos;
            return s;
        };
        auto parse_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
                v = v * 10ULL + static_cast<uint64_t>(hdr[pos++] - '0');
            }
            return v;
        };
        auto skip_val = [&]() {
            skip_ws();
            if (pos >= hdr.size()) return;
            if (hdr[pos] == '"') { parse_str(); return; }
            if (hdr[pos] == '{' || hdr[pos] == '[') {
                char open = hdr[pos], close = (open == '{') ? '}' : ']';
                int dep = 0;
                while (pos < hdr.size()) {
                    if (hdr[pos] == '"') { parse_str(); continue; }
                    if (hdr[pos] == open) ++dep;
                    else if (hdr[pos] == close) { --dep; ++pos; if (dep == 0) return; continue; }
                    ++pos;
                }
                return;
            }
            while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
        };

        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;
        while (pos < hdr.size()) {
            skip_ws();
            if (hdr[pos] == '}') break;
            if (hdr[pos] == ',') { ++pos; continue; }
            std::string key = parse_str();
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ':') ++pos;
            skip_ws();
            if (key == "__metadata__") { skip_val(); continue; }
            if (pos >= hdr.size() || hdr[pos] != '{') { skip_val(); continue; }
            ++pos;
            StEntry e{};
            e.file = path;
            uint64_t o0 = 0, o1 = 0;
            while (pos < hdr.size()) {
                skip_ws();
                if (hdr[pos] == '}') { ++pos; break; }
                if (hdr[pos] == ',') { ++pos; continue; }
                std::string fk = parse_str();
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                skip_ws();
                if (fk == "dtype") {
                    e.dtype = parse_str();
                } else if (fk == "shape") {
                    if (hdr[pos] == '[') ++pos;
                    while (pos < hdr.size()) {
                        skip_ws();
                        if (hdr[pos] == ']') { ++pos; break; }
                        if (hdr[pos] == ',') { ++pos; continue; }
                        e.shape.push_back(parse_u64());
                    }
                } else if (fk == "data_offsets") {
                    if (hdr[pos] == '[') ++pos;
                    o0 = parse_u64();
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                    o1 = parse_u64();
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == ']') ++pos;
                } else {
                    skip_val();
                }
            }
            e.data_off = base + o0;
            e.nbytes   = (o1 >= o0) ? (o1 - o0) : 0;
            auto [it_ins, inserted] = map_.emplace(key, std::move(e));
            if (!inserted) die("Duplicate tensor in safetensors shards: " + key + " (" + it_ins->second.file + " and " + path + ")");
        }
        return true;
    }

    bool has(const std::string& k) const { return map_.find(k) != map_.end(); }
    const StEntry& get(const std::string& k) const {
        auto it = map_.find(k);
        if (it == map_.end()) die("Missing tensor in safetensors: " + k);
        return it->second;
    }

    std::vector<uint8_t> read_raw(const std::string& k) const {
        const auto& e = get(k);
        std::vector<uint8_t> buf(static_cast<size_t>(e.nbytes));
        int fd = ::open(e.file.c_str(), O_RDONLY);
        if (fd < 0) die("Cannot open " + e.file);
        size_t done = 0;
        while (done < buf.size()) {
            ssize_t r = ::pread(fd, buf.data() + done, buf.size() - done, static_cast<off_t>(e.data_off + done));
            if (r <= 0) { ::close(fd); die("Short pread on " + e.file + " for " + k); }
            done += static_cast<size_t>(r);
        }
        ::close(fd);
        return buf;
    }

    // Read a linear or 1D/2D tensor as BF16, automatically dequantizing affine U32+scales+biases if present!
    std::vector<uint16_t> read_as_bf16(const std::string& prefix, uint64_t affine_cols = kHidden,
                                       uint64_t* out_r = nullptr, uint64_t* out_c = nullptr) const {
        const std::string w_key = prefix + ".weight";
        const std::string s_key = prefix + ".scales";
        const std::string b_key = prefix + ".biases";

        if (has(w_key) && has(s_key) && has(b_key)) {
            const auto& ew = get(w_key);
            const auto& es = get(s_key);
            const uint64_t N = ew.shape[0];
            const uint64_t W_u32 = ew.shape[1];
            const uint64_t G = es.shape[1];
            const auto raw_w = read_raw(w_key);
            const auto raw_s = read_raw(s_key);
            const auto raw_b = read_raw(b_key);

            const uint64_t K = affine_cols;
            const int bits = affine_bits(K, W_u32, G);
            if (!bits) die("Unsupported affine shape for " + prefix + " W_u32=" + std::to_string(W_u32) + " G=" + std::to_string(G));
            const uint64_t gs = K / G;
            if (out_r) *out_r = N;
            if (out_c) *out_c = K;

            std::vector<uint16_t> out(static_cast<size_t>(N * K));
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(raw_w.data());
            const bool s_bf16 = (es.dtype == "BF16");
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(raw_s.data());
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw_b.data());

            auto get_sb = [&](const uint16_t* p, size_t idx) -> float {
                return s_bf16 ? bf16_to_f32(p[idx]) : f16_to_f32(p[idx]);
            };

            for (uint64_t r = 0; r < N; ++r) {
                uint16_t* dst = out.data() + r * K;
                const uint32_t* wr = wp + r * W_u32;
                for (uint64_t g = 0; g < G; ++g) {
                    const float sc = get_sb(sp, static_cast<size_t>(r * G + g));
                    const float bi = get_sb(bp, static_cast<size_t>(r * G + g));
                    const uint64_t k0 = g * gs;
                    if (bits == 8) {
                        const uint8_t* wb = reinterpret_cast<const uint8_t*>(wr) + k0;
                        for (uint64_t i = 0; i < gs; ++i) {
                            dst[k0 + i] = f32_to_bf16(static_cast<float>(wb[i]) * sc + bi);
                        }
                    } else if (bits == 4) {
                        for (uint64_t w = 0; w < 8; ++w) {
                            const uint32_t word = wr[g * 8 + w];
                            for (int s = 0; s < 8; ++s) {
                                const uint32_t q = (word >> (s * 4)) & 0xFu;
                                dst[k0 + w * 8 + s] = f32_to_bf16(static_cast<float>(q) * sc + bi);
                            }
                        }
                    } else { // 6-bit
                        const uint32_t* wg = wr + g * 12;
                        for (uint64_t i = 0; i < gs; ++i) {
                            const uint32_t bit = static_cast<uint32_t>(i * 6);
                            const uint32_t wi = bit >> 5, sh = bit & 31u;
                            uint32_t q = (wg[wi] >> sh);
                            if (sh > 26u) q |= (wg[wi + 1] << (32u - sh));
                            dst[k0 + i] = f32_to_bf16(static_cast<float>(q & 0x3Fu) * sc + bi);
                        }
                    }
                }
            }
            return out;
        }

        const std::string key = has(w_key) ? w_key : prefix;
        const auto& e = get(key);
        const auto raw = read_raw(key);
        if (out_r) *out_r = e.shape.empty() ? 1 : e.shape[0];
        if (out_c) *out_c = (e.shape.size() >= 2) ? e.shape[1] : 1;

        if (e.dtype == "BF16") {
            std::vector<uint16_t> out(raw.size() / 2);
            std::memcpy(out.data(), raw.data(), raw.size());
            return out;
        } else if (e.dtype == "F16") {
            const size_t n = raw.size() / 2;
            std::vector<uint16_t> out(n);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(f16_to_f32(src[i]));
            return out;
        } else if (e.dtype == "F32") {
            const size_t n = raw.size() / 4;
            std::vector<uint16_t> out(n);
            const float* src = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(src[i]);
            return out;
        }
        die("Unsupported dtype " + e.dtype + " for " + key);
    }

    std::vector<float> read_as_f32(const std::string& key) const {
        const auto& e = get(key);
        const auto raw = read_raw(key);
        if (e.dtype == "F32") {
            std::vector<float> out(raw.size() / 4);
            std::memcpy(out.data(), raw.data(), raw.size());
            return out;
        } else if (e.dtype == "BF16") {
            const size_t n = raw.size() / 2;
            std::vector<float> out(n);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
            return out;
        } else if (e.dtype == "F16") {
            const size_t n = raw.size() / 2;
            std::vector<float> out(n);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
            return out;
        }
        die("Unsupported F32 conversion dtype " + e.dtype + " for " + key);
    }

private:
    std::unordered_map<std::string, StEntry> map_;
};

// A partial download can leave the only copy of a weight in an old shard.
void check_shard_index(const fs::path& dir, const SafetensorsIndex& shards) {
    const fs::path index = dir / "model.safetensors.index.json";
    std::error_code ec;
    if (fs::symlink_status(index, ec).type() == fs::file_type::not_found) return;
    auto warn = [&] {
        std::fprintf(stderr, "[ling33_pack] WARNING: Cannot read %s, using shard headers only\n", index.c_str());
    };
    if (!fs::is_regular_file(index, ec)) return warn();
    std::ifstream in(index);
    std::string text;
    json_fsm::JsonValue doc;
    if (!std::getline(in, text, '\0') || !in.eof() || !json_fsm::parse_json(text, doc)) return warn();
    const auto* weights = doc.find("weight_map");
    if (!weights || !weights->is_object()) return warn();

    // Check each file once. A full rename or merge may leave the old index behind.
    std::map<fs::path, bool> indexed;
    bool any_present = false;
    for (const auto& [key, shard] : weights->obj_val) {
        if (!shard.is_string() || shard.str_val.empty()) return warn();
        auto [it, added] = indexed.try_emplace((dir / shard.str_val).lexically_normal(), false);
        if (!added) continue;
        it->second = fs::exists(it->first, ec);
        if (ec) return warn();
        any_present |= it->second;
    }
    if (!any_present) return;

    for (const auto& [key, shard] : weights->obj_val) {
        const auto expected = (dir / shard.str_val).lexically_normal();
        if (indexed.at(expected) || !shards.has(key)) continue;
        const auto& actual = shards.get(key).file;
        if (!indexed.count(fs::path(actual).lexically_normal()))
            die("Expected " + key + " in " + expected.string() + ", found it in " + actual);
    }
}

// Streaming 4096B-aligned Pack Writer (writes header + descriptor table at end!)
class PackWriter {
public:
    PackWriter(const std::string& path, int rank, int world, bool has_dspark)
        : path_(path), rank_(rank), world_(world), has_dspark_(has_dspark)
    {
        fd_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd_ < 0) die("Cannot create pack file: " + path);
        // Reserve space for PackHeader (4096) + kPackMaxTensors * PackTensorDesc aligned to 4096
        const size_t table_bytes = static_cast<size_t>(kPackMaxTensors) * sizeof(PackTensorDesc);
        payload_off_ = ((sizeof(PackHeader) + table_bytes + kPackAlign - 1) / kPackAlign) * kPackAlign;
        cur_off_ = payload_off_;
        if (::ftruncate(fd_, static_cast<off_t>(payload_off_)) != 0) die("ftruncate failed");
    }

    // Keep the backbone and its descriptors untouched, even during recovery.
    static PackWriter open_for_dspark_patch(const std::string& path, int& out_rank, int& out_world) {
        PackWriter pw;
        pw.path_ = path;
        pw.fd_ = ::open(path.c_str(), O_RDWR);
        if (pw.fd_ < 0) die("Cannot open pack for DSpark patch: " + path);
        if (::flock(pw.fd_, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK) die("Cannot lock rank pack for patching: " + path);
        PackHeader hdr{};
        if (::pread(pw.fd_, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) die("Short read PackHeader");
        const bool retry = hdr.magic == kPackUpdating;
        if ((!retry && hdr.magic != kPackMagic) || hdr.version != kPackVersion ||
            (hdr.tp_world != 1 && hdr.tp_world != 2) || hdr.tp_rank >= hdr.tp_world ||
            hdr.payload_offset < sizeof(PackHeader) + kPackMaxTensors * sizeof(PackTensorDesc) ||
            hdr.payload_offset % kPackAlign ||
            (!retry && hdr.num_tensors > kPackMaxTensors)) die("Invalid ling33 pack header");
        out_rank  = static_cast<int>(hdr.tp_rank);
        out_world = static_cast<int>(hdr.tp_world);
        pw.rank_       = out_rank;
        pw.world_      = out_world;
        pw.has_dspark_ = true;
        pw.payload_off_ = hdr.payload_offset;

        // num_tensors and the ds.* entries may be torn. The full writer
        // always emits moe.proj_meta last in the immutable prefix.
        std::vector<PackTensorDesc> old_descs(retry ? kPackMaxTensors : hdr.num_tensors);
        const size_t tb = old_descs.size() * sizeof(PackTensorDesc);
        if (::pread(pw.fd_, old_descs.data(), tb, sizeof(PackHeader)) != static_cast<ssize_t>(tb)) die("Short read descs");
        struct stat st{};
        if (::fstat(pw.fd_, &st) != 0 || !S_ISREG(st.st_mode)) die("Cannot stat rank pack");
        uint64_t end = hdr.payload_offset;
        for (const auto& d : old_descs) {
            if (std::strncmp(d.name, "ds.", 3) == 0) die("DSpark precedes backbone boundary");
            if (d.offset < end || d.offset > uint64_t(st.st_size) || d.nbytes > uint64_t(st.st_size) - d.offset)
                die("Invalid or truncated backbone");
            end = d.offset + d.nbytes;
            pw.descs_.push_back(d);
            if (std::strncmp(d.name, "moe.proj_meta", sizeof(d.name)) == 0) break;
        }
        if (pw.descs_.empty() || std::strncmp(pw.descs_.back().name, "moe.proj_meta", sizeof(PackTensorDesc::name)) != 0)
            die("Missing backbone boundary");
        pw.backbone_ = pw.descs_.size();
        pw.cur_off_ = ((end + kPackAlign - 1) / kPackAlign) * kPackAlign;
        if (!retry) {
            for (size_t i = pw.backbone_; i < old_descs.size(); ++i) {
                const auto& d = old_descs[i];
                if (std::strncmp(d.name, "ds.", 3) || d.offset < pw.cur_off_)
                    die("Cannot patch a non-trailing DSpark section");
            }
        }
        std::printf("[ling33_pack] Opened %s (TP=%d rank=%d): kept %zu backbone tensors (%.2f GiB), replacing DSpark tail...\n",
                    path.c_str(), out_world, out_rank, pw.descs_.size(),
                    static_cast<double>(pw.cur_off_) / (1024.0 * 1024.0 * 1024.0));
        return pw;
    }

    PackWriter(PackWriter&& o) noexcept
        : path_(std::move(o.path_)), rank_(o.rank_), world_(o.world_), has_dspark_(o.has_dspark_),
          fd_(o.fd_), payload_off_(o.payload_off_), cur_off_(o.cur_off_), descs_(std::move(o.descs_)),
          backbone_(o.backbone_), staged_(std::move(o.staged_)) { o.fd_ = -1; }

    ~PackWriter() { if (fd_ >= 0) ::close(fd_); }

    bool patching() const { return backbone_ > 0; }

    void add_tensor(const std::string& name, TensorDtype dtype,
                    const std::vector<uint32_t>& shape, const void* data, size_t nbytes)
    {
        if (descs_.size() >= kPackMaxTensors) die("Exceeded kPackMaxTensors");
        cur_off_ = ((cur_off_ + kPackAlign - 1) / kPackAlign) * kPackAlign;
        PackTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.offset = cur_off_;
        d.nbytes = nbytes;
        d.dtype  = static_cast<uint32_t>(dtype);
        d.ndim   = static_cast<uint32_t>(std::min<size_t>(shape.size(), 4));
        for (uint32_t i = 0; i < d.ndim; ++i) d.shape[i] = shape[i];
        descs_.push_back(d);

        const uint8_t* p = static_cast<const uint8_t*>(data);
        if (backbone_) {
            // Stage only this rank's converted draft, including zero padding.
            staged_.emplace_back((nbytes + kPackAlign - 1) / kPackAlign * kPackAlign);
            if (nbytes) std::memcpy(staged_.back().data(), p, nbytes);
            cur_off_ += nbytes;
            return;
        }
        size_t done = 0;
        while (done < nbytes) {
            ssize_t w = ::pwrite(fd_, p + done, nbytes - done, static_cast<off_t>(cur_off_ + done));
            if (w <= 0) die("pwrite failed for " + name);
            done += static_cast<size_t>(w);
        }
        cur_off_ += nbytes;
    }

    void finalize() {
        cur_off_ = ((cur_off_ + kPackAlign - 1) / kPackAlign) * kPackAlign;
        PackHeader hdr{};
        hdr.magic            = kPackMagic;
        hdr.version          = kPackVersion;
        hdr.tp_rank          = static_cast<uint32_t>(rank_);
        hdr.tp_world         = static_cast<uint32_t>(world_);
        hdr.has_dspark       = has_dspark_ ? 1u : 0u;
        hdr.num_tensors      = static_cast<uint32_t>(descs_.size());
        hdr.payload_offset   = payload_off_;
        hdr.payload_bytes    = cur_off_ - payload_off_;
        hdr.total_file_bytes = cur_off_;

        if (backbone_) {
            commit_patch(hdr);
        } else {
            if (::ftruncate(fd_, static_cast<off_t>(cur_off_)) != 0) die("finalize ftruncate failed");
            if (::pwrite(fd_, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) die("write hdr failed");
            const size_t tb = descs_.size() * sizeof(PackTensorDesc);
            if (::pwrite(fd_, descs_.data(), tb, sizeof(PackHeader)) != static_cast<ssize_t>(tb)) die("write descs failed");
        }
        if (::fsync(fd_) != 0) die("Cannot sync pack: " + path_);
        if (::close(fd_) != 0) die("Cannot close pack: " + path_);
        fd_ = -1;
        std::printf("[ling33_pack] Rank %d/%d wrote %s: %u tensors, %.2f GiB\n",
                    rank_, world_, path_.c_str(), hdr.num_tensors,
                    static_cast<double>(hdr.total_file_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

private:
    void commit_patch(const PackHeader& hdr) {
        // Clear unused descriptors if the new draft has fewer tensors.
        descs_.resize(kPackMaxTensors);
        auto put = [&](uint64_t off, const void* data, size_t n) {
            if (::pwrite(fd_, data, n, static_cast<off_t>(off)) != static_cast<ssize_t>(n))
                die("DSpark write failed. Rerun --replace-dspark on " + path_);
        };
        auto sync = [&] {
            if (::fsync(fd_) != 0) die("DSpark sync failed. Rerun --replace-dspark on " + path_);
        };

        // The marker differs by one bit. Publish valid magic only after
        // both data and metadata are durable. finalize syncs it last.
        put(0, &kPackUpdating, sizeof(kPackUpdating));
        sync();
        for (size_t i = 0; i < staged_.size(); ++i)
            put(descs_[backbone_ + i].offset, staged_[i].data(), staged_[i].size());
        if (::ftruncate(fd_, static_cast<off_t>(cur_off_)) != 0)
            die("DSpark resize failed. Rerun --replace-dspark on " + path_);
        sync();

        put(sizeof(PackHeader) + backbone_ * sizeof(PackTensorDesc), descs_.data() + backbone_,
            (descs_.size() - backbone_) * sizeof(PackTensorDesc));
        constexpr size_t first = offsetof(PackHeader, has_dspark);
        put(first, reinterpret_cast<const uint8_t*>(&hdr) + first, offsetof(PackHeader, pad) - first);
        sync();
        put(0, &hdr.magic, sizeof(hdr.magic));
    }

    PackWriter() = default;
    std::string path_;
    int rank_ = 0, world_ = 1;
    bool has_dspark_ = false;
    int fd_ = -1;
    uint64_t payload_off_ = 0;
    uint64_t cur_off_ = 0;
    std::vector<PackTensorDesc> descs_;
    size_t backbone_ = 0;
    std::vector<std::vector<uint8_t>> staged_;
};

// Detect upstream zero-hole corruption in layernorm/scale weights!
// Only a warning in a fresh pack. A replacement stops here, before the working drafter is touched.
void warn_if_corrupted_norm(const std::string& name, const std::vector<uint16_t>& w, bool stop) {
    size_t zeros = 0;
    for (uint16_t b : w) if ((b & 0x7FFFu) == 0u) ++zeros;
    const double pct = w.empty() ? 0.0 : (100.0 * static_cast<double>(zeros) / static_cast<double>(w.size()));
    if (pct > 10.0) {
        std::fprintf(stderr,
            "[ling33_pack] WARNING: CORRUPTED TENSOR '%s' has %.1f%% exact zeros (%zu/%zu) — check upstream safetensors integrity!\n",
            name.c_str(), pct, zeros, w.size());
        if (stop) die("The new drafter is damaged. The pack was not changed.");
    }
}

// Multi-threaded Sylvester H32 + 4-bit OddCubicV2 JANGH quantizer for upstream BF16 per-expert DSpark weights!
//   Keys: dspark.layers.{L}.mlp.experts.{0..127}.{proj_name}.weight (BF16 [N_full, K_full])
//   Cosine similarity > 0.9994 vs BF16, packs 12.86 GiB BF16 -> 2.88 GiB (TP=1) / 1.44 GiB (TP=2) in ~10s!
MoeProjMeta pack_bf16_experts_to_jangh4(
    const SafetensorsIndex& idx, PackWriter& pw,
    const std::string& layer_pfx, const std::string& proj_name, const std::string& dst_pfx,
    int E, int N_full, int K_full, int rank, int world, bool col_shard)
{
    MoeProjMeta meta{};
    meta.kind    = kMoeJangh;
    meta.bits_x2 = 8u; // 4-bit OddCubicV2 JANGH (H32)

    const uint32_t N_loc = col_shard ? static_cast<uint32_t>(N_full) : static_cast<uint32_t>(N_full / world);
    const uint32_t K_loc = col_shard ? static_cast<uint32_t>(K_full / world) : static_cast<uint32_t>(K_full);
    const uint32_t n0    = col_shard ? 0u : static_cast<uint32_t>(rank) * N_loc;
    const uint32_t k0    = col_shard ? static_cast<uint32_t>(rank) * K_loc : 0u;
    const uint32_t w_loc = (K_loc >> 5) * 4u; // 4-bit: 8 weights/u32 -> K_loc/8 u32s!

    std::vector<uint32_t> pk_out(static_cast<size_t>(E) * N_loc * w_loc, 0u);
    std::vector<uint16_t> sc_out(static_cast<size_t>(E) * N_loc, 0u);

    // Exact 4-bit OddCubicV2 codebook (matches ling33_janght_moe.cu jangh_val<4>!)
    float cb[16];
    for (int c = 0; c < 16; ++c) {
        const float u = static_cast<float>(c) - 7.5f;
        cb[c] = u * (0.002100000000000002f * u * u + 0.2405f);
    }
    float mid[15];
    for (int c = 0; c < 15; ++c) mid[c] = 0.5f * (cb[c] + cb[c + 1]);

    const int n_thr = std::max(1, std::min<int>(E, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> threads;
    threads.reserve(n_thr);

    auto worker = [&](int tid) {
        std::vector<float> rot(K_loc);
        std::vector<uint8_t> codes(K_loc);
        constexpr float kInvSqrt32 = 0.1767766952966369f;

        for (int e = tid; e < E; e += n_thr) {
            const std::string key = layer_pfx + ".mlp.experts." + std::to_string(e) + "." + proj_name;
            if (idx.has(key + ".weight")) {
                const auto& w = idx.get(key + ".weight");
                if (w.dtype == "BF16" && (w.shape.size() != 2 || w.nbytes != 2ULL * N_full * K_full))
                    die("Unexpected expert size for " + key);
            }
            uint64_t rows = 0, cols = 0;
            auto w_bf16 = idx.read_as_bf16(key, K_full, &rows, &cols);
            if (rows != static_cast<uint64_t>(N_full) || cols != static_cast<uint64_t>(K_full) ||
                w_bf16.size() != static_cast<size_t>(N_full) * K_full)
                die("Unexpected expert dimensions for " + key);
            for (uint32_t r = 0; r < N_loc; ++r) {
                const uint16_t* src_row = w_bf16.data() + static_cast<size_t>(n0 + r) * K_full + k0;
                // 1. Exact Sylvester FWHT-32 on each 32-element block
                double sum_sq = 0.0;
                for (uint32_t b = 0; b < K_loc; b += 32) {
                    float v[32];
                    for (int i = 0; i < 32; ++i) v[i] = bf16_to_f32(src_row[b + i]);
                    for (int step = 1; step < 32; step <<= 1) {
                        for (int i = 0; i < 32; i += step * 2) {
                            for (int j = 0; j < step; ++j) {
                                const float a = v[i + j], d = v[i + j + step];
                                v[i + j] = a + d;
                                v[i + j + step] = a - d;
                            }
                        }
                    }
                    for (int i = 0; i < 32; ++i) {
                        const float rv = v[i] * kInvSqrt32;
                        rot[b + i] = rv;
                        sum_sq += static_cast<double>(rv) * rv;
                    }
                }
                // 2. Optimal MSE scale + 4-bit OddCubicV2 quantization (2-step Lloyd-Max refinement!)
                float sc = std::sqrt(static_cast<float>(sum_sq / static_cast<double>(K_loc)));
                if (!(sc > 1e-8f)) sc = 1e-8f;
                for (int it = 0; it < 2; ++it) {
                    const float inv_sc = 1.0f / sc;
                    double num = 0.0, den = 0.0;
                    for (uint32_t i = 0; i < K_loc; ++i) {
                        const float x = rot[i] * inv_sc;
                        // Binary search over 15 sorted midpoints -> 4 compares!
                        int lo = 0, hi = 15;
                        while (lo < hi) {
                            const int m = (lo + hi) >> 1;
                            if (x > mid[m]) lo = m + 1;
                            else hi = m;
                        }
                        codes[i] = static_cast<uint8_t>(lo);
                        const float cv = cb[lo];
                        num += static_cast<double>(rot[i]) * cv;
                        den += static_cast<double>(cv) * cv;
                    }
                    if (den > 1e-12 && num > 0.0) sc = static_cast<float>(num / den);
                }
                const uint16_t sc_h = f32_to_f16(sc);
                const float sc_q = f16_to_f32(sc_h);
                const float inv_q = (sc_q > 1e-8f) ? (1.0f / sc_q) : 0.0f;
                sc_out[static_cast<size_t>(e) * N_loc + r] = sc_h;

                uint32_t* dst_w = pk_out.data() + (static_cast<size_t>(e) * N_loc + r) * w_loc;
                for (uint32_t wi = 0; wi < w_loc; ++wi) {
                    uint32_t word = 0u;
                    for (int s = 0; s < 8; ++s) {
                        const float x = rot[wi * 8 + s] * inv_q;
                        int lo = 0, hi = 15;
                        while (lo < hi) {
                            const int m = (lo + hi) >> 1;
                            if (x > mid[m]) lo = m + 1;
                            else hi = m;
                        }
                        word |= (static_cast<uint32_t>(lo) << (s * 4));
                    }
                    dst_w[wi] = word;
                }
            }
        }
    };

    for (int t = 0; t < n_thr; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    pw.add_tensor(dst_pfx + ".packed", kDtypeU32, {static_cast<uint32_t>(E), N_loc, w_loc}, pk_out.data(), pk_out.size() * 4);
    pw.add_tensor(dst_pfx + ".scale",  kDtypeF16, {static_cast<uint32_t>(E), N_loc},        sc_out.data(), sc_out.size() * 2);
    return meta;
}

struct PackedMxfp8 {
    std::vector<uint8_t> fp8;
    std::vector<uint8_t> scales;
};

PackedMxfp8 quantize_bf16_to_mxfp8_cpu(const uint16_t* bf16, int N, int K) {
    const int k_blk  = K >> 5;
    const int n_pad  = (N + 127) & ~127;
    const int kb_pad = (k_blk + 3) & ~3;
    const size_t raw_b = align256_cpu(static_cast<size_t>(N) * k_blk);
    const size_t swz_b = static_cast<size_t>(n_pad) * kb_pad;

    PackedMxfp8 out;
    out.fp8.resize(static_cast<size_t>(N) * K);
    out.scales.assign(raw_b + swz_b, 127u);
    uint8_t* sc_raw = out.scales.data();
    uint8_t* sc_swz = out.scales.data() + raw_b;

    for (int r = 0; r < N; ++r) {
        const uint16_t* row = bf16 + static_cast<size_t>(r) * K;
        uint8_t* dst = out.fp8.data() + static_cast<size_t>(r) * K;
        for (int kb = 0; kb < k_blk; ++kb) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = bf16_to_f32(row[kb * 32 + i]);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint8_t sc = ceil_pow2_ue8m0_cpu(amax * (1.0f / 448.0f));
            const uint32_t inv_u = static_cast<uint32_t>(254u - sc) << 23;
            float inv_sc;
            std::memcpy(&inv_sc, &inv_u, 4);
            for (int i = 0; i < 32; ++i) dst[kb * 32 + i] = f32_to_e4m3_cpu(vals[i] * inv_sc);
            sc_raw[static_cast<size_t>(r) * k_blk + kb] = sc;
            sc_swz[swz128x4_off_cpu(r, kb, kb_pad)] = sc;
        }
    }
    return out;
}

struct PackedQ8 {
    std::vector<int8_t>   q;
    std::vector<uint16_t> s;
};

PackedQ8 quantize_bf16_to_q8_cpu(const uint16_t* bf16, int N, int K) {
    const int k_blk = K >> 5;
    PackedQ8 out;
    out.q.resize(static_cast<size_t>(N) * K);
    out.s.resize(static_cast<size_t>(N) * k_blk);
    for (int r = 0; r < N; ++r) {
        const uint16_t* row = bf16 + static_cast<size_t>(r) * K;
        int8_t* dq = out.q.data() + static_cast<size_t>(r) * K;
        for (int kb = 0; kb < k_blk; ++kb) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = bf16_to_f32(row[kb * 32 + i]);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint16_t hs = f32_to_f16((amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f);
            const float esc = f16_to_f32(hs);
            const float isc = (esc > 0.0f) ? (1.0f / esc) : 0.0f;
            out.s[static_cast<size_t>(r) * k_blk + kb] = hs;
            for (int i = 0; i < 32; ++i) {
                int qi = (esc > 0.0f) ? static_cast<int>(std::nearbyint(vals[i] * isc)) : 0;
                dq[kb * 32 + i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
        }
    }
    return out;
}

inline void add_mxfp8_linear(PackWriter& pw, const std::string& pfx, const uint16_t* bf16, int N, int K) {
    auto mx = quantize_bf16_to_mxfp8_cpu(bf16, N, K);
    pw.add_tensor(pfx + ".fp8", kDtypeU8, {static_cast<uint32_t>(N), static_cast<uint32_t>(K)}, mx.fp8.data(), mx.fp8.size());
    pw.add_tensor(pfx + ".sc",  kDtypeU8, {static_cast<uint32_t>(mx.scales.size())}, mx.scales.data(), mx.scales.size());
}

// Slice 2D BF16 matrix [R, C] -> rows [r0, r0+rc), cols [c0, c0+cc)
std::vector<uint16_t> slice_bf16_2d(const std::vector<uint16_t>& src, size_t C,
                                    size_t r0, size_t rc, size_t c0, size_t cc) {
    std::vector<uint16_t> out(rc * cc);
    for (size_t r = 0; r < rc; ++r) {
        std::memcpy(out.data() + r * cc, src.data() + (r0 + r) * C + c0, cc * 2);
    }
    return out;
}

// Pack one MoE projection (gate_proj / up_proj / down_proj) for backbone or DSpark!
// col_shard == false: shard along N (rows of gate/up: [E, N_full -> N_loc, W])
// col_shard == true:  shard along K (cols of down: [E, 4096, W_full -> W_rank] + su/cs/ocol!)
MoeProjMeta pack_moe_proj(
    const SafetensorsIndex& idx, PackWriter& pw,
    const std::string& src_pfx, const std::string& dst_pfx,
    int E, int N_full, int K_full, int rank, int world, bool col_shard)
{
    MoeProjMeta meta{};
    const bool is_jangt = idx.has(src_pfx + ".jt_packed");
    const bool is_jangh = idx.has(src_pfx + ".tq2_packed");
    if (!is_jangt && !is_jangh) die("Neither jt_packed nor tq2_packed found for " + src_pfx);

    if (is_jangt) {
        meta.kind = kMoeJangt;
        const auto& ep = idx.get(src_pfx + ".jt_packed");
        const uint32_t W_full = static_cast<uint32_t>(ep.shape[2]);
        int bits_x2 = -1;
        for (int b2 = 2; b2 <= 6; ++b2) {
            if (jangt_words_for_k(static_cast<uint32_t>(K_full), static_cast<uint32_t>(b2)) == W_full) {
                bits_x2 = b2;
                break;
            }
        }
        if (bits_x2 < 0) die("Cannot detect JANGT bits_x2 for " + src_pfx + " K=" + std::to_string(K_full) + " W=" + std::to_string(W_full));
        meta.bits_x2 = static_cast<uint8_t>(bits_x2);

        const bool has_ocol = idx.has(src_pfx + ".jt_ocol");
        const bool has_cs   = idx.has(src_pfx + ".jt_cs");
        meta.has_cs = has_cs ? 1u : 0u;
        uint32_t ocol_w = 0;
        if (has_ocol) ocol_w = static_cast<uint32_t>(idx.get(src_pfx + ".jt_ocol").shape[1]);
        meta.ocol_w = static_cast<uint8_t>(ocol_w);

        const auto raw_pk = idx.read_raw(src_pfx + ".jt_packed");
        const auto sc_f32 = idx.read_as_f32(src_pfx + ".jt_scale");
        const auto su_f32 = idx.read_as_f32(src_pfx + ".jt_su");

        if (!col_shard) {
            // Row-shard N_full -> N_loc = N_full / world
            const uint32_t N_loc = static_cast<uint32_t>(N_full / world);
            const uint32_t n0    = static_cast<uint32_t>(rank) * N_loc;
            std::vector<uint32_t> pk_out(static_cast<size_t>(E) * N_loc * W_full);
            std::vector<float>    sc_out(static_cast<size_t>(E) * N_loc);
            const uint32_t* pk_src = reinterpret_cast<const uint32_t*>(raw_pk.data());
            for (int e = 0; e < E; ++e) {
                std::memcpy(pk_out.data() + static_cast<size_t>(e) * N_loc * W_full,
                            pk_src + (static_cast<size_t>(e) * N_full + n0) * W_full,
                            static_cast<size_t>(N_loc) * W_full * 4);
                std::memcpy(sc_out.data() + static_cast<size_t>(e) * N_loc,
                            sc_f32.data() + static_cast<size_t>(e) * N_full + n0,
                            static_cast<size_t>(N_loc) * 4);
            }
            pw.add_tensor(dst_pfx + ".packed", kDtypeU32, {static_cast<uint32_t>(E), N_loc, W_full}, pk_out.data(), pk_out.size() * 4);
            pw.add_tensor(dst_pfx + ".scale",  kDtypeF32, {static_cast<uint32_t>(E), N_loc}, sc_out.data(), sc_out.size() * 4);
            pw.add_tensor(dst_pfx + ".su",     kDtypeF32, {static_cast<uint32_t>(K_full)}, su_f32.data(), su_f32.size() * 4);
            if (has_cs) {
                const auto cs_f32 = idx.read_as_f32(src_pfx + ".jt_cs");
                pw.add_tensor(dst_pfx + ".cs", kDtypeF32, {static_cast<uint32_t>(E), static_cast<uint32_t>(K_full)}, cs_f32.data(), cs_f32.size() * 4);
            }
            if (has_ocol) {
                const auto raw_oc = idx.read_raw(src_pfx + ".jt_ocol");
                const auto raw_wo = idx.read_raw(src_pfx + ".jt_wout");
                pw.add_tensor(dst_pfx + ".ocol", kDtypeI32, {static_cast<uint32_t>(E), ocol_w}, raw_oc.data(), raw_oc.size());
                std::vector<uint16_t> wo_out(static_cast<size_t>(E) * N_loc * ocol_w);
                const uint16_t* wo_src = reinterpret_cast<const uint16_t*>(raw_wo.data());
                for (int e = 0; e < E; ++e) {
                    std::memcpy(wo_out.data() + static_cast<size_t>(e) * N_loc * ocol_w,
                                wo_src + (static_cast<size_t>(e) * N_full + n0) * ocol_w,
                                static_cast<size_t>(N_loc) * ocol_w * 2);
                }
                pw.add_tensor(dst_pfx + ".wout", kDtypeF16, {static_cast<uint32_t>(E), N_loc, ocol_w}, wo_out.data(), wo_out.size() * 2);
            }
        } else {
            // Col-shard K_full (1280) -> K_loc (1280/TP = 640 on TP=2 -> 5*H128 exact!)
            const uint32_t K_loc = static_cast<uint32_t>(K_full / world);
            const uint32_t k0    = static_cast<uint32_t>(rank) * K_loc;
            const uint32_t t0    = k0 / 2u;
            if ((t0 * static_cast<uint32_t>(bits_x2)) % 32u != 0u) die("Unaligned JANGT down_proj bit offset!");
            const uint32_t w_off = (t0 * static_cast<uint32_t>(bits_x2)) / 32u;
            const uint32_t w_loc = jangt_words_for_k(K_loc, static_cast<uint32_t>(bits_x2));
            const uint32_t copy_w = std::min<uint32_t>(w_loc, W_full - w_off);

            std::vector<uint32_t> pk_out(static_cast<size_t>(E) * N_full * w_loc, 0u);
            const uint32_t* pk_src = reinterpret_cast<const uint32_t*>(raw_pk.data());
            for (size_t row = 0; row < static_cast<size_t>(E) * N_full; ++row) {
                std::memcpy(pk_out.data() + row * w_loc, pk_src + row * W_full + w_off, static_cast<size_t>(copy_w) * 4);
            }
            pw.add_tensor(dst_pfx + ".packed", kDtypeU32, {static_cast<uint32_t>(E), static_cast<uint32_t>(N_full), w_loc}, pk_out.data(), pk_out.size() * 4);
            pw.add_tensor(dst_pfx + ".scale",  kDtypeF32, {static_cast<uint32_t>(E), static_cast<uint32_t>(N_full)}, sc_f32.data(), sc_f32.size() * 4);
            pw.add_tensor(dst_pfx + ".su",     kDtypeF32, {K_loc}, su_f32.data() + k0, static_cast<size_t>(K_loc) * 4);
            if (has_cs) {
                const auto cs_f32 = idx.read_as_f32(src_pfx + ".jt_cs");
                std::vector<float> cs_out(static_cast<size_t>(E) * K_loc);
                for (int e = 0; e < E; ++e) {
                    std::memcpy(cs_out.data() + static_cast<size_t>(e) * K_loc,
                                cs_f32.data() + static_cast<size_t>(e) * K_full + k0,
                                static_cast<size_t>(K_loc) * 4);
                }
                pw.add_tensor(dst_pfx + ".cs", kDtypeF32, {static_cast<uint32_t>(E), K_loc}, cs_out.data(), cs_out.size() * 4);
            }
            if (has_ocol) {
                auto raw_oc = idx.read_raw(src_pfx + ".jt_ocol");
                int32_t* oc = reinterpret_cast<int32_t*>(raw_oc.data());
                for (size_t i = 0; i < raw_oc.size() / 4; ++i) {
                    if (oc[i] >= static_cast<int32_t>(k0) && oc[i] < static_cast<int32_t>(k0 + K_loc))
                        oc[i] -= static_cast<int32_t>(k0);
                    else
                        oc[i] = -1;
                }
                pw.add_tensor(dst_pfx + ".ocol", kDtypeI32, {static_cast<uint32_t>(E), ocol_w}, raw_oc.data(), raw_oc.size());
                const auto raw_wo = idx.read_raw(src_pfx + ".jt_wout");
                pw.add_tensor(dst_pfx + ".wout", kDtypeF16, {static_cast<uint32_t>(E), static_cast<uint32_t>(N_full), ocol_w}, raw_wo.data(), raw_wo.size());
            }
        }
    } else {
        // JANGH v2 (OddCubicV2, H32): tq2_packed [E, N, (K/32)*bits], tq2_scales [E, N] F16
        meta.kind = kMoeJangh;
        const auto& ep = idx.get(src_pfx + ".tq2_packed");
        const uint32_t W_full = static_cast<uint32_t>(ep.shape[2]);
        const uint32_t bits = (W_full * 32u) / static_cast<uint32_t>(K_full);
        meta.bits_x2 = static_cast<uint8_t>(bits * 2u);
        const auto raw_pk = idx.read_raw(src_pfx + ".tq2_packed");
        const auto raw_sc = idx.read_raw(src_pfx + ".tq2_scales");
        const uint32_t* pk_src = reinterpret_cast<const uint32_t*>(raw_pk.data());
        const uint16_t* sc_src = reinterpret_cast<const uint16_t*>(raw_sc.data());

        if (!col_shard) {
            const uint32_t N_loc = static_cast<uint32_t>(N_full / world);
            const uint32_t n0    = static_cast<uint32_t>(rank) * N_loc;
            std::vector<uint32_t> pk_out(static_cast<size_t>(E) * N_loc * W_full);
            std::vector<uint16_t> sc_out(static_cast<size_t>(E) * N_loc);
            for (int e = 0; e < E; ++e) {
                std::memcpy(pk_out.data() + static_cast<size_t>(e) * N_loc * W_full,
                            pk_src + (static_cast<size_t>(e) * N_full + n0) * W_full,
                            static_cast<size_t>(N_loc) * W_full * 4);
                std::memcpy(sc_out.data() + static_cast<size_t>(e) * N_loc,
                            sc_src + static_cast<size_t>(e) * N_full + n0,
                            static_cast<size_t>(N_loc) * 2);
            }
            pw.add_tensor(dst_pfx + ".packed", kDtypeU32, {static_cast<uint32_t>(E), N_loc, W_full}, pk_out.data(), pk_out.size() * 4);
            pw.add_tensor(dst_pfx + ".scale",  kDtypeF16, {static_cast<uint32_t>(E), N_loc}, sc_out.data(), sc_out.size() * 2);
        } else {
            const uint32_t w_loc = W_full / static_cast<uint32_t>(world);
            const uint32_t w_off = static_cast<uint32_t>(rank) * w_loc;
            std::vector<uint32_t> pk_out(static_cast<size_t>(E) * N_full * w_loc);
            for (size_t row = 0; row < static_cast<size_t>(E) * N_full; ++row) {
                std::memcpy(pk_out.data() + row * w_loc, pk_src + row * W_full + w_off, static_cast<size_t>(w_loc) * 4);
            }
            pw.add_tensor(dst_pfx + ".packed", kDtypeU32, {static_cast<uint32_t>(E), static_cast<uint32_t>(N_full), w_loc}, pk_out.data(), pk_out.size() * 4);
            pw.add_tensor(dst_pfx + ".scale",  kDtypeF16, {static_cast<uint32_t>(E), static_cast<uint32_t>(N_full)}, raw_sc.data(), raw_sc.size());
        }
    }
    return meta;
}

// Check the source sizes before fixed-size copies and row slicing. A
// complete safetensors file can still describe a different draft model.
void check_dspark_patch(const SafetensorsIndex& idx) {
    auto check = [&](const std::string& key, uint64_t count, uint64_t bytes = 0) {
        const auto& x = idx.get(key);
        if (!bytes) {
            if (x.dtype != "F32" && x.dtype != "BF16" && x.dtype != "F16")
                die("Unexpected DSpark tensor type: " + key);
            bytes = x.dtype == "F32" ? 4 : 2;
        }
        if (x.nbytes != count * bytes) die("Unexpected DSpark tensor size: " + key);
    };
    auto linear = [&](const std::string& p, uint64_t rows, uint64_t cols = 1) {
        const auto key = idx.has(p + ".weight") ? p + ".weight" : p;
        const auto& x = idx.get(key);
        if (idx.has(p + ".scales") && idx.has(p + ".biases")) {
            const auto& s = idx.get(p + ".scales");
            if (x.shape.size() != 2 || x.shape[0] != rows || s.shape.size() != 2 ||
                s.shape[0] != rows || !affine_bits(cols, x.shape[1], s.shape[1]))
                die("Unexpected DSpark affine shape: " + p);
            check(key, rows * x.shape[1], 4);
            check(p + ".scales", rows * s.shape[1], 2);
            check(p + ".biases", rows * s.shape[1], 2);
        } else {
            if (cols > 1 && x.shape != std::vector<uint64_t>{rows, cols})
                die("Unexpected DSpark tensor shape: " + key);
            check(key, rows * cols);
        }
    };
    linear("dspark.target_proj", kHidden, 3 * kHidden);
    linear("dspark.target_norm", kHidden);
    linear("dspark.final_layernorm", kHidden);
    linear("dspark.markov_head.markov_w1", kVocab, kDsparkMarkovRank);
    linear("dspark.markov_head.markov_w2", kVocab, kDsparkMarkovRank);
    check("dspark.confidence_head.proj.weight", kHidden + kDsparkMarkovRank);
    check("dspark.confidence_head.proj.bias", 1);
    for (int i = 0; i < kDsparkLayers; ++i) {
        const auto l = "dspark.layers." + std::to_string(i) + ".";
        const auto a = l + "attention.";
        linear(l + "input_layernorm", kHidden);
        linear(l + "post_attention_layernorm", kHidden);
        linear(a + "q_a_proj", kQLoraRank, kHidden);
        linear(a + "kv_a_proj_with_mqa", kKvLoraRank + kQkRopeDim, kHidden);
        linear(a + "g_proj", kNumHeads, kHidden);
        linear(a + "q_a_layernorm", kQLoraRank);
        linear(a + "kv_a_layernorm", kKvLoraRank);
        linear(a + "q_b_proj", kNumHeads * kQkHeadDim, kQLoraRank);
        linear(a + "kv_b_proj", kNumHeads * (kQkNopeDim + kVHeadDim), kKvLoraRank);
        linear(a + "dense", kHidden, kNumHeads * kVHeadDim);
        linear(l + "mlp.gate", kDsparkExperts, kHidden);
        check(l + "mlp.gate.expert_bias", kDsparkExperts);
        for (std::string name : {"gate_proj", "up_proj", "down_proj"}) {
            const uint64_t n = name == "down_proj" ? kHidden : kMoeInter;
            const uint64_t k = name == "down_proj" ? kMoeInter : kHidden;
            linear(l + "mlp.shared_experts." + name, n, k);
            const auto e = l + "mlp.experts.";
            if (idx.has(e + "0.gate_proj.weight")) {
                for (int j = 0; j < kDsparkExperts; ++j) linear(e + std::to_string(j) + "." + name, n, k);
                continue;
            }
            const auto p = e + name + ".";
            const bool jt = idx.has(p + "jt_packed");
            const auto pk = p + (jt ? "jt_packed" : "tq2_packed");
            const auto& shape = idx.get(pk).shape;
            if (shape.size() != 3 || shape[0] != kDsparkExperts || shape[1] != n || shape[2] > k)
                die("Unexpected DSpark packed shape: " + pk);
            check(pk, kDsparkExperts * n * shape[2], 4);
            if (!jt) {
                if (shape[2] % (k / 32) || shape[2] < 2 * (k / 32) || shape[2] > 4 * (k / 32))
                    die("Unexpected DSpark JANGH width: " + pk);
                check(p + "tq2_scales", kDsparkExperts * n, 2);
                continue;
            }
            check(p + "jt_scale", kDsparkExperts * n);
            check(p + "jt_su", k);
            if (idx.has(p + "jt_cs")) check(p + "jt_cs", kDsparkExperts * k);
            if (idx.has(p + "jt_ocol")) {
                const auto& oc = idx.get(p + "jt_ocol").shape;
                if (oc.size() != 2 || oc[1] > 255) die("Unexpected outlier shape: " + p);
                check(p + "jt_ocol", kDsparkExperts * oc[1], 4);
                check(p + "jt_wout", kDsparkExperts * n * oc[1], 2);
            }
        }
    }
}

// Pack DSpark section (supports BOTH pre-quantized JANGT/JANGH AND clean upstream BF16 draft_model.safetensors!)
void pack_dspark_section(const SafetensorsIndex& ds_idx, PackWriter& pw, int rank, int tp_world) {
    const int h_loc     = kNumHeads / tp_world;
    const int moe_loc   = kMoeInter / tp_world;
    const int vocab_loc = kVocab / tp_world;

    auto tp = ds_idx.read_as_bf16("dspark.target_proj", 3 * kHidden);
    auto tn = ds_idx.read_as_bf16("dspark.target_norm");
    auto fn = ds_idx.read_as_bf16("dspark.final_layernorm");
    warn_if_corrupted_norm("dspark.target_norm", tn, pw.patching());
    warn_if_corrupted_norm("dspark.final_layernorm", fn, pw.patching());

    auto m1 = ds_idx.read_as_bf16("dspark.markov_head.markov_w1", kDsparkMarkovRank);
    auto m2 = ds_idx.read_as_bf16("dspark.markov_head.markov_w2", kDsparkMarkovRank);
    auto m2_s = slice_bf16_2d(m2, kDsparkMarkovRank, static_cast<size_t>(rank) * vocab_loc, vocab_loc, 0, kDsparkMarkovRank);
    auto cp = ds_idx.read_as_bf16("dspark.confidence_head.proj.weight");
    auto cb = ds_idx.read_as_f32("dspark.confidence_head.proj.bias");

    add_mxfp8_linear(pw, "ds.target_proj", tp.data(), kHidden, 3 * kHidden);
    pw.add_tensor("ds.target_norm", kDtypeBF16, {kHidden},              tn.data(), tn.size() * 2);
    pw.add_tensor("ds.final_norm",  kDtypeBF16, {kHidden},              fn.data(), fn.size() * 2);
    pw.add_tensor("ds.markov_w1",   kDtypeBF16, {kVocab, kDsparkMarkovRank}, m1.data(), m1.size() * 2);
    pw.add_tensor("ds.markov_w2",   kDtypeBF16, {static_cast<uint32_t>(vocab_loc), kDsparkMarkovRank}, m2_s.data(), m2_s.size() * 2);
    pw.add_tensor("ds.conf_proj",   kDtypeBF16, {kHidden + kDsparkMarkovRank}, cp.data(), cp.size() * 2);
    pw.add_tensor("ds.conf_bias",   kDtypeF32,  {1}, cb.data(), 4);

    std::vector<MoeProjMeta> ds_meta(kDsparkLayers * 3);
    const size_t r0_h = static_cast<size_t>(rank) * h_loc;
    const size_t r0_m = static_cast<size_t>(rank) * moe_loc;
    for (int L = 0; L < kDsparkLayers; ++L) {
        const std::string lp = "dspark.layers." + std::to_string(L);
        const std::string dp = "ds.L" + std::to_string(L);

        auto in_n = ds_idx.read_as_bf16(lp + ".input_layernorm");
        auto pa_n = ds_idx.read_as_bf16(lp + ".post_attention_layernorm");
        warn_if_corrupted_norm(lp + ".input_layernorm", in_n, pw.patching());
        warn_if_corrupted_norm(lp + ".post_attention_layernorm", pa_n, pw.patching());
        pw.add_tensor(dp + ".input_norm",     kDtypeBF16, {kHidden}, in_n.data(), in_n.size() * 2);
        pw.add_tensor(dp + ".post_attn_norm", kDtypeBF16, {kHidden}, pa_n.data(), pa_n.size() * 2);

        auto qa  = ds_idx.read_as_bf16(lp + ".attention.q_a_proj");
        auto kva = ds_idx.read_as_bf16(lp + ".attention.kv_a_proj_with_mqa");
        auto gp  = ds_idx.read_as_bf16(lp + ".attention.g_proj");
        const uint32_t qkvg_n = static_cast<uint32_t>(kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc);
        std::vector<uint16_t> qkvg(static_cast<size_t>(qkvg_n) * kHidden);
        size_t dr = 0;
        std::memcpy(qkvg.data() + dr * kHidden, qa.data(),  static_cast<size_t>(kQLoraRank) * kHidden * 2); dr += kQLoraRank;
        std::memcpy(qkvg.data() + dr * kHidden, kva.data(), static_cast<size_t>(kKvLoraRank + kQkRopeDim) * kHidden * 2); dr += kKvLoraRank + kQkRopeDim;
        std::memcpy(qkvg.data() + dr * kHidden, gp.data() + r0_h * kHidden, static_cast<size_t>(h_loc) * kHidden * 2);
        add_mxfp8_linear(pw, dp + ".mla.qkvg", qkvg.data(), static_cast<int>(qkvg_n), kHidden);

        auto qan  = ds_idx.read_as_bf16(lp + ".attention.q_a_layernorm");
        auto kvan = ds_idx.read_as_bf16(lp + ".attention.kv_a_layernorm");
        warn_if_corrupted_norm(lp + ".attention.q_a_layernorm", qan, pw.patching());
        warn_if_corrupted_norm(lp + ".attention.kv_a_layernorm", kvan, pw.patching());
        pw.add_tensor(dp + ".mla.q_a_norm",  kDtypeBF16, {kQLoraRank},  qan.data(),  qan.size() * 2);
        pw.add_tensor(dp + ".mla.kv_a_norm", kDtypeBF16, {kKvLoraRank}, kvan.data(), kvan.size() * 2);

        auto qb = ds_idx.read_as_bf16(lp + ".attention.q_b_proj", kQLoraRank);
        auto qb_s = slice_bf16_2d(qb, kQLoraRank, r0_h * kQkHeadDim, static_cast<size_t>(h_loc) * kQkHeadDim, 0, kQLoraRank);
        add_mxfp8_linear(pw, dp + ".mla.q_b", qb_s.data(), h_loc * kQkHeadDim, kQLoraRank);

        auto kvb = ds_idx.read_as_bf16(lp + ".attention.kv_b_proj", kKvLoraRank);
        std::vector<uint16_t> w_kc(static_cast<size_t>(h_loc) * kQkNopeDim * kKvLoraRank);
        std::vector<uint16_t> w_vc(static_cast<size_t>(h_loc) * kVHeadDim  * kKvLoraRank);
        for (int h = 0; h < h_loc; ++h) {
            const size_t gh = r0_h + h;
            const size_t sb = gh * (kQkNopeDim + kVHeadDim) * kKvLoraRank;
            std::memcpy(w_kc.data() + static_cast<size_t>(h) * kQkNopeDim * kKvLoraRank, kvb.data() + sb, static_cast<size_t>(kQkNopeDim) * kKvLoraRank * 2);
            std::memcpy(w_vc.data() + static_cast<size_t>(h) * kVHeadDim  * kKvLoraRank, kvb.data() + sb + static_cast<size_t>(kQkNopeDim) * kKvLoraRank, static_cast<size_t>(kVHeadDim) * kKvLoraRank * 2);
        }
        pw.add_tensor(dp + ".mla.w_kc", kDtypeBF16, {static_cast<uint32_t>(h_loc), kQkNopeDim, kKvLoraRank}, w_kc.data(), w_kc.size() * 2);
        pw.add_tensor(dp + ".mla.w_vc", kDtypeBF16, {static_cast<uint32_t>(h_loc), kVHeadDim,  kKvLoraRank}, w_vc.data(), w_vc.size() * 2);

        auto dn = ds_idx.read_as_bf16(lp + ".attention.dense", kNumHeads * kVHeadDim);
        auto dn_s = slice_bf16_2d(dn, kNumHeads * kVHeadDim, 0, kHidden, r0_h * kVHeadDim, static_cast<size_t>(h_loc) * kVHeadDim);
        add_mxfp8_linear(pw, dp + ".mla.dense", dn_s.data(), kHidden, h_loc * kVHeadDim);

        auto gw = ds_idx.read_as_bf16(lp + ".mlp.shared_experts.gate_proj");
        auto uw = ds_idx.read_as_bf16(lp + ".mlp.shared_experts.up_proj");
        auto dw = ds_idx.read_as_bf16(lp + ".mlp.shared_experts.down_proj", kMoeInter);
        std::vector<uint16_t> gu(static_cast<size_t>(2 * moe_loc) * kHidden);
        std::memcpy(gu.data(), gw.data() + r0_m * kHidden, static_cast<size_t>(moe_loc) * kHidden * 2);
        std::memcpy(gu.data() + static_cast<size_t>(moe_loc) * kHidden, uw.data() + r0_m * kHidden, static_cast<size_t>(moe_loc) * kHidden * 2);
        add_mxfp8_linear(pw, dp + ".sh.gu", gu.data(), 2 * moe_loc, kHidden);
        auto dw_s = slice_bf16_2d(dw, kMoeInter, 0, kHidden, r0_m, moe_loc);
        add_mxfp8_linear(pw, dp + ".sh.dn", dw_s.data(), kHidden, moe_loc);

        auto rw = ds_idx.read_as_bf16(lp + ".mlp.gate");
        auto rb = ds_idx.read_as_f32(lp + ".mlp.gate.expert_bias");
        pw.add_tensor(dp + ".moe.router_w", kDtypeBF16, {kDsparkExperts, kHidden}, rw.data(), rw.size() * 2);
        pw.add_tensor(dp + ".moe.router_b", kDtypeF32,  {kDsparkExperts},          rb.data(), rb.size() * 4);

        const bool upstream_bf16_experts = ds_idx.has(lp + ".mlp.experts.0.gate_proj.weight");
        if (upstream_bf16_experts) {
            std::printf("[ling33_pack] Rank %d: quantizing DSpark layer %d/3 BF16 128E -> 4-bit JANGH...\n", rank, L + 1);
            std::fflush(stdout);
            ds_meta[L * 3 + 0] = pack_bf16_experts_to_jangh4(ds_idx, pw, lp, "gate_proj", dp + ".moe.gate", kDsparkExperts, kMoeInter, kHidden, rank, tp_world, false);
            ds_meta[L * 3 + 1] = pack_bf16_experts_to_jangh4(ds_idx, pw, lp, "up_proj",   dp + ".moe.up",   kDsparkExperts, kMoeInter, kHidden, rank, tp_world, false);
            ds_meta[L * 3 + 2] = pack_bf16_experts_to_jangh4(ds_idx, pw, lp, "down_proj", dp + ".moe.down", kDsparkExperts, kHidden, kMoeInter, rank, tp_world, true);
        } else {
            ds_meta[L * 3 + 0] = pack_moe_proj(ds_idx, pw, lp + ".mlp.experts.gate_proj", dp + ".moe.gate", kDsparkExperts, kMoeInter, kHidden, rank, tp_world, false);
            ds_meta[L * 3 + 1] = pack_moe_proj(ds_idx, pw, lp + ".mlp.experts.up_proj",   dp + ".moe.up",   kDsparkExperts, kMoeInter, kHidden, rank, tp_world, false);
            ds_meta[L * 3 + 2] = pack_moe_proj(ds_idx, pw, lp + ".mlp.experts.down_proj", dp + ".moe.down", kDsparkExperts, kHidden, kMoeInter, rank, tp_world, true);
        }
    }
    pw.add_tensor("ds.proj_meta", kDtypeU32, {kDsparkLayers, 3}, ds_meta.data(), ds_meta.size() * sizeof(MoeProjMeta));
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir, out_dir, dspark_path, replace_dspark_pack;
    int tp_world = 1;
    const char* rank_arg = nullptr;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)               model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc)            out_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc)             tp_world = std::atoi(argv[++i]);
        else if (a == "--rank" && i + 1 < argc)           rank_arg = argv[++i];
        else if (a == "--dspark" && i + 1 < argc)         dspark_path = argv[++i];
        else if (a == "--replace-dspark" && i + 1 < argc) replace_dspark_pack = argv[++i];
        else die("Unknown arg: " + a);
    }

    // Fast in-place DSpark tail patcher (~12s without rewriting 98 GiB backbone!)
    if (!replace_dspark_pack.empty()) {
        if (dspark_path.empty() || !fs::exists(dspark_path)) {
            die("--replace-dspark requires --dspark <draft_model.safetensors>");
        }
        SafetensorsIndex ds_idx;
        if (!ds_idx.add_file(dspark_path)) die("Failed parsing DSpark: " + dspark_path);
        check_dspark_patch(ds_idx);
        int p_rank = 0, p_world = 1;
        PackWriter pw = PackWriter::open_for_dspark_patch(replace_dspark_pack, p_rank, p_world);
        pack_dspark_section(ds_idx, pw, p_rank, p_world);
        pw.finalize();
        if (p_world == 2) std::puts("[ling33_pack] Update both rank packs from the same draft before starting.");
        return 0;
    }

    if (model_dir.empty() || out_dir.empty() || (tp_world != 1 && tp_world != 2)) {
        std::fprintf(stderr, "Usage:\n"
                             "  ling33_pack --model <hf_dir> --out <pack_dir> --tp <1|2> [--rank <r>] [--dspark <file>]\n"
                             "  ling33_pack --replace-dspark <rank_pack.ling33> --dspark <draft_model.safetensors>\n");
        return 1;
    }

    int single_rank = -1;
    if (rank_arg) {
        char* end = nullptr;
        const long rank = std::strtol(rank_arg, &end, 10);
        if (end == rank_arg || *end || rank < 0 || rank >= tp_world)
            die("--rank must be an integer from 0 to " + std::to_string(tp_world - 1));
        single_rank = static_cast<int>(rank);
    }

    fs::create_directories(out_dir);

    // Refuse leaving a stale tokenizer.json from another model in a reused output dir (PR #161 parity)
    const bool src_has_tok = fs::exists(model_dir + "/tokenizer.json");
    if (!src_has_tok && fs::exists(out_dir + "/tokenizer.json")) {
        die("Model dir lacks tokenizer.json, refusing to leave stale tokenizer.json in " + out_dir);
    }
    if (!fs::exists(model_dir + "/generation_config.json") && fs::exists(out_dir + "/generation_config.json")) {
        die("Model dir lacks generation_config.json, refusing to leave stale generation_config.json in " + out_dir);
    }
    if (!src_has_tok) {
        std::fprintf(stderr, "[ling33_pack] WARNING: %s/tokenizer.json is missing\n", model_dir.c_str());
    }

    // Index all backbone safetensors in deterministic sorted order (PR #178 duplicate shard check!)
    std::vector<std::string> shard_paths;
    for (const auto& ent : fs::directory_iterator(model_dir)) {
        const auto p = ent.path().string();
        if (p.size() > 12 && p.compare(p.size() - 12, 12, ".safetensors") == 0) {
            shard_paths.push_back(p);
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    SafetensorsIndex bb_idx;
    for (const auto& p : shard_paths) {
        if (!bb_idx.add_file(p)) die("Failed parsing safetensors: " + p);
    }
    const int n_shards = static_cast<int>(shard_paths.size());
    if (n_shards == 0) die("No .safetensors files in " + model_dir);
    std::printf("[ling33_pack] Indexed %d backbone safetensors shards from %s\n", n_shards, model_dir.c_str());

    check_shard_index(model_dir, bb_idx);

    // Auto-detect bundled DSpark
    if (dspark_path.empty()) {
        const std::string auto_ds = model_dir + "/dspark/dspark.safetensors";
        if (fs::exists(auto_ds)) dspark_path = auto_ds;
    }
    SafetensorsIndex ds_idx;
    bool has_dspark = false;
    if (!dspark_path.empty()) {
        if (!ds_idx.add_file(dspark_path)) die("Cannot read DSpark file: " + dspark_path);
        has_dspark = true;
        std::printf("[ling33_pack] Indexed bundled DSpark: %s\n", dspark_path.c_str());
    }

    // Keep the previous ranks and tokenizer together until every input has
    // been read and all requested ranks have finished. die() calls exit().
    const std::string target = out_dir;
    out_dir += "/.ling33-XXXXXX";
    if (!::mkdtemp(out_dir.data())) die("Cannot stage pack in " + target);
    static const fs::path staging(out_dir);
    std::atexit([] {
        std::error_code ec;
        fs::remove_all(staging, ec);
    });

    const bool in_place = fs::equivalent(model_dir, target);
    for (const char* fn : {"config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"}) {
        if (!in_place && fs::exists(model_dir + "/" + fn)) {
            std::error_code ec;
            fs::copy_file(model_dir + "/" + fn, out_dir + "/" + fn, fs::copy_options::overwrite_existing, ec);
            if (ec) die(std::string("Failed copying ") + fn + " to " + out_dir + ": " + ec.message());
        }
    }

    const int r_beg = (single_rank >= 0) ? single_rank : 0;
    const int r_end = (single_rank >= 0) ? (single_rank + 1) : tp_world;

    const int h_loc       = kNumHeads / tp_world;
    const int kda_dim_loc = h_loc * kKdaHeadDim;
    const int dense_loc   = kDenseInter / tp_world;
    const int moe_loc     = kMoeInter / tp_world;
    const int vocab_loc   = kVocab / tp_world;

    for (int rank = r_beg; rank < r_end; ++rank) {
        const std::string out_file = out_dir + "/rank" + std::to_string(rank) + ".ling33";
        PackWriter pw(out_file, rank, tp_world, has_dspark);

        // 1. Embeddings (replicated), Final Norm (replicated), LM Head (vocab-sharded)
        {
            auto emb = bb_idx.read_as_bf16("model.word_embeddings");
            pw.add_tensor("embed_tokens", kDtypeBF16, {kVocab, kHidden}, emb.data(), emb.size() * 2);
        }
        {
            auto fn = bb_idx.read_as_bf16("model.norm");
            pw.add_tensor("final_norm", kDtypeBF16, {kHidden}, fn.data(), fn.size() * 2);
        }
        {
            auto lm = bb_idx.read_as_bf16("lm_head");
            auto lm_s = slice_bf16_2d(lm, kHidden, static_cast<size_t>(rank) * vocab_loc, vocab_loc, 0, kHidden);
            auto lm_q = quantize_bf16_to_q8_cpu(lm_s.data(), vocab_loc, kHidden);
            pw.add_tensor("lm_head.q8", kDtypeU8,  {static_cast<uint32_t>(vocab_loc), kHidden}, lm_q.q.data(), lm_q.q.size());
            pw.add_tensor("lm_head.sc", kDtypeF16, {static_cast<uint32_t>(vocab_loc), kHidden / 32}, lm_q.s.data(), lm_q.s.size() * 2);
        }

        // 2. All 72 Backbone Layers
        std::vector<MoeProjMeta> moe_meta(kNumMoeLayers * 3);
        for (int L = 0; L < kNumLayers; ++L) {
            const std::string lp = "model.layers." + std::to_string(L);
            const std::string dp = "L" + std::to_string(L);

            auto in_n = bb_idx.read_as_bf16(lp + ".input_layernorm");
            auto pa_n = bb_idx.read_as_bf16(lp + ".post_attention_layernorm");
            pw.add_tensor(dp + ".input_norm",     kDtypeBF16, {kHidden}, in_n.data(), in_n.size() * 2);
            pw.add_tensor(dp + ".post_attn_norm", kDtypeBF16, {kHidden}, pa_n.data(), pa_n.size() * 2);

            if (!is_mla_layer(L)) {
                // KDA Layer: fuse [q_loc | k_loc | v_loc | f_loc | g_loc | b_loc]
                auto q_w = bb_idx.read_as_bf16(lp + ".attention.q_proj");
                auto k_w = bb_idx.read_as_bf16(lp + ".attention.k_proj");
                auto v_w = bb_idx.read_as_bf16(lp + ".attention.v_proj");
                auto f_w = bb_idx.read_as_bf16(lp + ".attention.f_proj");
                auto g_w = bb_idx.read_as_bf16(lp + ".attention.g_proj");
                auto b_w = bb_idx.read_as_bf16(lp + ".attention.b_proj");

                const size_t r0_dim = static_cast<size_t>(rank) * kda_dim_loc;
                const size_t r0_h   = static_cast<size_t>(rank) * h_loc;
                const uint32_t fused_n = static_cast<uint32_t>(5 * kda_dim_loc + h_loc);
                std::vector<uint16_t> fused(static_cast<size_t>(fused_n) * kHidden);
                size_t dst_row = 0;
                auto append_rows = [&](const std::vector<uint16_t>& m, size_t r0, size_t cnt) {
                    std::memcpy(fused.data() + dst_row * kHidden, m.data() + r0 * kHidden, cnt * kHidden * 2);
                    dst_row += cnt;
                };
                append_rows(q_w, r0_dim, kda_dim_loc);
                append_rows(k_w, r0_dim, kda_dim_loc);
                append_rows(v_w, r0_dim, kda_dim_loc);
                append_rows(f_w, r0_dim, kda_dim_loc);
                append_rows(g_w, r0_dim, kda_dim_loc);
                append_rows(b_w, r0_h,   h_loc);
                add_mxfp8_linear(pw, dp + ".kda.qkvfgb", fused.data(), static_cast<int>(fused_n), kHidden);

                auto qc = slice_bf16_2d(bb_idx.read_as_bf16(lp + ".attention.q_conv1d"), 4, r0_dim, kda_dim_loc, 0, 4);
                auto kc = slice_bf16_2d(bb_idx.read_as_bf16(lp + ".attention.k_conv1d"), 4, r0_dim, kda_dim_loc, 0, 4);
                auto vc = slice_bf16_2d(bb_idx.read_as_bf16(lp + ".attention.v_conv1d"), 4, r0_dim, kda_dim_loc, 0, 4);
                pw.add_tensor(dp + ".kda.q_conv", kDtypeBF16, {static_cast<uint32_t>(kda_dim_loc), 4}, qc.data(), qc.size() * 2);
                pw.add_tensor(dp + ".kda.k_conv", kDtypeBF16, {static_cast<uint32_t>(kda_dim_loc), 4}, kc.data(), kc.size() * 2);
                pw.add_tensor(dp + ".kda.v_conv", kDtypeBF16, {static_cast<uint32_t>(kda_dim_loc), 4}, vc.data(), vc.size() * 2);

                auto alog = bb_idx.read_as_f32(lp + ".attention.A_log");
                auto dtb  = bb_idx.read_as_f32(lp + ".attention.dt_bias");
                pw.add_tensor(dp + ".kda.a_log",   kDtypeF32, {static_cast<uint32_t>(h_loc)}, alog.data() + r0_h, static_cast<size_t>(h_loc) * 4);
                pw.add_tensor(dp + ".kda.dt_bias", kDtypeF32, {static_cast<uint32_t>(kda_dim_loc)}, dtb.data() + r0_dim, static_cast<size_t>(kda_dim_loc) * 4);

                auto onw = bb_idx.read_as_bf16(lp + ".attention.o_norm");
                pw.add_tensor(dp + ".kda.o_norm", kDtypeBF16, {kKdaHeadDim}, onw.data(), onw.size() * 2);

                auto op = bb_idx.read_as_bf16(lp + ".attention.o_proj", kNumHeads * kKdaHeadDim);
                auto op_s = slice_bf16_2d(op, kNumHeads * kKdaHeadDim, 0, kHidden, r0_dim, kda_dim_loc);
                add_mxfp8_linear(pw, dp + ".kda.o_proj", op_s.data(), kHidden, kda_dim_loc);
            } else {
                // Sparse CSA-MLA Layer
                auto qa = bb_idx.read_as_bf16(lp + ".attention.q_a_proj");
                auto kva = bb_idx.read_as_bf16(lp + ".attention.kv_a_proj_with_mqa");
                auto gp = bb_idx.read_as_bf16(lp + ".attention.g_proj");
                const size_t r0_h = static_cast<size_t>(rank) * h_loc;
                const uint32_t qkvg_n = static_cast<uint32_t>(kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc);
                std::vector<uint16_t> qkvg(static_cast<size_t>(qkvg_n) * kHidden);
                size_t dr = 0;
                std::memcpy(qkvg.data() + dr * kHidden, qa.data(),  static_cast<size_t>(kQLoraRank) * kHidden * 2); dr += kQLoraRank;
                std::memcpy(qkvg.data() + dr * kHidden, kva.data(), static_cast<size_t>(kKvLoraRank + kQkRopeDim) * kHidden * 2); dr += kKvLoraRank + kQkRopeDim;
                std::memcpy(qkvg.data() + dr * kHidden, gp.data() + r0_h * kHidden, static_cast<size_t>(h_loc) * kHidden * 2);
                add_mxfp8_linear(pw, dp + ".mla.qkvg", qkvg.data(), static_cast<int>(qkvg_n), kHidden);

                auto qan = bb_idx.read_as_bf16(lp + ".attention.q_a_layernorm");
                auto kvan = bb_idx.read_as_bf16(lp + ".attention.kv_a_layernorm");
                pw.add_tensor(dp + ".mla.q_a_norm",  kDtypeBF16, {kQLoraRank},  qan.data(),  qan.size() * 2);
                pw.add_tensor(dp + ".mla.kv_a_norm", kDtypeBF16, {kKvLoraRank}, kvan.data(), kvan.size() * 2);

                auto qb = bb_idx.read_as_bf16(lp + ".attention.q_b_proj", kQLoraRank);
                auto qb_s = slice_bf16_2d(qb, kQLoraRank, r0_h * kQkHeadDim, static_cast<size_t>(h_loc) * kQkHeadDim, 0, kQLoraRank);
                add_mxfp8_linear(pw, dp + ".mla.q_b", qb_s.data(), h_loc * kQkHeadDim, kQLoraRank);

                // Split kv_b_proj [64*(128+128), 512] -> w_kc [h_loc, 128, 512], w_vc [h_loc, 128, 512]
                auto kvb = bb_idx.read_as_bf16(lp + ".attention.kv_b_proj", kKvLoraRank);
                std::vector<uint16_t> w_kc(static_cast<size_t>(h_loc) * kQkNopeDim * kKvLoraRank);
                std::vector<uint16_t> w_vc(static_cast<size_t>(h_loc) * kVHeadDim  * kKvLoraRank);
                for (int h = 0; h < h_loc; ++h) {
                    const size_t gh = r0_h + h;
                    const size_t src_base = gh * (kQkNopeDim + kVHeadDim) * kKvLoraRank;
                    std::memcpy(w_kc.data() + static_cast<size_t>(h) * kQkNopeDim * kKvLoraRank,
                                kvb.data() + src_base,
                                static_cast<size_t>(kQkNopeDim) * kKvLoraRank * 2);
                    std::memcpy(w_vc.data() + static_cast<size_t>(h) * kVHeadDim * kKvLoraRank,
                                kvb.data() + src_base + static_cast<size_t>(kQkNopeDim) * kKvLoraRank,
                                static_cast<size_t>(kVHeadDim) * kKvLoraRank * 2);
                }
                pw.add_tensor(dp + ".mla.w_kc", kDtypeBF16, {static_cast<uint32_t>(h_loc), kQkNopeDim, kKvLoraRank}, w_kc.data(), w_kc.size() * 2);
                pw.add_tensor(dp + ".mla.w_vc", kDtypeBF16, {static_cast<uint32_t>(h_loc), kVHeadDim,  kKvLoraRank}, w_vc.data(), w_vc.size() * 2);

                auto dn = bb_idx.read_as_bf16(lp + ".attention.dense", kNumHeads * kVHeadDim);
                auto dn_s = slice_bf16_2d(dn, kNumHeads * kVHeadDim, 0, kHidden, r0_h * kVHeadDim, static_cast<size_t>(h_loc) * kVHeadDim);
                add_mxfp8_linear(pw, dp + ".mla.dense", dn_s.data(), kHidden, h_loc * kVHeadDim);

                // BailingCSAIndexer (replicated)
                auto i_wq  = bb_idx.read_as_bf16(lp + ".attention.indexer.wq_b", kQLoraRank);
                auto i_wk  = bb_idx.read_as_bf16(lp + ".attention.indexer.wk");
                auto i_wkg = bb_idx.read_as_bf16(lp + ".attention.indexer.wk_gate");
                auto i_ape = bb_idx.read_as_bf16(lp + ".attention.indexer.wk_gate_ape", kIdxHeadDim);
                auto i_knw = bb_idx.read_as_bf16(lp + ".attention.indexer.k_norm.weight");
                auto i_knb = bb_idx.read_as_bf16(lp + ".attention.indexer.k_norm.bias");
                auto i_wp  = bb_idx.read_as_bf16(lp + ".attention.indexer.weights_proj");
                add_mxfp8_linear(pw, dp + ".idx.wq_b", i_wq.data(), kIdxNumHeads * kIdxHeadDim, kQLoraRank);
                pw.add_tensor(dp + ".idx.wk",         kDtypeBF16, {kIdxHeadDim, kHidden},                   i_wk.data(),  i_wk.size() * 2);
                pw.add_tensor(dp + ".idx.wk_gate",    kDtypeBF16, {kIdxHeadDim, kHidden},                   i_wkg.data(), i_wkg.size() * 2);
                pw.add_tensor(dp + ".idx.ape",        kDtypeBF16, {kIdxCompressRatio, kIdxHeadDim},         i_ape.data(), i_ape.size() * 2);
                pw.add_tensor(dp + ".idx.k_norm_w",   kDtypeBF16, {kIdxHeadDim},                            i_knw.data(), i_knw.size() * 2);
                pw.add_tensor(dp + ".idx.k_norm_b",   kDtypeBF16, {kIdxHeadDim},                            i_knb.data(), i_knb.size() * 2);
                pw.add_tensor(dp + ".idx.weights_p",  kDtypeBF16, {kIdxNumHeads, kHidden},                  i_wp.data(),  i_wp.size() * 2);
            }

            // MLP (Dense on L0..3, Shared + Routed MoE on L4..71)
            if (L < kFirstKDense) {
                auto gw = bb_idx.read_as_bf16(lp + ".mlp.gate_proj");
                auto uw = bb_idx.read_as_bf16(lp + ".mlp.up_proj");
                auto dw = bb_idx.read_as_bf16(lp + ".mlp.down_proj", kDenseInter);
                const size_t r0 = static_cast<size_t>(rank) * dense_loc;
                std::vector<uint16_t> gu(static_cast<size_t>(2 * dense_loc) * kHidden);
                std::memcpy(gu.data(), gw.data() + r0 * kHidden, static_cast<size_t>(dense_loc) * kHidden * 2);
                std::memcpy(gu.data() + static_cast<size_t>(dense_loc) * kHidden, uw.data() + r0 * kHidden, static_cast<size_t>(dense_loc) * kHidden * 2);
                add_mxfp8_linear(pw, dp + ".mlp.gu", gu.data(), 2 * dense_loc, kHidden);
                auto ds = slice_bf16_2d(dw, kDenseInter, 0, kHidden, r0, dense_loc);
                add_mxfp8_linear(pw, dp + ".mlp.dn", ds.data(), kHidden, dense_loc);
            } else {
                // Shared expert
                auto gw = bb_idx.read_as_bf16(lp + ".mlp.shared_experts.gate_proj");
                auto uw = bb_idx.read_as_bf16(lp + ".mlp.shared_experts.up_proj");
                auto dw = bb_idx.read_as_bf16(lp + ".mlp.shared_experts.down_proj", kMoeInter);
                const size_t r0 = static_cast<size_t>(rank) * moe_loc;
                std::vector<uint16_t> gu(static_cast<size_t>(2 * moe_loc) * kHidden);
                std::memcpy(gu.data(), gw.data() + r0 * kHidden, static_cast<size_t>(moe_loc) * kHidden * 2);
                std::memcpy(gu.data() + static_cast<size_t>(moe_loc) * kHidden, uw.data() + r0 * kHidden, static_cast<size_t>(moe_loc) * kHidden * 2);
                add_mxfp8_linear(pw, dp + ".mlp.gu", gu.data(), 2 * moe_loc, kHidden);
                auto ds = slice_bf16_2d(dw, kMoeInter, 0, kHidden, r0, moe_loc);
                add_mxfp8_linear(pw, dp + ".mlp.dn", ds.data(), kHidden, moe_loc);

                // Router (replicated)
                auto rw = bb_idx.read_as_bf16(lp + ".mlp.gate");
                auto rb = bb_idx.read_as_f32(lp + ".mlp.gate.expert_bias");
                pw.add_tensor(dp + ".moe.router_w", kDtypeBF16, {kNumRoutedExperts, kHidden}, rw.data(), rw.size() * 2);
                pw.add_tensor(dp + ".moe.router_b", kDtypeF32,  {kNumRoutedExperts},          rb.data(), rb.size() * 4);

                // Routed Experts (JANGT or JANGH!)
                const int mi = L - kFirstKDense;
                moe_meta[mi * 3 + 0] = pack_moe_proj(bb_idx, pw, lp + ".mlp.switch_mlp.gate_proj", dp + ".moe.gate", kNumRoutedExperts, kMoeInter, kHidden, rank, tp_world, false);
                moe_meta[mi * 3 + 1] = pack_moe_proj(bb_idx, pw, lp + ".mlp.switch_mlp.up_proj",   dp + ".moe.up",   kNumRoutedExperts, kMoeInter, kHidden, rank, tp_world, false);
                moe_meta[mi * 3 + 2] = pack_moe_proj(bb_idx, pw, lp + ".mlp.switch_mlp.down_proj", dp + ".moe.down", kNumRoutedExperts, kHidden, kMoeInter, rank, tp_world, true);
            }
            if ((L + 1) % 12 == 0 || L == kNumLayers - 1) {
                std::printf("[ling33_pack] Rank %d: packed layer %d/%d\n", rank, L + 1, kNumLayers);
                std::fflush(stdout);
            }
        }
        pw.add_tensor("moe.proj_meta", kDtypeU32, {kNumMoeLayers, 3}, moe_meta.data(), moe_meta.size() * sizeof(MoeProjMeta));

        // 3. Bundled DSpark (3-layer SWA-2048 MLA + 128E MoE + Markov + ConfidenceHead)
        if (has_dspark) {
            pack_dspark_section(ds_idx, pw, rank, tp_world);
        }

        pw.finalize();
    }

    const fs::path first = "rank" + std::to_string(r_beg) + ".ling33";
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(staging)) {
        const fs::path dest = fs::path(target) / entry.path().filename();
        if (fs::exists(dest) && !fs::is_regular_file(dest)) die("Cannot replace " + dest.string());
        if (entry.path().filename() != first) files.push_back(entry.path());
    }
    // A rename is atomic for one file only. Without the first requested rank,
    // the engine can't load a mix of old and new files. Delete it: a copy kept
    // aside would stay behind, at full size, if the packer is killed.
    const fs::path previous = fs::path(target) / first;
    if (!files.empty()) {
        std::error_code ec;
        fs::remove(previous, ec);
        if (ec) die("Cannot remove " + previous.string() + ": " + ec.message());
    }
    files.push_back(staging / first);
    for (const auto& path : files) {
        std::error_code ec;
        fs::rename(path, fs::path(target) / path.filename(), ec);
        if (ec) die("Cannot publish " + path.filename().string() + ": " + ec.message());
    }
    return 0;
}
