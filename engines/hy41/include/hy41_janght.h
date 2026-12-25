#pragma once
// ============================================================================
// hy41_janght.h — JANGHT routed-expert format for Hy4.1-flash (smaller than NVFP4)
//
// Everything that depends on the on-disk format lives in this one header:
// tensor names, rates, words per row and the 1x/2x/4x split. The packer, the
// loader, the kernels and the CPU tests all use it, so a format change is made
// here once. The contract is the one engines/ds41j uses:
//
//   gate_proj, up_proj  JANGT v1 (12-bit trellis, H128), K = 1536 latent inputs
//   down_proj           JANGT v1, or JANGH v2 (OddCubicV2, H32), K = 1536 / TP
//
// Source checkpoint: one tensor per layer and projection, experts stacked, NOT split by rank
//   [model.]layers.{i}.{mlp|ffn}.experts.{gate|up|down}_proj.<suffix>
//     JANGT: jt_packed  U32 [512, 1536, W]    jt_scale F32 [512, 1536]   jt_su F32 [1536]
//            jt_cs      F32 [512, 1536]       (optional per-expert column scale)
//            jt_ocol    I32 [512, O]          (optional outlier columns, -1 = unused, O <= 8)
//            jt_wout    F16 [512, 1536, O]    (required with jt_ocol)
//     JANGH: tq2_packed U32 [512, 1536, 48*bits]   tq2_scales F16 [512, 1536]
//   gate_proj and up_proj read one shared rotated input, so their jt_su, jt_cs and
//   jt_ocol must be identical and their rates equal. The packer refuses anything else.
// ============================================================================

#include "hy41_config.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace hy41 {

inline constexpr uint32_t kJangtMask     = 0x8FFF8FFFu;
inline constexpr uint32_t kJangtOrb      = 0x30003000u;
inline constexpr int      kJangtMaxOut   = 8; // outlier columns per expert the decode kernels hold
inline constexpr int      kJangtBlock    = 128;
inline constexpr int      kJanghBlock    = 32;

struct JangtRateInfo {
    uint32_t bits_x2;       // 2, 3, 4, 5, 6 = 1.0, 1.5, 2.0, 2.5, 3.0 bits per weight
    uint32_t step_bits;     // bits per 4 states (8 weights)
    uint32_t sh1, sh2, sh3;
    uint32_t mult;
    uint32_t mu0_bits, mu1_bits, inv_sd0_bits, inv_sd1_bits; // exact F32 bit patterns
};

// Same pinned values as engines/ds41j/include/ds41j_config.h
inline constexpr JangtRateInfo kJangtRates[5] = {
    {2u,  8u, 2u,  4u,  6u,  590428815u,  975997952u,  973625856u, 1066498029u, 1066470590u},
    {3u, 12u, 2u,  6u,  8u, 2124823417u, 3104522240u,  972209152u, 1066498020u, 1066437080u},
    {4u, 16u, 4u,  8u, 12u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {5u, 20u, 4u, 10u, 14u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {6u, 24u, 6u, 12u, 18u,  668265263u, 3089367040u,  983143936u, 1066498020u, 1066489146u},
};

inline constexpr int jangt_rate_idx(uint32_t bits_x2) {
    return (bits_x2 >= 2u && bits_x2 <= 6u) ? static_cast<int>(bits_x2 - 2u) : -1;
}

// Bit offset of pair t inside a packed row
inline constexpr uint32_t jangt_pair_bit(uint32_t t, uint32_t bits_x2) {
    return t * bits_x2 - ((bits_x2 & 1u) ? (t & 1u) : 0u);
}

// u32 words per row of k weights (includes the look-ahead word)
inline constexpr uint32_t jangt_words_for_k(uint32_t k, uint32_t bits_x2) {
    return ((jangt_pair_bit(k / 2u - 1u, bits_x2) + 12u + 31u) / 32u) + 1u;
}
inline constexpr uint32_t jangh_words_for_k(uint32_t k, uint32_t bits) { return (k / 32u) * bits; }

// Rate from the row width; 0 when no rate matches
inline constexpr int jangt_rate_from_words(uint32_t k, uint32_t words) {
    for (uint32_t b = 2; b <= 6; ++b) if (jangt_words_for_k(k, b) == words) return static_cast<int>(b);
    return 0;
}
inline constexpr int jangh_bits_from_words(uint32_t k, uint32_t words) {
    for (uint32_t b = 2; b <= 4; ++b) if (jangh_words_for_k(k, b) == words) return static_cast<int>(b);
    return 0;
}

// JANGH v2 levels (OddCubicV2)
inline void fill_jangh_levels(int bits, float* out) {
    constexpr double kAlpha[5] = {0.0, 0.0, 0.8929999999999999, 0.47124999999999995, 0.2405};
    constexpr double kBeta[5]  = {0.0, 0.0, 0.05065, 0.011599999999999997, 0.002100000000000002};
    const int n = 1 << bits;
    for (int q = 0; q < n; ++q) {
        const double u = static_cast<double>(q) - 0.5 * static_cast<double>(n - 1);
        out[q] = static_cast<float>(u * (kAlpha[bits] + kBeta[bits] * u * u));
    }
}

// ----------------------------------------------------------------------------
// Names
// ----------------------------------------------------------------------------
enum JanghtProj  : int { kProjGate = 0, kProjUp = 1, kProjDown = 2 };
enum JanghtField : int {
    kJtPacked = 0, kJtScale, kJtSu, kJtCs, kJtOcol, kJtWout, kJhPacked, kJhScales, kJanghtFields
};
struct JanghtFieldInfo { const char* suffix; const char* dtype; TensorDtype pack_dtype; };
inline constexpr JanghtFieldInfo kJanghtFieldInfo[kJanghtFields] = {
    {"jt_packed",  "U32", kDtypeU32}, {"jt_scale",   "F32", kDtypeF32},
    {"jt_su",      "F32", kDtypeF32}, {"jt_cs",      "F32", kDtypeF32},
    {"jt_ocol",    "I32", kDtypeI32}, {"jt_wout",    "F16", kDtypeF16},
    {"tq2_packed", "U32", kDtypeU32}, {"tq2_scales", "F16", kDtypeF16},
};
inline constexpr const char* kJanghtProjName[3] = {"gate_proj", "up_proj", "down_proj"};

// True when `name` is a stacked JANGHT expert tensor; fills layer, proj and field
inline bool parse_janght_name(const std::string& name, int& layer, int& proj, int& field) {
    size_t p = name.rfind("model.", 0) == 0 ? 6 : 0;
    if (name.compare(p, 7, "layers.") != 0) return false;
    p += 7;
    const size_t digits = p;
    int l = 0;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9' && p - digits < 4) l = l * 10 + (name[p++] - '0');
    if (p == digits) return false;
    const std::string rest = name.substr(p);
    if (rest.rfind(".mlp.experts.", 0) != 0 && rest.rfind(".ffn.experts.", 0) != 0) return false;
    const std::string tail = rest.substr(13);
    for (int pr = 0; pr < 3; ++pr)
        for (int f = 0; f < kJanghtFields; ++f)
            if (tail == std::string(kJanghtProjName[pr]) + "." + kJanghtFieldInfo[f].suffix) {
                layer = l; proj = pr; field = f;
                return true;
            }
    return false;
}

// Name inside rank{r}.hy41
inline std::string janght_pack_name(int layer, int proj, int field) {
    return "L" + std::to_string(layer) + ".moe." + kJanghtProjName[proj] + "." + kJanghtFieldInfo[field].suffix;
}

// gate and up share one rotated input, so a pack stores gate's copy of these three for both
inline constexpr bool janght_shared_gate_up(int field) {
    return field == kJtSu || field == kJtCs || field == kJtOcol;
}
inline constexpr int janght_pack_proj(int proj, int field) {
    return (proj == kProjUp && janght_shared_gate_up(field)) ? static_cast<int>(kProjGate) : proj;
}

// ----------------------------------------------------------------------------
// 1x/2x/4x split of ONE expert's slice of a tensor (or of the whole tensor when it has no
// expert dimension). gate/up are split by row, down by column. 1536, 768 and 384 are all whole
// H128 blocks, so a column split always starts on a u32 boundary at every rate.
// ----------------------------------------------------------------------------
struct JanghtSlice {
    size_t src_bytes = 0;  // bytes of the unsplit slice
    size_t dst_bytes = 0;  // bytes of one rank's slice
    uint32_t dst_shape[2] = {0, 0}; // per-expert shape on a rank (second = 0 when 1-D)
};

inline bool janght_has_expert_dim(int field) { return field != kJtSu; }

// width: W for packed fields, O for jt_ocol / jt_wout, ignored otherwise
inline JanghtSlice janght_slice(int proj, int field, uint32_t width, int world) {
    const uint32_t loc = static_cast<uint32_t>(kMoeInter / world);
    const bool     dn  = (proj == kProjDown);
    const uint32_t n   = dn ? kLatentDim : kMoeInter;
    const uint32_t nr  = dn ? kLatentDim : loc;
    const uint32_t k   = dn ? kMoeInter : kLatentDim;
    const uint32_t kr  = dn ? loc : kLatentDim;
    JanghtSlice s;
    auto set = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t esz) {
        s.src_bytes = static_cast<size_t>(a) * (b ? b : 1) * esz;
        s.dst_bytes = static_cast<size_t>(c) * (d ? d : 1) * esz;
        s.dst_shape[0] = c; s.dst_shape[1] = d;
    };
    switch (field) {
        case kJtPacked: set(n, width, nr, dn ? jangt_words_for_k(kr, jangt_rate_from_words(k, width)) : width, 4); break;
        case kJhPacked: set(n, width, nr, dn ? width / static_cast<uint32_t>(world) : width, 4); break;
        case kJtScale:  set(n, 0, nr, 0, 4); break;
        case kJhScales: set(n, 0, nr, 0, 2); break;
        case kJtSu:
        case kJtCs:     set(k, 0, kr, 0, 4); break;
        case kJtOcol:   set(width, 0, width, 0, 4); break;
        case kJtWout:   set(n, width, nr, width, 2); break;
        default: break;
    }
    return s;
}

inline void janght_split(int proj, int field, uint32_t width, int rank, int world, const uint8_t* src, uint8_t* dst) {
    const JanghtSlice s = janght_slice(proj, field, width, world);
    const uint32_t loc = static_cast<uint32_t>(kMoeInter / world);
    if (proj != kProjDown) {
        std::memcpy(dst, src + (janght_shared_gate_up(field) ? 0 : static_cast<size_t>(rank) * s.dst_bytes), s.dst_bytes);
        return;
    }
    const uint32_t k0 = static_cast<uint32_t>(rank) * loc;
    if (field == kJtPacked || field == kJhPacked) {
        const uint32_t w_dst = s.dst_shape[1];
        const uint32_t w0    = (field == kJhPacked)
            ? static_cast<uint32_t>(rank) * w_dst
            : jangt_pair_bit(k0 / 2u, static_cast<uint32_t>(jangt_rate_from_words(kMoeInter, width))) / 32u;
        const uint32_t w_cp  = std::min(w_dst, width - w0); // JANGT keeps the next block's first words as look-ahead
        std::memset(dst, 0, s.dst_bytes);
        for (uint32_t r = 0; r < static_cast<uint32_t>(kLatentDim); ++r)
            std::memcpy(dst + static_cast<size_t>(r) * w_dst * 4, src + (static_cast<size_t>(r) * width + w0) * 4, w_cp * 4ULL);
    } else if (field == kJtSu || field == kJtCs) {
        std::memcpy(dst, src + static_cast<size_t>(k0) * 4, s.dst_bytes);
    } else if (field == kJtOcol) {
        const int32_t* in = reinterpret_cast<const int32_t*>(src);
        int32_t* out = reinterpret_cast<int32_t*>(dst);
        for (uint32_t j = 0; j < width; ++j) {
            const int32_t c = in[j] - static_cast<int32_t>(k0);
            out[j] = (in[j] >= 0 && c >= 0 && c < static_cast<int32_t>(loc)) ? c : -1; // another rank's column
        }
    } else {
        std::memcpy(dst, src, s.dst_bytes); // row scales and outlier values: every rank scales its own partial sum
    }
}

} // namespace hy41
