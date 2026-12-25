#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace hy41 {

// ============================================================================
// Exact Architectural Constants for Hy4.1-flash (NVFP4 + Lossless BF16)
// Reference model: lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4 (based on tencent/Hy4.1-flash)
// ============================================================================

inline constexpr int kNumLayers             = 42;
inline constexpr int kHidden                = 3072;
inline constexpr int kVocab                 = 120832;
inline constexpr int kHcMult                = 4;
inline constexpr float kHcEps               = 1e-6f;
inline constexpr float kHcMagnitude         = 2.0f;
inline constexpr float kRmsNormEps          = 1e-5f;

// Hybrid MLA Attention (12 DSA + 30 SWA)
inline constexpr int kDsaHeads              = 32;
inline constexpr int kSwaHeads              = 64;
inline constexpr int kQLoraRank             = 1024;
inline constexpr int kKvLoraRank            = 512;
inline constexpr int kQkNopeDim             = 192;
inline constexpr int kQkRopeDim             = 64;
inline constexpr int kQkHeadDim             = kQkNopeDim + kQkRopeDim; // 256
inline constexpr int kVHeadDim              = 256;
inline constexpr int kSlidingWindow         = 512; // [511, 0] -> 512 tokens inclusive
inline constexpr float kRopeThetaDsa        = 10000000.0f;
inline constexpr float kRopeThetaSwa        = 10000.0f;
inline constexpr float kMlaSoftmaxScale     = 0.0625f; // 1 / sqrt(256)

// Compressed Indexer (DSA layers only)
inline constexpr int kIdxNumHeads           = 16;
inline constexpr int kIdxHeadDim            = 128;
inline constexpr int kIdxCompressRatio      = 4;
inline constexpr int kIdxGroupTopK          = 512;  // 511 historical groups + own group
inline constexpr int kIdxHistTopK           = 511;
inline constexpr int kIdxCandidateTopK      = 2048; // 512 * 4

// Dense Layer 0 + 41 LatentMoE Layers
inline constexpr int kDenseInter            = 13824;
inline constexpr int kNumRoutedExperts      = 512;
inline constexpr int kTopK                  = 16;
inline constexpr int kLatentDim             = 1536; // routed_expert_hidden_size
inline constexpr int kMoeInter              = 1536; // moe_intermediate_size (routed & shared)
inline constexpr float kRoutedScale         = 3.998f;
inline constexpr float kSwigluLimit         = 10.0f;
inline constexpr int kNvfp4GroupSize        = 16;

// Engram Conditional Memory (0-based layers [1, 11, 21, 31], SSD-resident)
inline constexpr int kNumEngramLayers       = 4;
inline constexpr int kEngramLayerIds[4]     = {1, 11, 21, 31}; // 0-based (config: [2, 12, 22, 32])
inline constexpr int kEngramHeads           = 16;              // 2 orders (2-gram, 3-gram) * 8 heads
inline constexpr int kEngramHeadDim         = 96;
inline constexpr int kEngramDim             = kEngramHeads * kEngramHeadDim; // 1536
inline constexpr int kEngramPadId           = 120002;
inline constexpr int kImageTokId            = 120120;
inline constexpr int kVideoTokId            = 120124;
inline constexpr int kBosTokId              = 120000;
inline constexpr int kEosTokId              = 120025;
inline constexpr int kEngramCompressedVocab = 92620;

// Inline Zero-KV DFly2.1 Speculative Drafter
inline constexpr int kDflyNumLayers         = 5;
inline constexpr int kDflyTargetLayers[5]   = {25, 29, 33, 37, 41};
inline constexpr int kDflyHeads             = 32;
inline constexpr int kDflyInter             = 9216;
inline constexpr int kDflyBlockSize         = 8;  // 1 anchor + 7 draft slots
inline constexpr int kDflyMaxDraft          = 7;
inline constexpr int kDflyMaskTokId         = 120009;
inline constexpr int kDflyLcRank            = 128;
inline constexpr int kDflyLcInter           = 3072;

// Layer pattern: 2x DSA -> 10x (3x SWA -> DSA)
// DSA layers: 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 (12 total)
inline constexpr bool is_dsa_layer(int layer) noexcept {
    return (layer == 0) || (layer == 1) || ((layer >= 5) && ((layer - 1) % 4 == 0));
}

inline constexpr int num_heads_for_layer(int layer) noexcept {
    return is_dsa_layer(layer) ? kDsaHeads : kSwaHeads;
}

inline constexpr int dsa_index_of_layer(int layer) noexcept {
    if (layer == 0) return 0;
    if (layer == 1) return 1;
    if (layer >= 5 && ((layer - 1) % 4 == 0)) return 1 + (layer - 1) / 4;
    return -1;
}

inline constexpr int engram_index_of_layer(int layer) noexcept {
    if (layer == 1)  return 0;
    if (layer == 11) return 1;
    if (layer == 21) return 2;
    if (layer == 31) return 3;
    return -1;
}

// Pack binary header (4096-byte aligned payload for O_DIRECT). Version 2 = at least one layer has JANGHT
// experts (hy41_janght.h); NVFP4-only packs stay version 1, so they still load in older builds.
inline constexpr uint64_t kPackMagic        = 0x31345948474E414AULL; // "JANGHY41"
inline constexpr uint32_t kPackVersion      = 1u;
inline constexpr uint32_t kPackVersionJanght = 2u;
inline constexpr size_t   kPackAlign        = 4096ULL;
inline constexpr uint32_t kPackMaxTensors   = 4096u;

enum TensorDtype : uint32_t {
    kDtypeBF16  = 0,
    kDtypeF32   = 1,
    kDtypeU8    = 2, // NVFP4 packed E2M1x2 or raw bytes
    kDtypeFP8   = 3, // NVFP4 UE4M3 block-16 scales
    kDtypeI32   = 4,
    kDtypeF16   = 5,
    kDtypeU32   = 6, // JANGHT packed words
};

struct PackTensorDesc {
    char     name[96];
    uint64_t offset;    // byte offset from file start (4096-byte aligned for big tensors, 256-byte min)
    uint64_t nbytes;
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
};
static_assert(sizeof(PackTensorDesc) == 136, "PackTensorDesc layout fixed");

struct PackHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t tp_rank;
    uint32_t tp_world;
    uint32_t has_dfly2;
    uint32_t num_tensors;
    uint32_t reserved;
    uint64_t payload_offset; // 4096-byte aligned start of tensor arena
    uint64_t payload_bytes;  // total arena size (multiple of 4096)
    uint64_t total_file_bytes;
    uint8_t  pad[4096 - 56];
};
static_assert(sizeof(PackHeader) == 4096, "PackHeader must be 4096 bytes");

} // namespace hy41
