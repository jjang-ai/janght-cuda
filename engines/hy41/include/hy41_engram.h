#pragma once

#include "hy41_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hy41::engram {

// ============================================================================
// SSD-Resident io_uring O_DIRECT Engram Provider for Hy4.1-flash
//
// - 4 Engram layers (0-based): [1, 11, 21, 31]
// - Each layer: 16 heads (8 bigram + 8 trigram) x ~10.312M rows x 96 BF16 = 29.5 GiB
// - Exact PCG64 Hy4.1 n-gram hashing + frozen vocabulary lookup table (92,620 IDs)
// - Distributed SSD Sharding:
//     * TP=1: rank 0 owns all 4 files [L1, L11, L21, L31]
//     * TP=2: rank 0 owns [L1, L21], rank 1 owns [L11, L31] (or rank 0 owns all 4)
//     * TP=4: rank 0 owns L1, rank 1 owns L11, rank 2 owns L21, rank 3 owns L31
//             -> 29.5 GiB SSD/Spark + 4x aggregate NVMe IOPS during cold prefill!
// - Zero external deps: raw Linux io_uring syscalls + STATX_DIOALIGN (512B on Spark NVMe)
// - 64-way sharded concurrent LRU hot RAM cache (default 512 MiB/rank)
// - Background 25 ms NVMe APST keepalive preventing SSD idle latency spikes
// ============================================================================

struct EngramTail {
    int64_t prev[2] = {0, 0}; // [t-2, t-1] compressed IDs
    bool operator==(const EngramTail& o) const noexcept {
        return prev[0] == o.prev[0] && prev[1] == o.prev[1];
    }
};

struct EngramHashSpan {
    int n_tokens = 0;
    // Per Engram slot (0..3 -> layers 1, 11, 21, 31): flat [n_tokens * 16] row indices
    std::array<std::vector<uint32_t>, kNumEngramLayers> rows;
    // Per token valid mask (1 = active, 0 = excluded pad/image/video)
    std::vector<uint8_t> mask;
    // Tail after keeping r tokens (r in 0..n_tokens) for O(1) DFly2.1 rollback!
    std::vector<EngramTail> tails;

    EngramTail tail_after(int retained) const noexcept {
        if (retained < 0) retained = 0;
        if (retained >= static_cast<int>(tails.size())) retained = static_cast<int>(tails.size()) - 1;
        return tails[retained];
    }
};

struct EngramConfig {
    std::string dir;                      // Directory containing engram_L{1,11,21,31}.bin
    int         rank       = 0;
    int         world_size = 1;
    size_t      lru_bytes  = 512ULL << 20; // 512 MiB per-rank LRU cache for hot n-gram rows
    int         io_threads = 8;
};

struct EngramStats {
    uint64_t lookups       = 0;
    uint64_t cache_hits    = 0;
    uint64_t ssd_reads     = 0;
    double   wait_ms_total = 0.0;
};

class EngramProvider {
public:
    EngramProvider();
    ~EngramProvider();
    EngramProvider(const EngramProvider&) = delete;
    EngramProvider& operator=(const EngramProvider&) = delete;

    // Initialize hasher from lookup_table [vocab] and open locally owned SSD Engram files.
    // Populates `owner_rank_[4]` so engine knows which rank broadcasts each Engram layer!
    bool init(const EngramConfig& cfg,
              const std::vector<int32_t>& lookup_table,
              const std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers>& head_primes,
              std::string* err = nullptr);
    void destroy();

    // Owners agreed by all ranks (-1 = every rank reads locally, -2 = nobody has the table).
    // Without table 0 the engine runs without Engram, so active() turns false on every rank.
    void set_owners(const int (&owner)[kNumEngramLayers]);

    bool active() const noexcept { return active_; }
    EngramTail initial_tail() const noexcept { return EngramTail{{pad_compressed_, pad_compressed_}}; }

    // Which rank owns the SSD file for Engram slot s in 0..3 (layers 1, 11, 21, 31).
    // Returns -1 if replicated locally on ALL ranks (no broadcast needed!).
    int owner_rank(int slot) const noexcept { return owner_rank_[slot]; }
    bool local_owns(int slot) const noexcept { return local_has_[slot]; }
    bool is_ram_resident(int slot) const noexcept { return (slot >= 0 && slot < kNumEngramLayers) && ram_loaded_[slot]; }

    // Pure CPU hashing (deterministic across all ranks!)
    EngramHashSpan hash_tokens(const int32_t* ids, int n, EngramTail prev_tail) const;

    // Zero-queue ultra-fast RAM lookup for RAM-resident slots (~1.5 us on M=1, ~3 ms on M=4096!)
    bool lookup_ram_direct(const EngramHashSpan& span, int slot, uint16_t* dst_bf16) const;

    // Submit async NVMe io_uring prefetch for all locally-owned non-RAM Engram slots in `span`.
    // Returns a monotonic job handle (>0) to pass to wait_slot().
    uint64_t prefetch_async(const EngramHashSpan& span);

    // Wait for a specific Engram slot (0..3) and copy [n_tokens, 1536] BF16 into `dst_bf16`.
    // Must only be called on a rank where local_owns(slot) == true.
    bool wait_slot(uint64_t job_id, int slot, uint16_t* dst_bf16);

    EngramStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool    active_ = false;
    int     rank_   = 0;
    int64_t pad_compressed_ = 0;
    int     owner_rank_[kNumEngramLayers] = {0, 0, 0, 0};
    bool    local_has_[kNumEngramLayers]  = {false, false, false, false};
    bool    ram_loaded_[kNumEngramLayers] = {false, false, false, false};
};

} // namespace hy41::engram
