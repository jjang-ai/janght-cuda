// ============================================================================
// ds41j_loader.cpp — Multi-Threaded O_DIRECT NVMe -> GDDR7 (+ Smart Tiered
//                    Zero-Copy HostMapped) Rank Loader (TP in {1, 2, 4})
//
// - Fast path (DGX Spark UMA, 4x RTX PRO TP=4, or whenever weights fit VRAM):
//   Loads rank{r}.ds41j via 8 parallel O_DIRECT reader threads into a single
//   256B-aligned cudaMalloc slab at NVMe ceiling (10-12+ GB/s!).
// - Smart Tiered path (1x RTX PRO JANGHT1.4 / 2x RTX PRO JANGHT3.0 on 96 GB):
//   Automatically keeps >92-95% of weights resident in 1.8 TB/s GDDR7 and places
//   only the coldest overflow (VisionVit -> embed -> minimal trailing MoE layers
//   where only 6/384=1.56% is read/tok) into zero-copy cudaHostAllocMapped RAM
//   (53.7 GB/s over PCIe Gen5 x16 -> ~1-2 ms overhead, 0-ULP identical math!).
// - Pre-swizzles all MXFP8 VEC32_UE8M0 scales into Blackwell cuBLASLt 128x4
//   format on GPU in < 50 ms at boot!
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_greeting_guard.h"
#include "ds41j_pack.h"
#include "ds41j_config.h"
#include "ds41j_kernels.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ds41j {
namespace {

static int parse_layer_id(const char* name) noexcept {
    if (std::strncmp(name, "layers.", 7) != 0) return -1;
    const char* p = name + 7;
    if (*p < '0' || *p > '9') return -1;
    int v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        ++p;
    }
    return (*p == '.') ? v : -1;
}

static size_t align256(size_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

} // namespace

LoadedRankWeights::~LoadedRankWeights() { destroy(); }

void LoadedRankWeights::destroy() {
    if (device_id >= 0) {
        cudaSetDevice(device_id);
    }
    if (d_guard_bias) { cudaFree(d_guard_bias); d_guard_bias = nullptr; }
    if (d_nvfp4_slab) { cudaFree(d_nvfp4_slab); d_nvfp4_slab = nullptr; d_nvfp4_bytes = 0; }
    if (d_int4_slab)  { cudaFree(d_int4_slab);  d_int4_slab = nullptr;  d_int4_bytes = 0; }
    if (d_swz_scales) { cudaFree(d_swz_scales); d_swz_scales = nullptr; d_swz_bytes = 0; }
    if (d_slab)       { cudaFree(d_slab);       d_slab = nullptr;       d_slab_bytes = 0; }
    if (h_slab)       { cudaFreeHost(h_slab);   h_slab = nullptr;       h_slab_bytes = 0; }
    offloaded_moe_layers = 0;
    dspark.valid = false;
    vision.valid = false;
    engram_meta.valid = false;
}

bool LoadedRankWeights::load_from_pack(
    const std::string& pack_path,
    bool load_vision,
    std::string* err,
    int dev_id,
    size_t vram_reserve_bytes
) {
    destroy();
    device_id = dev_id;
    if (cudaSetDevice(device_id) != cudaSuccess) {
        if (err) *err = "cudaSetDevice(" + std::to_string(device_id) + ") failed";
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();

    int fd_hdr = ::open(pack_path.c_str(), O_RDONLY);
    if (fd_hdr < 0) {
        if (err) *err = "Cannot open pack file: " + pack_path;
        return false;
    }

    PackHeader hdr{};
    if (::pread(fd_hdr, &hdr, sizeof(hdr), 0) != sizeof(hdr) ||
        std::memcmp(hdr.magic, kPackMagic, 8) != 0 ||
        hdr.version != kPackVersion) {
        ::close(fd_hdr);
        if (err) *err = "Invalid .ds41j header in " + pack_path;
        return false;
    }

    rank = static_cast<int>(hdr.rank);
    world_size = static_cast<int>(hdr.world_size);
    if ((hdr.pad0 & kPackFlagBalancedInter) != 0u && world_size > 0 && (kMoeInterSize % world_size) == 0) {
        i_rank  = kMoeInterSize / world_size;
        i_start = rank * i_rank;
    } else {
        moe_inter_slice(rank, world_size, i_start, i_rank);
    }
    if (i_rank <= 0) {
        ::close(fd_hdr);
        if (err) *err = "Unsupported world_size=" + std::to_string(world_size) + " in " + pack_path;
        return false;
    }
    std::memcpy(model_hash, hdr.model_hash, 32);

    std::vector<PackEntry> entries(hdr.num_entries);
    const size_t toc_bytes = entries.size() * sizeof(PackEntry);
    if (::pread(fd_hdr, entries.data(), toc_bytes, static_cast<off_t>(hdr.toc_offset)) != static_cast<ssize_t>(toc_bytes)) {
        ::close(fd_hdr);
        if (err) *err = "Truncated TOC in " + pack_path;
        return false;
    }

    // Read Engram hash metadata on CPU (tiny ~520 KiB)
    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(entries.size() * 2);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        const std::string name(entry.name, ::strnlen(entry.name, sizeof(entry.name)));
        // The grouped decode kernels keep 8 outlier columns per row (s_xout[16][8]), prefill keeps 16.
        // Clamping would change the stride of jt_wout, so refuse.
        constexpr char suffix[] = ".jt_ocol";
        constexpr size_t len = sizeof(suffix) - 1;
        if (name.size() >= len && name.compare(name.size() - len, len, suffix) == 0 &&
            entry.shape[1] > 8) {
            ::close(fd_hdr);
            if (err) *err = "Rank " + std::to_string(rank) + " " + name + " declares " +
                            std::to_string(entry.shape[1]) + " outlier columns (maximum 8)";
            return false;
        }
        name_to_idx[name] = i;
    }

    auto read_host = [&](const std::string& name, void* dst, size_t nb) -> bool {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end() || entries[it->second].nbytes != nb) return false;
        return ::pread(fd_hdr, dst, nb, static_cast<off_t>(hdr.data_offset + entries[it->second].offset)) == static_cast<ssize_t>(nb);
    };
    engram_meta.token_map.resize(kVocabSize);
    if (read_host("engram_aux.pad_id", &engram_meta.pad_id, 8) &&
        read_host("engram_aux.multipliers", engram_meta.multipliers, sizeof(engram_meta.multipliers)) &&
        read_host("engram_aux.primes", engram_meta.primes, sizeof(engram_meta.primes)) &&
        read_host("engram_aux.offsets", engram_meta.offsets, sizeof(engram_meta.offsets)) &&
        read_host("engram_aux.token_map", engram_meta.token_map.data(), kVocabSize * sizeof(int32_t))) {
        engram_meta.valid = true;
    }
    ::close(fd_hdr);

    // Determine GPU VRAM budget and whether Smart Tiered HostMapped placement is needed
    cudaDeviceProp dev_prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&dev_prop, device_id));
    is_uma = (dev_prop.integrated != 0);

    size_t vram_free = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));

    // Estimate MXFP8 swizzled scales size ahead of time so VRAM budget is exact!
    size_t est_swz_bytes = 0;
    for (const auto& e : entries) {
        size_t nl = std::strlen(e.name);
        if (nl > 7 && std::strcmp(e.name + nl - 7, ".scales") == 0) {
            std::string pfx(e.name, nl - 7);
            auto wit = name_to_idx.find(pfx + ".weight");
            if (wit != name_to_idx.end() && name_to_idx.find(pfx + ".biases") == name_to_idx.end()) {
                const auto& ew = entries[wit->second];
                int N = static_cast<int>(ew.shape[0]);
                int K = static_cast<int>(ew.shape[1] * ((ew.dtype == static_cast<uint32_t>(TensorDType::U32)) ? 4ULL : 1ULL));
                est_swz_bytes = align256(est_swz_bytes) + kernels::mxfp8_swizzled_scale_bytes(N, K);
            }
        }
    }

    size_t reserve = vram_reserve_bytes;
    if (const char* env_res = std::getenv("DS41J_VRAM_RESERVE_MIB")) {
        int mib = std::atoi(env_res);
        if (mib >= 256) reserve = static_cast<size_t>(mib) * 1024ULL * 1024ULL;
    }
    if (reserve == 0) {
        // Wave 5B: Exact tight-VRAM reserve for 1x/2x (still leaves ~1.3-1.8 GiB free VRAM after
        // Engine READY while cutting HostMapped MoE layers in half on 1x-1.4 & 2x-3.0!)
        reserve = (world_size == 1) ? (2304ULL << 20)
                : (world_size == 2) ? (1792ULL << 20)
                                    : (2560ULL << 20);
    }
    reserve += align256(est_swz_bytes);

    int force_host_moe = 0;
    if (const char* env_hm = std::getenv("DS41J_OFFLOAD_MOE_LAYERS")) {
        force_host_moe = std::max(0, std::atoi(env_hm));
    }

    const size_t vram_budget = (vram_free > reserve) ? (vram_free - reserve) : 0ULL;
    // On unified-memory GPUs (e.g., DGX Spark GB10 UMA), HostMapped pinned RAM shares the exact
    // same physical LPDDR5X pool as cudaMalloc, so keep weights in a single contiguous GPU slab!
    const bool use_tiered = (!is_uma && hdr.data_bytes > vram_budget) || (force_host_moe > 0);

    // Per-entry placement: 0 = GPU d_slab, 1 = HostMapped h_slab, 2 = skip (not loaded)
    std::vector<uint8_t> place(entries.size(), 0u);
    std::vector<size_t>  mapped_off(entries.size(), 0ULL);

    if (!use_tiered) {
        // Fast path: 100% single contiguous GPU slab matching file layout verbatim!
        d_slab_bytes = hdr.data_bytes;
        h_slab_bytes = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            place[i] = 0u;
            mapped_off[i] = entries[i].offset;
        }
    } else {
        // Smart Tiered placement: keep hottest / 100%-touched tensors in 1.8 TB/s GDDR7,
        // move coldest / sparse-access tensors to zero-copy 53.7 GB/s HostMapped RAM.
        size_t gpu_bytes = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto sec = static_cast<PackSection>(entries[i].section);
            if (sec == PackSection::EngramMeta) {
                place[i] = 2u; // Already parsed on CPU
            } else if (sec == PackSection::VisionVit && !load_vision) {
                place[i] = 2u; // Vision disabled -> 0 bytes in VRAM & RAM!
            } else {
                gpu_bytes += align256(entries[i].nbytes);
            }
        }

        auto spill_matching = [&](auto pred) {
            for (size_t i = 0; i < entries.size(); ++i) {
                if (place[i] == 0u && pred(entries[i])) {
                    place[i] = 1u;
                    gpu_bytes -= align256(entries[i].nbytes);
                }
            }
        };

        // Priority 1: VisionVit (~1.2 GiB) -> 0% text decode impact!
        if (gpu_bytes > vram_budget) {
            spill_matching([](const PackEntry& e) {
                return static_cast<PackSection>(e.section) == PackSection::VisionVit;
            });
        }
        // Priority 2: embed.* (~0.5-0.7 GiB) -> lookup-only (5 KiB/tok), 0% decode/prefill impact!
        if (gpu_bytes > vram_budget) {
            spill_matching([](const PackEntry& e) {
                return std::strncmp(e.name, "embed.", 6) == 0;
            });
        }
        // Priority 3: Trailing routed MoE expert PAYLOADS projection-by-projection (down -> up -> gate)
        // Keeps tiny scales/su/ocol/cs in GDDR7 (<1 MiB/L) and spills minimum bytes needed!
        int spilled_moe_projs = 0;
        const char* proj_order[3] = {".experts.down_proj.", ".experts.up_proj.", ".experts.gate_proj."};
        for (int l = kNumLayers - 1; l >= 0 && (gpu_bytes > vram_budget || spilled_moe_projs < force_host_moe * 3); --l) {
            for (int pi = 0; pi < 3 && (gpu_bytes > vram_budget || spilled_moe_projs < force_host_moe * 3); ++pi) {
                bool any = false;
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (place[i] == 0u &&
                        static_cast<PackSection>(entries[i].section) == PackSection::MoeExperts &&
                        parse_layer_id(entries[i].name) == l &&
                        std::strstr(entries[i].name, proj_order[pi]) != nullptr &&
                        (std::strstr(entries[i].name, ".jt_packed") != nullptr ||
                         std::strstr(entries[i].name, ".tq2_packed") != nullptr ||
                         std::strstr(entries[i].name, ".mxfp4_weight") != nullptr ||
                         std::strstr(entries[i].name, ".jt_wout") != nullptr)) {
                        place[i] = 1u;
                        gpu_bytes -= align256(entries[i].nbytes);
                        any = true;
                    }
                }
                if (any) ++spilled_moe_projs;
            }
        }
        offloaded_moe_layers = (spilled_moe_projs + 2) / 3;

        // Priority 4 (only on smaller GPUs < 80 GB): DSpark, then EngramProj, then Dense/Shared
        if (gpu_bytes > vram_budget) {
            spill_matching([](const PackEntry& e) {
                return static_cast<PackSection>(e.section) == PackSection::DsparkMtp;
            });
        }
        if (gpu_bytes > vram_budget) {
            spill_matching([](const PackEntry& e) {
                return static_cast<PackSection>(e.section) == PackSection::EngramProj;
            });
        }
        for (int l = kNumLayers - 1; l >= 0 && gpu_bytes > vram_budget; --l) {
            spill_matching([l](const PackEntry& e) {
                return parse_layer_id(e.name) == l;
            });
        }

        // Compute compacted 256B-aligned offsets in d_slab and h_slab
        size_t d_cur = 0, h_cur = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            size_t sz = align256(entries[i].nbytes);
            if (place[i] == 0u) {
                mapped_off[i] = d_cur;
                d_cur += sz;
            } else if (place[i] == 1u) {
                mapped_off[i] = h_cur;
                h_cur += sz;
            }
        }
        d_slab_bytes = d_cur;
        h_slab_bytes = h_cur;
    }

    if (d_slab_bytes > 0) {
        if (cudaMalloc(&d_slab, d_slab_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc failed for weight slab (" + std::to_string(d_slab_bytes >> 20) +
                            " MiB; free=" + std::to_string(vram_free >> 20) + " MiB)";
            destroy();
            return false;
        }
    }
    uint8_t* h_dev_ptr = nullptr;
    if (h_slab_bytes > 0) {
        if (cudaHostAlloc(&h_slab, h_slab_bytes, cudaHostAllocMapped) != cudaSuccess) {
            if (err) *err = "cudaHostAllocMapped failed for tiered overflow (" + std::to_string(h_slab_bytes >> 20) + " MiB)";
            destroy();
            return false;
        }
        CUDA_CHECK(cudaHostGetDevicePointer(&h_dev_ptr, h_slab, 0));
    }

    // Parallel 8-thread O_DIRECT streaming read into GPU slab (+ HostMapped slab if tiered)!
    int fd_dio = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
    bool use_dio = (fd_dio >= 0);
    if (!use_dio) fd_dio = ::open(pack_path.c_str(), O_RDONLY);
    if (fd_dio < 0) {
        destroy();
        if (err) *err = "Failed to reopen pack for reading: " + pack_path;
        return false;
    }

    constexpr int kLoadThreads = 8;
    constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB aligned chunks
    std::atomic<bool> io_err{false};

    if (!use_tiered) {
        std::atomic<size_t> next_off{0};
        std::vector<std::thread> threads;
        threads.reserve(kLoadThreads);
        for (int t = 0; t < kLoadThreads; ++t) {
            threads.emplace_back([&]() {
                if (cudaSetDevice(device_id) != cudaSuccess) { io_err.store(true); return; }
                void* h_bounce = nullptr;
                if (cudaHostAlloc(&h_bounce, kChunkBytes, cudaHostAllocDefault) != cudaSuccess) {
                    io_err.store(true);
                    return;
                }
                cudaStream_t st = nullptr;
                cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

                while (!io_err.load(std::memory_order_relaxed)) {
                    size_t off = next_off.fetch_add(kChunkBytes, std::memory_order_relaxed);
                    if (off >= d_slab_bytes) break;
                    size_t len = std::min(kChunkBytes, d_slab_bytes - off);
                    size_t got = 0;
                    while (got < len) {
                        ssize_t r = ::pread(fd_dio, static_cast<uint8_t*>(h_bounce) + got, len - got,
                                            static_cast<off_t>(hdr.data_offset + off + got));
                        if (r <= 0) { io_err.store(true); break; }
                        got += static_cast<size_t>(r);
                    }
                    if (io_err.load(std::memory_order_relaxed)) break;
                    if (cudaMemcpyAsync(d_slab + off, h_bounce, len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess) {
                        io_err.store(true);
                        break;
                    }
                }
                cudaStreamDestroy(st);
                cudaFreeHost(h_bounce);
            });
        }
        for (auto& th : threads) th.join();
    } else {
        // Tiered parallel O_DIRECT read: read contiguous 4 MiB file windows sequentially across 8 threads
        // and scatter each overlapping entry directly into d_slab (H2D) or h_slab (memcpy)!
        struct FileSpan {
            size_t file_begin;
            size_t file_end;
            uint8_t dst_kind; // 0 = GPU, 1 = Host
            size_t dst_base;
        };
        std::vector<FileSpan> spans;
        spans.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            if (place[i] == 2u || entries[i].nbytes == 0) continue;
            spans.push_back(FileSpan{
                static_cast<size_t>(entries[i].offset),
                static_cast<size_t>(entries[i].offset + entries[i].nbytes),
                place[i],
                mapped_off[i]
            });
        }
        std::sort(spans.begin(), spans.end(), [](const FileSpan& a, const FileSpan& b) {
            return a.file_begin < b.file_begin;
        });

        const size_t total_file_data = hdr.data_bytes;
        std::atomic<size_t> next_off{0};
        std::vector<std::thread> threads;
        threads.reserve(kLoadThreads);
        for (int t = 0; t < kLoadThreads; ++t) {
            threads.emplace_back([&]() {
                if (cudaSetDevice(device_id) != cudaSuccess) { io_err.store(true); return; }
                void* h_bounce = nullptr;
                if (cudaHostAlloc(&h_bounce, kChunkBytes, cudaHostAllocDefault) != cudaSuccess) {
                    io_err.store(true);
                    return;
                }
                cudaStream_t st = nullptr;
                cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

                while (!io_err.load(std::memory_order_relaxed)) {
                    size_t win_beg = next_off.fetch_add(kChunkBytes, std::memory_order_relaxed);
                    if (win_beg >= total_file_data) break;
                    size_t win_len = std::min(kChunkBytes, total_file_data - win_beg);
                    size_t win_end = win_beg + win_len;

                    // Binary search first span whose file_end > win_beg
                    auto it = std::upper_bound(spans.begin(), spans.end(), win_beg,
                        [](size_t val, const FileSpan& sp) { return val < sp.file_end; });
                    if (it == spans.end() || it->file_begin >= win_end) continue; // entire 4 MiB skipped!

                    size_t got = 0;
                    while (got < win_len) {
                        ssize_t r = ::pread(fd_dio, static_cast<uint8_t*>(h_bounce) + got, win_len - got,
                                            static_cast<off_t>(hdr.data_offset + win_beg + got));
                        if (r <= 0) { io_err.store(true); break; }
                        got += static_cast<size_t>(r);
                    }
                    if (io_err.load(std::memory_order_relaxed)) break;

                    bool any_h2d = false;
                    for (; it != spans.end() && it->file_begin < win_end; ++it) {
                        size_t ov_beg = std::max(win_beg, it->file_begin);
                        size_t ov_end = std::min(win_end, it->file_end);
                        if (ov_beg >= ov_end) continue;
                        size_t n = ov_end - ov_beg;
                        const uint8_t* src = static_cast<const uint8_t*>(h_bounce) + (ov_beg - win_beg);
                        size_t dst_off = it->dst_base + (ov_beg - it->file_begin);
                        if (it->dst_kind == 0u) {
                            if (cudaMemcpyAsync(d_slab + dst_off, src, n, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                                io_err.store(true);
                                break;
                            }
                            any_h2d = true;
                        } else {
                            std::memcpy(h_slab + dst_off, src, n);
                        }
                    }
                    if (!io_err.load(std::memory_order_relaxed) && any_h2d) {
                        if (cudaStreamSynchronize(st) != cudaSuccess) {
                            io_err.store(true);
                            break;
                        }
                    }
                }
                cudaStreamDestroy(st);
                cudaFreeHost(h_bounce);
            });
        }
        for (auto& th : threads) th.join();
    }
    ::close(fd_dio);

    if (io_err.load()) {
        destroy();
        if (err) *err = "Parallel O_DIRECT read failed on " + pack_path;
        return false;
    }

    // Bind every tensor pointer from TOC entries (transparently resolves GPU or zero-copy HostMapped ptr!)
    auto ptr_of_idx = [&](size_t idx) -> const uint8_t* {
        if (place[idx] == 0u) return d_slab + mapped_off[idx];
        if (place[idx] == 1u) return h_dev_ptr + mapped_off[idx];
        return nullptr;
    };
    auto ptr_of = [&](const std::string& name) -> const uint8_t* {
        auto it = name_to_idx.find(name);
        return (it != name_to_idx.end()) ? ptr_of_idx(it->second) : nullptr;
    };
    auto meta_of = [&](const std::string& name, size_t* out_idx = nullptr) -> const PackEntry* {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end()) return nullptr;
        if (out_idx) *out_idx = it->second;
        return &entries[it->second];
    };

    std::vector<MxFp8Linear*> all_mxfp8;
    auto bind_mxfp8 = [&](MxFp8Linear& dst, const std::string& pfx) {
        size_t iw = 0, is = 0;
        const PackEntry* ew = meta_of(pfx + ".weight", &iw);
        const PackEntry* es = meta_of(pfx + ".scales", &is);
        if (!ew || !es) return;
        dst.weight = ptr_of_idx(iw);
        dst.scales_raw = ptr_of_idx(is);
        if (!dst.weight || !dst.scales_raw) return;
        dst.N = static_cast<int>(ew->shape[0]);
        dst.K = static_cast<int>(ew->shape[1] * ((ew->dtype == static_cast<uint32_t>(TensorDType::U32)) ? 4ULL : 1ULL));
        all_mxfp8.push_back(&dst);
    };

    auto bind_affine = [&](AffineLinear& dst, const std::string& pfx, int default_bits) {
        size_t iw = 0, is = 0, ib = 0;
        const PackEntry* ew = meta_of(pfx + ".weight", &iw);
        if (!ew) return;
        if (ew->dtype == static_cast<uint32_t>(TensorDType::BF16)) {
            dst.bf16_weight = ptr_of_idx(iw);
            dst.add_bias    = ptr_of(pfx + ".bias");
            dst.N           = static_cast<int>(ew->shape[0]);
            dst.K           = static_cast<int>(ew->shape[1]);
            dst.bits        = 16;
            dst.group_size  = 0;
            return;
        }
        const PackEntry* es = meta_of(pfx + ".scales", &is);
        const PackEntry* eb = meta_of(pfx + ".biases", &ib);
        if (!es || !eb) return;
        dst.weight = reinterpret_cast<const uint32_t*>(ptr_of_idx(iw));
        dst.scales = ptr_of_idx(is);
        dst.biases = ptr_of_idx(ib);
        dst.add_bias = ptr_of(pfx + ".bias");
        dst.N = static_cast<int>(ew->shape[0]);
        dst.K = static_cast<int>(es->shape[1] * 64ULL);
        dst.bits = (dst.K > 0) ? static_cast<int>((ew->shape[1] * 32ULL) / dst.K) : default_bits;
        dst.group_size = 64;
    };

    auto bind_hc = [&](HcWeights& dst, const std::string& pfx) {
        dst.fn    = reinterpret_cast<const float*>(ptr_of(pfx + "_fn"));
        dst.scale = reinterpret_cast<const float*>(ptr_of(pfx + "_scale"));
        dst.base  = reinterpret_cast<const float*>(ptr_of(pfx + "_base"));
    };

    auto bind_expert_proj = [&](ExpertProjWeights& dst, const std::string& pfx, int expected_K) {
        size_t ij = 0;
        if (const PackEntry* jt = meta_of(pfx + ".jt_packed", &ij)) {
            dst.scheme = ExpertScheme::Jangt;
            dst.E = static_cast<int>(jt->shape[0]);
            dst.N = static_cast<int>(jt->shape[1]);
            dst.K = expected_K;
            dst.W = static_cast<int>(jt->shape[2]);
            dst.bits_x2 = -1;
            for (int b2 = 2; b2 <= 6; ++b2) {
                if (static_cast<int>(jangt_words_for_k(static_cast<uint32_t>(expected_K), static_cast<uint32_t>(b2))) == dst.W) {
                    dst.bits_x2 = b2;
                    break;
                }
            }
            if (dst.bits_x2 < 0) die("Cannot infer JANGT bits_x2 for %s (K=%d, W=%d)", pfx.c_str(), expected_K, dst.W);
            dst.jt_packed = reinterpret_cast<const uint32_t*>(ptr_of_idx(ij));
            dst.is_host_mapped = (place[ij] == 1u);
            dst.jt_scale  = reinterpret_cast<const float*>(ptr_of(pfx + ".jt_scale"));
            dst.jt_su     = reinterpret_cast<const float*>(ptr_of(pfx + ".jt_su"));
            dst.jt_cs     = reinterpret_cast<const float*>(ptr_of(pfx + ".jt_cs"));
            size_t ioc = 0;
            if (const PackEntry* oc = meta_of(pfx + ".jt_ocol", &ioc)) {
                int raw_nout = static_cast<int>(oc->shape[1]);
                const int32_t* d_oc = reinterpret_cast<const int32_t*>(ptr_of_idx(ioc));
                bool any_valid = false;
                if (raw_nout > 0 && d_oc != nullptr && oc->nbytes > 0) {
                    const size_t n_el = oc->nbytes / sizeof(int32_t);
                    std::vector<int32_t> h_oc(n_el);
                    if (place[ioc] == 1u) {
                        std::memcpy(h_oc.data(), d_oc, oc->nbytes);
                    } else {
                        CUDA_CHECK(cudaMemcpy(h_oc.data(), d_oc, oc->nbytes, cudaMemcpyDeviceToHost));
                    }
                    for (size_t k = 0; k < n_el; ++k) {
                        if (h_oc[k] >= 0) { any_valid = true; break; }
                    }
                }
                if (any_valid) {
                    dst.n_out = raw_nout;
                    dst.jt_ocol = d_oc;
                    dst.jt_wout = ptr_of(pfx + ".jt_wout");
                } else {
                    dst.n_out = 0;
                    dst.jt_ocol = nullptr;
                    dst.jt_wout = nullptr;
                }
            }
        } else if (const PackEntry* jh = meta_of(pfx + ".tq2_packed", &ij)) {
            dst.scheme = ExpertScheme::Jangh;
            dst.E = static_cast<int>(jh->shape[0]);
            dst.N = static_cast<int>(jh->shape[1]);
            dst.K = expected_K;
            dst.jh_bits = static_cast<int>((jh->shape[2] * 32ULL) / expected_K);
            dst.tq2_packed = reinterpret_cast<const uint32_t*>(ptr_of_idx(ij));
            dst.is_host_mapped = (place[ij] == 1u);
            dst.tq2_scales = ptr_of(pfx + ".tq2_scales");
        } else if (const PackEntry* mx = meta_of(pfx + ".mxfp4_weight", &ij)) {
            dst.scheme = ExpertScheme::Mxfp4;
            dst.E = static_cast<int>(mx->shape[0]);
            dst.N = static_cast<int>(mx->shape[1]);
            dst.K = expected_K;
            dst.mxfp4_weight = ptr_of_idx(ij);
            dst.mxfp4_scales = ptr_of(pfx + ".mxfp4_scales");
            dst.is_host_mapped = (place[ij] == 1u);
        }
    };

    bind_affine(embed, "embed", static_cast<int>(hdr.embed_bits));
    bind_affine(head,  "head",  static_cast<int>(hdr.head_bits));
    final_norm = ptr_of("norm.weight");

    for (int l = 0; l < kNumLayers; ++l) {
        auto& lw = layers[l];
        const std::string p = "layers." + std::to_string(l);
        const std::string a = p + ".attn";
        bind_mxfp8(lw.wq_a, a + ".wq_a");
        bind_mxfp8(lw.wq_b, a + ".wq_b");
        bind_mxfp8(lw.wkv,  a + ".wkv");
        bind_mxfp8(lw.wo_a, a + ".wo_a");
        bind_mxfp8(lw.wo_b, a + ".wo_b");
        lw.q_norm    = ptr_of(a + ".q_norm.weight");
        lw.kv_norm   = ptr_of(a + ".kv_norm.weight");
        lw.attn_sink = reinterpret_cast<const float*>(ptr_of(a + ".attn_sink"));
        lw.attn_norm = ptr_of(p + ".attn_norm.weight");
        lw.ffn_norm  = ptr_of(p + ".ffn_norm.weight");
        bind_hc(lw.hc_attn, p + ".hc_attn");
        bind_hc(lw.hc_ffn,  p + ".hc_ffn");

        lw.comp_norm  = ptr_of(a + ".compressor.norm.weight");
        lw.comp_wkv   = ptr_of(a + ".compressor.wkv.weight");
        lw.comp_wgate = ptr_of(a + ".compressor.wgate.weight");

        bind_mxfp8(lw.idx_wq_b, a + ".indexer.wq_b");
        lw.idx_weights_proj = ptr_of(a + ".indexer.weights_proj.weight");
        lw.idx_wk           = ptr_of(a + ".indexer.wk.weight");
        lw.idx_k_norm       = ptr_of(a + ".indexer.k_norm.weight");

        bind_mxfp8(lw.engram_wkv, p + ".engram.wkv");
        lw.engram_q_weight = ptr_of(p + ".engram.q_weight");
        lw.engram_k_weight = ptr_of(p + ".engram.k_weight");

        lw.gate_weight  = ptr_of(p + ".ffn.gate.weight");
        lw.gate_bias    = reinterpret_cast<const float*>(ptr_of(p + ".ffn.gate.bias"));
        lw.gate_bias_vl = reinterpret_cast<const float*>(ptr_of(p + ".ffn.gate.bias_vl"));
        bind_mxfp8(lw.shared_w1, p + ".ffn.shared_experts.w1");
        bind_mxfp8(lw.shared_w3, p + ".ffn.shared_experts.w3");
        bind_mxfp8(lw.shared_w2, p + ".ffn.shared_experts.w2");

        bind_expert_proj(lw.exp_gate, p + ".ffn.experts.gate_proj", kHiddenSize);
        bind_expert_proj(lw.exp_up,   p + ".ffn.experts.up_proj",   kHiddenSize);
        bind_expert_proj(lw.exp_down, p + ".ffn.experts.down_proj", i_rank);
    }

    // Bind DSpark (mtp.0/1/2)
    if (hdr.has_dspark) {
        dspark.noise_token_id = (hdr.dspark_noise_id == 0u || hdr.dspark_noise_id == 128805u)
            ? kDsparkNoiseTokenId
            : static_cast<int>(hdr.dspark_noise_id);
        bind_mxfp8(dspark.main_proj, "mtp.0.main_proj");
        dspark.main_norm    = ptr_of("mtp.0.main_norm.weight");
        dspark.final_norm   = ptr_of("mtp.2.norm.weight");
        dspark.markov_embed = ptr_of("mtp.2.markov_head.embed.weight");
        dspark.markov_head  = ptr_of("mtp.2.markov_head.head.weight");
        dspark.conf_proj    = ptr_of("mtp.2.confidence_head.proj.weight");
        for (int i = 0; i < kDsparkLayers; ++i) {
            auto& dl = dspark.layers[i];
            const std::string p = "mtp." + std::to_string(i);
            const std::string a = p + ".attn";
            bind_mxfp8(dl.wq_a, a + ".wq_a");
            bind_mxfp8(dl.wq_b, a + ".wq_b");
            bind_mxfp8(dl.wkv,  a + ".wkv");
            bind_mxfp8(dl.wo_a, a + ".wo_a");
            bind_mxfp8(dl.wo_b, a + ".wo_b");
            dl.q_norm    = ptr_of(a + ".q_norm.weight");
            dl.kv_norm   = ptr_of(a + ".kv_norm.weight");
            dl.attn_sink = reinterpret_cast<const float*>(ptr_of(a + ".attn_sink"));
            dl.attn_norm = ptr_of(p + ".attn_norm.weight");
            dl.ffn_norm  = ptr_of(p + ".ffn_norm.weight");
            bind_hc(dl.hc_attn, p + ".hc_attn");
            bind_hc(dl.hc_ffn,  p + ".hc_ffn");
            dl.gate_weight  = ptr_of(p + ".ffn.gate.weight");
            dl.gate_bias    = reinterpret_cast<const float*>(ptr_of(p + ".ffn.gate.bias"));
            dl.gate_bias_vl = reinterpret_cast<const float*>(ptr_of(p + ".ffn.gate.bias_vl"));
            bind_mxfp8(dl.shared_w1, p + ".ffn.shared_experts.w1");
            bind_mxfp8(dl.shared_w3, p + ".ffn.shared_experts.w3");
            bind_mxfp8(dl.shared_w2, p + ".ffn.shared_experts.w2");
            bind_expert_proj(dl.exp_gate, p + ".ffn.experts.gate_proj", kHiddenSize);
            bind_expert_proj(dl.exp_up,   p + ".ffn.experts.up_proj",   kHiddenSize);
            bind_expert_proj(dl.exp_down, p + ".ffn.experts.down_proj", i_rank);
        }
        dspark.valid = dspark.main_proj.valid();
    }

    // Bind Vision (Rank 0 only; lives in GPU slab or zero-copy HostMapped overflow!)
    if (load_vision && hdr.has_vision && rank == 0) {
        vision.patch_w    = ptr_of("vision.patch_embed.proj.weight");
        vision.patch_bias = ptr_of("vision.patch_embed.proj.bias");
        vision.norm       = ptr_of("vision.norm.weight");
        for (int b = 0; b < kVisionLayers; ++b) {
            const std::string p = "vision.blocks." + std::to_string(b);
            vision.blocks[b].norm1 = ptr_of(p + ".norm1.weight");
            vision.blocks[b].norm2 = ptr_of(p + ".norm2.weight");
            bind_affine(vision.blocks[b].wqkv, p + ".attn.wqkv", 6);
            bind_affine(vision.blocks[b].wo,   p + ".attn.wo",   6);
            bind_affine(vision.blocks[b].w1,   p + ".mlp.w1",    6);
            bind_affine(vision.blocks[b].w2,   p + ".mlp.w2",    6);
        }
        bind_affine(vision.aligner_w1, "aligner.w1", 6);
        bind_affine(vision.aligner_w2, "aligner.w2", 6);
        vision.image_start   = ptr_of("image_start");
        vision.image_newline = ptr_of("image_newline");
        vision.image_end     = ptr_of("image_end");
        vision.valid = (vision.patch_w != nullptr && vision.aligner_w1.valid());
    }

    if (greeting_guard_on()) {
        static_assert(kNumLayers == kGreetingGuardLayers && kNumRoutedExperts == kGreetingGuardExperts);
        constexpr size_t E = kGreetingGuardExperts;
        if (cudaMalloc(&d_guard_bias, kNumLayers * E * sizeof(float)) != cudaSuccess) {
            destroy();
            if (err) *err = "cudaMalloc failed for DS41J_GREETING_GUARD";
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        int guarded = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            auto& lw = layers[l];
            float was[E], now[E];
            if (lw.gate_bias == nullptr) continue;
            CUDA_CHECK(cudaMemcpy(was, lw.gate_bias, sizeof(was), cudaMemcpyDefault));
            if (!greeting_guard_bias(l, was, now)) continue;
            float* dst = d_guard_bias + static_cast<size_t>(l) * E;
            CUDA_CHECK(cudaMemcpy(dst, now, sizeof(now), cudaMemcpyHostToDevice));
            lw.gate_bias_first = lw.gate_bias;
            lw.gate_bias       = dst;
            ++guarded;
        }
        std::fprintf(stderr, "[ds41j_loader] Rank %d/%d: greeting guard on, %d layers\n", rank, world_size, guarded);
    }

    // Pre-swizzle all MXFP8 scales on GPU into Blackwell cuBLASLt 128x4 layout!
    size_t swz_total = 0;
    for (auto* m : all_mxfp8) {
        size_t sz = kernels::mxfp8_swizzled_scale_bytes(m->N, m->K);
        swz_total = align256(swz_total);
        swz_total += sz;
    }
    d_swz_bytes = swz_total;
    if (d_swz_bytes > 0) {
        if (cudaMalloc(&d_swz_scales, d_swz_bytes) != cudaSuccess) {
            destroy();
            if (err) *err = "cudaMalloc failed for swizzled MXFP8 scales (" + std::to_string(d_swz_bytes >> 20) + " MiB)";
            return false;
        }
        size_t cur = 0;
        for (auto* m : all_mxfp8) {
            cur = align256(cur);
            uint8_t* dst = d_swz_scales + cur;
            kernels::mxfp8_swizzle_scales_gpu(m->scales_raw, dst, m->N, m->K, 0);
            m->scales_swz = dst;
            cur += kernels::mxfp8_swizzled_scale_bytes(m->N, m->K);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Optional DGX Spark UMA (273 GB/s LPDDR5X) INT4-g32 + INT8 decode shadow slab (~0.05s on GPU):
    // Auto-enabled ONLY on unified-memory GPUs (prop.integrated != 0) unless DS41J_DENSE_DECODE_INT4=0.
    // On discrete GDDR7 GPUs (RTX PRO 6000), disabled by default (0 B VRAM, 0 overhead) unless =1.
    const char* i4_env = std::getenv("DS41J_DENSE_DECODE_INT4");
    const bool build_int4_shadow = (i4_env != nullptr) ? (std::atoi(i4_env) != 0) : is_uma;
    if (build_int4_shadow) {
        std::vector<MxFp8Linear*> dec_int4;
        std::vector<HcWeights*>   dec_hc8;
        struct RtrShadow { const void* w; const int8_t** out_w; const float** out_s; int E; };
        std::vector<RtrShadow>    dec_rtr;
        dec_int4.reserve(43 * 10);
        dec_hc8.reserve(43 * 2);
        dec_rtr.reserve(43);

        for (int l = 0; l < kNumLayers; ++l) {
            auto& lw = layers[l];
            for (MxFp8Linear* p : {&lw.wq_a, &lw.wq_b, &lw.wkv, &lw.wo_a, &lw.wo_b,
                                   &lw.idx_wq_b, &lw.engram_wkv, &lw.shared_w1, &lw.shared_w3, &lw.shared_w2}) {
                if (p->valid() && (p->K & 31) == 0) dec_int4.push_back(p);
            }
            if (lw.hc_attn.fn) dec_hc8.push_back(&lw.hc_attn);
            if (lw.hc_ffn.fn)  dec_hc8.push_back(&lw.hc_ffn);
            if (lw.gate_weight) dec_rtr.push_back(RtrShadow{lw.gate_weight, &lw.gate_w_i8, &lw.gate_s_i8, kNumRoutedExperts});
        }
        if (dspark.valid) {
            const char* dsp_fp8_env = std::getenv("DS41J_DSPARK_MXFP8");
            const bool dspark_keep_mxfp8 = (dsp_fp8_env != nullptr) && (std::atoi(dsp_fp8_env) != 0);
            if (!dspark_keep_mxfp8 && dspark.main_proj.valid() && (dspark.main_proj.K & 31) == 0) dec_int4.push_back(&dspark.main_proj);
            for (int m = 0; m < kDsparkLayers; ++m) {
                auto& dl = dspark.layers[m];
                if (!dspark_keep_mxfp8) {
                    for (MxFp8Linear* p : {&dl.wq_a, &dl.wq_b, &dl.wkv, &dl.wo_a, &dl.wo_b,
                                           &dl.shared_w1, &dl.shared_w3, &dl.shared_w2}) {
                        if (p->valid() && (p->K & 31) == 0) dec_int4.push_back(p);
                    }
                }
                if (dl.hc_attn.fn) dec_hc8.push_back(&dl.hc_attn);
                if (dl.hc_ffn.fn)  dec_hc8.push_back(&dl.hc_ffn);
                if (dl.gate_weight) dec_rtr.push_back(RtrShadow{dl.gate_weight, &dl.gate_w_i8, &dl.gate_s_i8, kDsparkExperts});
            }
        }
        const bool build_head_i4 = head.valid() && ((head.K & 31) == 0);
        const char* hi8_env = std::getenv("DS41J_CERT_HEAD_I8");
        const bool want_head_i8 = (hi8_env != nullptr) ? (std::atoi(hi8_env) != 0) : is_uma;
        size_t vf_hi8 = 0, vt_hi8 = 0;
        if (want_head_i8) cudaMemGetInfo(&vf_hi8, &vt_hi8);
        const bool build_head_i8 = want_head_i8 && head.valid() &&
                                   (head.bits == 6 || head.bits == 8 || head.bits == 16) &&
                                   ((head.K & 63) == 0) && ((head.N & 7) == 0) &&
                                   (vf_hi8 > kernels::affine_head_int8_shadow_w_bytes(head.N, head.K) + (4ULL << 30));
        constexpr size_t kHcI8Bytes   = 24ULL * kHcMult * kHiddenSize;
        constexpr size_t kHcBf16Bytes = 24ULL * kHcMult * kHiddenSize * 2ULL;
        constexpr size_t kHcScBytes   = 24ULL * sizeof(float);
        std::vector<HcWeights*> pf_hc_bf16;
        pf_hc_bf16.reserve(kNumLayers * 2);
        for (int l = 0; l < kNumLayers; ++l) {
            if (layers[l].hc_attn.fn) pf_hc_bf16.push_back(&layers[l].hc_attn);
            if (layers[l].hc_ffn.fn)  pf_hc_bf16.push_back(&layers[l].hc_ffn);
        }

        size_t i4_tot = 0;
        for (auto* p : dec_int4) {
            i4_tot = align256(i4_tot) + kernels::mxfp8_int4_shadow_w_bytes(p->N, p->K);
            i4_tot = align256(i4_tot) + kernels::mxfp8_int4_shadow_s_bytes(p->N, p->K);
            i4_tot = align256(i4_tot) + kernels::mxfp8_int4_shadow_r_bytes(p->N);
        }
        for (size_t i = 0; i < dec_hc8.size(); ++i) {
            i4_tot = align256(i4_tot) + kHcI8Bytes;
            i4_tot = align256(i4_tot) + kHcScBytes;
        }
        for (size_t i = 0; i < pf_hc_bf16.size(); ++i) {
            i4_tot = align256(i4_tot) + kHcBf16Bytes;
        }
        for (const auto& r : dec_rtr) {
            i4_tot = align256(i4_tot) + static_cast<size_t>(r.E) * kHiddenSize;
            i4_tot = align256(i4_tot) + static_cast<size_t>(r.E) * sizeof(float);
        }
        if (build_head_i4) {
            i4_tot = align256(i4_tot) + kernels::mxfp8_int4_shadow_w_bytes(head.N, head.K);
            i4_tot = align256(i4_tot) + kernels::affine_head_int4_shadow_s_bytes(head.N, head.K);
            i4_tot = align256(i4_tot) + static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
            i4_tot = align256(i4_tot) + static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
        }
        if (build_head_i8) {
            i4_tot = align256(i4_tot) + kernels::affine_head_int8_shadow_w_bytes(head.N, head.K);
            i4_tot = align256(i4_tot) + kernels::affine_head_int8_shadow_s_bytes(head.N, head.K);
            i4_tot = align256(i4_tot) + static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
            i4_tot = align256(i4_tot) + static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
        }

        if (i4_tot > 0 && cudaMalloc(&d_int4_slab, i4_tot) == cudaSuccess) {
            d_int4_bytes = i4_tot;
            size_t cur = 0;
            for (auto* p : dec_int4) {
                cur = align256(cur);
                auto* dw = reinterpret_cast<uint32_t*>(d_int4_slab + cur);
                cur += kernels::mxfp8_int4_shadow_w_bytes(p->N, p->K);
                cur = align256(cur);
                void* ds = d_int4_slab + cur;
                cur += kernels::mxfp8_int4_shadow_s_bytes(p->N, p->K);
                cur = align256(cur);
                auto* dr = reinterpret_cast<float*>(d_int4_slab + cur);
                cur += kernels::mxfp8_int4_shadow_r_bytes(p->N);
                kernels::mxfp8_build_int4_shadow_gpu(p->weight, p->scales_raw, dw, ds, dr, p->N, p->K, 0);
                p->w_i4 = dw;
                p->s_i4 = ds;
                p->r_i4 = dr;
            }
            for (auto* hc : dec_hc8) {
                cur = align256(cur);
                auto* di8 = reinterpret_cast<int8_t*>(d_int4_slab + cur);
                cur += kHcI8Bytes;
                cur = align256(cur);
                auto* dsc = reinterpret_cast<float*>(d_int4_slab + cur);
                cur += kHcScBytes;
                kernels::hc_build_i8_shadow_gpu(hc->fn, di8, dsc, 0);
                hc->fn_i8    = di8;
                hc->fn_i8_sc = dsc;
            }
            for (auto* hc : pf_hc_bf16) {
                cur = align256(cur);
                void* dbf = d_int4_slab + cur;
                cur += kHcBf16Bytes;
                kernels::hc_build_bf16_shadow_gpu(hc->fn, dbf, 0);
                hc->fn_bf16 = dbf;
            }
            for (const auto& r : dec_rtr) {
                cur = align256(cur);
                auto* dw = reinterpret_cast<int8_t*>(d_int4_slab + cur);
                cur += static_cast<size_t>(r.E) * kHiddenSize;
                cur = align256(cur);
                auto* ds = reinterpret_cast<float*>(d_int4_slab + cur);
                cur += static_cast<size_t>(r.E) * sizeof(float);
                kernels::router_build_i8_shadow_gpu(r.w, dw, ds, r.E, kHiddenSize, 0);
                *r.out_w = dw;
                *r.out_s = ds;
            }
            if (build_head_i4) {
                cur = align256(cur);
                auto* dw = reinterpret_cast<uint32_t*>(d_int4_slab + cur);
                cur += kernels::mxfp8_int4_shadow_w_bytes(head.N, head.K);
                cur = align256(cur);
                void* ds = d_int4_slab + cur;
                cur += kernels::affine_head_int4_shadow_s_bytes(head.N, head.K);
                cur = align256(cur);
                void* derr = d_int4_slab + cur;
                cur += static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
                cur = align256(cur);
                void* dwl2 = d_int4_slab + cur;
                cur += static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
                kernels::affine_head_build_i4_shadow_gpu(head, dw, ds, 0, derr, dwl2);
                head.w_i4       = dw;
                head.s_i4       = ds;
                head.row_err_l2 = derr;
                head.row_w_l2   = dwl2;
            }
            if (build_head_i8) {
                cur = align256(cur);
                auto* dw8 = reinterpret_cast<int8_t*>(d_int4_slab + cur);
                cur += kernels::affine_head_int8_shadow_w_bytes(head.N, head.K);
                cur = align256(cur);
                void* ds8 = d_int4_slab + cur;
                cur += kernels::affine_head_int8_shadow_s_bytes(head.N, head.K);
                cur = align256(cur);
                void* derr8 = d_int4_slab + cur;
                cur += static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
                cur = align256(cur);
                void* dwl28 = d_int4_slab + cur;
                cur += static_cast<size_t>(head.N) * 8ULL * sizeof(uint16_t);
                kernels::affine_head_build_i8_shadow_gpu(head, dw8, ds8, 0, derr8, dwl28);
                head.w_i8          = dw8;
                head.s_i8          = ds8;
                head.row_err_l2_i8 = derr8;
                head.row_w_l2_i8   = dwl28;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        } else {
            (void)cudaGetLastError();
            d_int4_slab = nullptr;
            d_int4_bytes = 0;
        }
    }

    // Optional DGX Spark UMA Blackwell 345-TFLOPS NVFP4 (VEC16_UE4M3) dense prefill shadow (~0.04s on GPU):
    // Auto-enabled ONLY on unified-memory GPUs (GB10, is_uma==true) unless DS41J_PF_DENSE_NVFP4=0.
    // Zero VRAM & zero overhead on discrete GDDR7 GPUs (RTX PRO 6000).
    const char* nvf4_env = std::getenv("DS41J_PF_DENSE_NVFP4");
    const bool build_nvfp4_pf = (nvf4_env != nullptr) ? (std::atoi(nvf4_env) != 0) : is_uma;
    if (build_nvfp4_pf) {
        std::vector<MxFp8Linear*> pf_nvf4;
        pf_nvf4.reserve(40 * 9);
        for (int l = 0; l < kNumLayers; ++l) {
            auto& lw = layers[l];
            for (MxFp8Linear* p : {&lw.wq_a, &lw.wq_b, &lw.wkv, &lw.wo_a, &lw.wo_b,
                                   &lw.engram_wkv, &lw.shared_w1, &lw.shared_w3, &lw.shared_w2}) {
                // Skip tiny-K shapes (e.g. TP=4 shared_w2 K=576) where MXFP8 is faster than NVFP4
                if (p->valid() && p->K >= 1024 && (p->K & 63) == 0 && (p->N & 15) == 0) {
                    pf_nvf4.push_back(p);
                }
            }
        }
        size_t nvf4_tot = 0;
        for (auto* p : pf_nvf4) {
            nvf4_tot = align256(nvf4_tot) + kernels::mxfp8_nvfp4_w_bytes(p->N, p->K);
            nvf4_tot = align256(nvf4_tot) + kernels::mxfp8_nvfp4_s_bytes(p->N, p->K);
        }
        size_t vf_now = 0, vt_now = 0;
        cudaMemGetInfo(&vf_now, &vt_now);
        if (nvf4_tot > 0 && vf_now > nvf4_tot + (4ULL << 30) &&
            cudaMalloc(&d_nvfp4_slab, nvf4_tot) == cudaSuccess) {
            d_nvfp4_bytes = nvf4_tot;
            size_t cur = 0;
            for (auto* p : pf_nvf4) {
                cur = align256(cur);
                uint8_t* dw = d_nvfp4_slab + cur;
                cur += kernels::mxfp8_nvfp4_w_bytes(p->N, p->K);
                cur = align256(cur);
                uint8_t* ds = d_nvfp4_slab + cur;
                cur += kernels::mxfp8_nvfp4_s_bytes(p->N, p->K);
                const float gsc = kernels::mxfp8_build_nvfp4_shadow_gpu(
                    p->weight, p->scales_raw, dw, ds, p->N, p->K, 0);
                p->w_nvfp4      = dw;
                p->s_nvfp4      = ds;
                p->nvfp4_gscale = gsc;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        } else {
            (void)cudaGetLastError();
            d_nvfp4_slab = nullptr;
            d_nvfp4_bytes = 0;
        }
    }

    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t vram_free_after = 0, vram_tot_after = 0;
    cudaMemGetInfo(&vram_free_after, &vram_tot_after);
    std::printf("[ds41j_loader] Rank %d/%d (GPU %d, I=%d) loaded %.2f GiB GPU + %.2f GiB HostMapped (+ %.1f MiB swz + %.2f GiB i4-dec + %.2f GiB nvf4-pf) in %.2f s (%.2f GB/s) | vram_free=%.2f GiB | offloaded_moe=%d | dspark=%d vision=%d engram_meta=%d\n",
                rank, world_size, device_id, i_rank,
                d_slab_bytes / (1024.0 * 1024.0 * 1024.0),
                h_slab_bytes / (1024.0 * 1024.0 * 1024.0),
                d_swz_bytes / (1024.0 * 1024.0),
                d_int4_bytes / (1024.0 * 1024.0 * 1024.0),
                d_nvfp4_bytes / (1024.0 * 1024.0 * 1024.0),
                load_seconds,
                ((d_slab_bytes + h_slab_bytes) / 1e9) / std::max(load_seconds, 1e-3),
                vram_free_after / (1024.0 * 1024.0 * 1024.0),
                offloaded_moe_layers,
                (int)dspark.valid, (int)vision.valid, (int)engram_meta.valid);
    std::fflush(stdout);
    return true;
}

} // namespace ds41j
