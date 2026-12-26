// ============================================================================
// ds41j_engram.cpp — SSD-Resident 203 GB Engram Provider
//
// Features:
//  - Zero external libraries: uses raw Linux kernel io_uring syscalls
//    (__NR_io_uring_setup / __NR_io_uring_enter / __NR_io_uring_register)
//    with IORING_OP_READ_FIXED!
//  - Probes STATX_DIOALIGN on NVMe (512 B on DGX Spark Samsung NVMe vs 4096 B
//    -> 6.16x less read amplification for 256B weight + 8B scale rows!).
//  - 8 parallel worker threads, each with its own O_DIRECT fd + io_uring +
//    registered aligned read buffer!
//  - Sharded 64-way concurrent LRU RAM hot cache (default 2 GiB, configurable)
//    storing dequantized BF16 [256] rows -> sub-ms hits on multi-turn agentic prompts!
//  - 25 ms background NVMe APST keepalive thread preventing SSD sleep latency spikes.
//  - Exact 1214 N-gram hash engine loaded from engram_aux.safetensors.
// ============================================================================

#include "ds41j_engram.h"
#include "ds41j_config.h"

#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ds41j::engram {
namespace {

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Fast exact FP8 E4M3 -> float32 LUT (256 entries, initialized once!)
struct Fp8Tables {
    float e4m3[256];
    float ue8m0[256];
    Fp8Tables() {
        for (int i = 0; i < 256; ++i) {
            uint8_t b = static_cast<uint8_t>(i);
            uint32_t sign = (b >> 7) & 1u;
            uint32_t exp  = (b >> 3) & 0xFu;
            uint32_t mant = b & 0x7u;
            float val = 0.0f;
            if (exp == 0xFu && mant == 0x7u) {
                val = 0.0f; // NaN -> 0
            } else if (exp == 0u) {
                val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
            } else {
                val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            }
            e4m3[i] = sign ? -val : val;

            if (i == 255) {
                ue8m0[i] = 0.0f;
            } else if (i == 0) {
                uint32_t bits = 0x00400000u;
                std::memcpy(&ue8m0[i], &bits, 4);
            } else {
                uint32_t bits = static_cast<uint32_t>(i) << 23;
                std::memcpy(&ue8m0[i], &bits, 4);
            }
        }
    }
};

static const Fp8Tables& fp8_tables() {
    static const Fp8Tables t;
    return t;
}

static bool parse_safetensors_offset(
    const std::string& path,
    const std::string& tensor_name,
    uint64_t& out_abs_off,
    uint64_t& out_nbytes,
    uint64_t& out_rows
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ssize_t got = ::pread(fd, hdr.data(), static_cast<size_t>(hdr_len), 8);
    ::close(fd);
    if (got != static_cast<ssize_t>(hdr_len)) return false;

    const std::string key = "\"" + tensor_name + "\"";
    size_t pos = hdr.find(key);
    if (pos == std::string::npos) return false;
    size_t s0 = hdr.find('{', pos + key.size());
    size_t s1 = hdr.find('}', s0);
    if (s0 == std::string::npos || s1 == std::string::npos) return false;
    std::string obj = hdr.substr(s0, s1 - s0 + 1);

    size_t sp = obj.find("\"shape\"");
    if (sp == std::string::npos) return false;
    size_t sb = obj.find('[', sp);
    if (sb == std::string::npos) return false;
    out_rows = std::strtoull(obj.c_str() + sb + 1, nullptr, 10);

    size_t dp = obj.find("\"data_offsets\"");
    if (dp == std::string::npos) return false;
    size_t db = obj.find('[', dp);
    if (db == std::string::npos) return false;
    char* end1 = nullptr;
    uint64_t b0 = std::strtoull(obj.c_str() + db + 1, &end1, 10);
    if (!end1) return false;
    size_t comma = obj.find(',', static_cast<size_t>(end1 - obj.c_str()));
    if (comma == std::string::npos) return false;
    uint64_t b1 = std::strtoull(obj.c_str() + comma + 1, nullptr, 10);
    if (b1 < b0 || b1 > INT64_MAX - 8ULL - hdr_len) return false;
    out_abs_off = 8ULL + hdr_len + b0;
    out_nbytes = b1 - b0;
    return true;
}

static uint32_t probe_dio_align(int fd) {
#ifdef STATX_DIOALIGN
    struct statx stx{};
    if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0) {
        if ((stx.stx_mask & STATX_DIOALIGN) && stx.stx_dio_offset_align >= 512u) {
            return stx.stx_dio_offset_align;
        }
    }
#endif
    return 4096u;
}

// A direct read may end before the alignment padding. Only the actual
// payload matters. Resume short reads on the buffered descriptor so neither
// the pointer nor offset of the retry needs direct-I/O alignment.
static bool finish_read(int buffered, uint8_t* dst, uint64_t off, uint32_t need, ssize_t got) {
    uint32_t done = got > 0 ? static_cast<uint32_t>(got) : 0;
    unsigned interrupted = 0;
    while (done < need) {
        const ssize_t n = ::pread(buffered, dst + done, need - done, static_cast<off_t>(off + done));
        if (n < 0 && errno == EINTR && ++interrupted <= 16) continue;
        if (n <= 0) {
            std::fprintf(stderr, "[ds41j] Engram table read at byte %llu failed (%s). Check the files and restart.\n",
                         static_cast<unsigned long long>(off + done), n == 0 ? "unexpected EOF" : std::strerror(errno));
            return false;
        }
        done += static_cast<uint32_t>(n);
    }
    return true;
}

// Minimal raw Linux io_uring wrapper for batched IORING_OP_READ_FIXED (zero external deps!)
struct RawIoUring {
    static constexpr uint32_t kQueueDepth = 512;
    int ring_fd = -1;
    void* sq_ptr = nullptr;
    size_t sq_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    uint8_t* reg_buf = nullptr;
    size_t   reg_buf_bytes = 0;
    bool     registered = false;

    bool init(size_t buf_bytes) {
        struct io_uring_params p{};
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, kQueueDepth, &p));
        if (ring_fd < 0 && p.flags != 0) {
            std::memset(&p, 0, sizeof(p));
            ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, kQueueDepth, &p));
        }
        if (ring_fd < 0) return false;

        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(::mmap(
            nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

        auto* cb = static_cast<uint8_t*>(cq_ptr);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        // Allocate 4 KiB page-aligned registered buffer for O_DIRECT READ_FIXED
        reg_buf_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
        if (::posix_memalign(reinterpret_cast<void**>(&reg_buf), 4096, reg_buf_bytes) != 0) {
            reg_buf = nullptr;
            destroy();
            return false;
        }
        std::memset(reg_buf, 0, reg_buf_bytes);
        struct iovec iov{reg_buf, reg_buf_bytes};
        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
            registered = true;
        }
        return true;
    }

    void destroy() {
        const int saved = errno;   // PR #61 (credit @Blackwellboy): init() cleans up here, and the caller reports why it failed
        if (ring_fd >= 0 && registered) {
            ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            registered = false;
        }
        // On fatal enter failure a submitted direct read could still own
        // this memory. Never give it back to the heap before process exit.
        if (reg_buf && !retired) std::free(reg_buf);
        reg_buf = nullptr;
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
        errno = saved;
    }

    struct ReadReq {
        int fd;
        uint64_t offset;
        uint32_t len;
        uint32_t buf_off;
        uint32_t need; // last required byte relative to offset, exclusive
    };

    // Do not wait for completions from entries the kernel never accepted.
    // A permanent enter error leaves ownership of in-flight buffers unclear.
    // Retire this ring until shutdown. Its buffers must never be reused.
    bool retired = false;
    bool enter(uint32_t submit, uint32_t wait) {
        if (retired) return false;
        unsigned interrupted = 0;
        do {
            long ret = ::syscall(__NR_io_uring_enter, ring_fd, submit, wait, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret < 0 && errno == EINTR && ++interrupted <= 16) continue;
            if (ret < 0 || (submit && !ret) || ret > submit) {
                std::fprintf(stderr, "[ds41j] Engram read queue failed (%s). Restart required.\n",
                             ret < 0 ? std::strerror(errno) : "incomplete submission");
                retired = true;
                return false;
            }
            submit -= static_cast<uint32_t>(ret);
            if (!submit) return true;
        } while (true);
    }

    // Submit up to kQueueDepth aligned reads in a single io_uring_enter syscall and wait for all!
    bool submit_and_wait(const ReadReq* reqs, uint32_t count, int buffered) {
        if (count == 0) return true;
        uint32_t tail = *sq_tail;
        const uint32_t mask = *sq_mask;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.fd        = reqs[i].fd;
            sqe.off       = reqs[i].offset;
            sqe.addr      = reinterpret_cast<uint64_t>(reg_buf + reqs[i].buf_off);
            sqe.len       = reqs[i].len;
            sqe.buf_index = 0;
            sqe.user_data = i;
            sq_array[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

        static const int kTimeoutMs = [] {
            const char* e = std::getenv("DS41J_ENGRAM_TIMEOUT_MS");
            if (e && *e) {
                int v = std::atoi(e);
                if (v >= 0) return v;
            }
            return 15000;
        }();

        uint32_t completed = 0;
        // Submit without indefinite wait so we can guard completion with poll(15s) + IORING_OP_ASYNC_CANCEL.
        if (!enter(count, 0)) return false;

        uint32_t c_head = *cq_head;
        const uint32_t c_mask = *cq_mask;
        bool any_err = false;
        while (completed < count) {
            uint32_t c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            if (c_head == c_tail) {
                if (kTimeoutMs > 0 && ring_fd >= 0) {
                    struct pollfd pfd{};
                    pfd.fd = ring_fd;
                    pfd.events = POLLIN;
                    int pr = 0;
                    do { pr = ::poll(&pfd, 1, kTimeoutMs); } while (pr < 0 && errno == EINTR);
                    if (pr == 0) {
                        std::fprintf(stderr, "[ds41j] Engram io_uring timed out after %d ms; issuing IORING_OP_ASYNC_CANCEL and retiring ring.\n", kTimeoutMs);
#ifdef IORING_OP_ASYNC_CANCEL
                        uint32_t ctail_sq = *sq_tail;
                        uint32_t cidx = ctail_sq & mask;
                        struct io_uring_sqe& csqe = sqes[cidx];
                        std::memset(&csqe, 0, sizeof(csqe));
                        csqe.opcode = IORING_OP_ASYNC_CANCEL;
#ifdef IORING_ASYNC_CANCEL_ALL
                        csqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
#endif
                        csqe.user_data = UINT64_MAX;
                        sq_array[cidx] = cidx;
                        __atomic_store_n(sq_tail, ctail_sq + 1, __ATOMIC_RELEASE);
                        (void)enter(1, 0);
                        struct pollfd cpfd{ring_fd, POLLIN, 0};
                        (void)::poll(&cpfd, 1, 1000);
#endif
                        retired = true;
                        return false;
                    }
                    if (pr < 0) {
                        retired = true;
                        return false;
                    }
                    // Poll reported ready; loop back to check cq_tail (or fetch events).
                    if (__atomic_load_n(cq_tail, __ATOMIC_ACQUIRE) != c_head) continue;
                }
                if (!enter(0, count - completed)) return false;
                continue;
            }
            while (c_head != c_tail && completed < count) {
                const struct io_uring_cqe& cqe = cqes[c_head & c_mask];
                if (cqe.user_data == UINT64_MAX) {
                    ++c_head;
                    continue;
                }
                if (cqe.user_data >= count) { retired = true; any_err = true; }
                else {
                    const auto& q = reqs[cqe.user_data];
                    if (cqe.res < static_cast<int>(q.need) &&
                        !finish_read(buffered, reg_buf + q.buf_off, q.offset, q.need, cqe.res)) any_err = true;
                }
                ++c_head;
                ++completed;
            }
            __atomic_store_n(cq_head, c_head, __ATOMIC_RELEASE);
        }
        return !any_err;
    }
};

static size_t query_mem_available_bytes() noexcept {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t avail_kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            avail_kb = std::strtoull(line + 13, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return avail_kb * 1024ULL;
}

static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Wave 5A-1: Zero-malloc, demand-paged, 256-stripe 4-way set-associative FP8 row cache.
// Uses mmap(MAP_ANONYMOUS|MAP_PRIVATE) + MADV_HUGEPAGE with bit-63 valid flag so
// startup takes <1 ms and unused capacity consumes 0 bytes of physical RSS!
struct FlatFp8Cache {
    static constexpr size_t kWays    = 4;
    static constexpr size_t kStripes = 256;
    static constexpr uint64_t kValidBit = 1ULL << 63;

    struct SetMeta {
        uint64_t keys[kWays];
        uint32_t stamps[kWays];
    };

    SetMeta* meta = nullptr;
    uint8_t* payload = nullptr;
    size_t   meta_bytes = 0;
    size_t   payload_bytes = 0;
    size_t   n_sets = 0;
    size_t   row_bytes = 256;   // 256B FP8 (when scales resident) or 264B (FP8 + 8B UE8M0)
    bool     has_scale = false;
    std::mutex stripes[kStripes];
    uint32_t   clocks[kStripes]{};

    bool init(size_t budget_bytes, bool store_scale) {
        destroy();
        has_scale = store_scale;
        row_bytes = store_scale ? 264ULL : 256ULL;
        const size_t set_bytes = sizeof(SetMeta) + kWays * row_bytes;
        if (budget_bytes < set_bytes * kStripes) return true; // disabled cleanly
        n_sets = budget_bytes / set_bytes;
        meta_bytes = n_sets * sizeof(SetMeta);
        payload_bytes = n_sets * kWays * row_bytes;

        void* mp = ::mmap(nullptr, meta_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED) { destroy(); return false; }
        void* pp = ::mmap(nullptr, payload_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (pp == MAP_FAILED) { ::munmap(mp, meta_bytes); destroy(); return false; }
#ifdef MADV_HUGEPAGE
        ::madvise(mp, meta_bytes, MADV_HUGEPAGE);
        ::madvise(pp, payload_bytes, MADV_HUGEPAGE);
#endif
        // Parallel pre-fault at startup (~80-100ms for 8 GiB across 16 threads) so the first
        // cold inference query NEVER stalls on 2 MiB THP zero-fill page faults!
        {
            const int n_pf = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
            auto prefault = [&](uint8_t* ptr, size_t nbytes) {
                std::vector<std::thread> ths;
                ths.reserve(n_pf);
                const size_t chunk = (nbytes + n_pf - 1) / n_pf;
                for (int t = 0; t < n_pf; ++t) {
                    const size_t lo = static_cast<size_t>(t) * chunk;
                    const size_t hi = std::min(nbytes, lo + chunk);
                    if (lo >= hi) continue;
                    ths.emplace_back([ptr, lo, hi]() {
                        volatile uint8_t* vp = ptr;
                        for (size_t off = lo; off < hi; off += 4096ULL) {
                            vp[off] = 0u;
                        }
                    });
                }
                for (auto& th : ths) th.join();
            };
            prefault(static_cast<uint8_t*>(mp), meta_bytes);
            prefault(static_cast<uint8_t*>(pp), payload_bytes);
        }
        meta = static_cast<SetMeta*>(mp);
        payload = static_cast<uint8_t*>(pp);
        std::memset(clocks, 0, sizeof(clocks));
        return true;
    }

    void destroy() {
        if (meta)    { ::munmap(meta, meta_bytes); meta = nullptr; }
        if (payload) { ::munmap(payload, payload_bytes); payload = nullptr; }
        meta_bytes = payload_bytes = n_sets = 0;
    }

    bool lookup(uint64_t raw_key, uint8_t* dst_fp8, uint8_t* dst_sc) {
        if (n_sets == 0) return false;
        const uint64_t k = raw_key | kValidBit;
        const uint64_t h = splitmix64(raw_key);
        const size_t si = static_cast<size_t>((static_cast<unsigned __int128>(h) * n_sets) >> 64);
        const size_t st = si & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes[st]);
        SetMeta& sm = meta[si];
        for (size_t w = 0; w < kWays; ++w) {
            if (sm.keys[w] == k) {
                sm.stamps[w] = ++clocks[st];
                const uint8_t* src = payload + (si * kWays + w) * row_bytes;
                std::memcpy(dst_fp8, src, 256);
                if (has_scale && dst_sc) std::memcpy(dst_sc, src + 256, 8);
                return true;
            }
        }
        return false;
    }

    // Lock-free read-only lookup for BulkLookup (called under bulk_mu with zero concurrent writers!)
    bool lookup_unlocked(uint64_t raw_key, uint8_t* dst_fp8, uint8_t* dst_sc) const noexcept {
        if (n_sets == 0) return false;
        const uint64_t k = raw_key | kValidBit;
        const uint64_t h = splitmix64(raw_key);
        const size_t si = static_cast<size_t>((static_cast<unsigned __int128>(h) * n_sets) >> 64);
        const SetMeta& sm = meta[si];
        for (size_t w = 0; w < kWays; ++w) {
            if (sm.keys[w] == k) {
                const uint8_t* src = payload + (si * kWays + w) * row_bytes;
                std::memcpy(dst_fp8, src, 256);
                if (has_scale && dst_sc) std::memcpy(dst_sc, src + 256, 8);
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t raw_key, const uint8_t* src_fp8, const uint8_t* src_sc) {
        if (n_sets == 0) return;
        const uint64_t k = raw_key | kValidBit;
        const uint64_t h = splitmix64(raw_key);
        const size_t si = static_cast<size_t>((static_cast<unsigned __int128>(h) * n_sets) >> 64);
        const size_t st = si & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes[st]);
        SetMeta& sm = meta[si];
        size_t victim = 0;
        uint32_t oldest = UINT32_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (sm.keys[w] == k) {
                sm.stamps[w] = ++clocks[st];
                return;
            }
            if ((sm.keys[w] & kValidBit) == 0) {
                victim = w;
                break;
            }
            if (sm.stamps[w] < oldest) {
                oldest = sm.stamps[w];
                victim = w;
            }
        }
        sm.keys[victim] = k;
        sm.stamps[victim] = ++clocks[st];
        uint8_t* dst = payload + (si * kWays + victim) * row_bytes;
        std::memcpy(dst, src_fp8, 256);
        if (has_scale && src_sc) std::memcpy(dst + 256, src_sc, 8);
    }
};

static inline void dequant_engram_row(const uint8_t* w256, const uint8_t* s8, uint16_t* out256) noexcept {
    const auto& tbl = fp8_tables();
    for (int g = 0; g < 8; ++g) {
        const float sc = tbl.ue8m0[s8[g]];
        const uint8_t* wp = w256 + g * 32;
        uint16_t* op = out256 + g * 32;
        for (int i = 0; i < 32; ++i) {
            op[i] = f32_to_bf16_rn(tbl.e4m3[wp[i]] * sc);
        }
    }
}

} // namespace

struct EngramStore::Impl {
    EngramHashMeta meta;
    EngramConfig cfg;
    uint64_t prime_u64[2][24]{};
    uint64_t prime_rcp[2][24]{}; // floor(2^64 / p) for exact 0-ULP Barrett signed modulo!

    static inline int64_t exact_mod_barrett(int64_t x, uint64_t p, uint64_t rcp) noexcept {
        const uint64_t ax = (x < 0) ? (0ULL - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
        const uint64_t q  = static_cast<uint64_t>((static_cast<unsigned __int128>(ax) * rcp) >> 64);
        uint64_t r = ax - q * p;
        if (r >= p) r -= p;
        if (x < 0 && r != 0ULL) r = p - r;
        return static_cast<int64_t>(r);
    }

    struct LayerFile {
        std::string path;
        int fd_dio = -1;
        int fd_buf = -1;
        uint64_t w_off = 0, w_nbytes = 0, num_rows = 0;
        uint64_t s_off = 0, s_nbytes = 0;
        uint8_t* scale_ram = nullptr; // optional resident 3.07 GiB UE8M0 scale table (0 NVMe scale IOPS!)
        size_t   scale_ram_bytes = 0;
    };
    LayerFile files[2];
    uint32_t dio_align = 512u;
    uint32_t slot_stride = 1024u;
    bool using_dio = false;
    bool using_uring = false;
    int uring_workers = 0;
    int uring_errno = 0;
    bool scales_resident = false;
    size_t cache_budget_bytes = 0;

    std::atomic<bool> fault{false};
    FlatFp8Cache cache;

    // Persistent worker pool with per-worker io_uring
    struct MissItem {
        uint64_t row;
        uint32_t slot;
    };
    struct UniqRun {
        uint64_t row;
        uint32_t s_lo;
        uint32_t s_hi;
    };
    struct Worker {
        std::thread th;
        RawIoUring ring;
        uint8_t* fallback_buf = nullptr;
        size_t fallback_sz = 0;
        std::vector<std::vector<MissItem>> miss_buckets;
        std::vector<MissItem> my_sorted;
        std::vector<UniqRun>  my_uniq;
    };
    std::vector<Worker> workers;

    // Work dispatch state
    enum class WorkMode : int {
        SmallUniq = 0,
        BulkLookup = 1,
        BulkRead = 2
    };
    std::mutex bulk_mu;
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    bool stop_flag = false;
    uint64_t gen = 0;
    int active_workers = 0;

    WorkMode work_mode = WorkMode::SmallUniq;
    int cur_layer_slot = 0;
    const std::vector<int64_t>* cur_uniq = nullptr;
    std::vector<uint8_t>* cur_out_uniq_fp8 = nullptr;
    std::vector<uint8_t>* cur_out_uniq_sc  = nullptr;

    // Direct zero-copy bulk-prefill state (parallel LBA bucket partition -> parallel sort/dedup -> continuous sliding-window io_uring!)
    const int64_t* bulk_row_ids = nullptr;
    size_t bulk_total_slots = 0;
    uint8_t*  bulk_out_packed = nullptr;
    uint16_t* bulk_out_bf16   = nullptr;

    // Async prefetch threads (one per layer slot 0=L1, 1=L14)
    std::thread pf_thread[2];
    bool pf_active[2] = {false, false};
    bool pf_ok[2] = {true, true};
    std::atomic<bool> pf_done[2]{true, true};

    // APST keepalive thread
    std::thread apst_th;
    std::atomic<bool> apst_stop{false};

    // Telemetry
    std::atomic<uint64_t> stat_lookups{0};
    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_ssd_reads{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};

    // Small reads (a decode step's few dozen rows) go out from the calling thread on a serialized per-layer ring.
    RawIoUring quick[2];
    std::mutex quick_mu[2];
    std::atomic<int> bulk_active{0};
    static constexpr size_t kQuickRows = 256;
    static bool quick_on() {
        static const bool v = [] {
            const char* e = std::getenv("DS41J_ENGRAM_QUICK");
            return !e || std::atoi(e) != 0;
        }();
        return v;
    }

    static inline void cpu_relax() noexcept {
#if defined(__aarch64__)
        __asm__ __volatile__("isb" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
        __asm__ __volatile__("pause" ::: "memory");
#endif
    }

    bool quick_read(int l, const std::vector<int64_t>& uniq, uint8_t* out_w, uint8_t* out_s) {
        if (uniq.empty()) return true;
        if (!quick_on()) return false;
        const auto& lf = files[l];
        const size_t max_rows = lf.scale_ram ? (2 * kQuickRows) : kQuickRows;
        if (uniq.size() > max_rows) return false;
        std::lock_guard<std::mutex> qlk(quick_mu[l]);
        RawIoUring& ring = quick[l];
        if (ring.ring_fd < 0) return false;
        const int fd = using_dio ? lf.fd_dio : lf.fd_buf;
        const uint64_t mask = using_dio ? ~static_cast<uint64_t>(dio_align - 1u) : ~0ULL;
        RawIoUring::ReadReq rq[2 * kQuickRows];
        uint32_t w_at[2 * kQuickRows], s_at[kQuickRows], n = 0;
        uint64_t bytes = 0;
        auto put = [&](uint64_t abs, uint32_t len) {
            const uint64_t al = abs & mask;
            const uint32_t pre = static_cast<uint32_t>(abs - al);
            const uint32_t rl = using_dio ? ((pre + len + dio_align - 1u) & ~(dio_align - 1u)) : len;
            const uint32_t buf = n * slot_stride;
            rq[n++] = {fd, al, rl, buf, pre + len};
            bytes += rl;
            return buf + pre;
        };
        for (size_t j = 0; j < uniq.size(); ++j) {
            const uint64_t row = static_cast<uint64_t>(uniq[j]);
            w_at[j] = put(lf.w_off + row * 256ULL, 256u);
            if (!lf.scale_ram) s_at[j] = put(lf.s_off + row * 8ULL, 8u);
        }
        if (!ring.submit_and_wait(rq, n, lf.fd_buf)) { fault.store(true); return false; }
        for (size_t j = 0; j < uniq.size(); ++j) {
            std::memcpy(out_w + j * 256ULL, ring.reg_buf + w_at[j], 256);
            std::memcpy(out_s + j * 8ULL,
                        lf.scale_ram ? (lf.scale_ram + static_cast<uint64_t>(uniq[j]) * 8ULL) : (ring.reg_buf + s_at[j]), 8);
        }
        stat_ssd_reads.fetch_add(n, std::memory_order_relaxed);
        stat_ssd_bytes.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    // One standing thread per layer runs packed prefetches: spins briefly after decode jobs (unless bulk prefill is active), then sleeps.
    struct Standing {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::mutex done_mu;
        std::condition_variable done_cv;
        std::atomic<uint64_t> posted{0};
        std::atomic<bool> stop{false};
        std::vector<int64_t> ids;
        int n_tokens = 0;
        uint8_t* out = nullptr;
    } standing[2];

    void standing_loop(int l) {
        Standing& w = standing[l];
        uint64_t seen = 0;
        int last_n_tokens = 0;
        while (true) {
            bool got = (w.posted.load(std::memory_order_acquire) != seen);
            if (!got && last_n_tokens > 0 && last_n_tokens <= 64 && bulk_active.load(std::memory_order_relaxed) == 0) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
                unsigned k = 0;
                while (!(got = (w.posted.load(std::memory_order_acquire) != seen)) &&
                       !w.stop.load(std::memory_order_relaxed) &&
                       bulk_active.load(std::memory_order_relaxed) == 0) {
                    cpu_relax();
                    if ((++k & 255u) == 0u && std::chrono::steady_clock::now() > until) break;
                }
            }
            if (!got) {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] {
                    return w.stop.load(std::memory_order_acquire) || w.posted.load(std::memory_order_acquire) != seen;
                });
            }
            if (w.stop.load(std::memory_order_acquire)) return;
            ++seen;
            last_n_tokens = w.n_tokens;
            pf_ok[l] = fetch_core(l, w.ids.data(), w.n_tokens, w.out, nullptr);
            {
                std::lock_guard<std::mutex> lk(w.done_mu);
                pf_done[l].store(true, std::memory_order_release);
            }
            w.done_cv.notify_all();
        }
    }

    void run_workers(WorkMode mode, int layer_slot) {
        const bool is_bulk = (mode != WorkMode::SmallUniq);
        if (is_bulk) bulk_active.fetch_add(1, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lk(work_mu);
        work_mode = mode;
        cur_layer_slot = layer_slot;
        active_workers = static_cast<int>(workers.size());
        ++gen;
        work_cv.notify_all();
        done_cv.wait(lk, [&] { return active_workers == 0; });
        if (is_bulk) bulk_active.fetch_sub(1, std::memory_order_relaxed);
    }

    void worker_loop(int wid) {
        uint64_t my_gen = 0;
        const size_t n_workers = workers.size();
        const uint32_t align = using_dio ? dio_align : 1u;
        const uint32_t stride = slot_stride;

        std::vector<RawIoUring::ReadReq> reqs(RawIoUring::kQueueDepth);
        std::vector<uint32_t> w_in_off(RawIoUring::kQueueDepth);
        std::vector<uint32_t> s_in_off(RawIoUring::kQueueDepth);
        std::vector<uint32_t> batch_u(RawIoUring::kQueueDepth);
        // Continuous sliding-window pipelined io_uring slot metadata (keeps NVMe QD pinned at 480..512!)
        std::vector<uint32_t> free_slots(RawIoUring::kQueueDepth);
        std::vector<uint32_t> slot_u0(RawIoUring::kQueueDepth);
        std::vector<uint32_t> slot_u1(RawIoUring::kQueueDepth);
        std::vector<uint64_t> slot_w_al(RawIoUring::kQueueDepth);

        while (true) {
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait(lk, [&] { return stop_flag || gen > my_gen; });
                if (stop_flag) return;
                my_gen = gen;
            }

            const auto& lf = files[cur_layer_slot];
            const int fd = using_dio ? lf.fd_dio : lf.fd_buf;
            const uint8_t* res_sc = lf.scale_ram;
            const uint32_t max_batch_rows = res_sc ? RawIoUring::kQueueDepth : (RawIoUring::kQueueDepth / 2u);
            RawIoUring& ring = workers[wid].ring;
            uint64_t local_reads = 0;
            uint64_t local_bytes = 0;
            uint64_t local_hits = 0;

            // Keep the pool rendezvous balanced on every worker exit path.
            struct ReadFailure {};
            try {
            if (work_mode == WorkMode::BulkLookup) {
                const size_t total = bulk_total_slots;
                const size_t chunk = (total + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total, wid * chunk);
                const size_t i1 = std::min(total, i0 + chunk);
                const int lslot = cur_layer_slot;
                const uint64_t max_rows = lf.num_rows;
                auto& buckets = workers[wid].miss_buckets;
                for (auto& b : buckets) b.clear();

                uint8_t tmp_w[256], tmp_s[8];
                for (size_t s = i0; s < i1; ++s) {
                    const int64_t r = bulk_row_ids[s];
                    const size_t tok = s / kEngramRowsPerTok;
                    const size_t h   = s - tok * kEngramRowsPerTok;
                    if (r < 0 || static_cast<uint64_t>(r) >= max_rows) {
                        if (bulk_out_packed) {
                            uint8_t* dt = bulk_out_packed + tok * kEngramPackedTokBytes;
                            std::memset(dt + h * 256ULL, 0, 256);
                            std::memset(dt + kEngramInDim + h * 8ULL, 127, 8);
                        } else {
                            std::memset(bulk_out_bf16 + s * 256ULL, 0, 256 * sizeof(uint16_t));
                        }
                        continue;
                    }
                    const uint64_t row = static_cast<uint64_t>(r);
                    const uint64_t ckey = (static_cast<uint64_t>(lslot) << 48) | row;
                    uint8_t* dst_w = bulk_out_packed ? (bulk_out_packed + tok * kEngramPackedTokBytes + h * 256ULL) : tmp_w;
                    uint8_t* dst_s = bulk_out_packed ? (bulk_out_packed + tok * kEngramPackedTokBytes + kEngramInDim + h * 8ULL) : tmp_s;
                    if (cache.lookup_unlocked(ckey, dst_w, res_sc ? nullptr : dst_s)) {
                        if (res_sc) std::memcpy(dst_s, res_sc + row * 8ULL, 8);
                        if (!bulk_out_packed) dequant_engram_row(dst_w, dst_s, bulk_out_bf16 + s * 256ULL);
                        ++local_hits;
                    } else {
                        size_t b = (max_rows > 0) ? static_cast<size_t>((row * n_workers) / max_rows) : 0;
                        if (b >= n_workers) b = n_workers - 1;
                        buckets[b].push_back(MissItem{row, static_cast<uint32_t>(s)});
                    }
                }
                stat_hits.fetch_add(local_hits, std::memory_order_relaxed);
            } else if (work_mode == WorkMode::BulkRead) {
                const int lslot = cur_layer_slot;
                auto& my_sorted = workers[wid].my_sorted;
                auto& my_uniq   = workers[wid].my_uniq;
                my_sorted.clear();
                size_t total_b = 0;
                for (size_t src = 0; src < n_workers; ++src) total_b += workers[src].miss_buckets[wid].size();
                if (total_b > 0) {
                    my_sorted.reserve(total_b);
                    for (size_t src = 0; src < n_workers; ++src) {
                        const auto& vb = workers[src].miss_buckets[wid];
                        my_sorted.insert(my_sorted.end(), vb.begin(), vb.end());
                    }
                    // Parallel 1/16th ascending-LBA sort + zero-hash linear dedup (~0.7 ms vs 15 ms!)
                    std::sort(my_sorted.begin(), my_sorted.end(),
                              [](const MissItem& a, const MissItem& b) { return a.row < b.row; });
                    my_uniq.clear();
                    my_uniq.reserve(my_sorted.size());
                    for (uint32_t i = 0; i < static_cast<uint32_t>(my_sorted.size()); ) {
                        const uint64_t row = my_sorted[i].row;
                        uint32_t j = i + 1;
                        while (j < static_cast<uint32_t>(my_sorted.size()) && my_sorted[j].row == row) ++j;
                        my_uniq.push_back(UniqRun{row, i, j});
                        i = j;
                    }

                    auto emit_uniq = [&](uint32_t u_idx, const uint8_t* src_w, const uint8_t* src_s) {
                        const auto& ur = my_uniq[u_idx];
                        const uint64_t ckey = (static_cast<uint64_t>(lslot) << 48) | ur.row;
                        cache.insert(ckey, src_w, res_sc ? nullptr : src_s);
                        if (bulk_out_packed) {
                            for (uint32_t k = ur.s_lo; k < ur.s_hi; ++k) {
                                const size_t s = my_sorted[k].slot;
                                const size_t tok = s / kEngramRowsPerTok;
                                const size_t h   = s - tok * kEngramRowsPerTok;
                                uint8_t* dt = bulk_out_packed + tok * kEngramPackedTokBytes;
                                std::memcpy(dt + h * 256ULL, src_w, 256);
                                std::memcpy(dt + kEngramInDim + h * 8ULL, src_s, 8);
                            }
                        } else {
                            for (uint32_t k = ur.s_lo; k < ur.s_hi; ++k) {
                                dequant_engram_row(src_w, src_s, bulk_out_bf16 + static_cast<size_t>(my_sorted[k].slot) * 256ULL);
                            }
                        }
                    };

                    const uint32_t n_uniq = static_cast<uint32_t>(my_uniq.size());
                    if (using_uring && ring.ring_fd >= 0 && res_sc != nullptr) {
                        // Continuous Sliding-Window Pipelined io_uring: keeps NVMe queue pinned at 480..512!
                        constexpr uint32_t kQD = RawIoUring::kQueueDepth;
                        uint32_t n_free = kQD;
                        for (uint32_t i = 0; i < kQD; ++i) free_slots[i] = kQD - 1u - i;
                        uint32_t next_u = 0;
                        uint32_t in_flight = 0;
                        const uint32_t sq_mask = *ring.sq_mask;
                        const uint32_t cq_mask = *ring.cq_mask;
                        uint32_t sq_tail = *ring.sq_tail;
                        uint32_t cq_head = *ring.cq_head;

                        while (next_u < n_uniq || in_flight > 0) {
                            uint32_t to_submit = 0;
                            while (n_free > 0 && next_u < n_uniq) {
                                const uint32_t sl = free_slots[--n_free];
                                const uint64_t row0 = my_uniq[next_u].row;
                                const uint64_t w_abs0 = lf.w_off + row0 * 256ULL;
                                const uint64_t w_al = using_dio ? (w_abs0 & ~static_cast<uint64_t>(align - 1u)) : w_abs0;
                                const uint32_t w_pre = static_cast<uint32_t>(w_abs0 - w_al);
                                const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                                uint32_t u_end = next_u + 1;
                                if (using_dio) {
                                    while (u_end < n_uniq) {
                                        const uint64_t w_abs_n = lf.w_off + my_uniq[u_end].row * 256ULL;
                                        if (w_abs_n >= w_al && (w_abs_n - w_al) + 256ULL <= w_len) {
                                            ++u_end;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                slot_u0[sl]   = next_u;
                                slot_u1[sl]   = u_end;
                                slot_w_al[sl] = w_al;

                                const uint32_t sidx = sq_tail & sq_mask;
                                struct io_uring_sqe& sqe = ring.sqes[sidx];
                                std::memset(&sqe, 0, sizeof(sqe));
                                sqe.opcode    = ring.registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
                                sqe.fd        = fd;
                                sqe.off       = w_al;
                                sqe.addr      = reinterpret_cast<uint64_t>(ring.reg_buf + static_cast<size_t>(sl) * stride);
                                sqe.len       = w_len;
                                sqe.buf_index = 0;
                                sqe.user_data = sl;
                                ring.sq_array[sidx] = sidx;
                                ++sq_tail;
                                ++to_submit;
                                ++in_flight;
                                ++local_reads;
                                local_bytes += w_len;
                                next_u = u_end;
                            }
                            if (to_submit > 0) {
                                __atomic_store_n(ring.sq_tail, sq_tail, __ATOMIC_RELEASE);
                            }
                            const uint32_t min_wait = (next_u < n_uniq) ? std::min<uint32_t>(in_flight, 32u) : in_flight;
                            if (!ring.enter(to_submit, min_wait)) throw ReadFailure{};

                            uint32_t cq_tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
                            while (cq_head != cq_tail) {
                                const struct io_uring_cqe& cqe = ring.cqes[cq_head & cq_mask];
                                if (cqe.user_data >= kQD) { ring.retired = true; throw ReadFailure{}; }
                                const uint32_t sl = static_cast<uint32_t>(cqe.user_data);
                                const uint64_t w_al = slot_w_al[sl];
                                uint8_t* buf_base = ring.reg_buf + static_cast<size_t>(sl) * stride;
                                const uint64_t last = my_uniq[slot_u1[sl] - 1].row;
                                const uint32_t need = static_cast<uint32_t>(lf.w_off + (last + 1) * 256ULL - w_al);
                                if (cqe.res < static_cast<int>(need) &&
                                    !finish_read(lf.fd_buf, buf_base, w_al, need, cqe.res)) {
                                    // Drain already submitted work, never emit this range.
                                    fault.store(true);
                                    next_u = n_uniq;
                                    --in_flight;
                                    ++cq_head;
                                    continue;
                                }
                                for (uint32_t u = slot_u0[sl]; u < slot_u1[sl]; ++u) {
                                    const uint64_t row = my_uniq[u].row;
                                    const uint64_t w_abs = lf.w_off + row * 256ULL;
                                    const uint8_t* src_w = buf_base + static_cast<uint32_t>(w_abs - w_al);
                                    const uint8_t* src_s = res_sc + row * 8ULL;
                                    emit_uniq(u, src_w, src_s);
                                }
                                free_slots[n_free++] = sl;
                                --in_flight;
                                ++cq_head;
                            }
                            __atomic_store_n(ring.cq_head, cq_head, __ATOMIC_RELEASE);
                        }
                    } else if (using_uring && ring.ring_fd >= 0) {
                        uint32_t n_reqs = 0;
                        uint32_t n_rows = 0;
                        uint64_t last_w_al = UINT64_MAX, last_s_al = UINT64_MAX;
                        uint32_t last_w_buf = 0, last_w_len = 0, last_s_buf = 0, last_s_len = 0;

                        auto flush_coalesced = [&]() {
                            if (n_rows == 0) return;
                            if (!ring.submit_and_wait(reqs.data(), n_reqs, lf.fd_buf)) throw ReadFailure{};
                            for (uint32_t j = 0; j < n_rows; ++j) {
                                const uint32_t u = batch_u[j];
                                const uint8_t* src_w = ring.reg_buf + w_in_off[j];
                                const uint8_t* src_s = ring.reg_buf + s_in_off[j];
                                emit_uniq(u, src_w, src_s);
                            }
                            n_reqs = 0;
                            n_rows = 0;
                            last_w_al = UINT64_MAX;
                            last_s_al = UINT64_MAX;
                        };

                        for (uint32_t u = 0; u < n_uniq; ++u) {
                            const uint64_t row = my_uniq[u].row;
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                            const uint64_t s_abs = lf.s_off + row * 8ULL;
                            const uint64_t s_al  = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                            const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                            const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;

                            bool reuse_w = (using_dio && last_w_al != UINT64_MAX && w_abs >= last_w_al &&
                                            (w_abs - last_w_al) + 256ULL <= last_w_len);
                            bool reuse_s = (using_dio && last_s_al != UINT64_MAX && s_abs >= last_s_al &&
                                            (s_abs - last_s_al) + 8ULL <= last_s_len);
                            uint32_t add_reqs = (reuse_w ? 0u : 1u) + (reuse_s ? 0u : 1u);
                            if (n_reqs + add_reqs > RawIoUring::kQueueDepth || n_rows >= RawIoUring::kQueueDepth) {
                                flush_coalesced();
                                reuse_w = false;
                                reuse_s = false;
                            }
                            if (!reuse_w) {
                                const uint32_t buf_w = n_reqs * stride;
                                reqs[n_reqs++] = {fd, w_al, w_len, buf_w, w_pre + 256u};
                                last_w_al = w_al; last_w_buf = buf_w; last_w_len = w_len;
                                ++local_reads;
                                local_bytes += w_len;
                            }
                            if (!reuse_s) {
                                const uint32_t buf_s = n_reqs * stride;
                                reqs[n_reqs++] = {fd, s_al, s_len, buf_s, s_pre + 8u};
                                last_s_al = s_al; last_s_buf = buf_s; last_s_len = s_len;
                                ++local_reads;
                                local_bytes += s_len;
                            }
                            w_in_off[n_rows] = last_w_buf + static_cast<uint32_t>(w_abs - last_w_al);
                            s_in_off[n_rows] = last_s_buf + static_cast<uint32_t>(s_abs - last_s_al);
                            // A reused aligned read may now serve a later row too.
                            reqs[last_w_buf / stride].need = w_in_off[n_rows] - last_w_buf + 256u;
                            reqs[last_s_buf / stride].need = s_in_off[n_rows] - last_s_buf + 8u;
                            batch_u[n_rows] = u;
                            ++n_rows;
                        }
                        flush_coalesced();
                    } else {
                        uint8_t* fbuf = workers[wid].fallback_buf;
                        for (uint32_t u = 0; u < n_uniq; ++u) {
                            const uint64_t row = my_uniq[u].row;
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                            if (!finish_read(lf.fd_buf, fbuf, w_al, w_pre + 256u,
                                    ::pread(fd, fbuf, w_len, static_cast<off_t>(w_al)))) throw ReadFailure{};
                            ++local_reads;
                            local_bytes += w_len;
                            const uint8_t* src_s = res_sc ? (res_sc + row * 8ULL) : nullptr;
                            if (!res_sc) {
                                const uint64_t s_abs = lf.s_off + row * 8ULL;
                                const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                                const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                                const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;
                                if (!finish_read(lf.fd_buf, fbuf + stride, s_al, s_pre + 8u,
                                    ::pread(fd, fbuf + stride, s_len, static_cast<off_t>(s_al)))) throw ReadFailure{};
                                src_s = fbuf + stride + s_pre;
                                ++local_reads;
                                local_bytes += s_len;
                            }
                            emit_uniq(u, fbuf + w_pre, src_s);
                        }
                    }
                }
            } else {
                const auto& uniq = *cur_uniq;
                auto& out_w = *cur_out_uniq_fp8;
                auto& out_s = *cur_out_uniq_sc;
                const size_t total = uniq.size();
                const size_t chunk = (total + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total, wid * chunk);
                const size_t i1 = std::min(total, i0 + chunk);

                for (size_t idx = i0; idx < i1; idx += max_batch_rows) {
                    const uint32_t bcnt = static_cast<uint32_t>(std::min<size_t>(max_batch_rows, i1 - idx));
                    if (using_uring && ring.ring_fd >= 0) {
                        uint32_t n_reqs = 0;
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            const uint64_t row = static_cast<uint64_t>(uniq[idx + j]);
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                            const uint32_t buf_w = n_reqs * stride;
                            reqs[n_reqs++] = {fd, w_al, w_len, buf_w, w_pre + 256u};
                            w_in_off[j] = buf_w + w_pre;
                            local_reads += 1;
                            local_bytes += w_len;

                            if (!res_sc) {
                                const uint64_t s_abs = lf.s_off + row * 8ULL;
                                const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                                const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                                const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;
                                const uint32_t buf_s = n_reqs * stride;
                                reqs[n_reqs++] = {fd, s_al, s_len, buf_s, s_pre + 8u};
                                s_in_off[j] = buf_s + s_pre;
                                local_reads += 1;
                                local_bytes += s_len;
                            }
                        }
                        if (!ring.submit_and_wait(reqs.data(), n_reqs, lf.fd_buf)) throw ReadFailure{};
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            const uint64_t row = static_cast<uint64_t>(uniq[idx + j]);
                            std::memcpy(out_w.data() + (idx + j) * 256ULL, ring.reg_buf + w_in_off[j], 256);
                            const uint8_t* sc_p = res_sc ? (res_sc + row * 8ULL) : (ring.reg_buf + s_in_off[j]);
                            std::memcpy(out_s.data() + (idx + j) * 8ULL, sc_p, 8);
                        }
                    } else {
                        uint8_t* fbuf = workers[wid].fallback_buf;
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            const uint64_t row = static_cast<uint64_t>(uniq[idx + j]);
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                            if (!finish_read(lf.fd_buf, fbuf, w_al, w_pre + 256u,
                                    ::pread(fd, fbuf, w_len, static_cast<off_t>(w_al)))) throw ReadFailure{};
                            std::memcpy(out_w.data() + (idx + j) * 256ULL, fbuf + w_pre, 256);
                            local_reads += 1;
                            local_bytes += w_len;
                            if (res_sc) {
                                std::memcpy(out_s.data() + (idx + j) * 8ULL, res_sc + row * 8ULL, 8);
                            } else {
                                const uint64_t s_abs = lf.s_off + row * 8ULL;
                                const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                                const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                                const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;
                                if (!finish_read(lf.fd_buf, fbuf + stride, s_al, s_pre + 8u,
                                    ::pread(fd, fbuf + stride, s_len, static_cast<off_t>(s_al)))) throw ReadFailure{};
                                std::memcpy(out_s.data() + (idx + j) * 8ULL, fbuf + stride + s_pre, 8);
                                local_reads += 1;
                                local_bytes += s_len;
                            }
                        }
                    }
                }
            }

            } catch (const ReadFailure&) {
                fault.store(true);
            }
            stat_ssd_reads.fetch_add(local_reads, std::memory_order_relaxed);
            stat_ssd_bytes.fetch_add(local_bytes, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(work_mu);
                if (--active_workers == 0) done_cv.notify_one();
            }
        }
    }

    bool fetch_core(int layer_slot, const int64_t* row_ids, int n_tokens,
                    uint8_t* out_packed, uint16_t* out_bf16) {
        if (layer_slot < 0 || layer_slot > 1 || n_tokens <= 0) return true;
        if (!fault.load() && fetch_rows(layer_slot, row_ids, n_tokens, out_packed, out_bf16) && !fault.load()) return true;
        // Latch every failed fetch, including a prefetch consumed later.
        // Never send stale bytes to a device or publish the resulting batch.
        fault.store(true);
        if (out_packed) std::memset(out_packed, 0, n_tokens * kEngramPackedTokBytes);
        if (out_bf16) std::memset(out_bf16, 0, static_cast<size_t>(n_tokens) * kEngramInDim * 2);
        return false;
    }

    bool fetch_rows(int layer_slot, const int64_t* row_ids, int n_tokens,
                    uint8_t* out_packed, uint16_t* out_bf16) {
        const size_t total_slots = static_cast<size_t>(n_tokens) * kEngramRowsPerTok;
        stat_lookups.fetch_add(total_slots, std::memory_order_relaxed);
        const uint64_t max_rows = files[layer_slot].num_rows;
        const uint8_t* res_sc = files[layer_slot].scale_ram;

        // Wave 5A-4: Parallel 16-Bucket LBA Partition -> Parallel Sort/Dedup -> Continuous Sliding-Window io_uring!
        // Eliminates single-threaded dedup, single-threaded sort, 50 MB temp buffer, & stop-and-go QD drains!
        if (n_tokens >= 64) {
            static const bool prof_eng = (std::getenv("DS41J_PROFILE_CE_DETAIL") != nullptr && std::atoi(std::getenv("DS41J_PROFILE_CE_DETAIL")) != 0);
            const auto t0 = prof_eng ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint64_t r0 = prof_eng ? stat_ssd_reads.load(std::memory_order_relaxed) : 0ULL;
            const uint64_t h0 = prof_eng ? stat_hits.load(std::memory_order_relaxed) : 0ULL;
            std::lock_guard<std::mutex> blk(bulk_mu);
            if (fault.load()) return false;
            bulk_row_ids     = row_ids;
            bulk_total_slots = total_slots;
            bulk_out_packed  = out_packed;
            bulk_out_bf16    = out_bf16;
            run_workers(WorkMode::BulkLookup, layer_slot);
            const auto t1 = prof_eng ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            run_workers(WorkMode::BulkRead, layer_slot);
            if (prof_eng) {
                const auto t2 = std::chrono::steady_clock::now();
                size_t uniq_tot = 0;
                for (const auto& w : workers) uniq_tot += w.my_uniq.size();
                const uint64_t dr = stat_ssd_reads.load(std::memory_order_relaxed) - r0;
                const uint64_t dh = stat_hits.load(std::memory_order_relaxed) - h0;
                const double lu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double rd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                std::fprintf(stderr,
                    "[PROF-ENG L=%d M=%d] slots=%zu hits=%llu uniq=%zu ssd_reads=%llu | lookup=%.1fms read=%.1fms (%.0f kIOPS)\n",
                    layer_slot, n_tokens, total_slots, (unsigned long long)dh, uniq_tot, (unsigned long long)dr,
                    lu_ms, rd_ms, (rd_ms > 0.0) ? (dr / rd_ms) : 0.0);
            }
            return true;
        }

        // Small batch (M < 64 decode/verify): flat 4-way FP8 lookup + dedup SSD misses
        std::vector<int64_t> miss_uniq;
        miss_uniq.reserve(total_slots);
        std::unordered_map<int64_t, uint32_t> miss_map;
        miss_map.reserve(total_slots);
        std::vector<int32_t> slot_to_miss(total_slots, -1);

        uint8_t tmp_w[256], tmp_s[8];
        uint64_t hits = 0;
        for (size_t i = 0; i < total_slots; ++i) {
            const int64_t r = row_ids[i];
            const size_t tok = i / kEngramRowsPerTok;
            const size_t h   = i - tok * kEngramRowsPerTok;
            if (r < 0 || static_cast<uint64_t>(r) >= max_rows) {
                if (out_packed) {
                    uint8_t* dt = out_packed + tok * kEngramPackedTokBytes;
                    std::memset(dt + h * 256ULL, 0, 256);
                    std::memset(dt + kEngramInDim + h * 8ULL, 127, 8);
                } else {
                    std::memset(out_bf16 + i * 256ULL, 0, 256 * sizeof(uint16_t));
                }
                continue;
            }
            const uint64_t ckey = (static_cast<uint64_t>(layer_slot) << 48) | static_cast<uint64_t>(r);
            uint8_t* dst_w = out_packed ? (out_packed + tok * kEngramPackedTokBytes + h * 256ULL) : tmp_w;
            uint8_t* dst_s = out_packed ? (out_packed + tok * kEngramPackedTokBytes + kEngramInDim + h * 8ULL) : tmp_s;
            if (cache.lookup(ckey, dst_w, res_sc ? nullptr : dst_s)) {
                if (res_sc) std::memcpy(dst_s, res_sc + static_cast<uint64_t>(r) * 8ULL, 8);
                if (!out_packed) dequant_engram_row(dst_w, dst_s, out_bf16 + i * 256ULL);
                ++hits;
                continue;
            }
            auto it = miss_map.find(r);
            if (it == miss_map.end()) {
                uint32_t midx = static_cast<uint32_t>(miss_uniq.size());
                miss_uniq.push_back(r);
                miss_map[r] = midx;
                slot_to_miss[i] = static_cast<int32_t>(midx);
            } else {
                slot_to_miss[i] = static_cast<int32_t>(it->second);
            }
        }
        stat_hits.fetch_add(hits, std::memory_order_relaxed);
        if (miss_uniq.empty()) return true;

        std::vector<uint8_t> miss_fp8(miss_uniq.size() * 256ULL);
        std::vector<uint8_t> miss_sc(miss_uniq.size() * 8ULL);
        if (!quick_read(layer_slot, miss_uniq, miss_fp8.data(), miss_sc.data())) {
            std::lock_guard<std::mutex> blk(bulk_mu);
            if (fault.load()) return false;
            cur_uniq = &miss_uniq;
            cur_out_uniq_fp8 = &miss_fp8;
            cur_out_uniq_sc  = &miss_sc;
            run_workers(WorkMode::SmallUniq, layer_slot);
            if (fault.load()) return false;
        }

        for (size_t m = 0; m < miss_uniq.size(); ++m) {
            const uint64_t ckey = (static_cast<uint64_t>(layer_slot) << 48) | static_cast<uint64_t>(miss_uniq[m]);
            cache.insert(ckey, miss_fp8.data() + m * 256ULL, res_sc ? nullptr : (miss_sc.data() + m * 8ULL));
        }
        for (size_t i = 0; i < total_slots; ++i) {
            const int32_t mi = slot_to_miss[i];
            if (mi < 0) continue;
            const uint8_t* sw = miss_fp8.data() + static_cast<size_t>(mi) * 256ULL;
            const uint8_t* ss = miss_sc.data()  + static_cast<size_t>(mi) * 8ULL;
            if (out_packed) {
                const size_t tok = i / kEngramRowsPerTok;
                const size_t h   = i - tok * kEngramRowsPerTok;
                uint8_t* dt = out_packed + tok * kEngramPackedTokBytes;
                std::memcpy(dt + h * 256ULL, sw, 256);
                std::memcpy(dt + kEngramInDim + h * 8ULL, ss, 8);
            } else {
                dequant_engram_row(sw, ss, out_bf16 + i * 256ULL);
            }
        }
        return true;
    }
};

EngramStore::~EngramStore() { destroy(); }

bool EngramStore::read_failed() const noexcept { return impl_ && impl_->fault.load(); }

bool EngramStore::init(const EngramHashMeta& meta, const EngramConfig& cfg, std::string* err) {
    destroy();
    if (!meta.valid || cfg.engram_dir.empty()) {
        if (err) *err = "Engram meta or directory missing";
        return false;
    }

    auto* impl = new Impl();
    impl->meta = meta;
    impl->cfg = cfg;
    for (int l = 0; l < 2; ++l) {
        for (int slot = 0; slot < 24; ++slot) {
            const uint64_t p = static_cast<uint64_t>(meta.primes[l][slot]);
            impl->prime_u64[l][slot] = p;
            impl->prime_rcp[l][slot] = (p > 1ULL) ? static_cast<uint64_t>((static_cast<unsigned __int128>(~0ULL) + 1u) / p) : 0ULL;
        }
    }

    const char* fnames[2] = {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"};
    const char* wnames[2] = {"layers.1.engram.embed.weight", "layers.14.engram.embed.weight"};
    const char* snames[2] = {"layers.1.engram.embed.scale",  "layers.14.engram.embed.scale"};

    for (int l = 0; l < 2; ++l) {
        std::string p = cfg.engram_dir + "/" + fnames[l];
        if (::access(p.c_str(), R_OK) != 0) {
            std::string p2 = cfg.engram_dir + "/engram/" + fnames[l];
            if (::access(p2.c_str(), R_OK) == 0) p = p2;
        }
        uint64_t s_rows = 0;
        if (!parse_safetensors_offset(p, wnames[l], impl->files[l].w_off, impl->files[l].w_nbytes, impl->files[l].num_rows) ||
            !parse_safetensors_offset(p, snames[l], impl->files[l].s_off, impl->files[l].s_nbytes, s_rows)) {
            if (err) *err = "Failed to locate/parse Engram shard " + p;
            impl_ = impl;
            destroy();
            return false;
        }
        impl->files[l].path = p;
        impl->files[l].fd_buf = ::open(p.c_str(), O_RDONLY);
        impl->files[l].fd_dio = cfg.use_o_direct ? ::open(p.c_str(), O_RDONLY | O_DIRECT) : -1;
        const auto& lf = impl->files[l];
        struct stat st{}, direct{};
        if (lf.fd_buf < 0 || ::fstat(lf.fd_buf, &st) || st.st_size < 0 ||
            (lf.fd_dio >= 0 && (::fstat(lf.fd_dio, &direct) ||
             direct.st_dev != st.st_dev || direct.st_ino != st.st_ino)) ||
            !lf.num_rows || lf.num_rows != s_rows ||
            lf.num_rows > INT64_MAX / 256 || lf.w_nbytes != lf.num_rows * 256 ||
            lf.s_nbytes != lf.num_rows * 8 || lf.w_off + lf.w_nbytes > uint64_t(st.st_size) ||
            lf.s_off + lf.s_nbytes > uint64_t(st.st_size)) {
            if (err) *err = "Missing, changed or truncated Engram weights or scales in " + p;
            impl_ = impl;
            destroy();
            return false;
        }
    }

    impl->using_dio = (impl->files[0].fd_dio >= 0 && impl->files[1].fd_dio >= 0);
    impl->dio_align = impl->using_dio ? probe_dio_align(impl->files[0].fd_dio) : 4096u;
    const bool aligned_ws =
        ((impl->files[0].w_off & 255ULL) == 0) && ((impl->files[1].w_off & 255ULL) == 0) &&
        ((impl->files[0].s_off & 7ULL)   == 0) && ((impl->files[1].s_off & 7ULL)   == 0);
    impl->slot_stride = aligned_ws ? std::max(impl->dio_align, 512u) : std::max(impl->dio_align * 2u, 1024u);

    // Wave 5A-1 + Spark UMA: Auto-size resident UE8M0 scales (~2.86 GiB/layer, ~5.72 GiB total)
    // and demand-paged flat 4-way FP8 cache from MemAvailable:
    //   - Both L1 + L14 scales resident when MemAvailable >= total_scale_bytes + 4 GiB (RTX PRO + 1x Spark)
    //   - Layer-1 scale resident when MemAvailable >= s0_bytes + 3 GiB (2x Spark UMA!)
    const size_t mem_avail = query_mem_available_bytes();
    const size_t s0_bytes = static_cast<size_t>(impl->files[0].s_nbytes);
    const size_t total_scale_bytes = static_cast<size_t>(impl->files[0].s_nbytes + impl->files[1].s_nbytes);
    int res_sc_mode = cfg.resident_scales;
    if (const char* env_rs = std::getenv("DS41J_ENGRAM_RESIDENT_SCALES")) {
        res_sc_mode = (std::atoi(env_rs) != 0) ? 1 : 0;
    }
    int n_res_layers = 0;
    if (res_sc_mode == 1) {
        n_res_layers = 2;
    } else if (res_sc_mode < 0) {
        if (total_scale_bytes > 0 && mem_avail >= total_scale_bytes + (11ULL << 30)) {
            n_res_layers = 2;
        } else if (s0_bytes > 0 && mem_avail >= s0_bytes + (8ULL << 30)) {
            n_res_layers = 1;
        }
    }

    size_t used_scale_bytes = 0;
    if (n_res_layers > 0 && total_scale_bytes > 0) {
        for (int l = 0; l < n_res_layers; ++l) {
            const size_t nb = static_cast<size_t>(impl->files[l].s_nbytes);
            void* sp = ::mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (sp == MAP_FAILED) { n_res_layers = l; break; }   // the other layer's scales stay on disk
#ifdef MADV_HUGEPAGE
            ::madvise(sp, nb, MADV_HUGEPAGE);
#endif
            impl->files[l].scale_ram = static_cast<uint8_t*>(sp);
            impl->files[l].scale_ram_bytes = nb;
        }
        if (n_res_layers > 0) {
            // Parallel 8-thread sequential read of resident scale table(s)
            std::atomic<bool> io_fail{false};
            for (int l = 0; l < n_res_layers && !io_fail.load(); ++l) {
                const int fd = impl->files[l].fd_buf;
                const uint64_t base_off = impl->files[l].s_off;
                const size_t nb = impl->files[l].scale_ram_bytes;
                uint8_t* dst = impl->files[l].scale_ram;
                constexpr int kScThreads = 8;
                constexpr size_t kChunk = 8ULL << 20;
                std::atomic<size_t> cursor{0};
                std::vector<std::thread> ths;
                ths.reserve(kScThreads);
                for (int t = 0; t < kScThreads; ++t) {
                    ths.emplace_back([&]() {
                        while (!io_fail.load(std::memory_order_relaxed)) {
                            const size_t off = cursor.fetch_add(kChunk, std::memory_order_relaxed);
                            if (off >= nb) break;
                            const size_t len = std::min(kChunk, nb - off);
                            size_t got = 0;
                            while (got < len) {
                                ssize_t r = ::pread(fd, dst + off + got, len - got,
                                                    static_cast<off_t>(base_off + off + got));
                                if (r <= 0) { io_fail.store(true); break; }
                                got += static_cast<size_t>(r);
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
#ifdef POSIX_FADV_DONTNEED
                ::posix_fadvise(fd, static_cast<off_t>(base_off), static_cast<off_t>(nb), POSIX_FADV_DONTNEED);
#endif
            }
            if (!io_fail.load()) {
                impl->scales_resident = (n_res_layers > 0);
                for (int l = 0; l < n_res_layers; ++l) used_scale_bytes += impl->files[l].scale_ram_bytes;
            } else {
                for (int l = 0; l < 2; ++l) {
                    if (impl->files[l].scale_ram) {
                        ::munmap(impl->files[l].scale_ram, impl->files[l].scale_ram_bytes);
                        impl->files[l].scale_ram = nullptr;
                        impl->files[l].scale_ram_bytes = 0;
                    }
                }
            }
        }
    }

    size_t cache_bytes = cfg.ram_cache_bytes;
    if (const char* env_cm = std::getenv("DS41J_ENGRAM_CACHE_MIB")) {
        long mib = std::atol(env_cm);
        if (mib >= 0) cache_bytes = static_cast<size_t>(mib) << 20;
    } else if (cache_bytes == 0) {
        const size_t avail_after = (mem_avail > used_scale_bytes) ? (mem_avail - used_scale_bytes) : 0ULL;
        if (avail_after >= (40ULL << 30)) {
            cache_bytes = 8ULL << 30;       // 8 GiB pre-faulted flat 4-way FP8 (~31M rows, 0ms cold faults!)
        } else if (avail_after >= (24ULL << 30)) {
            cache_bytes = 4ULL << 30;
        } else if (avail_after >= (14ULL << 30)) {
            cache_bytes = 2ULL << 30;       // 2 GiB safe default for 1x DGX Spark UMA
        } else {
            cache_bytes = 1ULL << 30;       // 1 GiB tight-UMA safe fallback (leaves 6+ GiB free on 2x Spark!)
        }
    }
    impl->cache_budget_bytes = cache_bytes;
    const bool all_scales_res = (impl->files[0].scale_ram != nullptr && impl->files[1].scale_ram != nullptr);
    if (!impl->cache.init(cache_bytes, /*store_scale=*/!all_scales_res)) {
        impl->cache.init(1ULL << 30, !all_scales_res);
        impl->cache_budget_bytes = 1ULL << 30;
    }

    // Initialize parallel io_uring workers (up to 16, clamped to available CPU cores)
    const int hw_cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int nw = std::max(1, std::min({16, hw_cores, cfg.num_workers}));
    const size_t ring_buf_sz = static_cast<size_t>(RawIoUring::kQueueDepth) * impl->slot_stride;
    impl->workers.resize(nw);
    int uring_ok = 0;
    for (int w = 0; w < nw; ++w) {
        impl->workers[w].miss_buckets.resize(nw);
        if (impl->workers[w].ring.init(ring_buf_sz)) {
            ++uring_ok;
        } else {
            // PR #57 + PR #61 (credit @Blackwellboy): keep healthy worker rings; allocate OOM-checked pread buffer only for workers without a ring.
            if (impl->uring_errno == 0) impl->uring_errno = errno;
            impl->workers[w].fallback_sz = impl->slot_stride * 2u;
            void* buffer = nullptr;
            if (::posix_memalign(&buffer, 4096, impl->workers[w].fallback_sz) != 0) {
                if (err) *err = "Not enough memory for Engram read buffers";
                impl_ = impl;
                destroy();
                return false;
            }
            impl->workers[w].fallback_buf = static_cast<uint8_t*>(buffer);
        }
    }
    impl->using_uring = (uring_ok > 0);
    impl->uring_workers = uring_ok;
    for (int w = 0; w < nw; ++w) {
        impl->workers[w].th = std::thread([impl, w]() { impl->worker_loop(w); });
    }
    if (Impl::quick_on()) {
        for (int l = 0; l < 2; ++l) {
            (void)impl->quick[l].init(2 * Impl::kQuickRows * static_cast<size_t>(impl->slot_stride));
            impl->standing[l].th = std::thread([impl, l]() { impl->standing_loop(l); });
        }
    }

    // Background 25 ms APST NVMe keepalive thread
    if (cfg.apst_keepalive_ms > 0 && impl->using_dio) {
        impl->apst_th = std::thread([impl]() {
            void* kbuf = nullptr;
            if (::posix_memalign(&kbuf, 4096, 4096) != 0) return;
            const uint32_t len = impl->dio_align;
            while (!impl->apst_stop.load(std::memory_order_relaxed)) {
                const ssize_t kr = ::pread(impl->files[0].fd_dio, kbuf, len, 0);
                (void)kr;
                for (int i = 0; i < impl->cfg.apst_keepalive_ms && !impl->apst_stop.load(std::memory_order_relaxed); i += 5) {
                    ::usleep(5000);
                }
            }
            std::free(kbuf);
        });
    }

    impl_ = impl;
    available_ = true;
    return true;
}

void EngramStore::destroy() {
    if (!impl_) return;
    for (int l = 0; l < 2; ++l) wait_prefetch(l);
    for (auto& w : impl_->standing) {
        { std::lock_guard<std::mutex> lk(w.mu); w.stop.store(true, std::memory_order_release); }
        w.cv.notify_one();
        if (w.th.joinable()) w.th.join();
    }
    for (auto& q : impl_->quick) q.destroy();
    impl_->apst_stop.store(true, std::memory_order_relaxed);
    if (impl_->apst_th.joinable()) impl_->apst_th.join();
    {
        std::lock_guard<std::mutex> lk(impl_->work_mu);
        impl_->stop_flag = true;
        impl_->work_cv.notify_all();
    }
    for (auto& w : impl_->workers) {
        if (w.th.joinable()) w.th.join();
        w.ring.destroy();
        if (w.fallback_buf) { std::free(w.fallback_buf); w.fallback_buf = nullptr; }
    }
    impl_->cache.destroy();
    for (int l = 0; l < 2; ++l) {
        if (impl_->files[l].scale_ram) {
            ::munmap(impl_->files[l].scale_ram, impl_->files[l].scale_ram_bytes);
            impl_->files[l].scale_ram = nullptr;
            impl_->files[l].scale_ram_bytes = 0;
        }
        if (impl_->files[l].fd_dio >= 0) ::close(impl_->files[l].fd_dio);
        if (impl_->files[l].fd_buf >= 0) ::close(impl_->files[l].fd_buf);
    }
    delete impl_;
    impl_ = nullptr;
    available_ = false;
}

EngramStats EngramStore::stats() const noexcept {
    EngramStats s{};
    if (!impl_) return s;
    s.total_row_lookups = impl_->stat_lookups.load(std::memory_order_relaxed);
    s.cache_hits        = impl_->stat_hits.load(std::memory_order_relaxed);
    s.ssd_reads         = impl_->stat_ssd_reads.load(std::memory_order_relaxed);
    s.ssd_bytes_read    = impl_->stat_ssd_bytes.load(std::memory_order_relaxed);
    s.dio_align_bytes   = impl_->dio_align;
    s.io_uring_active   = impl_->using_uring;
    s.workers           = static_cast<int>(impl_->workers.size());
    s.io_uring_workers  = impl_->uring_workers;
    s.io_uring_errno    = impl_->uring_errno;
    s.resident_scales   = impl_->scales_resident;
    s.cache_budget_mib  = impl_->cache_budget_bytes >> 20;
    return s;
}

void EngramStore::hash_span(
    const int32_t* prev3_raw,
    const int32_t* tokens,
    int n_tokens,
    int64_t* out_rows_l1,
    int64_t* out_rows_l14,
    int sibling_local_start
) const {
    if (!impl_ || n_tokens <= 0) return;
    const auto& m = impl_->meta;
    const int vsize = static_cast<int>(m.token_map.size());
    // DeepSeek's engram.py: an n-gram never reaches across an image. Each one stops at the first image token, itself included,
    // and is padded from there.
    constexpr int64_t kStop = -1;
    auto map_tok = [&](int32_t t) -> int64_t {
        if (t == kImageTokenId) return kStop;
        if (t < 0 || t >= vsize) return m.pad_id;
        return static_cast<int64_t>(m.token_map[static_cast<size_t>(t)]);
    };

    int64_t prev[3] = {m.pad_id, m.pad_id, m.pad_id};
    if (prev3_raw) {
        prev[0] = map_tok(prev3_raw[0]);
        prev[1] = map_tok(prev3_raw[1]);
        prev[2] = map_tok(prev3_raw[2]);
    }
    std::vector<int64_t> comp(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) comp[i] = map_tok(tokens[i]);

    auto get_hist = [&](int idx) -> int64_t {
        if (idx >= 0) return comp[static_cast<size_t>(idx)];
        int pi = 3 + idx;
        return (pi >= 0 && pi < 3) ? prev[pi] : m.pad_id;
    };

    int64_t* outs[2] = {out_rows_l1, out_rows_l14};
    auto hash_range = [&](int p0, int p1) {
        for (int pos = p0; pos < p1; ++pos) {
            const int base = (sibling_local_start >= 0 && pos >= sibling_local_start) ? sibling_local_start : pos;
            const int64_t t0 = comp[pos];
            const int64_t t1 = get_hist(base - 1);
            const int64_t t2 = get_hist(base - 2);
            const int64_t t3 = get_hist(base - 3);
            int64_t tks[4] = {t0, t1, t2, t3};
            for (int j = 0; j < 4; ++j) {
                if (tks[j] == kStop) {
                    std::fill(tks + j, tks + 4, static_cast<int64_t>(m.pad_id));
                    break;
                }
            }

            for (int l = 0; l < 2; ++l) {
                if (!outs[l]) continue;
                int64_t* dst = outs[l] + static_cast<size_t>(pos) * 24ULL;
                int64_t rolling = tks[0] * m.multipliers[l][0];
                for (int ngr = 1; ngr < 4; ++ngr) {
                    rolling ^= (tks[ngr] * m.multipliers[l][ngr]);
                    for (int h = 0; h < 8; ++h) {
                        const int slot = (ngr - 1) * 8 + h;
                        const uint64_t p = impl_->prime_u64[l][slot];
                        const int64_t rem = (p > 1ULL)
                            ? Impl::exact_mod_barrett(rolling, p, impl_->prime_rcp[l][slot])
                            : 0LL;
                        dst[slot] = rem + m.offsets[l][slot];
                    }
                }
            }
        }
    };
    const int n_th = (n_tokens >= 2048) ? std::min<int>(16, std::max<int>(1, static_cast<int>(impl_->workers.size()))) : 1;
    if (n_th <= 1) {
        hash_range(0, n_tokens);
    } else {
        std::vector<std::thread> hths;
        hths.reserve(static_cast<size_t>(n_th - 1));
        const int chunk = (n_tokens + n_th - 1) / n_th;
        for (int t = 1; t < n_th; ++t) {
            const int a = std::min(n_tokens, t * chunk);
            const int b = std::min(n_tokens, a + chunk);
            if (a < b) hths.emplace_back([&, a, b]() { hash_range(a, b); });
        }
        hash_range(0, std::min(n_tokens, chunk));
        for (auto& th : hths) th.join();
    }
}

bool EngramStore::fetch_bf16(int layer_slot, const int64_t* row_ids, int n_tokens, uint16_t* out_bf16) {
    if (!impl_) return false;
    return impl_->fetch_core(layer_slot, row_ids, n_tokens, nullptr, out_bf16);
}

bool EngramStore::fetch_packed_fp8(int layer_slot, const int64_t* row_ids, int n_tokens, uint8_t* out_packed) {
    if (!impl_) return false;
    return impl_->fetch_core(layer_slot, row_ids, n_tokens, out_packed, nullptr);
}

void EngramStore::begin_prefetch(int layer_slot, const int64_t* row_ids, int n_tokens, uint16_t* out_bf16) {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return;
    wait_prefetch(layer_slot);
    std::vector<int64_t> ids_copy(row_ids, row_ids + static_cast<size_t>(n_tokens) * kEngramRowsPerTok);
    impl_->pf_active[layer_slot] = true;
    impl_->pf_done[layer_slot].store(false, std::memory_order_release);
    impl_->pf_thread[layer_slot] = std::thread([this, layer_slot, ids = std::move(ids_copy), n_tokens, out_bf16]() {
        impl_->pf_ok[layer_slot] = impl_->fetch_core(layer_slot, ids.data(), n_tokens, nullptr, out_bf16);
        impl_->pf_done[layer_slot].store(true, std::memory_order_release);
    });
}

void EngramStore::begin_prefetch_packed_fp8(int layer_slot, const int64_t* row_ids, int n_tokens, uint8_t* out_packed) {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return;
    wait_prefetch(layer_slot);
    if (n_tokens <= 0) return;
    if (Impl::quick_on() && impl_->standing[layer_slot].th.joinable()) {
        auto& w = impl_->standing[layer_slot];
        w.ids.assign(row_ids, row_ids + static_cast<size_t>(n_tokens) * kEngramRowsPerTok);
        w.n_tokens = n_tokens;
        w.out = out_packed;
        impl_->pf_active[layer_slot] = true;
        impl_->pf_done[layer_slot].store(false, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(w.mu); w.posted.fetch_add(1, std::memory_order_release); }
        w.cv.notify_one();
        return;
    }
    std::vector<int64_t> ids_copy(row_ids, row_ids + static_cast<size_t>(n_tokens) * kEngramRowsPerTok);
    impl_->pf_active[layer_slot] = true;
    impl_->pf_done[layer_slot].store(false, std::memory_order_release);
    impl_->pf_thread[layer_slot] = std::thread([this, layer_slot, ids = std::move(ids_copy), n_tokens, out_packed]() {
        impl_->pf_ok[layer_slot] = impl_->fetch_core(layer_slot, ids.data(), n_tokens, out_packed, nullptr);
        impl_->pf_done[layer_slot].store(true, std::memory_order_release);
    });
}

bool EngramStore::is_prefetch_done(int layer_slot) const noexcept {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return true;
    return !impl_->pf_active[layer_slot] || impl_->pf_done[layer_slot].load(std::memory_order_acquire);
}

bool EngramStore::wait_prefetch(int layer_slot) {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return true;
    if (impl_->pf_active[layer_slot]) {
        if (impl_->pf_thread[layer_slot].joinable()) {
            impl_->pf_thread[layer_slot].join();
        } else if (!impl_->pf_done[layer_slot].load(std::memory_order_acquire)) {
            const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(1500);
            unsigned k = 0;
            while (!impl_->pf_done[layer_slot].load(std::memory_order_acquire)) {
                Impl::cpu_relax();
                if ((++k & 255u) == 0u && std::chrono::steady_clock::now() > spin_until) {
                    auto& w = impl_->standing[layer_slot];
                    std::unique_lock<std::mutex> lk(w.done_mu);
                    w.done_cv.wait(lk, [&] { return impl_->pf_done[layer_slot].load(std::memory_order_acquire); });
                    break;
                }
            }
        }
        impl_->pf_active[layer_slot] = false;
        impl_->pf_done[layer_slot].store(true, std::memory_order_release);
    }
    return impl_->pf_ok[layer_slot];
}

} // namespace ds41j::engram
