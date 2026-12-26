// ============================================================================
// hy41_engram.cpp — Zero-Dependency Linux io_uring O_DIRECT Engram Provider
//
// Features:
//  - Exact Hy4.1 PCG64 n-gram hashing (bigram + trigram, 16 heads, 96 BF16/head)
//  - Raw Linux kernel io_uring syscalls (__NR_io_uring_setup/enter/register)
//    with IORING_OP_READ_FIXED & STATX_DIOALIGN (512B on DGX Spark Samsung NVMe!)
//  - Automatic distributed SSD ownership:
//      * TP=1: rank 0 owns all 4 tables [L1, L11, L21, L31]
//      * TP=2: rank 0 owns [L1, L21], rank 1 owns [L11, L31] (or replicated if present)
//      * TP=4: rank 0=L1, rank 1=L11, rank 2=L21, rank 3=L31 -> 4x NVMe IOPS!
//  - 64-way sharded concurrent LRU RAM hot cache (zero SSD hits on repeated n-grams!)
//  - 25 ms NVMe APST keepalive preventing SSD sleep latency spikes
// ============================================================================

#include "hy41_engram.h"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef IORING_ASYNC_CANCEL_ALL
#define IORING_ASYNC_CANCEL_ALL (1U << 0)
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace hy41::engram {
namespace {

inline constexpr int64_t kMultipliers[kNumEngramLayers][3] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL}, // L1  (1-based 2)
    {19457948045719LL, 44729556510419LL, 84779352922315LL}, // L11 (1-based 12)
    {72974230057307LL, 21530602121221LL, 55998057243097LL}, // L21 (1-based 22)
    {29128509562787LL, 16745155128523LL, 22474588302733LL}, // L31 (1-based 32)
};

inline constexpr size_t kRowBytes = kEngramHeadDim * 2; // 96 * 2 = 192 bytes per head row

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

static inline uint32_t rem_euclid_u32(int64_t z, int64_t prime) noexcept {
    int64_t r = z % prime;
    if (r < 0) r += prime;
    return static_cast<uint32_t>(r);
}

// 64-way sharded LRU cache mapping (slot << 32 | row_idx) -> 192B BF16 row
struct LruRow {
    std::array<uint16_t, kEngramHeadDim> data;
};

struct LruShard {
    std::mutex mu;
    size_t cap_rows = 0;
    std::list<std::pair<uint64_t, LruRow>> lru;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, LruRow>>::iterator> map;

    bool get(uint64_t key, uint16_t* dst) {
        if (cap_rows == 0) return false;
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it == map.end()) return false;
        lru.splice(lru.begin(), lru, it->second);
        std::memcpy(dst, it->second->second.data.data(), kRowBytes);
        return true;
    }

    void put(uint64_t key, const uint16_t* src) {
        if (cap_rows == 0) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        if (lru.size() >= cap_rows) {
            map.erase(lru.back().first);
            lru.pop_back();
        }
        LruRow r;
        std::memcpy(r.data.data(), src, kRowBytes);
        lru.emplace_front(key, r);
        map[key] = lru.begin();
    }
};

// Raw io_uring wrapper (no liburing dependency!)
struct UringCtx {
    int fd = -1;
    uint32_t sq_entries = 0;
    uint32_t cq_entries = 0;
    void* sq_ptr = nullptr;
    size_t sq_map_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_map_sz = 0;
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

    void* reg_buf = nullptr;
    size_t reg_buf_sz = 0;
    uint32_t slot_stride = 4096;
    uint32_t max_inflight = 64;
    bool fixed_bufs = false;
    bool retired = false;
    int timeout_ms = 15000;

    bool init(uint32_t qdepth, uint32_t dio_align) {
        retired = false;
        fixed_bufs = false;
        timeout_ms = 15000;
        if (const char* env = std::getenv("HY41_ENGRAM_TIMEOUT_MS")) {
            int v = std::atoi(env);
            if (v > 0) timeout_ms = v;
        }
        struct io_uring_params p{};
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, qdepth, &p));
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            size_t mx = std::max(sq_map_sz, cq_map_sz);
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_ptr);
        auto* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        // Each read needs at most 2 * dio_align bytes (row can span a dio_align boundary!)
        slot_stride = std::max<uint32_t>(4096u, 2u * dio_align);
        max_inflight = std::min<uint32_t>(qdepth, 128u);
        reg_buf_sz = static_cast<size_t>(max_inflight) * slot_stride;
        if (::posix_memalign(&reg_buf, 4096, reg_buf_sz) != 0) {
            reg_buf = nullptr; destroy(); return false;
        }
        struct iovec iov{reg_buf, reg_buf_sz};
        fixed_bufs = (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0);
        return true;
    }

    void destroy() {
        if (retired) {
            // NEVER free reg_buf when retired: an uncancelled in-flight kernel DMA targeting
            // the registered buffer must never land on recycled heap memory!
            reg_buf = nullptr;
            reg_buf_sz = 0;
        } else if (reg_buf) {
            std::free(reg_buf);
            reg_buf = nullptr;
            reg_buf_sz = 0;
        }
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    void cancel_and_retire(uint32_t pending_ops) {
        std::fprintf(stderr,
                     "[hy41_engram] io_uring TIMEOUT after %d ms (%u ops in-flight); "
                     "submitting IORING_OP_ASYNC_CANCEL (ALL), draining up to 1000 ms, "
                     "retiring ring (reg_buf preserved) and falling back to buffered pread\n",
                     timeout_ms, pending_ops);
        retired = true;

        bool submitted_cancel = false;
        uint32_t head = *sq_head;
        uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            uint32_t mask = *sq_mask;
            uint32_t idx = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode       = IORING_OP_ASYNC_CANCEL;
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
            sqe.user_data    = UINT64_MAX;
            sq_array[idx] = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1;
            long sr = ::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0);
            submitted_cancel = (sr >= 1);
        }

        // Drain up to 1000 ms for cancel CQE and any cancelled/completed I/O CQEs
        const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            auto now = std::chrono::steady_clock::now();
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(drain_deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
        std::fprintf(stderr,
                     "[hy41_engram] io_uring cancel drain finished: drained=%u/%u saw_cancel=%d (ring retired)\n",
                     drained, pending_ops, saw_cancel ? 1 : 0);
    }

    // Batch-read `count` 192B rows from O_DIRECT `file_fd` (with fallback buffered `buf_fd`)
    bool read_batch(int file_fd, int buf_fd, uint32_t dio_align,
                    const uint32_t* row_ids, size_t count, uint16_t* dst_rows)
    {
        if (retired || fd < 0) return false;
        size_t pos = 0;
        const uint64_t amask = static_cast<uint64_t>(dio_align) - 1ULL;
        while (pos < count) {
            uint32_t batch = static_cast<uint32_t>(std::min<size_t>(max_inflight, count - pos));
            uint32_t tail = *sq_tail;
            uint32_t mask = *sq_mask;
            for (uint32_t i = 0; i < batch; ++i) {
                uint64_t byte_off = static_cast<uint64_t>(row_ids[pos + i]) * kRowBytes;
                uint64_t aoff = byte_off & ~amask;
                uint32_t delta = static_cast<uint32_t>(byte_off - aoff);
                uint32_t rlen = static_cast<uint32_t>(((delta + kRowBytes + amask) & ~amask));
                uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = fixed_bufs ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = file_fd;
                sqe.off       = aoff;
                sqe.addr      = reinterpret_cast<uint64_t>(static_cast<uint8_t*>(reg_buf) + static_cast<size_t>(i) * slot_stride);
                sqe.len       = rlen;
                sqe.buf_index = 0;
                sqe.user_data = (static_cast<uint64_t>(i) << 32) | delta;
                sq_array[idx] = idx;
                ++tail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail;

            // Submit SQEs without blocking so we can guard completion wait with ::poll(timeout_ms)
            uint32_t to_submit = batch;
            while (to_submit > 0) {
                long sr = ::syscall(__NR_io_uring_enter, fd, to_submit, 0u, 0u, nullptr, 0);
                if (sr < 0 && errno == EINTR) continue;
                if (sr < 0) {
                    std::fprintf(stderr, "[hy41_engram] io_uring_enter submit error: errno=%d (%s)\n",
                                 errno, std::strerror(errno));
                    cancel_and_retire(batch);
                    return false;
                }
                if (sr == 0) break;
                to_submit -= static_cast<uint32_t>(sr);
            }

            uint32_t completed = 0;
            while (completed < batch) {
                uint32_t chead = *cq_head;
                uint32_t ctail = *cq_tail;
                std::atomic_thread_fence(std::memory_order_acquire);

                if (chead == ctail) {
                    // CQ is empty: wait with ::poll(&pfd, 1, timeout_ms) BEFORE blocking in io_uring_enter(GETEVENTS)
                    struct pollfd pfd{};
                    pfd.fd = fd;
                    pfd.events = POLLIN;
                    int pr = 0;
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
                    while (true) {
                        auto now = std::chrono::steady_clock::now();
                        int rem_ms = static_cast<int>(
                            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                        if (rem_ms <= 0) { pr = 0; break; }
                        pr = ::poll(&pfd, 1, rem_ms);
                        if (pr < 0 && errno == EINTR) continue;
                        break;
                    }
                    if (pr == 0) {
                        cancel_and_retire(batch - completed);
                        return false;
                    }
                    if (pr < 0) {
                        std::fprintf(stderr, "[hy41_engram] io_uring poll failed: errno=%d (%s)\n",
                                     errno, std::strerror(errno));
                        cancel_and_retire(batch - completed);
                        return false;
                    }
                    chead = *cq_head;
                    ctail = *cq_tail;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (chead == ctail) {
                        long er = ::syscall(__NR_io_uring_enter, fd, 0u, 1u,
                                            IORING_ENTER_GETEVENTS, nullptr, 0);
                        if (er < 0 && errno == EINTR) continue;
                        if (er < 0) {
                            cancel_and_retire(batch - completed);
                            return false;
                        }
                        chead = *cq_head;
                        ctail = *cq_tail;
                        std::atomic_thread_fence(std::memory_order_acquire);
                    }
                }

                uint32_t cmask = *cq_mask;
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    uint32_t i = static_cast<uint32_t>(cqe.user_data >> 32);
                    uint32_t delta = static_cast<uint32_t>(cqe.user_data & 0xFFFFFFFFu);
                    if (i < batch) {
                        uint16_t* out = dst_rows + (pos + i) * kEngramHeadDim;
                        if (cqe.res >= static_cast<int32_t>(delta + kRowBytes)) {
                            const uint8_t* src = static_cast<const uint8_t*>(reg_buf) + static_cast<size_t>(i) * slot_stride + delta;
                            std::memcpy(out, src, kRowBytes);
                        } else {
                            // Safe buffered fallback for short/unaligned direct read
                            uint64_t bo = static_cast<uint64_t>(row_ids[pos + i]) * kRowBytes;
                            ssize_t got = ::pread(buf_fd, out, kRowBytes, static_cast<off_t>(bo));
                            if (got != static_cast<ssize_t>(kRowBytes)) std::memset(out, 0, kRowBytes);
                        }
                    }
                    ++chead;
                    ++completed;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
            }
            pos += batch;
        }
        return true;
    }
};

struct PrefetchJob {
    uint64_t id = 0;
    int n_tokens = 0;
    std::array<std::vector<uint16_t>, kNumEngramLayers> out;
    std::array<std::atomic<bool>, kNumEngramLayers> ready{};
};

} // namespace

struct EngramProvider::Impl {
    std::vector<int64_t> lookup;
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers> primes{};
    std::array<std::array<uint32_t, kEngramHeads>, kNumEngramLayers> offsets{};
    std::array<uint32_t, kNumEngramLayers> total_rows{};

    int dio_fd[kNumEngramLayers] = {-1, -1, -1, -1};
    int buf_fd[kNumEngramLayers] = {-1, -1, -1, -1};
    uint32_t dio_align[kNumEngramLayers] = {4096, 4096, 4096, 4096};
    uint8_t* ram_table[kNumEngramLayers] = {nullptr, nullptr, nullptr, nullptr};
    size_t   ram_bytes[kNumEngramLayers] = {0, 0, 0, 0};

    static constexpr int kLruShards = 64;
    LruShard lru[kLruShards];

    // Async prefetch thread pool
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable done_cv;
    struct WorkItem {
        std::shared_ptr<PrefetchJob> job;
        int slot;
        std::vector<uint32_t> row_ids;
        size_t begin = 0;
        size_t end   = 0;
        std::shared_ptr<std::atomic<int>> remaining;
    };
    std::deque<WorkItem> queue;
    std::vector<std::thread> workers;
    std::thread keepalive_thread;
    std::atomic<bool> stop{false};

    std::mutex jobs_mu;
    std::unordered_map<uint64_t, std::shared_ptr<PrefetchJob>> active_jobs;
    std::atomic<uint64_t> next_job_id{1};

    std::atomic<uint64_t> stat_lookups{0};
    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_ssd{0};
    std::mutex wait_mu;
    double wait_ms_total = 0.0;

    void worker_loop() {
        UringCtx ring;
        uint32_t align_max = 512;
        for (int s = 0; s < kNumEngramLayers; ++s)
            if (dio_fd[s] >= 0) align_max = std::max(align_max, dio_align[s]);
        bool has_ring = ring.init(128, align_max);

        std::vector<uint32_t> miss_rows;
        std::vector<size_t>   miss_pos;
        std::vector<uint16_t> miss_buf;

        while (true) {
            WorkItem item;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&]() { return stop.load() || !queue.empty(); });
                if (stop.load() && queue.empty()) break;
                item = std::move(queue.front());
                queue.pop_front();
            }

            const int s = item.slot;
            const size_t b0 = item.begin;
            const size_t b1 = item.end;
            auto& dst = item.job->out[s];

            miss_rows.clear();
            miss_pos.clear();
            uint64_t hits = 0;

            for (size_t i = b0; i < b1; ++i) {
                uint32_t rid = item.row_ids[i - b0];
                uint64_t key = (static_cast<uint64_t>(s) << 32) | rid;
                if (lru[(rid ^ (rid >> 7)) & (kLruShards - 1)].get(key, dst.data() + i * kEngramHeadDim)) {
                    ++hits;
                } else {
                    miss_rows.push_back(rid);
                    miss_pos.push_back(i);
                }
            }
            stat_lookups.fetch_add(b1 - b0, std::memory_order_relaxed);
            stat_hits.fetch_add(hits, std::memory_order_relaxed);

            if (!miss_rows.empty() && buf_fd[s] >= 0) {
                std::vector<uint32_t> uniq_rows;
                std::vector<size_t> compact_idx(miss_rows.size());
                std::unordered_map<uint32_t, size_t> seen;
                seen.reserve(miss_rows.size() * 2);
                for (size_t i = 0; i < miss_rows.size(); ++i) {
                    auto [it, ins] = seen.emplace(miss_rows[i], uniq_rows.size());
                    if (ins) uniq_rows.push_back(miss_rows[i]);
                    compact_idx[i] = it->second;
                }

                stat_ssd.fetch_add(uniq_rows.size(), std::memory_order_relaxed);
                miss_buf.resize(uniq_rows.size() * kEngramHeadDim);

                bool read_ok = false;
                if (has_ring && !ring.retired && dio_fd[s] >= 0) {
                    read_ok = ring.read_batch(dio_fd[s], buf_fd[s], dio_align[s],
                                              uniq_rows.data(), uniq_rows.size(), miss_buf.data());
                }
                if (!read_ok) {
                    for (size_t u = 0; u < uniq_rows.size(); ++u) {
                        uint64_t bo = static_cast<uint64_t>(uniq_rows[u]) * kRowBytes;
                        ssize_t got = ::pread(buf_fd[s], miss_buf.data() + u * kEngramHeadDim,
                                              kRowBytes, static_cast<off_t>(bo));
                        if (got != static_cast<ssize_t>(kRowBytes))
                            std::memset(miss_buf.data() + u * kEngramHeadDim, 0, kRowBytes);
                    }
                }

                for (size_t u = 0; u < uniq_rows.size(); ++u) {
                    uint32_t rid = uniq_rows[u];
                    uint64_t key = (static_cast<uint64_t>(s) << 32) | rid;
                    lru[(rid ^ (rid >> 7)) & (kLruShards - 1)].put(key, miss_buf.data() + u * kEngramHeadDim);
                }
                for (size_t i = 0; i < miss_rows.size(); ++i) {
                    std::memcpy(dst.data() + miss_pos[i] * kEngramHeadDim,
                                miss_buf.data() + compact_idx[i] * kEngramHeadDim, kRowBytes);
                }
            }

            if (item.remaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(q_mu);
                item.job->ready[s].store(true, std::memory_order_release);
                done_cv.notify_all();
            }
        }
        ring.destroy();
    }

    void keepalive_loop() {
        void* buf = nullptr;
        if (::posix_memalign(&buf, 4096, 4096) != 0) return;
        while (!stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            if (stop.load(std::memory_order_relaxed)) break;
            for (int s = 0; s < kNumEngramLayers; ++s) {
                if (dio_fd[s] >= 0) {
                    ssize_t r = ::pread(dio_fd[s], buf, dio_align[s], 0);
                    (void)r;
                    break;
                }
            }
        }
        std::free(buf);
    }
};

EngramProvider::EngramProvider() : impl_(std::make_unique<Impl>()) {}
EngramProvider::~EngramProvider() { destroy(); }

void EngramProvider::destroy() {
    if (!impl_) return;
    impl_->stop.store(true);
    impl_->q_cv.notify_all();
    for (auto& th : impl_->workers) if (th.joinable()) th.join();
    impl_->workers.clear();
    if (impl_->keepalive_thread.joinable()) impl_->keepalive_thread.join();
    for (int s = 0; s < kNumEngramLayers; ++s) {
        if (impl_->ram_table[s]) { std::free(impl_->ram_table[s]); impl_->ram_table[s] = nullptr; impl_->ram_bytes[s] = 0; }
        if (impl_->dio_fd[s] >= 0) { ::close(impl_->dio_fd[s]); impl_->dio_fd[s] = -1; }
        if (impl_->buf_fd[s] >= 0) { ::close(impl_->buf_fd[s]); impl_->buf_fd[s] = -1; }
        local_has_[s] = false;
        ram_loaded_[s] = false;
    }
    active_ = false;
}

static size_t query_mem_available_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            kb = std::strtoull(line + 13, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return kb * 1024ULL;
}

static bool load_engram_file_to_ram(const std::string& path, size_t file_sz, uint8_t*& out_buf) {
    void* mem = nullptr;
    const size_t alloc_sz = (file_sz + 4095ULL) & ~4095ULL;
    if (::posix_memalign(&mem, 4096, alloc_sz) != 0 || !mem) return false;

    const int n_threads = 8;
    const size_t kChunk = 32ULL << 20;
    std::atomic<size_t> cursor{0};
    std::atomic<bool> failed{false};

    auto reader = [&]() {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        bool direct = true;
        if (fd < 0) { fd = ::open(path.c_str(), O_RDONLY); direct = false; }
        if (fd < 0) { failed.store(true); return; }
        while (!failed.load(std::memory_order_relaxed)) {
            size_t off = cursor.fetch_add(kChunk);
            if (off >= file_sz) break;
            size_t len = std::min(kChunk, file_sz - off);
            uint8_t* dst = static_cast<uint8_t*>(mem) + off;
            if (direct && (len & 4095ULL) != 0) {
                int fd2 = ::open(path.c_str(), O_RDONLY);
                size_t got_tot = 0;
                while (fd2 >= 0 && got_tot < len) {
                    ssize_t r = ::pread(fd2, dst + got_tot, len - got_tot, static_cast<off_t>(off + got_tot));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    got_tot += static_cast<size_t>(r);
                }
                if (fd2 >= 0) ::close(fd2);
                if (got_tot != len) { failed.store(true); break; }
            } else {
                size_t got_tot = 0;
                while (got_tot < len) {
                    ssize_t r = ::pread(fd, dst + got_tot, len - got_tot, static_cast<off_t>(off + got_tot));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    got_tot += static_cast<size_t>(r);
                }
                if (got_tot != len) { failed.store(true); break; }
            }
        }
        ::close(fd);
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(reader);
    for (auto& th : pool) th.join();
    if (failed.load()) { std::free(mem); return false; }
    out_buf = static_cast<uint8_t*>(mem);
    return true;
}

bool EngramProvider::init(
    const EngramConfig& cfg,
    const std::vector<int32_t>& lookup_table,
    const std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers>& head_primes,
    std::string* err)
{
    destroy();
    impl_->stop.store(false);
    rank_ = cfg.rank;

    if (lookup_table.size() < static_cast<size_t>(kEngramPadId + 1)) {
        if (err) *err = "Invalid Engram lookup_table size";
        return false;
    }
    impl_->lookup.resize(kVocab);
    pad_compressed_ = lookup_table[kEngramPadId];
    for (int i = 0; i < kVocab; ++i) {
        impl_->lookup[i] = (i < static_cast<int>(lookup_table.size())) ? lookup_table[i] : pad_compressed_;
    }

    impl_->primes = head_primes;
    for (int s = 0; s < kNumEngramLayers; ++s) {
        uint32_t off = 0;
        for (int h = 0; h < kEngramHeads; ++h) {
            impl_->offsets[s][h] = off;
            off += static_cast<uint32_t>(head_primes[s][h]);
        }
        impl_->total_rows[s] = off;
    }

    // Configure per-shard LRU capacity
    const size_t total_lru_rows = cfg.lru_bytes / (kRowBytes + 48);
    const size_t per_shard = total_lru_rows / Impl::kLruShards;
    for (int i = 0; i < Impl::kLruShards; ++i) impl_->lru[i].cap_rows = per_shard;

    // Determine distributed SSD ownership:
    //  - If all 4 engram_L*.bin exist locally on this rank AND world_size==1, own all 4.
    //  - For TP=2: default rank 0 owns [0, 2] (L1, L21), rank 1 owns [1, 3] (L11, L31).
    //    If rank 1 doesn't have its files, fall back to rank 0 owning all 4!
    //  - For TP=4: default rank r owns slot r (L1, L11, L21, L31).
    //    If all 4 files exist on rank 0 only, rank 0 owns all 4; if all exist on every rank, owner = -1 (local!).
    int opened = 0;
    for (int s = 0; s < kNumEngramLayers; ++s) {
        std::string path = cfg.dir + "/engram_L" + std::to_string(kEngramLayerIds[s]) + ".bin";
        int bfd = ::open(path.c_str(), O_RDONLY);
        if (bfd >= 0) {
            // A half-copied table would answer every read past its end with zeros
            struct stat st{};
            const uint64_t need = static_cast<uint64_t>(impl_->total_rows[s]) * kRowBytes;
            if (::fstat(bfd, &st) != 0 || static_cast<uint64_t>(st.st_size) < need) {
                if (err) *err = path + " is incomplete: " + std::to_string(st.st_size) + " of " + std::to_string(need) + " bytes";
                ::close(bfd);
                destroy();
                return false;
            }
            int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            impl_->buf_fd[s] = bfd;
            impl_->dio_fd[s] = dfd;
            impl_->dio_align[s] = (dfd >= 0) ? probe_dio_align(dfd) : 4096u;
            local_has_[s] = true;
            ++opened;
        } else {
            local_has_[s] = false;
        }
        // Default ownership mapping (will be synchronized across ranks by engine via allgather!)
        if (cfg.world_size == 1) owner_rank_[s] = 0;
        else if (cfg.world_size == 2) owner_rank_[s] = (s & 1); // L1->r0, L11->r1, L21->r0, L31->r1
        else owner_rank_[s] = s % cfg.world_size;               // L1->r0, L11->r1, L21->r2, L31->r3
    }

    // If a rank doesn't have its default slot locally (e.g. only rank 0 holds all 4 files),
    // fallback ownership to rank 0 unless all 4 exist everywhere.
    if (opened == 4 && cfg.world_size > 1) {
        // Check if this rank has all 4 locally; engine will confirm if all peers have them too.
        // For now, keep deterministic sharded owner unless explicitly single-node.
        for (int s = 0; s < kNumEngramLayers; ++s) {
            if (cfg.rank == 0) owner_rank_[s] = (s % cfg.world_size);
        }
    }
    if (opened == 0 && cfg.rank == 0) {
        std::fprintf(stderr, "[hy41_engram] WARNING: no engram_L*.bin found in %s (%s)\n", cfg.dir.c_str(),
                     cfg.world_size > 1 ? "using the tables of the other ranks, if any" : "Engram disabled");
    }
    if (opened == 0 && cfg.world_size <= 1) return true;

    if (opened > 0) {
        // Auto-load locally owned Engram tables into UMA RAM whenever >= 22 GiB headroom remains!
        // On TP=4 (85 GiB free, 1 table = 29.5 GiB): ALL 4 tables fit 100% in RAM -> 0.00ms SSD wait!
        // On TP=2 (60 GiB free, 2 tables): 1st table loads 100% in RAM + 4 GiB LRU for 2nd table!
        const char* ram_env = std::getenv("HY41_ENGRAM_RAM");
        const bool allow_ram = (ram_env == nullptr || std::atoi(ram_env) != 0);
        constexpr size_t kMinHeadroom = 22ULL << 30;
        size_t avail = allow_ram ? query_mem_available_bytes() : 0ULL;
        int ram_cnt = 0;
        int ssd_cnt = 0;
        const auto t_ram0 = std::chrono::steady_clock::now();
        for (int s = 0; s < kNumEngramLayers; ++s) {
            if (!local_has_[s]) continue;
            // Only preload slots this rank will actually serve (or all if world_size==1)
            const bool is_my_slot = (cfg.world_size == 1) || ((s % cfg.world_size) == cfg.rank) || (opened < 4);
            struct stat st{};
            size_t fsz = (::fstat(impl_->buf_fd[s], &st) == 0 && st.st_size > 0) ? static_cast<size_t>(st.st_size) : 0ULL;
            if (allow_ram && is_my_slot && fsz > 0 && avail >= fsz + kMinHeadroom) {
                std::string path = cfg.dir + "/engram_L" + std::to_string(kEngramLayerIds[s]) + ".bin";
                if (load_engram_file_to_ram(path, fsz, impl_->ram_table[s])) {
                    impl_->ram_bytes[s] = fsz;
                    ram_loaded_[s] = true;
                    avail -= fsz;
                    ++ram_cnt;
                    continue;
                }
            }
            ++ssd_cnt;
        }
        // If any slot remains on SSD and we have extra RAM, scale LRU dynamically (up to 6 GiB on TP=1)!
        size_t active_lru_bytes = cfg.lru_bytes;
        if (ssd_cnt > 0 && avail >= (12ULL << 30)) {
            const size_t target_lru = (avail >= (16ULL << 30)) ? (6ULL << 30) : (4ULL << 30);
            if (target_lru > active_lru_bytes) {
                active_lru_bytes = target_lru;
                const size_t per_sh = (active_lru_bytes / (kRowBytes + 48)) / Impl::kLruShards;
                for (int i = 0; i < Impl::kLruShards; ++i) impl_->lru[i].cap_rows = per_sh;
            }
        }
        if (ssd_cnt > 0) {
            int n_th = std::max(2, std::min(cfg.io_threads, 8));
            for (int t = 0; t < n_th; ++t) {
                impl_->workers.emplace_back([this]() { impl_->worker_loop(); });
            }
            impl_->keepalive_thread = std::thread([this]() { impl_->keepalive_loop(); });
        }
        double ram_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ram0).count();
        std::fprintf(stderr, "[hy41_engram] Rank %d/%d Engram ready: %d RAM-resident (%.1f GiB in %.2fs) + %d SSD io_uring (LRU %.1f GiB)\n",
                     cfg.rank, cfg.world_size, ram_cnt,
                     (impl_->ram_bytes[0] + impl_->ram_bytes[1] + impl_->ram_bytes[2] + impl_->ram_bytes[3]) / double(1ULL << 30),
                     ram_s, ssd_cnt, active_lru_bytes / double(1ULL << 30));
    }
    active_ = true;
    return true;
}

bool EngramProvider::lookup_ram_direct(const EngramHashSpan& span, int slot, uint16_t* dst_bf16) const {
    if (slot < 0 || slot >= kNumEngramLayers || !ram_loaded_[slot] || !impl_->ram_table[slot]) return false;
    const uint8_t* tbl = impl_->ram_table[slot];
    const size_t max_rows = impl_->ram_bytes[slot] / kRowBytes;
    const auto& rids = span.rows[slot];
    const size_t n_rows = rids.size();
    impl_->stat_lookups.fetch_add(n_rows, std::memory_order_relaxed);
    impl_->stat_hits.fetch_add(n_rows, std::memory_order_relaxed);
    for (size_t i = 0; i < n_rows; ++i) {
        const size_t rid = rids[i];
        uint16_t* dst = dst_bf16 + i * kEngramHeadDim;
        if (rid < max_rows) {
            std::memcpy(dst, tbl + rid * kRowBytes, kRowBytes);
        } else {
            std::memset(dst, 0, kRowBytes);
        }
    }
    return true;
}

void EngramProvider::set_owners(const int (&owner)[kNumEngramLayers]) {
    for (int s = 0; s < kNumEngramLayers; ++s) {
        owner_rank_[s] = owner[s];
        // Broadcast by another rank: never waited for here, so don't read it either
        if (owner[s] >= 0 && owner[s] != rank_) local_has_[s] = false;
    }
    if (owner[0] == -2) active_ = false;
}

EngramHashSpan EngramProvider::hash_tokens(const int32_t* ids, int n, EngramTail prev_tail) const {
    EngramHashSpan span;
    span.n_tokens = n;
    span.mask.resize(n);
    span.tails.reserve(n + 1);
    span.tails.push_back(prev_tail);
    for (int s = 0; s < kNumEngramLayers; ++s) span.rows[s].resize(static_cast<size_t>(n) * kEngramHeads);

    EngramTail tail = prev_tail;
    for (int t = 0; t < n; ++t) {
        int32_t tok = ids[t];
        int64_t c = (tok >= 0 && tok < kVocab) ? impl_->lookup[tok] : pad_compressed_;
        span.mask[t] = (tok != kEngramPadId && tok != kImageTokId && tok != kVideoTokId) ? 1u : 0u;

        for (int s = 0; s < kNumEngramLayers; ++s) {
            int64_t z2 = (c * kMultipliers[s][0]) ^ (tail.prev[1] * kMultipliers[s][1]);
            int64_t z3 = z2 ^ (tail.prev[0] * kMultipliers[s][2]);
            uint32_t* dst = span.rows[s].data() + static_cast<size_t>(t) * kEngramHeads;
            for (int h = 0; h < kEngramHeads; ++h) {
                int64_t z = (h < 8) ? z2 : z3;
                dst[h] = rem_euclid_u32(z, impl_->primes[s][h]) + impl_->offsets[s][h];
            }
        }
        tail = EngramTail{{tail.prev[1], c}};
        span.tails.push_back(tail);
    }
    return span;
}

uint64_t EngramProvider::prefetch_async(const EngramHashSpan& span) {
    if (!active_) return 0;
    // Only tables on the SSD need a job: nobody waits for the ones in RAM, so nobody would free it
    bool any_ssd = false;
    for (int s = 0; s < kNumEngramLayers; ++s) any_ssd = any_ssd || (local_has_[s] && !ram_loaded_[s]);
    if (!any_ssd) return 0;
    auto job = std::make_shared<PrefetchJob>();
    job->id = impl_->next_job_id.fetch_add(1);
    job->n_tokens = span.n_tokens;
    for (int s = 0; s < kNumEngramLayers; ++s) job->ready[s].store(false);

    {
        std::lock_guard<std::mutex> lk(impl_->jobs_mu);
        impl_->active_jobs[job->id] = job;
    }

    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        for (int s = 0; s < kNumEngramLayers; ++s) {
            if (local_has_[s] && !ram_loaded_[s]) {
                const size_t n_rows = span.rows[s].size();
                job->out[s].resize(n_rows * kEngramHeadDim);
                // Shard large prefill spans across 4 parallel io_uring workers (4x NVMe IOPS!)
                const size_t n_shards = (n_rows >= 512) ? 4 : 1;
                auto rem = std::make_shared<std::atomic<int>>(static_cast<int>(n_shards));
                const size_t chunk = (n_rows + n_shards - 1) / n_shards;
                for (size_t sh = 0; sh < n_shards; ++sh) {
                    size_t b0 = sh * chunk;
                    size_t b1 = std::min(n_rows, b0 + chunk);
                    if (b0 >= b1) {
                        if (rem->fetch_sub(1, std::memory_order_acq_rel) == 1) job->ready[s].store(true);
                        continue;
                    }
                    std::vector<uint32_t> sub(span.rows[s].begin() + b0, span.rows[s].begin() + b1);
                    impl_->queue.push_back(Impl::WorkItem{job, s, std::move(sub), b0, b1, rem});
                }
            } else {
                job->ready[s].store(true);
            }
        }
    }
    impl_->q_cv.notify_all();
    return job->id;
}

bool EngramProvider::wait_slot(uint64_t job_id, int slot, uint16_t* dst_bf16) {
    if (slot < 0 || slot >= kNumEngramLayers || !local_has_[slot]) return false;
    if (ram_loaded_[slot]) {
        // Callers using lookup_ram_direct() bypass wait_slot; fallback returns false only if job_id==0
        if (job_id == 0) return false;
    }
    if (job_id == 0) return false;
    std::shared_ptr<PrefetchJob> job;
    {
        std::lock_guard<std::mutex> lk(impl_->jobs_mu);
        auto it = impl_->active_jobs.find(job_id);
        if (it == impl_->active_jobs.end()) return false;
        job = it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!job->ready[slot].load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(impl_->q_mu);
        impl_->done_cv.wait(lk, [&]() { return job->ready[slot].load(std::memory_order_acquire); });
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(impl_->wait_mu);
        impl_->wait_ms_total += ms;
    }

    const auto& src = job->out[slot];
    std::memcpy(dst_bf16, src.data(), src.size() * 2);

    // Erase the job at the last local slot on the SSD (slots in RAM are read without a wait)
    bool is_last = true;
    for (int s = slot + 1; s < kNumEngramLayers; ++s)
        if (local_has_[s] && !ram_loaded_[s]) { is_last = false; break; }
    if (is_last) {
        std::lock_guard<std::mutex> lk(impl_->jobs_mu);
        impl_->active_jobs.erase(job_id);
    }
    return true;
}

EngramStats EngramProvider::stats() const noexcept {
    EngramStats s;
    s.lookups = impl_->stat_lookups.load();
    s.cache_hits = impl_->stat_hits.load();
    s.ssd_reads = impl_->stat_ssd.load();
    std::lock_guard<std::mutex> lk(impl_->wait_mu);
    s.wait_ms_total = impl_->wait_ms_total;
    return s;
}

} // namespace hy41::engram
