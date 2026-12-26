// ============================================================================
// ds41j_comm.cpp — Unified Multi-GPU Transport
//   - TP=1: zero-overhead no-op
//   - TP=2 / TP=4 RTX PRO 6000: Single-process staged PCIe P2P (`PcieCommGroup`)
//   - TP=2 DGX Spark: Direct ConnectX-7 200GbE / 400GbE RoCEv2 (`GLM54_HAS_IBVERBS`)
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_comm.h"
#include "glm54_config.h"
#include "glm54_tp4_guard.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#ifdef GLM54_HAS_IBVERBS
#include <infiniband/verbs.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace glm54::comm {

namespace {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

static inline void tp4_dma_fence() noexcept {
#if defined(__aarch64__)
    static const bool use_dsb = []() {
        const char* e = std::getenv("GLM54_TP4_DSB");
        return (e && *e) ? (std::atoi(e) != 0) : true; // ARM64 ConnectX-7 DMA coherency requires dsb sy!
    }();
    if (use_dsb) {
        asm volatile("dsb sy" ::: "memory");
    } else {
        asm volatile("dmb osh" ::: "memory");
    }
#endif
}

} // namespace

// ============================================================================
// 1. PcieCommGroup (Single-Process Multi-GPU RTX PRO 6000 PCIe P2P, TP=2 & 4)
// ============================================================================

bool PcieCommGroup::init(int ws, const int* dev_ids, std::string* err) {
    destroy();
    if (ws != 2 && ws != 4) {
        if (err) *err = "PcieCommGroup supports world_size in {2, 4}";
        return false;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < ws) {
        if (err) *err = "Not enough CUDA devices (" + std::to_string(dev_count) + " < " + std::to_string(ws) + ")";
        return false;
    }

    world_size = ws;
    for (int r = 0; r < ws; ++r) {
        device_ids[r] = dev_ids ? dev_ids[r] : r;
        if (device_ids[r] < 0 || device_ids[r] >= dev_count) {
            if (err) *err = "Invalid CUDA device_id " + std::to_string(device_ids[r]);
            destroy();
            return false;
        }
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // 1. Enable all-to-all P2P access across all participating GPUs
    for (int i = 0; i < ws; ++i) {
        CUDA_CHECK(cudaSetDevice(device_ids[i]));
        for (int j = 0; j < ws; ++j) {
            if (i == j) continue;
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, device_ids[i], device_ids[j]));
            if (!can) {
                if (err) {
                    *err = "PCIe P2P unavailable between GPU " + std::to_string(device_ids[i]) +
                           " and GPU " + std::to_string(device_ids[j]);
                }
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            cudaError_t pe = cudaDeviceEnablePeerAccess(device_ids[j], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                if (err) {
                    *err = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
                }
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            cudaGetLastError(); // clear cudaErrorPeerAccessAlreadyEnabled
        }
    }

    // 2. Allocate per-rank small P2P buffers, 128B-strided sync flags, seq counters & bulk DMA staging
    const size_t flags_elems = static_cast<size_t>(kCommSlots) * kMaxWorld * kMaxP2pCtas * kP2pFlagStrideU32;
    const size_t seq_elems   = static_cast<size_t>(kMaxP2pCtas) * kP2pFlagStrideU32;
    const size_t bar_elems   = static_cast<size_t>(kMaxWorld) * kP2pFlagStrideU32;

    for (int r = 0; r < ws; ++r) {
        CUDA_CHECK(cudaSetDevice(device_ids[r]));
        for (int s = 0; s < kCommSlots; ++s) {
            for (int p = 0; p < ws; ++p) {
                if (p == r) continue;
                if (cudaMalloc(&d_small_recv[r][s][p], kP2pSmallMaxBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P small recv buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                CUDA_CHECK(cudaMemset(d_small_recv[r][s][p], 0, kP2pSmallMaxBytes));
            }
        }
        const size_t mhc_part_bytes = static_cast<size_t>(kCommSlots) * 16 * kMaxP2pCtas * (2ULL * sizeof(float));
        const size_t mhc_rsx_bytes  = static_cast<size_t>(kCommSlots) * 16 * sizeof(float);
        const size_t mhc_arr_bytes  = static_cast<size_t>(kCommSlots) * kMaxP2pCtas * kP2pFlagStrideU32 * sizeof(uint32_t);
        const size_t mhc_done_bytes = static_cast<size_t>(kCommSlots) * kP2pFlagStrideU32 * sizeof(uint32_t);
        if (cudaMalloc(&d_small_flags[r], flags_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_cta_seq[r],     seq_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bcast_flags[r], flags_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bcast_seq[r],   seq_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bar_flags[r],   bar_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bar_seq[r],     kP2pFlagStrideU32 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_mhc_part[r],    mhc_part_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_rsqrt_x[r], mhc_rsx_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_arr[r],     mhc_arr_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_done[r],    mhc_done_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc failed for P2P flags/seq";
            cudaSetDevice(prev_dev);
            destroy();
            return false;
        }
        CUDA_CHECK(cudaMemset(d_small_flags[r], 0, flags_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_cta_seq[r],     0, seq_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bcast_flags[r], 0, flags_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bcast_seq[r],   0, seq_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bar_flags[r],   0, bar_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bar_seq[r],     0, kP2pFlagStrideU32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_mhc_part[r],    0, mhc_part_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_rsqrt_x[r], 0, mhc_rsx_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_arr[r],     0, mhc_arr_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_done[r],    0, mhc_done_bytes));
        if (r > 0) {
            for (int s = 0; s < kCommSlots; ++s) {
                if (cudaMalloc(&d_bcast_recv[r][s], kP2pSmallMaxBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P bcast recv buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                CUDA_CHECK(cudaMemset(d_bcast_recv[r][s], 0, kP2pSmallMaxBytes));
            }
        }

        bulk_slots = (ws >= 4) ? kMaxBulkSlots : 4;
        for (int sl = 0; sl < bulk_slots; ++sl) {
            bulk_user_ptrs[sl][r] = nullptr;
            bulk_slot_used[sl][r] = false;
            if (cudaEventCreateWithFlags(&bulk_done_ev[sl][r], cudaEventDisableTiming) != cudaSuccess) {
                if (err) *err = "cudaEventCreateWithFlags(bulk_done_ev) failed";
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            for (int p = 0; p < ws; ++p) {
                if (cudaEventCreateWithFlags(&bulk_ev[sl][r][p], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&bulk_ev2[sl][r][p], cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "cudaEventCreateWithFlags failed";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                if (p == r) continue;
                if (cudaMalloc(&d_bulk_recv[sl][r][p], kP2pBulkSliceBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P bulk DMA buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
            }
        }
        for (int sl = 0; sl < kBulkDirectSlots; ++sl) {
            direct_user_ptrs[sl][r] = nullptr;
            direct_slot_used[sl][r] = false;
            if (cudaEventCreateWithFlags(&direct_done_ev[sl][r], cudaEventDisableTiming) != cudaSuccess) {
                if (err) *err = "cudaEventCreateWithFlags(direct_done_ev) failed";
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            for (int p = 0; p < ws; ++p) {
                if (cudaEventCreateWithFlags(&direct_ev[sl][r][p], cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "cudaEventCreateWithFlags(direct_ev) failed";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
            }
        }
        bulk_slot_seq[r] = 0;
        direct_slot_seq[r] = 0;
        kv_comp_ptrs[r] = nullptr;
        kv_idx_ptrs[r]  = nullptr;
        worker_gen[r]   = 0;
    }

    kv_world_size = 1;
    bar_arrival.store(0, std::memory_order_relaxed);
    bar_epoch.store(0, std::memory_order_relaxed);
    ctrl_pub_gen.store(0, std::memory_order_relaxed);
    ctrl_sleepers.store(0, std::memory_order_relaxed);
    ctrl_done_cnt.store(0, std::memory_order_relaxed);
    ctrl_aborted.store(false, std::memory_order_relaxed);
    initialized = true;

    cudaSetDevice(prev_dev);
    std::printf("[ds41j_comm] PcieCommGroup READY: world_size=%d GPUs=[", ws);
    for (int r = 0; r < ws; ++r) std::printf("%s%d", r ? "," : "", device_ids[r]);
    std::printf("] (staged GPU-only P2P <= %zu KiB, bulk DMA RS+AG > %zu KiB)\n",
                kP2pSmallMaxBytes >> 10, kP2pSmallMaxBytes >> 10);
    std::fflush(stdout);
    return true;
}

void PcieCommGroup::destroy() {
    {
        std::lock_guard<std::mutex> lk(ctrl_mu);
        ctrl_aborted.store(true, std::memory_order_seq_cst);
        ctrl_cv.notify_all();
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int r = 0; r < kMaxWorld; ++r) {
        if (!initialized && d_small_flags[r] == nullptr && d_cta_seq[r] == nullptr) continue;
        cudaSetDevice(device_ids[r]);
        for (int s = 0; s < kCommSlots; ++s) {
            for (int p = 0; p < kMaxWorld; ++p) {
                if (d_small_recv[r][s][p]) { cudaFree(d_small_recv[r][s][p]); d_small_recv[r][s][p] = nullptr; }
            }
        }
        if (d_small_flags[r]) { cudaFree(d_small_flags[r]); d_small_flags[r] = nullptr; }
        if (d_cta_seq[r])     { cudaFree(d_cta_seq[r]);     d_cta_seq[r] = nullptr; }
        for (int s = 0; s < kCommSlots; ++s) {
            if (d_bcast_recv[r][s]) { cudaFree(d_bcast_recv[r][s]); d_bcast_recv[r][s] = nullptr; }
        }
        if (d_bcast_flags[r]) { cudaFree(d_bcast_flags[r]); d_bcast_flags[r] = nullptr; }
        if (d_bcast_seq[r])   { cudaFree(d_bcast_seq[r]);   d_bcast_seq[r] = nullptr; }
        if (d_bar_flags[r])   { cudaFree(d_bar_flags[r]);   d_bar_flags[r] = nullptr; }
        if (d_bar_seq[r])     { cudaFree(d_bar_seq[r]);     d_bar_seq[r] = nullptr; }
        if (d_mhc_part[r])    { cudaFree(d_mhc_part[r]);    d_mhc_part[r] = nullptr; }
        if (d_mhc_rsqrt_x[r]) { cudaFree(d_mhc_rsqrt_x[r]); d_mhc_rsqrt_x[r] = nullptr; }
        if (d_mhc_arr[r])     { cudaFree(d_mhc_arr[r]);     d_mhc_arr[r] = nullptr; }
        if (d_mhc_done[r])    { cudaFree(d_mhc_done[r]);    d_mhc_done[r] = nullptr; }
        for (int sl = 0; sl < kMaxBulkSlots; ++sl) {
            if (bulk_done_ev[sl][r]) { cudaEventDestroy(bulk_done_ev[sl][r]); bulk_done_ev[sl][r] = nullptr; }
            bulk_slot_used[sl][r] = false;
            bulk_user_ptrs[sl][r] = nullptr;
            for (int p = 0; p < kMaxWorld; ++p) {
                if (d_bulk_recv[sl][r][p]) { cudaFree(d_bulk_recv[sl][r][p]); d_bulk_recv[sl][r][p] = nullptr; }
                if (bulk_ev[sl][r][p])     { cudaEventDestroy(bulk_ev[sl][r][p]); bulk_ev[sl][r][p] = nullptr; }
                if (bulk_ev2[sl][r][p])    { cudaEventDestroy(bulk_ev2[sl][r][p]); bulk_ev2[sl][r][p] = nullptr; }
            }
        }
        for (int sl = 0; sl < kBulkDirectSlots; ++sl) {
            if (direct_done_ev[sl][r]) { cudaEventDestroy(direct_done_ev[sl][r]); direct_done_ev[sl][r] = nullptr; }
            direct_slot_used[sl][r] = false;
            direct_user_ptrs[sl][r] = nullptr;
            for (int p = 0; p < kMaxWorld; ++p) {
                if (direct_ev[sl][r][p]) { cudaEventDestroy(direct_ev[sl][r][p]); direct_ev[sl][r][p] = nullptr; }
            }
        }
        bulk_slot_seq[r] = 0;
        direct_slot_seq[r] = 0;
        kv_comp_ptrs[r] = nullptr;
        kv_idx_ptrs[r]  = nullptr;
        dspark_me_ptrs[r] = nullptr;
    }
    cudaSetDevice(prev_dev);
    kv_world_size = 1;
    dspark_me_ready = false;
    world_size = 1;
    initialized = false;
}

void PcieCommGroup::abort() {
    std::lock_guard<std::mutex> lk(ctrl_mu);
    ctrl_aborted.store(true, std::memory_order_seq_cst);
    ctrl_cv.notify_all();
}

bool PcieCommGroup::host_barrier() {
    if (world_size <= 1) return true;
    if (ctrl_aborted.load(std::memory_order_acquire)) return false;
    const uint64_t my_epoch = bar_epoch.load(std::memory_order_relaxed);
    if (bar_arrival.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint64_t>(world_size)) {
        bar_arrival.store(0, std::memory_order_relaxed);
        bar_epoch.store(my_epoch + 1, std::memory_order_release);
        return true;
    } else {
        while (bar_epoch.load(std::memory_order_acquire) == my_epoch) {
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        return !ctrl_aborted.load(std::memory_order_acquire);
    }
}

void PcieCommGroup::register_kv_pool(int rank, uint8_t* d_comp_kv, uint8_t* d_idx_k) {
    if (rank >= 0 && rank < world_size) {
        kv_comp_ptrs[rank] = d_comp_kv;
        kv_idx_ptrs[rank]  = d_idx_k;
    }
    host_barrier();
    if (rank == 0) {
        bool all_ok = true;
        for (int r = 0; r < world_size; ++r) {
            if (!kv_comp_ptrs[r] || !kv_idx_ptrs[r]) all_ok = false;
        }
        kv_world_size = all_ok ? world_size : 1;
    }
    host_barrier();
}

void PcieCommGroup::register_dspark_me(int rank, const void* d_me) {
    if (rank >= 0 && rank < world_size) {
        dspark_me_ptrs[rank] = d_me;
    }
    host_barrier();
    if (rank == 0) {
        bool all_ok = true;
        for (int r = 0; r < world_size; ++r) {
            if (!dspark_me_ptrs[r]) all_ok = false;
        }
        dspark_me_ready = all_ok;
    }
    host_barrier();
}

bool PcieCommGroup::host_bcast_ctrl(int rank, void* buf, size_t nbytes) {
    if (world_size <= 1) return true;
    const uint64_t next_gen = ++worker_gen[rank];

    if (rank == 0) {
        ctrl_src_ptr = buf;
        ctrl_nbytes  = nbytes;
        ctrl_done_cnt.store(0, std::memory_order_relaxed);
        // Dekker seq_cst publish paired with worker seq_cst sleeper increment
        ctrl_pub_gen.store(next_gen, std::memory_order_seq_cst);
        if (ctrl_sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(ctrl_mu);
            ctrl_cv.notify_all();
        }
        while (ctrl_done_cnt.load(std::memory_order_acquire) < world_size - 1) {
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        return true;
    } else {
        // Active-step fast spin (~40 us) for ~150 ns dispatch latency
        bool ready = false;
        for (int it = 0; it < 4096; ++it) {
            if (ctrl_pub_gen.load(std::memory_order_acquire) >= next_gen) {
                ready = true;
                break;
            }
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        if (!ready) {
            // Idle server fallback -> zero CPU burn!
            std::unique_lock<std::mutex> lk(ctrl_mu);
            ctrl_sleepers.fetch_add(1, std::memory_order_seq_cst);
            ctrl_cv.wait(lk, [&]() {
                return ctrl_pub_gen.load(std::memory_order_seq_cst) >= next_gen ||
                       ctrl_aborted.load(std::memory_order_seq_cst);
            });
            ctrl_sleepers.fetch_sub(1, std::memory_order_relaxed);
            if (ctrl_aborted.load(std::memory_order_acquire) &&
                ctrl_pub_gen.load(std::memory_order_acquire) < next_gen) {
                return false;
            }
        }
        if (nbytes > 0 && buf && ctrl_src_ptr) {
            std::memcpy(buf, ctrl_src_ptr, std::min(nbytes, ctrl_nbytes));
        }
        ctrl_done_cnt.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
}

bool PcieCommGroup::host_allgather_small(int rank, const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (world_size <= 1) {
        if (send_buf != recv_all_buf && nbytes > 0) std::memcpy(recv_all_buf, send_buf, nbytes);
        return true;
    }
    ag_send_ptrs[rank] = send_buf;
    host_barrier();
    uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
    for (int r = 0; r < world_size; ++r) {
        if (nbytes > 0 && ag_send_ptrs[r]) {
            std::memcpy(dst + static_cast<size_t>(r) * nbytes, ag_send_ptrs[r], nbytes);
        }
    }
    host_barrier();
    return true;
}

// ============================================================================
// 2. ConnectX-7 RoCEv2 Transport (2x DGX Spark TP=2, preserved 100% intact)
// ============================================================================
namespace {

static bool send_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// The control messages of a decode step arrive within a few ms: poll that long (GLM54_CTRL_SPIN_US, 0: off) before sleeping in recv.
template<bool Opcode = false>
static bool recv_exact(int fd, void* buf, size_t n, Tp4Guard* guard = nullptr) {
    static const long spin_us = [] { const char* e = std::getenv("GLM54_CTRL_SPIN_US"); return e ? std::atol(e) : 60000L; }();
    bool spin = spin_us > 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
    unsigned polls = 0;
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, spin ? MSG_DONTWAIT : 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && spin && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                cpu_relax();
                if ((++polls & 63) == 0 && std::chrono::steady_clock::now() > until) spin = false;
                continue;
            }
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
        if constexpr (Opcode) {
            if (n != 0 && guard != nullptr) {
                guard->begin(1u);
                if (!recv_exact<false>(fd, p, n)) return false;
                guard->end();
                return true;
            }
        }
    }
    return true;
}

// The first word on a new connection. The startup port is open to the network, so whatever else connects there
// (a port scan, a health check) is closed and the wait goes on. A worker sends its word at once.
static constexpr uint32_t kHelloMagic = 0x44533431u;
static constexpr int kHelloSeconds = 5;

static bool recv_hello(int fd, uint32_t* word) {
    const auto limit = [fd](int seconds) {
        const timeval tv{seconds, 0};
        return ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
    };
    return limit(kHelloSeconds) && recv_exact(fd, word, sizeof(*word)) && limit(0);
}

static void ignore_connection(int fd) {
    struct sockaddr_in from{};
    socklen_t len = sizeof(from);
    char ip[INET_ADDRSTRLEN] = "?";
    if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&from), &len) == 0) ::inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
    std::fprintf(stderr, "[glm54_comm] startup: ignored a connection from %s (a stranger, or a worker of another build), still waiting\n", ip);
    ::close(fd);
}

static int tcp_bootstrap_connect(int rank, const std::string& peer_ip, int port, std::string* err) {
    int sock = -1;
    if (rank == 0) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { if (err) *err = "socket() failed"; return -1; }
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err) *err = "bind() failed on port " + std::to_string(port);
            ::close(lfd);
            return -1;
        }
        if (::listen(lfd, 4) != 0) {
            if (err) *err = "listen() failed";
            ::close(lfd);
            return -1;
        }
        while (true) {
            sock = ::accept(lfd, nullptr, nullptr);
            if (sock < 0 && errno == EINTR) continue;
            uint32_t hello = 0;
            if (sock < 0 || (recv_hello(sock, &hello) && hello == kHelloMagic && send_exact(sock, &kHelloMagic, sizeof(kHelloMagic)))) break;
            ignore_connection(sock);
        }
        ::close(lfd);
        if (sock < 0) { if (err) *err = "accept() failed"; return -1; }
    } else {
        for (int attempt = 0; attempt < 200; ++attempt) {
            int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) { if (err) *err = "socket() failed"; return -1; }
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (::inet_pton(AF_INET, peer_ip.c_str(), &addr.sin_addr) != 1) {
                if (err) *err = "invalid peer_ip: " + peer_ip;
                ::close(cfd);
                return -1;
            }
            if (::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                sock = cfd;
                break;
            }
            ::close(cfd);
            ::usleep(100000);
        }
        if (sock < 0) {
            if (err) *err = "connect() to " + peer_ip + ":" + std::to_string(port) + " timed out";
            return -1;
        }
        uint32_t ack = 0;
        if (!send_exact(sock, &kHelloMagic, sizeof(kHelloMagic)) || !recv_exact(sock, &ack, sizeof(ack)) || ack != kHelloMagic) {
            if (err) *err = "rank 0 at " + peer_ip + ":" + std::to_string(port) + " didn't answer the handshake";
            ::close(sock);
            return -1;
        }
    }
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return sock;
}

static bool tcp_bootstrap_tp4(int rank, const std::string& r0_ip, int port,
                              int out_fds[kMaxWorld], Tp4Guard& guard, std::string* err) {
    for (int i = 0; i < kMaxWorld; ++i) out_fds[i] = -1;
    if (rank == 0) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { if (err) *err = "tp4 socket() failed"; return false; }
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err) *err = "tp4 bind() failed on port " + std::to_string(port);
            ::close(lfd);
            return false;
        }
        if (::listen(lfd, 8) != 0) {
            if (err) *err = "tp4 listen() failed";
            ::close(lfd);
            return false;
        }
        int accepted = 0;
        while (accepted < 3) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                if (err) *err = "tp4 accept() failed";
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            uint32_t peer_rank = 0;
            if (!recv_hello(cfd, &peer_rank) || peer_rank < 1u || peer_rank > 3u) {
                ignore_connection(cfd);
                continue;
            }
            if (out_fds[peer_rank] >= 0) {
                ::close(cfd);
                if (err) *err = "tp4 duplicate worker rank " + std::to_string(peer_rank);
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            uint32_t ack = kHelloMagic;
            if (!send_exact(cfd, &ack, sizeof(ack))) {
                ::close(cfd);
                if (err) *err = "tp4 failed to send rank ack";
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            out_fds[peer_rank] = cfd;
            guard.attach(static_cast<int>(peer_rank), cfd);
            ++accepted;
        }
        ::close(lfd);
        return true;
    } else {
        int sock = -1;
        for (int attempt = 0; attempt < 200; ++attempt) {
            int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) { if (err) *err = "tp4 socket() failed"; return false; }
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (::inet_pton(AF_INET, r0_ip.c_str(), &addr.sin_addr) != 1) {
                if (err) *err = "tp4 invalid rank0 IP: " + r0_ip;
                ::close(cfd);
                return false;
            }
            if (::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                sock = cfd;
                break;
            }
            ::close(cfd);
            ::usleep(100000);
        }
        if (sock < 0) {
            if (err) *err = "tp4 connect() to " + r0_ip + ":" + std::to_string(port) + " timed out";
            return false;
        }
        int one = 1;
        ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        uint32_t my_r = static_cast<uint32_t>(rank);
        uint32_t ack = 0;
        if (!send_exact(sock, &my_r, sizeof(my_r)) || !recv_exact(sock, &ack, sizeof(ack)) || ack != kHelloMagic) {
            ::close(sock);
            if (err) *err = "tp4 rank handshake failed";
            return false;
        }
        out_fds[0] = sock;
        guard.attach(0, sock);
        return true;
    }
}

#ifdef GLM54_HAS_IBVERBS
inline constexpr size_t kRoceSmallBytes    = 65536ULL;
// Upper half of small slot 1: mailbox for decode-step control messages (see bcast_step). exchange_small keeps to the lower half.
inline constexpr size_t kMboxOff = 32768ULL, kMboxEntry = 256ULL, kMboxEntries = 64ULL;
struct MboxHead { uint64_t seq, tcp; uint32_t len, sum; };
inline constexpr size_t kMboxPayload = kMboxEntry - sizeof(MboxHead);
static uint32_t mbox_sum(const MboxHead& m, const uint8_t* p) {
    uint64_t v = 1469598103934665603ULL ^ m.seq; v *= 1099511628211ULL; v ^= m.tcp; v *= 1099511628211ULL; v ^= m.len; v *= 1099511628211ULL;
    for (uint32_t i = 0; i < m.len; ++i) { v ^= p[i]; v *= 1099511628211ULL; }
    return static_cast<uint32_t>(v ^ (v >> 32));
}
inline constexpr size_t kDualRailMinBytes  = 16384ULL; // Stripe ALL M >= 2 across both 200GbE ConnectX-7 rails!

struct QpWireInfo {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu_code;
    uint32_t rkey_recv[kRoceSlots];
    uint64_t raddr_recv[kRoceSlots];
    uint32_t rkey_small_recv[kCommSlots];
    uint64_t raddr_small_recv[kCommSlots];
    uint8_t  gid[16];
};

struct RoceDevInfo {
    char     dev_name[32];
    uint32_t ipv4_net24;
    uint32_t ipv4_addr;
};

static std::string netdev_for_ib_dev(const char* ib_name) {
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/0", ib_name);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[64]{};
        if (std::fgets(buf, sizeof(buf), f)) {
            std::fclose(f);
            size_t len = std::strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ')) buf[--len] = '\0';
            if (len > 0) return std::string(buf);
        } else {
            std::fclose(f);
        }
    }
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", ib_name);
    if (DIR* d = ::opendir(path)) {
        std::string res;
        while (struct dirent* ent = ::readdir(d)) {
            if (ent->d_name[0] != '.') { res = ent->d_name; break; }
        }
        ::closedir(d);
        return res;
    }
    return "";
}

static uint32_t ipv4_for_netdev(const std::string& ndev) {
    if (ndev.empty()) return 0u;
    struct ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) != 0 || !ifa) return 0u;
    uint32_t best = 0u;
    for (struct ifaddrs* p = ifa; p != nullptr; p = p->ifa_next) {
        if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue;
        if (ndev != p->ifa_name) continue;
        auto* sin = reinterpret_cast<struct sockaddr_in*>(p->ifa_addr);
        best = ntohl(sin->sin_addr.s_addr);
        if (best != 0u) break;
    }
    ::freeifaddrs(ifa);
    return best;
}

static std::vector<RoceDevInfo> enumerate_active_roce_devs() {
    std::vector<RoceDevInfo> out;
    int ndevs = 0;
    struct ibv_device** list = ibv_get_device_list(&ndevs);
    if (!list) return out;
    for (int i = 0; i < ndevs; ++i) {
        const char* name = ibv_get_device_name(list[i]);
        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
            RoceDevInfo info{};
            std::snprintf(info.dev_name, sizeof(info.dev_name), "%s", name);
            std::string ndev = netdev_for_ib_dev(name);
            uint32_t ip = ipv4_for_netdev(ndev);
            info.ipv4_addr  = ip;
            info.ipv4_net24 = ip & 0xFFFFFF00u;
            out.push_back(info);
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    std::sort(out.begin(), out.end(), [](const RoceDevInfo& a, const RoceDevInfo& b) {
        if (a.ipv4_net24 != b.ipv4_net24) return a.ipv4_net24 < b.ipv4_net24;
        return std::strcmp(a.dev_name, b.dev_name) < 0;
    });
    return out;
}

static int select_rocev2_gid(struct ibv_context* ctx, int port, int requested) {
    if (requested >= 0) return requested;
    struct ibv_port_attr pattr{};
    if (ibv_query_port(ctx, port, &pattr) != 0) return 0;

    int best_v2_ipv4 = -1;
    int best_v2_any  = -1;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool all_zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) { all_zero = false; break; }
        if (all_zero) continue;

        char path[256];
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                      ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = std::fopen(path, "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), f)) {
                is_v2 = (std::strstr(line, "RoCE v2") != nullptr || std::strstr(line, "v2") != nullptr);
            }
            std::fclose(f);
        }
        bool is_ipv4 = true;
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_ipv4 = false;
        if (gid.raw[10] != 0xFF || gid.raw[11] != 0xFF) is_ipv4 = false;
        if (is_v2 && is_ipv4) { best_v2_ipv4 = i; break; }
        if (is_v2 && best_v2_any < 0) best_v2_any = i;
    }
    if (best_v2_ipv4 >= 0) return best_v2_ipv4;
    if (best_v2_any >= 0) return best_v2_any;
    return 3;
}

struct Rail {
    std::string dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_td*      td  = nullptr;
    struct ibv_pd*      parent_pd = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kRoceSlots]{};
    struct ibv_mr*      mr_recv[kRoceSlots]{};
    struct ibv_mr*      mr_small_send[kCommSlots]{};
    struct ibv_mr*      mr_small_recv[kCommSlots]{};
    QpWireInfo          local_info{};
    QpWireInfo          remote_info{};
    int                 gid_idx = 0;
    uint32_t            max_inline = 256;
    uint32_t            seq = 1;
    uint32_t            send_cnt = 0;
    int                 pending_send_cqe = 0;
    int                 avail_recv_cqe = 0;
    int                 posted_recvs = 0;

    bool init_local(const std::string& name,
                    void* h_send[kRoceSlots], void* h_recv[kRoceSlots], size_t buf_bytes,
                    void* h_small_send[kCommSlots], void* h_small_recv[kCommSlots],
                    int req_gid, int rank) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) {
            if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;

        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;

        // Wave 3A: Lock-free Thread Domain + parent_pd + 512B inline RC QP (graceful fallback to standard QP/256B)
        struct ibv_td_init_attr td_attr{};
        td = ibv_alloc_td(ctx, &td_attr);
        if (td) {
            struct ibv_parent_domain_init_attr pda{};
            pda.pd = pd;
            pda.td = td;
            parent_pd = ibv_alloc_parent_domain(ctx, &pda);
        }
        struct ibv_pd* qp_pd = parent_pd ? parent_pd : pd;
        for (uint32_t inl : {512u, 256u}) {
            struct ibv_qp_init_attr_ex qex{};
            qex.send_cq = cq;
            qex.recv_cq = cq;
            qex.qp_type = IBV_QPT_RC;
            qex.cap.max_send_wr = 128;
            qex.cap.max_recv_wr = 128;
            qex.cap.max_send_sge = 1;
            qex.cap.max_recv_sge = 1;
            qex.cap.max_inline_data = inl;
            qex.comp_mask = IBV_QP_INIT_ATTR_PD;
            qex.pd = qp_pd;
            qp = ibv_create_qp_ex(ctx, &qex);
            if (qp) {
                max_inline = std::min(inl, qex.cap.max_inline_data);
                break;
            }
        }
        if (!qp) {
            struct ibv_qp_init_attr qinit{};
            qinit.send_cq = cq;
            qinit.recv_cq = cq;
            qinit.qp_type = IBV_QPT_RC;
            qinit.cap.max_send_wr = 128;
            qinit.cap.max_recv_wr = 128;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;
            qinit.cap.max_inline_data = 256;
            qp = ibv_create_qp(pd, &qinit);
            max_inline = std::min(256u, qinit.cap.max_inline_data);
        }
        if (!qp) return false;

        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kRoceSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], buf_bytes, access);
            mr_recv[s] = ibv_reg_mr(pd, h_recv[s], buf_bytes, access);
            if (!mr_send[s] || !mr_recv[s]) return false;
        }
        for (int s = 0; s < kCommSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, access);
            mr_small_recv[s] = ibv_reg_mr(pd, h_small_recv[s], kRoceSmallBytes, access);
            if (!mr_small_send[s] || !mr_small_recv[s]) return false;
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }

        const uint32_t psn_ent = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(getpid()) << 11));
        local_info.qpn = qp->qp_num;
        local_info.psn = (0x121400u + static_cast<uint32_t>(rank) * 17u + (psn_ent & 0xFFFFu)) & 0xFFFFFFu;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kRoceSlots; ++s) {
            local_info.rkey_recv[s] = mr_recv[s]->rkey;
            local_info.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        for (int s = 0; s < kCommSlots; ++s) {
            local_info.rkey_small_recv[s] = mr_small_recv[s]->rkey;
            local_info.raddr_small_recv[s] = reinterpret_cast<uint64_t>(h_small_recv[s]);
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const QpWireInfo& rem, int traffic_class) {
        remote_info = rem;
        // Pre-post recv WRs while QP is in INIT (before RTR!) so the RQ is never empty upon RTR transition.
        if (!post_imm_recv_batch(32) || !post_imm_recv_batch(32)) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);

        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                       IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                       IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 18;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn;
        attr.max_rd_atomic = 1;
        int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                       IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        return ibv_modify_qp(qp, &attr, rts_mask) == 0;
    }

    bool post_imm_recv_batch(int count) {
        if (count <= 0) return true;
        struct ibv_recv_wr wrs[32];
        struct ibv_recv_wr* bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].num_sge = 0;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm] ibv_post_recv(%d) failed errno=%d on %s\n", n, errno, dev_name.c_str());
            return false;
        }
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[ds41j_comm] RDMA WC error %d (wr_id=0x%llx) on %s\n",
                             (int)wc[i].status, (unsigned long long)wc[i].wr_id, dev_name.c_str());
                return false;
            }
            if (wc[i].wr_id == 0x1000ULL) {
                if (pending_send_cqe > 0) --pending_send_cqe;
            } else if (wc[i].wr_id == 0x2000ULL) {
                ++avail_recv_cqe;
                --posted_recvs;
            }
        }
        return true;
    }

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm, bool force_sig = true) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 4) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in post_write_imm on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_send[slot]->lkey;

        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        const bool sig = force_sig || ((send_cnt & 7u) == 0u);
        wr.send_flags = sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u;
        if (len <= max_inline) wr.send_flags |= IBV_SEND_INLINE;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_recv[slot] + off;
        wr.wr.rdma.rkey        = remote_info.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool post_write_imm_small(int slot, size_t len, uint32_t imm) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 3) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in post_write_imm_small on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_small_send[slot]->addr);
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_small_send[slot]->lkey;

        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (len <= 256) wr.send_flags |= IBV_SEND_INLINE;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot];
        wr.wr.rdma.rkey        = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    // Plain write (no completion on the other side) of `len` bytes at `off` in small slot `slot`.
    bool post_write_small_at(int slot, size_t off, size_t len) {
        for (uint64_t spins = 0; pending_send_cqe >= 3; ++spins) {
            if (!poll_once()) return false;
            if (spins > 2000000000ULL) return false;
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_small_send[slot]->lkey;
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = (len > max_inline) || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u) | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot] + off;
        wr.wr.rdma.rkey        = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool wait_recv(bool drain_sends = true) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (avail_recv_cqe <= 0 || (drain_sends && pending_send_cqe > 0)) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in wait_recv on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        --avail_recv_cqe;
        if (posted_recvs <= 16) {
            if (!post_imm_recv_batch(16)) return false;
        }
        return true;
    }

    void destroy() {
        send_cnt = 0;
        pending_send_cqe = 0;
        avail_recv_cqe = 0;
        posted_recvs = 0;
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kRoceSlots; ++s) {
            if (mr_send[s]) { ibv_dereg_mr(mr_send[s]); mr_send[s] = nullptr; }
            if (mr_recv[s]) { ibv_dereg_mr(mr_recv[s]); mr_recv[s] = nullptr; }
        }
        for (int s = 0; s < kCommSlots; ++s) {
            if (mr_small_send[s]) { ibv_dereg_mr(mr_small_send[s]); mr_small_send[s] = nullptr; }
            if (mr_small_recv[s]) { ibv_dereg_mr(mr_small_recv[s]); mr_small_recv[s] = nullptr; }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (parent_pd) { ibv_dealloc_pd(parent_pd); parent_pd = nullptr; }
        if (td) { ibv_dealloc_td(td); td = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};

// Switchless 4-Node 2-Hop Bidirectional ConnectX-7 RoCEv2 Rail (clean-room)
// Each rail connects to either CW ((r+1)&3) or CCW ((r+3)&3) neighbor; registers all
// local staging buffers on its own HCA PD so Hop-2 relay DMAs straight out of mr_recv
// with ZERO CPU memcpy and hop-tagged imm_data (bit 0 = hop index 0/1)!
inline constexpr int kPeerCw  = 0;
inline constexpr int kPeerCcw = 1;
inline constexpr int kPeerOpp = 2;

enum class Tp4BufKind : uint8_t {
    SendCw       = 0,
    SendCcw      = 1,
    RecvCw       = 2,
    RecvCcw      = 3,
    SmallSend    = 4,
    SmallRecvCw  = 5,
    SmallRecvCcw = 6,
};

struct Tp4QpWireInfo {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu_code;
    uint32_t rkey_recv[kTp4Slots][kTp4Peers];
    uint64_t raddr_recv[kTp4Slots][kTp4Peers];
    uint32_t rkey_small_recv[kCommSlots][kTp4Peers];
    uint64_t raddr_small_recv[kCommSlots][kTp4Peers];
    uint8_t  gid[16];
};

struct Tp4Rail {
    std::string dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_td*      td  = nullptr;
    struct ibv_pd*      parent_pd = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send_cw[kTp4Slots]{};
    struct ibv_mr*      mr_send_ccw[kTp4Slots]{};
    struct ibv_mr*      mr_recv[kTp4Slots][kTp4Peers]{};
    struct ibv_mr*      mr_small_send[kCommSlots]{};
    struct ibv_mr*      mr_small_recv[kCommSlots][kTp4Peers]{};
    Tp4QpWireInfo       local_info{};
    Tp4QpWireInfo       remote_info{};
    int                 gid_idx = 0;
    uint32_t            max_inline = 256;
    uint32_t            send_cnt = 0;
    int                 pending_send_cqe = 0;
    int                 avail_recv_hop[4]{0, 0, 0, 0};
    int                 posted_recvs = 0;

    struct ibv_mr* mr_of(Tp4BufKind kind, int slot) const noexcept {
        switch (kind) {
            case Tp4BufKind::SendCw:       return mr_send_cw[slot];
            case Tp4BufKind::SendCcw:      return mr_send_ccw[slot];
            case Tp4BufKind::RecvCw:       return mr_recv[slot][kPeerCw];
            case Tp4BufKind::RecvCcw:      return mr_recv[slot][kPeerCcw];
            case Tp4BufKind::SmallSend:    return mr_small_send[slot];
            case Tp4BufKind::SmallRecvCw:  return mr_small_recv[slot][kPeerCw];
            case Tp4BufKind::SmallRecvCcw: return mr_small_recv[slot][kPeerCcw];
        }
        return nullptr;
    }

    bool init_local(const std::string& name,
                    void* h_send_cw[kTp4Slots], void* h_send_ccw[kTp4Slots],
                    void* h_recv[kTp4Slots][kTp4Peers], size_t buf_bytes,
                    void* h_small_send[kCommSlots], void* h_small_recv[kCommSlots][kTp4Peers],
                    int req_gid, int rank, uint32_t psn_salt) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) {
            if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;

        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;

        // Wave 3A: Lock-free Thread Domain + parent_pd + 512B inline RC QP on 4x ConnectX-7!
        struct ibv_td_init_attr td_attr{};
        td = ibv_alloc_td(ctx, &td_attr);
        if (td) {
            struct ibv_parent_domain_init_attr pda{};
            pda.pd = pd;
            pda.td = td;
            parent_pd = ibv_alloc_parent_domain(ctx, &pda);
        }
        struct ibv_pd* qp_pd = parent_pd ? parent_pd : pd;
        for (uint32_t inl : {512u, 256u}) {
            struct ibv_qp_init_attr_ex qex{};
            qex.send_cq = cq;
            qex.recv_cq = cq;
            qex.qp_type = IBV_QPT_RC;
            qex.cap.max_send_wr = 128;
            qex.cap.max_recv_wr = 128;
            qex.cap.max_send_sge = 1;
            qex.cap.max_recv_sge = 1;
            qex.cap.max_inline_data = inl;
            qex.comp_mask = IBV_QP_INIT_ATTR_PD;
            qex.pd = qp_pd;
            qp = ibv_create_qp_ex(ctx, &qex);
            if (qp) {
                max_inline = std::min(inl, qex.cap.max_inline_data);
                break;
            }
        }
        if (!qp) {
            struct ibv_qp_init_attr qinit{};
            qinit.send_cq = cq;
            qinit.recv_cq = cq;
            qinit.qp_type = IBV_QPT_RC;
            qinit.cap.max_send_wr = 128;
            qinit.cap.max_recv_wr = 128;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;
            qinit.cap.max_inline_data = 256;
            qp = ibv_create_qp(pd, &qinit);
            max_inline = std::min(256u, qinit.cap.max_inline_data);
        }
        if (!qp) return false;

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kTp4Slots; ++s) {
            mr_send_cw[s]  = ibv_reg_mr(pd, h_send_cw[s],  buf_bytes, access);
            mr_send_ccw[s] = ibv_reg_mr(pd, h_send_ccw[s], buf_bytes, access);
            if (!mr_send_cw[s] || !mr_send_ccw[s]) return false;
            for (int p = 0; p < kTp4Peers; ++p) {
                mr_recv[s][p] = ibv_reg_mr(pd, h_recv[s][p], buf_bytes, access);
                if (!mr_recv[s][p]) return false;
            }
        }
        for (int s = 0; s < kCommSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, access);
            if (!mr_small_send[s]) return false;
            for (int p = 0; p < kTp4Peers; ++p) {
                mr_small_recv[s][p] = ibv_reg_mr(pd, h_small_recv[s][p], kRoceSmallBytes, access);
                if (!mr_small_recv[s][p]) return false;
            }
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }

        const uint32_t psn_ent = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(getpid()) << 11));
        local_info.qpn = qp->qp_num;
        local_info.psn = (0x121400u + static_cast<uint32_t>(rank) * 31u + psn_salt + (psn_ent & 0xFFFFu)) & 0xFFFFFFu;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kTp4Slots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                local_info.rkey_recv[s][p]  = mr_recv[s][p]->rkey;
                local_info.raddr_recv[s][p] = reinterpret_cast<uint64_t>(h_recv[s][p]);
            }
        }
        for (int s = 0; s < kCommSlots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                local_info.rkey_small_recv[s][p]  = mr_small_recv[s][p]->rkey;
                local_info.raddr_small_recv[s][p] = reinterpret_cast<uint64_t>(h_small_recv[s][p]);
            }
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const Tp4QpWireInfo& rem, int traffic_class) {
        remote_info = rem;
        // Pre-post recv WRs while QP is in INIT (before RTR!) so the RQ is never empty upon RTR transition.
        if (!post_imm_recv_batch(32) || !post_imm_recv_batch(32)) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);

        const int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                             IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                             IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 18;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn;
        attr.max_rd_atomic = 1;
        const int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                             IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        return ibv_modify_qp(qp, &attr, rts_mask) == 0;
    }

    bool post_imm_recv_batch(int count) {
        if (count <= 0) return true;
        struct ibv_recv_wr wrs[32];
        struct ibv_recv_wr* bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].num_sge = 0;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm tp4] ibv_post_recv(%d) failed errno=%d on %s\n", n, errno, dev_name.c_str());
            return false;
        }
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[ds41j_comm tp4] RDMA WC error %d (wr_id=0x%llx) on %s\n",
                             (int)wc[i].status, (unsigned long long)wc[i].wr_id, dev_name.c_str());
                return false;
            }
            if (wc[i].wr_id == 0x1000ULL) {
                if (pending_send_cqe > 0) --pending_send_cqe;
            } else if (wc[i].wr_id == 0x2000ULL) {
                const uint32_t hop = ntohl(wc[i].imm_data) & 3u;
                ++avail_recv_hop[hop];
                --posted_recvs;
            }
        }
        return true;
    }

    bool post_write_imm_mr(Tp4BufKind src_kind, int src_slot, size_t src_off,
                           int dst_slot, int dst_peer, size_t dst_off,
                           size_t len, uint32_t imm, bool is_small = false, bool force_sig = true) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 12) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in post_write_imm_mr on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge{};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.imm_data = htonl(imm);
        ++send_cnt;
        const bool sig = force_sig || ((send_cnt & 7u) == 0u);
        wr.send_flags = sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u;
        if (len > 0) {
            struct ibv_mr* smr = mr_of(src_kind, src_slot);
            sge.addr   = reinterpret_cast<uint64_t>(smr->addr) + src_off;
            sge.length = static_cast<uint32_t>(len);
            sge.lkey   = smr->lkey;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            if (len <= max_inline) wr.send_flags |= IBV_SEND_INLINE;
        } else {
            wr.sg_list = nullptr;
            wr.num_sge = 0;
        }
        wr.wr.rdma.remote_addr = (is_small ? remote_info.raddr_small_recv[dst_slot][dst_peer]
                                           : remote_info.raddr_recv[dst_slot][dst_peer]) + dst_off;
        wr.wr.rdma.rkey        = is_small ? remote_info.rkey_small_recv[dst_slot][dst_peer]
                                          : remote_info.rkey_recv[dst_slot][dst_peer];
        if (ibv_post_send(qp, &wr, &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm tp4] ibv_post_send failed errno=%d on %s\n", errno, dev_name.c_str());
            return false;
        }
        if (sig) ++pending_send_cqe;
        return true;
    }

    // Wave G6c.9b: Chained 2-WR RDMA_WRITE_WITH_IMM (hop0 + hop2 in 1 PCIe MMIO doorbell for Relay-First P=1!)
    bool post_write_imm_mr_pair(Tp4BufKind src_kind, int src_slot,
                                size_t src_off0, size_t dst_off0, size_t len0, uint32_t imm0,
                                size_t src_off1, size_t dst_off1, size_t len1, uint32_t imm1,
                                int dst_slot, int dst_peer, bool force_sig = false) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 10) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in post_write_imm_mr_pair on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge[2]{};
        struct ibv_send_wr wr[2]{}, *bad = nullptr;
        struct ibv_mr* smr = mr_of(src_kind, src_slot);
        const uint64_t rbase = remote_info.raddr_recv[dst_slot][dst_peer];
        const uint32_t rkey  = remote_info.rkey_recv[dst_slot][dst_peer];

        sge[0].addr   = reinterpret_cast<uint64_t>(smr->addr) + src_off0;
        sge[0].length = static_cast<uint32_t>(len0);
        sge[0].lkey   = smr->lkey;
        wr[0].wr_id   = 0x1000ULL;
        wr[0].sg_list = &sge[0];
        wr[0].num_sge = 1;
        wr[0].opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr[0].imm_data = htonl(imm0);
        ++send_cnt;
        const bool sig0 = force_sig || ((send_cnt & 7u) == 0u);
        wr[0].send_flags = (sig0 ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                         | ((len0 <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr[0].wr.rdma.remote_addr = rbase + dst_off0;
        wr[0].wr.rdma.rkey        = rkey;
        wr[0].next = &wr[1];

        sge[1].addr   = reinterpret_cast<uint64_t>(smr->addr) + src_off1;
        sge[1].length = static_cast<uint32_t>(len1);
        sge[1].lkey   = smr->lkey;
        wr[1].wr_id   = 0x1000ULL;
        wr[1].sg_list = &sge[1];
        wr[1].num_sge = 1;
        wr[1].opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr[1].imm_data = htonl(imm1);
        ++send_cnt;
        const bool sig1 = force_sig || ((send_cnt & 7u) == 0u);
        wr[1].send_flags = (sig1 ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                         | ((len1 <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr[1].wr.rdma.remote_addr = rbase + dst_off1;
        wr[1].wr.rdma.rkey        = rkey;
        wr[1].next = nullptr;

        if (ibv_post_send(qp, &wr[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm tp4] ibv_post_send(pair) failed errno=%d on %s\n", errno, dev_name.c_str());
            return false;
        }
        if (sig0) ++pending_send_cqe;
        if (sig1) ++pending_send_cqe;
        return true;
    }

    // Plain RDMA write (no remote CQE) of `len` bytes at `off` in small slot `slot` -> remote `dst_peer`.
    bool post_write_small_at(int slot, int dst_peer, size_t off, size_t len) {
        uint64_t spins = 0;
        while (pending_send_cqe >= 8) {
            if (!poll_once()) return false;
            if (++spins > 2000000000ULL) return false;
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_small_send[slot]->lkey;
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id   = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode  = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = (len > max_inline) || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u) | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot][dst_peer] + off;
        wr.wr.rdma.rkey        = remote_info.rkey_small_recv[slot][dst_peer];
        if (ibv_post_send(qp, &wr, &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm tp4] ibv_post_send(mbox) failed errno=%d on %s\n", errno, dev_name.c_str());
            return false;
        }
        if (sig) ++pending_send_cqe;
        return true;
    }

    // Wave G6c.4: Lock-Free Chained 2-WR RDMA_WRITE (payload + inline 8B monotonic trailer -> 1 PCIe doorbell,
    // ZERO remote CQE, ZERO ibv_poll_cq on hot path, ZERO ibv_post_recv!).
    bool post_write_with_trailer(Tp4BufKind src_kind, int src_slot, size_t src_off,
                                 int dst_slot, int dst_peer, size_t dst_off,
                                 size_t len, size_t tr_byte_off, uint64_t tr_tag) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 4) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in post_write_with_trailer on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge[2]{};
        struct ibv_send_wr wr[2]{}, *bad = nullptr;
        struct ibv_mr* smr = mr_of(src_kind, src_slot);
        sge[0].addr   = reinterpret_cast<uint64_t>(smr->addr) + src_off;
        sge[0].length = static_cast<uint32_t>(len);
        sge[0].lkey   = smr->lkey;
        wr[0].wr_id   = 0x1000ULL;
        wr[0].sg_list = &sge[0];
        wr[0].num_sge = 1;
        wr[0].opcode  = IBV_WR_RDMA_WRITE;
        wr[0].send_flags = (len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
        wr[0].wr.rdma.remote_addr = remote_info.raddr_recv[dst_slot][dst_peer] + dst_off;
        wr[0].wr.rdma.rkey        = remote_info.rkey_recv[dst_slot][dst_peer];
        wr[0].next = &wr[1];

        sge[1].addr   = reinterpret_cast<uint64_t>(&tr_tag);
        sge[1].length = sizeof(uint64_t);
        sge[1].lkey   = 0;
        wr[1].wr_id   = 0x1000ULL;
        wr[1].sg_list = &sge[1];
        wr[1].num_sge = 1;
        wr[1].opcode  = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = ((send_cnt & 7u) == 0u);
        wr[1].send_flags = static_cast<unsigned int>(IBV_SEND_INLINE) |
                           (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
        wr[1].wr.rdma.remote_addr = remote_info.raddr_recv[dst_slot][dst_peer] + tr_byte_off;
        wr[1].wr.rdma.rkey        = remote_info.rkey_recv[dst_slot][dst_peer];
        wr[1].next = nullptr;

        if (ibv_post_send(qp, &wr[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm tp4] ibv_post_send(trailer) failed errno=%d on %s\n", errno, dev_name.c_str());
            return false;
        }
        if (sig) ++pending_send_cqe;
        return true;
    }

    void destroy() {
        send_cnt = 0;
        pending_send_cqe = 0;
        avail_recv_hop[0] = avail_recv_hop[1] = avail_recv_hop[2] = avail_recv_hop[3] = 0;
        posted_recvs = 0;
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kTp4Slots; ++s) {
            if (mr_send_cw[s])  { ibv_dereg_mr(mr_send_cw[s]);  mr_send_cw[s]  = nullptr; }
            if (mr_send_ccw[s]) { ibv_dereg_mr(mr_send_ccw[s]); mr_send_ccw[s] = nullptr; }
            for (int p = 0; p < kTp4Peers; ++p) {
                if (mr_recv[s][p]) { ibv_dereg_mr(mr_recv[s][p]); mr_recv[s][p] = nullptr; }
            }
        }
        for (int s = 0; s < kCommSlots; ++s) {
            if (mr_small_send[s]) { ibv_dereg_mr(mr_small_send[s]); mr_small_send[s] = nullptr; }
            for (int p = 0; p < kTp4Peers; ++p) {
                if (mr_small_recv[s][p]) { ibv_dereg_mr(mr_small_recv[s][p]); mr_small_recv[s][p] = nullptr; }
            }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (parent_pd) { ibv_dealloc_pd(parent_pd); parent_pd = nullptr; }
        if (td) { ibv_dealloc_td(td); td = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};
#endif // GLM54_HAS_IBVERBS

} // namespace

struct DirectComm::Impl {
    Tp4Guard guard;
    int tcp_fd = -1;
    int tp4_fds[kMaxWorld] = {-1, -1, -1, -1}; // TP=4 star control: rank 0 uses [1..3], ranks 1..3 use [0]
    // Watches the control connection(s): if any peer engine is gone and we are still running 2 s later, stop instead of sitting out
    // the 60 s network timeouts (GLM54_PEER_WATCH=0: off). Keepalive + TCP_USER_TIMEOUT cover a host that vanished without closing (~13 s).
    std::atomic<bool>       watch_stop{false};
    std::mutex              watch_mu;
    std::condition_variable watch_cv;
    std::thread             watch_th;
    void watch_peer(int rank, bool is_tp4 = false) {
        const char* e = std::getenv("GLM54_PEER_WATCH");
        if (e != nullptr && std::atoi(e) == 0) return;
        std::vector<int> wfds;
        if (is_tp4) {
            if (rank == 0) {
                for (int r = 1; r < kMaxWorld; ++r) if (tp4_fds[r] >= 0) wfds.push_back(tp4_fds[r]);
            } else if (tp4_fds[0] >= 0) {
                wfds.push_back(tp4_fds[0]);
            }
        } else if (tcp_fd >= 0) {
            wfds.push_back(tcp_fd);
        }
        if (wfds.empty()) return;
        const int one = 1, idle = 3, every = 2, tries = 5;
        for (int fd : wfds) {
            ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof(every));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &tries, sizeof(tries));
#ifdef TCP_USER_TIMEOUT
            const unsigned int user_timeout_ms = static_cast<unsigned int>((idle + every * tries) * 1000);
            ::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms, sizeof(user_timeout_ms));
#endif
        }
        watch_stop.store(false, std::memory_order_release);
        watch_th = std::thread([this, rank, wfds] {
            int gone = 0;   // checks in a row with a peer gone
            std::unique_lock<std::mutex> lk(watch_mu);
            while (!watch_stop.load(std::memory_order_acquire)) {
                if (watch_cv.wait_for(lk, std::chrono::milliseconds(250),
                                      [this] { return watch_stop.load(std::memory_order_acquire); })) {
                    break;
                }
#ifdef POLLRDHUP
                constexpr short kGoneMask = POLLRDHUP | POLLHUP | POLLERR;
                constexpr short kEvents   = POLLRDHUP;
#else
                constexpr short kGoneMask = POLLHUP | POLLERR;
                constexpr short kEvents   = 0;
#endif
                struct pollfd pfs[kMaxWorld]{};
                for (size_t i = 0; i < wfds.size(); ++i) { pfs[i].fd = wfds[i]; pfs[i].events = kEvents; pfs[i].revents = 0; }
                bool any_gone = false;
                if (::poll(pfs, static_cast<nfds_t>(wfds.size()), 0) > 0) {
                    for (size_t i = 0; i < wfds.size(); ++i) {
                        if (pfs[i].revents & kGoneMask) { any_gone = true; break; }
                    }
                }
                gone = any_gone ? gone + 1 : 0;
                if (gone < 8 || watch_stop.load(std::memory_order_acquire)) continue;
                std::fprintf(stderr, "[ds41j FATAL] rank %d: a peer Spark engine is gone, stopping\n", rank);
                std::fflush(stderr);
                ::_exit(70);
            }
        });
    }
    void stop_watch() {
        {
            std::lock_guard<std::mutex> lk(watch_mu);
            watch_stop.store(true, std::memory_order_release);
        }
        watch_cv.notify_all();
        if (watch_th.joinable()) watch_th.join();
    }
#ifdef GLM54_HAS_IBVERBS
    Rail    rails[kMaxRails];
    Tp4Rail cw_rails[kMaxRails];
    Tp4Rail ccw_rails[kMaxRails];
    int     tp4_cw_n  = 0;
    int     tp4_ccw_n = 0;
    void*   tp4_recv_ptrs[kTp4Slots][kTp4Peers]{};
    size_t  tp4_buf_bytes = 0;
    uint64_t tp4_tr_seq = 0;
    int     tp4_last_tr_slot = -1;
    std::atomic<bool> proxy_stop{false};
    std::thread       proxy_th;

    static inline int tp4_rail_count_for(int dir_nr, size_t len, bool is_small) noexcept {
        // Stripe >= 4 KiB (incl. 12 KiB M=1 hidden AllReduce!) across BOTH 200GbE dual rails -> 0-ULP faster!
        static const size_t kTp4DualRailMin = []() -> size_t {
            const char* e = std::getenv("GLM54_TP4_DUAL_MIN");
            return (e && *e) ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : 4096ULL;
        }();
        return (!is_small && dir_nr == 2 && len >= kTp4DualRailMin) ? 2 : 1;
    }

    bool tp4_post_dir_tr(Tp4Rail* dr, int dir_nr, Tp4BufKind src_kind, int src_slot, size_t src_off,
                         int dst_slot, int dst_peer, size_t dst_off, size_t len, size_t tr_side, uint64_t tag) {
        const size_t kTrBase = tp4_buf_bytes - 256ULL;
        const size_t tr0 = kTrBase + (tr_side * 2ULL) * 64ULL;
        if (tp4_rail_count_for(dir_nr, len, false) == 2) {
            const size_t h0 = (len / 2ULL) & ~63ULL;
            const size_t h1 = len - h0;
            const size_t tr1 = tr0 + 64ULL;
            return dr[0].post_write_with_trailer(src_kind, src_slot, src_off,      dst_slot, dst_peer, dst_off,      h0, tr0, tag) &&
                   dr[1].post_write_with_trailer(src_kind, src_slot, src_off + h0, dst_slot, dst_peer, dst_off + h0, h1, tr1, tag);
        }
        return dr[0].post_write_with_trailer(src_kind, src_slot, src_off, dst_slot, dst_peer, dst_off, len, tr0, tag);
    }

    inline bool tp4_tr_ready(int slot, int peer, int nr_used, size_t tr_side, uint64_t tag) const noexcept {
        const uint8_t* base = static_cast<const uint8_t*>(tp4_recv_ptrs[slot][peer]) + (tp4_buf_bytes - 256ULL);
        const uint64_t* p0  = reinterpret_cast<const uint64_t*>(base + (tr_side * 2ULL) * 64ULL);
        if (__atomic_load_n(p0, __ATOMIC_ACQUIRE) != tag) return false;
        if (nr_used == 2) {
            const uint64_t* p1 = reinterpret_cast<const uint64_t*>(base + (tr_side * 2ULL + 1ULL) * 64ULL);
            if (__atomic_load_n(p1, __ATOMIC_ACQUIRE) != tag) return false;
        }
        return true;
    }

    // Wave G6c.4: Lock-Free 2-Hop Trailer-Poll AllGather / AllReduce (ZERO remote CQE, ZERO ibv_poll_cq on hot path!)
    bool tp4_xchg_trailer(int slot, size_t nbytes) {
        if (slot == tp4_last_tr_slot) {
            if (!tp4_drain_all_sends()) return false;
        }
        tp4_last_tr_slot = slot;
        uint64_t tag = 0x5A3C96E100000000ULL ^ (++tp4_tr_seq * 0x9E3779B97F4A7C15ULL);
        if (tag == 0ULL) tag = 1ULL;

        const size_t s0 = (nbytes >= 128ULL) ? ((nbytes / 2ULL) & ~63ULL) : nbytes;
        const size_t s1 = nbytes - s0;
        const int n_h1_ccw = tp4_rail_count_for(tp4_ccw_n, nbytes, false);
        const int n_h1_cw  = tp4_rail_count_for(tp4_cw_n,  nbytes, false);
        const int n_h2_s0  = tp4_rail_count_for(tp4_ccw_n, s0,     false);
        const int n_h2_s1  = (s1 > 0ULL) ? tp4_rail_count_for(tp4_cw_n, s1, false) : 0;

        // Hop 1: simultaneous CW & CCW chained payload + 8B inline trailer (1 doorbell/rail!)
        if (!tp4_post_dir_tr(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw, slot, 0, slot, kPeerCcw, 0, nbytes, 0, tag) ||
            !tp4_post_dir_tr(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw,  0, nbytes, 0, tag)) {
            return false;
        }

        // Spin directly on remote-written cache-aligned trailer lines -> zero-copy Hop 2 relay!
        bool got_ccw_h1 = false, got_cw_h1 = false;
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (!got_ccw_h1 || !got_cw_h1) {
            if (!got_ccw_h1 && tp4_tr_ready(slot, kPeerCcw, n_h1_ccw, 0, tag)) {
                got_ccw_h1 = true;
                tp4_dma_fence();
                if (!tp4_post_dir_tr(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, 0, slot, kPeerOpp, 0, s0, 0, tag)) {
                    return false;
                }
            }
            if (!got_cw_h1 && tp4_tr_ready(slot, kPeerCw, n_h1_cw, 0, tag)) {
                got_cw_h1 = true;
                tp4_dma_fence();
                if (s1 > 0ULL) {
                    if (!tp4_post_dir_tr(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, s0, slot, kPeerOpp, s0, s1, 1, tag)) {
                        return false;
                    }
                }
            }
            if (!got_ccw_h1 || !got_cw_h1) {
                cpu_relax();
                if ((++spins & 65535ULL) == 0ULL) {
                    auto now = std::chrono::steady_clock::now();
                    if (t0.time_since_epoch().count() == 0) t0 = now;
                    else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                        std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in tp4_xchg_trailer Hop 1 (ccw=%d cw=%d nbytes=%zu)\n",
                                     (int)got_ccw_h1, (int)got_cw_h1, nbytes);
                        return false;
                    }
                }
            }
        }

        // Hop 2 completion: OPP[0..s0) via CCW (tr_side=0) + OPP[s0..nbytes) via CW (tr_side=1)
        spins = 0;
        t0 = std::chrono::steady_clock::time_point{};
        while (!tp4_tr_ready(slot, kPeerOpp, n_h2_s0, 0, tag) ||
               (s1 > 0ULL && !tp4_tr_ready(slot, kPeerOpp, n_h2_s1, 1, tag))) {
            cpu_relax();
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in tp4_xchg_trailer Hop 2 (nbytes=%zu)\n", nbytes);
                    return false;
                }
            }
        }
        tp4_dma_fence();
        return true;
    }

    bool tp4_post_dir_pair(Tp4Rail* dr, int dir_nr, Tp4BufKind src_kind, int src_slot,
                           size_t off0, size_t len0, uint32_t hop0,
                           size_t off1, size_t len1, uint32_t hop1,
                           int dst_slot, int dst_peer, bool force_sig) {
        const uint32_t imm0 = ((seq++) << 2) | (hop0 & 3u);
        const uint32_t imm1 = ((seq++) << 2) | (hop1 & 3u);
        const int nr0 = tp4_rail_count_for(dir_nr, len0, false);
        const int nr1 = tp4_rail_count_for(dir_nr, len1, false);
        if (nr0 == 2 && nr1 == 2) {
            const size_t a0 = (len0 / 2ULL) & ~63ULL, a1 = len0 - a0;
            const size_t b0 = (len1 / 2ULL) & ~63ULL, b1 = len1 - b0;
            return dr[0].post_write_imm_mr_pair(src_kind, src_slot, off0, off0, a0, imm0, off1, off1, b0, imm1, dst_slot, dst_peer, force_sig) &&
                   dr[1].post_write_imm_mr_pair(src_kind, src_slot, off0 + a0, off0 + a0, a1, imm0, off1 + b0, off1 + b0, b1, imm1, dst_slot, dst_peer, force_sig);
        }
        if (nr0 == 1 && nr1 == 1) {
            return dr[0].post_write_imm_mr_pair(src_kind, src_slot, off0, off0, len0, imm0, off1, off1, len1, imm1, dst_slot, dst_peer, force_sig);
        }
        return tp4_post_dir(dr, dir_nr, src_kind, src_slot, off0, dst_slot, dst_peer, off0, len0, hop0, false, force_sig) &&
               tp4_post_dir(dr, dir_nr, src_kind, src_slot, off1, dst_slot, dst_peer, off1, len1, hop1, false, force_sig);
    }

    bool tp4_post_dir(Tp4Rail* dr, int dir_nr, Tp4BufKind src_kind, int src_slot, size_t src_off,
                      int dst_slot, int dst_peer, size_t dst_off, size_t len, uint32_t hop,
                      bool is_small = false, bool force_sig = true) {
        const uint32_t imm = ((seq++) << 2) | (hop & 3u);
        if (tp4_rail_count_for(dir_nr, len, is_small) == 2) {
            const size_t h0 = (len / 2ULL) & ~63ULL;
            const size_t h1 = len - h0;
            return dr[0].post_write_imm_mr(src_kind, src_slot, src_off,      dst_slot, dst_peer, dst_off,      h0, imm, false, force_sig) &&
                   dr[1].post_write_imm_mr(src_kind, src_slot, src_off + h0, dst_slot, dst_peer, dst_off + h0, h1, imm, false, force_sig);
        }
        return dr[0].post_write_imm_mr(src_kind, src_slot, src_off, dst_slot, dst_peer, dst_off, len, imm, is_small, force_sig);
    }

    static bool tp4_dir_has_hop(Tp4Rail* dr, int dir_nr, size_t len, uint32_t hop, bool is_small) noexcept {
        const int n = tp4_rail_count_for(dir_nr, len, is_small);
        for (int k = 0; k < n; ++k) if (dr[k].avail_recv_hop[hop] <= 0) return false;
        return true;
    }

    static bool tp4_dir_consume_hop(Tp4Rail* dr, int dir_nr, size_t len, uint32_t hop, bool is_small) {
        const int n = tp4_rail_count_for(dir_nr, len, is_small);
        for (int k = 0; k < n; ++k) {
            --dr[k].avail_recv_hop[hop];
            if (dr[k].posted_recvs <= 32 && !dr[k].post_imm_recv_batch(32)) return false;
        }
        return true;
    }

    static bool tp4_wait_hop(Tp4Rail* dr, int dir_nr, size_t len, uint32_t hop, bool is_small) {
        const int n = tp4_rail_count_for(dir_nr, len, is_small);
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (!tp4_dir_has_hop(dr, dir_nr, len, hop, is_small)) {
            for (int k = 0; k < n; ++k) {
                if (dr[k].avail_recv_hop[hop] <= 0 && !dr[k].poll_once()) return false;
            }
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT waiting hop=%u len=%zu\n", hop, len);
                    return false;
                }
            }
        }
        return tp4_dir_consume_hop(dr, dir_nr, len, hop, is_small);
    }

    static bool tp4_drain_sends(Tp4Rail* dr, int dir_nr) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        for (;;) {
            bool any = false;
            for (int k = 0; k < dir_nr; ++k) {
                if (dr[k].pending_send_cqe > 0) {
                    any = true;
                    if (!dr[k].poll_once()) return false;
                }
            }
            if (!any) return true;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT draining send CQEs\n");
                    return false;
                }
            }
        }
    }

    bool tp4_drain_all_sends() {
        return tp4_drain_sends(cw_rails, tp4_cw_n) && tp4_drain_sends(ccw_rails, tp4_ccw_n);
    }

    // 2-hop bidirectional AllGather / AllReduce exchange (1.5x S/link, zero CPU memcpy!)
    // Wave 3L: Relay-First P=2/P=4 pipelining down to 512 KiB (keeps dual rails saturated!) +
    // selective signaling across ALL M=1..96 decode (<= 1 MiB) eliminates synchronous send-CQE RTT drain!
    bool tp4_xchg(int slot, size_t nbytes, bool is_small) {
        static const bool use_trailer = []() {
            const char* e = std::getenv("GLM54_TP4_TRAILER");
            // ConnectX-7 hardware RDMA_WRITE_WITH_IMM beats 2-WR trailer on both M=1 AR & M=8 verify;
            // trailer remains available via GLM54_TP4_TRAILER=1 with fixed ARM64 tp4_dma_fence().
            return (e && *e) ? (std::atoi(e) != 0) : false;
        }();
        static const size_t tr_max_bytes = []() -> size_t {
            const char* e = std::getenv("GLM54_TP4_TR_MAX");
            return (e && *e) ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : 262144ULL;
        }();
        if (use_trailer && !is_small && nbytes > 0ULL && nbytes <= tr_max_bytes &&
            tp4_buf_bytes >= nbytes + 256ULL && tp4_recv_ptrs[slot][0] != nullptr) {
            return tp4_xchg_trailer(slot, nbytes);
        }
        const size_t s0 = (nbytes >= 128ULL) ? ((nbytes / 2ULL) & ~63ULL) : nbytes;
        const size_t s1 = nbytes - s0;
        const Tp4BufKind bk_send = is_small ? Tp4BufKind::SmallSend    : Tp4BufKind::SendCw;
        const Tp4BufKind bk_rcw  = is_small ? Tp4BufKind::SmallRecvCw  : Tp4BufKind::RecvCw;
        const Tp4BufKind bk_rccw = is_small ? Tp4BufKind::SmallRecvCcw : Tp4BufKind::RecvCcw;
        // Wave G6c.9b: Every tp4_xchg is a global 4-rank barrier, so on 2-slot ping-pong selective signaling
        // is 100% zero-race up to 1 MiB (covers ALL M <= 64 decode/verify/lookup without tp4_drain_all_sends)!
        const bool sig_xchg = (nbytes > 1048576ULL);

        // Wave G6c.9b: Relay-First pipelining down to 24 KiB (M >= 2, P=1 for 24..256 KiB overlaps Hop 2 behind Hop 1b -> -33% wire time!)
        static const size_t rf_min_bytes = []() -> size_t {
            const char* e = std::getenv("GLM54_TP4_RF_MIN");
            return (e && *e) ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : 24576ULL;
        }();
        if (!is_small && nbytes >= rf_min_bytes && s0 >= 4096ULL && s1 >= 4096ULL) {
            const int P = (nbytes >= 1048576ULL) ? 4 : ((nbytes >= 262144ULL) ? 2 : 1);
            size_t off0[4], len0[4], off1[4], len1[4];
            const size_t c0 = (s0 / static_cast<size_t>(P)) & ~63ULL;
            const size_t c1 = (s1 / static_cast<size_t>(P)) & ~63ULL;
            for (int p = 0; p < P; ++p) {
                off0[p] = static_cast<size_t>(p) * c0;
                len0[p] = (p + 1 < P) ? c0 : (s0 - off0[p]);
                off1[p] = static_cast<size_t>(p) * c1;
                len1[p] = (p + 1 < P) ? c1 : (s1 - off1[p]);
            }
            if (P == 1) {
                if (!tp4_post_dir_pair(cw_rails,  tp4_cw_n,  bk_send, slot, 0,  s0, 0u, s0, s1, 2u, slot, kPeerCcw, sig_xchg) ||
                    !tp4_post_dir_pair(ccw_rails, tp4_ccw_n, bk_send, slot, s0, s1, 0u, 0,  s0, 2u, slot, kPeerCw,  sig_xchg)) {
                    return false;
                }
            } else {
                for (int p = 0; p < P; ++p) {
                    if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, off0[p],      slot, kPeerCcw, off0[p],      len0[p], 0u, false, sig_xchg) ||
                        !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, s0 + off1[p], slot, kPeerCw,  s0 + off1[p], len1[p], 0u, false, sig_xchg)) {
                        return false;
                    }
                }
                if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, s0, slot, kPeerCcw, s0, s1, 2u, false, sig_xchg) ||
                    !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, 0,  slot, kPeerCw,  0,  s0, 2u, false, sig_xchg)) {
                    return false;
                }
            }
            int rel_cw = 0, rel_ccw = 0;
            uint64_t spins = 0;
            auto t0 = std::chrono::steady_clock::time_point{};
            while (rel_cw < P || rel_ccw < P) {
                if (rel_cw < P) {
                    for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) {
                        if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) return false;
#if defined(__aarch64__)
                        asm volatile("dsb sy" ::: "memory");
#endif
                        if (!tp4_post_dir(cw_rails, tp4_cw_n, bk_rccw, slot, off0[rel_cw], slot, kPeerOpp, off0[rel_cw], len0[rel_cw], 1u, false, sig_xchg)) {
                            return false;
                        }
                        ++rel_cw;
                    }
                }
                if (rel_ccw < P) {
                    for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) {
                        if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) return false;
#if defined(__aarch64__)
                        asm volatile("dsb sy" ::: "memory");
#endif
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, bk_rcw, slot, s0 + off1[rel_ccw], slot, kPeerOpp, s0 + off1[rel_ccw], len1[rel_ccw], 1u, false, sig_xchg)) {
                            return false;
                        }
                        ++rel_ccw;
                    }
                }
                if ((++spins & 65535ULL) == 0ULL) {
                    auto now = std::chrono::steady_clock::now();
                    if (t0.time_since_epoch().count() == 0) t0 = now;
                    else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                        std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in pipelined tp4_xchg (rcw=%d rccw=%d nbytes=%zu)\n",
                                     rel_cw, rel_ccw, nbytes);
                        return false;
                    }
                }
            }
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s1, 2u, false) ||
                !tp4_wait_hop(cw_rails,  tp4_cw_n,  s0, 2u, false)) {
                return false;
            }
            for (int p = 0; p < P; ++p) {
                if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, len0[p], 1u, false) ||
                    !tp4_wait_hop(cw_rails,  tp4_cw_n,  len1[p], 1u, false)) {
                    return false;
                }
            }
            return sig_xchg ? tp4_drain_all_sends() : true;
        }

        // Hop 1: simultaneous CW & CCW broadcast (Wave 3L: selective signaling for ALL decode M=1..96 <= 1 MiB!)
        if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, 0, slot, kPeerCcw, 0, nbytes, 0u, is_small, sig_xchg) ||
            !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, 0, slot, kPeerCw,  0, nbytes, 0u, is_small, sig_xchg)) {
            return false;
        }
        // Pipelined Hop 1 completion -> immediate zero-copy Hop 2 relay from mr_recv!
        bool got_ccw_h1 = false, got_cw_h1 = false;
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (!got_ccw_h1 || !got_cw_h1) {
            if (!got_ccw_h1) {
                for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, nbytes, 0u, is_small)) {
                    if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, nbytes, 0u, is_small)) return false;
                    got_ccw_h1 = true;
                    tp4_dma_fence();
                    if (!tp4_post_dir(cw_rails, tp4_cw_n, bk_rccw, slot, 0, slot, kPeerOpp, 0, s0, 1u, is_small, sig_xchg)) {
                        return false;
                    }
                }
            }
            if (!got_cw_h1) {
                for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(cw_rails, tp4_cw_n, nbytes, 0u, is_small)) {
                    if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, nbytes, 0u, is_small)) return false;
                    got_cw_h1 = true;
                    tp4_dma_fence();
                    if (s1 > 0ULL) {
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, bk_rcw, slot, s0, slot, kPeerOpp, s0, s1, 1u, is_small, sig_xchg)) {
                            return false;
                        }
                    }
                }
            }
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in tp4_xchg Hop 1 (ccw=%d cw=%d nbytes=%zu)\n",
                                 (int)got_ccw_h1, (int)got_cw_h1, nbytes);
                    return false;
                }
            }
        }
        // Hop 2 completion: OPP[0..s0) arrives via CCW, OPP[s0..nbytes) arrives via CW
        if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, is_small)) return false;
        if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, is_small)) return false;
        return sig_xchg ? tp4_drain_all_sends() : true;
    }

    // Optimal 2.0x S/link 2-hop bidirectional Reduce-Scatter (slice size S = nbytes <= 12 MiB)
    // For bulk S >= 1 MiB, uses Relay-First P=4 chunk pipelining: sends s0/s1 FIRST so Hop 2
    // overlaps completely behind local slice S!
    bool tp4_rs4(int slot, size_t S) {
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const size_t s1 = S - s0;
        if (S >= 1048576ULL && s1 >= 524288ULL) {
            constexpr int P = 4;
            size_t off0[P], len0[P], off1[P], len1[P];
            const size_t c0 = (s0 / P) & ~63ULL;
            const size_t c1 = (s1 / P) & ~63ULL;
            for (int p = 0; p < P; ++p) {
                off0[p] = static_cast<size_t>(p) * c0;
                len0[p] = (p + 1 < P) ? c0 : (s0 - off0[p]);
                off1[p] = static_cast<size_t>(p) * c1;
                len1[p] = (p + 1 < P) ? c1 : (s1 - off1[p]);
            }
            for (int p = 0; p < P; ++p) {
                if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, S + off0[p], slot, kPeerCcw, S + off0[p], len0[p], 0u, false) ||
                    !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, S + off1[p], slot, kPeerCw,  S + off1[p], len1[p], 0u, false)) {
                    return false;
                }
            }
            if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, 0, slot, kPeerCcw, 0, S, 2u, false) ||
                !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, 0, slot, kPeerCw,  0, S, 2u, false)) {
                return false;
            }
            int rel_cw = 0, rel_ccw = 0;
            uint64_t spins = 0;
            auto t0 = std::chrono::steady_clock::time_point{};
            while (rel_cw < P || rel_ccw < P) {
                if (rel_cw < P) {
                    for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) {
                        if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) return false;
#if defined(__aarch64__)
                        asm volatile("dsb sy" ::: "memory");
#endif
                        if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, S + off0[rel_cw], slot, kPeerOpp, off0[rel_cw], len0[rel_cw], 1u, false)) {
                            return false;
                        }
                        ++rel_cw;
                    }
                }
                if (rel_ccw < P) {
                    for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) {
                        if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) return false;
#if defined(__aarch64__)
                        asm volatile("dsb sy" ::: "memory");
#endif
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, S + off1[rel_ccw], slot, kPeerOpp, s0 + off1[rel_ccw], len1[rel_ccw], 1u, false)) {
                            return false;
                        }
                        ++rel_ccw;
                    }
                }
                if ((++spins & 65535ULL) == 0ULL) {
                    auto now = std::chrono::steady_clock::now();
                    if (t0.time_since_epoch().count() == 0) t0 = now;
                    else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                        std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in pipelined tp4_rs4 (rcw=%d rccw=%d S=%zu)\n",
                                     rel_cw, rel_ccw, S);
                        return false;
                    }
                }
            }
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, S, 2u, false) ||
                !tp4_wait_hop(cw_rails,  tp4_cw_n,  S, 2u, false)) {
                return false;
            }
            for (int p = 0; p < P; ++p) {
                if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, len0[p], 1u, false) ||
                    !tp4_wait_hop(cw_rails,  tp4_cw_n,  len1[p], 1u, false)) {
                    return false;
                }
            }
            return tp4_drain_all_sends();
        }

        const size_t cw_h1  = S + s0;
        const size_t ccw_h1 = S + s1;
        if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, 0, slot, kPeerCcw, 0, cw_h1,  0u, false) ||
            !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, 0, slot, kPeerCw,  0, ccw_h1, 0u, false)) {
            return false;
        }
        bool got_ccw_h1 = false, got_cw_h1 = false;
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (!got_ccw_h1 || !got_cw_h1) {
            if (!got_ccw_h1) {
                for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, cw_h1, 0u, false)) {
                    if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, cw_h1, 0u, false)) return false;
                    got_ccw_h1 = true;
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, S, slot, kPeerOpp, 0, s0, 1u, false)) {
                        return false;
                    }
                }
            }
            if (!got_cw_h1) {
                for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(cw_rails, tp4_cw_n, ccw_h1, 0u, false)) {
                    if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, ccw_h1, 0u, false)) return false;
                    got_cw_h1 = true;
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    if (s1 > 0ULL) {
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, S, slot, kPeerOpp, s0, s1, 1u, false)) {
                            return false;
                        }
                    }
                }
            }
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm tp4] TIMEOUT in tp4_rs4 Hop 1 (S=%zu)\n", S);
                    return false;
                }
            }
        }
        if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, false)) return false;
        if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, false)) return false;
        return tp4_drain_all_sends();
    }

    // 1.5x S/link 2-hop Broadcast from arbitrary `root` -> all other ranks with opp->cw->root 0-byte backpressure ACK!
    bool tp4_bcast_root(int rank, int root, int slot, size_t S) {
        const int rel = (rank - (root & 3) + 4) & 3;
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const size_t s1 = S - s0;
        if (rel == 0) {
            if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw, slot, 0, slot, kPeerCcw, 0, S, 0u, false) ||
                !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw,  0, S, 0u, false)) {
                return false;
            }
            if (!tp4_wait_hop(cw_rails,  tp4_cw_n,  0ULL, 1u, false) ||
                !tp4_wait_hop(ccw_rails, tp4_ccw_n, 0ULL, 1u, false)) {
                return false;
            }
            return tp4_drain_all_sends();
        } else if (rel == 1) {
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, S, 0u, false)) return false;
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, 0, slot, kPeerOpp, 0, s0, 1u, false)) return false;
            // Wait for opp's 0-byte ACK on CW (proves opp has entered this op & received Hop 2!)
            if (!tp4_wait_hop(cw_rails, tp4_cw_n, 0ULL, 1u, false)) return false;
            if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        } else if (rel == 3) {
            if (!tp4_wait_hop(cw_rails, tp4_cw_n, S, 0u, false)) return false;
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            if (s1 > 0ULL) {
                if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, s0, slot, kPeerOpp, s0, s1, 1u, false)) return false;
                if (!tp4_drain_sends(ccw_rails, tp4_ccw_n)) return false;
            }
            if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCcw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        } else { // rel == 2 (opp)
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, false)) return false;
            if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, false)) return false;
            if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        }
    }
    bool tp4_bcast_r0(int rank, int slot, size_t S) { return tp4_bcast_root(rank, 0, slot, S); }

    // 1.5x S/link 2-hop Scatter from arbitrary `root` -> all other ranks (slice size S <= 12 MiB)
    bool tp4_scatter_root(int rank, int root, int slot, size_t S) {
        const int rel = (rank - (root & 3) + 4) & 3;
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const size_t s1 = S - s0;
        const size_t cw_h1  = S + s0;
        const size_t ccw_h1 = S + s1;
        if (rel == 0) {
            if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, 0, slot, kPeerCcw, 0, cw_h1,  0u, false) ||
                !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, 0, slot, kPeerCw,  0, ccw_h1, 0u, false)) {
                return false;
            }
            if (!tp4_wait_hop(cw_rails,  tp4_cw_n,  0ULL, 1u, false) ||
                !tp4_wait_hop(ccw_rails, tp4_ccw_n, 0ULL, 1u, false)) {
                return false;
            }
            return tp4_drain_all_sends();
        } else if (rel == 1) {
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, cw_h1, 0u, false)) return false;
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, S, slot, kPeerOpp, 0, s0, 1u, false)) return false;
            if (!tp4_wait_hop(cw_rails, tp4_cw_n, 0ULL, 1u, false)) return false;
            if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        } else if (rel == 3) {
            if (!tp4_wait_hop(cw_rails, tp4_cw_n, ccw_h1, 0u, false)) return false;
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            if (s1 > 0ULL) {
                if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, S, slot, kPeerOpp, s0, s1, 1u, false)) return false;
                if (!tp4_drain_sends(ccw_rails, tp4_ccw_n)) return false;
            }
            if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCcw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        } else { // rel == 2 (opp)
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, false)) return false;
            if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, false)) return false;
            if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw, 0, 0ULL, 1u, false)) return false;
            return tp4_drain_all_sends();
        }
    }

    bool tp4_exec_op(int rank, uint32_t op, int slot, size_t nbytes, uint32_t arg = 0u) {
        switch (op) {
            case kRingOpXchg:      return tp4_xchg(slot, nbytes, false);
            case kRingOpRS4:       return tp4_rs4(slot, nbytes);
            case kRingOpBcastR0:   return tp4_bcast_root(rank, static_cast<int>(arg), slot, nbytes);
            case kRingOpScatterR0: return tp4_scatter_root(rank, static_cast<int>(arg), slot, nbytes);
            default:               return false;
        }
    }

    bool raw_post(int num_rails, int slot, size_t nbytes) {
        const uint32_t s = seq++;
        const bool sig = (nbytes > 65536ULL);
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            const size_t half = (nbytes / 2) & ~63ULL;
            const size_t rem = nbytes - half;
            return rails[0].post_write_imm(slot, 0, half, s, sig) &&
                   rails[1].post_write_imm(slot, half, rem, s, sig);
        } else {
            return rails[0].post_write_imm(slot, 0, nbytes, s, sig);
        }
    }

    bool raw_wait(int num_rails, size_t nbytes) {
        const bool drain = (nbytes > 65536ULL);
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            uint64_t spins = 0;
            auto t0 = std::chrono::steady_clock::time_point{};
            while (rails[0].avail_recv_cqe <= 0 || rails[1].avail_recv_cqe <= 0 ||
                   (drain && (rails[0].pending_send_cqe > 0 || rails[1].pending_send_cqe > 0))) {
                if ((rails[0].avail_recv_cqe <= 0 || (drain && rails[0].pending_send_cqe > 0)) && !rails[0].poll_once()) return false;
                if ((rails[1].avail_recv_cqe <= 0 || (drain && rails[1].pending_send_cqe > 0)) && !rails[1].poll_once()) return false;
                if ((++spins & 65535ULL) == 0ULL) {
                    auto now = std::chrono::steady_clock::now();
                    if (t0.time_since_epoch().count() == 0) t0 = now;
                    else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                        std::fprintf(stderr, "[ds41j_comm] TIMEOUT in raw_wait (dual-rail)\n");
                        return false;
                    }
                }
            }
            --rails[0].avail_recv_cqe;
            --rails[1].avail_recv_cqe;
            if (rails[0].posted_recvs <= 16 && !rails[0].post_imm_recv_batch(16)) return false;
            if (rails[1].posted_recvs <= 16 && !rails[1].post_imm_recv_batch(16)) return false;
            return true;
        } else {
            return rails[0].wait_recv(drain);
        }
    }
#endif
    uint32_t seq = 1;
};

std::vector<std::string> detect_local_roce_devs() {
    std::vector<std::string> out;
#ifdef GLM54_HAS_IBVERBS
    auto infos = enumerate_active_roce_devs();
    out.reserve(infos.size());
    for (const auto& info : infos) out.emplace_back(info.dev_name);
#endif
    return out;
}

DirectComm::~DirectComm() { destroy(); }

bool DirectComm::init(const CommConfig& cfg, std::string* err) {
    destroy();
    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    if (world_size_ <= 1) {
        world_size_ = 1;
        rank_ = 0;
        num_rails_ = 0;
        transport_ = TransportKind::None;
        return true;
    }

    // Mode A: Single-process multi-GPU PCIe P2P (2x / 4x RTX PRO 6000)
    if (cfg.transport == TransportKind::PcieP2p || cfg.pcie_group != nullptr) {
        if (!cfg.pcie_group || !cfg.pcie_group->initialized) {
            if (err) *err = "DirectComm PcieP2p requires an initialized PcieCommGroup";
            return false;
        }
        if (world_size_ != cfg.pcie_group->world_size || rank_ < 0 || rank_ >= world_size_) {
            if (err) *err = "DirectComm PcieP2p rank/world_size mismatch";
            return false;
        }
        transport_ = TransportKind::PcieP2p;
        pcie_group_ = cfg.pcie_group;
        stats_.pcie_p2p_active = true;
        stats_.roce_active = false;
        stats_.active_rails = 0;
        return true;
    }

    // Mode C: Multi-process 4x DGX Spark Switchless 2-Hop Bidirectional ConnectX-7 RoCEv2 Ring!
    if (world_size_ == 4 && cfg.pcie_group == nullptr) {
        if (rank_ < 0 || rank_ >= 4) {
            if (err) *err = "RoceTp4 invalid rank";
            return false;
        }
        transport_ = TransportKind::RoceTp4;
        buf_bytes_ = std::max<size_t>(std::min<size_t>(cfg.max_buf_bytes, kTp4BufBytes), 4ULL << 20);
        if (cfg.max_buf_bytes == kDefaultBufBytes) buf_bytes_ = kTp4BufBytes;

        // Allocate single mapped UMA slab for CW-send[2], CCW-send[2], and Recv[2][3] (10 * 24 MiB = 240 MiB!)
        const size_t send_slab_b = buf_bytes_ * static_cast<size_t>(kTp4Slots * 2);
        const size_t recv_slab_b = buf_bytes_ * static_cast<size_t>(kTp4Slots * kTp4Peers);
        void *h_send_slab = nullptr, *d_send_slab = nullptr;
        void *h_recv_slab = nullptr, *d_recv_slab = nullptr;
        if (cudaHostAlloc(&h_send_slab, send_slab_b, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&h_recv_slab, recv_slab_b, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_send_slab, h_send_slab, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_recv_slab, h_recv_slab, 0) != cudaSuccess ||
            cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess) {
            if (h_send_slab) cudaFreeHost(h_send_slab);
            if (h_recv_slab) cudaFreeHost(h_recv_slab);
            if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = nullptr; d_ring_ctrl_ = nullptr; }
            if (err) *err = "cudaHostAlloc RoceTp4 staging slab failed";
            destroy();
            return false;
        }
        std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        ring_active_ = false;
        for (int s = 0; s < kTp4Slots; ++s) {
            const size_t off_cw  = static_cast<size_t>(s) * buf_bytes_;
            const size_t off_ccw = static_cast<size_t>(kTp4Slots + s) * buf_bytes_;
            h_send_[s]         = static_cast<uint8_t*>(h_send_slab) + off_cw;
            d_send_[s]         = static_cast<uint8_t*>(d_send_slab) + off_cw;
            h_tp4_send_ccw_[s] = static_cast<uint8_t*>(h_send_slab) + off_ccw;
            d_tp4_send_ccw_[s] = static_cast<uint8_t*>(d_send_slab) + off_ccw;
            std::memset(h_send_[s], 0, 4096);
            std::memset(h_tp4_send_ccw_[s], 0, 4096);
            for (int p = 0; p < kTp4Peers; ++p) {
                const size_t roff = static_cast<size_t>(s * kTp4Peers + p) * buf_bytes_;
                h_tp4_recv_[s][p] = static_cast<uint8_t*>(h_recv_slab) + roff;
                d_tp4_recv_[s][p] = static_cast<uint8_t*>(d_recv_slab) + roff;
                std::memset(h_tp4_recv_[s][p], 0, 4096);
                std::memset(static_cast<uint8_t*>(h_tp4_recv_[s][p]) + (buf_bytes_ - 256ULL), 0, 256);
            }
            h_recv_[s] = h_tp4_recv_[s][0];
            d_recv_[s] = d_tp4_recv_[s][0];
        }
        for (int s = 0; s < kRoceSlots; ++s) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                if (err) *err = "cudaEventCreateWithFlags failed";
                destroy();
                return false;
            }
            pipe_ev_[s] = ev;
        }
        for (int s = 0; s < kCommSlots; ++s) {
            if (cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
                if (err) *err = "cudaHostAlloc small send failed";
                destroy();
                return false;
            }
            std::memset(h_small_send_[s], 0, kRoceSmallBytes);
            for (int p = 0; p < kTp4Peers; ++p) {
                if (cudaHostAlloc(&h_tp4_small_recv_[s][p], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
                    if (err) *err = "cudaHostAlloc tp4 small recv failed";
                    destroy();
                    return false;
                }
                std::memset(h_tp4_small_recv_[s][p], 0, kRoceSmallBytes);
            }
        }

        const std::string r0_ip = !cfg.all_peer_ips.empty() ? cfg.all_peer_ips[0] : cfg.peer_ip;
        impl_ = new Impl();
        impl_->guard.start(rank_);
        if (!tcp_bootstrap_tp4(rank_, r0_ip, cfg.tcp_port, impl_->tp4_fds, impl_->guard, err)) {
            destroy();
            return false;
        }

#ifdef GLM54_HAS_IBVERBS
        // 1. Discover all 4 ranks' active RoCE HCAs and auto-pair CW ((r+1)&3) & CCW ((r+3)&3) subnets!
        constexpr int kMaxWireDevs = 16;
        struct RoceWireList {
            uint32_t count;
            RoceDevInfo items[kMaxWireDevs];
        };
        auto loc_infos = enumerate_active_roce_devs();
        RoceWireList loc_w{};
        RoceWireList all_w[kMaxWorld]{};
        loc_w.count = static_cast<uint32_t>(std::min<size_t>(loc_infos.size(), kMaxWireDevs));
        for (uint32_t i = 0; i < loc_w.count; ++i) loc_w.items[i] = loc_infos[i];
        if (!allgather_small(&loc_w, all_w, sizeof(RoceWireList))) {
            if (err) *err = "RoceTp4 TCP subnet discovery allgather failed";
            destroy();
            return false;
        }

        const int cw_rank  = (rank_ + 1) & 3;
        const int ccw_rank = (rank_ + 3) & 3;
        auto pair_with_peer = [&](int peer_r, const char* tag) -> std::vector<std::string> {
            struct MP { uint32_t net24; std::string loc; std::string rem; };
            std::vector<MP> matched;
            const auto& pw = all_w[peer_r];
            for (uint32_t i = 0; i < loc_w.count; ++i) {
                if (loc_w.items[i].ipv4_net24 == 0u) continue;
                for (uint32_t j = 0; j < pw.count && j < kMaxWireDevs; ++j) {
                    if (pw.items[j].ipv4_net24 == loc_w.items[i].ipv4_net24 &&
                        pw.items[j].ipv4_addr != loc_w.items[i].ipv4_addr) {
                        matched.push_back({loc_w.items[i].ipv4_net24, loc_w.items[i].dev_name, pw.items[j].dev_name});
                        break;
                    }
                }
            }
            std::sort(matched.begin(), matched.end(), [](const MP& a, const MP& b) { return a.net24 < b.net24; });
            std::vector<std::string> res;
            for (const auto& m : matched) {
                if (static_cast<int>(res.size()) >= kMaxRails) break;
                res.push_back(m.loc);
                std::fprintf(stderr, "[ds41j_comm r=%d] Auto-paired %s->r%d rail %zu: %s <-> %s (%u.%u.%u.0/24)\n",
                             rank_, tag, peer_r, res.size() - 1, m.loc.c_str(), m.rem.c_str(),
                             (m.net24 >> 24) & 255u, (m.net24 >> 16) & 255u, (m.net24 >> 8) & 255u);
            }
            return res;
        };

        auto cw_devs  = pair_with_peer(cw_rank,  "CW");
        auto ccw_devs = pair_with_peer(ccw_rank, "CCW");
        if (cw_devs.empty() || ccw_devs.empty()) {
            if (err) *err = "RoceTp4 could not auto-pair CW/CCW ConnectX-7 links (check ring cabling/IPs)";
            destroy();
            return false;
        }

        // 2. Open & register QPs on CW and CCW HCAs
        void* send_cw_arr[kTp4Slots]{};
        void* send_ccw_arr[kTp4Slots]{};
        for (int s = 0; s < kTp4Slots; ++s) {
            send_cw_arr[s]  = h_send_[s];
            send_ccw_arr[s] = h_tp4_send_ccw_[s];
        }
        struct Tp4AllQpWire {
            int32_t n_cw;
            int32_t n_ccw;
            Tp4QpWireInfo cw[kMaxRails];
            Tp4QpWireInfo ccw[kMaxRails];
        };
        Tp4AllQpWire my_qp{};
        Tp4AllQpWire all_qp[kMaxWorld]{};
        for (int k = 0; k < static_cast<int>(cw_devs.size()); ++k) {
            if (!impl_->cw_rails[k].init_local(cw_devs[k], send_cw_arr, send_ccw_arr, h_tp4_recv_, buf_bytes_,
                                               h_small_send_, h_tp4_small_recv_, cfg.gid_index, rank_,
                                               static_cast<uint32_t>(k * 7 + 1))) {
                if (err) *err = "RoceTp4 CW rail init failed on " + cw_devs[k];
                destroy();
                return false;
            }
            my_qp.cw[k] = impl_->cw_rails[k].local_info;
            ++my_qp.n_cw;
        }
        for (int k = 0; k < static_cast<int>(ccw_devs.size()); ++k) {
            if (!impl_->ccw_rails[k].init_local(ccw_devs[k], send_cw_arr, send_ccw_arr, h_tp4_recv_, buf_bytes_,
                                                h_small_send_, h_tp4_small_recv_, cfg.gid_index, rank_,
                                                static_cast<uint32_t>(k * 7 + 3))) {
                if (err) *err = "RoceTp4 CCW rail init failed on " + ccw_devs[k];
                destroy();
                return false;
            }
            my_qp.ccw[k] = impl_->ccw_rails[k].local_info;
            ++my_qp.n_ccw;
        }

        if (!allgather_small(&my_qp, all_qp, sizeof(Tp4AllQpWire))) {
            if (err) *err = "RoceTp4 QP wire allgather failed";
            destroy();
            return false;
        }

        // Agree on identical symmetric rail count per link (1 or 2) across the ring
        const int cw_n  = std::min(my_qp.n_cw,  all_qp[cw_rank].n_ccw);
        const int ccw_n = std::min(my_qp.n_ccw, all_qp[ccw_rank].n_cw);
        if (cw_n <= 0 || ccw_n <= 0) {
            if (err) *err = "RoceTp4 asymmetric link count (0 active rails on a ring edge)";
            destroy();
            return false;
        }
        for (int k = 0; k < cw_n; ++k) {
            if (!impl_->cw_rails[k].connect_remote(all_qp[cw_rank].ccw[k], cfg.traffic_class)) {
                if (err) *err = "RoceTp4 CW connect_remote failed on " + cw_devs[k];
                destroy();
                return false;
            }
        }
        for (int k = 0; k < ccw_n; ++k) {
            if (!impl_->ccw_rails[k].connect_remote(all_qp[ccw_rank].cw[k], cfg.traffic_class)) {
                if (err) *err = "RoceTp4 CCW connect_remote failed on " + ccw_devs[k];
                destroy();
                return false;
            }
        }
        impl_->tp4_cw_n  = cw_n;
        impl_->tp4_ccw_n = ccw_n;
        impl_->tp4_buf_bytes = buf_bytes_;
        for (int s = 0; s < kTp4Slots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                impl_->tp4_recv_ptrs[s][p] = h_tp4_recv_[s][p];
            }
        }
        num_rails_       = std::min(cw_n, ccw_n);
        stats_.active_rails = cw_n + ccw_n; // total active 200GbE ports on this Spark (4 = 800 Gbps!)
        stats_.roce_active  = true;

        if (!tcp_barrier()) {
            if (err) *err = "RoceTp4 pre-RDMA barrier failed";
            destroy();
            return false;
        }

        // 3. Startup RDMA 2-hop self-test (small + dual-rail bulk + RS4 + BcastR0 + ScatterR0!)
        {
            const uint32_t tag = 0xA0000000u + static_cast<uint32_t>(rank_) * 0x1111u;
            std::memset(h_send_[0], 0, 131072);
            std::memset(h_send_[1], 0, 131072);
            for (size_t i = 0; i < 131072 / 4; ++i) {
                const uint32_t v = tag ^ static_cast<uint32_t>(i);
                reinterpret_cast<uint32_t*>(h_send_[0])[i] = v;
                reinterpret_cast<uint32_t*>(h_send_[1])[i] = v;
            }
            if (!impl_->tp4_xchg(0, 64, false) || !impl_->tp4_xchg(1, 131072, false)) {
                if (err) *err = "RoceTp4 startup 2-hop AllGather self-test failed";
                destroy();
                return false;
            }
            const int peer_ranks[3] = {(rank_ + 1) & 3, (rank_ + 3) & 3, (rank_ + 2) & 3};
            for (int p = 0; p < 3; ++p) {
                const uint32_t exp_tag = 0xA0000000u + static_cast<uint32_t>(peer_ranks[p]) * 0x1111u;
                const uint32_t* rp0 = reinterpret_cast<const uint32_t*>(h_tp4_recv_[0][p]);
                const uint32_t* rp1 = reinterpret_cast<const uint32_t*>(h_tp4_recv_[1][p]);
                if (rp0[0] != exp_tag || rp0[15] != (exp_tag ^ 15u) ||
                    rp1[0] != exp_tag || rp1[16383] != (exp_tag ^ 16383u) || rp1[32767] != (exp_tag ^ 32767u)) {
                    if (err) *err = "RoceTp4 startup 2-hop data integrity verification failed";
                    destroy();
                    return false;
                }
            }
            if (!impl_->tp4_drain_all_sends() ||
                !impl_->tp4_bcast_r0(rank_, 0, 65536) || !impl_->tp4_rs4(1, 65536)) {
                if (err) *err = "RoceTp4 startup BcastR0/RS4 self-test failed";
                destroy();
                return false;
            }
        }
        tcp_barrier();

        // Wave G6c.5: Negotiate RDMA inline step-control mailbox across all 4 ranks (~2 us vs ~150 us TCP!)
        {
            const char* e = std::getenv("GLM54_CTRL_RDMA");
            uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u;
            uint32_t all_m[kMaxWorld]{};
            if (!allgather_small(&mine, all_m, sizeof(mine))) {
                if (err) *err = "RoceTp4 control transport agreement failed";
                destroy();
                return false;
            }
            ctrl_rdma_ = (all_m[0] && all_m[1] && all_m[2] && all_m[3]);
        }

        // Allocate device-resident 2-word barrier {arrive_cnt, gen} for 1-launch Multi-CTA Small-M collectives
        if (cudaMalloc(&d_ring_bar_, 2ULL * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_ring_bar_, 0, 2ULL * sizeof(uint32_t)) != cudaSuccess) {
            if (err) *err = "RoceTp4 d_ring_bar_ allocation failed";
            destroy();
            return false;
        }

        // 4. Start pinned host-proxy 4-node 2-hop RoCE ring thread (enables full CUDA Graphs on 4x Spark!)
        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        const int my_r = rank_;
        impl_->proxy_th = std::thread([this, ctrl, my_r]() {
            cpu_set_t avail;
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                for (int cpu : {6, 5, 16, 15, 4}) {
                    if (CPU_ISSET(cpu, &avail)) {
                        cpu_set_t pin;
                        CPU_ZERO(&pin);
                        CPU_SET(cpu, &pin);
                        pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                        break;
                    }
                }
            }
            uint64_t cur_seq = 0;
            uint32_t idle_spins = 0;
            auto last_active = std::chrono::steady_clock::now();
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t slot   = ctrl->gpu_slot;
                    const uint32_t nbytes = ctrl->gpu_nbytes;
                    const uint32_t op     = ctrl->gpu_op;
                    const uint32_t arg    = ctrl->gpu_arg;
                    bool ok = impl_->tp4_exec_op(my_r, op, static_cast<int>(slot), static_cast<size_t>(nbytes), arg);
                    tp4_dma_fence();
                    if (!ok) {
                        __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE);
                        impl_->guard.fatal("tp4 proxy exchange failed");
                        break;
                    }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle_spins = 0;
                } else {
                    if (++idle_spins >= 4096u) {
                        if (idle_spins == 4096u) {
                            last_active = std::chrono::steady_clock::now();
                        } else if ((idle_spins & 4095u) == 0u) {
                            auto now = std::chrono::steady_clock::now();
                            auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_active).count();
                            if (idle_us > 50000) ::usleep(50);
                        }
                        cpu_relax();
                    } else if (idle_spins > 1024u) {
                        cpu_relax();
                    }
                }
            }
        });
        ring_active_ = true;
#else
        if (err) *err = "RoceTp4 requires libibverbs (GLM54_HAS_IBVERBS)";
        destroy();
        return false;
#endif
        impl_->guard.ready();
        std::printf("[ds41j_comm] Rank %d/4 RoceTp4 Switchless 2-Hop Ring READY (CW=%d + CCW=%d rails = %d00Gbps, ring=%d, ctrl_rdma=%d, %zu MiB x %d)\n",
                    rank_, impl_->tp4_cw_n, impl_->tp4_ccw_n, (impl_->tp4_cw_n + impl_->tp4_ccw_n) * 2,
                    (int)ring_active_, (int)ctrl_rdma_, buf_bytes_ >> 20, kTp4Slots);
        std::fflush(stdout);
        return true;
    }

    // Mode B: Multi-process 2x DGX Spark ConnectX-7 RoCEv2 (or TCP fallback)
    if (world_size_ != 2 || (rank_ != 0 && rank_ != 1)) {
        if (err) *err = "RoCEv2 DirectComm supports world_size in {1, 2, 4}";
        return false;
    }
    transport_ = TransportKind::RoceTp2;

    buf_bytes_ = std::max<size_t>(cfg.max_buf_bytes, 4ULL << 20);
    const size_t total_slab = buf_bytes_ * static_cast<size_t>(kRoceSlots);
    void *h_send_slab = nullptr, *h_recv_slab = nullptr, *d_send_slab = nullptr, *d_recv_slab = nullptr;
    if (cudaHostAlloc(&h_send_slab, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&h_recv_slab, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_send_slab, h_send_slab, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_recv_slab, h_recv_slab, 0) != cudaSuccess ||
        cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess) {
        if (h_send_slab) cudaFreeHost(h_send_slab);
        if (h_recv_slab) cudaFreeHost(h_recv_slab);
        if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = nullptr; d_ring_ctrl_ = nullptr; }
        if (err) *err = "cudaHostAlloc RoCE staging slab failed";
        destroy();
        return false;
    }
    std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
    ring_expected_seq_ = 0;
    capture_ring_ops_  = 0;
    ring_active_ = false;
    for (int s = 0; s < kRoceSlots; ++s) {
        const size_t off = static_cast<size_t>(s) * buf_bytes_;
        h_send_[s] = static_cast<uint8_t*>(h_send_slab) + off;
        h_recv_[s] = static_cast<uint8_t*>(h_recv_slab) + off;
        d_send_[s] = static_cast<uint8_t*>(d_send_slab) + off;
        d_recv_[s] = static_cast<uint8_t*>(d_recv_slab) + off;
        std::memset(h_send_[s], 0, 4096);
        std::memset(h_recv_[s], 0, 4096);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            if (err) *err = "cudaEventCreateWithFlags failed";
            destroy();
            return false;
        }
        pipe_ev_[s] = ev;
    }
    for (int s = 0; s < kCommSlots; ++s) {
        if (cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&h_small_recv_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
            if (err) *err = "cudaHostAlloc small staging failed";
            destroy();
            return false;
        }
        std::memset(h_small_send_[s], 0, kRoceSmallBytes);
        std::memset(h_small_recv_[s], 0, kRoceSmallBytes);
    }

    impl_ = new Impl();
    impl_->tcp_fd = tcp_bootstrap_connect(rank_, cfg.peer_ip, cfg.tcp_port, err);
    if (impl_->tcp_fd < 0) {
        destroy();
        return false;
    }

#ifdef GLM54_HAS_IBVERBS
    std::vector<std::string> devs = cfg.ib_devs;
    if (devs.empty()) {
        // Automatic IPv4 /24 subnet pairing across ranks (handles crossed f0<->f1 ring cabling automatically!)
        constexpr int kMaxWireDevs = 16;
        struct RoceWireList {
            uint32_t count;
            RoceDevInfo items[kMaxWireDevs];
        };
        auto loc_infos = enumerate_active_roce_devs();
        RoceWireList loc_w{}, rem_w{};
        loc_w.count = static_cast<uint32_t>(std::min<size_t>(loc_infos.size(), kMaxWireDevs));
        for (uint32_t i = 0; i < loc_w.count; ++i) loc_w.items[i] = loc_infos[i];
        if (!exchange_small(&loc_w, &rem_w, sizeof(RoceWireList))) {
            if (err) *err = "TCP RoCE subnet discovery exchange failed";
            destroy();
            return false;
        }
        struct MatchedPair { uint32_t net24; std::string local_dev; std::string remote_dev; };
        std::vector<MatchedPair> matched;
        for (uint32_t i = 0; i < loc_w.count; ++i) {
            if (loc_w.items[i].ipv4_net24 == 0u) continue;
            for (uint32_t j = 0; j < rem_w.count && j < kMaxWireDevs; ++j) {
                if (rem_w.items[j].ipv4_net24 == loc_w.items[i].ipv4_net24 &&
                    rem_w.items[j].ipv4_addr != loc_w.items[i].ipv4_addr) {
                    matched.push_back({loc_w.items[i].ipv4_net24, loc_w.items[i].dev_name, rem_w.items[j].dev_name});
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(), [](const MatchedPair& a, const MatchedPair& b) {
            return a.net24 < b.net24;
        });
        for (const auto& m : matched) {
            if (static_cast<int>(devs.size()) >= kMaxRails) break;
            devs.push_back(m.local_dev);
            std::fprintf(stderr, "[ds41j_comm r=%d] Auto-paired RoCE rail %zu: local=%s <-> remote=%s (%u.%u.%u.0/24)\n",
                         rank_, devs.size() - 1, m.local_dev.c_str(), m.remote_dev.c_str(),
                         (m.net24 >> 24) & 255u, (m.net24 >> 16) & 255u, (m.net24 >> 8) & 255u);
        }
        if (devs.empty()) {
            for (const auto& info : loc_infos) devs.emplace_back(info.dev_name);
        }
    }
    if (static_cast<int>(devs.size()) > kMaxRails) devs.resize(kMaxRails);

    uint32_t local_n = static_cast<uint32_t>(devs.size());
    uint32_t remote_n = 0;
    if (!exchange_small(&local_n, &remote_n, sizeof(uint32_t))) {
        if (err) *err = "TCP rail-count exchange failed";
        destroy();
        return false;
    }
    int n_try = std::min<int>(static_cast<int>(local_n), static_cast<int>(remote_n));
    int active = 0;
    for (int r = 0; r < n_try; ++r) {
        if (!impl_->rails[active].init_local(devs[r], h_send_, h_recv_, buf_bytes_,
                                             h_small_send_, h_small_recv_, cfg.gid_index, rank_)) {
            impl_->rails[active].destroy();
            continue;
        }
        QpWireInfo rem{};
        if (!exchange_small(&impl_->rails[active].local_info, &rem, sizeof(QpWireInfo))) {
            if (err) *err = "TCP QpWireInfo exchange failed";
            destroy();
            return false;
        }
        if (!impl_->rails[active].connect_remote(rem, cfg.traffic_class)) {
            impl_->rails[active].destroy();
            if (err) *err = "ibv_modify_qp RTR/RTS failed on " + devs[r];
            destroy();
            return false;
        }
        ++active;
    }
    int peer_active = 0;
    if (!exchange_small(&active, &peer_active, sizeof(int))) {
        if (err) *err = "TCP active-rail consensus failed";
        destroy();
        return false;
    }
    num_rails_ = std::min(active, peer_active);
    stats_.active_rails = num_rails_;
    stats_.roce_active = (num_rails_ > 0);

    if (!tcp_barrier()) {
        if (err) *err = "Pre-RDMA TCP barrier failed";
        destroy();
        return false;
    }

    if (num_rails_ > 0) {
        if (!rdma_exchange_pinned(0, 64)) {
            if (err) *err = "Initial RoCEv2 RDMA ping-pong test failed";
            destroy();
            return false;
        }
        if (num_rails_ == 2) {
            if (!rdma_exchange_pinned(1, 131072)) {
                if (err) *err = "Dual-rail RoCEv2 RDMA test failed";
                destroy();
                return false;
            }
        }
    }
    tcp_barrier();

    // Decode-step control over RDMA only if both ranks want it (GLM54_CTRL_RDMA=0 on either one: TCP for both).
    if (num_rails_ > 0) {
        const char* e = std::getenv("GLM54_CTRL_RDMA");
        uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u, theirs = 0u;
        if (!exchange_small(&mine, &theirs, sizeof(mine))) {
            if (err) *err = "control transport agreement failed";
            destroy();
            return false;
        }
        ctrl_rdma_ = (mine != 0u && theirs != 0u);
        if (mine != theirs) std::fprintf(stderr, "[ds41j_comm r=%d] GLM54_CTRL_RDMA differs between ranks: TCP control on both\n", rank_);
    }

    // Start pinned host-proxy RoCE ring thread (default ON on RoCE TP=2 -> unlocks 11-seg CUDA Graphs!)
    const bool want_ring = []() {
        const char* e = std::getenv("GLM54_ROCE_RING");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    if (num_rails_ > 0 && want_ring && h_ring_ctrl_ != nullptr) {
        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        const int nr = num_rails_;
        impl_->proxy_th = std::thread([this, ctrl, nr]() {
            cpu_set_t avail;
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                for (int cpu : {6, 5, 16, 15, 4}) {
                    if (CPU_ISSET(cpu, &avail)) {
                        cpu_set_t pin;
                        CPU_ZERO(&pin);
                        CPU_SET(cpu, &pin);
                        pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                        break;
                    }
                }
            }
            uint64_t cur_seq = 0;
            uint32_t idle_spins = 0;
            auto last_active = std::chrono::steady_clock::now();
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t slot   = ctrl->gpu_slot;
                    const uint32_t nbytes = ctrl->gpu_nbytes;
                    bool ok = impl_->raw_post(nr, static_cast<int>(slot), static_cast<size_t>(nbytes)) &&
                              impl_->raw_wait(nr, static_cast<size_t>(nbytes));
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    if (!ok) {
                        __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE);
                        break;
                    }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle_spins = 0;
                } else {
                    if (++idle_spins >= 4096u) {
                        if (idle_spins == 4096u) {
                            last_active = std::chrono::steady_clock::now();
                        } else if ((idle_spins & 4095u) == 0u) {
                            auto now = std::chrono::steady_clock::now();
                            auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_active).count();
                            if (idle_us > 50000) {
                                ::usleep(50);
                            }
                        }
                    }
                    cpu_relax();
                }
            }
        });
        ring_active_ = true;
    }
#else
    num_rails_ = 0;
    stats_.active_rails = 0;
    stats_.roce_active = false;
    tcp_barrier();
#endif
    impl_->watch_peer(rank_);
    std::printf("[ds41j_comm] Rank %d/2 RoCEv2 READY (%d rails, dual>=%zuKiB, ring=%d, %zu MiB x %d)\n",
                rank_, num_rails_, static_cast<size_t>(16), (int)ring_active_, buf_bytes_ >> 20, kRoceSlots);
    std::fflush(stdout);
    return true;
}

void DirectComm::check_tp4_fault() {
    if (!is_roce_tp4() || !impl_ || !h_ring_ctrl_) return;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    if (__atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE)) impl_->guard.fatal("ring fault before reply");
}

void DirectComm::loading_tp4(bool loading) {
    if (!is_roce_tp4() || !impl_) return;
    if (loading) impl_->guard.load_phase();
    else impl_->guard.ready();
}

void DirectComm::orderly_shutdown(uint32_t opcode) {
    const bool tp4 = is_roce_tp4();
    if (!tp4) expect_close();
    if (rank_ == 0) bcast_ctrl(&opcode, sizeof(opcode));
    if (tp4) {
        tcp_barrier();
        expect_close();
    }
}

void DirectComm::expect_close() {
    if (impl_ && is_roce_tp4()) impl_->guard.stop();
    if (impl_) impl_->stop_watch();
}

void DirectComm::destroy() {
    if (impl_) {
        if (is_roce_tp4()) impl_->guard.stop();
        impl_->stop_watch();
#ifdef GLM54_HAS_IBVERBS
        impl_->proxy_stop.store(true, std::memory_order_release);
        if (impl_->proxy_th.joinable()) impl_->proxy_th.join();
        ring_active_ = false;
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        for (int r = 0; r < kMaxRails; ++r) {
            impl_->rails[r].destroy();
            impl_->cw_rails[r].destroy();
            impl_->ccw_rails[r].destroy();
        }
        impl_->tp4_cw_n = impl_->tp4_ccw_n = 0;
#endif
        if (impl_->tcp_fd >= 0) { ::close(impl_->tcp_fd); impl_->tcp_fd = -1; }
        for (int i = 0; i < kMaxWorld; ++i) {
            if (impl_->tp4_fds[i] >= 0) { ::close(impl_->tp4_fds[i]); impl_->tp4_fds[i] = -1; }
        }
        delete impl_;
        impl_ = nullptr;
    }
    if (d_ring_bar_) {
        cudaFree(d_ring_bar_);
        d_ring_bar_ = nullptr;
    }
    if (h_ring_ctrl_) {
        cudaFreeHost(h_ring_ctrl_);
        h_ring_ctrl_ = nullptr;
        d_ring_ctrl_ = nullptr;
    }
    for (int s = 0; s < kRoceSlots; ++s) {
        if (pipe_ev_[s]) { cudaEventDestroy(static_cast<cudaEvent_t>(pipe_ev_[s])); pipe_ev_[s] = nullptr; }
    }
    if (h_send_[0]) cudaFreeHost(h_send_[0]);
    if (h_recv_[0]) cudaFreeHost(h_recv_[0]);
    for (int s = 0; s < kRoceSlots; ++s) {
        h_send_[s] = nullptr; h_recv_[s] = nullptr;
        d_send_[s] = nullptr; d_recv_[s] = nullptr;
    }
    for (int s = 0; s < kTp4Slots; ++s) {
        h_tp4_send_ccw_[s] = nullptr;
        d_tp4_send_ccw_[s] = nullptr;
        for (int p = 0; p < kTp4Peers; ++p) {
            h_tp4_recv_[s][p] = nullptr;
            d_tp4_recv_[s][p] = nullptr;
        }
    }
    for (int s = 0; s < kCommSlots; ++s) {
        if (h_small_send_[s]) { cudaFreeHost(h_small_send_[s]); h_small_send_[s] = nullptr; }
        if (h_small_recv_[s]) { cudaFreeHost(h_small_recv_[s]); h_small_recv_[s] = nullptr; }
        for (int p = 0; p < kTp4Peers; ++p) {
            if (h_tp4_small_recv_[s][p]) { cudaFreeHost(h_tp4_small_recv_[s][p]); h_tp4_small_recv_[s][p] = nullptr; }
        }
    }
    pcie_group_ = nullptr;
    transport_ = TransportKind::None;
    num_rails_ = 0;
    world_size_ = 1;
}

bool DirectComm::tcp_send_all(const void* buf, size_t nbytes) {
    return impl_ && impl_->tcp_fd >= 0 && send_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::tcp_recv_all(void* buf, size_t nbytes) {
    return impl_ && impl_->tcp_fd >= 0 && recv_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::exchange_small(const void* send_buf, void* recv_buf, size_t nbytes) {
    if (world_size_ <= 1) {
        if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, nbytes);
        return true;
    }
    if (is_pcie_p2p()) {
        std::vector<uint8_t> all(static_cast<size_t>(world_size_) * nbytes);
        if (!pcie_group_->host_allgather_small(rank_, send_buf, all.data(), nbytes)) return false;
        const int peer = (rank_ + 1) % world_size_;
        std::memcpy(recv_buf, all.data() + static_cast<size_t>(peer) * nbytes, nbytes);
        return true;
    }
#ifdef GLM54_HAS_IBVERBS
    if (num_rails_ > 0 && nbytes > 0 && nbytes <= kMboxOff) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const int sslot = small_slot_;
        small_slot_ ^= 1;
        std::memcpy(h_small_send_[sslot], send_buf, nbytes);
        const uint32_t seq = impl_->seq++;
        if (!impl_->rails[0].post_write_imm_small(sslot, nbytes, seq) ||
            !impl_->rails[0].wait_recv()) {
            return false;
        }
        std::memcpy(recv_buf, h_small_recv_[sslot], nbytes);
        return true;
    }
#endif
    if (rank_ == 0) {
        return tcp_send_all(send_buf, nbytes) && tcp_recv_all(recv_buf, nbytes);
    } else {
        return tcp_recv_all(recv_buf, nbytes) && tcp_send_all(send_buf, nbytes);
    }
}

bool DirectComm::allgather_small(const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (world_size_ <= 1) {
        if (send_buf != recv_all_buf && nbytes > 0) std::memcpy(recv_all_buf, send_buf, nbytes);
        return true;
    }
    if (is_pcie_p2p()) {
        return pcie_group_->host_allgather_small(rank_, send_buf, recv_all_buf, nbytes);
    }
    if (is_roce_tp4()) {
        uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
#ifdef GLM54_HAS_IBVERBS
        if (impl_ && impl_->tp4_cw_n > 0 && impl_->tp4_ccw_n > 0 && nbytes > 0 && nbytes <= kMboxOff) {
            if (ring_active_ && !ring_wait_idle()) return false;
            const int sslot = small_slot_;
            small_slot_ ^= 1;
            std::memcpy(h_small_send_[sslot], send_buf, nbytes);
            if (!impl_->tp4_xchg(sslot, nbytes, true)) return false;
            std::memcpy(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 1) & 3) * nbytes, h_tp4_small_recv_[sslot][kPeerCw],  nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 3) & 3) * nbytes, h_tp4_small_recv_[sslot][kPeerCcw], nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 2) & 3) * nbytes, h_tp4_small_recv_[sslot][kPeerOpp], nbytes);
            return true;
        }
#endif
        // Bootstrap / >64 KiB TCP star gather -> broadcast (bounded by Tp4Guard, PR #46)
        if (!impl_) return false;
        auto& guard = impl_->guard;
        guard.begin(rank_ ? 1u : 14u);
        if (rank_ == 0) {
            std::memmove(dst, send_buf, nbytes);
            pollfd fds[kMaxWorld]{};
            size_t used[kMaxWorld]{};
            for (int r = 1; r < 4; ++r) fds[r] = {impl_->tp4_fds[r], POLLIN, 0};
            unsigned spins = 0;
            for (int left = 3; left > 0;) {
                int rc = ::poll(fds + 1, 3, ++spins < 128 ? 0 : -1);
                if (rc == 0) { cpu_relax(); continue; }
                if (rc < 0 && errno == EINTR) continue;
                if (rc < 0) guard.fatal("gather poll");
                for (int r = 1; r < 4; ++r) {
                    if (!fds[r].revents) continue;
                    const ssize_t n = ::recv(fds[r].fd, dst + static_cast<size_t>(r) * nbytes + used[r], nbytes - used[r], MSG_DONTWAIT);
                    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                    if (n <= 0) guard.fatal("gather read", 1u << r);
                    used[r] += static_cast<size_t>(n);
                    if (used[r] == nbytes) {
                        fds[r].fd = -1;
                        guard.received(r);
                        --left;
                    }
                }
            }
            for (int r = 1; r < 4; ++r) {
                if (!send_exact(impl_->tp4_fds[r], dst, 4ULL * nbytes)) guard.fatal("gather write", 1u << r);
            }
        } else {
            if (!send_exact(impl_->tp4_fds[0], send_buf, nbytes) ||
                !recv_exact(impl_->tp4_fds[0], dst, 4ULL * nbytes)) {
                guard.fatal("gather head lost", 1u);
            }
        }
        guard.end();
        return true;
    }
    // RoCEv2 TP=2 fallback
    uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
    std::memcpy(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
    return exchange_small(send_buf, dst + static_cast<size_t>(rank_ ^ 1) * nbytes, nbytes);
}

bool DirectComm::bcast_ctrl(void* buf, size_t nbytes) {
    if (world_size_ <= 1) return true;
    if (is_pcie_p2p()) {
        return pcie_group_->host_bcast_ctrl(rank_, buf, nbytes);
    }
    if (is_roce_tp4()) {
        if (!impl_) return false;
        ++ctrl_tcp_;
        auto& guard = impl_->guard;
        guard.begin(rank_ ? 1u : 14u);
        if (mbox_on()) {
            if (rank_ == 0) {
                const uint64_t w = mbox_seq_;
                for (int r = 1; r < 4; ++r) {
                    if (!send_exact(impl_->tp4_fds[r], &w, sizeof(w)) ||
                        !send_exact(impl_->tp4_fds[r], buf, nbytes)) guard.fatal("control write", 1u << r);
                }
                guard.end();
                return true;
            }
            uint64_t w = 0;
            if (wm_pending_) { w = wm_; wm_pending_ = false; }
            else if (!recv_exact(impl_->tp4_fds[0], &w, sizeof(w))) guard.fatal("control read", 1u);
            if (w != mbox_seq_) {
                std::fprintf(stderr, "[ds41j_comm r=%d] tp4 control order lost: TCP message after mailbox %llu, at %llu here\n",
                             rank_, (unsigned long long)w, (unsigned long long)mbox_seq_);
                guard.fatal("control order lost", 1u);
            }
            if (!recv_exact(impl_->tp4_fds[0], buf, nbytes)) guard.fatal("control read", 1u);
            guard.end();
            return true;
        }
        if (rank_ == 0) {
            for (int r = 1; r < 4; ++r) {
                if (!send_exact(impl_->tp4_fds[r], buf, nbytes)) guard.fatal("control write", 1u << r);
            }
            guard.end();
            return true;
        }
        if (!recv_exact(impl_->tp4_fds[0], buf, nbytes)) guard.fatal("control read", 1u);
        guard.end();
        return true;
    }
    ++ctrl_tcp_;
    if (mbox_on()) {
        // Each TCP control message carries the number of mailbox messages sent before it, so rank 1 never takes it ahead
        // of an earlier step that is still on its way over RDMA.
        if (rank_ == 0) {
            const uint64_t w = mbox_seq_;
            return tcp_send_all(&w, sizeof(w)) && tcp_send_all(buf, nbytes);
        }
        uint64_t w = 0;
        if (wm_pending_) { w = wm_; wm_pending_ = false; }
        else if (!tcp_recv_all(&w, sizeof(w))) return false;
        if (w != mbox_seq_) {
            std::fprintf(stderr, "[ds41j_comm r=%d] control order lost: TCP message after mailbox %llu, at %llu here\n",
                         rank_, (unsigned long long)w, (unsigned long long)mbox_seq_);
            return false;
        }
        return tcp_recv_all(buf, nbytes);
    }
    return (rank_ == 0) ? tcp_send_all(buf, nbytes) : tcp_recv_all(buf, nbytes);
}

bool DirectComm::mbox_on() const {
#ifdef GLM54_HAS_IBVERBS
    if (!ctrl_rdma_ || !impl_ || is_pcie_p2p()) return false;
    if (transport_ == TransportKind::RoceTp2) return num_rails_ > 0;
    if (transport_ == TransportKind::RoceTp4) return impl_->tp4_cw_n > 0 && impl_->tp4_ccw_n > 0;
    return false;
#else
    return false;
#endif
}

bool DirectComm::mbox_send(const void* buf, size_t nbytes) {
#ifdef GLM54_HAS_IBVERBS
    if (ring_active_ && !ring_wait_idle()) return false;   // the ring thread uses the same queue pair
    const size_t off = kMboxOff + (mbox_seq_ % kMboxEntries) * kMboxEntry;
    uint8_t* p = static_cast<uint8_t*>(h_small_send_[1]) + off;
    MboxHead m{mbox_seq_++, ctrl_tcp_, static_cast<uint32_t>(nbytes), 0u};
    m.sum = mbox_sum(m, static_cast<const uint8_t*>(buf));
    std::memcpy(p, &m, sizeof(m));
    std::memcpy(p + sizeof(m), buf, nbytes);
    if (is_roce_tp4()) {
        // Simultaneous 2-way inline RDMA write from Rank 0 -> Rank 1 (CW) & Rank 3 (CCW);
        // Rank 1 immediately forwards inline -> Rank 2 upon arrival (~2 us 4-node broadcast, 0 send-CQE stall!).
        const size_t wlen = sizeof(m) + nbytes;
        return impl_->cw_rails[0].post_write_small_at(1, kPeerCcw, off, wlen) &&
               impl_->ccw_rails[0].post_write_small_at(1, kPeerCw, off, wlen);
    }
    return impl_->rails[0].post_write_small_at(1, off, sizeof(m) + nbytes);
#else
    (void)buf; (void)nbytes; return false;
#endif
}

bool DirectComm::mbox_take(void* buf, size_t nbytes) {
    const size_t off = kMboxOff + (mbox_seq_ % kMboxEntries) * kMboxEntry;
    const uint8_t* p = is_roce_tp4()
        ? (static_cast<const uint8_t*>(h_tp4_small_recv_[1][(rank_ == 3) ? kPeerCw : kPeerCcw]) + off)
        : (static_cast<const uint8_t*>(h_small_recv_[1]) + off);
    if (__atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_ACQUIRE) != mbox_seq_) return false;
    uint8_t e[kMboxEntry];
    for (size_t i = 0; i < kMboxEntry; i += 8) { const uint64_t v = __atomic_load_n(reinterpret_cast<const uint64_t*>(p + i), __ATOMIC_RELAXED); std::memcpy(e + i, &v, 8); }
    MboxHead m;
    std::memcpy(&m, e, sizeof(m));
    if (m.len != nbytes || m.len > kMboxPayload || m.sum != mbox_sum(m, e + sizeof(m))) return false;   // still being written
    if (m.tcp != ctrl_tcp_) return false;                                                                // an earlier TCP message comes first
#ifdef GLM54_HAS_IBVERBS
    if (is_roce_tp4() && rank_ == 1) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const size_t wlen = sizeof(m) + nbytes;
        std::memcpy(static_cast<uint8_t*>(h_small_send_[1]) + off, e, wlen);
        if (!impl_->cw_rails[0].post_write_small_at(1, kPeerCcw, off, wlen)) {
            return false;
        }
    }
#endif
    std::memcpy(buf, e + sizeof(m), nbytes);
    ++mbox_seq_;
    return true;
}

bool DirectComm::send_step(uint32_t op) { return mbox_on() ? mbox_send(&op, sizeof(op)) : bcast_ctrl(&op, sizeof(op)); }

bool DirectComm::recv_op(uint32_t* op) {
    if (!mbox_on()) {
        if (is_roce_tp4() && impl_) {
            if (!recv_exact<true>(impl_->tp4_fds[0], op, sizeof(*op), &impl_->guard)) {
                impl_->guard.fatal("opcode read", 1u);
            }
            return true;
        }
        return bcast_ctrl(op, sizeof(*op));
    }
    const int ctrl_fd = is_roce_tp4() ? impl_->tp4_fds[0] : impl_->tcp_fd;
    const auto t0 = std::chrono::steady_clock::now();
    bool idle = false;
    for (unsigned n = 0;; ++n) {
        // A TCP message whose header has been read goes next once every mailbox message sent before it is taken.
        if (wm_pending_ && mbox_seq_ >= wm_) return bcast_ctrl(op, sizeof(*op));
        if (mbox_take(op, sizeof(*op))) return true;
        if (!wm_pending_ && (idle || (n & 15u) == 0u)) {
            // Busy for 60 ms after the last operation, then look once a millisecond.
            struct pollfd pf{ctrl_fd, POLLIN, 0};
            if (::poll(&pf, 1, idle ? 1 : 0) > 0) {
                if (is_roce_tp4() && impl_) {
                    if (!recv_exact<true>(ctrl_fd, &wm_, sizeof(wm_), &impl_->guard)) return false;
                } else {
                    if (!recv_exact(ctrl_fd, &wm_, sizeof(wm_))) return false;
                }
                wm_pending_ = true;
                continue;
            }
            if (!idle && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(60)) idle = true;
        }
        cpu_relax();
    }
}

bool DirectComm::bcast_step(void* buf, size_t nbytes) {
    if (!mbox_on() || nbytes > kMboxPayload) return bcast_ctrl(buf, nbytes);
    if (rank_ == 0) return mbox_send(buf, nbytes);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned n = 1;; ++n) {
        if (mbox_take(buf, nbytes)) return true;
        if ((n & 65535u) == 0u && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
            std::fprintf(stderr, "[ds41j_comm r=%d] TIMEOUT waiting for step message %llu\n", rank_, (unsigned long long)mbox_seq_);
            return false;
        }
        cpu_relax();
    }
}

bool DirectComm::tcp_barrier() {
    if (world_size_ <= 1) return true;
    if (is_pcie_p2p()) {
        pcie_group_->host_barrier();
        return true;
    }
    if (is_roce_tp4()) {
        if (!impl_) return false;
        uint32_t s = 0x5A5A1214u;
        auto& guard = impl_->guard;
        guard.begin(rank_ ? 1u : 14u);
        if (rank_ == 0) {
            for (int r = 1; r < 4; ++r) {
                uint32_t v = 0;
                if (!recv_exact(impl_->tp4_fds[r], &v, sizeof(v)) || v != s) guard.fatal("barrier mismatch", 1u << r);
                guard.received(r);
            }
            for (int r = 1; r < 4; ++r) {
                if (!send_exact(impl_->tp4_fds[r], &s, sizeof(s))) guard.fatal("barrier write", 1u << r);
            }
        } else {
            uint32_t v = 0;
            if (!send_exact(impl_->tp4_fds[0], &s, sizeof(s)) ||
                !recv_exact(impl_->tp4_fds[0], &v, sizeof(v)) || v != s) {
                guard.fatal("barrier head lost", 1u);
            }
        }
        guard.end();
        return true;
    }
    uint32_t s = 0x5A5A1214u, r = 0;
    const bool ok = (rank_ == 0)
        ? (tcp_send_all(&s, sizeof(s)) && tcp_recv_all(&r, sizeof(r)))
        : (tcp_recv_all(&r, sizeof(r)) && tcp_send_all(&s, sizeof(s)));
    return ok && r == s;
}

bool DirectComm::ring_wait_idle() {
    if (!ring_active_ || !h_ring_ctrl_) return true;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    const uint64_t target = ring_expected_seq_;
    auto* guard = (is_roce_tp4() && impl_) ? &impl_->guard : nullptr;
    uint64_t last = target;
    for (;;) {
        const uint64_t done = __atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE);
        if (done >= target) break;
        if (guard && done != last) {
            guard->ring_progress();
            last = done;
        }
        uint32_t flt = __atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE);
        if (flt != 0u) {
            if (guard) guard->fatal("ring idle fault");
            std::fprintf(stderr, "[ds41j_comm r=%d] ring_wait_idle FAULT=%u target=%llu dev=%llu ready=%llu done=%llu\n",
                         rank_, flt, (unsigned long long)target, (unsigned long long)ctrl->dev_seq,
                         (unsigned long long)ctrl->gpu_ready_seq, (unsigned long long)ctrl->cpu_done_seq);
            return false;
        }
        cpu_relax();
    }
    if (guard && last != target) guard->ring_drained();
    return __atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) == 0u;
}

bool DirectComm::rdma_post_pinned(int slot, size_t nbytes) {
    if (world_size_ <= 1) return true;
    if (!impl_) return false;
#ifdef GLM54_HAS_IBVERBS
    if (is_roce_tp4()) {
        if (ring_active_ && !ring_wait_idle()) return false;
        return impl_->tp4_xchg(slot & 1, nbytes, false);
    }
    if (num_rails_ == 0) {
        return (rank_ == 0)
            ? (tcp_send_all(h_send_[slot], nbytes) && tcp_recv_all(h_recv_[slot], nbytes))
            : (tcp_recv_all(h_recv_[slot], nbytes) && tcp_send_all(h_send_[slot], nbytes));
    }
    if (ring_active_ && !ring_wait_idle()) return false;
    return impl_->raw_post(num_rails_, slot, nbytes);
#else
    return exchange_small(h_send_[slot], h_recv_[slot], nbytes);
#endif
}

bool DirectComm::rdma_wait_pinned(int slot, size_t nbytes) {
    (void)slot;
    if (world_size_ <= 1) return true;
    if (!impl_) return false;
#ifdef GLM54_HAS_IBVERBS
    if (is_roce_tp4()) return true;
    if (num_rails_ == 0) return true;
    return impl_->raw_wait(num_rails_, nbytes);
#else
    return true;
#endif
}

bool DirectComm::rdma_exchange_pinned(int slot, size_t nbytes) {
    return rdma_post_pinned(slot, nbytes) && rdma_wait_pinned(slot, nbytes);
}

} // namespace glm54::comm
