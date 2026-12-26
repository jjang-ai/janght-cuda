#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hy41::comm {

// ============================================================================
// Direct 1x / 2x / 4x DGX Spark ConnectX-7 RoCEv2 Transport for Hy4.1-flash
// ============================================================================

inline constexpr int    kMaxWorld        = 4;
inline constexpr int    kMaxRails        = 2;
inline constexpr int    kRoceSlots       = 4;
inline constexpr int    kSmallSlots      = 2;
inline constexpr int    kTp4Slots        = 4;
inline constexpr int    kTp4Peers        = 3; // [0]=CW, [1]=CCW, [2]=OPP
inline constexpr size_t kDefaultBufBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr size_t kTp4BufBytes     = 20ULL * 1024ULL * 1024ULL;

enum RingOp : uint32_t {
    kRingOpXchg = 0u,
    kRingOpRS4  = 1u,
};

struct alignas(128) CommRingCtrl {
    uint64_t          dev_seq;
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    volatile uint32_t gpu_arg;
    uint8_t           pad0[96];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint8_t           pad1[116];
};
static_assert(sizeof(CommRingCtrl) == 256, "CommRingCtrl must occupy 2 disjoint 128B cache lines");

struct CommConfig {
    int rank = 0;
    int world_size = 1;                       // 1, 2, or 4
    std::string peer_ip;                      // Rank 0 / peer IP for TCP bootstrap
    std::vector<std::string> all_peer_ips;    // Rank-ordered IPs (r0..r3) for TP=4
    int tcp_port = 29740;
    std::vector<std::string> ib_devs;
    int gid_index = -1;
    size_t max_buf_bytes = kDefaultBufBytes;
};

struct CommStats {
    uint64_t allreduce_calls = 0;
    uint64_t allreduce_bytes = 0;
    int      active_rails    = 0;
    bool     roce_active     = false;
    bool     ctrl_rdma       = false;
};

class DirectComm {
public:
    DirectComm() = default;
    ~DirectComm();
    DirectComm(const DirectComm&) = delete;
    DirectComm& operator=(const DirectComm&) = delete;

    bool init(const CommConfig& cfg, std::string* err = nullptr);
    void destroy();

    int  rank() const noexcept { return rank_; }
    int  world_size() const noexcept { return world_size_; }
    bool is_distributed() const noexcept { return world_size_ > 1; }
    bool is_roce_tp4() const noexcept { return world_size_ == 4; }
    bool ring_active() const noexcept { return ring_active_; }
    bool ring_bulk_ok() const noexcept;
    void expect_close();   // a normal shutdown has begun: a peer closing is no longer a fault

    // Control plane
    bool tcp_barrier();
    bool bcast_ctrl(void* buf, size_t nbytes);
    bool bcast_from(int root, void* buf, size_t nbytes);
    bool send_step(uint32_t op);
    bool recv_op(uint32_t* op);
    bool bcast_step(void* buf, size_t nbytes);
    bool exchange_small(const void* send_buf, void* recv_buf, size_t nbytes);
    bool allgather_small(const void* send_buf, void* recv_all_buf, size_t nbytes);

    bool ring_wait_idle();
    int  next_slot() const noexcept { return next_slot_ & 3; }
    void set_next_slot(int s) noexcept { next_slot_ = s & 3; }
    void advance_slot(uint64_t n_ops) noexcept { next_slot_ = (next_slot_ + static_cast<int>(n_ops & 3ULL)) & 3; }
    void reset_capture_ring_ops() noexcept { capture_ring_ops_ = 0; }
    uint64_t take_capture_ring_ops() noexcept { uint64_t v = capture_ring_ops_; capture_ring_ops_ = 0; return v; }
    void ring_note_submitted(uint64_t n_ops) noexcept { ring_expected_seq_ += n_ops; }

    CommStats stats() const noexcept { return stats_; }

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
    // Exact rank-ordered FP32 BF16 AllReduce in-place (TP=2 & TP=4, CUDA-Graph safe!)
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // Fused [d_local + optional d_extra] + RoCEv2 AllReduce + RMSNorm(d_norm_w, eps) -> d_out [M, hidden]
    // 1-launch cooperative-barrier kernel for M=1..16; 4-chunk pipelined MXFP8/BF16 for M>16!
    void allreduce_post_norm_bf16(
        const __nv_bfloat16* d_local,
        const __nv_bfloat16* d_extra_local,
        const __nv_bfloat16* d_norm_w,
        __nv_bfloat16*       d_out,
        int                  M,
        int                  hidden,
        float                eps,
        cudaStream_t         stream);

    // CUDA-Graph-safe raw AllGather across all ranks -> d_out_all [world_size, nbytes]
    void ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream);

    // Arbitrary-size GPU-direct bulk AllGather across all ranks -> d_out_all [world_size, slice_bytes]
    void ring_allgather_bulk(const void* d_local, void* d_out_all, size_t slice_bytes, cudaStream_t stream);

    // GPU-direct right-shift: rank r sends d_send_src to (r+1)%TP and receives from (r+TP-1)%TP -> d_recv_dst
    void ring_shift_right_raw(const void* d_send_src, void* d_recv_dst, size_t nbytes, cudaStream_t stream);

    // Sequence-parallel ReduceScatter: reduces d_full_in [TP * M_loc, D] across ranks -> d_loc_out [M_loc, D]
    // Uses Block-32 MXFP8 wire compression by default (2x less wire; override HY41_DP_RS_BF16=1 for exact BF16).
    void ring_reduce_scatter_bf16(
        const __nv_bfloat16* d_full_in,
        __nv_bfloat16*       d_loc_out,
        int                  M_loc,
        int                  D,
        cudaStream_t         stream);

    // CUDA-Graph-safe GPU-direct Broadcast from `root` -> d_buf [nbytes] on all ranks
    void ring_broadcast_raw(int root, void* d_buf, size_t nbytes, cudaStream_t stream);
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int num_rails_ = 0;
    int next_slot_ = 0;
    int small_slot_ = 0;

    bool mbox_on() const;
    bool mbox_send(const void* buf, size_t nbytes);
    bool mbox_take(void* buf, size_t nbytes);
    uint64_t mbox_seq_  = 1;
    uint64_t ctrl_tcp_  = 0;
    bool     ctrl_rdma_ = false;
    bool     wm_pending_= false;
    uint64_t wm_        = 0;

    size_t buf_bytes_ = 0;
    void*  h_send_[kRoceSlots]{};
    void*  h_recv_[kRoceSlots]{};
    void*  d_send_[kRoceSlots]{};
    void*  d_recv_[kRoceSlots]{};
    void*  h_tp4_send_ccw_[kTp4Slots]{};
    void*  d_tp4_send_ccw_[kTp4Slots]{};
    void*  h_tp4_recv_[kTp4Slots][kTp4Peers]{};
    void*  d_tp4_recv_[kTp4Slots][kTp4Peers]{};
    void*  h_small_send_[kSmallSlots]{};
    void*  h_small_recv_[kSmallSlots]{};
    void*  h_tp4_small_recv_[kSmallSlots][kTp4Peers]{};
    void*  h_ring_ctrl_ = nullptr;
    void*  d_ring_ctrl_ = nullptr;
    uint32_t* d_ring_bar_ = nullptr;
    bool   ring_active_ = false;
    uint64_t ring_expected_seq_ = 0;
    uint64_t capture_ring_ops_  = 0;
    CommStats stats_{};
};

std::vector<std::string> detect_local_roce_devs();

} // namespace hy41::comm
