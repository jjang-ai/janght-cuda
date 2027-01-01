#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(MUSE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace muse::comm {

// ============================================================================
// Direct 1x / 2x / 4x DGX Spark ConnectX-7 RoCEv2 Transport
//
// Features:
//  - TP=1: zero overhead, zero background threads
//  - TP=2 (2x DGX Spark, 400GbE dual-rail):
//      * Dual-rail 200GbE ConnectX-7 RoCEv2 + lock-free TD/parent_pd + 512B inline
//      * 1-Launch Cooperative-Barrier Fused AllReduce + Sandwich Norm (M=1..16)
//      * 4-Chunk Pipelined Full-Range UE8M0 Block-32 MXFP8 Prefill AR -> Row-FP8
//      * RDMA Decode-Step Control Mailbox with TCP watermark ordering
//  - TP=4 (4x DGX Spark, Switchless 2-Hop 4x200GbE = 800 Gbps/node Ring):
//      * Automatic /24 subnet pairing for CW ((r+1)&3) & CCW ((r+3)&3) dual rails
//      * Zero-copy 2-hop relay with Relay-First P=1/2/4 pipelining & selective sig
//      * 1-Launch Cooperative-Barrier Fused 4-Rank AR + Sandwich Norm (M=1..16, 0-ULP!)
//      * 4-Chunk Pipelined Full-Range UE8M0 Block-32 MXFP8 RS4 + AG4 Prefill AR
//        (3.3x less RoCE wire traffic than raw BF16 2-hop!) -> Direct Row-FP8!
//      * 4-Rank Inline RDMA Decode-Step Control Mailbox (~2 us broadcast!)
// ============================================================================

inline constexpr int    kMaxWorld         = 4;
inline constexpr int    kMaxRails         = 2;
inline constexpr int    kRoceSlots        = 4;
inline constexpr int    kSmallSlots       = 2;
inline constexpr int    kTp4Slots         = 4;
inline constexpr int    kTp4Peers         = 3; // [0]=CW ((r+1)&3), [1]=CCW ((r+3)&3), [2]=OPP ((r+2)&3)
inline constexpr size_t kDefaultBufBytes  = 64ULL * 1024ULL * 1024ULL; // TP=2: 64 MiB/slot
inline constexpr size_t kTp4BufBytes      = 20ULL * 1024ULL * 1024ULL; // TP=4: 20 MiB/slot (4 slots x 5 bufs = 400 MiB UMA)

enum RingOp : uint32_t {
    kRingOpXchg = 0u, // TP=2 exchange, or TP=4 2-hop AllGather/AR (1.5x S/link)
    kRingOpRS4  = 1u, // TP=4 2-hop Reduce-Scatter (2.0x S/link; gpu_nbytes = slice S)
};

struct alignas(128) CommRingCtrl {
    uint64_t dev_seq;
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    volatile uint32_t gpu_arg;
    uint8_t  pad0[96];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint8_t  pad1[116];
};
static_assert(sizeof(CommRingCtrl) == 256, "CommRingCtrl must occupy 2 disjoint 128B cache lines");

struct CommConfig {
    int rank = 0;
    int world_size = 1;                       // 1, 2, or 4
    std::string peer_ip;                      // Rank 0 / peer IP for TCP bootstrap
    std::vector<std::string> all_peer_ips;    // Optional rank-ordered IPs (r0, r1, r2, r3) for TP=4
    int tcp_port = 29720;
    std::vector<std::string> ib_devs;         // Up to 2 RoCE HCAs for TP=2 (auto-paired if empty)
    int gid_index = -1;                       // -1 = auto-select RoCEv2 IPv4 GID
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
    void expect_close();
    bool alive() const;  // false once a peer has left or a transfer has failed; it does not recover

    // Control plane (RDMA mailbox for decode steps + TCP fallback with exact sequence watermark)
    bool tcp_barrier(uint32_t tag = 0x5A5A2026u);
    bool bcast_ctrl(void* buf, size_t nbytes);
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

#if defined(__CUDACC__) || defined(MUSE_WITH_CUDA)
    // Exact rank-ordered FP32 BF16 AllReduce in-place on GPU buffer (TP=2 & TP=4, CUDA-Graph safe!).
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // CUDA-Graph-safe raw byte exchange (TP=2) or rank-ordered AllGather (TP=2 & TP=4)!
    void ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream);
    void ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream);

    // Zero-copy send buffer pointer for the next RoCE op (TP=2 exact BF16 fast path)
    __nv_bfloat16* ring_send_bf16(size_t nbytes) const noexcept {
        return (world_size_ == 2 && ring_bulk_ok() && nbytes <= buf_bytes_)
            ? static_cast<__nv_bfloat16*>(d_send_[next_slot_ & 3]) : nullptr;
    }

    // Fused TP=2 / TP=4 RoCE AllReduce + Dual-Eps Sandwich Residual Norm -> Direct Row-FP8 (+ inline H32)!
    // Uses 4-chunk GPU/NIC-pipelined coalesced full-range UE8M0 Block-32 MXFP8 wire compression
    // (1.93x less traffic on TP=2, 3.3x less traffic via RS4+AG4 on TP=4; set MUSE_PREFILL_AR_BF16=1 for raw BF16).
    // When d_c0_sx & d_c0_sw are non-null, d_o_local is raw unscaled FP8 cuBLASLt c0 -> ZERO d_o DRAM!
    bool allreduce_sandwich_norm_to_fp8(
        const __nv_bfloat16* d_o_local,
        __nv_bfloat16*       d_x,
        const __nv_bfloat16* d_post_norm_w,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16*       d_next_bf16,   // used when write_fp8 == false
        void*                d_out_x_fp8,   // __nv_fp8_e4m3* [M_pad, hidden]
        float*               d_out_sx,      // [M_pad]
        int M, int M_pad, int hidden,
        float post_eps, float next_eps,
        bool next_h32, bool write_fp8,
        cudaStream_t stream,
        const float*         d_c0_sx = nullptr,
        const float*         d_c0_sw = nullptr);

    // Fused TP=2 / TP=4 RoCE AllReduce + Dual-Eps Sandwich Residual Norm + Next RMSNorm
    // (+ optional inline INT8 g64 quant OR H32+Q8!). 1-launch cooperative kernel for M=1..16 (CUDA-Graph safe!).
    void allreduce_sandwich_norm_bf16(
        const __nv_bfloat16* d_o_local,     // [M, hidden] local partial output
        __nv_bfloat16*       d_x,           // [M, hidden] residual stream (updated in-place!)
        const __nv_bfloat16* d_post_norm_w, // [hidden] post-attn or post-ff norm weight
        const __nv_bfloat16* d_next_norm_w, // [hidden] next norm weight (nullable)
        __nv_bfloat16*       d_next_out,    // [M, hidden] normalized output (nullable)
        int                  M,
        int                  hidden,
        float                post_eps,
        float                next_eps,
        cudaStream_t         stream,
        int8_t*              d_next_q8    = nullptr,
        float*               d_next_dx    = nullptr,
        float*               d_next_sx    = nullptr,
        int                  q8_gs        = 64,
        bool                 next_h32     = false);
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
    // TP=4 switchless 2-hop staging buffers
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

} // namespace muse::comm
