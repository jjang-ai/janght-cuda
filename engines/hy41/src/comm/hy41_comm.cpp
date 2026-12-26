// ============================================================================
// hy41_comm.cpp — Direct 1x / 2x / 4x DGX Spark ConnectX-7 RoCEv2 Transport
//                 with Switchless 2-Hop 800Gbps Ring, GPU-Direct Host-Proxy,
//                 & 2-Rank / 4-Rank Inline RDMA Control Mailbox
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_comm.h"
#include "hy41_config.h"
#define HY41_CUDA_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::abort(); } } while(0)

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

#ifdef HY41_HAS_IBVERBS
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

namespace hy41::comm {

namespace {

inline constexpr size_t kRoceSmallBytes   = 65536ULL;
inline constexpr size_t kMboxOff          = 32768ULL;
inline constexpr size_t kMboxEntry        = 256ULL;
inline constexpr size_t kMboxEntries      = 64ULL;
inline constexpr size_t kDualRailMinBytes = 16384ULL;

inline constexpr int kPeerCw  = 0;
inline constexpr int kPeerCcw = 1;
inline constexpr int kPeerOpp = 2;

struct MboxHead { uint64_t seq, tcp; uint32_t len, sum; };
inline constexpr size_t kMboxPayload = kMboxEntry - sizeof(MboxHead);

static uint32_t mbox_sum(const MboxHead& m, const uint8_t* p) {
    uint64_t v = 1469598103934665603ULL ^ m.seq; v *= 1099511628211ULL;
    v ^= m.tcp; v *= 1099511628211ULL;
    v ^= m.len; v *= 1099511628211ULL;
    for (uint32_t i = 0; i < m.len; ++i) { v ^= p[i]; v *= 1099511628211ULL; }
    return static_cast<uint32_t>(v ^ (v >> 32));
}

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

static inline void dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#endif
}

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

static bool recv_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    const auto t0 = std::chrono::steady_clock::now();
    bool spun = false;
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, spun ? 0 : MSG_DONTWAIT);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (!spun && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(60)) spun = true;
                else cpu_relax();
                continue;
            }
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// Only while waiting for a new peer or its four-byte handshake. A connected
// worker can spend much longer loading weights or waiting for a request.
static constexpr int kJoinSeconds = 300;

static bool join_timeout(int fd, int seconds) {
    timeval tv{seconds, 0};
    return ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
}

static int accept_worker(int listener) {
    if (!join_timeout(listener, kJoinSeconds)) return -1;
    int fd;
    do { fd = ::accept(listener, nullptr, nullptr); } while (fd < 0 && errno == EINTR);
    if (fd >= 0 && !join_timeout(fd, 0)) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static bool recv_hello(int fd, uint32_t* value) {
    return join_timeout(fd, kJoinSeconds) && recv_exact(fd, value, sizeof(*value)) && join_timeout(fd, 0);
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
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) {
            if (err) *err = "bind/listen failed on port " + std::to_string(port);
            ::close(lfd);
            return -1;
        }
        sock = accept_worker(lfd);
        if (sock < 0 && err) *err = (errno == EAGAIN || errno == EWOULDBLOCK)
            ? "timed out waiting for rank 1" : "accept() failed";
        ::close(lfd);
        if (sock < 0) return -1;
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
    }
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return sock;
}

static bool tcp_bootstrap_tp4(int rank, const std::string& r0_ip, int port, int out_fds[kMaxWorld], std::string* err) {
    for (int i = 0; i < kMaxWorld; ++i) out_fds[i] = -1;
    constexpr uint32_t kHelloMagic = 0x4D555345u;
    if (rank == 0) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { if (err) *err = "tp4 socket() failed"; return false; }
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 8) != 0) {
            if (err) *err = "tp4 bind/listen failed on port " + std::to_string(port);
            ::close(lfd);
            return false;
        }
        int accepted = 0;
        while (accepted < 3) {
            int cfd = accept_worker(lfd);
            if (cfd < 0) {
                if (err) *err = (errno == EAGAIN || errno == EWOULDBLOCK)
                    ? "tp4 timed out waiting for workers, joined " + std::to_string(accepted) + " of 3"
                    : "tp4 accept() failed";
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            uint32_t peer_rank = 0;
            if (!recv_hello(cfd, &peer_rank) ||
                peer_rank < 1u || peer_rank > 3u || out_fds[peer_rank] >= 0) {
                ::close(cfd);
                if (err) *err = "tp4 missing or invalid worker rank handshake";
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            uint32_t ack = kHelloMagic;
            if (!send_exact(cfd, &ack, sizeof(ack))) {
                ::close(cfd);
                if (err) *err = "tp4 ack send failed";
                ::close(lfd);
                for (int i = 0; i < kMaxWorld; ++i) if (out_fds[i] >= 0) { ::close(out_fds[i]); out_fds[i] = -1; }
                return false;
            }
            out_fds[peer_rank] = cfd;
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
        if (!send_exact(sock, &my_r, sizeof(my_r)) || !recv_hello(sock, &ack) || ack != kHelloMagic) {
            ::close(sock);
            if (err) *err = "tp4 rank handshake failed";
            return false;
        }
        out_fds[0] = sock;
        return true;
    }
}

#ifdef HY41_HAS_IBVERBS
struct QpWireInfo {
    uint32_t qpn, psn;
    uint16_t lid, mtu_code;
    uint32_t rkey_recv[kRoceSlots];
    uint64_t raddr_recv[kRoceSlots];
    uint32_t rkey_small_recv[kSmallSlots];
    uint64_t raddr_small_recv[kSmallSlots];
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
        } else std::fclose(f);
    }
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", ib_name);
    if (DIR* d = ::opendir(path)) {
        std::string res;
        while (auto* ent = ::readdir(d)) { if (ent->d_name[0] != '.') { res = ent->d_name; break; } }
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
    for (auto* p = ifa; p != nullptr; p = p->ifa_next) {
        if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET || ndev != p->ifa_name) continue;
        best = ntohl(reinterpret_cast<struct sockaddr_in*>(p->ifa_addr)->sin_addr.s_addr);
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
            uint32_t ip = ipv4_for_netdev(netdev_for_ib_dev(name));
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
    int best_v2_ipv4 = -1, best_v2_any = -1;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) zero = false;
        if (zero) continue;
        char path[256];
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = std::fopen(path, "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), f)) is_v2 = (std::strstr(line, "v2") != nullptr);
            std::fclose(f);
        }
        bool is_ipv4 = (gid.raw[10] == 0xFF && gid.raw[11] == 0xFF);
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_ipv4 = false;
        if (is_v2 && is_ipv4) { best_v2_ipv4 = i; break; }
        if (is_v2 && best_v2_any < 0) best_v2_any = i;
    }
    return (best_v2_ipv4 >= 0) ? best_v2_ipv4 : ((best_v2_any >= 0) ? best_v2_any : 3);
}

static struct ibv_qp* create_fast_rc_qp(
    struct ibv_context* ctx, struct ibv_pd* pd, struct ibv_cq* cq,
    struct ibv_td*& td_out, struct ibv_pd*& parent_pd_out, uint32_t& max_inline_out)
{
    struct ibv_td_init_attr td_attr{};
    td_out = ibv_alloc_td(ctx, &td_attr);
    if (td_out) {
        struct ibv_parent_domain_init_attr pda{};
        pda.pd = pd; pda.td = td_out;
        parent_pd_out = ibv_alloc_parent_domain(ctx, &pda);
    }
    struct ibv_pd* qp_pd = parent_pd_out ? parent_pd_out : pd;
    for (uint32_t inl : {512u, 256u}) {
        struct ibv_qp_init_attr_ex qex{};
        qex.send_cq = cq; qex.recv_cq = cq; qex.qp_type = IBV_QPT_RC;
        qex.cap.max_send_wr = 128; qex.cap.max_recv_wr = 128;
        qex.cap.max_send_sge = 1;  qex.cap.max_recv_sge = 1;
        qex.cap.max_inline_data = inl;
        qex.comp_mask = IBV_QP_INIT_ATTR_PD;
        qex.pd = qp_pd;
        struct ibv_qp* qp = ibv_create_qp_ex(ctx, &qex);
        if (qp) {
            max_inline_out = std::min(inl, qex.cap.max_inline_data);
            return qp;
        }
    }
    struct ibv_qp_init_attr qinit{};
    qinit.send_cq = cq; qinit.recv_cq = cq; qinit.qp_type = IBV_QPT_RC;
    qinit.cap.max_send_wr = 128; qinit.cap.max_recv_wr = 128;
    qinit.cap.max_send_sge = 1;  qinit.cap.max_recv_sge = 1;
    qinit.cap.max_inline_data = 256;
    struct ibv_qp* qp = ibv_create_qp(pd, &qinit);
    max_inline_out = std::min(256u, qinit.cap.max_inline_data);
    return qp;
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
    struct ibv_mr*      mr_small_send[kSmallSlots]{};
    struct ibv_mr*      mr_small_recv[kSmallSlots]{};
    QpWireInfo local_info{}, remote_info{};
    int gid_idx = 0;
    uint32_t max_inline = 256, send_cnt = 0;
    int pending_send_cqe = 0, avail_recv_cqe = 0, posted_recvs = 0;

    bool init_local(const std::string& name, void* h_send[kRoceSlots], void* h_recv[kRoceSlots], size_t buf_bytes,
                    void* h_small_send[kSmallSlots], void* h_small_recv[kSmallSlots], int req_gid, int rank) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;
        qp = create_fast_rc_qp(ctx, pd, cq, td, parent_pd, max_inline);
        if (!qp) return false;

        int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kRoceSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], buf_bytes, acc);
            mr_recv[s] = ibv_reg_mr(pd, h_recv[s], buf_bytes, acc);
            if (!mr_send[s] || !mr_recv[s]) return false;
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, acc);
            mr_small_recv[s] = ibv_reg_mr(pd, h_small_recv[s], kRoceSmallBytes, acc);
            if (!mr_small_send[s] || !mr_small_recv[s]) return false;
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return false;

        const uint32_t ent = static_cast<uint32_t>(std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(getpid()) << 11));
        local_info.qpn = qp->qp_num;
        local_info.psn = (0x202600u + static_cast<uint32_t>(rank) * 19u + (ent & 0xFFFFu)) & 0xFFFFFFu;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kRoceSlots; ++s) {
            local_info.rkey_recv[s]  = mr_recv[s]->rkey;
            local_info.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            local_info.rkey_small_recv[s]  = mr_small_recv[s]->rkey;
            local_info.raddr_small_recv[s] = reinterpret_cast<uint64_t>(h_small_recv[s]);
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const QpWireInfo& rem) {
        remote_info = rem;
        if (!post_imm_recv_batch(32) || !post_imm_recv_batch(32)) return false;
        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn; attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1; attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1; attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS; attr.timeout = 18; attr.retry_cnt = 7; attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn; attr.max_rd_atomic = 1;
        return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0;
    }

    bool post_imm_recv_batch(int count) {
        struct ibv_recv_wr wrs[32], *bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) return false;
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) return false;
            if (wc[i].wr_id == 0x1000ULL) { if (pending_send_cqe > 0) --pending_send_cqe; }
            else if (wc[i].wr_id == 0x2000ULL) { ++avail_recv_cqe; --posted_recvs; }
        }
        return true;
    }

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm, bool force_sig = true) {
        while (pending_send_cqe >= 6) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        const bool sig = force_sig || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                      | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool post_write_imm_small(int slot, size_t len, uint32_t imm) {
        while (pending_send_cqe >= 4) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr), static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        wr.send_flags = IBV_SEND_SIGNALED | ((len <= max_inline) ? IBV_SEND_INLINE : 0);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot];
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool post_write_small_at(int slot, size_t off, size_t len) {
        while (pending_send_cqe >= 6) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = (len > max_inline) || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                      | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool wait_recv(bool drain_sends = true) {
        while (avail_recv_cqe <= 0 || (drain_sends && pending_send_cqe > 0)) { if (!poll_once()) return false; }
        --avail_recv_cqe;
        if (posted_recvs <= 16 && !post_imm_recv_batch(16)) return false;
        return true;
    }

    void destroy() {
        send_cnt = 0; pending_send_cqe = 0; avail_recv_cqe = 0; posted_recvs = 0;
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kRoceSlots; ++s) {
            if (mr_send[s]) { ibv_dereg_mr(mr_send[s]); mr_send[s] = nullptr; }
            if (mr_recv[s]) { ibv_dereg_mr(mr_recv[s]); mr_recv[s] = nullptr; }
        }
        for (int s = 0; s < kSmallSlots; ++s) {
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

enum class Tp4BufKind : uint8_t {
    SendCw = 0, SendCcw = 1, RecvCw = 2, RecvCcw = 3,
    SmallSend = 4, SmallRecvCw = 5, SmallRecvCcw = 6,
};

struct Tp4QpWireInfo {
    uint32_t qpn, psn;
    uint16_t lid, mtu_code;
    uint32_t rkey_recv[kTp4Slots][kTp4Peers];
    uint64_t raddr_recv[kTp4Slots][kTp4Peers];
    uint32_t rkey_small_recv[kSmallSlots][kTp4Peers];
    uint64_t raddr_small_recv[kSmallSlots][kTp4Peers];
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
    struct ibv_mr*      mr_small_send[kSmallSlots]{};
    struct ibv_mr*      mr_small_recv[kSmallSlots][kTp4Peers]{};
    Tp4QpWireInfo local_info{}, remote_info{};
    int gid_idx = 0;
    uint32_t max_inline = 256, send_cnt = 0;
    int pending_send_cqe = 0, avail_recv_hop[4]{0, 0, 0, 0}, posted_recvs = 0;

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
                    void* h_small_send[kSmallSlots], void* h_small_recv[kSmallSlots][kTp4Peers],
                    int req_gid, int rank, uint32_t psn_salt) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;
        qp = create_fast_rc_qp(ctx, pd, cq, td, parent_pd, max_inline);
        if (!qp) return false;

        const int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kTp4Slots; ++s) {
            mr_send_cw[s]  = ibv_reg_mr(pd, h_send_cw[s],  buf_bytes, acc);
            mr_send_ccw[s] = ibv_reg_mr(pd, h_send_ccw[s], buf_bytes, acc);
            if (!mr_send_cw[s] || !mr_send_ccw[s]) return false;
            for (int p = 0; p < kTp4Peers; ++p) {
                mr_recv[s][p] = ibv_reg_mr(pd, h_recv[s][p], buf_bytes, acc);
                if (!mr_recv[s][p]) return false;
            }
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, acc);
            if (!mr_small_send[s]) return false;
            for (int p = 0; p < kTp4Peers; ++p) {
                mr_small_recv[s][p] = ibv_reg_mr(pd, h_small_recv[s][p], kRoceSmallBytes, acc);
                if (!mr_small_recv[s][p]) return false;
            }
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return false;

        const uint32_t ent = static_cast<uint32_t>(std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(getpid()) << 11));
        local_info.qpn = qp->qp_num;
        local_info.psn = (0x202600u + static_cast<uint32_t>(rank) * 31u + psn_salt + (ent & 0xFFFFu)) & 0xFFFFFFu;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kTp4Slots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                local_info.rkey_recv[s][p]  = mr_recv[s][p]->rkey;
                local_info.raddr_recv[s][p] = reinterpret_cast<uint64_t>(h_recv[s][p]);
            }
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                local_info.rkey_small_recv[s][p]  = mr_small_recv[s][p]->rkey;
                local_info.raddr_small_recv[s][p] = reinterpret_cast<uint64_t>(h_small_recv[s][p]);
            }
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const Tp4QpWireInfo& rem) {
        remote_info = rem;
        if (!post_imm_recv_batch(32) || !post_imm_recv_batch(32)) return false;
        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn; attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1; attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1; attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS; attr.timeout = 18; attr.retry_cnt = 7; attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn; attr.max_rd_atomic = 1;
        return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0;
    }

    bool post_imm_recv_batch(int count) {
        struct ibv_recv_wr wrs[32], *bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) return false;
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[muse_comm tp4] RDMA WC error %d on %s\n", (int)wc[i].status, dev_name.c_str());
                return false;
            }
            if (wc[i].wr_id == 0x1000ULL) { if (pending_send_cqe > 0) --pending_send_cqe; }
            else if (wc[i].wr_id == 0x2000ULL) { ++avail_recv_hop[ntohl(wc[i].imm_data) & 3u]; --posted_recvs; }
        }
        return true;
    }

    bool post_write_imm_mr(Tp4BufKind src_kind, int src_slot, size_t src_off,
                           int dst_slot, int dst_peer, size_t dst_off,
                           size_t len, uint32_t imm, bool is_small = false, bool force_sig = true) {
        while (pending_send_cqe >= 12) { if (!poll_once()) return false; }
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
            wr.sg_list = &sge; wr.num_sge = 1;
            if (len <= max_inline) wr.send_flags |= IBV_SEND_INLINE;
        }
        wr.wr.rdma.remote_addr = (is_small ? remote_info.raddr_small_recv[dst_slot][dst_peer]
                                           : remote_info.raddr_recv[dst_slot][dst_peer]) + dst_off;
        wr.wr.rdma.rkey        = is_small ? remote_info.rkey_small_recv[dst_slot][dst_peer]
                                          : remote_info.rkey_recv[dst_slot][dst_peer];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool post_write_imm_mr_pair(Tp4BufKind src_kind, int src_slot,
                                size_t src_off0, size_t dst_off0, size_t len0, uint32_t imm0,
                                size_t src_off1, size_t dst_off1, size_t len1, uint32_t imm1,
                                int dst_slot, int dst_peer, bool force_sig = false) {
        while (pending_send_cqe >= 10) { if (!poll_once()) return false; }
        struct ibv_sge sge[2]{};
        struct ibv_send_wr wr[2]{}, *bad = nullptr;
        struct ibv_mr* smr = mr_of(src_kind, src_slot);
        const uint64_t rbase = remote_info.raddr_recv[dst_slot][dst_peer];
        const uint32_t rkey  = remote_info.rkey_recv[dst_slot][dst_peer];

        sge[0] = {reinterpret_cast<uint64_t>(smr->addr) + src_off0, static_cast<uint32_t>(len0), smr->lkey};
        wr[0].wr_id = 0x1000ULL; wr[0].sg_list = &sge[0]; wr[0].num_sge = 1;
        wr[0].opcode = IBV_WR_RDMA_WRITE_WITH_IMM; wr[0].imm_data = htonl(imm0);
        ++send_cnt;
        const bool sig0 = force_sig || ((send_cnt & 7u) == 0u);
        wr[0].send_flags = (sig0 ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                         | ((len0 <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr[0].wr.rdma.remote_addr = rbase + dst_off0; wr[0].wr.rdma.rkey = rkey;
        wr[0].next = &wr[1];

        sge[1] = {reinterpret_cast<uint64_t>(smr->addr) + src_off1, static_cast<uint32_t>(len1), smr->lkey};
        wr[1].wr_id = 0x1000ULL; wr[1].sg_list = &sge[1]; wr[1].num_sge = 1;
        wr[1].opcode = IBV_WR_RDMA_WRITE_WITH_IMM; wr[1].imm_data = htonl(imm1);
        ++send_cnt;
        const bool sig1 = force_sig || ((send_cnt & 7u) == 0u);
        wr[1].send_flags = (sig1 ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                         | ((len1 <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr[1].wr.rdma.remote_addr = rbase + dst_off1; wr[1].wr.rdma.rkey = rkey;
        wr[1].next = nullptr;

        if (ibv_post_send(qp, &wr[0], &bad) != 0) return false;
        if (sig0) ++pending_send_cqe;
        if (sig1) ++pending_send_cqe;
        return true;
    }

    bool post_write_small_at(int slot, int dst_peer, size_t off, size_t len) {
        while (pending_send_cqe >= 8) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = (len > max_inline) || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                      | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot][dst_peer] + off;
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot][dst_peer];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    // Lock-free chained 2-WR RDMA_WRITE (payload + inline 8B monotonic trailer -> 1 PCIe doorbell,
    // ZERO remote CQE, ZERO ibv_poll_cq on hot decode/verify path, ZERO ibv_post_recv!).
    bool post_write_with_trailer(Tp4BufKind src_kind, int src_slot, size_t src_off,
                                 int dst_slot, int dst_peer, size_t dst_off,
                                 size_t len, size_t tr_byte_off, uint64_t tr_tag) {
        while (pending_send_cqe >= 6) { if (!poll_once()) return false; }
        struct ibv_sge sge[2]{};
        struct ibv_send_wr wr[2]{}, *bad = nullptr;
        struct ibv_mr* smr = mr_of(src_kind, src_slot);
        sge[0] = {reinterpret_cast<uint64_t>(smr->addr) + src_off, static_cast<uint32_t>(len), smr->lkey};
        wr[0].wr_id = 0x1000ULL; wr[0].sg_list = &sge[0]; wr[0].num_sge = 1;
        wr[0].opcode = IBV_WR_RDMA_WRITE;
        wr[0].send_flags = (len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
        wr[0].wr.rdma.remote_addr = remote_info.raddr_recv[dst_slot][dst_peer] + dst_off;
        wr[0].wr.rdma.rkey = remote_info.rkey_recv[dst_slot][dst_peer];
        wr[0].next = &wr[1];

        sge[1] = {reinterpret_cast<uint64_t>(&tr_tag), sizeof(uint64_t), 0};
        wr[1].wr_id = 0x1000ULL; wr[1].sg_list = &sge[1]; wr[1].num_sge = 1;
        wr[1].opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = ((send_cnt & 7u) == 0u);
        wr[1].send_flags = static_cast<unsigned int>(IBV_SEND_INLINE) | (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
        wr[1].wr.rdma.remote_addr = remote_info.raddr_recv[dst_slot][dst_peer] + tr_byte_off;
        wr[1].wr.rdma.rkey = remote_info.rkey_recv[dst_slot][dst_peer];
        wr[1].next = nullptr;
        if (ibv_post_send(qp, &wr[0], &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    void destroy() {
        send_cnt = 0; pending_send_cqe = 0; posted_recvs = 0;
        avail_recv_hop[0] = avail_recv_hop[1] = avail_recv_hop[2] = avail_recv_hop[3] = 0;
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kTp4Slots; ++s) {
            if (mr_send_cw[s])  { ibv_dereg_mr(mr_send_cw[s]);  mr_send_cw[s]  = nullptr; }
            if (mr_send_ccw[s]) { ibv_dereg_mr(mr_send_ccw[s]); mr_send_ccw[s] = nullptr; }
            for (int p = 0; p < kTp4Peers; ++p) {
                if (mr_recv[s][p]) { ibv_dereg_mr(mr_recv[s][p]); mr_recv[s][p] = nullptr; }
            }
        }
        for (int s = 0; s < kSmallSlots; ++s) {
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
#endif

} // namespace

struct DirectComm::Impl {
    int tcp_fd = -1;
    int tp4_fds[kMaxWorld] = {-1, -1, -1, -1};
    uint32_t seq = 1;

    // Watches the control connections: the ring waits and the GPU kernels behind them never give up on their own,
    // so when a peer engine has been gone for 2 s, stop. Keepalive covers a host that vanished without closing (~13 s).
    // HY41_PEER_WATCH=0: off.
    bool                    watch_stop = false;
    std::mutex              watch_mu;
    std::condition_variable watch_cv;
    std::thread             watch_th;
    void watch_peers(int rank) {
        const char* e = std::getenv("HY41_PEER_WATCH");
        if (e != nullptr && std::atoi(e) == 0) return;
        std::vector<struct pollfd> pfs;
        if (tcp_fd >= 0) pfs.push_back({tcp_fd, POLLRDHUP, 0});
        for (int fd : tp4_fds) if (fd >= 0) pfs.push_back({fd, POLLRDHUP, 0});
        const int one = 1, idle = 3, every = 2, tries = 5;
        for (const auto& pf : pfs) {
            ::setsockopt(pf.fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            ::setsockopt(pf.fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
            ::setsockopt(pf.fd, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof(every));
            ::setsockopt(pf.fd, IPPROTO_TCP, TCP_KEEPCNT, &tries, sizeof(tries));
        }
        watch_th = std::thread([this, rank, pfs]() mutable {
            int gone = 0; // checks in a row with a peer gone
            std::unique_lock<std::mutex> lk(watch_mu);
            while (!watch_cv.wait_for(lk, std::chrono::milliseconds(250), [this] { return watch_stop; })) {
                bool any = false;
                if (::poll(pfs.data(), pfs.size(), 0) > 0)
                    for (const auto& pf : pfs) if (pf.revents & (POLLRDHUP | POLLHUP | POLLERR)) any = true;
                gone = any ? gone + 1 : 0;
                if (gone < 8) continue;
                std::fprintf(stderr, "[hy41_comm] FATAL: rank %d: a peer engine is gone, stopping\n", rank);
                std::fflush(stderr);
                ::_exit(70);
            }
        });
    }
    void stop_watch() {
        { std::lock_guard<std::mutex> lk(watch_mu); watch_stop = true; }
        watch_cv.notify_all();
        if (watch_th.joinable()) watch_th.join();
    }
#ifdef HY41_HAS_IBVERBS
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

    // TP=2 dual-rail post/wait with selective signaling for decode/verify!
    bool raw_post(int num_rails, int slot, size_t nbytes) {
        const uint32_t s = seq++;
        const bool sig = (nbytes > 1048576ULL);
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            const size_t half = (nbytes / 2) & ~63ULL;
            return rails[0].post_write_imm(slot, 0, half, s, sig) &&
                   rails[1].post_write_imm(slot, half, nbytes - half, s, sig);
        }
        return rails[0].post_write_imm(slot, 0, nbytes, s, sig);
    }

    bool raw_wait(int num_rails, size_t nbytes) {
        const bool drain = (nbytes > 1048576ULL);
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            while (rails[0].avail_recv_cqe <= 0 || rails[1].avail_recv_cqe <= 0 ||
                   (drain && (rails[0].pending_send_cqe > 0 || rails[1].pending_send_cqe > 0))) {
                if ((rails[0].avail_recv_cqe <= 0 || (drain && rails[0].pending_send_cqe > 0)) && !rails[0].poll_once()) return false;
                if ((rails[1].avail_recv_cqe <= 0 || (drain && rails[1].pending_send_cqe > 0)) && !rails[1].poll_once()) return false;
            }
            --rails[0].avail_recv_cqe; --rails[1].avail_recv_cqe;
            if (rails[0].posted_recvs <= 16 && !rails[0].post_imm_recv_batch(16)) return false;
            if (rails[1].posted_recvs <= 16 && !rails[1].post_imm_recv_batch(16)) return false;
            return true;
        }
        return rails[0].wait_recv(drain);
    }

    // TP=4 switchless 2-hop bidirectional helpers
    static inline size_t tp4_dual_min_bytes() noexcept {
        static const size_t v = []() -> size_t {
            if (const char* e = std::getenv("MUSE_TP4_DUAL_MIN")) {
                long x = std::atol(e);
                if (x > 0) return static_cast<size_t>(x);
            }
            return 16384ULL; // M=1 (13.3 KB) uses 1 rail/dir (half doorbells & CQ polls!); M>=2 uses 2 rails/dir!
        }();
        return v;
    }

    static inline size_t tp4_p2_min_bytes() noexcept {
        static const size_t v = []() -> size_t {
            if (const char* e = std::getenv("MUSE_TP4_P2_MIN")) {
                long x = std::atol(e);
                if (x > 0) return static_cast<size_t>(x);
            }
            return 131072ULL; // M=16 (213 KB) uses Relay-First P=2 -> cuts Hop-2 pipeline bubble in half!
        }();
        return v;
    }

    static inline int tp4_rail_count_for(int dir_nr, size_t len, bool is_small) noexcept {
        return (!is_small && dir_nr == 2 && len >= tp4_dual_min_bytes()) ? 2 : 1;
    }

    bool tp4_post_dir(Tp4Rail* dr, int dir_nr, Tp4BufKind src_kind, int src_slot, size_t src_off,
                      int dst_slot, int dst_peer, size_t dst_off, size_t len, uint32_t hop,
                      bool is_small = false, bool force_sig = true) {
        const uint32_t imm = ((seq++) << 2) | (hop & 3u);
        if (tp4_rail_count_for(dir_nr, len, is_small) == 2) {
            const size_t h0 = (len / 2ULL) & ~63ULL;
            return dr[0].post_write_imm_mr(src_kind, src_slot, src_off,      dst_slot, dst_peer, dst_off,      h0,       imm, false, force_sig) &&
                   dr[1].post_write_imm_mr(src_kind, src_slot, src_off + h0, dst_slot, dst_peer, dst_off + h0, len - h0, imm, false, force_sig);
        }
        return dr[0].post_write_imm_mr(src_kind, src_slot, src_off, dst_slot, dst_peer, dst_off, len, imm, is_small, force_sig);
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
        while (!tp4_dir_has_hop(dr, dir_nr, len, hop, is_small)) {
            for (int k = 0; k < n; ++k) if (dr[k].avail_recv_hop[hop] <= 0 && !dr[k].poll_once()) return false;
        }
        return tp4_dir_consume_hop(dr, dir_nr, len, hop, is_small);
    }

    static bool tp4_drain_sends(Tp4Rail* dr, int dir_nr) {
        for (;;) {
            bool any = false;
            for (int k = 0; k < dir_nr; ++k) {
                if (dr[k].pending_send_cqe > 0) { any = true; if (!dr[k].poll_once()) return false; }
            }
            if (!any) return true;
        }
    }

    bool tp4_drain_all_sends() {
        return tp4_drain_sends(cw_rails, tp4_cw_n) && tp4_drain_sends(ccw_rails, tp4_ccw_n);
    }

    bool tp4_post_dir_tr(Tp4Rail* dr, int dir_nr, Tp4BufKind src_kind, int src_slot, size_t src_off,
                         int dst_slot, int dst_peer, size_t dst_off, size_t len, size_t tr_side, uint64_t tag) {
        const size_t kTrBase = tp4_buf_bytes - 256ULL;
        const size_t tr0 = kTrBase + (tr_side * 2ULL) * 64ULL;
        if (tp4_rail_count_for(dir_nr, len, false) == 2) {
            const size_t h0 = (len / 2ULL) & ~63ULL;
            return dr[0].post_write_with_trailer(src_kind, src_slot, src_off,      dst_slot, dst_peer, dst_off,      h0,       tr0,      tag) &&
                   dr[1].post_write_with_trailer(src_kind, src_slot, src_off + h0, dst_slot, dst_peer, dst_off + h0, len - h0, tr0 + 64, tag);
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

    // Lock-Free 2-Hop Trailer-Poll AllGather/AllReduce (M=1..16 decode/verify hot path!)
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

        if (!tp4_post_dir_tr(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw, slot, 0, slot, kPeerCcw, 0, nbytes, 0, tag) ||
            !tp4_post_dir_tr(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCw, slot, 0, slot, kPeerCw,  0, nbytes, 0, tag)) return false;

        bool got_ccw = false, got_cw = false;
        while (!got_ccw || !got_cw) {
            if (!got_ccw && tp4_tr_ready(slot, kPeerCcw, n_h1_ccw, 0, tag)) {
                got_ccw = true;
                dma_fence();
                if (!tp4_post_dir_tr(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, 0, slot, kPeerOpp, 0, s0, 0, tag)) return false;
            }
            if (!got_cw && tp4_tr_ready(slot, kPeerCw, n_h1_cw, 0, tag)) {
                got_cw = true;
                dma_fence();
                if (s1 > 0ULL && !tp4_post_dir_tr(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, s0, slot, kPeerOpp, s0, s1, 1, tag)) return false;
            }
            if (!got_ccw || !got_cw) cpu_relax();
        }
        while (!tp4_tr_ready(slot, kPeerOpp, n_h2_s0, 0, tag) ||
               (s1 > 0ULL && !tp4_tr_ready(slot, kPeerOpp, n_h2_s1, 1, tag))) {
            cpu_relax();
        }
        return true;
    }

    // 2-hop bidirectional AllGather / AllReduce (Lock-Free Trailer-Poll <= 256 KiB, Relay-First P=2/4 above!)
    bool tp4_xchg(int slot, size_t nbytes, bool is_small) {
        static const bool use_tr = []() {
            const char* e = std::getenv("MUSE_TP4_TRAILER");
            return !(e && std::atoi(e) == 0);
        }();
        static const size_t tr_max = []() -> size_t {
            if (const char* e = std::getenv("MUSE_TP4_TRAILER_MAX")) {
                long v = std::atol(e);
                if (v >= 0) return static_cast<size_t>(v);
            }
            return 65536ULL; // M=1..4: Lock-Free Trailer-Poll (0 CQE/poll); M>=5: Relay-First P=2!
        }();
        if (!is_small && use_tr && tp4_buf_bytes >= 4096ULL && nbytes <= tr_max && nbytes <= tp4_buf_bytes - 256ULL) {
            return tp4_xchg_trailer(slot, nbytes);
        }
        const size_t s0 = (nbytes >= 128ULL) ? ((nbytes / 2ULL) & ~63ULL) : nbytes;
        const size_t s1 = nbytes - s0;
        const Tp4BufKind bk_send = is_small ? Tp4BufKind::SmallSend    : Tp4BufKind::SendCw;
        const Tp4BufKind bk_rcw  = is_small ? Tp4BufKind::SmallRecvCw  : Tp4BufKind::RecvCw;
        const Tp4BufKind bk_rccw = is_small ? Tp4BufKind::SmallRecvCcw : Tp4BufKind::RecvCcw;
        const bool sig_xchg = (nbytes > 1048576ULL);

        if (!is_small && nbytes >= 24576ULL && s0 >= 4096ULL && s1 >= 4096ULL) {
            const int P = (nbytes >= 1048576ULL) ? 4 : ((nbytes >= tp4_p2_min_bytes()) ? 2 : 1);
            size_t off0[4], len0[4], off1[4], len1[4];
            const size_t c0 = (s0 / static_cast<size_t>(P)) & ~63ULL;
            const size_t c1 = (s1 / static_cast<size_t>(P)) & ~63ULL;
            for (int p = 0; p < P; ++p) {
                off0[p] = static_cast<size_t>(p) * c0; len0[p] = (p + 1 < P) ? c0 : (s0 - off0[p]);
                off1[p] = static_cast<size_t>(p) * c1; len1[p] = (p + 1 < P) ? c1 : (s1 - off1[p]);
            }
            if (P == 1) {
                if (!tp4_post_dir_pair(cw_rails,  tp4_cw_n,  bk_send, slot, 0,  s0, 0u, s0, s1, 2u, slot, kPeerCcw, sig_xchg) ||
                    !tp4_post_dir_pair(ccw_rails, tp4_ccw_n, bk_send, slot, s0, s1, 0u, 0,  s0, 2u, slot, kPeerCw,  sig_xchg)) return false;
            } else {
                for (int p = 0; p < P; ++p) {
                    if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, off0[p],      slot, kPeerCcw, off0[p],      len0[p], 0u, false, sig_xchg) ||
                        !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, s0 + off1[p], slot, kPeerCw,  s0 + off1[p], len1[p], 0u, false, sig_xchg)) return false;
                }
                if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, s0, slot, kPeerCcw, s0, s1, 2u, false, sig_xchg) ||
                    !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, 0,  slot, kPeerCw,  0,  s0, 2u, false, sig_xchg)) return false;
            }
            int rel_cw = 0, rel_ccw = 0;
            while (rel_cw < P || rel_ccw < P) {
                if (rel_cw < P) {
                    for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) {
                        if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) return false;
                        dma_fence();
                        if (!tp4_post_dir(cw_rails, tp4_cw_n, bk_rccw, slot, off0[rel_cw], slot, kPeerOpp, off0[rel_cw], len0[rel_cw], 1u, false, sig_xchg)) return false;
                        ++rel_cw;
                    }
                }
                if (rel_ccw < P) {
                    for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) {
                        if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) return false;
                        dma_fence();
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, bk_rcw, slot, s0 + off1[rel_ccw], slot, kPeerOpp, s0 + off1[rel_ccw], len1[rel_ccw], 1u, false, sig_xchg)) return false;
                        ++rel_ccw;
                    }
                }
            }
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s1, 2u, false) ||
                !tp4_wait_hop(cw_rails,  tp4_cw_n,  s0, 2u, false)) return false;
            for (int p = 0; p < P; ++p) {
                if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, len0[p], 1u, false) ||
                    !tp4_wait_hop(cw_rails,  tp4_cw_n,  len1[p], 1u, false)) return false;
            }
            return sig_xchg ? tp4_drain_all_sends() : true;
        }

        if (!tp4_post_dir(cw_rails,  tp4_cw_n,  bk_send, slot, 0, slot, kPeerCcw, 0, nbytes, 0u, is_small, sig_xchg) ||
            !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_send, slot, 0, slot, kPeerCw,  0, nbytes, 0u, is_small, sig_xchg)) return false;
        bool got_ccw = false, got_cw = false;
        while (!got_ccw || !got_cw) {
            if (!got_ccw) {
                for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, nbytes, 0u, is_small)) {
                    if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, nbytes, 0u, is_small)) return false;
                    got_ccw = true;
                    dma_fence();
                    if (!tp4_post_dir(cw_rails, tp4_cw_n, bk_rccw, slot, 0, slot, kPeerOpp, 0, s0, 1u, is_small, sig_xchg)) return false;
                }
            }
            if (!got_cw) {
                for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(cw_rails, tp4_cw_n, nbytes, 0u, is_small)) {
                    if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, nbytes, 0u, is_small)) return false;
                    got_cw = true;
                    dma_fence();
                    if (s1 > 0ULL && !tp4_post_dir(ccw_rails, tp4_ccw_n, bk_rcw, slot, s0, slot, kPeerOpp, s0, s1, 1u, is_small, sig_xchg)) return false;
                }
            }
        }
        if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, is_small)) return false;
        if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, is_small)) return false;
        return sig_xchg ? tp4_drain_all_sends() : true;
    }

    // 2-hop bidirectional Reduce-Scatter (2.0x S/link; Relay-First P=4 pipelined for S >= 512 KiB!)
    bool tp4_rs4(int slot, size_t S) {
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const size_t s1 = S - s0;
        if (S >= 524288ULL && s1 >= 262144ULL) {
            constexpr int P = 4;
            size_t off0[P], len0[P], off1[P], len1[P];
            const size_t c0 = (s0 / P) & ~63ULL;
            const size_t c1 = (s1 / P) & ~63ULL;
            for (int p = 0; p < P; ++p) {
                off0[p] = static_cast<size_t>(p) * c0; len0[p] = (p + 1 < P) ? c0 : (s0 - off0[p]);
                off1[p] = static_cast<size_t>(p) * c1; len1[p] = (p + 1 < P) ? c1 : (s1 - off1[p]);
            }
            for (int p = 0; p < P; ++p) {
                if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, S + off0[p], slot, kPeerCcw, S + off0[p], len0[p], 0u, false, false) ||
                    !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, S + off1[p], slot, kPeerCw,  S + off1[p], len1[p], 0u, false, false)) return false;
            }
            if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, 0, slot, kPeerCcw, 0, S, 2u, false, true) ||
                !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, 0, slot, kPeerCw,  0, S, 2u, false, true)) return false;
            int rel_cw = 0, rel_ccw = 0;
            while (rel_cw < P || rel_ccw < P) {
                if (rel_cw < P) {
                    for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) {
                        if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, len0[rel_cw], 0u, false)) return false;
                        dma_fence();
                        if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, S + off0[rel_cw], slot, kPeerOpp, off0[rel_cw], len0[rel_cw], 1u, false, rel_cw == P - 1)) return false;
                        ++rel_cw;
                    }
                }
                if (rel_ccw < P) {
                    for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                    if (tp4_dir_has_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) {
                        if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, len1[rel_ccw], 0u, false)) return false;
                        dma_fence();
                        if (!tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, S + off1[rel_ccw], slot, kPeerOpp, s0 + off1[rel_ccw], len1[rel_ccw], 1u, false, rel_ccw == P - 1)) return false;
                        ++rel_ccw;
                    }
                }
            }
            if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, S, 2u, false) ||
                !tp4_wait_hop(cw_rails,  tp4_cw_n,  S, 2u, false)) return false;
            for (int p = 0; p < P; ++p) {
                if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, len0[p], 1u, false) ||
                    !tp4_wait_hop(cw_rails,  tp4_cw_n,  len1[p], 1u, false)) return false;
            }
            return tp4_drain_all_sends();
        }
        const size_t cw_h1 = S + s0, ccw_h1 = S + s1;
        if (!tp4_post_dir(cw_rails,  tp4_cw_n,  Tp4BufKind::SendCw,  slot, 0, slot, kPeerCcw, 0, cw_h1,  0u, false, true) ||
            !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::SendCcw, slot, 0, slot, kPeerCw,  0, ccw_h1, 0u, false, true)) return false;
        bool got_ccw = false, got_cw = false;
        while (!got_ccw || !got_cw) {
            if (!got_ccw) {
                for (int k = 0; k < tp4_ccw_n; ++k) if (!ccw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(ccw_rails, tp4_ccw_n, cw_h1, 0u, false)) {
                    if (!tp4_dir_consume_hop(ccw_rails, tp4_ccw_n, cw_h1, 0u, false)) return false;
                    got_ccw = true; dma_fence();
                    if (!tp4_post_dir(cw_rails, tp4_cw_n, Tp4BufKind::RecvCcw, slot, S, slot, kPeerOpp, 0, s0, 1u, false, true)) return false;
                }
            }
            if (!got_cw) {
                for (int k = 0; k < tp4_cw_n; ++k) if (!cw_rails[k].poll_once()) return false;
                if (tp4_dir_has_hop(cw_rails, tp4_cw_n, ccw_h1, 0u, false)) {
                    if (!tp4_dir_consume_hop(cw_rails, tp4_cw_n, ccw_h1, 0u, false)) return false;
                    got_cw = true; dma_fence();
                    if (s1 > 0ULL && !tp4_post_dir(ccw_rails, tp4_ccw_n, Tp4BufKind::RecvCw, slot, S, slot, kPeerOpp, s0, s1, 1u, false, true)) return false;
                }
            }
        }
        if (!tp4_wait_hop(ccw_rails, tp4_ccw_n, s0, 1u, false)) return false;
        if (s1 > 0ULL && !tp4_wait_hop(cw_rails, tp4_cw_n, s1, 1u, false)) return false;
        return tp4_drain_all_sends();
    }
#endif
};

std::vector<std::string> detect_local_roce_devs() {
    std::vector<std::string> out;
#ifdef HY41_HAS_IBVERBS
    for (const auto& info : enumerate_active_roce_devs()) out.emplace_back(info.dev_name);
#endif
    return out;
}

DirectComm::~DirectComm() { destroy(); }

bool DirectComm::init(const CommConfig& cfg, std::string* err) {
    destroy();
    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    if (world_size_ <= 1) { world_size_ = 1; rank_ = 0; return true; }
    if (world_size_ != 2 && world_size_ != 4) {
        if (err) *err = "DirectComm supports world_size in {1, 2, 4}";
        return false;
    }

    // ------------------------------------------------------------------------
    // Mode TP=4: 4x DGX Spark Switchless 2-Hop 4x200GbE (800 Gbps) RoCEv2 Ring
    // ------------------------------------------------------------------------
    if (world_size_ == 4) {
        buf_bytes_ = std::max<size_t>(std::min<size_t>(cfg.max_buf_bytes, kTp4BufBytes), 4ULL << 20);
        if (cfg.max_buf_bytes == kDefaultBufBytes) buf_bytes_ = kTp4BufBytes;

        const size_t send_slab_b = buf_bytes_ * static_cast<size_t>(kTp4Slots * 2);
        const size_t recv_slab_b = buf_bytes_ * static_cast<size_t>(kTp4Slots * kTp4Peers);
        void *hs = nullptr, *hr = nullptr, *ds = nullptr, *dr = nullptr;
        if (cudaHostAlloc(&hs, send_slab_b, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&hr, recv_slab_b, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&ds, hs, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&dr, hr, 0) != cudaSuccess ||
            cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess ||
            cudaMalloc(&d_ring_bar_, 2ULL * sizeof(uint32_t)) != cudaSuccess) {
            if (hs) cudaFreeHost(hs);
            if (hr) cudaFreeHost(hr);
            if (err) *err = "cudaHostAlloc TP=4 RoCE slab failed";
            destroy();
            return false;
        }
        std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
        HY41_CUDA_CHECK(cudaMemset(d_ring_bar_, 0, 2ULL * sizeof(uint32_t)));
        for (int s = 0; s < kTp4Slots; ++s) {
            const size_t off_cw  = static_cast<size_t>(s) * buf_bytes_;
            const size_t off_ccw = static_cast<size_t>(kTp4Slots + s) * buf_bytes_;
            h_send_[s]         = static_cast<uint8_t*>(hs) + off_cw;
            d_send_[s]         = static_cast<uint8_t*>(ds) + off_cw;
            h_tp4_send_ccw_[s] = static_cast<uint8_t*>(hs) + off_ccw;
            d_tp4_send_ccw_[s] = static_cast<uint8_t*>(ds) + off_ccw;
            for (int p = 0; p < kTp4Peers; ++p) {
                const size_t roff = static_cast<size_t>(s * kTp4Peers + p) * buf_bytes_;
                h_tp4_recv_[s][p] = static_cast<uint8_t*>(hr) + roff;
                d_tp4_recv_[s][p] = static_cast<uint8_t*>(dr) + roff;
            }
            h_recv_[s] = h_tp4_recv_[s][0];
            d_recv_[s] = d_tp4_recv_[s][0];
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            if (cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
                if (err) *err = "cudaHostAlloc small send failed";
                destroy(); return false;
            }
            std::memset(h_small_send_[s], 0, kRoceSmallBytes);
            for (int p = 0; p < kTp4Peers; ++p) {
                if (cudaHostAlloc(&h_tp4_small_recv_[s][p], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
                    if (err) *err = "cudaHostAlloc tp4 small recv failed";
                    destroy(); return false;
                }
                std::memset(h_tp4_small_recv_[s][p], 0, kRoceSmallBytes);
            }
        }

        const std::string r0_ip = !cfg.all_peer_ips.empty() ? cfg.all_peer_ips[0] : cfg.peer_ip;
        impl_ = new Impl();
        if (!tcp_bootstrap_tp4(rank_, r0_ip, cfg.tcp_port, impl_->tp4_fds, err)) {
            destroy(); return false;
        }

#ifdef HY41_HAS_IBVERBS
        struct RoceWireList { uint32_t count; RoceDevInfo items[16]; };
        auto loc = enumerate_active_roce_devs();
        RoceWireList lw{}, all_w[kMaxWorld]{};
        lw.count = static_cast<uint32_t>(std::min<size_t>(loc.size(), 16));
        for (uint32_t i = 0; i < lw.count; ++i) lw.items[i] = loc[i];
        if (!allgather_small(&lw, all_w, sizeof(RoceWireList))) {
            if (err) *err = "TP=4 RoCE subnet discovery failed";
            destroy(); return false;
        }
        const int cw_rank  = (rank_ + 1) & 3;
        const int ccw_rank = (rank_ + 3) & 3;
        auto pair_peer = [&](int peer_r) -> std::vector<std::string> {
            struct MP { uint32_t net24; std::string loc; };
            std::vector<MP> matched;
            const auto& pw = all_w[peer_r];
            for (uint32_t i = 0; i < lw.count; ++i) {
                if (lw.items[i].ipv4_net24 == 0u) continue;
                for (uint32_t j = 0; j < pw.count && j < 16; ++j) {
                    if (pw.items[j].ipv4_net24 == lw.items[i].ipv4_net24 &&
                        pw.items[j].ipv4_addr != lw.items[i].ipv4_addr) {
                        matched.push_back({lw.items[i].ipv4_net24, lw.items[i].dev_name});
                        break;
                    }
                }
            }
            std::sort(matched.begin(), matched.end(), [](const MP& a, const MP& b) { return a.net24 < b.net24; });
            std::vector<std::string> res;
            for (const auto& m : matched) {
                if (static_cast<int>(res.size()) >= kMaxRails) break;
                res.push_back(m.loc);
            }
            return res;
        };
        auto cw_devs  = pair_peer(cw_rank);
        auto ccw_devs = pair_peer(ccw_rank);
        if (cw_devs.empty() || ccw_devs.empty()) {
            if (err) *err = "TP=4 could not auto-pair CW/CCW ConnectX-7 links";
            destroy(); return false;
        }

        struct Tp4AllQpWire { int32_t n_cw, n_ccw; Tp4QpWireInfo cw[kMaxRails], ccw[kMaxRails]; };
        Tp4AllQpWire my_qp{}, all_qp[kMaxWorld]{};
        for (int k = 0; k < static_cast<int>(cw_devs.size()); ++k) {
            if (!impl_->cw_rails[k].init_local(cw_devs[k], h_send_, h_tp4_send_ccw_, h_tp4_recv_, buf_bytes_,
                                               h_small_send_, h_tp4_small_recv_, cfg.gid_index, rank_, static_cast<uint32_t>(k * 7 + 1))) {
                if (err) *err = "TP=4 CW rail init failed on " + cw_devs[k];
                destroy(); return false;
            }
            my_qp.cw[k] = impl_->cw_rails[k].local_info;
            ++my_qp.n_cw;
        }
        for (int k = 0; k < static_cast<int>(ccw_devs.size()); ++k) {
            if (!impl_->ccw_rails[k].init_local(ccw_devs[k], h_send_, h_tp4_send_ccw_, h_tp4_recv_, buf_bytes_,
                                                h_small_send_, h_tp4_small_recv_, cfg.gid_index, rank_, static_cast<uint32_t>(k * 7 + 3))) {
                if (err) *err = "TP=4 CCW rail init failed on " + ccw_devs[k];
                destroy(); return false;
            }
            my_qp.ccw[k] = impl_->ccw_rails[k].local_info;
            ++my_qp.n_ccw;
        }
        if (!allgather_small(&my_qp, all_qp, sizeof(Tp4AllQpWire))) { destroy(); return false; }

        const int cw_n  = std::min(my_qp.n_cw,  all_qp[cw_rank].n_ccw);
        const int ccw_n = std::min(my_qp.n_ccw, all_qp[ccw_rank].n_cw);
        if (cw_n <= 0 || ccw_n <= 0) { if (err) *err = "TP=4 asymmetric rails"; destroy(); return false; }
        for (int k = 0; k < cw_n; ++k) {
            if (!impl_->cw_rails[k].connect_remote(all_qp[cw_rank].ccw[k])) {
                if (err) *err = "TP=4 CW connect failed on " + cw_devs[k];
                destroy(); return false;
            }
        }
        for (int k = 0; k < ccw_n; ++k) {
            if (!impl_->ccw_rails[k].connect_remote(all_qp[ccw_rank].cw[k])) {
                if (err) *err = "TP=4 CCW connect failed on " + ccw_devs[k];
                destroy(); return false;
            }
        }
        impl_->tp4_cw_n  = cw_n;
        impl_->tp4_ccw_n = ccw_n;
        impl_->tp4_buf_bytes = buf_bytes_;
        for (int s = 0; s < kTp4Slots; ++s) {
            for (int p = 0; p < kTp4Peers; ++p) {
                impl_->tp4_recv_ptrs[s][p] = h_tp4_recv_[s][p];
                std::memset(static_cast<uint8_t*>(h_tp4_recv_[s][p]) + (buf_bytes_ - 256ULL), 0, 256);
            }
        }
        num_rails_ = std::min(cw_n, ccw_n);
        stats_.active_rails = cw_n + ccw_n;
        stats_.roce_active  = true;
        if (!tcp_barrier()) { destroy(); return false; }

        // Startup 2-hop RDMA self-test (small + bulk + RS4!)
        {
            const uint32_t tag = 0xB0000000u + static_cast<uint32_t>(rank_) * 0x1111u;
            for (size_t i = 0; i < 65536 / 4; ++i) {
                reinterpret_cast<uint32_t*>(h_send_[0])[i] = tag ^ static_cast<uint32_t>(i);
                reinterpret_cast<uint32_t*>(h_send_[1])[i] = tag ^ static_cast<uint32_t>(i);
            }
            if (!impl_->tp4_xchg(0, 64, false) || !impl_->tp4_xchg(1, 65536, false) ||
                !impl_->tp4_drain_all_sends() || !impl_->tp4_rs4(2, 65536)) {
                if (err) *err = "TP=4 startup RDMA self-test failed";
                destroy(); return false;
            }
        }
        if (!tcp_barrier()) { destroy(); return false; }

        // Negotiate 4-rank RDMA control mailbox
        {
            const char* e = std::getenv("HY41_CTRL_RDMA");
            uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u;
            uint32_t all_m[kMaxWorld]{};
            if (!allgather_small(&mine, all_m, sizeof(mine))) { destroy(); return false; }
            ctrl_rdma_ = (all_m[0] && all_m[1] && all_m[2] && all_m[3]);
            stats_.ctrl_rdma = ctrl_rdma_;
        }

        // Start pinned host-proxy 4-node 2-hop RoCE ring thread
        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        impl_->proxy_th = std::thread([this, ctrl]() {
            cpu_set_t avail;
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                for (int cpu : {6, 5, 16, 15, 4}) {
                    if (CPU_ISSET(cpu, &avail)) {
                        cpu_set_t pin; CPU_ZERO(&pin); CPU_SET(cpu, &pin);
                        pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                        break;
                    }
                }
            }
            uint64_t cur_seq = 0;
            uint32_t idle = 0;
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t slot = ctrl->gpu_slot;
                    const uint32_t nb   = ctrl->gpu_nbytes;
                    const uint32_t op   = ctrl->gpu_op;
                    bool ok = (op == kRingOpRS4)
                        ? impl_->tp4_rs4(static_cast<int>(slot), nb)
                        : impl_->tp4_xchg(static_cast<int>(slot), nb, false);
                    dma_fence();
                    if (!ok) { __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE); break; }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle = 0;
                } else {
                    // Spin ~150ms during active token/prefill streaming (zero usleep(50) wakeup tax between layers!),
                    // then yield cleanly when server is truly idle between requests.
                    if (++idle > 100000000u) ::usleep(50);
                    else cpu_relax();
                }
            }
        });
        ring_active_ = true;
        impl_->watch_peers(rank_);
        std::printf("[hy41_comm] Rank %d/4 RoceTp4 Switchless 2-Hop Ring READY (CW=%d + CCW=%d = %d00Gbps, ring=%d, ctrl_rdma=%d, %zu MiB x %d)\n",
                    rank_, impl_->tp4_cw_n, impl_->tp4_ccw_n, (impl_->tp4_cw_n + impl_->tp4_ccw_n) * 2,
                    (int)ring_active_, (int)ctrl_rdma_, buf_bytes_ >> 20, kTp4Slots);
        std::fflush(stdout);
        return true;
#else
        if (err) *err = "TP=4 requires libibverbs (HY41_HAS_IBVERBS)";
        destroy(); return false;
#endif
    }

    // ------------------------------------------------------------------------
    // Mode TP=2: 2x DGX Spark Direct Dual-Rail 400GbE ConnectX-7 RoCEv2
    // ------------------------------------------------------------------------
    buf_bytes_ = std::max<size_t>(cfg.max_buf_bytes, 4ULL << 20);
    const size_t total_slab = buf_bytes_ * static_cast<size_t>(kRoceSlots);
    void *hs = nullptr, *hr = nullptr, *ds = nullptr, *dr = nullptr;
    if (cudaHostAlloc(&hs, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&hr, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&ds, hs, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&dr, hr, 0) != cudaSuccess ||
        cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess ||
        cudaMalloc(&d_ring_bar_, 2ULL * sizeof(uint32_t)) != cudaSuccess) {
        if (hs) cudaFreeHost(hs);
        if (hr) cudaFreeHost(hr);
        if (err) *err = "cudaHostAlloc RoCE staging failed";
        destroy();
        return false;
    }
    std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
    HY41_CUDA_CHECK(cudaMemset(d_ring_bar_, 0, 2ULL * sizeof(uint32_t)));
    for (int s = 0; s < kRoceSlots; ++s) {
        size_t off = static_cast<size_t>(s) * buf_bytes_;
        h_send_[s] = static_cast<uint8_t*>(hs) + off;
        h_recv_[s] = static_cast<uint8_t*>(hr) + off;
        d_send_[s] = static_cast<uint8_t*>(ds) + off;
        d_recv_[s] = static_cast<uint8_t*>(dr) + off;
    }
    for (int s = 0; s < kSmallSlots; ++s) {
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
    const std::string peer = !cfg.peer_ip.empty() ? cfg.peer_ip : (!cfg.all_peer_ips.empty() ? cfg.all_peer_ips[0] : "");
    impl_->tcp_fd = tcp_bootstrap_connect(rank_, peer, cfg.tcp_port, err);
    if (impl_->tcp_fd < 0) { destroy(); return false; }

#ifdef HY41_HAS_IBVERBS
    std::vector<std::string> devs = cfg.ib_devs;
    if (devs.empty()) {
        struct RoceWireList { uint32_t count; RoceDevInfo items[16]; };
        auto loc = enumerate_active_roce_devs();
        RoceWireList lw{}, rw{};
        lw.count = static_cast<uint32_t>(std::min<size_t>(loc.size(), 16));
        for (uint32_t i = 0; i < lw.count; ++i) lw.items[i] = loc[i];
        if (!exchange_small(&lw, &rw, sizeof(RoceWireList))) { destroy(); return false; }
        for (uint32_t i = 0; i < lw.count; ++i) {
            if (lw.items[i].ipv4_net24 == 0) continue;
            for (uint32_t j = 0; j < rw.count && j < 16; ++j) {
                if (rw.items[j].ipv4_net24 == lw.items[i].ipv4_net24 && rw.items[j].ipv4_addr != lw.items[i].ipv4_addr) {
                    devs.emplace_back(lw.items[i].dev_name);
                    break;
                }
            }
        }
        if (devs.empty()) for (const auto& x : loc) devs.emplace_back(x.dev_name);
    }
    if (static_cast<int>(devs.size()) > kMaxRails) devs.resize(kMaxRails);

    uint32_t ln = static_cast<uint32_t>(devs.size()), rn = 0;
    if (!exchange_small(&ln, &rn, 4)) { destroy(); return false; }
    int n_try = static_cast<int>(std::min(ln, rn));
    int active = 0;
    for (int r = 0; r < n_try; ++r) {
        if (!impl_->rails[active].init_local(devs[r], h_send_, h_recv_, buf_bytes_, h_small_send_, h_small_recv_, cfg.gid_index, rank_)) {
            impl_->rails[active].destroy(); continue;
        }
        QpWireInfo rem{};
        if (!exchange_small(&impl_->rails[active].local_info, &rem, sizeof(QpWireInfo)) ||
            !impl_->rails[active].connect_remote(rem)) {
            if (err) *err = "RoCE QP connect failed on " + devs[r];
            destroy(); return false;
        }
        ++active;
    }
    int peer_active = 0;
    if (!exchange_small(&active, &peer_active, sizeof(int))) { destroy(); return false; }
    num_rails_ = std::min(active, peer_active);
    stats_.active_rails = num_rails_;
    stats_.roce_active = (num_rails_ > 0);
    if (!tcp_barrier()) { destroy(); return false; }

    if (num_rails_ > 0) {
        const char* e = std::getenv("HY41_CTRL_RDMA");
        uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u, theirs = 0u;
        if (!exchange_small(&mine, &theirs, 4)) { destroy(); return false; }
        ctrl_rdma_ = (mine && theirs);
        stats_.ctrl_rdma = ctrl_rdma_;

        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        const int nr = num_rails_;
        impl_->proxy_th = std::thread([this, ctrl, nr]() {
            cpu_set_t avail;
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                for (int cpu : {6, 5, 16, 15, 4}) {
                    if (CPU_ISSET(cpu, &avail)) {
                        cpu_set_t pin; CPU_ZERO(&pin); CPU_SET(cpu, &pin);
                        pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                        break;
                    }
                }
            }
            uint64_t cur_seq = 0;
            uint32_t idle = 0;
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t slot = ctrl->gpu_slot;
                    const uint32_t nb   = ctrl->gpu_nbytes;
                    bool ok = impl_->raw_post(nr, static_cast<int>(slot), nb) && impl_->raw_wait(nr, nb);
                    dma_fence();
                    if (!ok) { __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE); break; }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle = 0;
                } else {
                    // Spin ~150ms during active token/prefill streaming (zero usleep(50) wakeup tax between layers!),
                    // then yield cleanly when server is truly idle between requests.
                    if (++idle > 100000000u) ::usleep(50);
                    else cpu_relax();
                }
            }
        });
        ring_active_ = true;
    }
#endif
    impl_->watch_peers(rank_);
    std::printf("[hy41_comm] Rank %d/2 RoCEv2 READY (%d rails, ring=%d, ctrl_rdma=%d, %zu MiB x %d)\n",
                rank_, num_rails_, (int)ring_active_, (int)ctrl_rdma_, buf_bytes_ >> 20, kRoceSlots);
    std::fflush(stdout);
    return true;
}

void DirectComm::expect_close() { if (impl_) impl_->stop_watch(); }

void DirectComm::destroy() {
    if (impl_) {
        impl_->stop_watch();
#ifdef HY41_HAS_IBVERBS
        impl_->proxy_stop.store(true, std::memory_order_release);
        if (impl_->proxy_th.joinable()) impl_->proxy_th.join();
        ring_active_ = false;
        for (int r = 0; r < kMaxRails; ++r) {
            impl_->rails[r].destroy();
            impl_->cw_rails[r].destroy();
            impl_->ccw_rails[r].destroy();
        }
        impl_->tp4_cw_n = impl_->tp4_ccw_n = 0;
#endif
        if (impl_->tcp_fd >= 0) { ::close(impl_->tcp_fd); impl_->tcp_fd = -1; }
        for (int i = 0; i < kMaxWorld; ++i) if (impl_->tp4_fds[i] >= 0) { ::close(impl_->tp4_fds[i]); impl_->tp4_fds[i] = -1; }
        delete impl_;
        impl_ = nullptr;
    }
    if (d_ring_bar_) { cudaFree(d_ring_bar_); d_ring_bar_ = nullptr; }
    if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = nullptr; d_ring_ctrl_ = nullptr; }
    if (h_send_[0]) cudaFreeHost(h_send_[0]);
    if (h_recv_[0]) cudaFreeHost(h_recv_[0]);
    for (int s = 0; s < kRoceSlots; ++s) {
        h_send_[s] = h_recv_[s] = d_send_[s] = d_recv_[s] = nullptr;
        h_tp4_send_ccw_[s] = d_tp4_send_ccw_[s] = nullptr;
        for (int p = 0; p < kTp4Peers; ++p) h_tp4_recv_[s][p] = d_tp4_recv_[s][p] = nullptr;
    }
    for (int s = 0; s < kSmallSlots; ++s) {
        if (h_small_send_[s]) { cudaFreeHost(h_small_send_[s]); h_small_send_[s] = nullptr; }
        if (h_small_recv_[s]) { cudaFreeHost(h_small_recv_[s]); h_small_recv_[s] = nullptr; }
        for (int p = 0; p < kTp4Peers; ++p) {
            if (h_tp4_small_recv_[s][p]) { cudaFreeHost(h_tp4_small_recv_[s][p]); h_tp4_small_recv_[s][p] = nullptr; }
        }
    }
    num_rails_ = 0;
    world_size_ = 1;
}

bool DirectComm::ring_wait_idle() {
    if (!ring_active_ || !h_ring_ctrl_) return true;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    const uint64_t target = ring_expected_seq_;
    while (__atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE) < target) {
        if (__atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) != 0u) return false;
        cpu_relax();
    }
    return true;
}

bool DirectComm::exchange_small(const void* send_buf, void* recv_buf, size_t nbytes) {
    if (world_size_ <= 1) { if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, nbytes); return true; }
#ifdef HY41_HAS_IBVERBS
    if (world_size_ == 2 && num_rails_ > 0 && nbytes > 0 && nbytes <= kMboxOff) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const int ss = small_slot_; small_slot_ ^= 1;
        std::memcpy(h_small_send_[ss], send_buf, nbytes);
        if (!impl_->rails[0].post_write_imm_small(ss, nbytes, impl_->seq++) || !impl_->rails[0].wait_recv()) return false;
        std::memcpy(recv_buf, h_small_recv_[ss], nbytes);
        return true;
    }
#endif
    return (rank_ == 0)
        ? (send_exact(impl_->tcp_fd, send_buf, nbytes) && recv_exact(impl_->tcp_fd, recv_buf, nbytes))
        : (recv_exact(impl_->tcp_fd, recv_buf, nbytes) && send_exact(impl_->tcp_fd, send_buf, nbytes));
}

bool DirectComm::allgather_small(const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (world_size_ <= 1) {
        if (send_buf != recv_all_buf && nbytes > 0) std::memcpy(recv_all_buf, send_buf, nbytes);
        return true;
    }
    uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
    if (is_roce_tp4()) {
#ifdef HY41_HAS_IBVERBS
        if (impl_ && impl_->tp4_cw_n > 0 && impl_->tp4_ccw_n > 0 && nbytes > 0 && nbytes <= kMboxOff) {
            if (ring_active_ && !ring_wait_idle()) return false;
            const int ss = small_slot_; small_slot_ ^= 1;
            std::memcpy(h_small_send_[ss], send_buf, nbytes);
            if (!impl_->tp4_xchg(ss, nbytes, true)) return false;
            std::memcpy(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 1) & 3) * nbytes, h_tp4_small_recv_[ss][kPeerCw],  nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 3) & 3) * nbytes, h_tp4_small_recv_[ss][kPeerCcw], nbytes);
            std::memcpy(dst + static_cast<size_t>((rank_ + 2) & 3) * nbytes, h_tp4_small_recv_[ss][kPeerOpp], nbytes);
            return true;
        }
#endif
        if (!impl_) return false;
        if (rank_ == 0) {
            std::memmove(dst, send_buf, nbytes);
            for (int r = 1; r < 4; ++r) {
                if (!recv_exact(impl_->tp4_fds[r], dst + static_cast<size_t>(r) * nbytes, nbytes)) return false;
            }
            for (int r = 1; r < 4; ++r) {
                if (!send_exact(impl_->tp4_fds[r], dst, 4ULL * nbytes)) return false;
            }
            return true;
        } else {
            return send_exact(impl_->tp4_fds[0], send_buf, nbytes) &&
                   recv_exact(impl_->tp4_fds[0], dst, 4ULL * nbytes);
        }
    }
    // TP=2
    std::memcpy(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
    return exchange_small(send_buf, dst + static_cast<size_t>(rank_ ^ 1) * nbytes, nbytes);
}

bool DirectComm::tcp_barrier() {
    if (world_size_ <= 1) return true;
    uint32_t s = 0x5A5A2026u, r = 0;
    if (is_roce_tp4()) {
        if (!impl_) return false;
        if (rank_ == 0) {
            for (int k = 1; k < 4; ++k) {
                if (!recv_exact(impl_->tp4_fds[k], &r, 4) || r != s) return false;
            }
            for (int k = 1; k < 4; ++k) {
                if (!send_exact(impl_->tp4_fds[k], &s, 4)) return false;
            }
            return true;
        }
        return send_exact(impl_->tp4_fds[0], &s, 4) && recv_exact(impl_->tp4_fds[0], &r, 4) && r == s;
    }
    bool ok = (rank_ == 0)
        ? (send_exact(impl_->tcp_fd, &s, 4) && recv_exact(impl_->tcp_fd, &r, 4))
        : (recv_exact(impl_->tcp_fd, &r, 4) && send_exact(impl_->tcp_fd, &s, 4));
    return ok && r == s;
}

bool DirectComm::mbox_on() const {
#ifdef HY41_HAS_IBVERBS
    if (!ctrl_rdma_ || !impl_) return false;
    if (is_roce_tp4()) return impl_->tp4_cw_n > 0 && impl_->tp4_ccw_n > 0;
    return num_rails_ > 0;
#else
    return false;
#endif
}

bool DirectComm::mbox_send(const void* buf, size_t nbytes) {
#ifdef HY41_HAS_IBVERBS
    if (ring_active_ && !ring_wait_idle()) return false;
    const size_t off = kMboxOff + (mbox_seq_ % kMboxEntries) * kMboxEntry;
    uint8_t* p = static_cast<uint8_t*>(h_small_send_[1]) + off;
    MboxHead m{mbox_seq_++, ctrl_tcp_, static_cast<uint32_t>(nbytes), 0u};
    m.sum = mbox_sum(m, static_cast<const uint8_t*>(buf));
    std::memcpy(p, &m, sizeof(m));
    std::memcpy(p + sizeof(m), buf, nbytes);
    if (is_roce_tp4()) {
        const size_t wlen = sizeof(m) + nbytes;
        return impl_->cw_rails[0].post_write_small_at(1, kPeerCcw, off, wlen) &&
               impl_->ccw_rails[0].post_write_small_at(1, kPeerCw,  off, wlen);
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
    for (size_t i = 0; i < kMboxEntry; i += 8) {
        uint64_t v = __atomic_load_n(reinterpret_cast<const uint64_t*>(p + i), __ATOMIC_RELAXED);
        std::memcpy(e + i, &v, 8);
    }
    MboxHead m; std::memcpy(&m, e, sizeof(m));
    if (m.len != nbytes || m.len > kMboxPayload || m.sum != mbox_sum(m, e + sizeof(m)) || m.tcp != ctrl_tcp_) return false;
#ifdef HY41_HAS_IBVERBS
    if (is_roce_tp4() && rank_ == 1) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const size_t wlen = sizeof(m) + nbytes;
        std::memcpy(static_cast<uint8_t*>(h_small_send_[1]) + off, e, wlen);
        if (!impl_->cw_rails[0].post_write_small_at(1, kPeerCcw, off, wlen)) return false;
    }
#endif
    std::memcpy(buf, e + sizeof(m), nbytes);
    ++mbox_seq_;
    return true;
}

bool DirectComm::bcast_ctrl(void* buf, size_t nbytes) {
    if (world_size_ <= 1) return true;
    ++ctrl_tcp_;
    if (is_roce_tp4()) {
        if (!impl_) return false;
        if (mbox_on()) {
            if (rank_ == 0) {
                uint64_t w = mbox_seq_;
                for (int r = 1; r < 4; ++r) {
                    if (!send_exact(impl_->tp4_fds[r], &w, 8) || !send_exact(impl_->tp4_fds[r], buf, nbytes)) return false;
                }
                return true;
            }
            uint64_t w = 0;
            if (wm_pending_) { w = wm_; wm_pending_ = false; }
            else if (!recv_exact(impl_->tp4_fds[0], &w, 8)) return false;
            if (w != mbox_seq_) return false;
            return recv_exact(impl_->tp4_fds[0], buf, nbytes);
        }
        if (rank_ == 0) {
            for (int r = 1; r < 4; ++r) if (!send_exact(impl_->tp4_fds[r], buf, nbytes)) return false;
            return true;
        }
        return recv_exact(impl_->tp4_fds[0], buf, nbytes);
    }
    if (mbox_on()) {
        if (rank_ == 0) {
            uint64_t w = mbox_seq_;
            return send_exact(impl_->tcp_fd, &w, 8) && send_exact(impl_->tcp_fd, buf, nbytes);
        }
        uint64_t w = 0;
        if (wm_pending_) { w = wm_; wm_pending_ = false; }
        else if (!recv_exact(impl_->tcp_fd, &w, 8)) return false;
        if (w != mbox_seq_) return false;
        return recv_exact(impl_->tcp_fd, buf, nbytes);
    }
    return (rank_ == 0) ? send_exact(impl_->tcp_fd, buf, nbytes) : recv_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::send_step(uint32_t op) { return mbox_on() ? mbox_send(&op, 4) : bcast_ctrl(&op, 4); }

bool DirectComm::recv_op(uint32_t* op) {
    if (!mbox_on()) return bcast_ctrl(op, 4);
    const int ctrl_fd = is_roce_tp4() ? impl_->tp4_fds[0] : impl_->tcp_fd;
    const auto t0 = std::chrono::steady_clock::now();
    bool idle = false;
    for (unsigned n = 0;; ++n) {
        if (wm_pending_ && mbox_seq_ >= wm_) return bcast_ctrl(op, 4);
        if (mbox_take(op, 4)) return true;
        if (!wm_pending_ && (idle || (n & 15u) == 0u)) {
            struct pollfd pf{ctrl_fd, POLLIN, 0};
            if (::poll(&pf, 1, idle ? 1 : 0) > 0) {
                if (!recv_exact(ctrl_fd, &wm_, 8)) return false;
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
    for (;;) {
        if (mbox_take(buf, nbytes)) return true;
        cpu_relax();
    }
}

} // namespace hy41::comm
