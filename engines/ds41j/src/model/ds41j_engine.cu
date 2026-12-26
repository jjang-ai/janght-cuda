// ============================================================================
// ds41j_engine.cu — Full 40-Layer DeepSeek-V4.1-Flash-1214 JANGHT Runtime
//                   (1x DGX Spark TP=1 JANGHT1.4 & 2x DGX Spark TP=2 JANGHT3.0)
//
// Implements:
//  - 40-layer mHC + YaRN 1M CSA2 Sparse Attention (890 B/tok -> ~905 MiB @ 1M!)
//  - Fused Blackwell sm_121a JANGHT (JANGT + JANGH) MoE + MXFP8 Dense Linear
//  - Async SSD-Resident Engram (203 GB on NVMe, 512B STATX_DIOALIGN io_uring,
//    0.000 ms overlapped prefetch + TP=2 auto-broadcast when only Rank 0 has SSD)
//  - 0-ULP Multi-Turn Prefix Caching (exact & checkpointed partial/odd-carry
//    hits, VL image content-hash isolation, per-request cache_salt)
//  - Adaptive Native 3-Layer DSpark + Skeleton SAM Copy Drafter (no hard cap!)
//  - Native 32-Layer 2D-RoPE Vision (VL) with zero clash against DSpark/Cache
//  - Clean-room `janght_capi.h` C ABI (`libds41j.so`) for `janght-serve`!
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_draw.h"
#include "ds41j_pf.h"
#include "ds41j_hostt.h"
#include "ds41j_engine.h"
#include "ds41j_engram_status.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <sys/stat.h>
#include <thread>

namespace ds41j {

// Lookup copies added after the drafter's words: shortest match that counts (DS41J_CHAIN_MIN_MATCH, default 3) and how far to
// trust them in the planner (DS41J_CHAIN_TRUST, 1 = the built-in 0.95 / 0.80 a word).
static int chain_min_match() { static const int v = [] { const char* e = std::getenv("DS41J_CHAIN_MIN_MATCH"); return (e && std::atoi(e) > 0) ? std::atoi(e) : 3; }(); return v; }
static bool chain_off() { static const bool v = [] { const char* e = std::getenv("DS41J_CHAIN_OFF"); return e && std::atoi(e) != 0; }(); return v; }
static double chain_p(double p) { static const double t = [] { const char* e = std::getenv("DS41J_CHAIN_TRUST"); return (e && *e) ? std::atof(e) : 1.0; }(); return p * t; }

// Running tokens per ms of single-user decode (rank 0 only): the speed a lookup copy has to beat.
static double g_plan_tok = 2.0 * 50.0, g_plan_ms = 37.0 * 50.0, g_plan_last = 0.0;
// DS41J_SHORT_PF (default 1): read prompts of up to DS41J_SHORT_PF_ROWS (48) tokens with the expert kernels of the writing path.
// The whole prompt's length decides, and a prompt only reuses saved points read the same way, so the cache cannot change a reply.
// The cutoff is agreed across tensor-parallel ranks at startup, so every rank makes the same cache decisions.
static int& short_prompt_most() {
    static int most = [] {
        const char* e = std::getenv("DS41J_SHORT_PF"); const char* n = std::getenv("DS41J_SHORT_PF_ROWS");
        return (e && *e && std::atoi(e) == 0) ? 0 : ((n && *n) ? std::min(48, std::max(0, std::atoi(n))) : 48);
    }();
    return most;
}
static bool short_prompt(size_t len) { return len <= static_cast<size_t>(short_prompt_most()); }
// PR #37 (credit @Blackwellboy): DS41J_EXACT_TURNS (default 1) starts a new turn from the last prompt checkpoint
// and re-reads the stored reply instead of reusing decode-rounded rows. 0: old behaviour.
static bool exact_turns() {
    static const bool v = [] { const char* e = std::getenv("DS41J_EXACT_TURNS"); return !e || std::atoi(e) != 0; }();
    return v;
}
static bool may_reuse(int read_by, size_t len) {
    return (read_by == 2 && !exact_turns()) || read_by == (short_prompt(len) ? 1 : 0);
}
// A cancelled prompt is reused only as far as every decoder layer has read it.
static bool cut_ok(int clen, size_t prompt_len, int breakpoint) {
    const int end = breakpoint > clen ? std::min(breakpoint, static_cast<int>(prompt_len)) : static_cast<int>(prompt_len);
    return clen <= end - (kSwaWindow + 1) - (kNumLayers - 1 - kNumEncoderLayers) * (kSwaWindow - 1);
}
// PR #38 (credit @Blackwellboy): DS41J_CKPT_MAX bounds host checkpoints across all chats (~5 MiB each).
// Default 160 (~0.8 GiB) on Sparks, unlimited elsewhere; 0 = unlimited. Must match across ranks.
static size_t ckpt_max(bool uma) {
    static const long v = [] { const char* e = std::getenv("DS41J_CKPT_MAX"); return (e && *e) ? std::atol(e) : -1L; }();
    return v > 0 ? static_cast<size_t>(v) : (v < 0 && uma ? 160 : SIZE_MAX);
}
// Rows one Spark writing step may hold for all its replies together, from two replies up.
static int uma_batch_rows(int world_size) {
    static const int env_cap = [] {
        const char* e = std::getenv("DS41J_UMA_BATCH_CAP");
        const int v = (e && *e) ? std::atoi(e) : 0;
        return (v >= 16 && v <= kMaxVerifyRows) ? v : 0;
    }();
    return env_cap > 0 ? env_cap : (world_size >= 4 ? 128 : (world_size >= 2 ? 160 : 64));
}
static int prefill_align() {
    static const int v = [] {
        const char* e = std::getenv("DS41J_PF_ALIGN");
        const int n = (e && *e) ? std::atoi(e) : 2048;
        return (n >= 16 && n <= 2048 && (n & (n - 1)) == 0) ? n : 2048;
    }();
    return v;
}
static int64_t prefix_budget_bytes() {
    const char* e = std::getenv("DS41J_RAM_PREFIX_GIB");
    const double bytes = e ? std::atof(e) * (1ULL << 30) : 0.0;
    return (bytes > 0.0 && bytes < static_cast<double>(INT64_MAX)) ? static_cast<int64_t>(bytes) : 0;
}
static double plan_rate() { return g_plan_tok / g_plan_ms; }
// Several users: measured time of one shared pass. Every extra row costs about the same (4 rows 41 ms, 8 rows 62, 22 rows 118),
// while step_tm_ charges later rows a third of that, so weak guesses looked worth sending. DS41J_MULTI_ROW_MS=0: old prices.
static double multi_row_ms() { static const double v = [] { const char* e = std::getenv("DS41J_MULTI_ROW_MS"); return (e && *e) ? std::atof(e) : -1.0; }(); return v; }
static double g_multi_gain = 1.1;   // recent planned speed with guesses / speed without (rank 0)
static int    g_multi_pause = 0;    // passes left without drafting
static void plan_rate_note(int tokens) {
    const double t = hostt::now() * 1e-3, d = t - g_plan_last;
    g_plan_last = t;
    if (d <= 0.0 || d > 120.0 || tokens <= 0) return;   // a new reply, or a pause
    g_plan_tok = g_plan_tok * 0.99 + tokens;
    g_plan_ms  = g_plan_ms * 0.99 + d;
}

// DS41J_COPY_LEARN: 1 (default) lets copies replace the drafter only as far as copies have been right in this reply
// (two Sparks, one user), 0 whenever the lookup finds a long enough match, 2 never (for measuring the drafter alone).
static int copy_learn() { static const int v = [] { const char* e = std::getenv("DS41J_COPY_LEARN"); return e ? std::atoi(e) : 1; }(); return v; }

namespace {

static std::string dirname_of(const std::string& p) {
    size_t pos = p.find_last_of('/');
    return (pos == std::string::npos) ? "." : p.substr(0, pos);
}

static bool file_readable(const std::string& p) {
    return ::access(p.c_str(), R_OK) == 0;
}

static std::string find_engram_dir(const std::string& pack_path) {
    if (const char* env = std::getenv("DS41J_ENGRAM_DIR")) {
        if (env[0]) {
            std::string e(env);
            if (file_readable(e + "/model-00047-of-00048.safetensors")) return e;
            if (file_readable(e + "/engram/model-00047-of-00048.safetensors")) return e + "/engram";
        }
    }
    std::string base = dirname_of(pack_path);
    std::vector<std::string> cands = {
        base + "/engram",
        base,
        dirname_of(base) + "/engram",
    };
    for (const auto& c : cands) {
        if (file_readable(c + "/model-00047-of-00048.safetensors") &&
            file_readable(c + "/model-00048-of-00048.safetensors")) {
            return c;
        }
    }
    return "";
}

// PR #41 (credit @Blackwellboy): include 2D grid dimensions (height, width) & never return 0 (reserved for no-image).
static uint64_t hash_f32_patches(const float* p, size_t n, uint32_t height, uint32_t width) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ height) * 1099511628211ULL;
    h = (h ^ width)  * 1099511628211ULL;
    const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(u[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static std::vector<std::string> split_csv(const char* s) {
    std::vector<std::string> out;
    if (!s || !s[0]) return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

static bool is_local_pcie_peers(const char* peers) {
    if (!peers || !peers[0]) return true;
    std::string s(peers);
    return (s == "local" || s == "pcie" || s.rfind("pcie:", 0) == 0);
}

static std::vector<int> parse_pcie_device_ids(const char* peers, int world_size) {
    std::vector<int> devs;
    std::string spec;
    if (peers && std::strncmp(peers, "pcie:", 5) == 0) {
        spec = std::string(peers + 5);
    } else if (const char* env = std::getenv("DS41J_GPUS")) {
        if (env[0]) spec = std::string(env);
    }
    if (!spec.empty()) {
        for (const auto& item : split_csv(spec.c_str())) {
            devs.push_back(std::atoi(item.c_str()));
        }
    }
    if (static_cast<int>(devs.size()) < world_size) {
        devs.clear();
        for (int i = 0; i < world_size; ++i) devs.push_back(i);
    }
    devs.resize(static_cast<size_t>(world_size));
    return devs;
}

static std::string resolve_rank_pack_path(const std::string& base_path, int rank) {
    struct stat st{};
    if (::stat(base_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        return base_path + "/rank" + std::to_string(rank) + ".ds41j";
    }
    const std::string r0 = "rank0.ds41j";
    if (base_path.size() >= r0.size() &&
        base_path.compare(base_path.size() - r0.size(), r0.size(), r0) == 0) {
        return base_path.substr(0, base_path.size() - r0.size()) +
               "rank" + std::to_string(rank) + ".ds41j";
    }
    if (rank == 0) return base_path;
    return dirname_of(base_path) + "/rank" + std::to_string(rank) + ".ds41j";
}

// Parse peer IP(s) & port from `--peers` string (e.g. "10.10.4.1:29620,10.10.4.2:29620" or 4-node comma list)
static void parse_peer_endpoint(const char* peers_str, int rank, std::string& peer_ip, int& tcp_port,
                                std::vector<std::string>* all_ips = nullptr) {
    tcp_port = 29620;
    auto parts = split_csv(peers_str);
    if (all_ips) {
        all_ips->clear();
        for (const auto& item : parts) {
            size_t col = item.rfind(':');
            if (col != std::string::npos) {
                all_ips->push_back(item.substr(0, col));
                tcp_port = std::atoi(item.substr(col + 1).c_str());
            } else {
                all_ips->push_back(item);
            }
        }
    }
    std::string target;
    if (parts.size() >= 2) {
        target = parts[rank == 0 ? 1 : 0];
    } else if (parts.size() == 1) {
        target = parts[0];
    }
    if (!target.empty()) {
        size_t col = target.rfind(':');
        if (col != std::string::npos) {
            peer_ip = target.substr(0, col);
            tcp_port = std::atoi(target.substr(col + 1).c_str());
        } else {
            peer_ip = target;
        }
    }
}

// Capture 4-stream mHC mean tap: mean_s(h4[m, s, d]) into d_taps[dst_row, tap_idx, d]
__global__ void __launch_bounds__(256, 4) k_capture_mhc_mean_tap(
    const __nv_bfloat16* __restrict__ h4,         // [M, 4, 5120]
    __nv_bfloat16* __restrict__ taps,             // [cap_rows, 3, 5120]
    int src_row_off, int cap_rows, int tap_idx
) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cap_rows || d >= kHiddenSize) return;
    const int m = src_row_off + r;
    const size_t base = static_cast<size_t>(m) * (4ULL * kHiddenSize);
    const float avg = 0.25f * (
        __bfloat162float(h4[base + 0 * kHiddenSize + d]) +
        __bfloat162float(h4[base + 1 * kHiddenSize + d]) +
        __bfloat162float(h4[base + 2 * kHiddenSize + d]) +
        __bfloat162float(h4[base + 3 * kHiddenSize + d]));
    taps[(static_cast<size_t>(r) * 3 + tap_idx) * kHiddenSize + d] = __float2bfloat16(avg);
}

// Wave 4G: 16B-vectorized 128-row Super-Block pack / unpack / extract for pure-BF16 Decoder Row-Sharding (L20..L36)
// Global row g = sb * (W * b_loc) + r * b_loc + i <-> rank-grouped row r * (n_sb * b_loc) + sb * b_loc + i.
__global__ void __launch_bounds__(256, 4) k_sb_pack_rows_u4(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int n_sb, int b_loc, int W, int row_u4
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(W) * static_cast<size_t>(b_loc) * static_cast<size_t>(row_u4);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % static_cast<size_t>(row_u4));
    const int dst_row = static_cast<int>(idx / static_cast<size_t>(row_u4));
    const int rows_per_r = n_sb * b_loc;
    const int r = dst_row / rows_per_r;
    const int rem = dst_row - r * rows_per_r;
    const int sb = rem / b_loc;
    const int i  = rem - sb * b_loc;
    const int src_row = (sb * W + r) * b_loc + i;
    dst[idx] = src[static_cast<size_t>(src_row) * row_u4 + u];
}

__global__ void __launch_bounds__(256, 4) k_sb_unpack_rows_u4(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int n_sb, int b_loc, int W, int row_u4
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(W) * static_cast<size_t>(b_loc) * static_cast<size_t>(row_u4);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % static_cast<size_t>(row_u4));
    const int dst_row = static_cast<int>(idx / static_cast<size_t>(row_u4));
    const int sb_sz = W * b_loc;
    const int sb = dst_row / sb_sz;
    const int rem = dst_row - sb * sb_sz;
    const int r  = rem / b_loc;
    const int i  = rem - r * b_loc;
    const int src_row = (r * n_sb + sb) * b_loc + i;
    dst[idx] = src[static_cast<size_t>(src_row) * row_u4 + u];
}

__global__ void __launch_bounds__(256, 4) k_sb_extract_rank_rows_u4(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int n_sb, int b_loc, int W, int rank, int row_u4
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(b_loc) * static_cast<size_t>(row_u4);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % static_cast<size_t>(row_u4));
    const int loc_row = static_cast<int>(idx / static_cast<size_t>(row_u4));
    const int sb = loc_row / b_loc;
    const int i  = loc_row - sb * b_loc;
    const int src_row = (sb * W + rank) * b_loc + i;
    dst[idx] = src[static_cast<size_t>(src_row) * row_u4 + u];
}

// Row widths in uint4 (16 B): the q projection and the KV window, both BF16.
constexpr size_t kDecQrU4  = kQLoraRank * sizeof(__nv_bfloat16) / 16;   // 160
constexpr size_t kDecKvU4  = kHeadDim   * sizeof(__nv_bfloat16) / 16;   // 64
constexpr size_t kDecQkvU4 = kDecQrU4 + kDecKvU4;
static_assert(kQLoraRank % 8 == 0 && kHeadDim % 8 == 0);

// Wave 4G-v2: Fused single-collective pack/unpack kernels for small Decoder Row-Sharding payloads (zero extra d_emb copies!)
__global__ void __launch_bounds__(256, 4) k_pack_dec_qkv_ag_u4(
    const uint4* __restrict__ qr,   // [M_loc, kDecQrU4]
    const uint4* __restrict__ kv,   // [M_loc, kDecKvU4]
    uint4* __restrict__ dst,        // [M_loc, kDecQkvU4]
    int M_loc
) {
    const size_t total = static_cast<size_t>(M_loc) * kDecQkvU4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % kDecQkvU4);
    const int r = static_cast<int>(idx / kDecQkvU4);
    dst[idx] = (u < kDecQrU4) ? qr[static_cast<size_t>(r) * kDecQrU4 + u]
                              : kv[static_cast<size_t>(r) * kDecKvU4 + (u - kDecQrU4)];
}

__global__ void __launch_bounds__(256, 4) k_sb_unpack_dec_qkv_u4(
    const uint4* __restrict__ src,  // [W, n_sb * b_loc, kDecQkvU4]
    uint4* __restrict__ qr,         // [M_cur, kDecQrU4]
    uint4* __restrict__ kv,         // [M_cur, kDecKvU4]
    int n_sb, int b_loc, int W
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(W) * static_cast<size_t>(b_loc) * kDecQkvU4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % kDecQkvU4);
    const int dst_row = static_cast<int>(idx / kDecQkvU4);
    const int sb_sz = W * b_loc;
    const int sb = dst_row / sb_sz;
    const int rem = dst_row - sb * sb_sz;
    const int r  = rem / b_loc;
    const int i  = rem - r * b_loc;
    const int src_row = (r * n_sb + sb) * b_loc + i;
    const uint4 v = src[static_cast<size_t>(src_row) * kDecQkvU4 + u];
    if (u < kDecQrU4) qr[static_cast<size_t>(dst_row) * kDecQrU4 + u] = v;
    else              kv[static_cast<size_t>(dst_row) * kDecKvU4 + (u - kDecQrU4)] = v;
}

__global__ void __launch_bounds__(256, 4) k_pack_dec_rtr_ag_u4(
    const uint2* __restrict__ ids,  // [M_loc, 3 u2] (24B)
    const uint2* __restrict__ wts,  // [M_loc, 3 u2] (24B)
    uint4* __restrict__ dst,        // [M_loc, 3 u4] (48B)
    int M_loc
) {
    const size_t total = static_cast<size_t>(M_loc) * 3ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 3ULL);
    const int r = static_cast<int>(idx / 3ULL);
    uint4 v;
    if (u == 0) {
        const uint2 a = ids[static_cast<size_t>(r) * 3ULL + 0];
        const uint2 b = ids[static_cast<size_t>(r) * 3ULL + 1];
        v = make_uint4(a.x, a.y, b.x, b.y);
    } else if (u == 1) {
        const uint2 a = ids[static_cast<size_t>(r) * 3ULL + 2];
        const uint2 b = wts[static_cast<size_t>(r) * 3ULL + 0];
        v = make_uint4(a.x, a.y, b.x, b.y);
    } else {
        const uint2 a = wts[static_cast<size_t>(r) * 3ULL + 1];
        const uint2 b = wts[static_cast<size_t>(r) * 3ULL + 2];
        v = make_uint4(a.x, a.y, b.x, b.y);
    }
    dst[idx] = v;
}

__global__ void __launch_bounds__(256, 4) k_unpack_dec_rtr_ag_u4(
    const uint4* __restrict__ src,  // [M_cur, 3 u4]
    uint2* __restrict__ ids,        // [M_cur, 3 u2]
    uint2* __restrict__ wts,        // [M_cur, 3 u2]
    int M_cur
) {
    const size_t total = static_cast<size_t>(M_cur) * 3ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 3ULL);
    const int r = static_cast<int>(idx / 3ULL);
    const uint4 v = src[idx];
    if (u == 0) {
        ids[static_cast<size_t>(r) * 3ULL + 0] = make_uint2(v.x, v.y);
        ids[static_cast<size_t>(r) * 3ULL + 1] = make_uint2(v.z, v.w);
    } else if (u == 1) {
        ids[static_cast<size_t>(r) * 3ULL + 2] = make_uint2(v.x, v.y);
        wts[static_cast<size_t>(r) * 3ULL + 0] = make_uint2(v.z, v.w);
    } else {
        wts[static_cast<size_t>(r) * 3ULL + 1] = make_uint2(v.x, v.y);
        wts[static_cast<size_t>(r) * 3ULL + 2] = make_uint2(v.z, v.w);
    }
}

__global__ void __launch_bounds__(256, 4) k_pack_dec_scalars_u4(
    const uint4* __restrict__ pre_b, // [M_loc, 1 u4]
    const uint4* __restrict__ post,  // [M_loc, 1 u4]
    const uint4* __restrict__ comb,  // [M_loc, 4 u4]
    uint4* __restrict__ dst,         // [M_loc, 6 u4]
    int M_loc
) {
    const size_t total = static_cast<size_t>(M_loc) * 6ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 6ULL);
    const int r = static_cast<int>(idx / 6ULL);
    uint4 v;
    if (u == 0)      v = pre_b[r];
    else if (u == 1) v = post[r];
    else             v = comb[static_cast<size_t>(r) * 4ULL + (u - 2)];
    dst[idx] = v;
}

__global__ void __launch_bounds__(256, 4) k_sb_pack_dec_scalars_u4(
    const uint4* __restrict__ pre_b, // [M_cur, 1 u4]
    const uint4* __restrict__ post,  // [M_cur, 1 u4]
    const uint4* __restrict__ comb,  // [M_cur, 4 u4]
    uint4* __restrict__ dst,         // [W, n_sb * b_loc, 6 u4]
    int n_sb, int b_loc, int W
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(W) * static_cast<size_t>(b_loc) * 6ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 6ULL);
    const int dst_row = static_cast<int>(idx / 6ULL);
    const int rows_per_r = n_sb * b_loc;
    const int r = dst_row / rows_per_r;
    const int rem = dst_row - r * rows_per_r;
    const int sb = rem / b_loc;
    const int i  = rem - sb * b_loc;
    const int src_row = (sb * W + r) * b_loc + i;
    uint4 v;
    if (u == 0)      v = pre_b[src_row];
    else if (u == 1) v = post[src_row];
    else             v = comb[static_cast<size_t>(src_row) * 4ULL + (u - 2)];
    dst[idx] = v;
}

__global__ void __launch_bounds__(256, 4) k_unpack_dec_scalars_u4(
    const uint4* __restrict__ src,   // [M_loc, 6 u4]
    uint4* __restrict__ pre_b,       // [M_loc, 1 u4]
    uint4* __restrict__ post,        // [M_loc, 1 u4]
    uint4* __restrict__ comb,        // [M_loc, 4 u4]
    int M_loc
) {
    const size_t total = static_cast<size_t>(M_loc) * 6ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 6ULL);
    const int r = static_cast<int>(idx / 6ULL);
    const uint4 v = src[idx];
    if (u == 0)      pre_b[r] = v;
    else if (u == 1) post[r]  = v;
    else             comb[static_cast<size_t>(r) * 4ULL + (u - 2)] = v;
}

__global__ void __launch_bounds__(256, 4) k_sb_unpack_dec_scalars_u4(
    const uint4* __restrict__ src,   // [W, n_sb * b_loc, 6 u4]
    uint4* __restrict__ pre_b,       // [M_cur, 1 u4]
    uint4* __restrict__ post,        // [M_cur, 1 u4]
    uint4* __restrict__ comb,        // [M_cur, 4 u4]
    int n_sb, int b_loc, int W
) {
    const size_t total = static_cast<size_t>(n_sb) * static_cast<size_t>(W) * static_cast<size_t>(b_loc) * 6ULL;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int u = static_cast<int>(idx % 6ULL);
    const int dst_row = static_cast<int>(idx / 6ULL);
    const int sb_sz = W * b_loc;
    const int sb = dst_row / sb_sz;
    const int rem = dst_row - sb * sb_sz;
    const int r  = rem / b_loc;
    const int i  = rem - r * b_loc;
    const int src_row = (r * n_sb + sb) * b_loc + i;
    const uint4 v = src[static_cast<size_t>(src_row) * 6ULL + u];
    if (u == 0)      pre_b[dst_row] = v;
    else if (u == 1) post[dst_row]  = v;
    else             comb[static_cast<size_t>(dst_row) * 4ULL + (u - 2)] = v;
}

// Exact FP64 local shard reduction for prompt_logprobs (computes local max, sum_exp, and target logit if in shard)
__global__ void k_logprobs_shard_stats(
    const float* __restrict__ logits,             // [rows, V_local]
    const int32_t* __restrict__ target_ids,       // [rows] (global id, or -1)
    double* __restrict__ out_max,                 // [rows]
    double* __restrict__ out_sumexp,              // [rows]
    double* __restrict__ out_target_logit,        // [rows] (NaN if not in shard)
    int32_t* __restrict__ out_argmax_id,          // [rows]
    int rows, int V_local, int vocab_offset
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(r) * V_local;

    double lmax = -1e300;
    int32_t lid = vocab_offset;
    for (int v = tid; v < V_local; v += 256) {
        double lv = static_cast<double>(lrow[v]);
        int32_t gid = vocab_offset + v;
        if (lv > lmax || (lv == lmax && gid < lid)) { lmax = lv; lid = gid; }
    }
    __shared__ double sm_m[256];
    __shared__ int32_t sm_id[256];
    sm_m[tid] = lmax; sm_id[tid] = lid;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_m[tid + st] > sm_m[tid] || (sm_m[tid + st] == sm_m[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_m[tid] = sm_m[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    const double rmax = sm_m[0];
    double sexp = 0.0;
    for (int v = tid; v < V_local; v += 256) {
        sexp += exp(static_cast<double>(lrow[v]) - rmax);
    }
    __syncthreads();  // before the sums overwrite the value that all threads read
    sm_m[tid] = sexp;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        out_max[r] = rmax;
        out_sumexp[r] = sm_m[0];
        out_argmax_id[r] = sm_id[0];
        int32_t tgt = target_ids ? target_ids[r] : -1;
        int local_t = tgt - vocab_offset;
        if (local_t >= 0 && local_t < V_local) {
            out_target_logit[r] = static_cast<double>(lrow[local_t]);
        } else {
            out_target_logit[r] = nan("");
        }
    }
}

static int kv_src_idx_for_layer(int l) {
    if (l < 2) return -1;
    if (l < 8) return 0;  // L2
    if (l < 14) return 1; // L8
    if (l < 20) return 2; // L14
    return 3;             // L20
}

static bool is_kv_src_layer(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20;
}

static bool is_idx_src_layer(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}

} // namespace

// ============================================================================
// Lifecycle: init / destroy / info / metrics
// ============================================================================
Engine::~Engine() { destroy(); }

// Wave 2B (credit @Blackwellboy PRs #48/#50/#51 + Blackwell NVFP4):
// Encoder-layer full 64-head attention + whole shared expert weight gather for 4x DGX Spark!
static size_t align256_eng(size_t n) { return (n + 255ULL) & ~size_t{255}; }

__global__ void __launch_bounds__(256, 4) k_add_rows_bf16(
    __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, size_t n
) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2ULL;
    if (i >= n) return;
    const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(a + i);
    const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(b + i);
    const float2 fa = __bfloat1622float2(va);
    const float2 fb = __bfloat1622float2(vb);
    *reinterpret_cast<__nv_bfloat162*>(a + i) = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
}

// Single-collective FFN AG packer/unpacker for [fp4 | sc | ids | wts] (4x fewer RoCE collectives/layer!)
__global__ void __launch_bounds__(256, 4) k_pack_ffn_ag_fp4(
    const uint8_t* __restrict__ fp4, const uint8_t* __restrict__ sc,
    const int32_t* __restrict__ ids, const float* __restrict__ wts,
    uint8_t* __restrict__ dst, int M_loc
) {
    constexpr size_t kFp4Row = kHiddenSize >> 1;  // 2560 B (160 uint4)
    constexpr size_t kScRow  = kHiddenSize >> 5;  //  160 B ( 10 uint4)
    constexpr size_t kIdRow  = kTopK * 4ULL;      //   24 B
    constexpr size_t kRowB   = kFp4Row + kScRow + 2ULL * kIdRow; // 2768 B (16B aligned!)
    const int r = blockIdx.x;
    if (r >= M_loc) return;
    uint8_t* dr = dst + static_cast<size_t>(r) * kRowB;
    const int tid = threadIdx.x;
    if (tid < 160) {
        reinterpret_cast<uint4*>(dr)[tid] = __ldg(reinterpret_cast<const uint4*>(fp4 + static_cast<size_t>(r) * kFp4Row) + tid);
    } else if (tid < 170) {
        const int j = tid - 160;
        reinterpret_cast<uint4*>(dr + kFp4Row)[j] = __ldg(reinterpret_cast<const uint4*>(sc + static_cast<size_t>(r) * kScRow) + j);
    } else if (tid < 176) {
        const int j = tid - 170;
        reinterpret_cast<int32_t*>(dr + kFp4Row + kScRow)[j] = ids[static_cast<size_t>(r) * kTopK + j];
    } else if (tid < 182) {
        const int j = tid - 176;
        reinterpret_cast<float*>(dr + kFp4Row + kScRow + kIdRow)[j] = wts[static_cast<size_t>(r) * kTopK + j];
    }
}

__global__ void __launch_bounds__(256, 4) k_unpack_ffn_ag_fp4(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ fp4, uint8_t* __restrict__ sc,
    int32_t* __restrict__ ids, float* __restrict__ wts,
    int M_tot
) {
    constexpr size_t kFp4Row = kHiddenSize >> 1;
    constexpr size_t kScRow  = kHiddenSize >> 5;
    constexpr size_t kIdRow  = kTopK * 4ULL;
    constexpr size_t kRowB   = kFp4Row + kScRow + 2ULL * kIdRow;
    const int r = blockIdx.x;
    if (r >= M_tot) return;
    const uint8_t* sr = src + static_cast<size_t>(r) * kRowB;
    const int tid = threadIdx.x;
    if (tid < 160) {
        reinterpret_cast<uint4*>(fp4 + static_cast<size_t>(r) * kFp4Row)[tid] = __ldg(reinterpret_cast<const uint4*>(sr) + tid);
    } else if (tid < 170) {
        const int j = tid - 160;
        reinterpret_cast<uint4*>(sc + static_cast<size_t>(r) * kScRow)[j] = __ldg(reinterpret_cast<const uint4*>(sr + kFp4Row) + j);
    } else if (tid < 176) {
        const int j = tid - 170;
        ids[static_cast<size_t>(r) * kTopK + j] = reinterpret_cast<const int32_t*>(sr + kFp4Row + kScRow)[j];
    } else if (tid < 182) {
        const int j = tid - 176;
        wts[static_cast<size_t>(r) * kTopK + j] = reinterpret_cast<const float*>(sr + kFp4Row + kScRow + kIdRow)[j];
    }
}

static size_t mxfp8_slab_bytes_eng(int N, int K, bool with_nvfp4) {
    const size_t w = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t tot = align256_eng(w) + align256_eng(w / 32ULL) +
                 align256_eng(kernels::mxfp8_swizzled_scale_bytes(N, K));
    if (with_nvfp4 && K >= 1024 && (K & 63) == 0 && (N & 15) == 0) {
        tot += align256_eng(kernels::mxfp8_nvfp4_w_bytes(N, K)) +
               align256_eng(kernels::mxfp8_nvfp4_s_bytes(N, K));
    }
    return tot;
}

static size_t reclaimable_free_bytes_eng(bool uma) {
    size_t vfree = 0, vtot = 0;
    CUDA_CHECK(cudaMemGetInfo(&vfree, &vtot));
    if (FILE* f = uma ? std::fopen("/proc/meminfo", "r") : nullptr) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
        }
        std::fclose(f);
        vfree = std::max<size_t>(vfree, static_cast<size_t>(kb) * 1024ULL);
    }
    return vfree;
}

bool Engine::alloc_full_attn(bool with_shared, bool with_nvfp4) {
    const int W = weights_.world_size;
    size_t tot = 0;
    for (int l = 0; l < kNumEncoderLayers; ++l) {
        const auto& lw = weights_.layers[l];
        if (!lw.wq_b.valid() || !lw.wo_a.valid() || !lw.wo_b.valid() || !lw.attn_sink) {
            return false;
        }
        if (lw.wq_b.N != kNumHeads * kHeadDim / W || lw.wq_b.K != kQLoraRank ||
            lw.wo_a.N != kOGroups * kOLoraRank / W || lw.wo_a.K != kNumHeads * kHeadDim / kOGroups ||
            lw.wo_b.N != kHiddenSize || lw.wo_b.K != kOGroups * kOLoraRank / W) {
            return false;
        }
        tot += mxfp8_slab_bytes_eng(lw.wq_b.N * W, lw.wq_b.K, with_nvfp4) +
               mxfp8_slab_bytes_eng(lw.wo_a.N * W, lw.wo_a.K, with_nvfp4) +
               mxfp8_slab_bytes_eng(lw.wo_b.N, lw.wo_b.K * W, with_nvfp4) +
               align256_eng(kNumHeads * sizeof(float));
        if (with_shared) {
            tot += 2ULL * mxfp8_slab_bytes_eng(kMoeInterSize, kHiddenSize, with_nvfp4) +
                   mxfp8_slab_bytes_eng(kHiddenSize, kMoeInterSize, with_nvfp4);
        }
    }
    constexpr size_t kSpare = 4ULL << 30;
    const size_t avail = reclaimable_free_bytes_eng(weights_.is_uma);
    const size_t parts = static_cast<size_t>(kHiddenSize) * kOGroups * kOLoraRank; // 40 MiB scratch
    bool room = avail >= tot + parts + kSpare;
    const bool got = room &&
                     cudaMalloc(&d_full_attn_slab_, tot) == cudaSuccess &&
                     cudaMalloc(&d_full_attn_parts_, parts) == cudaSuccess;
    if (!got) {
        (void)cudaGetLastError();
        drop_full_attn();
        std::printf("[ds41j] Rank %d: DS41J_SPARK_HEADS off (needs %.1f GiB + 4 GiB spare, %.1f GiB free)\n",
                    weights_.rank, tot / 1073741824.0, avail / 1073741824.0);
        return false;
    }
    full_attn_bytes_ = tot;
    return true;
}

void Engine::drop_full_attn() {
    full_attn_.clear();
    full_attn_bytes_ = 0;
    own_shared_ = false;
    if (d_full_attn_slab_)  { cudaFree(d_full_attn_slab_);  d_full_attn_slab_  = nullptr; }
    if (d_full_attn_parts_) { cudaFree(d_full_attn_parts_); d_full_attn_parts_ = nullptr; }
}

template <typename G>
void Engine::gather_full_attn(bool with_shared, bool with_nvfp4, G&& gather) {
    const int W_i = weights_.world_size;
    const size_t W = static_cast<size_t>(W_i);
    uint8_t* at = d_full_attn_slab_;
    auto take = [&](size_t n) { uint8_t* p = at; at += align256_eng(n); return p; };
    uint8_t* const d_parts = d_full_attn_parts_;

    auto gather_cols = [&](const uint8_t* src, uint8_t* dst, size_t rows, size_t cols) {
        gather(src, d_parts, rows * cols);
        for (size_t p = 0; p < W; ++p) {
            CUDA_CHECK(cudaMemcpy2DAsync(dst + p * cols, W * cols, d_parts + p * rows * cols,
                                         cols, cols, rows, cudaMemcpyDeviceToDevice, stream_));
        }
    };
    auto build_nvf4 = [&](MxFp8Linear& f) {
        if (!with_nvfp4 || f.K < 1024 || (f.K & 63) != 0 || (f.N & 15) != 0) return;
        uint8_t* dw = take(kernels::mxfp8_nvfp4_w_bytes(f.N, f.K));
        uint8_t* ds = take(kernels::mxfp8_nvfp4_s_bytes(f.N, f.K));
        f.nvfp4_gscale = kernels::mxfp8_build_nvfp4_shadow_gpu(f.weight, f.scales_raw, dw, ds, f.N, f.K, stream_);
        f.w_nvfp4 = dw;
        f.s_nvfp4 = ds;
    };
    auto full = [&](const MxFp8Linear& part, bool by_col) {
        MxFp8Linear f{};
        f.N = by_col ? part.N : part.N * W_i;
        f.K = by_col ? part.K * W_i : part.K;
        const size_t w = static_cast<size_t>(f.N) * f.K, rows = part.N, cols = part.K;
        uint8_t* weight = take(w);
        uint8_t* raw    = take(w / 32ULL);
        uint8_t* swz    = take(kernels::mxfp8_swizzled_scale_bytes(f.N, f.K));
        if (by_col) {
            gather_cols(part.weight,     weight, rows, cols);
            gather_cols(part.scales_raw, raw,    rows, cols / 32ULL);
        } else {
            gather(part.weight,     weight, rows * cols);
            gather(part.scales_raw, raw,    rows * cols / 32ULL);
        }
        kernels::mxfp8_swizzle_scales_gpu(raw, swz, f.N, f.K, stream_);
        f.weight = weight; f.scales_raw = raw; f.scales_swz = swz;
        build_nvf4(f);
        return f;
    };
    // Gather shared expert across any rank cut (576/576/576/576 on Native TP4 OR 640/640/512/512 on JANGHT TP4!)
    int32_t sh_cuts[comm::kMaxWorld]{};
    int32_t sh_offs[comm::kMaxWorld]{};
    if (with_shared) {
        int32_t my_cut = weights_.layers[0].shared_w1.N;
        if (!comm_.allgather_small(&my_cut, sh_cuts, sizeof(int32_t))) die("Shared cut allgather failed");
        int32_t acc = 0;
        for (int p = 0; p < W_i; ++p) { sh_offs[p] = acc; acc += sh_cuts[p]; }
    }
    auto full_shared = [&](const MxFp8Linear& part, bool by_col) {
        MxFp8Linear f{};
        f.N = by_col ? part.N : kMoeInterSize;
        f.K = by_col ? kMoeInterSize : part.K;
        const size_t w = static_cast<size_t>(f.N) * f.K;
        uint8_t* weight = take(w);
        uint8_t* raw    = take(w / 32ULL);
        uint8_t* swz    = take(kernels::mxfp8_swizzled_scale_bytes(f.N, f.K));
        for (int sc = 0; sc < 2; ++sc) {
            const size_t row_b = static_cast<size_t>(f.K) / (sc ? 32ULL : 1ULL);
            auto bytes_of = [&](size_t cut) {
                return by_col ? static_cast<size_t>(f.N) * (sc ? cut / 32ULL : cut) : cut * row_b;
            };
            size_t widest = 0;
            for (int p = 0; p < W_i; ++p) widest = std::max<size_t>(widest, bytes_of(static_cast<size_t>(sh_cuts[p])));
            uint8_t* const mine = d_parts + W * widest;
            uint8_t* const dst  = sc ? raw : weight;
            CUDA_CHECK(cudaMemcpyAsync(mine, sc ? part.scales_raw : part.weight,
                                       bytes_of(static_cast<size_t>(sh_cuts[weights_.rank])),
                                       cudaMemcpyDeviceToDevice, stream_));
            gather(mine, d_parts, widest);
            for (int p = 0; p < W_i; ++p) {
                const uint8_t* from = d_parts + static_cast<size_t>(p) * widest;
                const size_t start = static_cast<size_t>(sh_offs[p]);
                const size_t len   = static_cast<size_t>(sh_cuts[p]);
                if (by_col) {
                    const size_t at0  = sc ? (start / 32ULL) : start;
                    const size_t cols = sc ? (len / 32ULL)   : len;
                    CUDA_CHECK(cudaMemcpy2DAsync(dst + at0, row_b, from, cols, cols,
                                                 static_cast<size_t>(f.N), cudaMemcpyDeviceToDevice, stream_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(dst + start * row_b, from, len * row_b,
                                               cudaMemcpyDeviceToDevice, stream_));
                }
            }
        }
        kernels::mxfp8_swizzle_scales_gpu(raw, swz, f.N, f.K, stream_);
        f.weight = weight; f.scales_raw = raw; f.scales_swz = swz;
        build_nvf4(f);
        return f;
    };

    full_attn_.resize(kNumEncoderLayers);
    for (int l = 0; l < kNumEncoderLayers; ++l) {
        const auto& lw = weights_.layers[l];
        auto& fa = full_attn_[l];
        fa.wq_b = full(lw.wq_b, false);
        fa.wo_a = full(lw.wo_a, false);
        fa.wo_b = full(lw.wo_b, true);
        uint8_t* sink = take(kNumHeads * sizeof(float));
        gather(lw.attn_sink, sink, (kNumHeads / W) * sizeof(float));
        fa.attn_sink = reinterpret_cast<const float*>(sink);
        if (with_shared) {
            fa.shared_w1 = full_shared(lw.shared_w1, false);
            fa.shared_w3 = full_shared(lw.shared_w3, false);
            fa.shared_w2 = full_shared(lw.shared_w2, true);
        }
    }
    own_shared_ = with_shared;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cudaFree(d_full_attn_parts_);
    d_full_attn_parts_ = nullptr;
}

janght_rc_t Engine::init(const janght_config_t& cfg, int device_id, comm::PcieCommGroup* pcie_group) {
    destroy();
    if (cfg.abi_version != JANGHT_CAPI_VERSION || cfg.struct_size != sizeof(janght_config_t)) return JANGHT_ERR_ABI_VERSION;
    if (cfg.world_size != 1u && cfg.world_size != 2u && cfg.world_size != 4u) {
        std::fprintf(stderr, "[ds41j] Unsupported world_size=%u (ds41j supports 1, 2, or 4 GPUs)\n", cfg.world_size);
        return JANGHT_ERR_BAD_ARG;
    }
    if (cfg.rank >= cfg.world_size || !cfg.pack_path || !cfg.pack_path[0]) {
        return JANGHT_ERR_BAD_ARG;
    }

    cfg_ = cfg;
    device_id_ = device_id;
    if (cfg_.max_ctx_len == 0) cfg_.max_ctx_len = kMaxCtx;
    if (cfg_.max_ctx_len > static_cast<uint32_t>(kMaxCtx)) cfg_.max_ctx_len = kMaxCtx;
    if (cfg_.kv_pool_tokens == 0) cfg_.kv_pool_tokens = cfg_.max_ctx_len;
    const char* env_kv = std::getenv("DS41J_KV_POOL_TOKENS");
    if (!env_kv || !*env_kv) env_kv = std::getenv("DS41_KV_TOKENS");
    if (env_kv && *env_kv) {
        long kv = std::atol(env_kv);
        if (kv >= 16384 && kv <= static_cast<long>(kMaxCtx * 8)) cfg_.kv_pool_tokens = static_cast<uint32_t>(kv);
    }
    if (cfg_.max_slots == 0 || cfg_.max_slots > 64) cfg_.max_slots = 16;

    if (const char* env = std::getenv("DS41J_DISABLE_SPEC")) {
        disable_spec_ = (std::atoi(env) != 0);
    }
    if (const char* env = std::getenv("DS41J_DISABLE_GRAPHS")) {
        disable_graphs_ = (std::atoi(env) != 0);
    }
    if (const char* env = std::getenv("DS41J_PREFILL_CHUNK")) {
        int c = std::atoi(env);
        if (c >= 64 && c <= 32768) max_prefill_chunk_ = c;
    }

    CUDA_CHECK(cudaSetDevice(device_id_));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_,      cudaStreamNonBlocking, least_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_aux_,  cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_comm_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_mhc_go_,   cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_mhc_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_shr_done_, cudaEventDisableTiming));
    for (int h = 0; h < 2; ++h) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_qkv_[h],      cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ag_att_[h],   cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_att_[h],      cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_att_rs_[h],   cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ffn_prep_[h], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ffn_ag_[h],   cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_comb_[h], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ffn_rs_[h],   cudaEventDisableTiming));
    }

    // 1. Initialize Unified Comm (TP=1 no-op, RTX PRO PCIe P2P TP=2/4, or Spark RoCEv2 TP=2)
    {
        comm::CommConfig cc{};
        cc.rank = static_cast<int>(cfg_.rank);
        cc.world_size = static_cast<int>(cfg_.world_size);
        if (cc.world_size > 1) {
            if (pcie_group != nullptr) {
                cc.transport = comm::TransportKind::PcieP2p;
                cc.pcie_group = pcie_group;
            } else {
                cc.transport = (cc.world_size == 4) ? comm::TransportKind::RoceTp4 : comm::TransportKind::RoceTp2;
                parse_peer_endpoint(cfg_.peers, cc.rank, cc.peer_ip, cc.tcp_port, &cc.all_peer_ips);
                cc.ib_devs = split_csv(cfg_.verbs);
                // Leave cc.ib_devs empty when --verbs is omitted so DirectComm::init() runs
                // automatic IPv4 /24 cross-rank RoCEv2 subnet pairing (handles crossed f0<->f1 cabling!).
            }
        }
        std::string err;
        if (!comm_.init(cc, &err)) {
            std::fprintf(stderr, "[ds41j] Comm init failed: %s\n", err.c_str());
            destroy();
            return JANGHT_ERR_INTERNAL;
        }
    }

    if (cfg_.world_size == 4) comm_.loading_tp4(true);
    // 2. Load 4 KiB O_DIRECT rank weights into GDDR7 slab (+ cold-first zero-copy host offload if needed!)
    {
        const bool dcp_kv = comm_.is_pcie_p2p();
        const int kv_ws = dcp_kv ? static_cast<int>(cfg_.world_size) : 1;
        const size_t est_kv_b = (static_cast<size_t>(cfg_.kv_pool_tokens) * kKvBytesPerTok) / kv_ws +
                                static_cast<size_t>(cfg_.max_slots) * 6ULL * 1024ULL * 1024ULL;
        // Exact workspace footprint (~1.75 GiB @ Mmax=2048 incl. swz scales + CUDA graphs) + 400 MiB safety
        size_t reserve_b = est_kv_b + 2150ULL * 1024ULL * 1024ULL;
        if (const char* env = std::getenv("DS41J_VRAM_RESERVE_MIB")) {
            int mb = std::atoi(env);
            if (mb >= 512) reserve_b = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
        }
        const bool load_vis = (cfg_.enable_vision != 0) && (cfg_.rank == 0);
        std::string err;
        if (!weights_.load_from_pack(cfg_.pack_path, load_vis, &err, device_id_, reserve_b)) {
            std::fprintf(stderr, "[ds41j] Weight load failed (rank %u dev %d): %s\n",
                         cfg_.rank, device_id_, err.c_str());
            destroy();
            return JANGHT_ERR_INTERNAL;
        }
        if (weights_.world_size != static_cast<int>(cfg_.world_size) ||
            weights_.rank != static_cast<int>(cfg_.rank)) {
            std::fprintf(stderr, "[ds41j] Pack rank/world (%d/%d) != cfg (%u/%u)\n",
                         weights_.rank, weights_.world_size, cfg_.rank, cfg_.world_size);
            destroy();
            return JANGHT_ERR_BAD_ARG;
        }
    }

    heads_local_    = kNumHeads / weights_.world_size;
    o_groups_local_ = kOGroups / weights_.world_size;
    i_rank_         = weights_.i_rank;
    v_local_        = weights_.head.N;
    vocab_offset_   = weights_.rank * v_local_;
    std::memcpy(&startup_digest_, weights_.model_hash, sizeof(startup_digest_));

    // 3. Initialize SSD-Resident Engram (203 GB stays on NVMe; single-process PCIe uses Rank-0-only + P2P bcast!)
    {
        std::string ed = find_engram_dir(cfg_.pack_path);
        const bool open_here = (!comm_.is_pcie_p2p()) || (weights_.rank == 0);
        table_status_ = JANGHT_OK;
        bool local_ok = false;
        const bool attempted = open_here && !ed.empty() && weights_.engram_meta.valid;
        if (attempted) {
            engram::EngramConfig ec{};
            ec.engram_dir = ed;
            // Wave 5A-1: 16 parallel io_uring workers (slot_stride=512B -> 4 MiB memlock!) + auto resident scales + 32 GiB FP8 cache!
            ec.num_workers = 16;
            if (const char* mb = std::getenv("DS41J_ENGRAM_CACHE_MIB")) {
                ec.ram_cache_bytes = static_cast<size_t>(std::max(64, std::atoi(mb))) * 1024ULL * 1024ULL;
            } else if (const char* gb = std::getenv("DS41J_ENGRAM_RAM_GIB")) {
                ec.ram_cache_bytes = static_cast<size_t>(std::max(1, std::atoi(gb))) * (1ULL << 30);
            }
            std::string err;
            local_ok = engram_.init(weights_.engram_meta, ec, &err);
            if (!local_ok) {
                std::fprintf(stderr, "[ds41j] Warning: Engram init failed (%s)\n", err.c_str());
            }
        }
        if (!comm_.is_distributed()) {
            if (attempted && !local_ok) { destroy(); return JANGHT_ERR_ENGRAM; }
            engram_mode_ = local_ok ? 1 : 0;
        } else {
            // Barrier over TCP before RDMA allgather so Rank 1 waits cleanly while Rank 0 opens NVMe Engram
            if (!comm_.tcp_barrier()) {
                std::fprintf(stderr, "[ds41j] Startup barrier failed on rank %d\n", weights_.rank);
                destroy();
                return JANGHT_ERR_INTERNAL;
            }
            // Reject older readers before the first sample. No additional startup message.
            constexpr int32_t table_protocol = 0x45480000;
            int32_t my_ok = table_protocol | (local_ok ? 1 : attempted ? 2 : 0);
            int32_t all_ok[comm::kMaxWorld]{};
            if (!comm_.allgather_small(&my_ok, all_ok, sizeof(int32_t))) {
                std::fprintf(stderr, "[ds41j] Engram allgather failed on rank %d\n", weights_.rank);
                destroy();
                return JANGHT_ERR_INTERNAL;
            }
            bool every_ok = true;
            for (int r = 0; r < weights_.world_size; ++r) {
                if (all_ok[r] != table_protocol && all_ok[r] != (table_protocol | 1)) {
                    std::fprintf(stderr, "[ds41j] Rank %d could not open Engram tables or uses an incompatible build. Check files and versions.\n", r);
                    destroy();
                    return JANGHT_ERR_ENGRAM;
                }
                all_ok[r] &= 1;
                if (!all_ok[r]) every_ok = false;
            }
            if (every_ok)      engram_mode_ = 1; // Every node has local NVMe Engram
            else if (all_ok[0]) engram_mode_ = 2; // Rank 0 reads NVMe & broadcasts 6.3KB/tok raw FP8 via P2P/RoCE!
            else                engram_mode_ = 0;
        }
        if (weights_.rank == 0) {
            const auto est = engram_.stats();
            std::printf("[ds41j] Engram mode=%d (%s, io_uring=%d, dio_align=%u B, res_scales=%d, cache=%zu MiB FP8)\n", engram_mode_,
                        engram_mode_ == 1 ? "local NVMe io_uring"
                                          : (engram_mode_ == 2 ? "Rank0 NVMe + P2P/RoCE raw-FP8 bcast" : "disabled"),
                        (int)est.io_uring_active, est.dio_align_bytes, (int)est.resident_scales, est.cache_budget_mib);
        }
        // PR #61 (credit @Blackwellboy): Every rank with the tables reports how many io_uring workers opened.
        if (engram_.available()) {
            const auto est = engram_.stats();
            std::printf("[ds41j] Rank %d: Engram io_uring on %d of %d workers%s%s\n", weights_.rank, est.io_uring_workers, est.workers,
                        est.io_uring_workers < est.workers ? ", the rest use slow single reads: " : "",
                        est.io_uring_workers < est.workers ? std::strerror(est.io_uring_errno) : "");
        }
    }

    // 4. Sync KV pool / slot config from Rank 0 & auto-size prefill chunk based on minimum free VRAM across ranks:
    //      - DGX Spark UMA (121 GiB): default 1M KV (~902 MiB) when <20 GiB free (unless user overrides),
    //        and chunk=8192 on 2x Spark (>= 10 GiB free; 4096 from 8 GiB) / chunk=2048 on 1x Spark.
    //      - RTX PRO 6000 (96 GiB/GPU): >=30 GiB -> 8192, >=20 GiB -> 4096, <20 GiB -> 2048.
    {
        size_t vfree = 0, vtot = 0;
        cudaMemGetInfo(&vfree, &vtot);
        if (weights_.is_uma &&
            std::getenv("DS41J_KV_POOL_TOKENS") == nullptr &&
            std::getenv("DS41_KV_TOKENS") == nullptr &&
            vfree < (20ULL << 30) &&
            cfg_.kv_pool_tokens > static_cast<uint32_t>(kMaxCtx)) {
            cfg_.kv_pool_tokens = static_cast<uint32_t>(kMaxCtx);
        }
        bool chunk_explicit = (std::getenv("DS41J_PREFILL_CHUNK") != nullptr);
        loop_guard_enabled_ = ThinkLoopGuard::env_enabled();
        if (comm_.is_distributed()) {
            const uint32_t sync_flags = (loop_guard_enabled_ ? 1u : 0u) |
                                        (disable_graphs_     ? 2u : 0u) |
                                        (disable_spec_       ? 4u : 0u);
            uint32_t sync_cfg[5] = {
                cfg_.max_ctx_len,
                cfg_.kv_pool_tokens,
                cfg_.max_slots,
                chunk_explicit ? static_cast<uint32_t>(max_prefill_chunk_) : 0u,
                sync_flags
            };
            if (!comm_.bcast_ctrl(sync_cfg, sizeof(sync_cfg))) {
                std::fprintf(stderr, "[ds41j] Startup config broadcast failed on rank %d\n", weights_.rank);
                destroy();
                return JANGHT_ERR_INTERNAL;
            }
            cfg_.max_ctx_len  = sync_cfg[0];
            cfg_.kv_pool_tokens = sync_cfg[1];
            cfg_.max_slots      = sync_cfg[2];
            chunk_explicit = (sync_cfg[3] >= 64u && sync_cfg[3] <= 32768u);
            if (chunk_explicit) {
                max_prefill_chunk_ = static_cast<int>(sync_cfg[3]);
            }
            loop_guard_enabled_ = (sync_cfg[4] & 1u) != 0u;
            disable_graphs_     = (sync_cfg[4] & 2u) != 0u;
            disable_spec_       = (sync_cfg[4] & 4u) != 0u;
        }
        if (!chunk_explicit) {
            // The 10 GiB step assumes the default 1M-token KV pool; a bigger pool (890 B/token, all on each rank over
            // RoCE) is allocated after this, so it comes off the free memory before the 8192/16384 step is chosen.
            // Four Sparks: 16384 from 16 GiB. With 17.3-17.9 GiB free here, 81K prompts and 8 users never went under 13 GiB.
            const int kv_split = comm_.is_pcie_p2p() ? std::max(1, weights_.world_size) : 1;
            const size_t kv_extra = (cfg_.kv_pool_tokens > (1u << 20))
                ? static_cast<size_t>(cfg_.kv_pool_tokens - (1u << 20)) * 890u / static_cast<size_t>(kv_split) : 0;
            const size_t vfree_after_kv = (vfree > kv_extra) ? vfree - kv_extra : 0;
            int32_t tier = weights_.is_uma
                ? ((vfree >= (4500ULL << 20))
                    ? ((weights_.world_size >= 2 && vfree_after_kv >= (24ULL << 30)) ? 32768
                       : ((weights_.world_size >= 2 && vfree_after_kv >= ((weights_.world_size == 4 ? 16ULL : 20ULL) << 30)) ? 16384
                          : ((weights_.world_size == 1 && vfree_after_kv >= (8500ULL << 20)) ? 12288
                             : (vfree_after_kv >= ((weights_.world_size >= 2) ? (10ULL << 30) : (6500ULL << 20)) ? 8192
                                : (vfree_after_kv >= (4500ULL << 20) ? 4096 : 2048)))))
                    : 2048)
                : ((vfree >= (30ULL << 30)) ? 8192 : ((vfree >= (20ULL << 30)) ? 4096 : 2048));
            if (comm_.is_distributed()) {
                int32_t all_tiers[comm::kMaxWorld]{};
                if (!comm_.allgather_small(&tier, all_tiers, sizeof(int32_t))) {
                    std::fprintf(stderr, "[ds41j] Prefill tier allgather failed on rank %d\n", weights_.rank);
                    destroy();
                    return JANGHT_ERR_INTERNAL;
                }
                for (int r = 0; r < weights_.world_size; ++r) {
                    if (all_tiers[r] > 0 && all_tiers[r] < tier) tier = all_tiers[r];
                }
            }
            max_prefill_chunk_ = tier;
            std::printf("[ds41j] Rank %d: prefill chunk %d (%.1f GiB free here)\n", weights_.rank, tier, vfree / 1073741824.0);
        }
    }

    // 4b. Allocate Workspaces, Zero-Duplication DCP=TP 890 B/tok Paged FP4 KV Pool,
    //     512B On-The-Fly RoPE inv_freq, and DSpark Drafter!
    const int Mmax = std::max(max_prefill_chunk_, kMaxVerifyRows);   // writing steps share these buffers
    const int kv_ws   = comm_.is_pcie_p2p() ? weights_.world_size : 1;
    const int kv_rank = comm_.is_pcie_p2p() ? weights_.rank : 0;
    const int max_lin_m = (heads_local_ <= 16) ? 64 : ((heads_local_ <= 32) ? 48 : (weights_.is_uma ? 32 : 16));
    if (!mws_.init(Mmax, 32768, max_lin_m) ||
        !moe_ws_.init(Mmax, i_rank_) ||
        !kv_pool_.init(static_cast<int>(cfg_.max_slots),
                       static_cast<int>(cfg_.kv_pool_tokens),
                       static_cast<int>(cfg_.max_ctx_len),
                       kv_rank, kv_ws) ||
        !aws_.init(Mmax, static_cast<int>(cfg_.max_ctx_len), heads_local_, kv_ws, kv_pool_.local_pages())) {
        std::fprintf(stderr, "[ds41j] Workspace/KV allocation failed on rank %d dev %d\n",
                     weights_.rank, device_id_);
        destroy();
        return JANGHT_ERR_MEMORY_FLOOR;
    }
    max_logits_rows_ = std::max(64, aws_.split_kv_cap);

    // Register peer KV pool pointers across GPUs for zero-duplication DCP=TP!
    if (comm_.is_pcie_p2p()) {
        auto* grp = comm_.pcie_group();
        grp->register_kv_pool(weights_.rank, kv_pool_.d_comp_kv(), kv_pool_.d_idx_k());
        kv_pool_.bind_peer_ptrs(grp->kv_comp_ptrs, grp->kv_idx_ptrs, grp->kv_world_size, weights_.rank);
    }

    // Compact 512-byte RoPE inv_freq arrays (saves 537 MiB/GPU vs 1M lookup tables!)
    CUDA_CHECK(cudaMalloc(&d_ord_inv_freq_,  32ULL * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_yarn_inv_freq_, 32ULL * sizeof(double)));
    kernels::rope_build_inv_freqs(d_ord_inv_freq_, d_yarn_inv_freq_, stream_);

    // Startup-replicate full embed [129280, 5120] on 2x / 4x Spark RoCEv2 ->
    // eliminates embed AllReduce at the start of EVERY target & DSpark step! (0 B on 1x / RTX PRO!)
    embed_active_    = weights_.embed;
    embed_vocab_off_ = vocab_offset_;
    if (weights_.is_uma && comm_.is_distributed() && !comm_.is_pcie_p2p() && weights_.embed.valid()) {
        const auto& em = weights_.embed;
        const size_t W = static_cast<size_t>(weights_.world_size);
        // The copy needs every rank. If one has no room, none may start it, or the others wait for ever.
        auto alloc_full_embed = [&](size_t bytes) {
            int32_t have = (cudaMalloc(&d_embed_full_slab_, bytes) == cudaSuccess) ? 1 : 0;
            int32_t all_h[comm::kMaxWorld]{};
            if (!comm_.allgather_small(&have, all_h, sizeof(int32_t))) die("Full embed consensus failed");
            if (std::count(all_h, all_h + weights_.world_size, 1) == weights_.world_size) return true;
            if (have) cudaFree(d_embed_full_slab_);
            d_embed_full_slab_ = nullptr;
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ds41j] Rank %d: no room for the full embed (%.1f MiB) %s, keeping it sharded\n",
                         weights_.rank, bytes / (1024.0 * 1024.0), have ? "on another rank" : "here");
            return false;
        };
        int slot = 0;   // the peer writes our buffer without waiting for us: alternate, so it never hits a piece still being copied out
        auto allgather_bytes = [&](const void* d_src, uint8_t* d_dst, size_t rank_b) {
            if (comm_.is_roce_tp4()) {
                comm_.allgather_bytes_gpu(d_src, d_dst, rank_b, stream_);
                return;
            }
            const int my_r   = weights_.rank;
            const int peer_r = my_r ^ 1;
            CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(my_r) * rank_b,
                                       d_src, rank_b, cudaMemcpyDeviceToDevice, stream_));
            const size_t cap = comm_.slot_capacity();
            for (size_t off = 0; off < rank_b; off += cap) {
                const size_t cur = std::min(cap, rank_b - off);
                CUDA_CHECK(cudaMemcpyAsync(comm_.d_send_bf16(slot),
                                           static_cast<const uint8_t*>(d_src) + off,
                                           cur, cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                if (!comm_.rdma_exchange_pinned(slot, cur)) die("Startup embed replication RDMA failed");
                CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(peer_r) * rank_b + off,
                                           comm_.d_recv_bf16(slot), cur, cudaMemcpyDeviceToDevice, stream_));
                slot ^= 1;
            }
        };
        if (em.bits == 16) {
            const size_t w_rank_b = static_cast<size_t>(em.N) * static_cast<size_t>(em.K) * sizeof(__nv_bfloat16);
            const size_t tot_b    = W * w_rank_b;
            if (alloc_full_embed(tot_b)) {
                allgather_bytes(em.bf16_weight, d_embed_full_slab_, w_rank_b);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                embed_active_.bf16_weight = d_embed_full_slab_;
                embed_active_.weight      = nullptr;
                embed_active_.scales      = nullptr;
                embed_active_.biases      = nullptr;
                embed_active_.N           = em.N * weights_.world_size;
                embed_active_.K           = em.K;
                embed_active_.bits        = 16;
                embed_active_.w_i4        = nullptr;
                embed_active_.s_i4        = nullptr;
                embed_vocab_off_          = 0;
                std::printf("[ds41j] Rank %d: Replicated full BF16 embed [V=%d, %.1f MiB] (0 embed AllReduce!)\n",
                            weights_.rank, embed_active_.N, tot_b / (1024.0 * 1024.0));
            }
        } else {
            const size_t w_rank_b  = static_cast<size_t>(em.N) * ((static_cast<size_t>(em.K) * em.bits) >> 5) * sizeof(uint32_t);
            const size_t sb_rank_b = static_cast<size_t>(em.N) * (static_cast<size_t>(em.K) >> 6) * sizeof(uint16_t);
            const size_t off_sc = (W * w_rank_b + 255ULL) & ~255ULL;
            const size_t off_bi = (off_sc + W * sb_rank_b + 255ULL) & ~255ULL;
            const size_t tot_b  = off_bi + W * sb_rank_b;
            if (alloc_full_embed(tot_b)) {
                allgather_bytes(em.weight, d_embed_full_slab_,          w_rank_b);
                allgather_bytes(em.scales, d_embed_full_slab_ + off_sc, sb_rank_b);
                allgather_bytes(em.biases, d_embed_full_slab_ + off_bi, sb_rank_b);
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                embed_active_.weight = reinterpret_cast<const uint32_t*>(d_embed_full_slab_);
                embed_active_.scales = d_embed_full_slab_ + off_sc;
                embed_active_.biases = d_embed_full_slab_ + off_bi;
                embed_active_.N      = em.N * weights_.world_size;
                embed_active_.K      = em.K;
                embed_active_.bits   = em.bits;
                embed_active_.w_i4   = nullptr;
                embed_active_.s_i4   = nullptr;
                embed_vocab_off_     = 0;
                std::printf("[ds41j] Rank %d: Replicated full embed [V=%d, %.1f MiB] (0 embed AllReduce!)\n",
                            weights_.rank, embed_active_.N, tot_b / (1024.0 * 1024.0));
            }
        }
    }

    if (!dspark_.init(weights_, static_cast<int>(cfg_.max_slots), aws_.split_kv_cap, d_ord_inv_freq_, &comm_, stream_,
                      (d_embed_full_slab_ != nullptr) ? &embed_active_ : nullptr,
                      mws_.lt_handle)) {
        std::fprintf(stderr, "[ds41j] Warning: DSpark init failed, continuing without DSpark\n");
    }
    step_tm_.init_priors(weights_.world_size);
    // Pre-size mHC rsqrt scratch to max(kMaxVerifyRows, Mmax) so its pointer NEVER reallocates after CUDA Graph capture!
    (void)kernels::mhc_ensure_rsqrt_ptr(std::max(kMaxVerifyRows, Mmax));
    if (comm_.is_pcie_p2p()) {
        comm_.pcie_group()->register_dspark_me(weights_.rank, weights_.dspark.markov_embed);
    }

    // Main forward scratch buffers
    auto alloc = [](auto** p, size_t elems) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), elems * sizeof(**p)));
    };
    alloc(&d_tokens_,    Mmax);
    alloc(&d_img_mask_,  Mmax);
    alloc(&d_emb_,       static_cast<size_t>(Mmax) * kHiddenSize);
    alloc(&d_h4_a_,      static_cast<size_t>(Mmax) * kHcMult * kHiddenSize);
    alloc(&d_h4_b_,      static_cast<size_t>(Mmax) * kHcMult * kHiddenSize);
    alloc(&d_pre_a_,     static_cast<size_t>(Mmax) * kHcMult);
    alloc(&d_pre_b_,     static_cast<size_t>(Mmax) * kHcMult);
    alloc(&d_post_,      static_cast<size_t>(Mmax) * kHcMult);
    alloc(&d_comb_,      static_cast<size_t>(Mmax) * kHcMult * kHcMult);
    alloc(&d_x_norm_,    static_cast<size_t>(Mmax) * kHiddenSize);
    alloc(&d_qr_,        static_cast<size_t>(Mmax) * kQLoraRank);
    alloc(&d_q_,         static_cast<size_t>(Mmax) * heads_local_ * kHeadDim);
    alloc(&d_kv_win_,    static_cast<size_t>(Mmax) * kHeadDim);
    alloc(&d_attn_out_,  static_cast<size_t>(Mmax) * heads_local_ * kHeadDim);
    alloc(&d_o_mid_,     static_cast<size_t>(Mmax) * o_groups_local_ * kOLoraRank);
    alloc(&d_branch_,    static_cast<size_t>(Mmax) * kHiddenSize);
    // Wave 5B: Alias mutually-exclusive Engram scratch onto d_q_ / d_attn_out_ (saves 109-436 MiB/GPU!)
    d_engram_in_ = d_q_;
    if (heads_local_ * kHeadDim >= kEngramKvOutDim) {
        d_engram_kv_ = d_attn_out_;
        engram_kv_aliased_ = true;
    } else {
        alloc(&d_engram_kv_, static_cast<size_t>(Mmax) * kEngramKvOutDim);
        engram_kv_aliased_ = false;
    }
    alloc(&d_taps_,      static_cast<size_t>(std::max(kSwaWindow, kMaxVerifyRows)) * 3ULL * kHiddenSize);
    alloc(&d_logits_,    static_cast<size_t>(max_logits_rows_) * v_local_);

    CUDA_CHECK(cudaHostAlloc(&h_engram_l1_,  static_cast<size_t>(Mmax) * engram::kEngramPackedTokBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_engram_l14_, static_cast<size_t>(Mmax) * engram::kEngramPackedTokBytes, cudaHostAllocDefault));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_engram_h2d_[i], cudaEventDisableTiming));
        engram_h2d_pending_[i] = false;
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_engram_sc_, cudaEventDisableTiming));
    h_rows_l1_.resize(static_cast<size_t>(Mmax) * kEngramRowsPerTok);
    h_rows_l14_.resize(static_cast<size_t>(Mmax) * kEngramRowsPerTok);
    if (engram_mode_ > 0) {
        h_engram_warm_l1_.resize(static_cast<size_t>(kMaxVerifyRows) * engram::kEngramPackedTokBytes);
        h_engram_warm_l14_.resize(static_cast<size_t>(kMaxVerifyRows) * engram::kEngramPackedTokBytes);
    }

    alloc(&d_seeds_, kMaxVerifyRows);
    alloc(&d_steps_, kMaxVerifyRows);
    alloc(&d_temps_, kMaxVerifyRows);
    alloc(&d_topps_, kMaxVerifyRows);
    alloc(&d_topks_, kMaxVerifyRows);
    alloc(&d_cands_, kMaxVerifyRows);

    alloc(&d_row_meta_, 1);
    CUDA_CHECK(cudaHostAlloc(&h_row_meta_,   sizeof(attn::BatchRowMeta), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tokens_pin_, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t), cudaHostAllocDefault));
    for (int t = 0; t < 4; ++t) {
        for (int m = 0; m <= kMaxVerifyRows; ++m) graph_plans_[t][m] = GraphPlan{};
    }

    // Wave 2B/2C (credit @Blackwellboy PRs #48/#50/#51 + NVFP4): On 2x & 4x DGX Spark UMA, gather all 64 heads
    // + whole shared expert for the 20 encoder layers (with NVFP4 shadows!) so each Spark runs Attention,
    // Indexer, and Shared Expert 100% locally on its own M/W rows (ZERO Attn AG/RS, ZERO Shared RS,
    // boundary-only 128-row SWA KV tail!). Auto-ON when memory allows; disable with DS41J_SPARK_HEADS=0.
    if ((weights_.world_size == 2 || weights_.world_size == 4) && weights_.is_uma && !comm_.is_pcie_p2p() &&
        comm_.ring_bulk_ok() && d_embed_full_slab_ != nullptr) {
        const int W_i = weights_.world_size;
        const char* henv = std::getenv("DS41J_SPARK_HEADS");
        const bool want_heads = (henv == nullptr || !*henv) ? true : (std::atoi(henv) != 0);
        const char* senv = std::getenv("DS41J_SPARK_SHARED");
        const bool want_shared = want_heads && ((senv == nullptr || !*senv) ? true : (std::atoi(senv) != 0));
        const bool want_nvfp4  = (weights_.layers[0].wq_a.w_nvfp4 != nullptr);
        int32_t sh_ok = want_shared ? 1 : 0;
        for (int l = 0; sh_ok && l < kNumEncoderLayers; ++l) {
            const auto& lw = weights_.layers[l];
            if (!lw.shared_w1.valid() || !lw.shared_w3.valid() || !lw.shared_w2.valid()) sh_ok = 0;
        }
        int32_t sh_all[comm::kMaxWorld]{};
        if (!comm_.allgather_small(&sh_ok, sh_all, sizeof(int32_t))) die("Shared expert consensus failed");
        const bool with_shared = (std::count(sh_all, sh_all + W_i, 1) == W_i);

        int32_t have = (want_heads && alloc_full_attn(with_shared, want_nvfp4)) ? 1 : 0;
        int32_t all_h[comm::kMaxWorld]{};
        if (!comm_.allgather_small(&have, all_h, sizeof(int32_t))) die("Full attention consensus failed");
        if (std::count(all_h, all_h + W_i, 1) == W_i) {
            int slot = 0;   // the peer writes our buffer without waiting for us: alternate, so it never hits a piece still being copied out
            auto ag_startup = [&](const void* d_src, uint8_t* d_dst, size_t rank_b) {
                if (comm_.is_roce_tp4()) {
                    comm_.allgather_bytes_gpu(d_src, d_dst, rank_b, stream_);
                    return;
                }
                const int my_r   = weights_.rank;
                const int peer_r = my_r ^ 1;
                CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(my_r) * rank_b,
                                           d_src, rank_b, cudaMemcpyDeviceToDevice, stream_));
                const size_t cap = comm_.slot_capacity();
                for (size_t off = 0; off < rank_b; off += cap) {
                    const size_t cur = std::min(cap, rank_b - off);
                    CUDA_CHECK(cudaMemcpyAsync(comm_.d_send_bf16(slot),
                                               static_cast<const uint8_t*>(d_src) + off,
                                               cur, cudaMemcpyDeviceToDevice, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    if (!comm_.rdma_exchange_pinned(slot, cur)) die("Startup full_attn replication RDMA failed");
                    CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(peer_r) * rank_b + off,
                                               comm_.d_recv_bf16(slot), cur, cudaMemcpyDeviceToDevice, stream_));
                    slot ^= 1;
                }
            };
            gather_full_attn(with_shared, want_nvfp4, ag_startup);
            std::printf("[ds41j] Rank %d: %dx DP-Heads%s%s ready for %d encoder layers (%.2f GiB)\n",
                        weights_.rank, W_i, with_shared ? "+DP-Shared" : "", want_nvfp4 ? "+NVFP4" : "",
                        kNumEncoderLayers, full_attn_bytes_ / 1073741824.0);
        } else {
            drop_full_attn();
        }
        const char* tenv = std::getenv("DS41J_SPARK_KV_TAIL");
        int32_t tail_want = (!full_attn_.empty() && ((tenv == nullptr || !*tenv) ? true : (std::atoi(tenv) != 0))) ? 1 : 0;
        int32_t all_t[comm::kMaxWorld]{};
        if (!comm_.allgather_small(&tail_want, all_t, sizeof(int32_t))) die("KV tail consensus failed");
        kv_tail_ = (std::count(all_t, all_t + W_i, 1) == W_i);
        if (kv_tail_) alloc(&d_kv_tail_, static_cast<size_t>(comm::kMaxWorld) * kSwaWindow * kHeadDim);
    }

    slots_.resize(cfg_.max_slots);
    parked_pool_.clear();
    pool_id_counter_ = 0;
    ram_prefix_used_bytes_ = 0;
    ram_prefix_budget_bytes_ = static_cast<size_t>(prefix_budget_bytes());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (comm_.is_distributed()) {
        // Every rank uses the smallest short-prompt cutoff, so cache reuse (and with it each prefill's rows) matches.
        int32_t mine = short_prompt_most();
        int32_t all[comm::kMaxWorld]{};
        if (!comm_.allgather_small(&mine, all, sizeof(int32_t))) {
            std::fprintf(stderr, "[ds41j] Short-prompt cutoff allgather failed on rank %d\n", weights_.rank);
            destroy();
            return JANGHT_ERR_INTERNAL;
        }
        int32_t agreed = mine;
        for (int r = 0; r < weights_.world_size; ++r) agreed = std::min(agreed, all[r]);
        if (agreed != mine) std::fprintf(stderr, "[ds41j] rank %d: short-prompt cutoff %d -> %d (agreed with peers)\n", weights_.rank, mine, agreed);
        short_prompt_most() = agreed;
        if (!reading_settings_agree()) {
            destroy();
            return JANGHT_ERR_BAD_ARG;
        }
        if (!comm_.tcp_barrier() && weights_.world_size == 2) {
            std::fprintf(stderr, "[ds41j] rank %d failed the final startup check. Stopping.\n", weights_.rank);
            destroy();
            return JANGHT_ERR_INTERNAL;
        }
        if (weights_.world_size == 4) comm_.loading_tp4(false);
    }

    initialized_ = true;
    const bool graphs_en = !disable_graphs_ && (!comm_.is_distributed() || comm_.is_pcie_p2p() || comm_.ring_active());
    const bool roce_graphs_en = !disable_graphs_ && comm_.is_distributed() && !comm_.is_pcie_p2p() && !comm_.ring_active();
    std::printf("[ds41j] Engine READY! rank=%d/%d dev=%d i_rank=%d chunk=%d max_ver=%d | max_ctx=%u | kv_local=%.1f MiB (paged=%.1f MiB/GPU, %.1f MiB cluster, ram_l2=%.1f GiB) | dspark=%d | vision=%d | spec=%s | graphs=%s\n",
                weights_.rank, weights_.world_size, device_id_, i_rank_, max_prefill_chunk_, aws_.split_kv_cap, cfg_.max_ctx_len,
                kv_pool_.allocated_bytes() / (1024.0 * 1024.0),
                kv_pool_.paged_kv_bytes_local() / (1024.0 * 1024.0),
                kv_pool_.paged_kv_bytes_cluster() / (1024.0 * 1024.0),
                ram_prefix_budget_bytes_ / (1024.0 * 1024.0 * 1024.0),
                (int)dspark_.available(), (int)weights_.vision.valid,
                disable_spec_ ? "OFF" : "ADAPTIVE",
                graphs_en ? "11-SEG-CUDA-GRAPH" : (roce_graphs_en ? "ROCE-PER-LAYER-GRAPH" : "OFF"));
    std::fflush(stdout);
    return JANGHT_OK;
}

// PR #52 (credit @Blackwellboy): Refuse to start 4x Spark when step/cache/drafting/planner settings diverge across ranks.
bool Engine::reading_settings_agree() {
    if (weights_.world_size != 4 || !comm_.is_distributed()) return true;
    auto number = [](const char* name, int64_t unset) -> int64_t {
        const char* e = std::getenv(name);
        return (e != nullptr && *e) ? static_cast<int64_t>(std::atoi(e)) : unset;
    };
    auto on = [&](const char* name) -> int64_t { return number(name, 0) != 0 ? 1 : 0; };
    auto threshold = [](const char* name, float fallback) -> int64_t {
        const char* e = std::getenv(name);
        const float f = (e && *e) ? static_cast<float>(std::atof(e)) : fallback;
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<int64_t>(bits);
    };
    const char* cap = std::getenv("DS41J_UMA_BATCH_CAP");
    const int cap_v = (cap && *cap) ? std::atoi(cap) : 0;
    const struct { const char* name; int64_t value; } mine[] = {
        {"DS41J_SPARK_SHARD (with active RoCE ring)", comm_.ring_bulk_ok() ? 1 : 0},
        {"DS41J_DISABLE_ROW_SHARD", on("DS41J_DISABLE_ROW_SHARD")},
        {"DS41J_DISABLE_CE_OVERLAP", on("DS41J_DISABLE_CE_OVERLAP")},
        {"DS41J_DISABLE_DEC_PYRAMID", on("DS41J_DISABLE_DEC_PYRAMID")},
        {"DS41J_ENGRAM_HEAD_CHUNK", number("DS41J_ENGRAM_HEAD_CHUNK", (weights_.world_size == 4) ? 10240 : 4096)},
        {"DS41J_DEC_RS", number("DS41J_DEC_RS", 1) != 0 ? 1 : 0},
        {"DS41J_PF_ALIGN", prefill_align()},
        {"DS41J_EXACT_TURNS", exact_turns() ? 1 : 0},
        {"DS41J_CKPT_MAX", static_cast<int64_t>(ckpt_max(weights_.is_uma))},
        {"DS41J_RAM_PREFIX_GIB (bytes)", prefix_budget_bytes()},
        {"cache reuse (enable_prefix_reuse)", cfg_.enable_prefix_reuse != 0 ? 1 : 0},
        {"DS41J_DISABLE_SPEC", disable_spec_ ? 1 : 0},
        {"DS41J_DISABLE_GRAPHS", disable_graphs_ ? 1 : 0},
        {"DS41J_CONF_PLAN", number("DS41J_CONF_PLAN", 1) != 0 ? 1 : 0},
        {"DS41J_FORCE_K", number("DS41J_FORCE_K", -1)},
        {"DS41J_MULTI_COPY", on("DS41J_MULTI_COPY")},
        {"DS41J_DSPARK_ITER_BLOCKS", on("DS41J_DSPARK_ITER_BLOCKS")},
        {"DS41J_UMA_BATCH_CAP", (cap_v >= 16 && cap_v <= kMaxVerifyRows) ? cap_v : 0},
        {"DS41J_MULTI_ROW_MS > 0", multi_row_ms() > 0.0 ? 1 : 0},
        {"enable_sam_draft", cfg_.enable_sam_draft != 0 ? 1 : 0},
        {"DS41J_CHAIN_OFF", chain_off() ? 1 : 0},
        {"DS41J_CHAIN_MIN_MATCH", chain_min_match()},
        {"DS41J_YTREE_FORK", number("DS41J_YTREE_FORK", 1) != 0 ? 1 : 0},
        {"DS41J_CHAIN_MIN_REACH (float bits)", threshold("DS41J_CHAIN_MIN_REACH", 0.2f)},
        {"DS41J_ITER_REACH5 (float bits)", threshold("DS41J_ITER_REACH5", 0.28f)},
        {"DS41J_ITER_REACH10 (float bits)", threshold("DS41J_ITER_REACH10", 0.22f)},
        {"DS41J_ITER_REACH15 (float bits)", threshold("DS41J_ITER_REACH15", 0.18f)},
        {"DS41J_FORK_GAP (float bits)", threshold("DS41J_FORK_GAP", 2.8f)},
    };
    constexpr int kN = static_cast<int>(std::size(mine));
    int64_t send[kN]{}, all[comm::kMaxWorld * kN]{};
    for (int i = 0; i < kN; ++i) send[i] = mine[i].value;
    if (!comm_.allgather_small(send, all, sizeof(send))) {
        std::fprintf(stderr, "[ds41j] Startup settings: allgather failed on rank %d\n", weights_.rank);
        return false;
    }
    bool same = true;
    for (int i = 0; i < kN; ++i) {
        std::string seen;
        bool differs = false;
        for (int p = 0; p < weights_.world_size; ++p) {
            differs = differs || (all[p * kN + i] != all[i]);
            seen += " rank " + std::to_string(p) + "=" + std::to_string(all[p * kN + i]);
        }
        if (differs) {
            same = false;
            std::fprintf(stderr, "[ds41j] Refusing to start: %s must match across all 4 ranks, got%s\n",
                         mine[i].name, seen.c_str());
        }
    }
    return same;
}

void Engine::destroy() {
    if (initialized_) cudaSetDevice(device_id_);
    if (initialized_ && comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::Shutdown);
        comm_.orderly_shutdown(op);
    }
    if (stream_) cudaStreamSynchronize(stream_);
    if (stream_aux_) cudaStreamSynchronize(stream_aux_);
    if (stream_comm_) cudaStreamSynchronize(stream_comm_);
    if (next_l1_prefetched_) {
        engram_.wait_prefetch(0);
        next_l1_prefetched_ = false;
    }
    next_l1_hint_ready_ = false;
    if (engram_mode_ > 0) {
        engram_.wait_prefetch(0);
        engram_.wait_prefetch(1);
    }
    for (int t = 0; t < 4; ++t) {
        for (int m = 0; m <= kMaxVerifyRows; ++m) {
            for (int s = 0; s < kNumGraphSegs; ++s) {
                if (graph_plans_[t][m].execs[s]) {
                    cudaGraphExecDestroy(graph_plans_[t][m].execs[s]);
                    graph_plans_[t][m].execs[s] = nullptr;
                }
            }
            graph_plans_[t][m].hits = 0;
            graph_plans_[t][m].captured = false;
            auto& rp = roce_plans_[t][m];
            for (int l = 0; l < kNumLayers; ++l) {
                if (rp.pre_idx[l])  { cudaGraphExecDestroy(rp.pre_idx[l]);  rp.pre_idx[l] = nullptr; }
                if (rp.post_idx[l]) { cudaGraphExecDestroy(rp.post_idx[l]); rp.post_idx[l] = nullptr; }
                if (rp.ffn[l])      { cudaGraphExecDestroy(rp.ffn[l]);      rp.ffn[l] = nullptr; }
            }
            if (rp.tail) { cudaGraphExecDestroy(rp.tail); rp.tail = nullptr; }
            rp.hits = 0;
            rp.captured = false;
        }
    }
    for (auto& e : parked_pool_) {
        if (!e.in_host_ram) kv_pool_.release_detached_pages(e.pages);
        e.host_spill.clear();
    }
    parked_pool_.clear();
    ram_prefix_used_bytes_ = 0;
    for (auto& sl : slots_) sl.free_vl_gpu();
    slots_.clear();

    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_ord_inv_freq_); freep(d_yarn_inv_freq_);
    freep(d_embed_full_slab_);
    drop_full_attn();
    freep(d_tokens_); freep(d_img_mask_); freep(d_emb_); freep(d_h4_a_); freep(d_h4_b_);
    freep(d_pre_a_); freep(d_pre_b_); freep(d_post_); freep(d_comb_);
    freep(d_x_norm_); freep(d_qr_); freep(d_q_); freep(d_kv_win_); freep(d_kv_tail_);
    freep(d_attn_out_); freep(d_o_mid_); freep(d_branch_);
    d_engram_in_ = nullptr; // aliased onto d_q_
    if (!engram_kv_aliased_) freep(d_engram_kv_); else d_engram_kv_ = nullptr;
    engram_kv_aliased_ = false;
    freep(d_taps_); freep(d_logits_);
    freep(d_seeds_); freep(d_steps_); freep(d_temps_); freep(d_topps_); freep(d_topks_); freep(d_cands_);
    freep(d_samp_active_); freep(d_samp_min_ord_); freep(d_samp_prefix_);
    freep(d_samp_gmax_); freep(d_samp_bins_); freep(d_samp_pstat_);
    freep(d_samp_tau_); freep(d_samp_max_tie_); freep(d_samp_nth_);
    freep(d_pen_entries_); pen_entries_cap_ = 0;
    freep(d_logit_mask_);
    freep(d_row_meta_);
    if (h_row_meta_)   { cudaFreeHost(h_row_meta_);   h_row_meta_ = nullptr; }
    if (h_tokens_pin_) { cudaFreeHost(h_tokens_pin_); h_tokens_pin_ = nullptr; }
    if (h_engram_l1_)  { cudaFreeHost(h_engram_l1_);  h_engram_l1_ = nullptr; }
    if (h_engram_l14_) { cudaFreeHost(h_engram_l14_); h_engram_l14_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_engram_h2d_[i]) { cudaEventDestroy(ev_engram_h2d_[i]); ev_engram_h2d_[i] = nullptr; }
        engram_h2d_pending_[i] = false;
    }
    if (ev_engram_sc_) { cudaEventDestroy(ev_engram_sc_); ev_engram_sc_ = nullptr; }

    dspark_.destroy();
    aws_.destroy();
    kv_pool_.destroy();
    moe_ws_.destroy();
    mws_.destroy();
    engram_.destroy();
    weights_.destroy();
    comm_.destroy();
    for (int h = 0; h < 2; ++h) {
        if (ev_qkv_[h])      { cudaEventDestroy(ev_qkv_[h]);      ev_qkv_[h] = nullptr; }
        if (ev_ag_att_[h])   { cudaEventDestroy(ev_ag_att_[h]);   ev_ag_att_[h] = nullptr; }
        if (ev_att_[h])      { cudaEventDestroy(ev_att_[h]);      ev_att_[h] = nullptr; }
        if (ev_att_rs_[h])   { cudaEventDestroy(ev_att_rs_[h]);   ev_att_rs_[h] = nullptr; }
        if (ev_ffn_prep_[h]) { cudaEventDestroy(ev_ffn_prep_[h]); ev_ffn_prep_[h] = nullptr; }
        if (ev_ffn_ag_[h])   { cudaEventDestroy(ev_ffn_ag_[h]);   ev_ffn_ag_[h] = nullptr; }
        if (ev_moe_comb_[h]) { cudaEventDestroy(ev_moe_comb_[h]); ev_moe_comb_[h] = nullptr; }
        if (ev_ffn_rs_[h])   { cudaEventDestroy(ev_ffn_rs_[h]);   ev_ffn_rs_[h] = nullptr; }
    }
    if (ev_mhc_go_)   { cudaEventDestroy(ev_mhc_go_);   ev_mhc_go_ = nullptr; }
    if (ev_mhc_done_) { cudaEventDestroy(ev_mhc_done_); ev_mhc_done_ = nullptr; }
    if (ev_shr_done_) { cudaEventDestroy(ev_shr_done_); ev_shr_done_ = nullptr; }
    if (stream_comm_) { cudaStreamDestroy(stream_comm_); stream_comm_ = nullptr; }
    if (stream_aux_)  { cudaStreamDestroy(stream_aux_); stream_aux_ = nullptr; }
    if (stream_)      { cudaStreamDestroy(stream_);     stream_ = nullptr; }
    initialized_ = false;
}

janght_rc_t Engine::info(janght_engine_caps_t* out_info) const {
    if (!out_info || !initialized_) return JANGHT_ERR_BAD_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = JANGHT_CAPI_VERSION;
    out_info->struct_size = sizeof(janght_engine_caps_t);
    out_info->max_ctx_len = cfg_.max_ctx_len;
    uint64_t caps = JANGHT_FEAT_LOSSLESS_0ULP | JANGHT_FEAT_PREFIX_REUSE | JANGHT_FEAT_ADAPTIVE_DEPTH | JANGHT_FEAT_EXT_SAMPLING;
    if (dspark_.available()) caps |= JANGHT_FEAT_DSPARK_DRAFT;
    if (cfg_.enable_sam_draft) caps |= JANGHT_FEAT_SAM_DRAFT;
    if (engram_mode_ > 0) caps |= JANGHT_FEAT_ENGRAM_PREFETCH;
    if (weights_.vision.valid) caps |= JANGHT_FEAT_VISION_1214;
    out_info->features = caps;
    out_info->startup_digest = startup_digest_;
    out_info->kv_pool_tokens = cfg_.kv_pool_tokens;
    out_info->max_slots = cfg_.max_slots;
    out_info->vision_active = weights_.vision.valid ? 1u : 0u;
    out_info->vision_zero_copy = weights_.vision.valid ? 1u : 0u;
    std::snprintf(out_info->engine_id, sizeof(out_info->engine_id),
                  "ds41j-janght-blackwell-tp%d", weights_.world_size);
    return JANGHT_OK;
}

janght_rc_t Engine::metrics(janght_telemetry_t* out) const {
    if (!out || !initialized_) return JANGHT_ERR_BAD_ARG;
    std::memset(out, 0, sizeof(*out));
    out->steps_total           = steps_total_.load();
    out->draft_tokens_total    = draft_tokens_total_.load();
    out->accepted_tokens_total = accepted_tokens_total_.load();
    out->sam_accepted_total    = sam_accepted_total_.load();
    out->prefix_cache_hits     = prefix_cache_hits_.load();
    out->prefix_cache_misses   = prefix_cache_misses_.load();
    out->emitted_tokens_total  = emitted_tokens_total_.load();
    out->spec_slot_steps_total = spec_slot_steps_total_.load();
    uint32_t act = 0;
    for (const auto& sl : slots_) {
        if (sl.state == SlotState::Prefill || sl.state == SlotState::Decode) ++act;
    }
    out->active_slots = act;
    out->kv_used_tokens = static_cast<uint32_t>(kv_pool_.used_tokens_approx());
    return JANGHT_OK;
}

uint64_t Engine::saved_chat_bytes() const {
    return saved_points_.load() * (static_cast<uint64_t>(kNumLayers) * kSwaWindow * kHeadDim * sizeof(uint16_t));
}

// ============================================================================
// Core 40-Layer Forward Pass (`forward_chunk`)
// ============================================================================
void Engine::forward_chunk(
    int slot_idx,
    const int32_t* h_tokens,
    const int32_t* h_prev3,
    int start_pos,
    int M,
    const std::vector<VlSpanMeta>* vl_spans,
    bool capture_taps,
    LogitsMode logits_mode,
    const int32_t* next_tokens,
    const int32_t* next_prev3,
    int next_start_pos,
    int next_M,
    int prompt_total_len
) {
    // 0. Ensure KV capacity & start async SSD-resident Engram prefetch for L1 BEFORE Embed + L0!
    if (!ensure_kv_capacity(slot_idx, start_pos + M)) {
        die("KvPool exhausted on slot %d at seq_len=%d", slot_idx, start_pos + M);
    }

    const bool fetch_engram_here = (engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0);
    static const bool disable_row_shard =
        (std::getenv("DS41J_DISABLE_ROW_SHARD") != nullptr && std::atoi(std::getenv("DS41J_DISABLE_ROW_SHARD")) != 0);
    static const bool disable_ce_overlap =
        (std::getenv("DS41J_DISABLE_CE_OVERLAP") != nullptr && std::atoi(std::getenv("DS41J_DISABLE_CE_OVERLAP")) != 0);
    const int W = weights_.world_size;
    const int rank = weights_.rank;
    // Two Sparks take this path with the overlapped halves below, hiding RoCE exchanges behind the next half's work (including Engram scatter_bytes_from_r0!).
    auto spark_shards = [&](int m) {
        return comm_.ring_bulk_ok() && !disable_ce_overlap && d_embed_full_slab_ != nullptr &&
               stream_comm_ != nullptr && stream_aux_ != nullptr && m >= 512 && (m % (W == 4 ? 16 : 8)) == 0;
    };
    // PR #60 (credit @Blackwellboy): Every Spark has the word tables on its own SSD: fetch only the rows this Spark puts on its GPU, packed as [half 0, half 1].
    // The same bytes reach the GPU either way (DS41J_ENGRAM_OWN=0: fetch every row on every Spark, as before).
    static const bool engram_own = []() { const char* e = std::getenv("DS41J_ENGRAM_OWN"); return e == nullptr || std::atoi(e) != 0; }();
    auto own_engram = [&](int m) { return engram_own && W > 1 && engram_mode_ == 1 && !disable_row_shard && spark_shards(m); };
    auto begin_engram = [&](int eslot, std::vector<int64_t>& rows, int m, uint8_t* dst) {
        if (own_engram(m)) {
            const size_t n = static_cast<size_t>(m / (2 * W)) * kEngramRowsPerTok;
            // In place: each half's source lies at or after its destination, and half 0 is moved first.
            for (int h = 0; h < 2; ++h) {
                const auto from = rows.begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(h) * W + rank) * n);
                const auto to = rows.begin() + static_cast<std::ptrdiff_t>(h * n);
                if (from != to) std::copy(from, from + static_cast<std::ptrdiff_t>(n), to);
            }
            m /= W;
        }
        engram_.begin_prefetch_packed_fp8(eslot, rows.data(), m, dst);
    };
    const bool l1_hit_all = next_l1_hint_ready_ &&
                            next_l1_hint_slot_ == slot_idx &&
                            next_l1_hint_pos_  == start_pos &&
                            next_l1_hint_len_  == M;
    next_l1_hint_ready_ = false;
    if (fetch_engram_here) {
        const bool l1_hit = next_l1_prefetched_ &&
                            next_l1_slot_ == slot_idx &&
                            next_l1_pos_  == start_pos &&
                            next_l1_len_  == M;
        next_l1_prefetched_ = false;
        if (l1_hit) {
            // Layer-1 Engram was ALREADY prefetched behind previous chunk's L14..39 -> 0.000 ms wait!
            engram_.hash_span(h_prev3, h_tokens, M, nullptr, h_rows_l14_.data());
        } else {
            engram_.wait_prefetch(0);
            if (engram_h2d_pending_[0]) {
                CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[0]));
                engram_h2d_pending_[0] = false;
            }
            engram_.hash_span(h_prev3, h_tokens, M, h_rows_l1_.data(), h_rows_l14_.data());
            begin_engram(0, h_rows_l1_, M, h_engram_l1_);
        }
    }

    // Optional per-stage GPU profiler (`DS41J_PROFILE=1`) — zero overhead when off!
    static const bool prof_on = (std::getenv("DS41J_PROFILE") != nullptr && std::atoi(std::getenv("DS41J_PROFILE")) != 0);
    const bool spark_shard = spark_shards(M);
    const bool use_row_shard = (!disable_row_shard && (comm_.is_pcie_p2p() || spark_shard) && W > 1 && M >= 256 && (M % W) == 0);
    // Wave 5A-4 Phase 2: 2-Half Copy-Engine `stream_comm_` Overlap across Encoder Layers 0..19!
    // Overlaps PCIe DMA collectives (Attn AG, Attn RS, FFN AG, FFN RS) behind Attention, Shared, Combine & QKV!
    const bool use_ce_overlap = (use_row_shard && !disable_ce_overlap && stream_comm_ != nullptr &&
                                 stream_aux_ != nullptr && M >= 512 && (M % (2 * W)) == 0);
    const int M_loc   = use_row_shard ? (M / W) : M;
    const int M_h     = use_ce_overlap ? (M / 2) : M;
    const int M_h_loc = use_ce_overlap ? (M_h / W) : M_loc;
    const int my_row0 = use_row_shard ? (rank * M_loc) : 0;

    const bool prof_stages = prof_on && !use_ce_overlap;
    const bool prof_ce     = prof_on && use_ce_overlap;
    double p_emb = 0, p_eng = 0, p_mhc = 0, p_qkv = 0, p_idx = 0, p_att = 0, p_wo = 0;
    double p_rtr = 0, p_shr = 0, p_moe = 0, p_ar = 0, p_lmh = 0;
    double ce_eng_wait_ms[2] = {0.0, 0.0};
    double ce_eng_gpu_ms[2]  = {0.0, 0.0};
    double ce_l_ms[kNumEncoderLayers]{};
    double ce_emb_ms = 0.0, ce_l20_kv_ms = 0.0, ce_l20_h4ag_ms = 0.0;
    bool   prof_dec_now = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev_ce0 = nullptr, ev_ce1 = nullptr, ev_ce_s = nullptr;
    if (prof_on) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        if (prof_ce) {
            cudaEventCreate(&ev_ce0);
            cudaEventCreate(&ev_ce1);
            cudaEventCreate(&ev_ce_s);
            cudaEventRecord(ev_ce0, stream_);
        }
    }
    auto t_start = [&]() { if (prof_stages || prof_dec_now) cudaEventRecord(ev0, stream_); };
    auto t_acc   = [&](double& acc) {
        if (prof_stages || prof_dec_now) {
            cudaEventRecord(ev1, stream_);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            acc += ms;
        }
    };

    // 1. Upload token IDs & Vision image mask, embed, inject VL spans, expand mHC 4-stream
    t_start();
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, h_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    kernels::affine_embed_lookup(embed_active_, d_tokens_, d_emb_, M, embed_vocab_off_, stream_);
    __nv_bfloat16* d_emb_active = d_emb_;
    if (use_ce_overlap && spark_shard) {
        // Both Sparks hold the whole embedding: each just takes its own rows.
        for (int h = 0; h < 2; ++h) {
            CUDA_CHECK(cudaMemcpyAsync(d_branch_ + static_cast<size_t>(h * M_h_loc) * kHiddenSize,
                                       d_emb_ + static_cast<size_t>(h * M_h + rank * M_h_loc) * kHiddenSize,
                                       static_cast<size_t>(M_h_loc) * kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
        d_emb_active = d_branch_;
    } else if (use_ce_overlap) {
        comm_.reduce_scatter_bf16(d_emb_, d_branch_, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_);
        comm_.reduce_scatter_bf16(d_emb_ + static_cast<size_t>(M_h) * kHiddenSize,
                                  d_branch_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                  static_cast<size_t>(M_h_loc) * kHiddenSize, stream_);
        d_emb_active = d_branch_;
    } else if (use_row_shard) {
        comm_.reduce_scatter_bf16(d_emb_, d_branch_, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
        d_emb_active = d_branch_;
    } else if (comm_.is_distributed() && d_embed_full_slab_ == nullptr) {
        comm_.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(M) * kHiddenSize, stream_);
    }

    bool has_vl_in_chunk = false;
    if (vl_spans && !vl_spans->empty()) {
        std::vector<uint8_t> h_mask(M, 0u);
        for (const auto& sp : *vl_spans) {
            int ov_lo = std::max(start_pos, static_cast<int>(sp.span_start));
            int ov_hi = std::min(start_pos + M, static_cast<int>(sp.span_start + sp.span_len));
            if (ov_lo < ov_hi && sp.d_embeds != nullptr) {
                has_vl_in_chunk = true;
                int dst_row = ov_lo - start_pos;
                int cnt = ov_hi - ov_lo;
                for (int r = dst_row; r < dst_row + cnt; ++r) h_mask[r] = 1u;

                if (use_ce_overlap) {
                    for (int h = 0; h < 2; ++h) {
                        const int g0 = h * M_h + rank * M_h_loc;
                        const int l0 = h * M_h_loc;
                        int my_lo = std::max(ov_lo, start_pos + g0);
                        int my_hi = std::min(ov_hi, start_pos + g0 + M_h_loc);
                        if (my_lo < my_hi) {
                            int loc_dst = l0 + (my_lo - (start_pos + g0));
                            int src_row = my_lo - static_cast<int>(sp.span_start);
                            int loc_cnt = my_hi - my_lo;
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_emb_active + static_cast<size_t>(loc_dst) * kHiddenSize,
                                sp.d_embeds + static_cast<size_t>(src_row) * kHiddenSize,
                                static_cast<size_t>(loc_cnt) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_));
                        }
                    }
                } else {
                    int my_lo = std::max(ov_lo, start_pos + my_row0);
                    int my_hi = std::min(ov_hi, start_pos + my_row0 + M_loc);
                    if (my_lo < my_hi) {
                        int loc_dst = my_lo - (start_pos + my_row0);
                        int src_row = my_lo - static_cast<int>(sp.span_start);
                        int loc_cnt = my_hi - my_lo;
                        CUDA_CHECK(cudaMemcpyAsync(
                            d_emb_active + static_cast<size_t>(loc_dst) * kHiddenSize,
                            sp.d_embeds + static_cast<size_t>(src_row) * kHiddenSize,
                            static_cast<size_t>(loc_cnt) * kHiddenSize * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_));
                    }
                }
            }
        }
        if (has_vl_in_chunk) {
            CUDA_CHECK(cudaMemcpyAsync(d_img_mask_, h_mask.data(), M, cudaMemcpyHostToDevice, stream_));
        }
    }
    const uint8_t* d_mask_ptr = has_vl_in_chunk ? d_img_mask_ : nullptr;
    kernels::mhc_expand_embed(d_emb_active, d_h4_a_, d_pre_a_, M_loc, stream_);
    if (prof_ce) {
        cudaEventRecord(ev_ce_s, stream_);
        cudaEventSynchronize(ev_ce_s);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_ce0, ev_ce_s);
        ce_emb_ms = ms;
    }
    t_acc(p_emb);

    // Wave 5A Exact 0-ULP Causal Decoder Pyramid:
    //   Layers 0..19 + Layer 20 KV compress (`kv_src=3`) produce 100% of all 4 KV sources for all M tokens.
    //   Layers 20..39 write NO compressed KV — only 128-token SWA rings and final logits/taps!
    //   By exact causal SWA cone, Layer l (20..39) ONLY needs positions >= P - 129 - (39 - l) * 127.
    //   Result: 0 decoder layers on non-final chunks & 2542->129 shrinking pyramid on final chunk =
    //           1.72x-1.98x prefill speedup with 100.000% 0-ULP bit-exact parity!
    static const bool disable_dec_pyr =
        (std::getenv("DS41J_DISABLE_DEC_PYRAMID") != nullptr && std::atoi(std::getenv("DS41J_DISABLE_DEC_PYRAMID")) != 0);
    const bool enable_dec_pyramid = (!disable_dec_pyr && M > 16 && prompt_total_len > 0 && logits_mode != LogitsMode::AllRows);
    auto dec_layer_row_off = [&](int l) -> int {
        if (!enable_dec_pyramid || l < kNumEncoderLayers) return 0;
        const int s_pos = std::max(0, prompt_total_len - (kSwaWindow + 1) - (kNumLayers - 1 - l) * (kSwaWindow - 1));
        if (s_pos >= start_pos + M) return M;
        int off = std::max(0, s_pos - start_pos);
        // Keep >= 32 rows whenever active on M>16 so prefill kernel invariants stay uniform
        if ((M - off) < 32) off = std::max(0, M - 32);
        return off;
    };

    const int cap_rows = std::min(M, kSwaWindow);
    auto can_fuse_ffn_next = [&](int l) -> bool {
        const int nl = l + 1;
        if (nl >= kNumLayers || nl == 1 || nl == 14) return false;
        return true;
    };

    static const int pf_aux_env = []() {
        const char* e = std::getenv("DS41J_PF_AUX_MHC");
        return e ? std::atoi(e) : -1;
    }();
    const bool pf_aux_ok = (pf_aux_env >= 0) ? (pf_aux_env != 0) : !weights_.is_uma;
    const bool use_aux_pf = !prof_on && pf_aux_ok && (stream_aux_ != nullptr && ev_mhc_go_ != nullptr && ev_mhc_done_ != nullptr);
    bool mhc_aux_pending = false;
    auto join_mhc_aux = [&]() {
        if (mhc_aux_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_mhc_done_, 0));
            mhc_aux_pending = false;
        }
    };

    int row_off = 0;
    int last_idx_row_off = 0;
    int l20_cand_row_off = 0;
    int M_cur   = M;
    int pos_cur = start_pos;
    bool need_kick_next_l1 = false;
    bool ce_prev_h0_prepared = false;
    bool ce_prev_ffn_rs1_pending = false;
    bool ce_l1_engram_scattered  = false;
    bool ce_l14_engram_scattered = false;
    bool l20_local_ckv_ready = false;
    bool x_att_swz_ready = false;

    // Wave 4G: 128-row Super-Block Pure-BF16 Decoder Row-Sharding (L20..L36)
    // Cuts Decoder Pyramid mHC, Router, QKV (4x on TP=4, 2x on TP=2), replaces 2x AllReduce with
    // 2x ReduceScatter (2x less RoCE traffic) + 4x smaller L20 h4 scatter from Rank W-1 — 0-ULP bit-exact!
    static const bool dec_rs_env = []() {
        const char* e = std::getenv("DS41J_DEC_RS");
        return (e == nullptr || !*e) ? true : (std::atoi(e) != 0);
    }();
    const bool dec_rs_eligible = dec_rs_env && enable_dec_pyramid && (use_ce_overlap || use_row_shard) &&
                                 comm_.is_distributed() && (W == 2 || W == 4) &&
                                 d_mask_ptr == nullptr && !kernels::exact_batch_mode() &&
                                 (comm_.is_roce_tp4() || comm_.is_pcie_p2p() || (W == 2 && comm_.ring_bulk_ok()));
    const int dec_rs_off20 = [&]() -> int {
        if (!enable_dec_pyramid) return 0;
        const int raw = dec_layer_row_off(kNumEncoderLayers);
        if (raw >= M) return raw;
        if (!dec_rs_eligible) return raw;
        const int al = (M - raw + 127) & ~127;
        if (al <= M && al >= 512) return M - al;
        return raw;
    }();
    bool dec_rs_active = false;
    const int dec_rs_b_loc = (W > 0) ? (128 / W) : 128;
    auto sb_pack_u4 = [&](const void* src, void* dst, int n_sb, int row_u4) {
        const size_t tot = static_cast<size_t>(n_sb) * 128ULL * static_cast<size_t>(row_u4);
        k_sb_pack_rows_u4<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream_>>>(
            static_cast<const uint4*>(src), static_cast<uint4*>(dst), n_sb, dec_rs_b_loc, W, row_u4);
    };
    auto sb_unpack_u4 = [&](const void* src, void* dst, int n_sb, int row_u4) {
        const size_t tot = static_cast<size_t>(n_sb) * 128ULL * static_cast<size_t>(row_u4);
        k_sb_unpack_rows_u4<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream_>>>(
            static_cast<const uint4*>(src), static_cast<uint4*>(dst), n_sb, dec_rs_b_loc, W, row_u4);
    };
    auto sb_extract_u4 = [&](const void* src, void* dst, int n_sb, int row_u4) {
        const size_t tot = static_cast<size_t>(n_sb) * static_cast<size_t>(dec_rs_b_loc) * static_cast<size_t>(row_u4);
        k_sb_extract_rank_rows_u4<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream_>>>(
            static_cast<const uint4*>(src), static_cast<uint4*>(dst), n_sb, dec_rs_b_loc, W, rank, row_u4);
    };

    auto kick_next_l1_engram = [&](bool blocking_h2d) {
        if (!need_kick_next_l1) return;
        if (engram_h2d_pending_[0]) {
            if (blocking_h2d) {
                CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[0]));
                engram_h2d_pending_[0] = false;
            } else {
                if (cudaEventQuery(ev_engram_h2d_[0]) != cudaSuccess) return;
                engram_h2d_pending_[0] = false;
            }
        }
        engram_.hash_span(next_prev3, next_tokens, next_M, h_rows_l1_.data(), nullptr);
        begin_engram(0, h_rows_l1_, next_M, h_engram_l1_);
        next_l1_prefetched_ = true;
        next_l1_slot_       = slot_idx;
        next_l1_pos_        = next_start_pos;
        next_l1_len_        = next_M;
        need_kick_next_l1   = false;
    };

    // 2. 40 Transformer Layers
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& lw = weights_.layers[l];
        const bool rs_active = use_row_shard && (l < kNumEncoderLayers);
        const bool ce_active = use_ce_overlap && (l < kNumEncoderLayers);
        const int  M_rs      = rs_active ? M_loc : M_cur;
        if (prof_ce && l == kNumEncoderLayers) prof_dec_now = true;
        if (prof_ce && ce_active) cudaEventRecord(ev_ce_s, stream_);

        // Wave 5A-4 Phase 2 Chained Engram Prefetch: start NEXT chunk's L1 NVMe fetch the instant
        // current chunk's L14 NVMe fetch finishes (~Layer 8 -> 12+ layers runway -> 0.000 ms wait!)
        if (need_kick_next_l1 && l >= 2 && engram_.is_prefetch_done(1)) {
            kick_next_l1_engram(/*blocking_h2d=*/false);
        }

        // Complete pending Half-1 mhc_post_combine before Engram on Layers 1 and 14 (CE-overlap mode)
        if (ce_active && ce_prev_ffn_rs1_pending && !ce_prev_h0_prepared) {
            join_mhc_aux();
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[1], 0));
            const bool prev_own_sh = (!full_attn_.empty() && own_shared_);
            const __nv_bfloat16* prev_sh_h1 = prev_own_sh
                ? (moe_ws_.d_sh_out + 2ULL * static_cast<size_t>(M_loc) * kMoeInterSize + static_cast<size_t>(M_h_loc) * kHiddenSize)
                : nullptr;
            kernels::mhc_post_combine(
                d_h4_b_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                d_h4_a_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                M_h_loc, stream_, prev_sh_h1);
            ce_prev_ffn_rs1_pending = false;
        }

        // A. SSD-Resident Engram Residual Add on Layers 1 and 14 (gated OFF on image tokens!)
        if ((l == 1 || l == 14) && engram_mode_ > 0 && lw.engram_wkv.valid()) {
            t_start();
            const int eslot = (l == 1) ? 0 : 1;
            const bool already_scattered = (l == 1 && ce_l1_engram_scattered) || (l == 14 && ce_l14_engram_scattered);
            if (l == 1 && ce_l1_engram_scattered) ce_l1_engram_scattered = false;
            if (l == 14 && ce_l14_engram_scattered) ce_l14_engram_scattered = false;
            if (prof_ce) cudaEventRecord(ev0, stream_);
            if (fetch_engram_here && !already_scattered) {
                const auto tw0 = prof_ce ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const bool read_ok = engram_.wait_prefetch(eslot);
                if (prof_ce) {
                    ce_eng_wait_ms[eslot] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                }
                // An intermediate chunk has no sample to carry an error.
                // Stop before uploading the failed row or saving a checkpoint.
                if (!read_ok && logits_mode == LogitsMode::None && comm_.is_distributed())
                    engram::stop_reader(weights_.rank, "Engram table read failed during prompt read");
                const uint8_t* h_src = (eslot == 0) ? h_engram_l1_ : h_engram_l14_;
                if (ce_active && own_engram(M)) {
                    CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_src, static_cast<size_t>(M_loc) * engram::kEngramPackedTokBytes,
                                               cudaMemcpyHostToDevice, stream_));
                } else if (ce_active && engram_mode_ == 1) {
                    uint8_t* d_eb = reinterpret_cast<uint8_t*>(d_engram_in_);
                    const size_t hb = static_cast<size_t>(M_h_loc) * engram::kEngramPackedTokBytes;
                    CUDA_CHECK(cudaMemcpyAsync(d_eb, h_src + static_cast<size_t>(rank * M_h_loc) * engram::kEngramPackedTokBytes,
                                               hb, cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(d_eb + hb, h_src + static_cast<size_t>(M_h + rank * M_h_loc) * engram::kEngramPackedTokBytes,
                                               hb, cudaMemcpyHostToDevice, stream_));
                } else if (rs_active && engram_mode_ == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(d_engram_in_,
                                               h_src + static_cast<size_t>(my_row0) * engram::kEngramPackedTokBytes,
                                               static_cast<size_t>(M_loc) * engram::kEngramPackedTokBytes,
                                               cudaMemcpyHostToDevice, stream_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_src,
                                               static_cast<size_t>(M) * engram::kEngramPackedTokBytes,
                                               cudaMemcpyHostToDevice, stream_));
                }
                CUDA_CHECK(cudaEventRecord(ev_engram_h2d_[eslot], stream_));
                engram_h2d_pending_[eslot] = true;
                // Overlap L14 NVMe fetch with Layers 2..13 -> 0.000 ms wait at L14!
                if (eslot == 0) {
                    if (engram_h2d_pending_[1]) {
                        CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[1]));
                        engram_h2d_pending_[1] = false;
                    }
                    begin_engram(1, h_rows_l14_, M, h_engram_l14_);
                    if (next_tokens != nullptr && next_M > 0) {
                        need_kick_next_l1 = true;
                    }
                } else if (need_kick_next_l1) {
                    // Fallback if L14 only finished right at Layer 14
                    kick_next_l1_engram(/*blocking_h2d=*/true);
                }
            }
            if (engram_mode_ == 2 && !already_scattered) {
                if (ce_active) {
                    uint8_t* d_eb = reinterpret_cast<uint8_t*>(d_engram_in_);
                    const size_t hb = static_cast<size_t>(M_h_loc) * engram::kEngramPackedTokBytes;
                    comm_.scatter_bytes_from_r0(d_eb, d_eb, hb, stream_);
                    comm_.scatter_bytes_from_r0(d_eb + static_cast<size_t>(M_h) * engram::kEngramPackedTokBytes,
                                                d_eb + hb, hb, stream_);
                } else if (rs_active) {
                    comm_.scatter_bytes_from_r0(d_engram_in_, d_engram_in_,
                                                static_cast<size_t>(M_loc) * engram::kEngramPackedTokBytes, stream_);
                } else {
                    comm_.bcast_bf16_from_r0(d_engram_in_, static_cast<size_t>(M) * (engram::kEngramPackedTokBytes / 2ULL), stream_);
                }
            }
            kernels::mxfp8_engram_linear(mws_, reinterpret_cast<const uint8_t*>(d_engram_in_), lw.engram_wkv, d_engram_kv_, M_rs, stream_);
            if (ce_active && d_mask_ptr != nullptr) {
                for (int h = 0; h < 2; ++h) {
                    const int l0 = h * M_h_loc;
                    const int g0 = h * M_h + rank * M_h_loc;
                    kernels::engram_gate_add_h4(
                        d_h4_a_      + static_cast<size_t>(l0) * kHcMult * kHiddenSize,
                        d_engram_kv_ + static_cast<size_t>(l0) * kEngramKvOutDim,
                        static_cast<const __nv_bfloat16*>(lw.engram_q_weight),
                        static_cast<const __nv_bfloat16*>(lw.engram_k_weight),
                        d_mask_ptr + g0, M_h_loc, stream_);
                }
            } else {
                kernels::engram_gate_add_h4(
                    d_h4_a_, d_engram_kv_,
                    static_cast<const __nv_bfloat16*>(lw.engram_q_weight),
                    static_cast<const __nv_bfloat16*>(lw.engram_k_weight),
                    d_mask_ptr ? (d_mask_ptr + (rs_active ? my_row0 : row_off)) : nullptr, M_rs, stream_);
            }
            if (prof_ce) {
                cudaEventRecord(ev1, stream_);
                cudaEventSynchronize(ev1);
                float ems = 0.0f;
                cudaEventElapsedTime(&ems, ev0, ev1);
                ce_eng_gpu_ms[eslot] = ems;
            }
            t_acc(p_eng);
        }

        // ====================================================================
        // Wave 5A-4 Phase 2: 2-Half Copy-Engine Overlapped Encoder Layer (0..19)
        //   - Splits Attention + PCIe DMA into Half 0 & Half 1 on `stream_comm_`
        //   - Keeps Routed MoE UN-SPLIT on FULL M (BM=128 -> zero double weight decode!)
        //   - Overlaps: Attn AG(0/1), Attn RS(0) + aux mHC/Rtr(0) + FFN AG(0),
        //               Attn RS(1) behind Shared(0), FFN RS(0) behind Combine(1),
        //               FFN RS(1) behind Next-Layer mHC(0) + QKV(0)!
        // ====================================================================
        if (ce_active) {
            const int ratio = kLayerCompressRatio[l];
            const int ksrc  = kv_src_idx_for_layer(l);
            const double* inv_f = (ratio == 0) ? d_ord_inv_freq_ : d_yarn_inv_freq_;
            const bool is_kv_or_idx = is_kv_src_layer(l) || is_idx_src_layer(l);
            const bool own_heads  = !full_attn_.empty();
            const bool own_shared = own_heads && own_shared_;
            static const bool pf_rs_fp8_en = []() {
                const char* e = std::getenv("DS41J_PF_RS_FP8");
                if (e && *e) return std::atoi(e) != 0;
                return true;
            }();
            const bool use_rs_fp8 = pf_rs_fp8_en && weights_.is_uma &&
                                    (comm_.is_roce_tp4() || (W == 2 && comm_.ring_active())) &&
                                    ((static_cast<size_t>(M_h_loc) * kHiddenSize) & 2047ULL) == 0ULL;
            const bool use_ag_fp8 = pf_rs_fp8_en && weights_.is_uma && (W == 2 && comm_.ring_active()) &&
                                    ((static_cast<size_t>(M_h_loc) * kHiddenSize) & 2047ULL) == 0ULL;

            const size_t sh_g_n = static_cast<size_t>(M_loc) * kMoeInterSize;
            __nv_bfloat16* const sh_own = moe_ws_.d_sh_out + 2ULL * sh_g_n; // [M_loc, 5120] inside d_sh_out!
            const size_t sh_half_n = static_cast<size_t>(M_h_loc) * kHiddenSize;
            auto run_own_shared_half = [&](int h) {
                if (!own_shared) return;
                const auto& fa = full_attn_[l];
                __nv_bfloat16* const sh_g = moe_ws_.d_sh_out;
                const size_t half_g_n = static_cast<size_t>(M_h_loc) * kMoeInterSize;
                const bool own_sh_swz = (!kernels::exact_batch_mode() && fa.shared_w2.scales_swz != nullptr &&
                                         static_cast<size_t>(M_h_loc) <= mws_.max_M &&
                                         static_cast<size_t>(fa.shared_w1.N) <= mws_.max_K);
                kernels::mxfp8_dual_swiglu(mws_, d_emb_ + static_cast<size_t>(h) * sh_half_n,
                                           fa.shared_w1, fa.shared_w3,
                                           sh_g, sh_g + half_g_n, M_h_loc, kSwiGluLimit, stream_,
                                           /*x_already_quantized=*/false, /*quant_out_for_next=*/own_sh_swz);
                kernels::mxfp8_linear(mws_, sh_g, fa.shared_w2, sh_own + static_cast<size_t>(h) * sh_half_n,
                                      M_h_loc, stream_, /*x_already_quantized=*/own_sh_swz);
            };

            auto emit_qkv_half = [&](int h, int tgt_l, const LayerWeights& tgt_lw, const double* tgt_inv_f, bool x_swz_ready) {
                const int l0 = h * M_h_loc;
                const int g0 = h * M_h + rank * M_h_loc;
                const __nv_bfloat16* x_h = d_emb_ + static_cast<size_t>(l0) * kHiddenSize;
                __nv_bfloat16* qr_h      = d_qr_ + static_cast<size_t>(g0) * kQLoraRank;
                __nv_bfloat16* kv_h      = d_kv_win_ + static_cast<size_t>(g0) * kHeadDim;
                kernels::mxfp8_dual_linear(mws_, x_h, tgt_lw.wq_a, qr_h, tgt_lw.wkv, kv_h, M_h_loc, stream_,
                                           /*x_already_quantized=*/x_swz_ready);
                kernels::rms_norm_bf16(qr_h, static_cast<const __nv_bfloat16*>(tgt_lw.q_norm), qr_h, M_h_loc, kQLoraRank, kRmsNormEps, stream_);
                kernels::rms_norm_bf16(kv_h, static_cast<const __nv_bfloat16*>(tgt_lw.kv_norm), kv_h, M_h_loc, kHeadDim, kRmsNormEps, stream_);
                kernels::rope_apply_pos(kv_h, start_pos + g0, tgt_inv_f, M_h_loc, 1, kHeadDim, stream_, false);
                kernels::act_quant_dequant_fp8_inplace(kv_h, M_h_loc, kHeadDim, stream_);
                // Wave 2K: Under own_heads on KV-source layers (L2/L8/L14), project local 1/W slice of
                // comp_wkv & comp_wgate BEFORE AllGather -> 4x faster BF16 GEMM + 5x less RoCEv2 traffic!
                if (own_heads && is_kv_src_layer(tgt_l)) {
                    __nv_bfloat16* ckv_h = reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_ckv) + static_cast<size_t>(g0) * kHeadDim;
                    kernels::bf16_linear(mws_.lt_handle, x_h, static_cast<const __nv_bfloat16*>(tgt_lw.comp_wkv),
                                         ckv_h, M_h_loc, kHeadDim, kHiddenSize, stream_);
                    if (kLayerCompressRatio[tgt_l] != 1) {
                        __nv_bfloat16* csc_h = reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_cscore) + static_cast<size_t>(g0) * kHeadDim;
                        kernels::bf16_linear(mws_.lt_handle, x_h, static_cast<const __nv_bfloat16*>(tgt_lw.comp_wgate),
                                             csc_h, M_h_loc, kHeadDim, kHiddenSize, stream_);
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev_qkv_[h], stream_));
            };

            auto emit_ag_att_half = [&](int h, int tgt_l, bool need_x, bool need_qr) {
                const int l0 = h * M_h_loc;
                const int g0 = h * M_h + rank * M_h_loc;
                CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_qkv_[h], 0));
                if (need_qr) {
                    comm_.allgather_bf16(d_qr_ + static_cast<size_t>(g0) * kQLoraRank,
                                         d_qr_ + static_cast<size_t>(h * M_h) * kQLoraRank,
                                         static_cast<size_t>(M_h_loc) * kQLoraRank, stream_comm_);
                }
                if (own_heads && kv_tail_ && M_h_loc >= kSwaWindow) {
                    // Boundary-only 128-row SWA KV tail gather (32x smaller wire bytes!)
                    const size_t tail_n = static_cast<size_t>(kSwaWindow) * kHeadDim;
                    comm_.allgather_bf16(d_kv_win_ + static_cast<size_t>(g0 + M_h_loc - kSwaWindow) * kHeadDim,
                                         d_kv_tail_, tail_n, stream_comm_);
                    for (int r = 0; r < W; ++r) {
                        if (r == rank) continue;
                        const size_t row = static_cast<size_t>(h * M_h + (r + 1) * M_h_loc - kSwaWindow);
                        CUDA_CHECK(cudaMemcpyAsync(d_kv_win_ + row * kHeadDim,
                                                   d_kv_tail_ + static_cast<size_t>(r) * tail_n,
                                                   tail_n * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, stream_comm_));
                    }
                } else {
                    comm_.allgather_bf16(d_kv_win_ + static_cast<size_t>(g0) * kHeadDim,
                                         d_kv_win_ + static_cast<size_t>(h * M_h) * kHeadDim,
                                         static_cast<size_t>(M_h_loc) * kHeadDim, stream_comm_);
                }
                if (need_x) {
                    if (own_heads && is_kv_src_layer(tgt_l)) {
                        __nv_bfloat16* ckv_all = reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_ckv);
                        comm_.allgather_bf16(ckv_all + static_cast<size_t>(g0) * kHeadDim,
                                             ckv_all + static_cast<size_t>(h * M_h) * kHeadDim,
                                             static_cast<size_t>(M_h_loc) * kHeadDim, stream_comm_);
                        if (kLayerCompressRatio[tgt_l] != 1) {
                            __nv_bfloat16* csc_all = reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_cscore);
                            comm_.allgather_bf16(csc_all + static_cast<size_t>(g0) * kHeadDim,
                                                 csc_all + static_cast<size_t>(h * M_h) * kHeadDim,
                                                 static_cast<size_t>(M_h_loc) * kHeadDim, stream_comm_);
                        }
                    } else if (!own_heads) {
                        comm_.allgather_bf16(d_emb_ + static_cast<size_t>(l0) * kHiddenSize,
                                             d_x_norm_ + static_cast<size_t>(h * M_h) * kHiddenSize,
                                             static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev_ag_att_[h], stream_comm_));
            };

            auto own_queries = [&](int h) {
                const int g0 = h * M_h + rank * M_h_loc;
                kernels::mxfp8_linear(mws_, d_qr_ + static_cast<size_t>(g0) * kQLoraRank, full_attn_[l].wq_b, d_q_, M_h_loc, stream_);
                kernels::rope_apply_pos(d_q_, start_pos + g0, inv_f, M_h_loc, kNumHeads, kHeadDim, stream_, false);
            };
            auto own_attention = [&](int h) {
                const auto& fa = full_attn_[l];
                const int g0 = h * M_h + rank * M_h_loc;
                const __nv_bfloat16* kv0 = d_kv_win_ + static_cast<size_t>(g0) * kHeadDim;
                const int back = std::min(g0, kSwaWindow);
                if (back > 0) {
                    attn::kv_commit_swa_ring(kv_pool_, slot_idx, l,
                                             kv0 - static_cast<size_t>(back) * kHeadDim,
                                             start_pos + g0 - back, back, stream_);
                }
                const size_t m_pad = static_cast<size_t>((M_h_loc + 127) & ~127);
                const size_t att_cap = static_cast<size_t>(max_prefill_chunk_) * heads_local_ * kHeadDim * sizeof(__nv_bfloat16);
                const size_t nv4_b = static_cast<size_t>(kOGroups) * M_h_loc * 2048ULL;
                const bool fuse_nv4 = (!kernels::exact_batch_mode() && attn::pf_attn_nvfp4_active() && M_h_loc > 16 &&
                                       fa.wo_a.w_nvfp4 != nullptr && fa.wo_a.s_nvfp4 != nullptr &&
                                       static_cast<size_t>(M_h_loc) <= mws_.max_M && 4096ULL <= mws_.max_K &&
                                       nv4_b + kOGroups * m_pad * 256ULL <= att_cap);
                const size_t fp8_b = static_cast<size_t>(kOGroups) * M_h_loc * 4096ULL;
                const bool fuse_q = (!fuse_nv4 && !kernels::exact_batch_mode() && fa.wo_a.w_nvfp4 == nullptr &&
                                     fa.wo_a.scales_swz != nullptr &&
                                     fp8_b + kOGroups * m_pad * 128ULL <= att_cap);
                uint8_t* fp8 = (fuse_nv4 || fuse_q) ? reinterpret_cast<uint8_t*>(d_attn_out_) : nullptr;
                uint8_t* sc  = fuse_nv4 ? (fp8 + nv4_b) : (fuse_q ? (fp8 + fp8_b) : nullptr);
                attn::csa2_sparse_flash_attn(kv_pool_, aws_, slot_idx, l, ksrc, ratio,
                                             d_q_, kv0, fa.attn_sink, d_attn_out_,
                                             start_pos + g0, M_h_loc, kNumHeads, stream_, inv_f,
                                             fp8, sc,
                                             /*fuse_commit_swa=*/false,
                                             /*out_fp8_swz128x4=*/fuse_q,
                                             /*topk_row_off=*/g0,
                                             /*out_nvfp4_swz128x4=*/fuse_nv4);
                kernels::mxfp8_grouped_woa(mws_, d_attn_out_, fa.wo_a, d_o_mid_, M_h_loc, kOGroups, stream_,
                                           /*x_already_quantized=*/(fuse_nv4 || fuse_q), /*quant_out_for_next=*/false);
                kernels::mxfp8_linear(mws_, d_o_mid_, fa.wo_b,
                                      d_branch_ + static_cast<size_t>(g0) * kHiddenSize, M_h_loc, stream_,
                                      /*x_already_quantized=*/false);
                if (h == 1) {
                    const int tail_c = std::min(M, kSwaWindow);
                    attn::kv_commit_swa_ring(kv_pool_, slot_idx, l,
                                             d_kv_win_ + static_cast<size_t>(M - tail_c) * kHeadDim,
                                             start_pos + M - tail_c, tail_c, stream_);
                }
            };

            const bool ce_det = (prof_ce && l == 3 &&
                                 std::getenv("DS41J_PROFILE_CE_DETAIL") != nullptr &&
                                 std::atoi(std::getenv("DS41J_PROFILE_CE_DETAIL")) != 0);
            double cd_q0 = 0, cd_att0 = 0, cd_att1 = 0, cd_mhc1 = 0, cd_sh0 = 0, cd_moe = 0, cd_sh1 = 0, cd_nxt = 0;
            auto cd_t0 = [&]() { if (ce_det) cudaEventRecord(ev0, stream_); };
            auto cd_t1 = [&](double& acc) {
                if (ce_det) {
                    cudaEventRecord(ev1, stream_);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    acc += ms;
                }
            };
            // 1. Attention Prep + AllGather for Half 0 & Half 1 (Wave P4: overlap hc_fn+Sinkhorn on stream_aux_!)
            const bool ce_qkv_nv4 = (!kernels::exact_batch_mode() && lw.wq_a.w_nvfp4 != nullptr && lw.wq_a.s_nvfp4 != nullptr &&
                                     mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                     static_cast<size_t>(M_h_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            const bool ce_qkv_swz = (!ce_qkv_nv4 && !kernels::exact_batch_mode() && lw.wq_a.w_nvfp4 == nullptr &&
                                     lw.wq_a.scales_swz != nullptr &&
                                     static_cast<size_t>(M_h_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            const bool ce_qkv_pre = ce_qkv_nv4 || ce_qkv_swz;
            if (!ce_prev_h0_prepared) {
                join_mhc_aux();
                kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, lw.hc_attn,
                                          static_cast<const __nv_bfloat16*>(lw.attn_norm),
                                          d_pre_b_, d_post_, d_comb_, (ce_qkv_pre && !is_kv_or_idx) ? nullptr : d_emb_, M_h_loc, stream_,
                                          ce_qkv_nv4 ? mws_.d_x_nvfp4 : (ce_qkv_swz ? mws_.d_x_fp8 : nullptr),
                                          ce_qkv_nv4 ? mws_.d_x_nvfp4_sc : (ce_qkv_swz ? mws_.d_x_sc_swz : nullptr),
                                          use_aux_pf ? stream_aux_ : nullptr,
                                          use_aux_pf ? ev_mhc_go_ : nullptr,
                                          use_aux_pf ? ev_mhc_done_ : nullptr,
                                          nullptr, nullptr, nullptr, ce_qkv_swz, ce_qkv_nv4);
                if (use_aux_pf) mhc_aux_pending = true;
                emit_qkv_half(0, l, lw, inv_f, ce_qkv_pre);
                emit_ag_att_half(0, l, is_kv_or_idx, !own_heads);

                join_mhc_aux();
                kernels::mhc_pre_and_norm(d_h4_a_ + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                                          d_pre_a_ + static_cast<size_t>(M_h_loc) * kHcMult, lw.hc_attn,
                                          static_cast<const __nv_bfloat16*>(lw.attn_norm),
                                          d_pre_b_ + static_cast<size_t>(M_h_loc) * kHcMult,
                                          d_post_  + static_cast<size_t>(M_h_loc) * kHcMult,
                                          d_comb_  + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                                          (ce_qkv_pre && !is_kv_or_idx) ? nullptr : (d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize),
                                          M_h_loc, stream_,
                                          ce_qkv_nv4 ? mws_.d_x_nvfp4 : (ce_qkv_swz ? mws_.d_x_fp8 : nullptr),
                                          ce_qkv_nv4 ? mws_.d_x_nvfp4_sc : (ce_qkv_swz ? mws_.d_x_sc_swz : nullptr),
                                          use_aux_pf ? stream_aux_ : nullptr,
                                          use_aux_pf ? ev_mhc_go_ : nullptr,
                                          use_aux_pf ? ev_mhc_done_ : nullptr,
                                          nullptr, nullptr, nullptr, ce_qkv_swz, ce_qkv_nv4);
                if (use_aux_pf) mhc_aux_pending = true;
                emit_qkv_half(1, l, lw, inv_f, ce_qkv_pre);
                emit_ag_att_half(1, l, is_kv_or_idx, !own_heads);
                if (own_heads) own_queries(0);
            } else {
                // Half 0 mHC + QKV + Attn AG(0) already launched at end of Layer l-1!
                // Wave 2F: Overlap Half-0 own_queries(0) BEFORE waiting on ev_ffn_rs_[1] -> hides 100% of FFN RS(1)!
                cd_t0();
                const bool early_q0 = (own_heads && !is_kv_or_idx);
                if (early_q0) own_queries(0);
                join_mhc_aux();
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[1], 0));
                kernels::mhc_post_and_next_pre(
                    d_h4_b_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                    d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_h4_a_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                    d_pre_a_  + static_cast<size_t>(M_h_loc) * kHcMult,
                    lw.hc_attn, static_cast<const __nv_bfloat16*>(lw.attn_norm),
                    d_pre_b_  + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                    M_h_loc, stream_,
                    ce_qkv_nv4 ? mws_.d_x_nvfp4 : (ce_qkv_swz ? mws_.d_x_fp8 : nullptr),
                    ce_qkv_nv4 ? mws_.d_x_nvfp4_sc : (ce_qkv_swz ? mws_.d_x_sc_swz : nullptr),
                    use_aux_pf ? stream_aux_ : nullptr,
                    use_aux_pf ? ev_mhc_go_ : nullptr,
                    use_aux_pf ? ev_mhc_done_ : nullptr,
                    nullptr, nullptr, nullptr, ce_qkv_swz, ce_qkv_nv4, is_kv_or_idx,
                    own_shared ? (sh_own + sh_half_n) : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                emit_qkv_half(1, l, lw, inv_f, ce_qkv_pre);
                emit_ag_att_half(1, l, is_kv_or_idx, !own_heads);
                ce_prev_h0_prepared     = false;
                ce_prev_ffn_rs1_pending = false;
                if (own_heads && !early_q0) own_queries(0);
                cd_t1(cd_q0);
            }

            // 2. Half 0 wq_b + RoPE (already launched above when own_heads!)
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ag_att_[0], 0));
            if (!own_heads) {
                kernels::mxfp8_linear(mws_, d_qr_, lw.wq_b, d_q_, M_h, stream_);
                kernels::rope_apply_pos(d_q_, start_pos, inv_f, M_h, heads_local_, kHeadDim, stream_, false);
            }

            // 3. KV Compress + Indexer + DCP Staging ONCE on Full M (only Layers 2, 8, 14)
            if (is_kv_or_idx) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ag_att_[1], 0));
                if (is_kv_src_layer(l)) {
                    if (own_heads) aws_.pre_x = d_x_norm_;
                    attn::kv_compress_and_store(kv_pool_, aws_, slot_idx, ksrc, ratio,
                                                d_x_norm_, lw, d_yarn_inv_freq_,
                                                mws_.lt_handle, start_pos, M, stream_, &comm_);
                    if (own_heads) aws_.pre_x = nullptr;
                }
                if (is_idx_src_layer(l)) {
                    last_idx_row_off = 0;
                    if (own_heads) {
                        // Own-row Indexer directly from local d_emb_ (ZERO d_x_norm_ AllGather!)
                        for (int hh = 0; hh < 2; ++hh) {
                            const int l0 = hh * M_h_loc;
                            const int g0 = hh * M_h + rank * M_h_loc;
                            attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                                   d_emb_ + static_cast<size_t>(l0) * kHiddenSize,
                                                   d_qr_  + static_cast<size_t>(g0) * kQLoraRank,
                                                   lw, d_yarn_inv_freq_,
                                                   start_pos + g0, M_h_loc, stream_, &comm_,
                                                   /*topk_row_off=*/g0, /*cand_row_off=*/g0);
                        }
                    } else {
                        const bool shard_idx = (comm_.is_distributed() && kv_pool_.kv_world_size() == 1 &&
                                                M >= 256 && (M % W) == 0 &&
                                                kv_pool_.slot(slot_idx).comp_len[ksrc] > kIndexTopK);
                        if (shard_idx) {
                            const int M_il = M / W;
                            const int i_r0 = rank * M_il;
                            attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                                   d_x_norm_ + static_cast<size_t>(i_r0) * kHiddenSize,
                                                   d_qr_     + static_cast<size_t>(i_r0) * kQLoraRank,
                                                   lw, d_yarn_inv_freq_,
                                                   start_pos + i_r0, M_il, stream_, &comm_,
                                                   /*topk_row_off=*/i_r0, /*cand_row_off=*/i_r0);
                            comm_.allgather_bytes_gpu(
                                aws_.d_topk_comp + static_cast<size_t>(i_r0) * kIndexTopK,
                                aws_.d_topk_comp,
                                static_cast<size_t>(M_il) * kIndexTopK * sizeof(int32_t),
                                stream_);
                        } else {
                            attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                                   d_x_norm_, d_qr_, lw, d_yarn_inv_freq_,
                                                   start_pos, M, stream_, &comm_);
                        }
                    }
                    if (kv_pool_.kv_world_size() > 1) {
                        attn::csa2_stage_dcp_topk_kv(kv_pool_, aws_, slot_idx, ksrc, ratio,
                                                     nullptr, start_pos, M, stream_, &comm_);
                    }
                }
            }

            const bool ce_ffn_fp4_ag = (!kernels::exact_batch_mode() && lw.exp_gate.scheme == ExpertScheme::Mxfp4 &&
                                        kernels::pf_mxfp4_k64_active() && (own_shared || lw.shared_w1.w_nvfp4 != nullptr) &&
                                        static_cast<size_t>(M_h) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            static const bool ce_jt_fp4_en = []() {
                const char* e = std::getenv("DS41J_CE_JT_FP4_AG");
                return (e == nullptr || !*e) ? true : (std::atoi(e) != 0);
            }();
            const bool ce_ffn_jt_fp4_ag = (ce_jt_fp4_en && !ce_ffn_fp4_ag && !kernels::exact_batch_mode() &&
                                           lw.exp_gate.scheme == ExpertScheme::Jangt && kernels::pf_janght_fp4_active() &&
                                           lw.exp_gate.jt_cs == nullptr && lw.exp_gate.n_out == 0 && own_shared &&
                                           ((kHiddenSize & 127) == 0) &&
                                           static_cast<size_t>(M_h) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            const bool ce_ffn_fp8_ag = (!ce_ffn_fp4_ag && !ce_ffn_jt_fp4_ag && !kernels::exact_batch_mode() &&
                                        lw.exp_gate.scheme == ExpertScheme::Mxfp4 && !kernels::pf_mxfp4_k64_active() &&
                                        (own_shared || (lw.shared_w1.w_nvfp4 == nullptr && lw.shared_w1.scales_swz != nullptr)) &&
                                        static_cast<size_t>(M_h) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            constexpr size_t kPackFfnRowB = (kHiddenSize >> 1) + (kHiddenSize >> 5) + 2ULL * kTopK * 4ULL; // 2768 B
            const bool pack_ffn_ag = (ce_ffn_fp4_ag && comm_.is_roce_tp4() &&
                                      static_cast<size_t>(M) * kPackFfnRowB <=
                                          static_cast<size_t>(M) * kTopK * kHiddenSize * sizeof(__nv_bfloat16));
            uint8_t* const ffn_pack_base = reinterpret_cast<uint8_t*>(moe_ws_.d_down_slot);

            const int m_pad128_h = (M_h + 127) & ~127;
            const bool fuse_att_nv4_h = (!kernels::exact_batch_mode() && attn::pf_attn_nvfp4_active() && M_h > 16 &&
                                         (heads_local_ == 16 || heads_local_ == 32 || heads_local_ == 64) &&
                                         lw.wo_a.w_nvfp4 != nullptr && lw.wo_a.s_nvfp4 != nullptr &&
                                         static_cast<size_t>(M_h) <= mws_.max_M && 4096ULL <= mws_.max_K &&
                                         static_cast<size_t>(M_h) * 2048ULL + static_cast<size_t>(m_pad128_h) * 256ULL <=
                                             static_cast<size_t>(max_prefill_chunk_) * 8192ULL);
            const bool fuse_att_q_swz_h = (!fuse_att_nv4_h && !kernels::exact_batch_mode() &&
                                           lw.wo_a.w_nvfp4 == nullptr &&
                                           lw.wo_a.scales_swz != nullptr &&
                                           static_cast<size_t>(M_h) <= mws_.max_M && 4096ULL <= mws_.max_K &&
                                           static_cast<size_t>(M_h) * 4096ULL + static_cast<size_t>(m_pad128_h) * 128ULL <=
                                               static_cast<size_t>(max_prefill_chunk_) * 8192ULL);
            uint8_t* att_fp8_dst_h = (fuse_att_nv4_h || fuse_att_q_swz_h) ? reinterpret_cast<uint8_t*>(d_attn_out_) : nullptr;
            uint8_t* att_sc_dst_h  = fuse_att_nv4_h
                ? (att_fp8_dst_h + static_cast<size_t>(o_groups_local_) * M_h * 2048ULL)
                : (fuse_att_q_swz_h ? (att_fp8_dst_h + static_cast<size_t>(o_groups_local_) * M_h * 4096ULL) : nullptr);

            // 4. Half 0 FlashAttention + wo_a + wo_b -> d_branch_
            cd_t0();
            if (own_heads) {
                own_attention(0);
            } else {
                attn::csa2_sparse_flash_attn(kv_pool_, aws_, slot_idx, l, ksrc, ratio,
                                             d_q_, d_kv_win_, lw.attn_sink, d_attn_out_,
                                             start_pos, M_h, heads_local_, stream_, inv_f,
                                             att_fp8_dst_h, att_sc_dst_h,
                                             /*fuse_commit_swa=*/true,
                                             /*out_fp8_swz128x4=*/fuse_att_q_swz_h,
                                             /*topk_row_off=*/0,
                                             /*out_nvfp4_swz128x4=*/fuse_att_nv4_h);
                kernels::mxfp8_grouped_woa(mws_, d_attn_out_, lw.wo_a, d_o_mid_, M_h, o_groups_local_, stream_,
                                           /*x_already_quantized=*/(fuse_att_nv4_h || fuse_att_q_swz_h), /*quant_out_for_next=*/false);
                kernels::mxfp8_linear(mws_, d_o_mid_, lw.wo_b, d_branch_, M_h, stream_, /*x_already_quantized=*/false);
            }
            CUDA_CHECK(cudaEventRecord(ev_att_[0], stream_));
            cd_t1(cd_att0);

            // 5. Async Half 0: [optional Attn RS(0)] -> mHC+Router(0) [stream_aux_] -> FFN AG(0) [stream_comm_]
            constexpr size_t kHBlk  = kHiddenSize >> 5;
            constexpr size_t kHHalf = kHiddenSize >> 1;
            {
                const int g0 = rank * M_h_loc;
                __nv_bfloat16* br_loc0 = d_branch_ + static_cast<size_t>(g0) * kHiddenSize;
                int32_t* ids_loc0 = moe_ws_.d_topk_ids + static_cast<size_t>(g0) * kTopK;
                float*   wts_loc0 = moe_ws_.d_topk_wts + static_cast<size_t>(g0) * kTopK;

                if (!own_heads) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_att_[0], 0));
                    comm_.reduce_scatter_bf16(d_branch_, br_loc0, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    CUDA_CHECK(cudaEventRecord(ev_att_rs_[0], stream_comm_));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux_, ev_att_rs_[0], 0));
                } else {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux_, ev_att_[0], 0));
                }
                mhc_aux_pending = false;
                kernels::mhc_post_and_next_pre(d_h4_a_, br_loc0, d_post_, d_comb_, d_h4_b_,
                                               d_pre_b_, lw.hc_ffn,
                                               static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                                               d_pre_a_, d_post_, d_comb_, d_emb_, M_h_loc, stream_aux_);
                kernels::moe_router_1214(
                    d_emb_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                    lw.gate_bias, lw.gate_bias_vl, d_mask_ptr ? (d_mask_ptr + g0) : nullptr,
                    ids_loc0, wts_loc0,
                    M_h_loc, kNumRoutedExperts, kTopK, kRoutedScale, stream_aux_, mws_.lt_handle);
                if (ce_ffn_fp4_ag) {
                    kernels::mxfp4_quant_linear_raw(
                        d_emb_,
                        moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g0) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                        M_h_loc, kHiddenSize, stream_aux_);
                    if (pack_ffn_ag) {
                        k_pack_ffn_ag_fp4<<<M_h_loc, 256, 0, stream_aux_>>>(
                            moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g0) * kHHalf,
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                            ids_loc0, wts_loc0,
                            ffn_pack_base + static_cast<size_t>(g0) * kPackFfnRowB, M_h_loc);
                    }
                } else if (ce_ffn_jt_fp4_ag) {
                    kernels::jangt_pf_prep_x_fp4(
                        d_emb_, lw.exp_gate.jt_su,
                        moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g0) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                        M_h_loc, kHiddenSize, stream_aux_);
                } else if (ce_ffn_fp8_ag) {
                    kernels::mxfp8_quant_linear_raw(
                        d_emb_,
                        moe_ws_.d_pf_x_fp8  + static_cast<size_t>(g0) * kHiddenSize,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                        M_h_loc, kHiddenSize, stream_aux_);
                }
                CUDA_CHECK(cudaEventRecord(ev_ffn_prep_[0], stream_aux_));

                CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_ffn_prep_[0], 0));
                if (pack_ffn_ag) {
                    comm_.allgather_bytes_gpu(
                        ffn_pack_base + static_cast<size_t>(g0) * kPackFfnRowB,
                        ffn_pack_base,
                        static_cast<size_t>(M_h_loc) * kPackFfnRowB, stream_comm_, /*force_dma=*/true);
                    k_unpack_ffn_ag_fp4<<<M_h, 256, 0, stream_comm_>>>(
                        ffn_pack_base, moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc,
                        moe_ws_.d_topk_ids, moe_ws_.d_topk_wts, M_h);
                } else {
                    comm_.allgather_bytes_gpu(ids_loc0, moe_ws_.d_topk_ids, static_cast<size_t>(M_h_loc) * kTopK * sizeof(int32_t), stream_comm_, /*force_dma=*/true);
                    comm_.allgather_bytes_gpu(wts_loc0, moe_ws_.d_topk_wts, static_cast<size_t>(M_h_loc) * kTopK * sizeof(float), stream_comm_, /*force_dma=*/true);
                    if (ce_ffn_fp4_ag || ce_ffn_jt_fp4_ag) {
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(g0) * kHHalf,
                            moe_ws_.d_pf_x_fp8,
                            static_cast<size_t>(M_h_loc) * kHHalf, stream_comm_, /*force_dma=*/true);
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                            moe_ws_.d_mxfp4_x_sc,
                            static_cast<size_t>(M_h_loc) * kHBlk, stream_comm_, /*force_dma=*/true);
                    } else if (ce_ffn_fp8_ag) {
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(g0) * kHiddenSize,
                            moe_ws_.d_pf_x_fp8,
                            static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_, /*force_dma=*/true);
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g0) * kHBlk,
                            moe_ws_.d_mxfp4_x_sc,
                            static_cast<size_t>(M_h_loc) * kHBlk, stream_comm_, /*force_dma=*/true);
                    } else if (use_ag_fp8) {
                        comm_.allgather_bf16_fp8(d_emb_, d_x_norm_, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    } else {
                        comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev_ffn_ag_[0], stream_comm_));
            }

            // 6. Half 1 wq_b + RoPE + FlashAttention + wo_a + wo_b -> d_branch_
            cd_t0();
            if (own_heads) own_queries(1);
            if (!is_kv_or_idx) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ag_att_[1], 0));
            }
            if (own_heads) {
                own_attention(1);
            } else {
                kernels::mxfp8_linear(mws_, d_qr_ + static_cast<size_t>(M_h) * kQLoraRank, lw.wq_b, d_q_, M_h, stream_);
                kernels::rope_apply_pos(d_q_, start_pos + M_h, inv_f, M_h, heads_local_, kHeadDim, stream_, false);
                attn::csa2_sparse_flash_attn(kv_pool_, aws_, slot_idx, l, ksrc, ratio,
                                             d_q_, d_kv_win_ + static_cast<size_t>(M_h) * kHeadDim,
                                             lw.attn_sink, d_attn_out_,
                                             start_pos + M_h, M_h, heads_local_, stream_, inv_f,
                                             att_fp8_dst_h, att_sc_dst_h,
                                             /*fuse_commit_swa=*/true,
                                             /*out_fp8_swz128x4=*/fuse_att_q_swz_h,
                                             /*topk_row_off=*/M_h,
                                             /*out_nvfp4_swz128x4=*/fuse_att_nv4_h);
                kernels::mxfp8_grouped_woa(mws_, d_attn_out_, lw.wo_a, d_o_mid_, M_h, o_groups_local_, stream_,
                                           /*x_already_quantized=*/(fuse_att_nv4_h || fuse_att_q_swz_h), /*quant_out_for_next=*/false);
                kernels::mxfp8_linear(mws_, d_o_mid_, lw.wo_b, d_branch_ + static_cast<size_t>(M_h) * kHiddenSize, M_h, stream_, /*x_already_quantized=*/false);
            }
            CUDA_CHECK(cudaEventRecord(ev_att_[1], stream_));
            cd_t1(cd_att1);
            cd_t0();

            // 7. Kick optional Attn RS(1) on `stream_comm_`; CONCURRENTLY run Shared Expert!
            {
                const int g1 = M_h + rank * M_h_loc;
                __nv_bfloat16* br_loc1 = d_branch_ + static_cast<size_t>(g1) * kHiddenSize;
                int32_t* ids_loc1 = moe_ws_.d_topk_ids + static_cast<size_t>(g1) * kTopK;
                float*   wts_loc1 = moe_ws_.d_topk_wts + static_cast<size_t>(g1) * kTopK;

                if (!own_heads) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_att_[1], 0));
                    comm_.reduce_scatter_bf16(d_branch_ + static_cast<size_t>(M_h) * kHiddenSize,
                                              br_loc1, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    CUDA_CHECK(cudaEventRecord(ev_att_rs_[1], stream_comm_));
                }

                if (!own_shared) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_ag_[0], 0));
                    const bool ce_sh_swz = (!kernels::exact_batch_mode() && lw.shared_w2.scales_swz != nullptr &&
                                            static_cast<size_t>(M_h) <= mws_.max_M && static_cast<size_t>(lw.shared_w1.N) <= mws_.max_K);
                    if (ce_ffn_fp4_ag) {
                        kernels::mxfp4_to_nvfp4_128x4_gpu(
                            moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc, nullptr, mws_.d_x_nvfp4_sc,
                            M_h, kHiddenSize, 0.0f, stream_);
                    } else if (ce_ffn_fp8_ag) {
                        kernels::mxfp8_swizzle_scales_128x4_gpu(moe_ws_.d_mxfp4_x_sc, mws_.d_x_sc_swz, M_h, static_cast<int>(kHBlk), stream_);
                    }
                    kernels::mxfp8_dual_swiglu(mws_, d_x_norm_, lw.shared_w1, lw.shared_w3,
                                               moe_ws_.d_sh_g, moe_ws_.d_sh_u, M_h, kSwiGluLimit, stream_,
                                               /*x_already_quantized=*/(ce_ffn_fp4_ag || ce_ffn_fp8_ag), /*quant_out_for_next=*/ce_sh_swz,
                                               /*ext_x_fp8=*/(ce_ffn_fp4_ag || ce_ffn_fp8_ag) ? moe_ws_.d_pf_x_fp8 : nullptr);
                    kernels::mxfp8_linear(mws_, moe_ws_.d_sh_g, lw.shared_w2, d_branch_, M_h, stream_,
                                          /*x_already_quantized=*/ce_sh_swz);
                }

                if (!own_heads) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_att_rs_[1], 0));
                }
                kernels::mhc_post_and_next_pre(
                    d_h4_a_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize, br_loc1,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_h4_b_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                    d_pre_b_  + static_cast<size_t>(M_h_loc) * kHcMult, lw.hc_ffn,
                    static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                    d_pre_a_  + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_emb_    + static_cast<size_t>(M_h_loc) * kHiddenSize, M_h_loc, stream_,
                    nullptr, nullptr,
                    use_aux_pf ? stream_aux_ : nullptr,
                    use_aux_pf ? ev_mhc_go_ : nullptr,
                    use_aux_pf ? ev_mhc_done_ : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                kernels::moe_router_1214(
                    d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                    static_cast<const __nv_bfloat16*>(lw.gate_weight),
                    lw.gate_bias, lw.gate_bias_vl, d_mask_ptr ? (d_mask_ptr + g1) : nullptr,
                    ids_loc1, wts_loc1,
                    M_h_loc, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle);
                if (ce_ffn_fp4_ag) {
                    kernels::mxfp4_quant_linear_raw(
                        d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                        moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g1) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                        M_h_loc, kHiddenSize, stream_);
                    if (pack_ffn_ag) {
                        k_pack_ffn_ag_fp4<<<M_h_loc, 256, 0, stream_>>>(
                            moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g1) * kHHalf,
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                            ids_loc1, wts_loc1,
                            ffn_pack_base + static_cast<size_t>(g1) * kPackFfnRowB, M_h_loc);
                    }
                } else if (ce_ffn_jt_fp4_ag) {
                    kernels::jangt_pf_prep_x_fp4(
                        d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize, lw.exp_gate.jt_su,
                        moe_ws_.d_pf_x_fp8   + static_cast<size_t>(g1) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                        M_h_loc, kHiddenSize, stream_);
                } else if (ce_ffn_fp8_ag) {
                    kernels::mxfp8_quant_linear_raw(
                        d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                        moe_ws_.d_pf_x_fp8  + static_cast<size_t>(g1) * kHiddenSize,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                        M_h_loc, kHiddenSize, stream_);
                }
                CUDA_CHECK(cudaEventRecord(ev_ffn_prep_[1], stream_));

                CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_ffn_prep_[1], 0));
                if (pack_ffn_ag) {
                    comm_.allgather_bytes_gpu(
                        ffn_pack_base + static_cast<size_t>(g1) * kPackFfnRowB,
                        ffn_pack_base + static_cast<size_t>(M_h) * kPackFfnRowB,
                        static_cast<size_t>(M_h_loc) * kPackFfnRowB, stream_comm_, /*force_dma=*/true);
                    k_unpack_ffn_ag_fp4<<<M_h, 256, 0, stream_comm_>>>(
                        ffn_pack_base + static_cast<size_t>(M_h) * kPackFfnRowB,
                        moe_ws_.d_pf_x_fp8   + static_cast<size_t>(M_h) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(M_h) * kHBlk,
                        moe_ws_.d_topk_ids   + static_cast<size_t>(M_h) * kTopK,
                        moe_ws_.d_topk_wts   + static_cast<size_t>(M_h) * kTopK, M_h);
                } else {
                    comm_.allgather_bytes_gpu(ids_loc1, moe_ws_.d_topk_ids + static_cast<size_t>(M_h) * kTopK,
                                              static_cast<size_t>(M_h_loc) * kTopK * sizeof(int32_t), stream_comm_, /*force_dma=*/true);
                    comm_.allgather_bytes_gpu(wts_loc1, moe_ws_.d_topk_wts + static_cast<size_t>(M_h) * kTopK,
                                              static_cast<size_t>(M_h_loc) * kTopK * sizeof(float), stream_comm_, /*force_dma=*/true);
                    if (ce_ffn_fp4_ag || ce_ffn_jt_fp4_ag) {
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(g1) * kHHalf,
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(M_h) * kHHalf,
                            static_cast<size_t>(M_h_loc) * kHHalf, stream_comm_, /*force_dma=*/true);
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(M_h) * kHBlk,
                            static_cast<size_t>(M_h_loc) * kHBlk, stream_comm_, /*force_dma=*/true);
                    } else if (ce_ffn_fp8_ag) {
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(g1) * kHiddenSize,
                            moe_ws_.d_pf_x_fp8 + static_cast<size_t>(M_h) * kHiddenSize,
                            static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_, /*force_dma=*/true);
                        comm_.allgather_bytes_gpu(
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(g1) * kHBlk,
                            moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(M_h) * kHBlk,
                            static_cast<size_t>(M_h_loc) * kHBlk, stream_comm_, /*force_dma=*/true);
                    } else if (use_ag_fp8) {
                        comm_.allgather_bf16_fp8(d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                                 d_x_norm_ + static_cast<size_t>(M_h) * kHiddenSize,
                                                 static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    } else {
                        comm_.allgather_bf16(d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                             d_x_norm_ + static_cast<size_t>(M_h) * kHiddenSize,
                                             static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev_ffn_ag_[1], stream_comm_));
                cd_t1(cd_mhc1);
                cd_t0();

                // Wave 2G: Run own_shared(Half 0) inside the 2.56 ms FFN AG(1) RDMA gap!
                if (own_shared) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_prep_[0], 0));
                    run_own_shared_half(0);
                }
            }

            // 8. [Optional Shared(1)] + UN-SPLIT Routed MoE on Full M (BM=128/256!) with 2-half combine trigger!
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_ag_[1], 0));
            cd_t1(cd_sh0);
            cd_t0();
            if (!own_shared) {
                const bool ce_sh1_swz = (!kernels::exact_batch_mode() && lw.shared_w2.scales_swz != nullptr &&
                                         static_cast<size_t>(M_h) <= mws_.max_M && static_cast<size_t>(lw.shared_w1.N) <= mws_.max_K);
                if (ce_ffn_fp4_ag) {
                    kernels::mxfp4_to_nvfp4_128x4_gpu(
                        moe_ws_.d_pf_x_fp8 + static_cast<size_t>(M_h) * kHHalf,
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(M_h) * kHBlk,
                        nullptr, mws_.d_x_nvfp4_sc, M_h, kHiddenSize, 0.0f, stream_);
                } else if (ce_ffn_fp8_ag) {
                    kernels::mxfp8_swizzle_scales_128x4_gpu(
                        moe_ws_.d_mxfp4_x_sc + static_cast<size_t>(M_h) * kHBlk, mws_.d_x_sc_swz, M_h, static_cast<int>(kHBlk), stream_);
                }
                kernels::mxfp8_dual_swiglu(mws_, d_x_norm_ + static_cast<size_t>(M_h) * kHiddenSize,
                                           lw.shared_w1, lw.shared_w3,
                                           moe_ws_.d_sh_g, moe_ws_.d_sh_u, M_h, kSwiGluLimit, stream_,
                                           /*x_already_quantized=*/(ce_ffn_fp4_ag || ce_ffn_fp8_ag), /*quant_out_for_next=*/ce_sh1_swz,
                                           /*ext_x_fp8=*/ce_ffn_fp4_ag
                                               ? (moe_ws_.d_pf_x_fp8 + static_cast<size_t>(M_h) * kHHalf)
                                               : (ce_ffn_fp8_ag ? (moe_ws_.d_pf_x_fp8 + static_cast<size_t>(M_h) * kHiddenSize) : nullptr));
                kernels::mxfp8_linear(mws_, moe_ws_.d_sh_g, lw.shared_w2,
                                      d_branch_ + static_cast<size_t>(M_h) * kHiddenSize, M_h, stream_,
                                      /*x_already_quantized=*/ce_sh1_swz);
            }

            // Wave 2K: Fused Combine -> Direct NIC MXFP8 RS2/RS4 Staging (deletes k_stage_rs4 + 75% y_out BF16 writes!)
            comm::RsFp8DirectSlot rs_dir[2]{};
            bool rs_dir_ok = false;
            if (own_shared && use_rs_fp8 && (M & 1) == 0 && M >= 2 && kernels::pf_down_writes_fp8(lw.exp_gate, lw.exp_down) &&
                static_cast<size_t>(M_h) * kHiddenSize == sh_half_n * static_cast<size_t>(weights_.world_size)) {
                if (comm_.prepare_rs_bf16_fp8_direct(sh_half_n, stream_comm_, rs_dir[0])) {
                    if (comm_.prepare_rs_bf16_fp8_direct(sh_half_n, stream_comm_, rs_dir[1])) {
                        rs_dir_ok = true;
                    } else {
                        // Should never happen since both halves have identical sh_half_n; guard defensively.
                        rs_dir[0].active = false;
                    }
                }
            }

            // Wave 4A + Early-L1: Overlap L1 (when prefetched behind previous chunk) AND L14 Engram H2D + RoCE
            // scatter_bytes_from_r0 on stream_comm_ behind L0 / L13 MoE!
            // Guard k_moe_combine (which writes rs_dir[0/1]) with wait_before_combine = ev_engram_sc_ so
            // scatter_bytes_from_r0 never collides with rs_dir[0/1] staging buffers!
            bool ce_early_eng_sc = false;
            if (l == 0 && l1_hit_all && engram_mode_ == 2 && weights_.layers[1].engram_wkv.valid()) {
                if (fetch_engram_here) {
                    const auto tw0 = prof_ce ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool read_ok = engram_.wait_prefetch(0);
                    if (prof_ce) {
                        ce_eng_wait_ms[0] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    }
                    if (!read_ok && logits_mode == LogitsMode::None && comm_.is_distributed()) {
                        engram::stop_reader(weights_.rank, "Engram table read failed during prompt read");
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_engram_l1_,
                                               static_cast<size_t>(M) * engram::kEngramPackedTokBytes,
                                               cudaMemcpyHostToDevice, stream_comm_));
                    CUDA_CHECK(cudaEventRecord(ev_engram_h2d_[0], stream_comm_));
                    engram_h2d_pending_[0] = true;
                    // Kick L14 NVMe prefetch 1 full layer earlier!
                    if (engram_h2d_pending_[1]) {
                        CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[1]));
                        engram_h2d_pending_[1] = false;
                    }
                    begin_engram(1, h_rows_l14_, M, h_engram_l14_);
                    if (next_tokens != nullptr && next_M > 0) need_kick_next_l1 = true;
                }
                uint8_t* d_eb = reinterpret_cast<uint8_t*>(d_engram_in_);
                const size_t hb = static_cast<size_t>(M_h_loc) * engram::kEngramPackedTokBytes;
                comm_.scatter_bytes_from_r0(d_eb, d_eb, hb, stream_comm_);
                comm_.scatter_bytes_from_r0(d_eb + static_cast<size_t>(M_h) * engram::kEngramPackedTokBytes,
                                            d_eb + hb, hb, stream_comm_);
                CUDA_CHECK(cudaEventRecord(ev_engram_sc_, stream_comm_));
                ce_l1_engram_scattered = true;
                ce_early_eng_sc = true;
            } else if (l == 13 && engram_mode_ == 2 && weights_.layers[14].engram_wkv.valid()) {
                if (fetch_engram_here) {
                    const auto tw0 = prof_ce ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    // PR #62 (credit @Blackwellboy): stop prompt read on failed L14 Engram fetch at early scatter.
                    const bool read_ok = engram_.wait_prefetch(1);
                    if (prof_ce) {
                        ce_eng_wait_ms[1] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    }
                    if (!read_ok && logits_mode == LogitsMode::None && comm_.is_distributed()) {
                        engram::stop_reader(weights_.rank, "Engram table read failed during prompt read");
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_engram_l14_,
                                               static_cast<size_t>(M) * engram::kEngramPackedTokBytes,
                                               cudaMemcpyHostToDevice, stream_comm_));
                    CUDA_CHECK(cudaEventRecord(ev_engram_h2d_[1], stream_comm_));
                    engram_h2d_pending_[1] = true;
                    if (need_kick_next_l1) kick_next_l1_engram(/*blocking_h2d=*/true);
                }
                uint8_t* d_eb = reinterpret_cast<uint8_t*>(d_engram_in_);
                const size_t hb = static_cast<size_t>(M_h_loc) * engram::kEngramPackedTokBytes;
                comm_.scatter_bytes_from_r0(d_eb, d_eb, hb, stream_comm_);
                comm_.scatter_bytes_from_r0(d_eb + static_cast<size_t>(M_h) * engram::kEngramPackedTokBytes,
                                            d_eb + hb, hb, stream_comm_);
                CUDA_CHECK(cudaEventRecord(ev_engram_sc_, stream_comm_));
                ce_l14_engram_scattered = true;
                ce_early_eng_sc = true;
            }

            kernels::janght_moe_routed_forward(
                moe_ws_, d_x_norm_, moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                d_branch_, M, kTopK, kSwiGluLimit, /*add_to_y=*/!own_shared, stream_,
                /*wait_before_combine=*/ce_early_eng_sc ? ev_engram_sc_ : nullptr, /*half0_done_ev=*/ev_moe_comb_[0],
                /*row_cap=*/nullptr, /*x_mxfp4_prequant=*/(ce_ffn_fp4_ag || ce_ffn_fp8_ag || ce_ffn_jt_fp4_ag),
                rs_dir_ok ? &rs_dir[0] : nullptr, rs_dir_ok ? &rs_dir[1] : nullptr);
            CUDA_CHECK(cudaEventRecord(ev_moe_comb_[1], stream_));
            cd_t1(cd_moe);
            cd_t0();

            // 9. Async FFN RS(0) [overlapped with Combine(1) + own_shared!] & FFN RS(1) [overlapped with Next-Layer Half-0!]
            CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_moe_comb_[0], 0));
            if (rs_dir_ok) {
                comm_.finish_rs_bf16_fp8_direct(rs_dir[0],
                                                d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                                stream_comm_, nullptr);
            } else if (use_rs_fp8) {
                comm_.reduce_scatter_bf16_fp8(d_branch_,
                                              d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                              sh_half_n, stream_comm_, nullptr);
            } else {
                comm_.reduce_scatter_bf16(d_branch_,
                                          d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                          sh_half_n, stream_comm_);
            }
            CUDA_CHECK(cudaEventRecord(ev_ffn_rs_[0], stream_comm_));

            CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_moe_comb_[1], 0));
            if (rs_dir_ok) {
                comm_.finish_rs_bf16_fp8_direct(rs_dir[1],
                                                d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                                                stream_comm_, nullptr);
            } else if (use_rs_fp8) {
                comm_.reduce_scatter_bf16_fp8(d_branch_ + static_cast<size_t>(M_h) * kHiddenSize,
                                              d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                                              sh_half_n, stream_comm_, nullptr);
            } else {
                comm_.reduce_scatter_bf16(d_branch_ + static_cast<size_t>(M_h) * kHiddenSize,
                                          d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                                          sh_half_n, stream_comm_);
            }
            CUDA_CHECK(cudaEventRecord(ev_ffn_rs_[1], stream_comm_));

            // Wave 2G: Run own_shared(Half 1) during the FFN RS(0) RDMA xchg gap (finishes BEFORE k_reduce_mxfp8!)
            if (own_shared) {
                run_own_shared_half(1);
            }
            cd_t1(cd_sh1);
            cd_t0();

            if (l == kNumEncoderLayers - 1) {
                // Exiting Encoder -> Layer 20: fuse Half 0/1 mHC + Wave 4A local L20 comp_wkv (10x less RoCE!)
                // + tail-only x_norm broadcast!
                const auto& nlw = weights_.layers[kNumEncoderLayers];
                const int off20_e = dec_rs_off20;
                const bool l20_local_ckv = own_heads && (kLayerCompressRatio[kNumEncoderLayers] == 1);
                const bool l20_tail_bcast = l20_local_ckv && (off20_e < M) &&
                                            (off20_e >= M_h + (W - 1) * M_h_loc) &&
                                            (comm_.is_roce_tp4() || (W == 2 && comm_.ring_bulk_ok()));
                __nv_bfloat16* ckv_all = reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_ckv);
                l20_local_ckv_ready = l20_local_ckv;

                join_mhc_aux();
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[0], 0));
                kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                               d_post_, d_comb_, d_h4_a_,
                                               d_pre_a_, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_, d_emb_, M_h_loc, stream_,
                                               nullptr, nullptr,
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, false, false, true,
                                               own_shared ? sh_own : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                if (l20_local_ckv) {
                    kernels::bf16_linear(mws_.lt_handle, d_emb_, static_cast<const __nv_bfloat16*>(nlw.comp_wkv),
                                         ckv_all + static_cast<size_t>(rank * M_h_loc) * kHeadDim,
                                         M_h_loc, kHeadDim, kHiddenSize, stream_);
                }
                CUDA_CHECK(cudaEventRecord(ev_qkv_[0], stream_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_qkv_[0], 0));
                if (l20_local_ckv) {
                    comm_.allgather_bf16(ckv_all + static_cast<size_t>(rank * M_h_loc) * kHeadDim,
                                         ckv_all, static_cast<size_t>(M_h_loc) * kHeadDim, stream_comm_);
                    if (off20_e < M_h) {
                        comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    }
                } else {
                    comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                }
                CUDA_CHECK(cudaEventRecord(ev_ag_att_[0], stream_comm_));

                join_mhc_aux();
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[1], 0));
                kernels::mhc_post_and_next_pre(
                    d_h4_b_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                    d_branch_ + static_cast<size_t>(M_h + rank * M_h_loc) * kHiddenSize,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_h4_a_   + static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize,
                    d_pre_a_  + static_cast<size_t>(M_h_loc) * kHcMult,
                    nlw.hc_attn, static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                    d_pre_b_  + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_post_   + static_cast<size_t>(M_h_loc) * kHcMult,
                    d_comb_   + static_cast<size_t>(M_h_loc) * kHcMult * kHcMult,
                    d_emb_    + static_cast<size_t>(M_h_loc) * kHiddenSize, M_h_loc, stream_,
                    nullptr, nullptr,
                    use_aux_pf ? stream_aux_ : nullptr,
                    use_aux_pf ? ev_mhc_go_ : nullptr,
                    use_aux_pf ? ev_mhc_done_ : nullptr,
                    nullptr, nullptr, nullptr, false, false, true,
                    own_shared ? (sh_own + sh_half_n) : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                if (l20_local_ckv) {
                    kernels::bf16_linear(mws_.lt_handle, d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                         static_cast<const __nv_bfloat16*>(nlw.comp_wkv),
                                         ckv_all + static_cast<size_t>(M_h + rank * M_h_loc) * kHeadDim,
                                         M_h_loc, kHeadDim, kHiddenSize, stream_);
                }
                CUDA_CHECK(cudaEventRecord(ev_qkv_[1], stream_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_comm_, ev_qkv_[1], 0));
                if (l20_local_ckv) {
                    comm_.allgather_bf16(ckv_all + static_cast<size_t>(M_h + rank * M_h_loc) * kHeadDim,
                                         ckv_all + static_cast<size_t>(M_h) * kHeadDim,
                                         static_cast<size_t>(M_h_loc) * kHeadDim, stream_comm_);
                    if (l20_tail_bcast) {
                        const int loc_off = off20_e - (M_h + (W - 1) * M_h_loc);
                        const int m_tail  = M - off20_e;
                        if (rank == W - 1) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_x_norm_ + static_cast<size_t>(off20_e) * kHiddenSize,
                                d_emb_    + static_cast<size_t>(M_h_loc + loc_off) * kHiddenSize,
                                static_cast<size_t>(m_tail) * kHiddenSize * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream_comm_));
                        }
                        comm_.bcast_bytes_from_rank(W - 1,
                                                    d_x_norm_ + static_cast<size_t>(off20_e) * kHiddenSize,
                                                    static_cast<size_t>(m_tail) * kHiddenSize * sizeof(__nv_bfloat16),
                                                    stream_comm_);
                    } else if (off20_e < M) {
                        comm_.allgather_bf16(d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                             d_x_norm_ + static_cast<size_t>(M_h) * kHiddenSize,
                                             static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                    }
                } else {
                    comm_.allgather_bf16(d_emb_ + static_cast<size_t>(M_h_loc) * kHiddenSize,
                                         d_x_norm_ + static_cast<size_t>(M_h) * kHiddenSize,
                                         static_cast<size_t>(M_h_loc) * kHiddenSize, stream_comm_);
                }
                CUDA_CHECK(cudaEventRecord(ev_ag_att_[1], stream_comm_));
                ce_prev_h0_prepared     = false;
                ce_prev_ffn_rs1_pending = false;
            } else if (can_fuse_ffn_next(l)) {
                // Overlapped Lookahead: run Next-Layer Half-0 mHC + QKV DURING FFN RS(1), then queue Next Attn AG(0)!
                const int nl = l + 1;
                const auto& nlw = weights_.layers[nl];
                const double* ninv_f = (kLayerCompressRatio[nl] == 0) ? d_ord_inv_freq_ : d_yarn_inv_freq_;
                const bool next_kv_or_idx = is_kv_src_layer(nl) || is_idx_src_layer(nl);

                const bool next_qkv_nv4 = (!kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 != nullptr && nlw.wq_a.s_nvfp4 != nullptr &&
                                           mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                           static_cast<size_t>(M_h_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool next_qkv_swz = (!next_qkv_nv4 && !kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 == nullptr &&
                                           nlw.wq_a.scales_swz != nullptr &&
                                           static_cast<size_t>(M_h_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool next_qkv_pre = next_qkv_nv4 || next_qkv_swz;
                join_mhc_aux();
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[0], 0));
                kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                               d_post_, d_comb_, d_h4_a_,
                                               d_pre_a_, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_,
                                               d_emb_, M_h_loc, stream_,
                                               next_qkv_nv4 ? mws_.d_x_nvfp4 : (next_qkv_swz ? mws_.d_x_fp8 : nullptr),
                                               next_qkv_nv4 ? mws_.d_x_nvfp4_sc : (next_qkv_swz ? mws_.d_x_sc_swz : nullptr),
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, next_qkv_swz, next_qkv_nv4, next_kv_or_idx,
                                               own_shared ? sh_own : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                emit_qkv_half(0, nl, nlw, ninv_f, next_qkv_pre);
                emit_ag_att_half(0, nl, next_kv_or_idx, !own_heads);
                ce_prev_h0_prepared     = true;
                ce_prev_ffn_rs1_pending = true;
            } else {
                // Next layer is Engram (l+1 in {1, 14}): run Half 0 post_combine during FFN RS(1)!
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ffn_rs_[0], 0));
                kernels::mhc_post_combine(d_h4_b_, d_branch_ + static_cast<size_t>(rank * M_h_loc) * kHiddenSize,
                                          d_post_, d_comb_, d_h4_a_, M_h_loc, stream_,
                                          own_shared ? sh_own : nullptr);
                ce_prev_h0_prepared     = false;
                ce_prev_ffn_rs1_pending = true;
            }
            if (prof_ce) {
                cd_t1(cd_nxt);
                cudaEventRecord(ev_ce1, stream_);
                cudaEventSynchronize(ev_ce1);
                float lms = 0.0f;
                cudaEventElapsedTime(&lms, ev_ce_s, ev_ce1);
                ce_l_ms[l] = lms;
                if (ce_det) {
                    std::fprintf(stderr,
                        "[PROF-CE-L3 r=%d M=%d] tot=%.1fms | q0+mhc1+qkv1=%.1f att0=%.1f q1+att1=%.1f mhc+rtr1=%.1f sh0+waitAg1=%.1f moe=%.1f sh1=%.1f nxt_h0=%.1f\n",
                        weights_.rank, M, lms, cd_q0, cd_att0, cd_att1, cd_mhc1, cd_sh0, cd_moe, cd_sh1, cd_nxt);
                }
            }
            continue;
        }

        // B. Capture DSpark Target Hidden Taps right BEFORE Layers 37, 38, 39
        if (capture_taps && (l == 37 || l == 38 || l == 39)) {
            int tap_idx = l - 37;
            const int cur_cap_off = M_cur - cap_rows;
            dim3 tg((kHiddenSize + 255) / 256, cap_rows, 1);
            k_capture_mhc_mean_tap<<<tg, 256, 0, stream_>>>(d_h4_a_, d_taps_, cur_cap_off, cap_rows, tap_idx);
        }

        // C. Attention Sub-Block (mHC -> [L20 KV boundary] -> wq_a/wq_b/wkv -> RoPE -> CSA2 -> InvRoPE -> wo_a/wo_b -> TP AR/RS -> mHC post)
        // forward_chunk runs canonical 0-ULP batch-invariant prefill kernels across ALL M (exact_batch_mode() == false),
        // guaranteeing bit-exact 0-ULP prefix cache parity even when a cached-prefix suffix has M <= 16 tokens!
        const bool fuse_q = kernels::exact_batch_mode() && (M_cur <= 16);
        const bool fuse_att_q = fuse_q && (aws_.d_split_o != nullptr) &&
                                (static_cast<size_t>(o_groups_local_) * 4096ULL <= mws_.max_K);
        if (l == 0 || !can_fuse_ffn_next(l - 1)) {
            join_mhc_aux();
            t_start();
            const bool need_x_bf16 = (is_kv_src_layer(l) || is_idx_src_layer(l) || l == kNumEncoderLayers);
            const bool pre_nv4 = (!fuse_q && !kernels::exact_batch_mode() && lw.wq_a.w_nvfp4 != nullptr && lw.wq_a.s_nvfp4 != nullptr &&
                                  mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                  static_cast<size_t>(M_rs) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            const bool pre_swz = (!pre_nv4 && !fuse_q && !kernels::exact_batch_mode() && lw.wq_a.w_nvfp4 == nullptr &&
                                  lw.wq_a.scales_swz != nullptr &&
                                  static_cast<size_t>(M_rs) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            const bool pre_any = pre_nv4 || pre_swz;
            kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, lw.hc_attn,
                                      static_cast<const __nv_bfloat16*>(lw.attn_norm),
                                      d_pre_b_, d_post_, d_comb_,
                                      (pre_any && !need_x_bf16) ? nullptr : (rs_active ? d_emb_ : d_x_norm_),
                                      M_rs, stream_,
                                      (!rs_active && fuse_q) ? mws_.d_x_fp8 : (pre_nv4 ? mws_.d_x_nvfp4 : (pre_swz ? mws_.d_x_fp8 : nullptr)),
                                      (!rs_active && fuse_q) ? mws_.d_x_sc_lin : (pre_nv4 ? mws_.d_x_nvfp4_sc : (pre_swz ? mws_.d_x_sc_swz : nullptr)),
                                      use_aux_pf ? stream_aux_ : nullptr,
                                      use_aux_pf ? ev_mhc_go_ : nullptr,
                                      use_aux_pf ? ev_mhc_done_ : nullptr,
                                      nullptr, nullptr, nullptr, pre_swz, pre_nv4);
            if (use_aux_pf) mhc_aux_pending = true;
            x_att_swz_ready = pre_any;
            t_acc(p_mhc);
        }

        const int ratio = kLayerCompressRatio[l];
        const int ksrc = kv_src_idx_for_layer(l);
        bool did_kv_early = false;
        int x_att_slice_off = 0;
        int state_att_slice_off = 0;

        // Exact 0-ULP Encoder->Decoder Boundary at Layer 20:
        //   1. If row-sharded, AllGather d_emb_ -> d_x_norm_ for Layer 20 KV compress.
        //   2. Always compress & store `kv_src=3` for ALL M rows first!
        //   3. If causal SWA cone [off20..M) is empty -> break immediately (0 decoder work, 0 h4 AllGather!).
        //   4. Otherwise exit row-shard cleanly into compacted [0..M_cur-1] decoder state!
        if (l == kNumEncoderLayers && (use_row_shard || enable_dec_pyramid)) {
            if (use_ce_overlap) {
                // Layer 20 x_norm AllGather(0 & 1) was already pipelined on stream_comm_ at end of Layer 19!
                if (prof_ce) cudaEventRecord(ev_ce_s, stream_);
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ag_att_[1], 0));
            } else if (use_row_shard) {
                join_mhc_aux();
                t_start();
                comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
                t_acc(p_ar);
            }
            t_start();
            if (l20_local_ckv_ready) aws_.pre_x = d_x_norm_;
            attn::kv_compress_and_store(kv_pool_, aws_, slot_idx, ksrc, ratio,
                                        d_x_norm_, lw, d_yarn_inv_freq_,
                                        mws_.lt_handle, start_pos, M, stream_, &comm_);
            if (l20_local_ckv_ready) { aws_.pre_x = nullptr; l20_local_ckv_ready = false; }
            t_acc(p_idx);
            if (prof_ce) {
                cudaEventRecord(ev_ce1, stream_);
                cudaEventSynchronize(ev_ce1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_ce_s, ev_ce1);
                ce_l20_kv_ms = ms;
            }
            did_kv_early = true;

            const int off20 = dec_rs_off20;
            if (off20 >= M) {
                join_mhc_aux();
                break; // Pure encoder chunk complete: all 4 KV sources populated, 0 decoder work needed!
            }
            row_off = off20;
            M_cur   = M - off20;
            pos_cur = start_pos + off20;
            x_att_slice_off = off20;
            const bool enter_dec_rs = dec_rs_eligible && (M_cur >= 512) && ((M_cur & 127) == 0);
            const int  dec_n_sb     = M_cur / 128;
            const int  dec_m_loc    = M_cur / W;
            if (use_ce_overlap) {
                if (prof_ce) cudaEventRecord(ev_ce_s, stream_);
                // Wave 4A / 4G: When all [off20..M) decoder tail rows live on Rank W-1 (always true @ 32K on 2x & 4x!),
                // scatter ONLY each rank's 1/W super-block rows from Rank W-1 (4x less RoCE than bcast, 25x less than full AG!)
                const bool tail_single_rank = (off20 >= M_h + (W - 1) * M_h_loc) &&
                                              (comm_.is_roce_tp4() || (W == 2 && comm_.ring_bulk_ok()));
                if (tail_single_rank) {
                    const int loc_off = off20 - (M_h + (W - 1) * M_h_loc);
                    const size_t src_row = static_cast<size_t>(M_h_loc + loc_off); // >= M_h_loc >= M_cur -> 100% disjoint from [0..M_cur)!
                    if (enter_dec_rs) {
                        if (rank == W - 1) {
                            sb_pack_u4(d_h4_a_ + src_row * kHcMult * kHiddenSize, d_h4_b_,
                                       dec_n_sb, static_cast<int>((kHcMult * kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
                        }
                        comm_.scatter_bytes_from_rank(W - 1, d_h4_b_, d_h4_a_,
                                                      static_cast<size_t>(dec_m_loc) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), stream_);
                        join_mhc_aux();
                        uint4* sc_src = reinterpret_cast<uint4*>(d_branch_);
                        uint4* sc_dst = sc_src + static_cast<size_t>(M_cur) * 6ULL;
                        if (rank == W - 1) {
                            const size_t tot_sc = static_cast<size_t>(M_cur) * 6ULL;
                            k_sb_pack_dec_scalars_u4<<<static_cast<int>((tot_sc + 255ULL) / 256ULL), 256, 0, stream_>>>(
                                reinterpret_cast<const uint4*>(d_pre_b_ + src_row * kHcMult),
                                reinterpret_cast<const uint4*>(d_post_  + src_row * kHcMult),
                                reinterpret_cast<const uint4*>(d_comb_  + src_row * kHcMult * kHcMult),
                                sc_src, dec_n_sb, dec_rs_b_loc, W);
                        }
                        comm_.scatter_bytes_from_rank(W - 1, sc_src, sc_dst,
                                                      static_cast<size_t>(dec_m_loc) * 6ULL * 16ULL, stream_);
                        {
                            const size_t tot_loc = static_cast<size_t>(dec_m_loc) * 6ULL;
                            k_unpack_dec_scalars_u4<<<static_cast<int>((tot_loc + 255ULL) / 256ULL), 256, 0, stream_>>>(
                                sc_dst, reinterpret_cast<uint4*>(d_pre_b_),
                                reinterpret_cast<uint4*>(d_post_), reinterpret_cast<uint4*>(d_comb_), dec_m_loc);
                        }
                        dec_rs_active = true;
                    } else {
                        if (rank == W - 1) {
                            CUDA_CHECK(cudaMemcpyAsync(d_h4_a_,
                                                       d_h4_a_ + src_row * kHcMult * kHiddenSize,
                                                       static_cast<size_t>(M_cur) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                                                       cudaMemcpyDeviceToDevice, stream_));
                        }
                        comm_.bcast_bytes_from_rank(W - 1, d_h4_a_,
                                                    static_cast<size_t>(M_cur) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16), stream_);
                        join_mhc_aux();
                        if (rank == W - 1) {
                            CUDA_CHECK(cudaMemcpyAsync(d_pre_b_, d_pre_b_ + src_row * kHcMult,
                                                       static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream_));
                            CUDA_CHECK(cudaMemcpyAsync(d_post_, d_post_ + src_row * kHcMult,
                                                       static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream_));
                            CUDA_CHECK(cudaMemcpyAsync(d_comb_, d_comb_ + src_row * kHcMult * kHcMult,
                                                       static_cast<size_t>(M_cur) * kHcMult * kHcMult * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream_));
                        }
                        comm_.bcast_bytes_from_rank(W - 1, d_pre_b_, static_cast<size_t>(M_cur) * kHcMult * sizeof(float), stream_);
                        comm_.bcast_bytes_from_rank(W - 1, d_post_,  static_cast<size_t>(M_cur) * kHcMult * sizeof(float), stream_);
                        comm_.bcast_bytes_from_rank(W - 1, d_comb_,  static_cast<size_t>(M_cur) * kHcMult * kHcMult * sizeof(float), stream_);
                    }
                } else {
                    // Reassemble ONLY the halves overlapping [off20..M) (skips Half 0 completely on 8K/16K -> 2x faster!)
                    const int h_lo = (off20 >= M_h) ? 1 : 0;
                    for (int h = h_lo; h < 2; ++h) {
                        comm_.allgather_bf16(d_h4_a_ + static_cast<size_t>(h * M_h_loc) * kHcMult * kHiddenSize,
                                             d_h4_b_ + static_cast<size_t>(h * M_h) * kHcMult * kHiddenSize,
                                             static_cast<size_t>(M_h_loc) * kHcMult * kHiddenSize, stream_);
                    }
                    if (enter_dec_rs) {
                        sb_extract_u4(d_h4_b_ + static_cast<size_t>(off20) * kHcMult * kHiddenSize, d_h4_a_,
                                      dec_n_sb, static_cast<int>((kHcMult * kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_h4_a_,
                                                   d_h4_b_ + static_cast<size_t>(off20) * kHcMult * kHiddenSize,
                                                   static_cast<size_t>(M_cur) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, stream_));
                    }
                    join_mhc_aux();
                    for (int h = h_lo; h < 2; ++h) {
                        comm_.allgather_bytes_gpu(d_pre_b_ + static_cast<size_t>(h * M_h_loc) * kHcMult,
                                                  d_pre_a_ + static_cast<size_t>(h * M_h) * kHcMult,
                                                  static_cast<size_t>(M_h_loc) * kHcMult * sizeof(float), stream_);
                    }
                    if (enter_dec_rs) {
                        sb_extract_u4(d_pre_a_ + static_cast<size_t>(off20) * kHcMult, d_pre_b_, dec_n_sb, 1);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_pre_b_, d_pre_a_ + static_cast<size_t>(off20) * kHcMult,
                                                   static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_));
                    }
                    for (int h = h_lo; h < 2; ++h) {
                        comm_.allgather_bytes_gpu(d_post_ + static_cast<size_t>(h * M_h_loc) * kHcMult,
                                                  reinterpret_cast<float*>(d_emb_) + static_cast<size_t>(h * M_h) * kHcMult,
                                                  static_cast<size_t>(M_h_loc) * kHcMult * sizeof(float), stream_);
                    }
                    if (enter_dec_rs) {
                        sb_extract_u4(reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult, d_post_, dec_n_sb, 1);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_post_, reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult,
                                                   static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_));
                    }
                    for (int h = h_lo; h < 2; ++h) {
                        comm_.allgather_bytes_gpu(d_comb_ + static_cast<size_t>(h * M_h_loc) * kHcMult * kHcMult,
                                                  reinterpret_cast<float*>(d_emb_) + static_cast<size_t>(h * M_h) * kHcMult * kHcMult,
                                                  static_cast<size_t>(M_h_loc) * kHcMult * kHcMult * sizeof(float), stream_);
                    }
                    if (enter_dec_rs) {
                        sb_extract_u4(reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult * kHcMult, d_comb_, dec_n_sb, 4);
                        dec_rs_active = true;
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_comb_, reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult * kHcMult,
                                                   static_cast<size_t>(M_cur) * kHcMult * kHcMult * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_));
                    }
                }
                if (prof_ce) {
                    cudaEventRecord(ev_ce1, stream_);
                    cudaEventSynchronize(ev_ce1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_ce_s, ev_ce1);
                    ce_l20_h4ag_ms = ms;
                }
                state_att_slice_off = 0;
            } else if (use_row_shard) {
                t_start();
                comm_.allgather_bf16(d_h4_a_, d_h4_b_, static_cast<size_t>(M_loc) * kHcMult * kHiddenSize, stream_);
                if (enter_dec_rs) {
                    sb_extract_u4(d_h4_b_ + static_cast<size_t>(off20) * kHcMult * kHiddenSize, d_h4_a_,
                                  dec_n_sb, static_cast<int>((kHcMult * kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_h4_a_,
                                               d_h4_b_ + static_cast<size_t>(off20) * kHcMult * kHiddenSize,
                                               static_cast<size_t>(M_cur) * kHcMult * kHiddenSize * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice, stream_));
                }
                comm_.allgather_bytes_gpu(d_pre_b_, d_pre_a_, static_cast<size_t>(M_loc) * kHcMult * sizeof(float), stream_);
                if (enter_dec_rs) {
                    sb_extract_u4(d_pre_a_ + static_cast<size_t>(off20) * kHcMult, d_pre_b_, dec_n_sb, 1);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_pre_b_, d_pre_a_ + static_cast<size_t>(off20) * kHcMult,
                                               static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                }
                comm_.allgather_bytes_gpu(d_post_, d_emb_, static_cast<size_t>(M_loc) * kHcMult * sizeof(float), stream_);
                if (enter_dec_rs) {
                    sb_extract_u4(reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult, d_post_, dec_n_sb, 1);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_post_, reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult,
                                               static_cast<size_t>(M_cur) * kHcMult * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                }
                comm_.allgather_bytes_gpu(d_comb_, d_emb_, static_cast<size_t>(M_loc) * kHcMult * kHcMult * sizeof(float), stream_);
                if (enter_dec_rs) {
                    sb_extract_u4(reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult * kHcMult, d_comb_, dec_n_sb, 4);
                    dec_rs_active = true;
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_comb_, reinterpret_cast<const float*>(d_emb_) + static_cast<size_t>(off20) * kHcMult * kHcMult,
                                               static_cast<size_t>(M_cur) * kHcMult * kHcMult * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                }
                t_acc(p_ar);
                state_att_slice_off = 0; // already compacted to [0..M_cur-1]!
            } else {
                state_att_slice_off = off20;
            }
        }

        const __nv_bfloat16* x_att_in  = d_x_norm_ + static_cast<size_t>(x_att_slice_off) * kHiddenSize;
        const __nv_bfloat16* h4_att_in = d_h4_a_   + static_cast<size_t>(state_att_slice_off) * kHcMult * kHiddenSize;
        const float* pre_b_att_in      = d_pre_b_  + static_cast<size_t>(state_att_slice_off) * kHcMult;
        const float* post_att_in       = d_post_   + static_cast<size_t>(state_att_slice_off) * kHcMult;
        const float* comb_att_in       = d_comb_   + static_cast<size_t>(state_att_slice_off) * kHcMult * kHcMult;
        const uint8_t* d_mask_cur      = d_mask_ptr ? (d_mask_ptr + row_off) : nullptr;

        const double* inv_f = (ratio == 0) ? d_ord_inv_freq_ : d_yarn_inv_freq_;
        if (x_att_slice_off != 0 || (l == kNumEncoderLayers && (use_ce_overlap || use_row_shard))) {
            x_att_swz_ready = false;
        }
        if (rs_active) {
            // Row-sharded replicated projections (4x faster on TP=4!) + 6.2x smaller Q/KV AllGather!
            t_start();
            __nv_bfloat16* d_qr_loc = d_qr_ + static_cast<size_t>(my_row0) * kQLoraRank;
            __nv_bfloat16* d_kv_loc = d_kv_win_ + static_cast<size_t>(my_row0) * kHeadDim;
            kernels::mxfp8_dual_linear(mws_, d_emb_, lw.wq_a, d_qr_loc, lw.wkv, d_kv_loc, M_loc, stream_,
                                       /*x_already_quantized=*/x_att_swz_ready);
            x_att_swz_ready = false;
            kernels::rms_norm_bf16(d_qr_loc, static_cast<const __nv_bfloat16*>(lw.q_norm), d_qr_loc, M_loc, kQLoraRank, kRmsNormEps, stream_);
            kernels::rms_norm_bf16(d_kv_loc, static_cast<const __nv_bfloat16*>(lw.kv_norm), d_kv_loc, M_loc, kHeadDim, kRmsNormEps, stream_);
            kernels::rope_apply_pos(d_kv_loc, start_pos + my_row0, inv_f, M_loc, 1, kHeadDim, stream_, false);
            kernels::act_quant_dequant_fp8_inplace(d_kv_loc, M_loc, kHeadDim, stream_);
            t_acc(p_qkv);

            t_start();
            comm_.allgather_bf16(d_qr_loc, d_qr_, static_cast<size_t>(M_loc) * kQLoraRank, stream_);
            comm_.allgather_bf16(d_kv_loc, d_kv_win_, static_cast<size_t>(M_loc) * kHeadDim, stream_);
            if (is_kv_src_layer(l) || is_idx_src_layer(l)) {
                comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
            }
            t_acc(p_ar);

            t_start();
            kernels::mxfp8_linear(mws_, d_qr_, lw.wq_b, d_q_, M, stream_);
            kernels::rope_apply_pos(d_q_, start_pos, inv_f, M, heads_local_, kHeadDim, stream_, false);
            t_acc(p_qkv);
        } else if (dec_rs_active && l > kNumEncoderLayers) {
            // Wave 4G-v2: Super-block row-sharded Decoder QKV (packed qr+kv AG, zero extra d_emb copy!)
            const int n_sb = M_cur / 128;
            const int M_cur_loc = M_cur / W;
            t_start();
            kernels::mxfp8_dual_linear(mws_, d_emb_, lw.wq_a, d_qr_, lw.wkv, d_kv_win_, M_cur_loc, stream_,
                                       /*x_already_quantized=*/x_att_swz_ready);
            x_att_swz_ready = false;
            kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(lw.q_norm), d_qr_, M_cur_loc, kQLoraRank, kRmsNormEps, stream_);
            kernels::rms_norm_bf16(d_kv_win_, static_cast<const __nv_bfloat16*>(lw.kv_norm), d_kv_win_, M_cur_loc, kHeadDim, kRmsNormEps, stream_);
            t_acc(p_qkv);

            t_start();
            const size_t pack_tot = static_cast<size_t>(M_cur_loc) * kDecQkvU4;
            k_pack_dec_qkv_ag_u4<<<static_cast<int>((pack_tot + 255ULL) / 256ULL), 256, 0, stream_>>>(
                reinterpret_cast<const uint4*>(d_qr_), reinterpret_cast<const uint4*>(d_kv_win_),
                reinterpret_cast<uint4*>(d_branch_), M_cur_loc);
            comm_.allgather_bytes_gpu(d_branch_, d_h4_b_, pack_tot * 16ULL, stream_);
            const size_t unp_tot = static_cast<size_t>(M_cur) * kDecQkvU4;
            k_sb_unpack_dec_qkv_u4<<<static_cast<int>((unp_tot + 255ULL) / 256ULL), 256, 0, stream_>>>(
                reinterpret_cast<const uint4*>(d_h4_b_),
                reinterpret_cast<uint4*>(d_qr_), reinterpret_cast<uint4*>(d_kv_win_),
                n_sb, dec_rs_b_loc, W);
            if (is_idx_src_layer(l)) {
                comm_.allgather_bf16(d_emb_, d_branch_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
                sb_unpack_u4(d_branch_, d_x_norm_, n_sb, static_cast<int>((kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
            }
            t_acc(p_ar);

            t_start();
            kernels::mxfp8_linear(mws_, d_qr_, lw.wq_b, d_q_, M_cur, stream_);
            kernels::rope_apply_pos(d_q_, pos_cur, inv_f, M_cur, heads_local_, kHeadDim, stream_, false);
            kernels::rope_apply_pos(d_kv_win_, pos_cur, inv_f, M_cur, 1, kHeadDim, stream_, false);
            kernels::act_quant_dequant_fp8_inplace(d_kv_win_, M_cur, kHeadDim, stream_);
            t_acc(p_qkv);
        } else {
            t_start();
            if (fuse_q) {
                kernels::mxfp8_qkv_fused_decode(
                    mws_, x_att_in, lw.wq_a, static_cast<const __nv_bfloat16*>(lw.q_norm),
                    lw.wq_b, lw.wkv, static_cast<const __nv_bfloat16*>(lw.kv_norm),
                    inv_f, nullptr, pos_cur, d_qr_, d_q_, d_kv_win_, M_cur, stream_,
                    /*x_already_quantized=*/true);
            } else {
                const bool qr_nv4 = (!kernels::exact_batch_mode() && lw.wq_b.w_nvfp4 != nullptr && lw.wq_b.s_nvfp4 != nullptr &&
                                     mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                     static_cast<size_t>(M_cur) <= mws_.max_M && kQLoraRank <= mws_.max_K);
                const bool qr_swz = (!qr_nv4 && !kernels::exact_batch_mode() && lw.wq_b.w_nvfp4 == nullptr &&
                                     lw.wq_b.scales_swz != nullptr &&
                                     static_cast<size_t>(M_cur) <= mws_.max_M && kQLoraRank <= mws_.max_K);
                const bool qr_any = qr_nv4 || qr_swz;
                kernels::mxfp8_dual_linear(mws_, x_att_in, lw.wq_a, d_qr_, lw.wkv, d_kv_win_, M_cur, stream_,
                                           /*x_already_quantized=*/x_att_swz_ready);
                kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(lw.q_norm),
                                       (qr_any && !is_idx_src_layer(l)) ? nullptr : d_qr_,
                                       M_cur, kQLoraRank, kRmsNormEps, stream_,
                                       qr_nv4 ? mws_.d_x_nvfp4 : (qr_swz ? mws_.d_x_fp8 : nullptr),
                                       qr_nv4 ? mws_.d_x_nvfp4_sc : (qr_swz ? mws_.d_x_sc_swz : nullptr),
                                       qr_nv4);
                kernels::mxfp8_linear(mws_, d_qr_, lw.wq_b, d_q_, M_cur, stream_,
                                      /*x_already_quantized=*/qr_any);
                kernels::rms_norm_bf16(d_kv_win_, static_cast<const __nv_bfloat16*>(lw.kv_norm), d_kv_win_, M_cur, kHeadDim, kRmsNormEps, stream_);
                kernels::rope_apply_pos(d_q_, pos_cur, inv_f, M_cur, heads_local_, kHeadDim, stream_, false);
                kernels::rope_apply_pos(d_kv_win_, pos_cur, inv_f, M_cur, 1, kHeadDim, stream_, false);
                kernels::act_quant_dequant_fp8_inplace(d_kv_win_, M_cur, kHeadDim, stream_);
            }
            x_att_swz_ready = false;
            t_acc(p_qkv);
        }

        if ((is_kv_src_layer(l) && !did_kv_early) || is_idx_src_layer(l)) {
            t_start();
            if (is_kv_src_layer(l) && !did_kv_early) {
                attn::kv_compress_and_store(kv_pool_, aws_, slot_idx, ksrc, ratio,
                                            x_att_in, lw, d_yarn_inv_freq_,
                                            mws_.lt_handle, pos_cur, M_cur, stream_, &comm_);
            }
            if (is_idx_src_layer(l)) {
                last_idx_row_off = row_off;
                if (l == kCandidateSourceLayer) l20_cand_row_off = row_off;
                const int cand_off = (l > kCandidateSourceLayer) ? (row_off - l20_cand_row_off) : 0;
                const int c_len_cur = kv_pool_.slot(slot_idx).comp_len[ksrc];
                const bool l20_builds_cands = (l == kCandidateSourceLayer && c_len_cur > kCandidateTopKBlocks * kCandidateBlockSize);
                const bool shard_idx = (comm_.is_distributed() && kv_pool_.kv_world_size() == 1 &&
                                        M_cur >= 256 && c_len_cur > kIndexTopK);
                if (shard_idx) {
                    // Align M_il to multiple of 4 so d_cand_count AllGather is 16B-aligned (0-ULP bit-identical!)
                    const int M_il    = (M_cur / W) & ~3;
                    const int M_sh    = M_il * W;
                    const int M_rem   = M_cur - M_sh;
                    const int i_r0    = rank * M_il;
                    attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                           x_att_in + static_cast<size_t>(i_r0) * kHiddenSize,
                                           d_qr_    + static_cast<size_t>(i_r0) * kQLoraRank,
                                           lw, d_yarn_inv_freq_,
                                           pos_cur + i_r0, M_il, stream_, &comm_,
                                           /*topk_row_off=*/i_r0, /*cand_row_off=*/cand_off + i_r0);
                    comm_.allgather_bytes_gpu(
                        aws_.d_topk_comp + static_cast<size_t>(i_r0) * kIndexTopK,
                        aws_.d_topk_comp,
                        static_cast<size_t>(M_il) * kIndexTopK * sizeof(int32_t),
                        stream_);
                    if (l20_builds_cands) {
                        comm_.allgather_bytes_gpu(
                            aws_.d_cand_blocks + static_cast<size_t>(cand_off + i_r0) * kCandidateTopKBlocks,
                            aws_.d_cand_blocks + static_cast<size_t>(cand_off) * kCandidateTopKBlocks,
                            static_cast<size_t>(M_il) * kCandidateTopKBlocks * sizeof(int32_t),
                            stream_);
                        comm_.allgather_bytes_gpu(
                            aws_.d_cand_count + cand_off + i_r0,
                            aws_.d_cand_count + cand_off,
                            static_cast<size_t>(M_il) * sizeof(int32_t),
                            stream_);
                    }
                    if (M_rem > 0) {
                        attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                               x_att_in + static_cast<size_t>(M_sh) * kHiddenSize,
                                               d_qr_    + static_cast<size_t>(M_sh) * kQLoraRank,
                                               lw, d_yarn_inv_freq_,
                                               pos_cur + M_sh, M_rem, stream_, &comm_,
                                               /*topk_row_off=*/M_sh, /*cand_row_off=*/cand_off + M_sh);
                    }
                } else {
                    attn::csa2_run_indexer(kv_pool_, aws_, mws_, slot_idx, l, ksrc, ratio,
                                           x_att_in, d_qr_, lw, d_yarn_inv_freq_,
                                           pos_cur, M_cur, stream_, &comm_,
                                           /*topk_row_off=*/0, /*cand_row_off=*/cand_off);
                }
                if (kv_pool_.kv_world_size() > 1) {
                    attn::csa2_stage_dcp_topk_kv(kv_pool_, aws_, slot_idx, ksrc, ratio,
                                                 nullptr, pos_cur, M_cur, stream_, &comm_);
                }
            }
            t_acc(p_idx);
        }

        t_start();
        // Fused FlashAttention + Inverse RoPE + Block-32 FP8 QDQ + direct MXFP8 output:
        //   - Decode/Verify (M<=16): direct linear MXFP8 into mws_.d_x_fp8/d_x_sc_lin + fused SWA commit
        //   - Prefill (M>16):        direct G x [M_cur,4096] FP8 + G x [m_pad,128] 128x4 scales aliased in d_attn_out_!
        const int m_pad128 = (M_cur + 127) & ~127;
        const bool fuse_att_nv4 = (!fuse_q && !kernels::exact_batch_mode() && attn::pf_attn_nvfp4_active() && M_cur > 16 &&
                                   (heads_local_ == 16 || heads_local_ == 32 || heads_local_ == 64) &&
                                   lw.wo_a.w_nvfp4 != nullptr && lw.wo_a.s_nvfp4 != nullptr &&
                                   static_cast<size_t>(M_cur) <= mws_.max_M && 4096ULL <= mws_.max_K &&
                                   static_cast<size_t>(M_cur) * 2048ULL + static_cast<size_t>(m_pad128) * 256ULL <=
                                       static_cast<size_t>(max_prefill_chunk_) * 8192ULL);
        const bool fuse_att_q_swz = (!fuse_q && !fuse_att_nv4 && !kernels::exact_batch_mode() &&
                                     lw.wo_a.w_nvfp4 == nullptr &&
                                     lw.wo_a.scales_swz != nullptr &&
                                     static_cast<size_t>(M_cur) <= mws_.max_M && 4096ULL <= mws_.max_K &&
                                     static_cast<size_t>(M_cur) * 4096ULL + static_cast<size_t>(m_pad128) * 128ULL <=
                                         static_cast<size_t>(max_prefill_chunk_) * 8192ULL);
        uint8_t* att_fp8_dst = fuse_att_q ? mws_.d_x_fp8
                                          : ((fuse_att_nv4 || fuse_att_q_swz) ? reinterpret_cast<uint8_t*>(d_attn_out_) : nullptr);
        uint8_t* att_sc_dst  = fuse_att_q ? mws_.d_x_sc_lin
                                          : (fuse_att_nv4
                                                 ? (reinterpret_cast<uint8_t*>(d_attn_out_) +
                                                    static_cast<size_t>(o_groups_local_) * M_cur * 2048ULL)
                                                 : (fuse_att_q_swz
                                                        ? (reinterpret_cast<uint8_t*>(d_attn_out_) +
                                                           static_cast<size_t>(o_groups_local_) * M_cur * 4096ULL)
                                                        : nullptr));
        attn::csa2_sparse_flash_attn(kv_pool_, aws_, slot_idx, l, ksrc, ratio,
                                     d_q_, d_kv_win_, lw.attn_sink, d_attn_out_,
                                     pos_cur, M_cur, heads_local_, stream_, inv_f,
                                     att_fp8_dst, att_sc_dst,
                                     /*fuse_commit_swa=*/true,
                                     /*out_fp8_swz128x4=*/fuse_att_q_swz,
                                     /*topk_row_off=*/(row_off - last_idx_row_off),
                                     /*out_nvfp4_swz128x4=*/fuse_att_nv4);
        t_acc(p_att);

        t_start();
        kernels::mxfp8_grouped_woa(mws_, d_attn_out_, lw.wo_a, d_o_mid_, M_cur, o_groups_local_, stream_,
                                   /*x_already_quantized=*/(fuse_att_q || fuse_att_nv4 || fuse_att_q_swz), /*quant_out_for_next=*/fuse_q);
        kernels::mxfp8_linear(mws_, d_o_mid_, lw.wo_b, d_branch_, M_cur, stream_, /*x_already_quantized=*/fuse_q);
        t_acc(p_wo);

        bool ffn_x_swz_ready = false;
        join_mhc_aux();
        if (rs_active) {
            __nv_bfloat16* d_br_loc = d_branch_ + static_cast<size_t>(my_row0) * kHiddenSize;
            t_start();
            comm_.reduce_scatter_bf16(d_branch_, d_br_loc, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
            t_acc(p_ar);
            t_start();
            kernels::mhc_post_and_next_pre(d_h4_a_, d_br_loc, d_post_, d_comb_, d_h4_b_,
                                           d_pre_b_, lw.hc_ffn,
                                           static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                                           d_pre_a_, d_post_, d_comb_, d_emb_, M_loc, stream_,
                                           nullptr, nullptr,
                                           use_aux_pf ? stream_aux_ : nullptr,
                                           use_aux_pf ? ev_mhc_go_ : nullptr,
                                           use_aux_pf ? ev_mhc_done_ : nullptr);
            if (use_aux_pf) mhc_aux_pending = true;
            t_acc(p_mhc);

            t_start();
            int32_t* ids_loc = moe_ws_.d_topk_ids + static_cast<size_t>(my_row0) * kTopK;
            float*   wts_loc = moe_ws_.d_topk_wts + static_cast<size_t>(my_row0) * kTopK;
            kernels::moe_router_1214(
                d_emb_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                lw.gate_bias, lw.gate_bias_vl, d_mask_ptr ? (d_mask_ptr + my_row0) : nullptr,
                ids_loc, wts_loc,
                M_loc, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle);
            t_acc(p_rtr);

            t_start();
            comm_.allgather_bytes_gpu(ids_loc, moe_ws_.d_topk_ids, static_cast<size_t>(M_loc) * kTopK * sizeof(int32_t), stream_);
            comm_.allgather_bytes_gpu(wts_loc, moe_ws_.d_topk_wts, static_cast<size_t>(M_loc) * kTopK * sizeof(float), stream_);
            comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
            t_acc(p_ar);
        } else if (dec_rs_active) {
            // Wave 4G + Phase 3A: Super-block pack -> MXFP8/BF16 ReduceScatter -> 1/W mHC + Router -> Packed MXFP4/BF16 FFN AG!
            const int n_sb = M_cur / 128;
            const int M_cur_loc = M_cur / W;
            const bool dec_use_rs_fp8 = weights_.is_uma &&
                                        (comm_.is_roce_tp4() || (W == 2 && comm_.ring_active())) &&
                                        ((static_cast<size_t>(M_cur_loc) * kHiddenSize) & 2047ULL) == 0ULL &&
                                        (std::getenv("DS41J_PF_RS_FP8") == nullptr || std::atoi(std::getenv("DS41J_PF_RS_FP8")) != 0);
            t_start();
            sb_pack_u4(d_branch_, d_x_norm_, n_sb, static_cast<int>((kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
            if (dec_use_rs_fp8) {
                comm_.reduce_scatter_bf16_fp8(d_x_norm_, d_branch_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
            } else {
                comm_.reduce_scatter_bf16(d_x_norm_, d_branch_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
            }
            t_acc(p_ar);
            t_start();
            kernels::mhc_post_and_next_pre(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                                           d_pre_b_, lw.hc_ffn,
                                           static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                                           d_pre_a_, d_post_, d_comb_, d_emb_, M_cur_loc, stream_,
                                           nullptr, nullptr,
                                           use_aux_pf ? stream_aux_ : nullptr,
                                           use_aux_pf ? ev_mhc_go_ : nullptr,
                                           use_aux_pf ? ev_mhc_done_ : nullptr);
            if (use_aux_pf) mhc_aux_pending = true;
            t_acc(p_mhc);

            t_start();
            kernels::moe_router_1214(
                d_emb_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                lw.gate_bias, lw.gate_bias_vl, nullptr,
                moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                M_cur_loc, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle);
            t_acc(p_rtr);

            t_start();
            // Phase 3A: When MXFP4 prefill + NVFP4 shared weights on RoCE TP=4, fuse [x_fp4, x_sc, ids, wts]
            // (2768 B/row vs 10288 B/row = 3.7x less wire bytes & 1 ring round-trip instead of 2!)
            constexpr size_t kDecPackFfnRowB = (kHiddenSize >> 1) + (kHiddenSize >> 5) + 2ULL * kTopK * 4ULL;
            const bool dec_pack_fp4_ag = (lw.exp_gate.scheme == ExpertScheme::Mxfp4 &&
                                          kernels::pf_mxfp4_k64_active() &&
                                          lw.shared_w1.w_nvfp4 != nullptr && lw.shared_w1.s_nvfp4 != nullptr &&
                                          comm_.is_roce_tp4() &&
                                          static_cast<size_t>(M_cur) <= mws_.max_M && kHiddenSize <= mws_.max_K);
            if (dec_pack_fp4_ag) {
                uint8_t* pack_src = reinterpret_cast<uint8_t*>(d_h4_a_);
                uint8_t* pack_dst = pack_src + ((static_cast<size_t>(M_cur_loc) * kDecPackFfnRowB + 255ULL) & ~255ULL);
                kernels::mxfp4_quant_linear_raw(d_emb_, moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc, M_cur_loc, kHiddenSize, stream_);
                k_pack_ffn_ag_fp4<<<M_cur_loc, 256, 0, stream_>>>(
                    moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc, moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                    pack_src, M_cur_loc);
                comm_.allgather_bytes_gpu(pack_src, pack_dst, static_cast<size_t>(M_cur_loc) * kDecPackFfnRowB, stream_);
                k_unpack_ffn_ag_fp4<<<M_cur, 256, 0, stream_>>>(
                    pack_dst, moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc,
                    moe_ws_.d_topk_ids, moe_ws_.d_topk_wts, M_cur);
                kernels::mxfp4_to_nvfp4_128x4_gpu(
                    moe_ws_.d_pf_x_fp8, moe_ws_.d_mxfp4_x_sc, nullptr, mws_.d_x_nvfp4_sc,
                    M_cur, kHiddenSize, 0.0f, stream_);
                ffn_x_swz_ready = true;
            } else {
                // Wave 4G-v2: Pack tiny [ids, wts] (48 B/row) into 1 AG, keep d_emb_->d_x_norm_ zero-copy AG!
                uint4* rtr_src = reinterpret_cast<uint4*>(d_h4_a_);
                uint4* rtr_dst = rtr_src + static_cast<size_t>(M_cur_loc) * 3ULL;
                const size_t rtr_loc = static_cast<size_t>(M_cur_loc) * 3ULL;
                k_pack_dec_rtr_ag_u4<<<static_cast<int>((rtr_loc + 255ULL) / 256ULL), 256, 0, stream_>>>(
                    reinterpret_cast<const uint2*>(moe_ws_.d_topk_ids),
                    reinterpret_cast<const uint2*>(moe_ws_.d_topk_wts), rtr_src, M_cur_loc);
                comm_.allgather_bytes_gpu(rtr_src, rtr_dst, rtr_loc * 16ULL, stream_);
                const size_t rtr_all = static_cast<size_t>(M_cur) * 3ULL;
                k_unpack_dec_rtr_ag_u4<<<static_cast<int>((rtr_all + 255ULL) / 256ULL), 256, 0, stream_>>>(
                    rtr_dst, reinterpret_cast<uint2*>(moe_ws_.d_topk_ids),
                    reinterpret_cast<uint2*>(moe_ws_.d_topk_wts), M_cur);
                comm_.allgather_bf16(d_emb_, d_x_norm_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
            }
            t_acc(p_ar);
        } else {
            if (kernels::exact_batch_mode() && comm_.is_pcie_p2p() && M_cur <= 16) {
                t_start();
                float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_cur);
                comm_.allreduce_bf16_mhc_post_collapse(
                    d_branch_, h4_att_in, post_att_in, comb_att_in, d_h4_b_,
                    pre_b_att_in, static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                    d_x_norm_, d_rsq,
                    fuse_q ? mws_.d_x_fp8 : nullptr,
                    fuse_q ? mws_.d_x_sc_lin : nullptr, M_cur, stream_);
                t_acc(p_ar);
                t_start();
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_b_, lw.hc_ffn, d_pre_a_, d_post_, d_comb_, M_cur, stream_,
                    use_aux_pf ? stream_aux_ : nullptr,
                    use_aux_pf ? ev_mhc_go_ : nullptr,
                    use_aux_pf ? ev_mhc_done_ : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                t_acc(p_mhc);
            } else {
                if (comm_.is_distributed()) {
                    t_start();
                    comm_.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M_cur) * kHiddenSize, stream_);
                    t_acc(p_ar);
                }
                t_start();
                const bool ffn_x_nv4 = (!fuse_q && !kernels::exact_batch_mode() && lw.shared_w1.w_nvfp4 != nullptr && lw.shared_w1.s_nvfp4 != nullptr &&
                                        mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                        static_cast<size_t>(M_cur) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool ffn_x_fp8 = (!ffn_x_nv4 && !fuse_q && !kernels::exact_batch_mode() && lw.shared_w1.w_nvfp4 == nullptr &&
                                        lw.shared_w1.scales_swz != nullptr &&
                                        static_cast<size_t>(M_cur) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                ffn_x_swz_ready = ffn_x_nv4 || ffn_x_fp8;
                kernels::mhc_post_and_next_pre(h4_att_in, d_branch_, post_att_in, comb_att_in, d_h4_b_,
                                               pre_b_att_in, lw.hc_ffn,
                                               static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                                               d_pre_a_, d_post_, d_comb_, d_x_norm_, M_cur, stream_,
                                               fuse_q ? mws_.d_x_fp8 : (ffn_x_nv4 ? mws_.d_x_nvfp4 : (ffn_x_fp8 ? mws_.d_x_fp8 : nullptr)),
                                               fuse_q ? mws_.d_x_sc_lin : (ffn_x_nv4 ? mws_.d_x_nvfp4_sc : (ffn_x_fp8 ? mws_.d_x_sc_swz : nullptr)),
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, ffn_x_fp8, ffn_x_nv4, /*keep_bf16_out=*/true);
                if (use_aux_pf) mhc_aux_pending = true;
                t_acc(p_mhc);
            }

            t_start();
            kernels::moe_router_1214(
                d_x_norm_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                lw.gate_bias, lw.gate_bias_vl, d_mask_cur,
                moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                M_cur, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle);
            t_acc(p_rtr);
        }

        bool dec_x_fp4_prequant = false;
        if (dec_rs_active && ffn_x_swz_ready && lw.exp_gate.scheme == ExpertScheme::Mxfp4 &&
            kernels::pf_mxfp4_k64_active() && lw.shared_w1.w_nvfp4 != nullptr && comm_.is_roce_tp4()) {
            dec_x_fp4_prequant = true;
        }
        t_start();
        const bool sh_out_swz = (!fuse_q && !kernels::exact_batch_mode() && lw.shared_w2.scales_swz != nullptr &&
                                 static_cast<size_t>(M_cur) <= mws_.max_M && static_cast<size_t>(lw.shared_w1.N) <= mws_.max_K);
        kernels::mxfp8_dual_swiglu(mws_, d_x_norm_, lw.shared_w1, lw.shared_w3,
                                   moe_ws_.d_sh_g, moe_ws_.d_sh_u, M_cur, kSwiGluLimit, stream_,
                                   /*x_already_quantized=*/(fuse_q || ffn_x_swz_ready),
                                   /*quant_out_for_next=*/(fuse_q || sh_out_swz),
                                   /*ext_x_fp8=*/dec_x_fp4_prequant ? moe_ws_.d_pf_x_fp8 : nullptr);
        kernels::mxfp8_linear(mws_, moe_ws_.d_sh_g, lw.shared_w2, d_branch_, M_cur, stream_,
                              /*x_already_quantized=*/(fuse_q || sh_out_swz));
        t_acc(p_shr);

        t_start();
        {
            // Short prompts: the expert kernels of the writing path, about twice as fast for a few rows.
            kernels::ExactBatchGuard few_rows(kernels::exact_batch_mode() || slots_[slot_idx].short_read);
            kernels::janght_moe_routed_forward(
                moe_ws_, d_x_norm_, moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                d_branch_, M_cur, kTopK, kSwiGluLimit, /*add_to_y=*/true, stream_,
                /*wait_before_combine=*/nullptr, /*half0_done_ev=*/nullptr,
                /*row_cap=*/nullptr, /*x_mxfp4_prequant=*/dec_x_fp4_prequant);
        }
        t_acc(p_moe);

        join_mhc_aux();

        if (rs_active) {
            __nv_bfloat16* d_br_loc = d_branch_ + static_cast<size_t>(my_row0) * kHiddenSize;
            t_start();
            comm_.reduce_scatter_bf16(d_branch_, d_br_loc, static_cast<size_t>(M_loc) * kHiddenSize, stream_);
            t_acc(p_ar);
            t_start();
            if (can_fuse_ffn_next(l)) {
                const int nl = l + 1;
                const auto& nlw = weights_.layers[nl];
                const bool need_nx = (is_kv_src_layer(nl) || is_idx_src_layer(nl) || nl == kNumEncoderLayers);
                const bool nxt_nv4 = (!kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 != nullptr && nlw.wq_a.s_nvfp4 != nullptr &&
                                      mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                      static_cast<size_t>(M_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_swz = (!nxt_nv4 && !kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 == nullptr &&
                                      nlw.wq_a.scales_swz != nullptr &&
                                      static_cast<size_t>(M_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_any = nxt_nv4 || nxt_swz;
                kernels::mhc_post_and_next_pre(d_h4_b_, d_br_loc, d_post_, d_comb_, d_h4_a_,
                                               d_pre_a_, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_,
                                               d_emb_, M_loc, stream_,
                                               nxt_nv4 ? mws_.d_x_nvfp4 : (nxt_swz ? mws_.d_x_fp8 : nullptr),
                                               nxt_nv4 ? mws_.d_x_nvfp4_sc : (nxt_swz ? mws_.d_x_sc_swz : nullptr),
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, nxt_swz, nxt_nv4, need_nx);
                if (use_aux_pf) mhc_aux_pending = true;
                x_att_swz_ready = nxt_any;
            } else {
                kernels::mhc_post_combine(d_h4_b_, d_br_loc, d_post_, d_comb_, d_h4_a_, M_loc, stream_);
                x_att_swz_ready = false;
            }
            t_acc(p_mhc);
            continue;
        }

        if (dec_rs_active) {
            // Wave 4G + Phase 3A: Zero-permute Post-FFN MXFP8/BF16 ReduceScatter + Super-Block Compaction + Clean Exit at L36!
            const int M_cur_loc = M_cur / W;
            const bool dec_use_rs_fp8 = weights_.is_uma &&
                                        (comm_.is_roce_tp4() || (W == 2 && comm_.ring_active())) &&
                                        ((static_cast<size_t>(M_cur_loc) * kHiddenSize) & 2047ULL) == 0ULL &&
                                        (std::getenv("DS41J_PF_RS_FP8") == nullptr || std::atoi(std::getenv("DS41J_PF_RS_FP8")) != 0);
            t_start();
            if (dec_use_rs_fp8) {
                comm_.reduce_scatter_bf16_fp8(d_branch_, d_x_norm_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
            } else {
                comm_.reduce_scatter_bf16(d_branch_, d_x_norm_, static_cast<size_t>(M_cur_loc) * kHiddenSize, stream_);
            }
            t_acc(p_ar);

            const int req_off = dec_layer_row_off(l + 1);
            if (req_off >= M) break;
            const int d_sb          = (req_off > row_off) ? ((req_off - row_off) / 128) : 0;
            const int ffn_delta     = d_sb * 128;
            const int ffn_delta_loc = d_sb * dec_rs_b_loc;
            const int M_next        = M_cur - ffn_delta;
            const int M_next_loc    = M_cur_loc - ffn_delta_loc;
            const bool exit_dec_rs  = (l == 36 || M_next < 512);

            const __nv_bfloat16* h4_ffn_loc = d_h4_b_   + static_cast<size_t>(ffn_delta_loc) * kHcMult * kHiddenSize;
            const __nv_bfloat16* br_ffn_loc = d_x_norm_ + static_cast<size_t>(ffn_delta_loc) * kHiddenSize;
            const float*         pa_ffn_loc = d_pre_a_  + static_cast<size_t>(ffn_delta_loc) * kHcMult;
            const float*         po_ffn_loc = d_post_   + static_cast<size_t>(ffn_delta_loc) * kHcMult;
            const float*         cb_ffn_loc = d_comb_   + static_cast<size_t>(ffn_delta_loc) * kHcMult * kHcMult;
            // Disjoint race guard when compacting d_post_ / d_comb_ in-place into [0..M_next_loc)
            if (ffn_delta_loc > 0) {
                float* po_scr = reinterpret_cast<float*>(d_branch_);
                float* cb_scr = po_scr + static_cast<size_t>(M_next_loc) * kHcMult;
                CUDA_CHECK(cudaMemcpyAsync(po_scr, po_ffn_loc,
                                           static_cast<size_t>(M_next_loc) * kHcMult * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(cb_scr, cb_ffn_loc,
                                           static_cast<size_t>(M_next_loc) * kHcMult * kHcMult * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
                po_ffn_loc = po_scr;
                cb_ffn_loc = cb_scr;
            }

            const int nl = l + 1;
            const auto& nlw = weights_.layers[nl];
            t_start();
            if (!exit_dec_rs) {
                const bool need_nx = is_idx_src_layer(nl);
                const bool nxt_nv4 = (!kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 != nullptr && nlw.wq_a.s_nvfp4 != nullptr &&
                                      mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                      static_cast<size_t>(M_next_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_swz = (!nxt_nv4 && !kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 == nullptr &&
                                      nlw.wq_a.scales_swz != nullptr &&
                                      static_cast<size_t>(M_next_loc) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_any = nxt_nv4 || nxt_swz;
                kernels::mhc_post_and_next_pre(h4_ffn_loc, br_ffn_loc, po_ffn_loc, cb_ffn_loc, d_h4_a_,
                                               pa_ffn_loc, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_,
                                               d_emb_, M_next_loc, stream_,
                                               nxt_nv4 ? mws_.d_x_nvfp4 : (nxt_swz ? mws_.d_x_fp8 : nullptr),
                                               nxt_nv4 ? mws_.d_x_nvfp4_sc : (nxt_swz ? mws_.d_x_sc_swz : nullptr),
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, nxt_swz, nxt_nv4, need_nx);
                if (use_aux_pf) mhc_aux_pending = true;
                x_att_swz_ready = nxt_any;
                t_acc(p_mhc);
            } else {
                kernels::mhc_post_and_next_pre(h4_ffn_loc, br_ffn_loc, po_ffn_loc, cb_ffn_loc, d_h4_a_,
                                               pa_ffn_loc, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_,
                                               d_emb_, M_next_loc, stream_,
                                               nullptr, nullptr,
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr);
                if (use_aux_pf) mhc_aux_pending = true;
                join_mhc_aux();
                t_acc(p_mhc);

                t_start();
                const int n_sb_next = M_next / 128;
                comm_.allgather_bf16(d_h4_a_, d_h4_b_, static_cast<size_t>(M_next_loc) * kHcMult * kHiddenSize, stream_);
                sb_unpack_u4(d_h4_b_, d_h4_a_, n_sb_next, static_cast<int>((kHcMult * kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
                comm_.allgather_bf16(d_emb_, d_branch_, static_cast<size_t>(M_next_loc) * kHiddenSize, stream_);
                sb_unpack_u4(d_branch_, d_x_norm_, n_sb_next, static_cast<int>((kHiddenSize * sizeof(__nv_bfloat16)) >> 4));
                uint4* sc_src = reinterpret_cast<uint4*>(d_branch_);
                uint4* sc_dst = sc_src + static_cast<size_t>(M_next_loc) * 6ULL;
                const size_t sc_loc = static_cast<size_t>(M_next_loc) * 6ULL;
                k_pack_dec_scalars_u4<<<static_cast<int>((sc_loc + 255ULL) / 256ULL), 256, 0, stream_>>>(
                    reinterpret_cast<const uint4*>(d_pre_b_),
                    reinterpret_cast<const uint4*>(d_post_),
                    reinterpret_cast<const uint4*>(d_comb_), sc_src, M_next_loc);
                comm_.allgather_bytes_gpu(sc_src, sc_dst, sc_loc * 16ULL, stream_);
                const size_t sc_all = static_cast<size_t>(M_next) * 6ULL;
                k_sb_unpack_dec_scalars_u4<<<static_cast<int>((sc_all + 255ULL) / 256ULL), 256, 0, stream_>>>(
                    sc_dst, reinterpret_cast<uint4*>(d_pre_b_),
                    reinterpret_cast<uint4*>(d_post_), reinterpret_cast<uint4*>(d_comb_),
                    n_sb_next, dec_rs_b_loc, W);
                t_acc(p_ar);
                dec_rs_active = false;
                x_att_swz_ready = false;
            }
            if (ffn_delta > 0) {
                row_off += ffn_delta;
                M_cur    = M_next;
                pos_cur  = start_pos + row_off;
            }
            continue;
        }

        // Advance Exact 0-ULP Decoder Pyramid slice for Layer l+1 (compact [delta..M_cur) -> [0..M_next)!)
        int ffn_delta = 0;
        int M_next    = M_cur;
        if (enable_dec_pyramid && l >= kNumEncoderLayers && l + 1 < kNumLayers) {
            const int next_off = dec_layer_row_off(l + 1);
            if (next_off >= M) break; // Remaining layers outside causal cone for this chunk!
            if (next_off > row_off) {
                ffn_delta = next_off - row_off;
                M_next    = M_cur - ffn_delta;
            }
        }
        const __nv_bfloat16* h4_ffn_in = d_h4_b_  + static_cast<size_t>(ffn_delta) * kHcMult * kHiddenSize;
        __nv_bfloat16*       br_ffn_in = d_branch_ + static_cast<size_t>(ffn_delta) * kHiddenSize;
        const float*         po_ffn_in = d_post_  + static_cast<size_t>(ffn_delta) * kHcMult;
        const float*         cb_ffn_in = d_comb_  + static_cast<size_t>(ffn_delta) * kHcMult * kHcMult;
        const float*         pa_ffn_in = d_pre_a_ + static_cast<size_t>(ffn_delta) * kHcMult;

        if (kernels::exact_batch_mode() && can_fuse_ffn_next(l) && comm_.is_pcie_p2p() && M_next <= 16) {
            const auto& nlw = weights_.layers[l + 1];
            t_start();
            float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M_next);
            comm_.allreduce_bf16_mhc_post_collapse(
                br_ffn_in, h4_ffn_in, po_ffn_in, cb_ffn_in, d_h4_a_,
                pa_ffn_in, static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                d_x_norm_, d_rsq,
                fuse_q ? mws_.d_x_fp8 : nullptr,
                fuse_q ? mws_.d_x_sc_lin : nullptr, M_next, stream_);
            t_acc(p_ar);
            t_start();
            kernels::mhc_launch_fn_and_sinkhorn(
                d_h4_a_, nlw.hc_attn, d_pre_b_, d_post_, d_comb_, M_next, stream_,
                use_aux_pf ? stream_aux_ : nullptr,
                use_aux_pf ? ev_mhc_go_ : nullptr,
                use_aux_pf ? ev_mhc_done_ : nullptr);
            if (use_aux_pf) mhc_aux_pending = true;
            t_acc(p_mhc);
        } else {
            if (comm_.is_distributed()) {
                t_start();
                comm_.allreduce_bf16_inplace(br_ffn_in, static_cast<size_t>(M_next) * kHiddenSize, stream_);
                t_acc(p_ar);
            }
            t_start();
            if (can_fuse_ffn_next(l)) {
                const int nl = l + 1;
                const auto& nlw = weights_.layers[nl];
                const bool need_nx = (is_kv_src_layer(nl) || is_idx_src_layer(nl) || nl == kNumEncoderLayers);
                const bool nxt_nv4 = (!fuse_q && !kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 != nullptr && nlw.wq_a.s_nvfp4 != nullptr &&
                                      mws_.d_x_nvfp4 != nullptr && mws_.d_x_nvfp4_sc != nullptr &&
                                      static_cast<size_t>(M_next) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_swz = (!nxt_nv4 && !fuse_q && !kernels::exact_batch_mode() && nlw.wq_a.w_nvfp4 == nullptr &&
                                      nlw.wq_a.scales_swz != nullptr &&
                                      static_cast<size_t>(M_next) <= mws_.max_M && kHiddenSize <= mws_.max_K);
                const bool nxt_any = nxt_nv4 || nxt_swz;
                kernels::mhc_post_and_next_pre(h4_ffn_in, br_ffn_in, po_ffn_in, cb_ffn_in, d_h4_a_,
                                               pa_ffn_in, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_,
                                               d_x_norm_, M_next, stream_,
                                               fuse_q ? mws_.d_x_fp8 : (nxt_nv4 ? mws_.d_x_nvfp4 : (nxt_swz ? mws_.d_x_fp8 : nullptr)),
                                               fuse_q ? mws_.d_x_sc_lin : (nxt_nv4 ? mws_.d_x_nvfp4_sc : (nxt_swz ? mws_.d_x_sc_swz : nullptr)),
                                               use_aux_pf ? stream_aux_ : nullptr,
                                               use_aux_pf ? ev_mhc_go_ : nullptr,
                                               use_aux_pf ? ev_mhc_done_ : nullptr,
                                               nullptr, nullptr, nullptr, nxt_swz, nxt_nv4, need_nx);
                if (use_aux_pf) mhc_aux_pending = true;
                x_att_swz_ready = nxt_any;
            } else {
                kernels::mhc_post_combine(h4_ffn_in, br_ffn_in, po_ffn_in, cb_ffn_in, d_h4_a_, M_next, stream_);
                x_att_swz_ready = false;
            }
            t_acc(p_mhc);
        }
        if (ffn_delta > 0) {
            row_off += ffn_delta;
            M_cur    = M_next;
            pos_cur  = start_pos + row_off;
        }
    }
    join_mhc_aux();
    if (engram_mode_ > 0 && weights_.layers[1].engram_wkv.valid() && weights_.layers[14].engram_wkv.valid() &&
        next_tokens != nullptr && next_M > 0) {
        next_l1_hint_ready_ = true;
        next_l1_hint_slot_  = slot_idx;
        next_l1_hint_pos_   = next_start_pos;
        next_l1_hint_len_   = next_M;
    }

    // 3. Advance committed seq_len & compute logits if requested
    kv_pool_.slot(slot_idx).seq_len = start_pos + M;

    if (logits_mode != LogitsMode::None) {
        t_start();
        if (logits_mode == LogitsMode::LastOnly) {
            kernels::mhc_collapse_norm(d_h4_a_ + static_cast<size_t>(M_cur - 1) * kHcMult * kHiddenSize,
                                       d_pre_a_ + static_cast<size_t>(M_cur - 1) * kHcMult,
                                       static_cast<const __nv_bfloat16*>(weights_.final_norm),
                                       d_x_norm_, 1, stream_);
            kernels::affine_lm_head(weights_.head, d_x_norm_, d_logits_, 1, stream_);
        } else {
            kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_,
                                       static_cast<const __nv_bfloat16*>(weights_.final_norm),
                                       d_x_norm_, M_cur, stream_);
            int rows = std::min(M_cur, max_logits_rows_);
            kernels::affine_lm_head(weights_.head, d_x_norm_, d_logits_, rows, stream_);
        }
        t_acc(p_lmh);
    }

    if (prof_on) {
        if (use_ce_overlap) {
            cudaEventRecord(ev_ce1, stream_);
            cudaEventSynchronize(ev_ce1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_ce0, ev_ce1);
            double enc_sum = 0.0;
            for (int i = 0; i < kNumEncoderLayers; ++i) enc_sum += ce_l_ms[i];
            double dec_sum = p_mhc + p_qkv + p_idx + p_att + p_wo + p_rtr + p_shr + p_moe + p_ar + p_lmh;
            std::fprintf(stderr,
                "[PROF-CE r=%d pos=%d M=%d] tot=%.1fms (%.0f tok/s) | emb=%.1f enc=%.1f (L0=%.1f L1=%.1f[engW=%.1f,engG=%.1f] L2=%.1f L3=%.1f L8=%.1f L14=%.1f[engW=%.1f,engG=%.1f] L19=%.1f) | l20_kv=%.1f l20_h4ag=%.1f | dec20_39=%.1f (mhc=%.1f qkv=%.1f idx=%.1f att=%.1f wo=%.1f rtr=%.1f shr=%.1f moe=%.1f ar=%.1f lmh=%.1f)\n",
                weights_.rank, start_pos, M, ms, (ms > 0.0f) ? (1000.0 * M / ms) : 0.0,
                ce_emb_ms, enc_sum,
                ce_l_ms[0], ce_l_ms[1], ce_eng_wait_ms[0], ce_eng_gpu_ms[0],
                ce_l_ms[2], ce_l_ms[3], ce_l_ms[8], ce_l_ms[14], ce_eng_wait_ms[1], ce_eng_gpu_ms[1], ce_l_ms[19],
                ce_l20_kv_ms, ce_l20_h4ag_ms,
                dec_sum, p_mhc, p_qkv, p_idx, p_att, p_wo, p_rtr, p_shr, p_moe, p_ar, p_lmh);
            cudaEventDestroy(ev_ce0);
            cudaEventDestroy(ev_ce1);
            cudaEventDestroy(ev_ce_s);
        } else {
            double p_tot = p_emb + p_eng + p_mhc + p_qkv + p_idx + p_att + p_wo + p_rtr + p_shr + p_moe + p_ar + p_lmh;
            std::fprintf(stderr,
                "[PROF r=%d pos=%d M=%d] tot=%.1fms | emb=%.1f eng=%.1f mhc=%.1f qkv=%.1f idx=%.1f att=%.1f wo=%.1f rtr=%.1f shr=%.1f moe=%.1f ar=%.1f lmh=%.1f\n",
                weights_.rank, start_pos, M, p_tot,
                p_emb, p_eng, p_mhc, p_qkv, p_idx, p_att, p_wo, p_rtr, p_shr, p_moe, p_ar, p_lmh);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
}

// ============================================================================
// 11-Segment Multi-GPU CUDA-Graph-Accelerated Forward Pass (`forward_batch_meta`)
// Powers:
//   - Single-slot AR decode (`M=1`)
//   - Adaptive DSpark + Skeleton SAM speculative verify (`M=2..16`)
//   - Continuous Batching (`B=2..16`) & Batched Speculative Decoding (`B=2..4`)
//   - Exact 1-token Prefix-Cache hit prefill (`chunk=1`, zero VL)
// ============================================================================
void Engine::forward_batch_meta(
    const BatchSegment* segs,
    int n_segs,
    int M,
    const int32_t* h_tokens,
    bool engram_l1_prefetched,
    bool capture_taps_req,
    bool greedy_exact_head
) {
    static const bool prof_on = (std::getenv("DS41J_PROFILE") != nullptr && std::atoi(std::getenv("DS41J_PROFILE")) != 0);
    static const bool prof_meta = (std::getenv("DS41J_PROFILE_META") != nullptr && std::atoi(std::getenv("DS41J_PROFILE_META")) != 0);
    const bool capture_taps = capture_taps_req && dspark_.available();
    if (prof_on && !prof_meta && n_segs == 1) {
        if (engram_l1_prefetched && ((engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0))) {
            engram_.wait_prefetch(0);
        }
        forward_chunk(segs[0].slot_idx, h_tokens, segs[0].prev3, segs[0].start_pos, M,
                      nullptr, capture_taps, LogitsMode::AllRows);
        if (capture_taps) {
            for (int j = 0; j < M; ++j) h_row_meta_->pos[j] = segs[0].start_pos + j;
            CUDA_CHECK(cudaMemcpyAsync(d_row_meta_->pos, h_row_meta_->pos, static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            dspark_.precompute_seed_from_taps(M, d_taps_, d_row_meta_->pos, mws_, stream_);
        }
        return;
    }

    // Exact 0-ULP batch mode: guarantees B=1 == B=2..16 bit-exact parity across M = 1..kMaxVerifyRows!
    kernels::ExactBatchGuard exact_guard(true);

    // 0. Ensure KV pool capacity for every segment & populate pinned BatchRowMeta + tokens
    h_row_meta_->num_forks = 0;
    for (int f = 0; f < attn::kMaxYTreeForks; ++f) {
        h_row_meta_->fork_p0[f]      = 0;
        h_row_meta_->fork_src_row[f] = 0;
        h_row_meta_->fork_slot[f]    = -1;
        h_row_meta_->fork_plen[f]    = 0;
    }
    // DS41J_TRIM_OFF=0.30: replies written with thinking off leave out their lightest experts, up to 30% of a row's weight. Default 0.
    // DS41J_TRIM_ON: the same for replies with thinking on. Default 0.
    static const auto trim_env = [](const char* n) { const char* e = std::getenv(n); return e ? std::min(0.6f, std::max(0.0f, static_cast<float>(std::atof(e)))) : 0.0f; };
    static const float trim_off = trim_env("DS41J_TRIM_OFF"), trim_on = trim_env("DS41J_TRIM_ON");
    const float* row_cap = (trim_off > 0.0f || trim_on > 0.0f) ? d_row_meta_->trim_cap : nullptr;
    for (int si = 0; si < n_segs; ++si) {
        const auto& sg = segs[si];
        const int p_idx = (sg.fork_prefix_len > 0 && sg.fork_parent_seg >= 0 && sg.fork_parent_seg < si) ? sg.fork_parent_seg : 0;
        const auto& own = slots_[sg.fork_prefix_len > 0 ? segs[p_idx].slot_idx : sg.slot_idx];
        const float cap = own.think_off ? trim_off : trim_on;
        if (!ensure_kv_capacity(sg.slot_idx, sg.start_pos + sg.row_len)) {
            die("KvPool exhausted on slot %d at seq_len=%d", sg.slot_idx, sg.start_pos + sg.row_len);
        }
        if (si >= 1 && sg.fork_prefix_len > 0 && h_row_meta_->num_forks < attn::kMaxYTreeForks) {
            const int nf = h_row_meta_->num_forks++;
            h_row_meta_->fork_p0[nf]      = segs[p_idx].start_pos;
            h_row_meta_->fork_src_row[nf] = segs[p_idx].row_off;
            h_row_meta_->fork_slot[nf]    = sg.slot_idx;
            h_row_meta_->fork_plen[nf]    = sg.fork_prefix_len;
        }
        for (int j = 0; j < sg.row_len; ++j) {
            const int m = sg.row_off + j;
            h_row_meta_->slot_id[m]    = sg.slot_idx;
            h_row_meta_->pos[m]        = sg.start_pos + j;
            h_row_meta_->win_base_m[m] = sg.row_off;
            h_row_meta_->win_len[m]    = sg.row_len;
            h_row_meta_->trim_cap[m]   = (sg.start_pos + j >= own.prompt_len) ? cap : 0.0f;  // a prompt is always read with all its experts: others may reuse it
        }
    }
    std::memcpy(h_tokens_pin_, h_tokens, static_cast<size_t>(M) * sizeof(int32_t));

    // Start async NVMe Engram L1 prefetch per segment BEFORE launching Seg 0 (if not already started at draft time!)
    const bool fetch_engram_here = (engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0);
    if (fetch_engram_here && !engram_l1_prefetched) {
        if (next_l1_prefetched_) {
            engram_.wait_prefetch(0);
            next_l1_prefetched_ = false;
        }
        if (engram_h2d_pending_[0]) {
            CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[0]));
            engram_h2d_pending_[0] = false;
        }
        for (int si = 0; si < n_segs; ++si) {
            const auto& sg = segs[si];
            engram_.hash_span(sg.prev3, h_tokens + sg.row_off, sg.row_len,
                              h_rows_l1_.data()  + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok,
                              h_rows_l14_.data() + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok);
        }
        engram_.begin_prefetch_packed_fp8(0, h_rows_l1_.data(), M, h_engram_l1_);
    }

    // Upload tokens & BatchRowMeta (256B!) to fixed GPU addresses BEFORE Seg 0
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_, h_tokens_pin_, static_cast<size_t>(M) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_row_meta_, h_row_meta_, sizeof(attn::BatchRowMeta),
                               cudaMemcpyHostToDevice, stream_));

    const bool use_graphs = !disable_graphs_ && !prof_on && !prof_meta &&
                            (!comm_.is_distributed() || comm_.is_pcie_p2p() || comm_.ring_active());
    const bool use_roce_graphs = !disable_graphs_ && !prof_on && !prof_meta &&
                                 comm_.is_distributed() && !comm_.is_pcie_p2p() && !comm_.ring_active() && M <= kMaxVerifyRows;
    const bool use_cert_head = greedy_exact_head && weights_.is_uma && M <= kMaxVerifyRows &&
                               ((weights_.head.w_i8 != nullptr && weights_.head.row_err_l2_i8 != nullptr) ||
                                (weights_.head.w_i4 != nullptr && weights_.head.row_err_l2 != nullptr));
    const int plan_idx = (capture_taps ? 1 : 0) | (use_cert_head ? 2 : 0);
    GraphPlan& plan = graph_plans_[plan_idx][M];
    RoceGraphPlan& rplan = roce_plans_[plan_idx][M];
    const int cap_thresh = (weights_.is_uma ? (M <= kMaxVerifyRows) : (M <= 16 || (M <= kMaxVerifyRows && (M & 3) == 0))) ? 1 : 3;
    const bool capture_now = use_graphs && (plan.hits >= cap_thresh) && !plan.captured;
    const bool capture_roce = use_roce_graphs && (rplan.hits >= 1) && !rplan.captured;
    if (capture_now || capture_roce) captured_graph_in_step_ = true;
    static const bool aux_overlap_env = []() {
        const char* e = std::getenv("DS41J_AUX_OVERLAP");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    const bool use_aux_overlap = aux_overlap_env && !prof_meta &&
                                 (stream_aux_ != nullptr && ev_mhc_go_ != nullptr &&
                                  ev_mhc_done_ != nullptr && ev_shr_done_ != nullptr);
    bool mhc_aux_pending = false;

    cudaEvent_t pm_e0 = nullptr, pm_e1 = nullptr;
    double pm_qkv = 0, pm_att = 0, pm_wo = 0, pm_ar1 = 0, pm_rtr = 0, pm_shr = 0, pm_moe = 0, pm_ar2 = 0, pm_mhc = 0, pm_lmh = 0;
    if (prof_meta) {
        CUDA_CHECK(cudaEventCreate(&pm_e0));
        CUDA_CHECK(cudaEventCreate(&pm_e1));
    }
    auto pm0 = [&]() { if (prof_meta) CUDA_CHECK(cudaEventRecord(pm_e0, stream_)); };
    auto pm1 = [&](double& acc) {
        if (prof_meta) {
            CUDA_CHECK(cudaEventRecord(pm_e1, stream_));
            CUDA_CHECK(cudaEventSynchronize(pm_e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, pm_e0, pm_e1));
            acc += ms;
        }
    };

    auto join_mhc_aux = [&]() {
        if (mhc_aux_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_mhc_done_, 0));
            mhc_aux_pending = false;
        }
    };

    auto roce_run = [&](cudaGraphExec_t& exec, auto&& emit_body) {
        mhc_aux_pending = false;
        auto run_and_join = [&]() {
            emit_body();
            join_mhc_aux();
            pf::join(stream_);
            pf::join_work(stream_);
        };
        if (!use_roce_graphs) {
            run_and_join();
            return;
        }
        if (rplan.captured && exec != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        } else if (capture_roce) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            run_and_join();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        } else {
            run_and_join();
        }
    };

    auto run_seg = [&](int si, auto&& emit_body) {
        mhc_aux_pending = false;
        auto run_and_join = [&]() {
            emit_body();
            join_mhc_aux();
            pf::join(stream_);
            pf::join_work(stream_);
        };
        if (!use_graphs) {
            run_and_join();
            return;
        }
        if (plan.captured) {
            if (plan.ring_ops[si] > 0) comm_.ring_note_submitted(plan.ring_ops[si]);
            CUDA_CHECK(cudaGraphLaunch(plan.execs[si], stream_));
        } else if (capture_now) {
            comm_.reset_capture_ring_ops();
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            run_and_join();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            plan.ring_ops[si] = comm_.take_capture_ring_ops();
            CUDA_CHECK(cudaGraphInstantiate(&plan.execs[si], g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            if (plan.ring_ops[si] > 0) comm_.ring_note_submitted(plan.ring_ops[si]);
            CUDA_CHECK(cudaGraphLaunch(plan.execs[si], stream_));
        } else {
            run_and_join();
        }
    };

    auto emit_engram_gpu = [&](int l) {
        const auto& lw = weights_.layers[l];
        if (engram_mode_ > 0 && lw.engram_wkv.valid()) {
            if (engram_mode_ == 2) {
                comm_.bcast_bf16_from_r0(d_engram_in_, static_cast<size_t>(M) * (engram::kEngramPackedTokBytes / 2ULL), stream_);
            }
            constexpr int kHalfOut = kEngramKvOutDim / 2; // 12800
            constexpr int kQtrOut  = kEngramKvOutDim / 4; // 6400
            const size_t half_elems = static_cast<size_t>(M) * kHalfOut;
            const size_t half_bytes = half_elems * sizeof(__nv_bfloat16);
            const size_t qtr_elems  = static_cast<size_t>(M) * kQtrOut;
            const size_t qtr_bytes  = qtr_elems * sizeof(__nv_bfloat16);
            static const bool tp2_engram_split = []() {
                const char* e = std::getenv("DS41J_TP2_ENGRAM_SPLIT");
                return (e == nullptr) || (std::atoi(e) != 0);
            }();
            const bool use_tp4_split = tp2_engram_split &&
                weights_.world_size == 4 && weights_.is_uma && comm_.is_roce_tp4() && comm_.ring_active() &&
                lw.engram_wkv.N == kEngramKvOutDim && M <= kMaxVerifyRows &&
                qtr_bytes <= comm_.slot_capacity();
            const bool use_tp2_split = !use_tp4_split && tp2_engram_split &&
                weights_.world_size == 2 && weights_.is_uma && comm_.ring_active() &&
                lw.engram_wkv.w_i4 != nullptr && lw.engram_wkv.N == kEngramKvOutDim &&
                M <= kMaxVerifyRows && kernels::spark_i4_decode_active(M) &&
                half_bytes <= comm_.slot_capacity();
            if (use_tp4_split) {
                MxFp8Linear w_qtr = lw.engram_wkv;
                w_qtr.N = kQtrOut;
                const size_t row_off = static_cast<size_t>(weights_.rank) * kQtrOut;
                if (lw.engram_wkv.weight)     w_qtr.weight     = lw.engram_wkv.weight     + row_off * static_cast<size_t>(lw.engram_wkv.K);
                if (lw.engram_wkv.scales_raw) w_qtr.scales_raw = lw.engram_wkv.scales_raw + row_off * (static_cast<size_t>(lw.engram_wkv.K) >> 5);
                w_qtr.scales_swz = nullptr;
                if (lw.engram_wkv.w_i4)       w_qtr.w_i4       = lw.engram_wkv.w_i4       + row_off * (static_cast<size_t>(lw.engram_wkv.K) >> 3);
                if (lw.engram_wkv.s_i4)   w_qtr.s_i4   = static_cast<const uint8_t*>(lw.engram_wkv.s_i4) + row_off * (static_cast<size_t>(lw.engram_wkv.K) >> 5);
                if (lw.engram_wkv.r_i4)   w_qtr.r_i4   = lw.engram_wkv.r_i4   + row_off;
                // Compute our 1/4 slice directly into our rank's quarter of d_engram_kv_, then 1-kernel AG4!
                __nv_bfloat16* kv_loc = d_engram_kv_ + static_cast<size_t>(weights_.rank) * qtr_elems;
                kernels::mxfp8_engram_linear(mws_, reinterpret_cast<const uint8_t*>(d_engram_in_), w_qtr, kv_loc, M, stream_);
                comm_.allgather_bytes_gpu(kv_loc, d_engram_kv_, qtr_bytes, stream_);
                kernels::engram_gate_add_h4(
                    d_h4_a_, d_engram_kv_,
                    static_cast<const __nv_bfloat16*>(lw.engram_q_weight),
                    static_cast<const __nv_bfloat16*>(lw.engram_k_weight),
                    nullptr, M, stream_, nullptr, /*quarter_split=*/true);
            } else if (use_tp2_split) {
                MxFp8Linear w_half = lw.engram_wkv;
                w_half.N = kHalfOut;
                if (weights_.rank == 1) {
                    w_half.w_i4 = lw.engram_wkv.w_i4 + static_cast<size_t>(kHalfOut) * (static_cast<size_t>(lw.engram_wkv.K) >> 3);
                    w_half.s_i4 = static_cast<const uint8_t*>(lw.engram_wkv.s_i4) + static_cast<size_t>(kHalfOut) * (static_cast<size_t>(lw.engram_wkv.K) >> 5);
                    w_half.r_i4 = lw.engram_wkv.r_i4 + kHalfOut;
                }
                __nv_bfloat16* kv_loc  = d_engram_kv_;
                __nv_bfloat16* kv_peer = d_engram_kv_ + half_elems;
                kernels::mxfp8_engram_linear(mws_, reinterpret_cast<const uint8_t*>(d_engram_in_), w_half, kv_loc, M, stream_);
                comm_.ring_exchange_raw(kv_loc, kv_peer, half_bytes, stream_);
                const __nv_bfloat16* kv_lo = (weights_.rank == 0) ? kv_loc : kv_peer;
                const __nv_bfloat16* kv_hi = (weights_.rank == 0) ? kv_peer : kv_loc;
                kernels::engram_gate_add_h4(
                    d_h4_a_, kv_lo,
                    static_cast<const __nv_bfloat16*>(lw.engram_q_weight),
                    static_cast<const __nv_bfloat16*>(lw.engram_k_weight),
                    nullptr, M, stream_, kv_hi);
            } else {
                kernels::mxfp8_engram_linear(mws_, reinterpret_cast<const uint8_t*>(d_engram_in_), lw.engram_wkv, d_engram_kv_, M, stream_);
                kernels::engram_gate_add_h4(
                    d_h4_a_, d_engram_kv_,
                    static_cast<const __nv_bfloat16*>(lw.engram_q_weight),
                    static_cast<const __nv_bfloat16*>(lw.engram_k_weight),
                    nullptr, M, stream_);
            }
        }
    };

    auto can_fuse_ffn_next = [&](int l) -> bool {
        const int nl = l + 1;
        if (nl >= kNumLayers || nl == 1 || nl == 14) return false;
        return true;
    };

    const bool use_spark_i4 = (weights_.layers[0].wo_a.w_i4 != nullptr && kernels::spark_i4_decode_active(M));
    const bool fuse_q = !use_spark_i4 && (M <= mws_.max_lin_M);
    const bool fuse_i8 = use_spark_i4 && (M <= kMaxVerifyRows) && (mws_.d_x_i8 != nullptr);
    const bool fuse_att_q = fuse_q && (aws_.d_split_o != nullptr) &&
                            (static_cast<size_t>(o_groups_local_) * 4096ULL <= mws_.max_K);

    // The compression projections of a layer can run beside its attention inputs: both only read d_x_norm_.
    auto kv_ahead = [&](int l) { return use_graphs && use_spark_i4 && M <= 16 && pf::beside(1) && is_kv_src_layer(l); };

    auto emit_layer_pre_idx = [&](int l) {
        const auto& lw = weights_.layers[l];
        if (capture_taps && (l == 37 || l == 38 || l == 39)) {
            dim3 tg((kHiddenSize + 255) / 256, M, 1);
            k_capture_mhc_mean_tap<<<tg, 256, 0, stream_>>>(d_h4_a_, d_taps_, 0, M, l - 37);
        }
        if (l == 0 || !can_fuse_ffn_next(l - 1)) {
            join_mhc_aux();
            kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, lw.hc_attn,
                                      static_cast<const __nv_bfloat16*>(lw.attn_norm),
                                      d_pre_b_, d_post_, d_comb_, d_x_norm_, M, stream_,
                                      fuse_q ? mws_.d_x_fp8 : nullptr,
                                      fuse_q ? mws_.d_x_sc_lin : nullptr,
                                      use_aux_overlap ? stream_aux_ : nullptr,
                                      use_aux_overlap ? ev_mhc_go_ : nullptr,
                                      use_aux_overlap ? ev_mhc_done_ : nullptr,
                                      fuse_i8 ? mws_.d_x_i8 : nullptr,
                                      fuse_i8 ? mws_.d_x_i8_sc : nullptr,
                                      fuse_i8 ? mws_.d_x_i8_sum8 : nullptr);
            if (fuse_i8) mws_.last_x_is_i8 = true;
            if (use_aux_overlap) mhc_aux_pending = true;
        } else if (use_roce_graphs) {
            // In per-layer RoCE graph mode, hc_attn+Sinkhorn launches inside pre_idx[l] so every graph is 100% self-contained!
            kernels::mhc_launch_fn_and_sinkhorn(
                d_h4_a_, lw.hc_attn, d_pre_b_, d_post_, d_comb_, M, stream_,
                use_aux_overlap ? stream_aux_ : nullptr,
                use_aux_overlap ? ev_mhc_go_ : nullptr,
                use_aux_overlap ? ev_mhc_done_ : nullptr);
            if (use_aux_overlap) mhc_aux_pending = true;
        }
        const int ratio = kLayerCompressRatio[l];
        const double* inv_f = (ratio == 0) ? d_ord_inv_freq_ : d_yarn_inv_freq_;
        pm0();
        if (kv_ahead(l)) {   // run_kv_idx_gap reads these
            const cudaStream_t ws = pf::fork(stream_);
            kernels::bf16_linear(mws_.lt_handle, d_x_norm_, static_cast<const __nv_bfloat16*>(lw.comp_wkv),
                                 reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_ckv), M, kHeadDim, kHiddenSize, ws);
            if (ratio != 1) kernels::bf16_linear(mws_.lt_handle, d_x_norm_, static_cast<const __nv_bfloat16*>(lw.comp_wgate),
                                 reinterpret_cast<__nv_bfloat16*>(aws_.d_comp_cscore), M, kHeadDim, kHiddenSize, ws);
        }
        pf::arm(use_spark_i4 && pf::beside(0));
        kernels::mxfp8_qkv_fused_decode(
            mws_, d_x_norm_, lw.wq_a, static_cast<const __nv_bfloat16*>(lw.q_norm),
            lw.wq_b, lw.wkv, static_cast<const __nv_bfloat16*>(lw.kv_norm),
            inv_f, d_row_meta_->pos, 0, d_qr_, d_q_, d_kv_win_, M, stream_,
            /*x_already_quantized=*/(fuse_q || fuse_i8));
        pf::arm(false);
        pm1(pm_qkv);
    };

    auto emit_layer_attn_body = [&](int l) {
        const auto& lw = weights_.layers[l];
        const int ratio = kLayerCompressRatio[l];
        const int ksrc  = kv_src_idx_for_layer(l);
        const double* inv_f = (ratio == 0) ? d_ord_inv_freq_ : d_yarn_inv_freq_;

        if (use_spark_i4) { const MxFp8Linear* w[] = {&lw.wo_a, &lw.wo_b}; pf::weights(1, w, 2, stream_); }
        pm0();
        if (weights_.is_uma) {
            attn::kv_commit_swa_fork_meta(kv_pool_, l, d_kv_win_, d_row_meta_, pf::open_work(stream_));
        }
        pf::join_work(stream_);
        const bool fuse_att_i8 = fuse_i8 && (ratio > 0) && (ksrc >= 0) && (M <= aws_.split_kv_cap) && (aws_.d_split_o != nullptr);
        attn::csa2_sparse_flash_attn_meta(kv_pool_, aws_, l, ksrc, ratio,
                                          d_q_, d_kv_win_, lw.attn_sink, d_attn_out_,
                                          d_row_meta_, M, heads_local_, stream_, inv_f,
                                          fuse_att_q ? mws_.d_x_fp8 : nullptr,
                                          fuse_att_q ? mws_.d_x_sc_lin : nullptr,
                                          /*fuse_commit_swa=*/true,
                                          fuse_att_i8 ? mws_.d_x_i8 : nullptr,
                                          fuse_att_i8 ? mws_.d_x_i8_sc : nullptr,
                                          fuse_att_i8 ? mws_.d_x_i8_sum8 : nullptr);
        if (fuse_att_i8) mws_.last_x_is_i8 = true;
        pm1(pm_att);

        pm0();
        kernels::mxfp8_grouped_woa(mws_, d_attn_out_, lw.wo_a, d_o_mid_, M, o_groups_local_, stream_,
                                   /*x_already_quantized=*/(fuse_att_q || fuse_att_i8), /*quant_out_for_next=*/(fuse_q || fuse_i8));
        kernels::mxfp8_linear(mws_, d_o_mid_, lw.wo_b, d_branch_, M, stream_, /*x_already_quantized=*/(fuse_q || fuse_i8));
        pm1(pm_wo);
        join_mhc_aux();
    };

    auto emit_layer_ffn_body = [&](int l, bool launch_hc_ffn) {
        const auto& lw = weights_.layers[l];
        if (launch_hc_ffn) {
            pm0();
            kernels::mhc_launch_fn_and_sinkhorn(
                d_h4_b_, lw.hc_ffn, d_pre_a_, d_post_, d_comb_, M, stream_,
                use_aux_overlap ? stream_aux_ : nullptr,
                use_aux_overlap ? ev_mhc_go_ : nullptr,
                use_aux_overlap ? ev_mhc_done_ : nullptr);
            pm1(pm_mhc);
        }
        if (use_aux_overlap) {
            kernels::mxfp8_dual_swiglu(mws_, d_x_norm_, lw.shared_w1, lw.shared_w3,
                                       moe_ws_.d_sh_g, moe_ws_.d_sh_u, M, kSwiGluLimit, stream_aux_,
                                       /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
            kernels::mxfp8_linear(mws_, moe_ws_.d_sh_g, lw.shared_w2, d_branch_, M, stream_aux_,
                                  /*x_already_quantized=*/fuse_q);
            CUDA_CHECK(cudaEventRecord(ev_shr_done_, stream_aux_));

            kernels::janght_moe_prep_ahead(moe_ws_, d_x_norm_, lw.exp_gate, lw.exp_up, M, stream_);
            kernels::moe_router_1214(
                d_x_norm_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                lw.gate_bias, lw.gate_bias_vl, nullptr,
                moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                M, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle,
                lw.gate_w_i8, lw.gate_s_i8);
            kernels::janght_moe_routed_forward(
                moe_ws_, d_x_norm_, moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                d_branch_, M, kTopK, kSwiGluLimit, /*add_to_y=*/true, stream_,
                /*wait_before_combine=*/ev_shr_done_, /*half0_done_ev=*/nullptr, row_cap);
            mhc_aux_pending = false;
        } else {
            pm0();
            kernels::moe_router_1214(
                d_x_norm_, static_cast<const __nv_bfloat16*>(lw.gate_weight),
                lw.gate_bias, lw.gate_bias_vl, nullptr,
                moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                M, kNumRoutedExperts, kTopK, kRoutedScale, stream_, mws_.lt_handle,
                lw.gate_w_i8, lw.gate_s_i8);
            pm1(pm_rtr);
            pm0();
            kernels::mxfp8_dual_swiglu(mws_, d_x_norm_, lw.shared_w1, lw.shared_w3,
                                       moe_ws_.d_sh_g, moe_ws_.d_sh_u, M, kSwiGluLimit, stream_,
                                       /*x_already_quantized=*/(fuse_q || fuse_i8), /*quant_out_for_next=*/fuse_q);
            kernels::mxfp8_linear(mws_, moe_ws_.d_sh_g, lw.shared_w2, d_branch_, M, stream_,
                                  /*x_already_quantized=*/fuse_q);
            pm1(pm_shr);
            pm0();
            kernels::janght_moe_routed_forward(
                moe_ws_, d_x_norm_, moe_ws_.d_topk_ids, moe_ws_.d_topk_wts,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                d_branch_, M, kTopK, kSwiGluLimit, /*add_to_y=*/true, stream_, nullptr, nullptr, row_cap);
            pm1(pm_moe);
        }
    };

    auto emit_layer_post_idx_core = [&](int l, bool skip_attn_body) {
        const auto& lw = weights_.layers[l];
        if (!skip_attn_body) {
            if (use_roce_graphs) {
                roce_run(rplan.post_idx[l], [&]() { emit_layer_attn_body(l); });
            } else {
                emit_layer_attn_body(l);
            }
        }
        if (comm_.is_distributed() && M <= kMaxVerifyRows) {
            if (use_spark_i4) { const MxFp8Linear* w[] = {&lw.shared_w1, &lw.shared_w3, &lw.shared_w2}; pf::weights(2, w, 3, stream_); }
            float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M);
            pm0();
            comm_.allreduce_bf16_mhc_post_collapse(
                d_branch_, d_h4_a_, d_post_, d_comb_, d_h4_b_,
                d_pre_b_, static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                d_x_norm_, d_rsq,
                fuse_q ? mws_.d_x_fp8 : nullptr,
                fuse_q ? mws_.d_x_sc_lin : nullptr, M, stream_,
                fuse_i8 ? mws_.d_x_i8 : nullptr,
                fuse_i8 ? mws_.d_x_i8_sc : nullptr,
                fuse_i8 ? mws_.d_x_i8_sum8 : nullptr);
            pm1(pm_ar1);
            if (fuse_i8) mws_.last_x_is_i8 = true;
            if (use_roce_graphs) {
                roce_run(rplan.ffn[l], [&]() { emit_layer_ffn_body(l, /*launch_hc_ffn=*/true); });
            } else {
                emit_layer_ffn_body(l, /*launch_hc_ffn=*/true);
            }
        } else {
            kernels::mhc_post_and_next_pre(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                                           d_pre_b_, lw.hc_ffn,
                                           static_cast<const __nv_bfloat16*>(lw.ffn_norm),
                                           d_pre_a_, d_post_, d_comb_, d_x_norm_, M, stream_,
                                           fuse_q ? mws_.d_x_fp8 : nullptr,
                                           fuse_q ? mws_.d_x_sc_lin : nullptr,
                                           use_aux_overlap ? stream_aux_ : nullptr,
                                           use_aux_overlap ? ev_mhc_go_ : nullptr,
                                           use_aux_overlap ? ev_mhc_done_ : nullptr,
                                           fuse_i8 ? mws_.d_x_i8 : nullptr,
                                           fuse_i8 ? mws_.d_x_i8_sc : nullptr,
                                           fuse_i8 ? mws_.d_x_i8_sum8 : nullptr);
            if (fuse_i8) mws_.last_x_is_i8 = true;
            emit_layer_ffn_body(l, /*launch_hc_ffn=*/false);
        }
        if (can_fuse_ffn_next(l) && comm_.is_distributed() && M <= kMaxVerifyRows) {
            const auto& nlw = weights_.layers[l + 1];
            if (use_spark_i4) { const MxFp8Linear* w[] = {&nlw.wq_a, &nlw.wkv, &nlw.wq_b}; pf::weights(0, w, 3, stream_); }
            float* d_rsq = kernels::mhc_ensure_rsqrt_ptr(M);
            pm0();
            comm_.allreduce_bf16_mhc_post_collapse(
                d_branch_, d_h4_b_, d_post_, d_comb_, d_h4_a_,
                d_pre_a_, static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                d_x_norm_, d_rsq,
                fuse_q ? mws_.d_x_fp8 : nullptr,
                fuse_q ? mws_.d_x_sc_lin : nullptr, M, stream_,
                fuse_i8 ? mws_.d_x_i8 : nullptr,
                fuse_i8 ? mws_.d_x_i8_sc : nullptr,
                fuse_i8 ? mws_.d_x_i8_sum8 : nullptr);
            pm1(pm_ar2);
            if (fuse_i8) mws_.last_x_is_i8 = true;
            if (!use_roce_graphs) {
                pm0();
                kernels::mhc_launch_fn_and_sinkhorn(
                    d_h4_a_, nlw.hc_attn, d_pre_b_, d_post_, d_comb_, M, stream_,
                    use_aux_overlap ? stream_aux_ : nullptr,
                    use_aux_overlap ? ev_mhc_go_ : nullptr,
                    use_aux_overlap ? ev_mhc_done_ : nullptr);
                pm1(pm_mhc);
                if (use_aux_overlap) mhc_aux_pending = true;
            }
        } else {
            if (comm_.is_distributed()) {
                comm_.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(M) * kHiddenSize, stream_);
            }
            if (can_fuse_ffn_next(l)) {
                const auto& nlw = weights_.layers[l + 1];
                kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                                               d_pre_a_, nlw.hc_attn,
                                               static_cast<const __nv_bfloat16*>(nlw.attn_norm),
                                               d_pre_b_, d_post_, d_comb_, d_x_norm_, M, stream_,
                                               fuse_q ? mws_.d_x_fp8 : nullptr,
                                               fuse_q ? mws_.d_x_sc_lin : nullptr,
                                               use_aux_overlap ? stream_aux_ : nullptr,
                                               use_aux_overlap ? ev_mhc_go_ : nullptr,
                                               use_aux_overlap ? ev_mhc_done_ : nullptr,
                                               fuse_i8 ? mws_.d_x_i8 : nullptr,
                                               fuse_i8 ? mws_.d_x_i8_sc : nullptr,
                                               fuse_i8 ? mws_.d_x_i8_sum8 : nullptr);
                if (fuse_i8) mws_.last_x_is_i8 = true;
                if (use_aux_overlap) mhc_aux_pending = true;
            } else {
                kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, M, stream_);
            }
        }
    };

    auto emit_layer_post_idx = [&](int l) { emit_layer_post_idx_core(l, /*skip_attn_body=*/false); };

    auto emit_layer_pre_idx_roce = [&](int l) {
        if (use_roce_graphs) {
            roce_run(rplan.pre_idx[l], [&]() { emit_layer_pre_idx(l); });
        } else {
            emit_layer_pre_idx(l);
        }
    };

    auto emit_layer_full = [&](int l) {
        if (use_roce_graphs) {
            // Non-indexed layer: capture entire Attention block (pre_idx + SWA attn + wo_a + wo_b) in ONE graph!
            roce_run(rplan.pre_idx[l], [&]() {
                emit_layer_pre_idx(l);
                emit_layer_attn_body(l);
            });
            emit_layer_post_idx_core(l, /*skip_attn_body=*/true);
        } else {
            emit_layer_pre_idx(l);
            emit_layer_post_idx_core(l, /*skip_attn_body=*/false);
        }
    };

    auto run_kv_idx_gap = [&](int l) {
        const auto& lw = weights_.layers[l];
        const int ratio = kLayerCompressRatio[l];
        const int ksrc  = kv_src_idx_for_layer(l);
        const bool do_kv = is_kv_src_layer(l);
        aws_.pre_x = kv_ahead(l) ? d_x_norm_ : nullptr;
        if (n_segs == 1) {
            const auto& sg = segs[0];
            const __nv_bfloat16* x_seg  = d_x_norm_ + static_cast<size_t>(sg.row_off) * kHiddenSize;
            const __nv_bfloat16* qr_seg = d_qr_     + static_cast<size_t>(sg.row_off) * kQLoraRank;
            if (do_kv) {
                attn::kv_compress_and_store(kv_pool_, aws_, sg.slot_idx, ksrc, ratio,
                                            x_seg, lw, d_yarn_inv_freq_, mws_.lt_handle,
                                            sg.start_pos, sg.row_len, stream_, &comm_, sg.row_off);
            }
            attn::csa2_run_indexer(kv_pool_, aws_, mws_, sg.slot_idx, l, ksrc, ratio,
                                   x_seg, qr_seg, lw, d_yarn_inv_freq_,
                                   sg.start_pos, sg.row_len, stream_, &comm_, sg.row_off);
        } else {
            int b_slots[kMaxBatchSlots]{}, b_starts[kMaxBatchSlots]{}, b_offs[kMaxBatchSlots]{}, b_lens[kMaxBatchSlots]{};
            for (int si = 0; si < n_segs; ++si) {
                b_slots[si]  = segs[si].slot_idx;
                b_starts[si] = segs[si].start_pos;
                b_offs[si]   = segs[si].row_off;
                b_lens[si]   = segs[si].row_len;
            }
            bool has_fork = false;
            for (int si = 1; si < n_segs; ++si) {
                if (segs[si].fork_prefix_len > 0) { has_fork = true; break; }
            }
            if (do_kv) {
                if (has_fork) {
                    int n_main = 0;
                    int M_main = 0;
                    while (n_main < n_segs && segs[n_main].fork_prefix_len == 0) {
                        M_main += segs[n_main].row_len;
                        ++n_main;
                    }
                    if (n_main == 1) {
                        const auto& s0 = segs[0];
                        attn::kv_compress_and_store(
                            kv_pool_, aws_, s0.slot_idx, ksrc, ratio,
                            d_x_norm_, lw, d_yarn_inv_freq_, mws_.lt_handle,
                            s0.start_pos, s0.row_len, stream_, &comm_, /*ver_row_off=*/0);
                    } else {
                        attn::kv_compress_and_store_batch(
                            kv_pool_, aws_, n_main, b_slots, b_starts, b_offs, b_lens, M_main, ksrc, ratio,
                            d_x_norm_, lw, d_yarn_inv_freq_, mws_.lt_handle, stream_, &comm_);
                    }
                    int v_off = M_main;
                    for (int si = n_main; si < n_segs; ++si) {
                        const auto& sf = segs[si];
                        const int p_idx = (sf.fork_parent_seg >= 0 && sf.fork_parent_seg < n_main) ? sf.fork_parent_seg : 0;
                        const auto& ps = segs[p_idx];
                        const int fplen = sf.fork_prefix_len;
                        attn::kv_compress_and_store(
                            kv_pool_, aws_, sf.slot_idx, ksrc, ratio,
                            d_x_norm_ + static_cast<size_t>(ps.row_off) * kHiddenSize,
                            lw, d_yarn_inv_freq_, mws_.lt_handle,
                            ps.start_pos, fplen, stream_, &comm_, /*ver_row_off=*/v_off);
                        v_off += fplen;
                        attn::kv_compress_and_store(
                            kv_pool_, aws_, sf.slot_idx, ksrc, ratio,
                            d_x_norm_ + static_cast<size_t>(sf.row_off) * kHiddenSize,
                            lw, d_yarn_inv_freq_, mws_.lt_handle,
                            sf.start_pos, sf.row_len, stream_, &comm_, /*ver_row_off=*/v_off);
                        v_off += sf.row_len;
                    }
                } else {
                    attn::kv_compress_and_store_batch(
                        kv_pool_, aws_, n_segs, b_slots, b_starts, b_offs, b_lens, M, ksrc, ratio,
                        d_x_norm_, lw, d_yarn_inv_freq_, mws_.lt_handle, stream_, &comm_);
                }
            }
            attn::csa2_run_indexer_batch(
                kv_pool_, aws_, mws_, n_segs, b_slots, b_starts, b_offs, b_lens, M, d_row_meta_->pos,
                l, ksrc, ratio, d_x_norm_, d_qr_, lw, d_yarn_inv_freq_, stream_, &comm_);
        }
        aws_.pre_x = nullptr;
        if (kv_pool_.kv_world_size() > 1) {
            attn::csa2_stage_dcp_topk_kv(kv_pool_, aws_, 0, ksrc, ratio,
                                         d_row_meta_, 0, M, stream_, &comm_);
        }
    };

    // Seg 0: Embed + L0
    run_seg(0, [&]() {
        kernels::affine_embed_lookup(embed_active_, d_tokens_, d_emb_, M, embed_vocab_off_, stream_);
        if (comm_.is_distributed() && d_embed_full_slab_ == nullptr) {
            comm_.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(M) * kHiddenSize, stream_);
        }
        kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, M, stream_);
        emit_layer_full(0);
    });

    // Host Gap A: Layer 1 Engram H2D + overlap L14 NVMe fetch
    if (engram_mode_ > 0 && weights_.layers[1].engram_wkv.valid() && fetch_engram_here) {
        if (hostt::in_uma_step()) {
            const double t_w = hostt::now();
            engram_.wait_prefetch(0);
            hostt::add(hostt::kWaitL1, hostt::now() - t_w);
        } else {
            engram_.wait_prefetch(0);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_engram_l1_,
                                   static_cast<size_t>(M) * engram::kEngramPackedTokBytes,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_engram_h2d_[0], stream_));
        engram_h2d_pending_[0] = true;
        if (engram_h2d_pending_[1]) {
            CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[1]));
            engram_h2d_pending_[1] = false;
        }
        engram_.begin_prefetch_packed_fp8(1, h_rows_l14_.data(), M, h_engram_l14_);
    }

    // Seg 1: L1 Engram + L1 + L2 pre-idx
    run_seg(1, [&]() {
        emit_engram_gpu(1);
        emit_layer_full(1);
        emit_layer_pre_idx_roce(2);
    });
    run_kv_idx_gap(2);

    // Seg 2: L2 post + L3..L7 + L8 pre-idx
    run_seg(2, [&]() {
        emit_layer_post_idx(2);
        for (int l = 3; l <= 7; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(8);
    });
    run_kv_idx_gap(8);

    // Seg 3: L8 post + L9..L13
    run_seg(3, [&]() {
        emit_layer_post_idx(8);
        for (int l = 9; l <= 13; ++l) emit_layer_full(l);
    });

    // Host Gap B: Layer 14 Engram H2D (0.000 ms wait since overlapped across L2..L13!)
    if (engram_mode_ > 0 && weights_.layers[14].engram_wkv.valid() && fetch_engram_here) {
        if (hostt::in_uma_step()) {
            const double t_w = hostt::now();
            engram_.wait_prefetch(1);
            hostt::add(hostt::kWaitL14, hostt::now() - t_w);
        } else {
            engram_.wait_prefetch(1);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_engram_in_, h_engram_l14_,
                                   static_cast<size_t>(M) * engram::kEngramPackedTokBytes,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_engram_h2d_[1], stream_));
        engram_h2d_pending_[1] = true;
    }

    // Seg 4: L14 Engram + L14 pre-idx
    run_seg(4, [&]() {
        emit_engram_gpu(14);
        emit_layer_pre_idx_roce(14);
    });
    run_kv_idx_gap(14);

    // Seg 5: L14 post + L15..L19 + L20 pre-idx
    run_seg(5, [&]() {
        emit_layer_post_idx(14);
        for (int l = 15; l <= 19; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(20);
    });
    run_kv_idx_gap(20);

    // Seg 6: L20 post + L21..L23 + L24 pre-idx
    run_seg(6, [&]() {
        emit_layer_post_idx(20);
        for (int l = 21; l <= 23; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(24);
    });
    run_kv_idx_gap(24);

    // Seg 7: L24 post + L25..L27 + L28 pre-idx
    run_seg(7, [&]() {
        emit_layer_post_idx(24);
        for (int l = 25; l <= 27; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(28);
    });
    run_kv_idx_gap(28);

    // Seg 8: L28 post + L29..L31 + L32 pre-idx
    run_seg(8, [&]() {
        emit_layer_post_idx(28);
        for (int l = 29; l <= 31; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(32);
    });
    run_kv_idx_gap(32);

    // Seg 9: L32 post + L33..L35 + L36 pre-idx
    run_seg(9, [&]() {
        emit_layer_post_idx(32);
        for (int l = 33; l <= 35; ++l) emit_layer_full(l);
        emit_layer_pre_idx_roce(36);
    });
    run_kv_idx_gap(36);

    // Seg 10: L36 post + L37..L39 (+ DSpark taps!) + Final Norm + LM Head
    //         + Wave 5B Overlapped DSpark precompute_seed_from_taps on stream_aux_ (inside Seg-10 Graph!)
    run_seg(10, [&]() {
        emit_layer_post_idx(36);
        for (int l = 37; l <= 39; ++l) emit_layer_full(l);
        auto emit_tail = [&]() {
            kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_,
                                       static_cast<const __nv_bfloat16*>(weights_.final_norm),
                                       d_x_norm_, M, stream_);
            if (capture_taps && use_aux_overlap) {
                CUDA_CHECK(cudaEventRecord(ev_mhc_go_, stream_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux_, ev_mhc_go_, 0));
                dspark_.precompute_seed_from_taps(M, d_taps_, d_row_meta_->pos, mws_, stream_aux_);
                CUDA_CHECK(cudaEventRecord(ev_mhc_done_, stream_aux_));
                mhc_aux_pending = true;
            }
            pm0();
            if (!use_cert_head || !kernels::affine_lm_head_certified_i4(mws_, weights_.head, d_x_norm_, d_logits_, M, stream_, &comm_)) {
                kernels::affine_lm_head(weights_.head, d_x_norm_, d_logits_, M, stream_);
            }
            pm1(pm_lmh);
            if (capture_taps && !use_aux_overlap) {
                dspark_.precompute_seed_from_taps(M, d_taps_, d_row_meta_->pos, mws_, stream_);
            }
        };
        if (use_roce_graphs) {
            roce_run(rplan.tail, emit_tail);
        } else {
            emit_tail();
        }
    });

    if (prof_meta) {
        if (weights_.rank == 0) {
            double pt = pm_qkv + pm_att + pm_wo + pm_ar1 + pm_rtr + pm_shr + pm_moe + pm_ar2 + pm_mhc + pm_lmh;
            std::fprintf(stderr,
                "[PROF-META r=0 M=%d] sum=%.2fms | qkv=%.2f att=%.2f wo=%.2f ar1=%.2f rtr=%.2f shr=%.2f moe=%.2f ar2=%.2f mhc=%.2f lmh=%.2f\n",
                M, pt, pm_qkv, pm_att, pm_wo, pm_ar1, pm_rtr, pm_shr, pm_moe, pm_ar2, pm_mhc, pm_lmh);
        }
        CUDA_CHECK(cudaEventDestroy(pm_e0));
        CUDA_CHECK(cudaEventDestroy(pm_e1));
    }

    if (use_graphs) {
        if (capture_now) plan.captured = true;
        else if (!plan.captured) plan.hits++;
    }
    if (use_roce_graphs) {
        if (capture_roce) rplan.captured = true;
        else if (!rplan.captured) rplan.hits++;
    }

    for (int si = 0; si < n_segs; ++si) {
        kv_pool_.slot(segs[si].slot_idx).seq_len = segs[si].start_pos + segs[si].row_len;
    }
}

// ============================================================================
// Exact FP64 Philox4x32 Gumbel-Max / Greedy + Exact Distributed GPU top_k /
// top_p / min_p / repetition / presence / frequency Penalties (TP=1/2/4!)
// ============================================================================
void Engine::ensure_filter_sample_scratch() {
    if (d_samp_bins_) return;
    CUDA_CHECK(cudaMalloc(&d_samp_active_,  kMaxVerifyRows * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_samp_min_ord_, kMaxVerifyRows * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_samp_prefix_,  kMaxVerifyRows * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_samp_gmax_,    kMaxVerifyRows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_samp_bins_,    static_cast<size_t>(kMaxVerifyRows) * 256ULL * sizeof(kernels::RadixBin)));
    CUDA_CHECK(cudaMalloc(&d_samp_pstat_,   kMaxVerifyRows * sizeof(kernels::FilterProbStat)));
    CUDA_CHECK(cudaMalloc(&d_samp_tau_,     kMaxVerifyRows * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_samp_max_tie_, kMaxVerifyRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_samp_nth_,     kMaxVerifyRows * sizeof(int32_t)));
}

// Sentinel token returned by sample_rows_batch when a row produces a NaN/Inf logit
// so step_impl can immediately quarantine and discard the slot's KV cache.
static constexpr int32_t kNumericalFaultToken = -2;

void Engine::apply_logit_mask_for_slot(int row_idx, int slot_idx) {
    const auto& sl = slots_[slot_idx];
    if (!sl.has_logit_mask) return;
    constexpr size_t kMaskWords = (static_cast<size_t>(kVocabSize) + 63ULL) / 64ULL;
    std::vector<uint64_t> bits(kMaskWords, 0ULL);
    uint8_t active = 0u;
    if (weights_.rank == 0 && sl.mask_cb) {
        const size_t gen_len = (sl.tokens.size() > static_cast<size_t>(sl.prompt_len))
                                   ? (sl.tokens.size() - static_cast<size_t>(sl.prompt_len)) : 0;
        const int32_t* gen_ptr = (gen_len > 0) ? (sl.tokens.data() + sl.prompt_len) : nullptr;
        const int rc = sl.mask_cb(sl.request_id, gen_ptr, gen_len, bits.data(),
                                  static_cast<size_t>(kVocabSize), sl.mask_ctx);
        active = (rc != 0) ? 1u : 0u;
    }
    if (comm_.is_distributed()) {
        sync_step(&active, sizeof(active));
        if (active) sync_step(bits.data(), kMaskWords * sizeof(uint64_t));
    }
    if (!active) return;
    if (!d_logit_mask_) {
        CUDA_CHECK(cudaMalloc(&d_logit_mask_, kMaskWords * sizeof(uint64_t)));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_logit_mask_, bits.data(), kMaskWords * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream_));
    kernels::apply_logit_mask_shard(d_logits_, row_idx, v_local_, vocab_offset_, d_logit_mask_, stream_);
}

void Engine::sample_rows_batch(
    int n_rows,
    const uint64_t* seeds,
    const uint64_t* steps,
    const float* temps,
    const float* top_ps,
    const int32_t* top_ks,
    int32_t* h_out_tokens,
    const float* min_ps,
    const std::vector<kernels::PenaltyEntry>* penalties
) {
    // 1. Optional exact per-row repetition / presence / frequency penalties on GPU (0 launches when unused!)
    if (penalties && !penalties->empty()) {
        const size_t np = penalties->size();
        if (np > pen_entries_cap_) {
            if (d_pen_entries_) cudaFree(d_pen_entries_);
            pen_entries_cap_ = std::max(np, static_cast<size_t>(4096));
            CUDA_CHECK(cudaMalloc(&d_pen_entries_, pen_entries_cap_ * sizeof(kernels::PenaltyEntry)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pen_entries_, penalties->data(),
                                   np * sizeof(kernels::PenaltyEntry), cudaMemcpyHostToDevice, stream_));
        kernels::apply_penalties_shard(d_logits_, v_local_, d_pen_entries_, static_cast<int>(np), stream_);
    }

    CUDA_CHECK(cudaMemcpyAsync(d_seeds_, seeds,  n_rows * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_steps_, steps,  n_rows * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_temps_, temps,  n_rows * sizeof(float),    cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_topps_, top_ps, n_rows * sizeof(float),    cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_topks_, top_ks, n_rows * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));

    bool any_filter = false;
    for (int i = 0; i < n_rows; ++i) {
        if (temps[i] > 1e-6f &&
            ((top_ps[i] > 0.0f && top_ps[i] < 1.0f) ||
             (top_ks[i] > 0 && top_ks[i] < kVocabSize) ||
             (min_ps && min_ps[i] > 0.0f))) {
            any_filter = true;
            break;
        }
    }

    // Fast path (0 overhead when greedy or unfiltered T>0!)
    if (!any_filter) {
        if (comm_.world_size() == 2 && !comm_.is_pcie_p2p() &&
            static_cast<size_t>(n_rows) * sizeof(kernels::ShardSampleCand) <= comm_.slot_capacity()) {
            auto* d_send_c = reinterpret_cast<kernels::ShardSampleCand*>(comm_.d_send_bf16(0));
            kernels::sample_local_shard(d_logits_, n_rows, v_local_, vocab_offset_,
                                        d_seeds_, d_steps_, d_temps_, d_topps_, d_topks_,
                                        d_send_c, stream_);
            CUDA_CHECK(cudaEventRecord(comm_.pipe_event(0), stream_));
            CUDA_CHECK(cudaEventSynchronize(comm_.pipe_event(0)));
            const size_t cbytes = static_cast<size_t>(n_rows) * sizeof(kernels::ShardSampleCand);
            auto* first = static_cast<kernels::ShardSampleCand*>(comm_.send_buf(0));
            if (!engram::checked_exchange(table_status_, weights_.rank, comm_.world_size(),
                    engram_.read_failed(), first->token_id,
                    [&] { return comm_.rdma_exchange_pinned(0, cbytes); },
                    [&](int r) { return static_cast<const kernels::ShardSampleCand*>(comm_.peer_recv_buf(0, r))->token_id; })) return;
            const auto* loc_c  = reinterpret_cast<const kernels::ShardSampleCand*>(comm_.send_buf(0));
            const auto* peer_c = reinterpret_cast<const kernels::ShardSampleCand*>(comm_.recv_buf(0));
            for (int i = 0; i < n_rows; ++i) {
                if (!std::isfinite(loc_c[i].score) || !std::isfinite(peer_c[i].score)) {
                    h_out_tokens[i] = kNumericalFaultToken;
                    continue;
                }
                const bool pw = (peer_c[i].score > loc_c[i].score) ||
                                (peer_c[i].score == loc_c[i].score && peer_c[i].token_id < loc_c[i].token_id);
                h_out_tokens[i] = pw ? peer_c[i].token_id : loc_c[i].token_id;
            }
            return;
        }
        kernels::sample_local_shard(d_logits_, n_rows, v_local_, vocab_offset_,
                                    d_seeds_, d_steps_, d_temps_, d_topps_, d_topks_,
                                    d_cands_, stream_);

        kernels::ShardSampleCand local_c[kMaxVerifyRows]{};
        CUDA_CHECK(cudaMemcpyAsync(local_c, d_cands_, n_rows * sizeof(kernels::ShardSampleCand), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (!comm_.is_distributed()) {
            for (int i = 0; i < n_rows; ++i) {
                h_out_tokens[i] = std::isfinite(local_c[i].score) ? local_c[i].token_id : kNumericalFaultToken;
            }
        } else {
            kernels::ShardSampleCand all_c[comm::kMaxWorld * kMaxVerifyRows]{};
            if (!engram::checked_exchange(table_status_, weights_.rank, comm_.world_size(),
                    engram_.read_failed(), local_c[0].token_id,
                    [&] { return comm_.allgather_small(local_c, all_c, static_cast<size_t>(n_rows) * sizeof(kernels::ShardSampleCand)); },
                    [&](int r) { return all_c[r * n_rows].token_id; })) return;
            for (int i = 0; i < n_rows; ++i) {
                bool bad_num = !std::isfinite(all_c[i].score);
                kernels::ShardSampleCand best = all_c[i];
                for (int r = 1; r < comm_.world_size(); ++r) {
                    const auto& cand = all_c[r * n_rows + i];
                    if (!std::isfinite(cand.score)) { bad_num = true; break; }
                    if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
                        best = cand;
                    }
                }
                h_out_tokens[i] = bad_num ? kNumericalFaultToken : best.token_id;
            }
        }
        return;
    }

    // PR #45 (credit @Blackwellboy): 2x & 4x Spark single-exchange top_k/top_p/min_p sampling when <= 64 candidates suffice.
    static const bool filter_fast = [] { const char* e = std::getenv("DS41J_FILTER_FAST"); return !e || std::atoi(e) != 0; }();
    if (filter_fast && comm_.world_size() >= 2 && !comm_.is_pcie_p2p() &&
        static_cast<size_t>(n_rows) * sizeof(kernels::FilterRow) <= comm_.slot_capacity()) {
        const size_t bytes = static_cast<size_t>(n_rows) * sizeof(kernels::FilterRow);
        kernels::sample_filter_rows(d_logits_, n_rows, v_local_, vocab_offset_, d_seeds_, d_steps_, d_temps_, d_topks_,
                                    reinterpret_cast<kernels::FilterRow*>(comm_.d_send_bf16(0)), stream_);
        CUDA_CHECK(cudaEventRecord(comm_.pipe_event(0), stream_));
        CUDA_CHECK(cudaEventSynchronize(comm_.pipe_event(0)));
        auto* first = static_cast<kernels::FilterRow*>(comm_.send_buf(0));
        if (!engram::checked_exchange(table_status_, weights_.rank, comm_.world_size(),
                engram_.read_failed(), first->n,
                [&] { return comm_.rdma_exchange_pinned(0, bytes); },
                [&](int r) { return static_cast<const kernels::FilterRow*>(comm_.peer_recv_buf(0, r))->n; })) return;
        const int nr = comm_.world_size();
        const kernels::FilterRow* by_rank[comm::kMaxWorld]{}; // rank order so all ranks sum identically
        for (int q = 0; q < nr; ++q) {
            by_rank[q] = static_cast<const kernels::FilterRow*>(comm_.peer_recv_buf(0, q));
        }
        bool all_ok = true;
        for (int i = 0; i < n_rows && all_ok; ++i) {
            for (int q = 0; q < nr; ++q) if (by_rank[q][i].n < 1) all_ok = false;
            if (!all_ok) break;
            const kernels::ShardSampleCand* top[kernels::kFilterList];
            int n = 0;
            for (int at[comm::kMaxWorld]{}; n < kernels::kFilterList;) {
                int from = -1;
                const kernels::ShardSampleCand* w = nullptr;
                for (int q = 0; q < nr; ++q) {
                    if (at[q] >= by_rank[q][i].n) continue;
                    const auto* c = &by_rank[q][i].c[at[q]];
                    if (!w || c->max_logit > w->max_logit || (c->max_logit == w->max_logit && c->token_id < w->token_id)) {
                        w = c;
                        from = q;
                    }
                }
                if (!w) break;
                ++at[from];
                top[n++] = w;
            }
            if (temps[i] <= 1e-6f) { h_out_tokens[i] = top[0]->token_id; continue; }
            const double t = temps[i], gm = top[0]->max_logit;
            const bool has_k = top_ks[i] > 0 && top_ks[i] < kVocabSize;
            const bool whole = n < kernels::kFilterList;
            if (has_k && top_ks[i] > n && !whole) { all_ok = false; break; }
            int keep = has_k ? std::min<int>(top_ks[i], n) : n;
            bool closed = has_k || whole;
            if (top_ps[i] > 0.0f && top_ps[i] < 1.0f) {
                auto p_of = [&](int j) { return std::exp((static_cast<double>(top[j]->max_logit) - gm) / t); };
                double z = 0.0, cum = 0.0;
                if (has_k) for (int j = 0; j < keep; ++j) z += p_of(j);
                else for (int q = 0; q < nr; ++q) z += by_rank[q][i].sum * std::exp((static_cast<double>(by_rank[q][i].max_logit) - gm) / t);
                for (int j = 0; j < keep; ++j) {
                    cum += p_of(j);
                    if (cum >= static_cast<double>(top_ps[i]) * z) { keep = j + 1; closed = true; break; }
                }
            }
            if (min_ps && min_ps[i] > 0.0f) {
                const float cut = static_cast<float>(gm + t * std::log(std::min<double>(min_ps[i], 1.0)));
                int j = 1;
                while (j < keep && top[j]->max_logit >= cut) ++j;
                if (j < keep) { keep = j; closed = true; }
            }
            if (!closed) { all_ok = false; break; }
            const kernels::ShardSampleCand* best = top[0];
            for (int j = 1; j < keep; ++j)
                if (top[j]->score > best->score || (top[j]->score == best->score && top[j]->token_id < best->token_id)) best = top[j];
            h_out_tokens[i] = best->token_id;
        }
        if (all_ok) return;
    }

    // Exact Distributed GPU top_k / top_p / min_p (4-pass 256-bin IEEE float radix, 100% TP=1/2/4 invariant!)
    ensure_filter_sample_scratch();
    auto float_to_ord_host = [](float x) -> uint32_t {
        if (std::isnan(x)) return 0u;
        if (x == 0.0f) x = 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    // Step 1: Exact global max logit per row
    kernels::sample_local_minmax(d_logits_, n_rows, v_local_, vocab_offset_, d_cands_, stream_);
    kernels::ShardSampleCand loc_mm[kMaxVerifyRows]{};
    CUDA_CHECK(cudaMemcpyAsync(loc_mm, d_cands_, n_rows * sizeof(kernels::ShardSampleCand), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    float    gmax[kMaxVerifyRows]{};
    uint32_t gmax_ord[kMaxVerifyRows]{};
    if (!comm_.is_distributed()) {
        for (int i = 0; i < n_rows; ++i) {
            gmax[i]     = loc_mm[i].max_logit;
            gmax_ord[i] = float_to_ord_host(gmax[i]);
        }
    } else {
        kernels::ShardSampleCand all_mm[comm::kMaxWorld * kMaxVerifyRows]{};
        if (!engram::checked_exchange(table_status_, weights_.rank, comm_.world_size(),
                engram_.read_failed(), loc_mm[0].token_id,
                [&] { return comm_.allgather_small(loc_mm, all_mm, static_cast<size_t>(n_rows) * sizeof(kernels::ShardSampleCand)); },
                [&](int r) { return all_mm[r * n_rows].token_id; })) return;
        for (int i = 0; i < n_rows; ++i) {
            float mx = all_mm[i].max_logit;
            for (int r = 1; r < comm_.world_size(); ++r) {
                if (all_mm[r * n_rows + i].max_logit > mx) mx = all_mm[r * n_rows + i].max_logit;
            }
            gmax[i]     = mx;
            gmax_ord[i] = float_to_ord_host(mx);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_samp_gmax_, gmax, n_rows * sizeof(float), cudaMemcpyHostToDevice, stream_));

    uint32_t tau_ord[kMaxVerifyRows]{};
    int32_t  tie_allow[kMaxVerifyRows]{};
    for (int i = 0; i < n_rows; ++i) {
        tau_ord[i]   = 0u;
        tie_allow[i] = kVocabSize;
    }

    // Helper: 4-pass 256-bin exact IEEE-float radix search across all ranks (for top_k OR top_p!)
    std::vector<kernels::RadixBin> h_loc_bins(static_cast<size_t>(n_rows) * 256ULL);
    std::vector<kernels::RadixBin> h_all_bins;
    std::vector<kernels::RadixBin> h_sum_bins(static_cast<size_t>(n_rows) * 256ULL);
    auto run_radix_4pass = [&](const uint8_t* active, const uint32_t* min_o, bool mode_topp,
                               const int32_t* tgt_k, const double* tgt_p,
                               uint32_t* out_tau, uint32_t* out_above_cnt, double* out_above_prob,
                               uint32_t* out_bin_cnt, double* out_bin_prob) {
        uint32_t prefix[kMaxVerifyRows]{};
        for (int i = 0; i < n_rows; ++i) {
            prefix[i] = 0u;
            out_above_cnt[i]  = 0u;
            out_above_prob[i] = 0.0;
            out_bin_cnt[i]    = 0u;
            out_bin_prob[i]   = 0.0;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_samp_active_,  active, n_rows * sizeof(uint8_t),  cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_samp_min_ord_, min_o,  n_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));

        // Compact active row list so allgather transfers ONLY active rows!
        int act_rows[kMaxVerifyRows];
        int n_act = 0;
        for (int i = 0; i < n_rows; ++i) if (active[i]) act_rows[n_act++] = i;
        if (n_act == 0) return;
        std::vector<kernels::RadixBin> pack_loc(static_cast<size_t>(n_act) * 256ULL);
        if (comm_.is_distributed()) {
            h_all_bins.resize(static_cast<size_t>(comm_.world_size()) * n_act * 256ULL);
        }

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            CUDA_CHECK(cudaMemcpyAsync(d_samp_prefix_, prefix, n_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
            kernels::sample_local_radix_hist(
                d_logits_, n_rows, v_local_, d_samp_active_, d_samp_min_ord_, d_samp_prefix_,
                shift, d_samp_gmax_, d_temps_, d_samp_bins_, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_loc_bins.data(), d_samp_bins_,
                                       static_cast<size_t>(n_rows) * 256ULL * sizeof(kernels::RadixBin),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            for (int a = 0; a < n_act; ++a) {
                std::memcpy(pack_loc.data() + static_cast<size_t>(a) * 256ULL,
                            h_loc_bins.data() + static_cast<size_t>(act_rows[a]) * 256ULL,
                            256ULL * sizeof(kernels::RadixBin));
            }
            if (comm_.is_distributed()) {
                if (!comm_.allgather_small(pack_loc.data(), h_all_bins.data(),
                                      static_cast<size_t>(n_act) * 256ULL * sizeof(kernels::RadixBin))) {
                    die("Rank %d: sampling allgather failed", weights_.rank);
                }
                for (int a = 0; a < n_act; ++a) {
                    const int m = act_rows[a];
                    for (int b = 0; b < 256; ++b) {
                        uint32_t c = 0u;
                        double p = 0.0;
                        for (int r = 0; r < comm_.world_size(); ++r) {
                            const auto& rb = h_all_bins[(static_cast<size_t>(r) * n_act + a) * 256ULL + b];
                            c += rb.count;
                            p += rb.prob_sum;
                        }
                        h_sum_bins[static_cast<size_t>(m) * 256ULL + b] = kernels::RadixBin{c, 0u, p};
                    }
                }
            } else {
                for (int a = 0; a < n_act; ++a) {
                    const int m = act_rows[a];
                    std::memcpy(h_sum_bins.data() + static_cast<size_t>(m) * 256ULL,
                                pack_loc.data() + static_cast<size_t>(a) * 256ULL,
                                256ULL * sizeof(kernels::RadixBin));
                }
            }

            for (int a = 0; a < n_act; ++a) {
                const int m = act_rows[a];
                const auto* bins = h_sum_bins.data() + static_cast<size_t>(m) * 256ULL;
                uint32_t chosen = 0u;
                bool found = false;
                uint32_t last_nz = 0u;
                bool has_nz = false;
                for (int b = 255; b >= 0; --b) {
                    if (bins[b].count > 0u) { last_nz = static_cast<uint32_t>(b); has_nz = true; }
                    if (!mode_topp) {
                        if (bins[b].count > 0u &&
                            out_above_cnt[m] + bins[b].count >= static_cast<uint32_t>(tgt_k[m])) {
                            chosen = static_cast<uint32_t>(b);
                            found = true;
                            break;
                        }
                        out_above_cnt[m]  += bins[b].count;
                        out_above_prob[m] += bins[b].prob_sum;
                    } else {
                        if (bins[b].count > 0u &&
                            out_above_prob[m] + bins[b].prob_sum >= tgt_p[m]) {
                            chosen = static_cast<uint32_t>(b);
                            found = true;
                            break;
                        }
                        out_above_cnt[m]  += bins[b].count;
                        out_above_prob[m] += bins[b].prob_sum;
                    }
                }
                if (!found && has_nz) chosen = last_nz;
                prefix[m] = (prefix[m] << 8) | chosen;
                if (pass == 3) {
                    out_tau[m]      = prefix[m];
                    out_bin_cnt[m]  = (found || has_nz) ? bins[chosen].count : 0u;
                    out_bin_prob[m] = (found || has_nz) ? bins[chosen].prob_sum : 0.0;
                }
            }
        }
    };

    // Step 2: Apply `top_k` first (standard HF / vLLM order: top_k -> top_p -> min_p, always keeping argmax!)
    uint8_t  act_k[kMaxVerifyRows]{};
    bool any_k = false;
    for (int i = 0; i < n_rows; ++i) {
        if (temps[i] > 1e-6f && top_ks[i] > 0 && top_ks[i] < kVocabSize) {
            act_k[i] = 1u;
            any_k = true;
        }
    }
    if (any_k) {
        uint32_t out_tau[kMaxVerifyRows]{}, above_c[kMaxVerifyRows]{}, bin_c[kMaxVerifyRows]{};
        double   above_p[kMaxVerifyRows]{}, bin_p[kMaxVerifyRows]{}, dummy_p[kMaxVerifyRows]{};
        run_radix_4pass(act_k, tau_ord, /*mode_topp=*/false, top_ks, dummy_p,
                        out_tau, above_c, above_p, bin_c, bin_p);
        for (int i = 0; i < n_rows; ++i) {
            if (!act_k[i]) continue;
            uint32_t tk = std::min(out_tau[i], gmax_ord[i]);
            if (tk > tau_ord[i]) {
                tau_ord[i] = tk;
                int rem = top_ks[i] - static_cast<int>(above_c[i]);
                tie_allow[i] = std::max(1, std::min(rem, static_cast<int>(std::max(1u, bin_c[i]))));
            }
        }
    }

    // Step 3: Apply `top_p` over the surviving set (after top_k)!
    uint8_t act_p[kMaxVerifyRows]{};
    bool any_p = false;
    for (int i = 0; i < n_rows; ++i) {
        if (temps[i] > 1e-6f && top_ps[i] > 0.0f && top_ps[i] < 1.0f) {
            act_p[i] = 1u;
            any_p = true;
        }
    }
    if (any_p) {
        CUDA_CHECK(cudaMemcpyAsync(d_samp_tau_, tau_ord, n_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
        kernels::sample_local_prob_stat(d_logits_, n_rows, v_local_, d_samp_tau_, d_samp_gmax_, d_temps_, d_samp_pstat_, stream_);
        kernels::FilterProbStat loc_ps[kMaxVerifyRows]{};
        CUDA_CHECK(cudaMemcpyAsync(loc_ps, d_samp_pstat_, n_rows * sizeof(kernels::FilterProbStat), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        double target_p[kMaxVerifyRows]{};
        if (!comm_.is_distributed()) {
            for (int i = 0; i < n_rows; ++i) {
                double one_eq = (loc_ps[i].cnt_eq > 0u) ? (loc_ps[i].prob_eq / loc_ps[i].cnt_eq) : 0.0;
                double z_surv = loc_ps[i].sum_gt + one_eq * std::min<double>(tie_allow[i], loc_ps[i].cnt_eq);
                target_p[i] = static_cast<double>(top_ps[i]) * z_surv;
            }
        } else {
            kernels::FilterProbStat all_ps[comm::kMaxWorld * kMaxVerifyRows]{};
            if (!comm_.allgather_small(loc_ps, all_ps, static_cast<size_t>(n_rows) * sizeof(kernels::FilterProbStat))) {
                die("Rank %d: sampling allgather failed", weights_.rank);
            }
            for (int i = 0; i < n_rows; ++i) {
                double s_gt = 0.0, s_eq = 0.0;
                uint32_t c_eq = 0u;
                for (int r = 0; r < comm_.world_size(); ++r) {
                    const auto& st = all_ps[r * n_rows + i];
                    s_gt += st.sum_gt;
                    s_eq += st.prob_eq;
                    c_eq += st.cnt_eq;
                }
                double one_eq = (c_eq > 0u) ? (s_eq / c_eq) : 0.0;
                double z_surv = s_gt + one_eq * std::min<double>(tie_allow[i], c_eq);
                target_p[i] = static_cast<double>(top_ps[i]) * z_surv;
            }
        }

        uint32_t out_tau[kMaxVerifyRows]{}, above_c[kMaxVerifyRows]{}, bin_c[kMaxVerifyRows]{};
        double   above_p[kMaxVerifyRows]{}, bin_p[kMaxVerifyRows]{};
        int32_t  dummy_k[kMaxVerifyRows]{};
        run_radix_4pass(act_p, tau_ord, /*mode_topp=*/true, dummy_k, target_p,
                        out_tau, above_c, above_p, bin_c, bin_p);
        for (int i = 0; i < n_rows; ++i) {
            if (!act_p[i]) continue;
            uint32_t tp = std::min(out_tau[i], gmax_ord[i]);
            double one_p = (bin_c[i] > 0u) ? (bin_p[i] / bin_c[i]) : 0.0;
            double rem_p = std::max(0.0, target_p[i] - above_p[i]);
            int need_ties = (one_p > 0.0) ? std::max(1, static_cast<int>(std::ceil(rem_p / one_p))) : 1;
            if (bin_c[i] > 0u) need_ties = std::min(need_ties, static_cast<int>(bin_c[i]));
            if (tp > tau_ord[i]) {
                tau_ord[i]   = tp;
                tie_allow[i] = need_ties;
            } else if (tp == tau_ord[i]) {
                tie_allow[i] = std::min(tie_allow[i], need_ties);
            }
        }
    }

    // Step 4: Apply `min_p` cutoff: keep tokens with p_i >= min_p * p_max <=> logit >= gmax + T * log(min_p)
    if (min_ps) {
        for (int i = 0; i < n_rows; ++i) {
            if (temps[i] > 1e-6f && min_ps[i] > 0.0f) {
                const double mp = std::min<double>(min_ps[i], 1.0);
                const float cut = static_cast<float>(static_cast<double>(gmax[i]) +
                                                     static_cast<double>(temps[i]) * std::log(mp));
                const uint32_t mp_ord = std::min(float_to_ord_host(cut), gmax_ord[i]);
                if (mp_ord > tau_ord[i]) {
                    tau_ord[i]   = mp_ord;
                    tie_allow[i] = kVocabSize; // min_p includes all ties >= cut (and always >=1 via gmax_ord clamp)
                }
            }
        }
    }

    // Step 5: Exact rank-invariant deterministic tie-break at `tau_ord` (lowest global token_id first!)
    int32_t max_tie_gid[kMaxVerifyRows]{};
    int32_t need_nth[kMaxVerifyRows]{};
    bool any_tie_cap = false;
    for (int i = 0; i < n_rows; ++i) {
        max_tie_gid[i] = INT32_MAX;
        need_nth[i]    = 0;
        if (temps[i] > 1e-6f && tie_allow[i] < kVocabSize) any_tie_cap = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_samp_tau_, tau_ord, n_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
    if (any_tie_cap) {
        kernels::sample_local_prob_stat(d_logits_, n_rows, v_local_, d_samp_tau_, d_samp_gmax_, d_temps_, d_samp_pstat_, stream_);
        kernels::FilterProbStat loc_ps[kMaxVerifyRows]{};
        CUDA_CHECK(cudaMemcpyAsync(loc_ps, d_samp_pstat_, n_rows * sizeof(kernels::FilterProbStat), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        kernels::FilterProbStat all_ps[comm::kMaxWorld * kMaxVerifyRows]{};
        if (comm_.is_distributed()) {
            if (!comm_.allgather_small(loc_ps, all_ps, static_cast<size_t>(n_rows) * sizeof(kernels::FilterProbStat))) {
                die("Rank %d: sampling allgather failed", weights_.rank);
            }
        } else {
            std::memcpy(all_ps, loc_ps, static_cast<size_t>(n_rows) * sizeof(kernels::FilterProbStat));
        }
        bool any_nth = false;
        for (int i = 0; i < n_rows; ++i) {
            if (temps[i] <= 1e-6f || tie_allow[i] >= kVocabSize) continue;
            uint32_t tot_eq = 0u, prev_eq = 0u;
            for (int r = 0; r < comm_.world_size(); ++r) {
                uint32_t ce = all_ps[r * n_rows + i].cnt_eq;
                if (r < weights_.rank) prev_eq += ce;
                tot_eq += ce;
            }
            if (static_cast<int32_t>(tot_eq) <= tie_allow[i]) continue; // all ties allowed!
            const int32_t my_eq = static_cast<int32_t>(all_ps[weights_.rank * n_rows + i].cnt_eq);
            if (static_cast<int32_t>(prev_eq) >= tie_allow[i]) {
                max_tie_gid[i] = -1;
            } else if (static_cast<int32_t>(prev_eq) + my_eq <= tie_allow[i]) {
                max_tie_gid[i] = INT32_MAX;
            } else {
                need_nth[i] = tie_allow[i] - static_cast<int32_t>(prev_eq);
                any_nth = true;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_samp_max_tie_, max_tie_gid, n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (any_nth) {
            CUDA_CHECK(cudaMemcpyAsync(d_samp_nth_, need_nth, n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            kernels::sample_find_nth_tie_gid(d_logits_, n_rows, v_local_, vocab_offset_,
                                             d_samp_tau_, d_samp_nth_, d_samp_max_tie_, stream_);
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_samp_max_tie_, max_tie_gid, n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    // Step 6: Final masked exact FP64 Philox4x32 Gumbel-Max + P2P/RoCE merge!
    kernels::sample_local_shard_masked(d_logits_, n_rows, v_local_, vocab_offset_,
                                       d_seeds_, d_steps_, d_temps_, d_samp_tau_, d_samp_max_tie_,
                                       d_cands_, stream_);
    kernels::ShardSampleCand local_c[kMaxVerifyRows]{};
    CUDA_CHECK(cudaMemcpyAsync(local_c, d_cands_, n_rows * sizeof(kernels::ShardSampleCand), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (!comm_.is_distributed()) {
        for (int i = 0; i < n_rows; ++i) h_out_tokens[i] = local_c[i].token_id;
    } else {
        kernels::ShardSampleCand all_c[comm::kMaxWorld * kMaxVerifyRows]{};
        if (!comm_.allgather_small(local_c, all_c, static_cast<size_t>(n_rows) * sizeof(kernels::ShardSampleCand))) {
            die("Rank %d: sampling allgather failed", weights_.rank);
        }
        for (int i = 0; i < n_rows; ++i) {
            kernels::ShardSampleCand best = all_c[i];
            for (int r = 1; r < comm_.world_size(); ++r) {
                const auto& cand = all_c[r * n_rows + i];
                if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
                    best = cand;
                }
            }
            h_out_tokens[i] = best.token_id;
        }
    }
}

void Engine::sample_rows(
    int n_rows,
    uint64_t seed,
    const uint64_t* steps,
    float temp,
    float top_p,
    int32_t top_k,
    int32_t* h_out_tokens,
    float min_p,
    const std::vector<kernels::PenaltyEntry>* penalties
) {
    uint64_t h_seeds[kMaxVerifyRows];
    float h_temps[kMaxVerifyRows], h_topps[kMaxVerifyRows], h_minps[kMaxVerifyRows];
    int32_t h_topks[kMaxVerifyRows];
    for (int i = 0; i < n_rows; ++i) {
        h_seeds[i] = seed;
        h_temps[i] = temp;
        h_topps[i] = top_p;
        h_topks[i] = top_k;
        h_minps[i] = min_p;
    }
    sample_rows_batch(n_rows, h_seeds, steps, h_temps, h_topps, h_topks, h_out_tokens, h_minps, penalties);
}

// ============================================================================
// Wave 5D: Production Branching Prefix Cache, Decoupled ParkedPrefixPool (128),
//          In-Flight Decode COW Sharing & Zero-Duplication Host RAM L2 Spill
// ============================================================================
void Engine::free_pool_entry(size_t idx) {
    if (idx >= parked_pool_.size()) return;
    auto& e = parked_pool_[idx];
    if (!e.in_host_ram) {
        kv_pool_.release_detached_pages(e.pages);
    } else {
        if (ram_prefix_used_bytes_ >= e.cluster_ram_bytes) ram_prefix_used_bytes_ -= e.cluster_ram_bytes;
        else ram_prefix_used_bytes_ = 0;
        e.host_spill.clear();
    }
    if (idx + 1 < parked_pool_.size()) {
        parked_pool_[idx] = std::move(parked_pool_.back());
    }
    parked_pool_.pop_back();
}

bool Engine::evict_one_host_prefix_entry(uint64_t protect_entry_id) {
    size_t best = parked_pool_.size();
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < parked_pool_.size(); ++i) {
        if (parked_pool_[i].in_host_ram && parked_pool_[i].entry_id != protect_entry_id &&
            parked_pool_[i].last_used_tick < oldest) {
            oldest = parked_pool_[i].last_used_tick;
            best = i;
        }
    }
    if (best >= parked_pool_.size()) return false;
    free_pool_entry(best);
    return true;
}

bool Engine::demote_parked_slot_to_pool(int slot_idx, bool capture_tip) {
    if (slot_idx < 0 || slot_idx >= static_cast<int>(slots_.size())) return false;
    auto& sl = slots_[slot_idx];
    if (sl.state != SlotState::Parked) return false;
    if (!cfg_.enable_prefix_reuse || kv_pool_.slot(slot_idx).seq_len <= 0) {
        kv_pool_.free_slot(slot_idx, stream_);
        dspark_.reset_slot(slot_idx);
        sl.free_vl_gpu();
        sl.vl_spans.clear();
        sl.checkpoints.clear();
        sl.tokens.clear();
        sl.state = SlotState::Free;
        sl.request_id = 0;
        return false;
    }
    // Ensure a checkpoint at exact `seq_len` exists before detaching GPU SWA ring!
    if (capture_tip) maybe_capture_checkpoint(slot_idx, /*force=*/false);
    // A stored prompt keeps ~5 MiB of host memory per checkpoint, which on a Spark is the GPU's memory too: at most 160 (~0.8 GiB)
    // across the pool, oldest prompts first out. Both ranks hold the same entries, so both drop the same ones.
    auto too_many_ckpts = [&]() {
        size_t n = sl.checkpoints.size();
        for (const auto& e : parked_pool_) n += e.checkpoints.size();
        return weights_.is_uma && n > 160;
    };
    while (parked_pool_.size() >= kMaxParkedPoolEntries || (!parked_pool_.empty() && too_many_ckpts())) {
        size_t best = parked_pool_.size();
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < parked_pool_.size(); ++i) {
            if (parked_pool_[i].entry_id == pool_protect_id_ && pool_protect_id_ != 0) continue;   // the donor of the request being admitted
            if (parked_pool_[i].last_used_tick < oldest) {
                oldest = parked_pool_[i].last_used_tick;
                best = i;
            }
        }
        if (best == parked_pool_.size()) break;   // only the donor is left: keep it for now
        free_pool_entry(best);
    }

    ParkedPrefixEntry entry{};
    entry.entry_id        = ++pool_id_counter_;
    entry.cache_salt_hash = sl.cache_salt_hash;
    entry.last_used_tick  = sl.last_used_tick;
    entry.tokens          = std::move(sl.tokens);
    entry.vl_spans        = std::move(sl.vl_spans);
    for (auto& sp : entry.vl_spans) sp.d_embeds = nullptr;
    entry.checkpoints     = std::move(sl.checkpoints);
    kv_pool_.detach_pages(slot_idx, entry.pages, entry.comp_len, entry.seq_len);
    dspark_.reset_slot(slot_idx);

    sl.tokens.clear();
    sl.vl_spans.clear();
    sl.checkpoints.clear();
    sl.state = SlotState::Free;
    sl.request_id = 0;

    parked_pool_.push_back(std::move(entry));
    return true;
}

bool Engine::evict_one_gpu_prefix_entry(int protect_slot, uint64_t protect_entry_id) {
    auto try_spill_or_free_pool = [&](size_t idx) -> bool {
        auto& e = parked_pool_[idx];
        size_t total_pages = 0;
        for (int s = 0; s < 4; ++s) total_pages += e.pages[s].size();
        const size_t need_ram = total_pages * attn::kPageSpillBytes;
        if (ram_prefix_budget_bytes_ > 0 && need_ram > 0 && need_ram <= ram_prefix_budget_bytes_) {
            const uint64_t eid = e.entry_id;
            while (ram_prefix_used_bytes_ + need_ram > ram_prefix_budget_bytes_) {
                if (!evict_one_host_prefix_entry(eid)) break;
            }
            // Re-locate `eid` after potential swap-pop in `evict_one_host_prefix_entry`!
            size_t cur = parked_pool_.size();
            for (size_t i = 0; i < parked_pool_.size(); ++i) {
                if (parked_pool_[i].entry_id == eid) { cur = i; break; }
            }
            if (cur < parked_pool_.size() && ram_prefix_used_bytes_ + need_ram <= ram_prefix_budget_bytes_) {
                auto& pe = parked_pool_[cur];
                kv_pool_.spill_detached_to_host(pe.pages, pe.host_spill, stream_);
                kv_pool_.release_detached_pages(pe.pages);
                pe.in_host_ram = true;
                pe.cluster_ram_bytes = pe.host_spill.cluster_bytes();
                ram_prefix_used_bytes_ += pe.cluster_ram_bytes;
                return true;
            }
            if (cur < parked_pool_.size()) free_pool_entry(cur);
            return true;
        }
        free_pool_entry(idx);
        return true;
    };

    // 1. Prefer evicting/spilling oldest LRU GPU-resident entry from decoupled `parked_pool_` first!
    size_t best_pool = parked_pool_.size();
    uint64_t oldest_pool = UINT64_MAX;
    for (size_t i = 0; i < parked_pool_.size(); ++i) {
        if (!parked_pool_[i].in_host_ram && parked_pool_[i].entry_id != protect_entry_id &&
            parked_pool_[i].last_used_tick < oldest_pool) {
            oldest_pool = parked_pool_[i].last_used_tick;
            best_pool = i;
        }
    }
    if (best_pool < parked_pool_.size()) {
        return try_spill_or_free_pool(best_pool);
    }

    // 2. Otherwise evict/spill oldest LRU live `SlotState::Parked` slot (other than `protect_slot`)
    int best_slot = -1;
    uint64_t oldest_slot = UINT64_MAX;
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (i != protect_slot && slots_[i].state == SlotState::Parked && slots_[i].last_used_tick < oldest_slot) {
            oldest_slot = slots_[i].last_used_tick;
            best_slot = i;
        }
    }
    if (best_slot < 0) return false;
    if (ram_prefix_budget_bytes_ > 0 && demote_parked_slot_to_pool(best_slot)) {
        return try_spill_or_free_pool(parked_pool_.size() - 1);
    }
    kv_pool_.free_slot(best_slot, stream_);
    dspark_.reset_slot(best_slot);
    slots_[best_slot].free_vl_gpu();
    slots_[best_slot].vl_spans.clear();
    slots_[best_slot].checkpoints.clear();
    slots_[best_slot].tokens.clear();
    slots_[best_slot].state = SlotState::Free;
    slots_[best_slot].request_id = 0;
    return true;
}

int Engine::allocate_slot(int protect_slot) {
    // 1. Prefer genuinely Free slot
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (slots_[i].state == SlotState::Free) return i;
    }
    // 2. Demote oldest LRU Parked slot into decoupled `parked_pool_` (0 bytes copied, keeps GPU KV hot!)
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (i != protect_slot && slots_[i].state == SlotState::Parked && slots_[i].last_used_tick < oldest) {
            oldest = slots_[i].last_used_tick;
            best = i;
        }
    }
    if (best >= 0) {
        demote_parked_slot_to_pool(best);
    }
    return best;
}

// Credit @Blackwellboy PR #49: align >=2048 chunks on Spark so trailing odd tokens never
// force the body off CE_OVERLAP + DP-Heads, aligned to 2048 so Cold and Warm multi-turn prefixes
// share identical chunk boundaries and preserve 0-ULP prefix cache parity on odd prompts!
int Engine::prefill_piece(int start_pos, int end) const {
    const int left  = end - start_pos;
    // Wave 4A: On 4x & 2x Spark Engram mode=2 (Rank 0 NVMe), a small 2048-aligned head chunk (default 6144)
    // on long cold prompts (>= 14336) lets Chunk 0's L2..L19 hide Chunk 1's L1 NVMe fetch
    // while keeping prefix-cache boundaries 100% identical across cold/warm turns!
    if (((engram_mode_ == 2 && (weights_.world_size == 4 || weights_.world_size == 2) && comm_.ring_bulk_ok()) ||
         (engram_mode_ == 1 && weights_.world_size == 1)) &&
        start_pos == 0 && left >= 16384 && max_prefill_chunk_ >= 16384) {
        const int def_hc = (weights_.world_size == 4) ? 10240 : 4096;
        static const int env_hc = []() {
            const char* e = std::getenv("DS41J_ENGRAM_HEAD_CHUNK");
            if (e && *e) {
                int v = std::atoi(e);
                return (v >= 2048) ? (v & ~2047) : 0;
            }
            return -1;
        }();
        const int head_chunk = (env_hc >= 0) ? env_hc : def_hc;
        if (head_chunk >= 2048 && left >= head_chunk + 8192) return head_chunk;
    }
    const int piece = std::min(left, max_prefill_chunk_);
    // DS41J_PF_ALIGN=16: end the last long piece at a multiple of 16 instead of 2048. Whatever is left after it (up to 2,047 tokens)
    // is read without the row split, and the last 2,541 rows go through layers 20 to 39 once more. Must match across ranks.
    const int align = prefill_align();
    return ((weights_.world_size == 4 || weights_.world_size == 2) && piece >= std::max(512, align) && comm_.ring_bulk_ok())
        ? (piece & ~(align - 1)) : piece;
}

bool Engine::ensure_kv_capacity(int slot_idx, int target_seq_len) {
    while (!kv_pool_.ensure_capacity(slot_idx, target_seq_len, stream_, &comm_)) {
        if (!evict_one_gpu_prefix_entry(slot_idx, 0ULL)) return false;
    }
    return true;
}

// Can every request in progress finish reading its prompt and write one more pass, once all parked chats are evicted?
// `extra_tokens` is a prompt about to be read outside the slots, `turns` is how many replies write one more pass first.
// Every rank holds the same pages, so every rank gets the same answer.
bool Engine::kv_pool_fits(int extra_tokens, int turns) const {
    auto pages_for = [](int len, int src) {
        return static_cast<size_t>((len / kKvCompressRatios[src] + attn::kPageEntries) / attn::kPageEntries);
    };
    // What one pass may take for each of n replies: a private copy of the last page and the new pages, for each of the 4 sources.
    // A pass writes at most 33 rows for one reply. With more replies a copy may use a reply's whole share: 80 with two on two Sparks.
    auto pass_pages = [&](int n) {
        const int rows = std::max(33, (weights_.is_uma && n > 1) ? (uma_batch_rows(weights_.world_size) + n - 1) / n : 0);
        int pages = 0;
        for (int ratio : kKvCompressRatios) pages += 1 + ((rows + ratio - 1) / ratio + attn::kPageEntries - 1) / attn::kPageEntries;
        return static_cast<size_t>(n * pages);
    };
    size_t held = 0, grow = turns > 0 ? pass_pages(turns) : 0;
    int active = 0;
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        const auto& sl = slots_[i];
        if (sl.state != SlotState::Prefill && sl.state != SlotState::Decode) continue;
        ++active;
        for (int src = 0; src < 4; ++src) {
            const size_t have = kv_pool_.slot(i).pages[src].size();
            held += have;
            if (sl.state == SlotState::Prefill) grow += std::max(have, pages_for(sl.prompt_len, src)) - have;
        }
    }
    if (extra_tokens > 0) for (int src = 0; src < 4; ++src) grow += pages_for(extra_tokens, src);
    const int forks = !weights_.is_uma ? 0 : std::min(static_cast<int>(slots_.size()) - active,
        active == 1 ? dspark::YTreeForkOut::kMaxForks : std::min(active, attn::kMaxYTreeForks));
    grow += pass_pages(active) + 8ULL * static_cast<size_t>(forks);
    const size_t total = static_cast<size_t>(kv_pool_.total_pages());
    if (held + grow <= total) return true;
    if (grow > total) return false;
    // Close to full: count pages shared between requests once.
    std::vector<bool> seen(total, false);
    held = 0;
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (slots_[i].state != SlotState::Prefill && slots_[i].state != SlotState::Decode) continue;
        for (int src = 0; src < 4; ++src) {
            for (int pid : kv_pool_.slot(i).pages[src]) {
                if (!seen[pid]) { seen[pid] = true; ++held; }
            }
        }
    }
    return held + grow <= total;
}

// The replies in progress outgrew the shared pool: end the newest one of this step as if it met the context limit,
// and park it so its pages can be evicted. The others go on.
void Engine::stop_if_pool_full(const int* slot_ids, int n, janght_token_event_t* out, size_t n_out) {
    while (!kv_pool_fits()) {
        int s = -1;
        for (int i = 0; i < n; ++i) {
            const auto& sl = slots_[slot_ids[i]];
            if (sl.state == SlotState::Decode && (s < 0 || sl.last_used_tick > slots_[s].last_used_tick)) s = slot_ids[i];
        }
        if (s < 0) return;
        for (size_t i = n_out; out && i-- > 0;) {
            if (out[i].request_id != slots_[s].request_id) continue;
            out[i].finished = 1;
            out[i].stop_reason = 2;
            break;
        }
        if (weights_.rank == 0) {
            std::fprintf(stderr, "[ds41j] KV pool full: request %llu stopped at %d tokens\n",
                         static_cast<unsigned long long>(slots_[s].request_id), kv_pool_.slot(s).seq_len);
        }
        park_or_free_slot(s, /*allow_park=*/true);
    }
}

void Engine::maybe_capture_checkpoint(int s, bool force) {
    auto& sl = slots_[s];
    const int cur_len = kv_pool_.slot(s).seq_len;
    if (cur_len <= 0) return;
    // PR #37/#38 (credit @Blackwellboy): with exact turns, written-word points are never read back.
    if (exact_turns() && sl.read_by(cur_len) == 2) return;
    if (!force && !sl.checkpoints.empty() && sl.checkpoints.back().seq_len == cur_len) return;
    // A parked slot can inherit shorter prefixes after its own endpoint.
    if (!force && sl.state == SlotState::Parked) {
        for (const auto& ck : sl.checkpoints)
            if (ck.seq_len == cur_len && ck.read_by == sl.read_by(cur_len)) return;
    }
    // Bound checkpoints per slot to <= 24 (~120 MiB host RAM max) by thinning intermediate ones
    if (sl.checkpoints.size() >= 24) {
        sl.checkpoints.erase(sl.checkpoints.begin() + 1);
    }
    attn::KvCheckpoint ck{};
    kv_pool_.capture_checkpoint(s, ck, stream_);
    ck.read_by = sl.read_by(ck.seq_len);
    ck.cut = sl.cut;
    sl.checkpoints.push_back(std::move(ck));
}

void Engine::count_checkpoints() {
    size_t n = 0;
    for (const auto& x : slots_) n += x.checkpoints.size();
    for (const auto& e : parked_pool_) n += e.checkpoints.size();
    saved_points_.store(n);
}

// PR #38 + PR #53 (credit @Blackwellboy): Keep total host checkpoints under ckpt_max across all chats.
void Engine::trim_checkpoints() {
    const size_t most = ckpt_max(weights_.is_uma);
    count_checkpoints();
    while (saved_points_.load() > most) {
        std::vector<attn::KvCheckpoint>* best = nullptr;
        uint64_t oldest = UINT64_MAX;
        auto look = [&](std::vector<attn::KvCheckpoint>& c, uint64_t tick) {
            if (c.size() > 2 && tick < oldest) { oldest = tick; best = &c; }
        };
        for (auto& e : parked_pool_) look(e.checkpoints, e.last_used_tick);
        for (auto& x : slots_) look(x.checkpoints, x.last_used_tick);
        if (best) {
            std::sort(best->begin(), best->end(), [](const auto& a, const auto& b) { return a.seq_len < b.seq_len; });
            best->erase(best->begin() + 1);
        } else if (!parked_pool_.empty()) {
            size_t bi = 0;
            for (size_t i = 1; i < parked_pool_.size(); ++i)
                if (parked_pool_[i].last_used_tick < parked_pool_[bi].last_used_tick) bi = i;
            free_pool_entry(bi);
        } else {
            if (weights_.world_size != 4) break;
            int requested = 0;
            for (auto& x : slots_) {
                if (x.checkpoints.empty()) continue;
                if (!best || x.checkpoints.size() > best->size() ||
                    (x.checkpoints.size() == best->size() && x.last_used_tick < oldest)) {
                    best = &x.checkpoints;
                    requested = x.cache_breakpoint;
                    oldest = x.last_used_tick;
                }
            }
            if (!best) break;
            auto victim = std::min_element(best->begin(), best->end(),
                [](const auto& a, const auto& b) { return a.seq_len < b.seq_len; });
            if (most == 1 && best->size() == 2 && requested > 0 && victim->seq_len == requested) {
                victim = (victim == best->begin()) ? (victim + 1) : best->begin();
            }
            best->erase(victim);
        }
        count_checkpoints();
    }
}

void Engine::park_or_free_slot(int s, bool allow_park) {
    auto& sl = slots_[s];
    sl.has_logit_mask = false;
    sl.mask_cb = nullptr;
    sl.mask_ctx = nullptr;
    sl.free_vl_gpu();
    sl.sam.release(); // PR #38 (credit @Blackwellboy): free hash-table storage on finish
    if (allow_park && !sl.bypass_cache && cfg_.enable_prefix_reuse && kv_pool_.slot(s).seq_len > 0) {
        // Prefill saved the prompt end. The first output is still pending in KV.
        const bool first_pending = sl.generated == 1 && kv_pool_.slot(s).seq_len == sl.prompt_len;
        maybe_capture_checkpoint(s, /*force=*/!first_pending);
        sl.state = SlotState::Parked;
        sl.last_used_tick = ++tick_counter_;
        sl.request_id = 0;

        auto vl_subset = [](const std::vector<VlSpanMeta>& old_v, const std::vector<VlSpanMeta>& new_v) -> bool {
            if (old_v.size() > new_v.size()) return false;
            for (const auto& osp : old_v) {
                bool found = false;
                for (const auto& nsp : new_v) {
                    if (nsp.span_start == osp.span_start && nsp.span_len == osp.span_len &&
                        nsp.content_hash == osp.content_hash) {
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        };

        // Saved points read another way (long vs short routine) cannot be handed to this slot.
        auto all_compatible = [&](const std::vector<attn::KvCheckpoint>& cks) {
            for (const auto& ck : cks) if (ck.read_by != 2 && ck.read_by != sl.read_by(0)) return false;
            return true;
        };

        // ParkedSlotPrefixManager: automatic prefix subsumption eviction across BOTH live Parked slots
        // AND decoupled `parked_pool_`!
        const int my_len = kv_pool_.slot(s).seq_len;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (i == s || slots_[i].state != SlotState::Parked) continue;
            auto& old = slots_[i];
            if (old.cache_salt_hash != sl.cache_salt_hash) continue;
            const int old_len = kv_pool_.slot(i).seq_len;
            if (old_len <= 0 || old_len > my_len) continue;
            if (static_cast<int>(old.tokens.size()) < old_len ||
                static_cast<int>(sl.tokens.size()) < old_len) continue;
            if (std::memcmp(old.tokens.data(), sl.tokens.data(), static_cast<size_t>(old_len) * sizeof(int32_t)) != 0) {
                continue;
            }
            if (!vl_subset(old.vl_spans, sl.vl_spans) || !vl_subset(sl.vl_spans, old.vl_spans)) continue;
            // A saved point read another way cannot move into this slot: keep the old entry rather than lose it.
            if (!all_compatible(old.checkpoints)) continue;
            for (auto& ck : old.checkpoints) {
                if (ck.seq_len < my_len && sl.checkpoints.size() < 24) {
                    bool dup = false;
                    for (const auto& e : sl.checkpoints) if (e.seq_len == ck.seq_len) { dup = true; break; }
                    if (!dup) sl.checkpoints.push_back(std::move(ck));
                }
            }
            kv_pool_.free_slot(i, stream_);
            dspark_.reset_slot(i);
            old.free_vl_gpu();
            old.vl_spans.clear();
            old.checkpoints.clear();
            old.tokens.clear();
            old.state = SlotState::Free;
            old.request_id = 0;
        }

        // Also subsume strict prefixes inside decoupled `parked_pool_`!
        for (size_t pi = 0; pi < parked_pool_.size(); ) {
            auto& pe = parked_pool_[pi];
            if (pe.cache_salt_hash == sl.cache_salt_hash &&
                pe.seq_len > 0 && pe.seq_len <= my_len &&
                static_cast<int>(pe.tokens.size()) >= pe.seq_len &&
                static_cast<int>(sl.tokens.size()) >= pe.seq_len &&
                std::memcmp(pe.tokens.data(), sl.tokens.data(), static_cast<size_t>(pe.seq_len) * sizeof(int32_t)) == 0 &&
                vl_subset(pe.vl_spans, sl.vl_spans) && vl_subset(sl.vl_spans, pe.vl_spans) && all_compatible(pe.checkpoints)) {
                for (auto& ck : pe.checkpoints) {
                    if (ck.seq_len < my_len && sl.checkpoints.size() < 24) {
                        bool dup = false;
                        for (const auto& e : sl.checkpoints) if (e.seq_len == ck.seq_len) { dup = true; break; }
                        if (!dup) sl.checkpoints.push_back(std::move(ck));
                    }
                }
                free_pool_entry(pi);
            } else {
                ++pi;
            }
        }
    } else {
        kv_pool_.free_slot(s, stream_);
        dspark_.reset_slot(s);
        sl.vl_spans.clear();
        sl.checkpoints.clear();
        sl.tokens.clear();
        sl.state = SlotState::Free;
        sl.request_id = 0;
    }
    trim_checkpoints();
}

// ============================================================================
// Submit / Cancel / AbortAll / Step / PromptLogprobs / Health
// ============================================================================
janght_rc_t Engine::submit_impl(
    const EngineReqParams& params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const EngineSubmitOpts& opts,
    const EngineSamplingExt& samp_ext,
    const std::vector<VlSpanMeta>& vl_metas,
    uint32_t* out_cached_tokens
) {
    auto reject = [&](janght_rc_t code) {
        for (const auto& image : vl_metas) if (image.d_embeds) cudaFree(image.d_embeds);
        return code;
    };
    if (!initialized_ || !prompt_tokens || prompt_len == 0) return reject(JANGHT_ERR_BAD_ARG);
    if (prompt_len > cfg_.max_ctx_len) {
        std::fprintf(stderr, "[ds41j] Warning: prompt_len=%zu exceeds max_model_len=%u\n", prompt_len, cfg_.max_ctx_len);
        return reject(JANGHT_ERR_BAD_ARG);
    }

    enum class MatchKind : uint8_t { None = 0, LiveParkedAdopt, LiveSlotCkpt, PoolGpu, PoolHost };
    MatchKind best_kind = MatchKind::None;
    int best_src = -1;
    uint64_t best_entry_id = 0;
    int best_reuse_len = 0;
    int best_ckpt_idx = -1;

    auto find_hash_at = [](const std::vector<VlSpanMeta>& v, int pos) -> uint64_t {
        for (const auto& sp : v) {
            if (pos >= static_cast<int>(sp.span_start) && pos < static_cast<int>(sp.span_start + sp.span_len)) {
                return sp.content_hash;
            }
        }
        return 0ULL;
    };
    auto compute_raw_match = [&](const std::vector<int32_t>& cand_toks,
                                 const std::vector<VlSpanMeta>& cand_vl) -> int {
        const int max_cmp = static_cast<int>(std::min<size_t>(cand_toks.size(), prompt_len));
        int match = 0;
        while (match < max_cmp && cand_toks[match] == prompt_tokens[match]) ++match;
        if (match <= 0) return 0;
        if (!cand_vl.empty() || !vl_metas.empty()) {
            for (int p = 0; p < match; ++p) {
                if (prompt_tokens[p] == kImageTokenId ||
                    find_hash_at(cand_vl, p) != find_hash_at(vl_metas, p)) {
                    if (find_hash_at(cand_vl, p) != find_hash_at(vl_metas, p)) {
                        match = p;
                        break;
                    }
                }
            }
        }
        return match;
    };

    const bool bypass_cache = (opts.bypass_cache != 0);
    const int plen_i = static_cast<int>(prompt_len);
    if (!bypass_cache && cfg_.enable_prefix_reuse && prompt_len >= 2) {
        // 1. Scan live `SlotState::Parked` (adopt + checkpoints) AND in-flight `Decode`/`Prefill` (COW checkpoints!)
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            const auto& ps = slots_[i];
            if (ps.state == SlotState::Free) continue;
            if (ps.bypass_cache) continue;
            if (ps.cache_salt_hash != opts.cache_salt_hash) continue;
            const int raw_match = compute_raw_match(ps.tokens, ps.vl_spans);
            if (raw_match <= 0) continue;
            const int limit = std::min(raw_match, plen_i - 1);

            if (ps.state == SlotState::Parked) {
                const int parked_len = kv_pool_.slot(i).seq_len;
                // Prefer zero-copy `adopt_slot` strictly on ties (`>=`)!
                if (parked_len > 0 && parked_len <= limit && may_reuse(ps.read_by(parked_len), prompt_len) &&
                    (!ps.cut || cut_ok(parked_len, prompt_len, static_cast<int>(opts.cache_breakpoint))) &&
                    (parked_len > best_reuse_len ||
                     (parked_len == best_reuse_len && best_kind != MatchKind::LiveParkedAdopt))) {
                    best_kind = MatchKind::LiveParkedAdopt;
                    best_reuse_len = parked_len;
                    best_src = i;
                    best_ckpt_idx = -1;
                }
            }
            // Check exact SWA+carry checkpoints (valid for Parked AND in-flight Decode/Prefill slots via COW!)
            // Also allow exact 100% prompt replay (`clen == plen_i`) when `final_norm_h_host` was captured!
            for (int ci = 0; ci < static_cast<int>(ps.checkpoints.size()); ++ci) {
                const auto& ck = ps.checkpoints[ci];
                const int clen = ck.seq_len;
                const bool exact_ok = (raw_match == plen_i && clen == plen_i && !ck.final_norm_h_host.empty());
                if (clen > 0 && (clen <= limit || exact_ok) && may_reuse(ck.read_by, prompt_len) &&
                    (!ck.cut || cut_ok(clen, prompt_len, static_cast<int>(opts.cache_breakpoint)))) {
                    const bool adopt_exact = exact_ok && ps.state == SlotState::Parked && kv_pool_.slot(i).seq_len == plen_i;
                    if (clen > best_reuse_len || (adopt_exact && clen == best_reuse_len && best_kind != MatchKind::LiveParkedAdopt)) {
                        best_kind = adopt_exact ? MatchKind::LiveParkedAdopt : MatchKind::LiveSlotCkpt;
                        best_reuse_len = clen;
                        best_src = i;
                        best_ckpt_idx = ci;
                    }
                }
            }
        }

        // 2. Scan decoupled `parked_pool_` (GPU-resident AND Host RAM L2 spilled entries!)
        for (size_t pi = 0; pi < parked_pool_.size(); ++pi) {
            const auto& pe = parked_pool_[pi];
            if (pe.cache_salt_hash != opts.cache_salt_hash) continue;
            const int raw_match = compute_raw_match(pe.tokens, pe.vl_spans);
            if (raw_match <= 0) continue;
            const int limit = std::min(raw_match, plen_i - 1);
            const MatchKind cand_kind = pe.in_host_ram ? MatchKind::PoolHost : MatchKind::PoolGpu;
            for (int ci = 0; ci < static_cast<int>(pe.checkpoints.size()); ++ci) {
                const auto& ck = pe.checkpoints[ci];
                const int clen = ck.seq_len;
                const bool exact_ok = (raw_match == plen_i && clen == plen_i && !ck.final_norm_h_host.empty());
                if (clen <= 0 || (clen > limit && !exact_ok) || !may_reuse(ck.read_by, prompt_len) ||
                    (ck.cut && !cut_ok(clen, prompt_len, static_cast<int>(opts.cache_breakpoint)))) continue;
                bool better = (clen > best_reuse_len) ||
                              (clen == best_reuse_len && cand_kind == MatchKind::PoolGpu && best_kind == MatchKind::PoolHost);
                if (better) {
                    best_kind = cand_kind;
                    best_reuse_len = clen;
                    best_entry_id = pe.entry_id;
                    best_ckpt_idx = ci;
                    best_src = -1;
                }
            }
        }
    }

    // ParkedSlotPrefixManager: Zero-Duplication In-Place Slot Adoption (`adopt_slot`)!
    const bool can_adopt = (best_kind == MatchKind::LiveParkedAdopt &&
                            best_src >= 0 && best_reuse_len > 0 &&
                            best_reuse_len == kv_pool_.slot(best_src).seq_len);
    const int protect_slot = (best_kind == MatchKind::LiveSlotCkpt) ? best_src : -1;
    // The pool entry chosen as the donor must survive the demotion that frees a slot for this request.
    pool_protect_id_ = (best_kind == MatchKind::PoolGpu || best_kind == MatchKind::PoolHost) ? best_entry_id : 0;
    int dst = can_adopt ? best_src : allocate_slot(protect_slot);
    pool_protect_id_ = 0;
    if (dst < 0 && protect_slot >= 0 && slots_[protect_slot].state == SlotState::Parked) {
        // PR #38 (credit @Blackwellboy): demote donor slot into pool when only donor's slot is left (e.g. max_slots=1 + exact turns).
        const bool moved = demote_parked_slot_to_pool(protect_slot, /*capture_tip=*/false);
        best_kind = MatchKind::None;
        best_src = -1;
        best_ckpt_idx = -1;
        if (moved) {
            const auto& pe = parked_pool_.back();
            for (int ci = 0; ci < static_cast<int>(pe.checkpoints.size()); ++ci) {
                if (pe.checkpoints[ci].seq_len == best_reuse_len && may_reuse(pe.checkpoints[ci].read_by, prompt_len)) {
                    best_kind = MatchKind::PoolGpu;
                    best_entry_id = pe.entry_id;
                    best_ckpt_idx = ci;
                }
            }
        }
        if (best_kind == MatchKind::None) best_reuse_len = 0;
        pool_protect_id_ = (best_kind == MatchKind::PoolGpu) ? best_entry_id : 0;
        dst = allocate_slot(-1);
        pool_protect_id_ = 0;
    }
    if (dst < 0) return reject(JANGHT_ERR_BUSY);

    auto& sl = slots_[dst];
    // Snapshot adopted parked slot metadata so a BUSY / INTERNAL rejection restores the
    // parked chat verbatim instead of re-parking with the rejected request's tokens/flags.
    struct AdoptedMeta {
        bool valid = false;
        uint64_t cache_salt_hash = 0;
        uint64_t last_used_tick = 0;
        bool bypass_cache = false;
        int cache_breakpoint = 0;
        std::vector<int32_t> tokens;
        std::vector<VlSpanMeta> vl_spans;
        int prompt_len = 0;
        bool short_read = false;
        bool mixed = false;
        bool cut = false;
    } saved_adopted;
    if (can_adopt) {
        saved_adopted.valid = true;
        saved_adopted.cache_salt_hash = sl.cache_salt_hash;
        saved_adopted.last_used_tick = sl.last_used_tick;
        saved_adopted.bypass_cache = sl.bypass_cache;
        saved_adopted.cache_breakpoint = sl.cache_breakpoint;
        saved_adopted.tokens = sl.tokens;
        saved_adopted.vl_spans = sl.vl_spans;
        saved_adopted.prompt_len = sl.prompt_len;
        saved_adopted.short_read = sl.short_read;
        saved_adopted.mixed = sl.mixed;
        saved_adopted.cut = sl.cut;
    }
    auto restore_or_free_rejected = [&]() {
        if (saved_adopted.valid) {
            sl.free_vl_gpu();
            sl.state = SlotState::Parked;
            sl.request_id = 0;
            sl.cache_salt_hash = saved_adopted.cache_salt_hash;
            sl.last_used_tick = saved_adopted.last_used_tick;
            sl.bypass_cache = saved_adopted.bypass_cache;
            sl.cache_breakpoint = saved_adopted.cache_breakpoint;
            sl.tokens = std::move(saved_adopted.tokens);
            sl.vl_spans = std::move(saved_adopted.vl_spans);
            sl.prompt_len = saved_adopted.prompt_len;
            sl.short_read = saved_adopted.short_read;
            sl.mixed = saved_adopted.mixed;
            sl.cut = saved_adopted.cut;
            sl.prefill_done = kv_pool_.slot(dst).seq_len;
            sl.generated = 0;
            sl.exact_replay_h.clear();
        } else {
            park_or_free_slot(dst, /*allow_park=*/false);
        }
        if (out_cached_tokens) *out_cached_tokens = 0;
    };
    const bool from_mixed = can_adopt && sl.read_by(best_reuse_len) == 2;
    sl.state = SlotState::Prefill;
    sl.request_id = params.request_id;
    sl.cache_salt_hash = opts.cache_salt_hash;
    sl.last_used_tick = ++tick_counter_;
    sl.admitted_tick = sl.last_used_tick;
    sl.params = params;
    sl.samp_ext = samp_ext;
    if (sl.samp_ext.repetition_penalty <= 0.0f) sl.samp_ext.repetition_penalty = 1.0f;
    sl.all_tok_cnt.clear();
    sl.gen_tok_cnt.clear();
    if (sl.samp_ext.repetition_penalty != 1.0f) {
        for (size_t i = 0; i < prompt_len; ++i) sl.all_tok_cnt[prompt_tokens[i]]++;
    }
    sl.ignore_eos = (opts.ignore_eos != 0);
    sl.bypass_cache = bypass_cache;
    sl.cache_breakpoint = (opts.cache_breakpoint > 0 && opts.cache_breakpoint < prompt_len)
                              ? static_cast<int>(opts.cache_breakpoint) : 0;
    sl.last_ckpt_gen = 0;
    sl.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
    sl.think_loop.begin(prompt_tokens, prompt_len, loop_guard_enabled_);
    sl.think_off = false;
    for (size_t i = prompt_len; i-- > 0 && i + 3 >= prompt_len;)
        if (prompt_tokens[i] == ThinkLoopGuard::kThinkEnd) sl.think_off = true;
    sl.prompt_len = static_cast<int>(prompt_len);
    sl.short_read = short_prompt(prompt_len);
    sl.mixed = from_mixed;
    sl.cut = false;
    sl.prefill_done = 0;
    sl.generated = 0;
    sl.pending_tok = -1;
    sl.exact_replay_h.clear();
    sl.free_vl_gpu();
    sl.vl_spans = vl_metas;
    if (!can_adopt) sl.checkpoints.clear();
    sl.sam.reset();
    if (cfg_.enable_sam_draft) sl.sam.feed(prompt_tokens, static_cast<int>(prompt_len));
    sl.adapt.reset(weights_.world_size, weights_.is_uma);
    sl.has_logit_mask = false;
    sl.mask_cb = nullptr;
    sl.mask_ctx = nullptr;

    int cached = 0;
    if (can_adopt) {
        cached = best_reuse_len;
        sl.prefill_done = cached;
        if (cached == plen_i && best_ckpt_idx >= 0 && best_ckpt_idx < static_cast<int>(sl.checkpoints.size())) {
            const auto& ck = sl.checkpoints[best_ckpt_idx];
            sl.exact_replay_h = ck.final_norm_h_host;
            dspark_.restore_slot_host(dst, ck.dspark_win_host, ck.dspark_win_last_pos, ck.dspark_win_valid, stream_);
        }
        prefix_cache_hits_.fetch_add(1);
    } else if (best_kind == MatchKind::LiveSlotCkpt && best_src >= 0 && best_ckpt_idx >= 0) {
        const auto& ck = slots_[best_src].checkpoints[best_ckpt_idx];
        bool ok = kv_pool_.fork_from_checkpoint(best_src, dst, ck, stream_);
        if (ok) {
            cached = best_reuse_len;
            sl.mixed = ck.read_by == 2;
            sl.prefill_done = cached;
            if (cached == plen_i && !ck.final_norm_h_host.empty()) {
                sl.exact_replay_h = ck.final_norm_h_host;
                dspark_.restore_slot_host(dst, ck.dspark_win_host, ck.dspark_win_last_pos, ck.dspark_win_valid, stream_);
            } else {
                dspark_.reset_slot(dst);
            }
            slots_[best_src].last_used_tick = ++tick_counter_;
            prefix_cache_hits_.fetch_add(1);
        } else {
            dspark_.reset_slot(dst);
        }
    } else if ((best_kind == MatchKind::PoolGpu || best_kind == MatchKind::PoolHost) && best_entry_id != 0) {
        auto find_entry = [&](uint64_t eid) -> size_t {
            for (size_t i = 0; i < parked_pool_.size(); ++i) {
                if (parked_pool_[i].entry_id == eid) return i;
            }
            return parked_pool_.size();
        };
        size_t pi = find_entry(best_entry_id);
        bool ok = false;
        if (pi < parked_pool_.size() && best_ckpt_idx >= 0 &&
            best_ckpt_idx < static_cast<int>(parked_pool_[pi].checkpoints.size())) {
            if (!parked_pool_[pi].in_host_ram) {
                ok = kv_pool_.fork_from_detached(dst, parked_pool_[pi].pages,
                                                 parked_pool_[pi].checkpoints[best_ckpt_idx], stream_);
            } else {
                // Ensure sufficient free GPU pages on every exact owner rank before Host RAM L2 restore!
                while (pi < parked_pool_.size() &&
                       !kv_pool_.can_restore_from_host(parked_pool_[pi].host_spill,
                                                       parked_pool_[pi].checkpoints[best_ckpt_idx])) {
                    if (!evict_one_gpu_prefix_entry(dst, best_entry_id)) break;
                    pi = find_entry(best_entry_id);
                }
                if (pi < parked_pool_.size()) {
                    ok = kv_pool_.restore_from_host(dst, parked_pool_[pi].host_spill,
                                                    parked_pool_[pi].checkpoints[best_ckpt_idx], stream_, &comm_);
                }
            }
            if (ok && pi < parked_pool_.size()) {
                const auto& ck = parked_pool_[pi].checkpoints[best_ckpt_idx];
                sl.mixed = ck.read_by == 2;
                if (best_reuse_len == plen_i && !ck.final_norm_h_host.empty()) {
                    sl.exact_replay_h = ck.final_norm_h_host;
                    dspark_.restore_slot_host(dst, ck.dspark_win_host, ck.dspark_win_last_pos, ck.dspark_win_valid, stream_);
                } else {
                    dspark_.reset_slot(dst);
                }
                parked_pool_[pi].last_used_tick = ++tick_counter_;
            } else {
                dspark_.reset_slot(dst);
            }
        } else {
            dspark_.reset_slot(dst);
        }
        if (ok) {
            cached = best_reuse_len;
            sl.prefill_done = cached;
            prefix_cache_hits_.fetch_add(1);
        }
    }
    if (cached == 0) {
        kv_pool_.free_slot(dst, stream_);
        dspark_.reset_slot(dst);
        prefix_cache_misses_.fetch_add(1);
    }
    if (!kv_pool_fits()) {
        // Reading this prompt would run the shared pool dry under the requests in progress.
        restore_or_free_rejected();
        return JANGHT_ERR_BUSY;
    }
    for (const auto& image : sl.vl_spans) {
        if (!image.d_embeds && uint64_t(image.span_start) + image.span_len > uint64_t(cached)) {
            restore_or_free_rejected();
            return JANGHT_ERR_INTERNAL;
        }
    }
    if (weights_.is_uma && dspark_.hfd_active()) {
        if (!can_adopt) {
            dspark_.reset_hfd_slot(dst, stream_);
            if (cached > 0) {
                const int p_len = std::min(cached, std::min(max_prefill_chunk_, 4096));
                const int p_off = cached - p_len;
                CUDA_CHECK(cudaMemcpyAsync(d_tokens_, prompt_tokens + p_off,
                                           static_cast<size_t>(p_len) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                dspark_.prime_hfd_prompt(dst, d_tokens_, p_len, stream_);
            }
        }
    }
    if (sl.cache_breakpoint > 0 && sl.cache_breakpoint <= cached + 16) {
        sl.cache_breakpoint = 0; // Already covered by prefix cache hit (avoid tiny 1-token EOS split!)
    }

    if (out_cached_tokens) *out_cached_tokens = static_cast<uint32_t>(cached);
    return JANGHT_OK;
}

janght_rc_t Engine::submit(const janght_request_t& req, uint32_t* out_cached_tokens) {
    if (req.reserved_flags[0] != 0u) return JANGHT_ERR_BAD_ARG;
    EngineReqParams p{};
    p.request_id = req.request_id;
    p.seed = req.seed;
    p.temperature = req.temperature;
    p.top_p = req.top_p;
    p.top_k = req.top_k;
    p.max_tokens = req.max_tokens;
    p.reasoning_effort = req.reasoning_effort;
    p.thinking_mode = req.thinking_enabled;

    EngineSubmitOpts opts{};
    opts.cache_salt_hash = req.cache_salt_hash;
    opts.ignore_eos = req.ignore_eos;
    opts.bypass_cache = req.bypass_cache;
    opts.cache_breakpoint = req.cache_breakpoint;

    EngineSamplingExt sext{};
    sext.min_p = req.min_p;
    sext.repetition_penalty = req.repetition_penalty;
    sext.presence_penalty = req.presence_penalty;
    sext.frequency_penalty = req.frequency_penalty;

    return submit_ex(p, req.prompt_tokens, req.prompt_len, &opts, req.images, req.num_images, out_cached_tokens, &sext);
}

janght_rc_t Engine::submit_constrained(
    const janght_request_t& req,
    janght_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    uint32_t* out_cached_tokens
) {
    janght_rc_t rc = submit(req, out_cached_tokens);
    if (rc != JANGHT_OK || !mask_cb) return rc;
    std::lock_guard<std::mutex> lk(api_mu_);
    for (auto& sl : slots_) {
        if (sl.state != SlotState::Free && sl.state != SlotState::Parked && sl.request_id == req.request_id) {
            sl.has_logit_mask = true;
            sl.mask_cb = mask_cb;
            sl.mask_ctx = mask_ctx;
            break;
        }
    }
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::SetLogitMask);
        sync_ctrl(&op, sizeof(op));
        uint64_t rid = req.request_id;
        sync_ctrl(&rid, sizeof(rid));
    }
    return JANGHT_OK;
}

janght_rc_t Engine::submit_ex(
    const EngineReqParams& params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const EngineSubmitOpts* opts,
    const janght_image_t* images,
    size_t num_images,
    uint32_t* out_cached_tokens,
    const EngineSamplingExt* sampling_ext
) {
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    if (weights_.rank == 0 && table_status_ != JANGHT_OK) return table_status_;
    CUDA_CHECK(cudaSetDevice(device_id_));
    EngineSubmitOpts sopts{};
    if (opts) sopts = *opts;
    EngineSamplingExt sext{0.0f, 1.0f, 0.0f, 0.0f};
    if (sampling_ext) {
        sext = *sampling_ext;
        if (sext.repetition_penalty <= 0.0f) sext.repetition_penalty = 1.0f;
    }

    // Hash Vision images on CPU first (<10 us) and skip 32-layer ViT encode for spans already
    // covered by an exact ParkedSlotPrefixManager hit -> 0.00 ms VL encode on multi-turn continuations!
    std::vector<VlSpanMeta> vl_metas;
    if (num_images > 0 && images != nullptr) {
        if (!weights_.vision.valid) {
            std::fprintf(stderr, "[ds41j] Vision request received but --vision not enabled or no vision weights!\n");
            return JANGHT_ERR_BAD_ARG;
        }
        vl_metas.resize(num_images);
        for (size_t i = 0; i < num_images; ++i) {
            const auto& im = images[i];
            vl_metas[i].span_start = im.span_start;
            vl_metas[i].span_len   = im.span_len;
            vl_metas[i].content_hash = hash_f32_patches(im.patches_f32, static_cast<size_t>(im.vit_h) * im.vit_w * kVisionPatchDim,
                                                        im.vit_h, im.vit_w);
            vl_metas[i].d_embeds = nullptr;
        }

        // Probe expected prefix reuse length using content hashes BEFORE running ViT
        int expected_cached = 0;
        if (sopts.bypass_cache == 0 && cfg_.enable_prefix_reuse && prompt_len >= 2) {
            auto find_hash_at = [](const std::vector<VlSpanMeta>& v, int pos) -> uint64_t {
                for (const auto& sp : v) {
                    if (pos >= static_cast<int>(sp.span_start) && pos < static_cast<int>(sp.span_start + sp.span_len)) {
                        return sp.content_hash;
                    }
                }
                return 0ULL;
            };
            auto probe_cand = [&](const std::vector<int32_t>& ctoks, const std::vector<VlSpanMeta>& cvl,
                                  int full_len, int full_by, bool cut, const std::vector<attn::KvCheckpoint>& cks) {
                const int max_cmp = static_cast<int>(std::min<size_t>(ctoks.size(), prompt_len));
                int match = 0;
                while (match < max_cmp && ctoks[match] == prompt_tokens[match]) ++match;
                for (int p = 0; p < match; ++p) {
                    if (find_hash_at(cvl, p) != find_hash_at(vl_metas, p)) {
                        match = p;
                        break;
                    }
                }
                const int limit = std::min(match, static_cast<int>(prompt_len) - 1);
                if (full_len > 0 && full_len <= limit && full_len > expected_cached && may_reuse(full_by, prompt_len) &&
                    (!cut || cut_ok(full_len, prompt_len, static_cast<int>(sopts.cache_breakpoint)))) expected_cached = full_len;
                for (const auto& ck : cks) {
                    if (ck.seq_len > 0 && ck.seq_len <= limit && ck.seq_len > expected_cached && may_reuse(ck.read_by, prompt_len) &&
                        (!ck.cut || cut_ok(ck.seq_len, prompt_len, static_cast<int>(sopts.cache_breakpoint)))) expected_cached = ck.seq_len;
                }
            };
            for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
                const auto& ps = slots_[i];
                if (ps.state == SlotState::Free || ps.bypass_cache || ps.cache_salt_hash != sopts.cache_salt_hash) continue;
                int full_len = (ps.state == SlotState::Parked) ? kv_pool_.slot(i).seq_len : 0;
                probe_cand(ps.tokens, ps.vl_spans, full_len, ps.read_by(full_len), ps.cut, ps.checkpoints);
            }
            for (const auto& pe : parked_pool_) {
                if (pe.in_host_ram || pe.cache_salt_hash != sopts.cache_salt_hash) continue;
                probe_cand(pe.tokens, pe.vl_spans, 0, 0, false, pe.checkpoints);
            }
        }

        for (size_t i = 0; i < num_images; ++i) {
            const auto& im = images[i];
            if (static_cast<int>(im.span_start + im.span_len) <= expected_cached) {
                continue; // 100% covered by Prefix Cache -> skip ViT encode & PCIe broadcast!
            }
            CUDA_CHECK(cudaMalloc(&vl_metas[i].d_embeds, static_cast<size_t>(im.span_len) * kHiddenSize * sizeof(__nv_bfloat16)));
            if (!vision::encode_image_1214(weights_.vision, mws_.lt_handle, im.patches_f32,
                                           static_cast<int>(im.vit_h), static_cast<int>(im.vit_w),
                                           vl_metas[i].d_embeds, stream_)) {
                for (auto& m : vl_metas) if (m.d_embeds) cudaFree(m.d_embeds);
                return JANGHT_ERR_INTERNAL;
            }
        }
    }

    // Broadcast Submit + tokens + uncached encoded VL spans to peer ranks!
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::Submit);
        sync_ctrl(&op, sizeof(op));
        sync_ctrl(const_cast<EngineReqParams*>(&params), sizeof(params));
        sync_ctrl(&sopts, sizeof(sopts));
        sync_ctrl(&sext, sizeof(sext));
        uint64_t plen = static_cast<uint64_t>(prompt_len);
        sync_ctrl(&plen, sizeof(plen));
        sync_ctrl(const_cast<int32_t*>(prompt_tokens), prompt_len * sizeof(int32_t));
        uint32_t nimg = static_cast<uint32_t>(vl_metas.size());
        sync_ctrl(&nimg, sizeof(nimg));
        for (auto& vm : vl_metas) {
            struct VlHdr { uint32_t s, l, has_emb; uint64_t h; } vh{
                vm.span_start, vm.span_len, vm.d_embeds ? 1u : 0u, vm.content_hash};
            sync_ctrl(&vh, sizeof(vh));
            if (vm.d_embeds) {
                comm_.bcast_bf16_from_r0(vm.d_embeds, static_cast<size_t>(vm.span_len) * kHiddenSize, stream_);
            }
        }
    }

    return submit_impl(params, prompt_tokens, prompt_len, sopts, sext, vl_metas, out_cached_tokens);
}

janght_rc_t Engine::cancel_impl(uint64_t request_id) {
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if ((slots_[i].state == SlotState::Prefill || slots_[i].state == SlotState::Decode) &&
            slots_[i].request_id == request_id) {
            if (next_l1_prefetched_ && next_l1_slot_ == i) {
                engram_.wait_prefetch(0);
                next_l1_prefetched_ = false;
            }
            if (next_l1_hint_ready_ && next_l1_hint_slot_ == i) {
                next_l1_hint_ready_ = false;
            }
            slots_[i].cut = slots_[i].state == SlotState::Prefill;
            park_or_free_slot(i, /*allow_park=*/true);
            return JANGHT_OK;
        }
    }
    return JANGHT_ERR_MISSING;
}

janght_rc_t Engine::cancel(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    CUDA_CHECK(cudaSetDevice(device_id_));
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::Cancel);
        sync_ctrl(&op, sizeof(op));
        sync_ctrl(&request_id, sizeof(request_id));
    }
    return cancel_impl(request_id);
}

janght_rc_t Engine::abort_all_impl() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (next_l1_prefetched_) {
        engram_.wait_prefetch(0);
        next_l1_prefetched_ = false;
    }
    next_l1_hint_ready_ = false;
    if (engram_mode_ > 0) {
        engram_.wait_prefetch(0);
        engram_.wait_prefetch(1);
    }
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (slots_[i].state == SlotState::Prefill || slots_[i].state == SlotState::Decode) {
            park_or_free_slot(i, /*allow_park=*/false);
        }
    }
    return JANGHT_OK;
}

janght_rc_t Engine::abort_all() {
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    CUDA_CHECK(cudaSetDevice(device_id_));
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::AbortAll);
        sync_ctrl(&op, sizeof(op));
    }
    return abort_all_impl();
}

// A control message that did not arrive leaves this rank with another plan, prompt or mask than the others, and there is no
// safe way to leave the step alone. Four Sparks stop in the comm layer already. PCIe ranks share this process, so nothing is lost there.
void Engine::need_sync(bool ok) {
    if (!ok && !comm_.is_pcie_p2p()) die("Rank %d: a control message was lost, stopping. Restart all ranks.", weights_.rank);
}
void Engine::sync_ctrl(void* buf, size_t nbytes) { need_sync(comm_.bcast_ctrl(buf, nbytes)); }
void Engine::sync_step(void* buf, size_t nbytes) { need_sync(comm_.bcast_step(buf, nbytes)); }

// PR #54 (credit @Blackwellboy): DS41J_ANSWER_TURNS=N (0: off) interleaves N decode steps between prompt chunks.
bool Engine::answer_next() {
    static const int turns = []() {
        const char* e = std::getenv("DS41J_ANSWER_TURNS");
        // Default 1: replies already being written don't stand still until a long prompt has been read.
        return e ? std::clamp(std::atoi(e), 0, 64) : 1;
    }();
    if (turns == 0) return false;
    bool reading = false;
    int answering = 0;
    for (const auto& sl : slots_) {
        reading    = reading || sl.state == SlotState::Prefill;
        answering += sl.state == SlotState::Decode;
    }
    if (!reading) { answers_since_read_ = turns; return false; }
    // Only when what these replies write now fits beside the pages kept for the prompt.
    // Otherwise stop_if_pool_full would cut a reply that has room once the prompt is read.
    if (answering > 0 && answers_since_read_ < turns && kv_pool_fits(0, answering)) { ++answers_since_read_; return true; }
    answers_since_read_ = 0;
    return false;
}

janght_rc_t Engine::step_impl(janght_token_event_t* out_tokens, size_t max_out, size_t* out_count, bool answer) {
    trim_checkpoints();
    if (out_count) *out_count = 0;
    size_t n_out = 0;
    auto push_out = [&](uint64_t req_id, int32_t tok, bool fin, uint8_t reason, bool from_sam) {
        if (out_tokens && n_out < max_out) {
            out_tokens[n_out++] = janght_token_event_t{
                req_id, tok, static_cast<uint8_t>(fin ? 1 : 0), reason,
                static_cast<uint8_t>(from_sam ? 1 : 0), static_cast<uint8_t>(0)};
        }
        emitted_tokens_total_.fetch_add(1);
    };

    // Read the oldest prompt to completion, allowing one short prompt between pieces.
    int pf_slot = -1;
    for (int i = 0; !answer && i < static_cast<int>(slots_.size()); ++i) {
        const auto& sl = slots_[i];
        if (sl.state != SlotState::Prefill) continue;
        if (pf_slot < 0 || sl.admitted_tick < slots_[pf_slot].admitted_tick) pf_slot = i;
    }
    if (pf_slot >= 0) {
        int short_slot = -1;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            const auto& sl = slots_[i];
            if (i == pf_slot || sl.state != SlotState::Prefill) continue;
            if (sl.cache_breakpoint > sl.prefill_done && sl.cache_breakpoint < sl.prompt_len) continue;
            const int left = sl.prompt_len - sl.prefill_done;
            if (left && prefill_piece(sl.prefill_done, sl.prompt_len) != left) continue;
            if (short_slot < 0 || sl.admitted_tick < slots_[short_slot].admitted_tick) short_slot = i;
        }
        if (short_slot >= 0 && slots_[pf_slot].admitted_tick == last_prefill_tick_) pf_slot = short_slot;
        last_prefill_tick_ = slots_[pf_slot].admitted_tick;
        auto& sl = slots_[pf_slot];
        const bool exact_replay = (sl.prefill_done == sl.prompt_len && !sl.exact_replay_h.empty());
        bool is_final_chunk = exact_replay;
        if (exact_replay) {
            // Wave 4K-B: Exact 100% 0-ULP Prompt Replay (~2-5 ms TTFT!): restore exact final_norm_h -> lm_head only!
            CUDA_CHECK(cudaMemcpyAsync(d_x_norm_, sl.exact_replay_h.data(),
                                       static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_));
            kernels::affine_lm_head(weights_.head, d_x_norm_, d_logits_, 1, stream_);
            sl.exact_replay_h.clear();
        } else {
        const int start_pos = sl.prefill_done;
        const bool before_bp = (sl.cache_breakpoint > start_pos && sl.cache_breakpoint < sl.prompt_len);
        const int target_end = before_bp ? sl.cache_breakpoint : sl.prompt_len;
        const int chunk = prefill_piece(start_pos, target_end);
        const bool before_tail = (start_pos + chunk < target_end) && ((target_end - (start_pos + chunk)) < 2048);
        const bool is_bp_chunk    = before_bp && (start_pos + chunk == sl.cache_breakpoint);
        is_final_chunk = (start_pos + chunk == sl.prompt_len);

        int32_t prev3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
        for (int k = 1; k <= 3; ++k) {
            if (start_pos - k >= 0) prev3[3 - k] = sl.tokens[start_pos - k];
        }

        bool has_vl_here = false;
        for (const auto& sp : sl.vl_spans) {
            int ov_lo = std::max(start_pos, static_cast<int>(sp.span_start));
            int ov_hi = std::min(start_pos + chunk, static_cast<int>(sp.span_start + sp.span_len));
            if (ov_lo < ov_hi && sp.d_embeds != nullptr) { has_vl_here = true; break; }
        }

        const bool want_taps = (is_final_chunk || (before_tail && !before_bp)) && !disable_spec_ && dspark_.available();
        if (is_final_chunk && chunk == 1 && !has_vl_here && sl.read_by(start_pos) == 2) {
            // Instant CUDA-Graph 1-token prefix-cache hit fast-path! Only after written words: one last word of a plain prompt
            // is read like the rest of it, so the reply is the same as after a fresh read.
            BatchSegment sg{};
            sg.slot_idx = pf_slot;
            sg.start_pos = start_pos;
            sg.row_off = 0;
            sg.row_len = 1;
            std::memcpy(sg.prev3, prev3, sizeof(prev3));
            const bool greedy_pf1 = (!sl.has_logit_mask &&
                                     sl.params.temperature <= 1e-6f &&
                                     sl.samp_ext.repetition_penalty == 1.0f &&
                                     sl.samp_ext.presence_penalty == 0.0f &&
                                     sl.samp_ext.frequency_penalty == 0.0f);
            forward_batch_meta(&sg, 1, 1, sl.tokens.data() + start_pos, false, want_taps, greedy_pf1);
        } else {
            const int32_t* nxt_tok = nullptr;
            int32_t nxt_prev3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
            int nxt_pos = 0, nxt_M = 0;
            // Another prompt would overwrite the single Engram look-ahead buffer.
            if (!is_final_chunk && short_slot < 0) {
                nxt_pos = start_pos + chunk;
                const int nxt_end = (sl.cache_breakpoint > nxt_pos && sl.cache_breakpoint < sl.prompt_len)
                                        ? sl.cache_breakpoint : sl.prompt_len;
                nxt_M   = prefill_piece(nxt_pos, nxt_end);
                nxt_tok = sl.tokens.data() + nxt_pos;
                for (int k = 1; k <= 3; ++k) {
                    if (nxt_pos - k >= 0) nxt_prev3[3 - k] = sl.tokens[nxt_pos - k];
                }
            }
            forward_chunk(pf_slot, sl.tokens.data() + start_pos, prev3, start_pos, chunk,
                          &sl.vl_spans, /*capture_taps=*/want_taps,
                          is_final_chunk ? LogitsMode::LastOnly : LogitsMode::None,
                          nxt_tok, nxt_prev3, nxt_pos, nxt_M,
                          /*prompt_total_len=*/before_tail ? (start_pos + chunk) : target_end);
        }
        sl.prefill_done += chunk;
        if (weights_.is_uma && dspark_.hfd_active()) {
            dspark_.prime_hfd_prompt(pf_slot, d_tokens_, chunk, stream_);
        }

        // Capture exact 0-ULP checkpoint ONLY when all 40 layers' SWA rings are 100% populated
        // (i.e. `is_bp_chunk` where `target_end == cache_breakpoint`, or `is_final_chunk` where `target_end == prompt_len`).
        // Never capture mid-pyramid chunks where causal decoder layers 20..39 were intentionally skipped!
        if (!is_final_chunk) {
            if (want_taps) {
                const int cap_c = std::min(chunk, kSwaWindow);
                dspark_.seed_from_taps(pf_slot, d_taps_, start_pos + chunk - cap_c, cap_c, mws_, stream_);
            }
            if (!sl.bypass_cache && cfg_.enable_prefix_reuse && is_bp_chunk) {
                maybe_capture_checkpoint(pf_slot, /*force=*/true);
            }
        } else {
            // Prefill complete! Seed DSpark SWA window ONLY when speculative decoding is enabled!
            if (want_taps) {
                int cap_c = std::min(chunk, kSwaWindow);
                dspark_.seed_from_taps(pf_slot, d_taps_, start_pos + chunk - cap_c, cap_c, mws_, stream_);
            }
            if (!sl.bypass_cache && cfg_.enable_prefix_reuse) {
                maybe_capture_checkpoint(pf_slot, /*force=*/true);
                if (!sl.checkpoints.empty() && sl.checkpoints.back().seq_len == sl.prompt_len) {
                    auto& ck = sl.checkpoints.back();
                    ck.final_norm_h_host.resize(kHiddenSize);
                    CUDA_CHECK(cudaMemcpyAsync(ck.final_norm_h_host.data(), d_x_norm_,
                                               static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                               cudaMemcpyDeviceToHost, stream_));
                    if (want_taps) {
                        dspark_.capture_slot_host(pf_slot, ck.dspark_win_host, ck.dspark_win_last_pos, ck.dspark_win_valid, stream_);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
            }
        }
        }
        if (is_final_chunk) {
            sl.free_vl_gpu(); // Image embeddings no longer needed after prefill!

            int32_t first_tok = 0;
            uint64_t step0 = static_cast<uint64_t>(sl.prompt_len);
            std::vector<kernels::PenaltyEntry> pf_pen;
            if (sl.samp_ext.repetition_penalty != 1.0f && !sl.all_tok_cnt.empty()) {
                for (const auto& kv : sl.all_tok_cnt) {
                    int lid = kv.first - vocab_offset_;
                    if (lid >= 0 && lid < v_local_) {
                        pf_pen.push_back(kernels::PenaltyEntry{0, lid, sl.samp_ext.repetition_penalty, 0.0f});
                    }
                }
            }
            apply_logit_mask_for_slot(0, pf_slot);
            sample_rows(1, sl.params.seed, &step0, sl.params.temperature, sl.params.top_p, sl.params.top_k,
                        &first_tok, sl.samp_ext.min_p, pf_pen.empty() ? nullptr : &pf_pen);
            if (table_status_ != JANGHT_OK) return table_status_;
            if (first_tok == kNumericalFaultToken) {
                if (weights_.rank == 0) {
                    std::fprintf(stderr, "[ds41j] Numerical fault (NaN/Inf logit) on req=%llu during prefill; quarantining KV\n",
                                 static_cast<unsigned long long>(sl.request_id));
                }
                sl.bypass_cache = true;
                push_out(sl.request_id, 0, true, JANGHT_STOP_CANCELLED, false);
                park_or_free_slot(pf_slot, /*allow_park=*/false);
                hostt::reset_idle();
                steps_total_.fetch_add(1);
                if (out_count) *out_count = n_out;
                return JANGHT_OK;
            }
            sl.generated = 1;
            sl.pending_tok = first_tok;
            sl.tokens.push_back(first_tok);
            if (sl.samp_ext.repetition_penalty != 1.0f) sl.all_tok_cnt[first_tok]++;
            if (sl.samp_ext.presence_penalty != 0.0f || sl.samp_ext.frequency_penalty != 0.0f) sl.gen_tok_cnt[first_tok]++;
            if (cfg_.enable_sam_draft) sl.sam.feed_one(first_tok);

            bool eos = (!sl.ignore_eos && first_tok == kEosTokenId);
            bool hit_max = (sl.params.max_tokens > 0 && sl.generated >= sl.params.max_tokens);
            bool fin = eos || hit_max;
            push_out(sl.request_id, first_tok, fin, eos ? 1u : (hit_max ? 2u : 0u), false);
            if (fin) {
                park_or_free_slot(pf_slot, /*allow_park=*/true);
            } else {
                sl.state = SlotState::Decode;
                // End-of-prefill Next-Anchor Engram LRU Warm-up (L1 + L14) on Spark UMA!
                const bool warm_engram = weights_.is_uma && ((engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0));
                if (warm_engram && !h_engram_warm_l1_.empty()) {
                    const int next_pos = kv_pool_.slot(pf_slot).seq_len;
                    int32_t np3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
                    for (int k = 1; k <= 3; ++k) {
                        if (next_pos - k >= 0 && next_pos - k < static_cast<int>(sl.tokens.size())) {
                            np3[3 - k] = sl.tokens[next_pos - k];
                        }
                    }
                    int64_t wl1[kEngramRowsPerTok], wl14[kEngramRowsPerTok];
                    engram_.hash_span(np3, &sl.pending_tok, 1, wl1, wl14);
                    engram_.begin_prefetch_packed_fp8(0, wl1,  1, h_engram_warm_l1_.data());
                    engram_.begin_prefetch_packed_fp8(1, wl14, 1, h_engram_warm_l14_.data());
                }
                stop_if_pool_full(&pf_slot, 1, out_tokens, n_out);
            }
        }
        hostt::reset_idle();
        steps_total_.fetch_add(1);
        if (out_count) *out_count = n_out;
        return JANGHT_OK;
    }

    // 2. Wave 5C: Frontier Continuous Batching (B = 1..32) + Batched Adaptive DSpark/SAM (B = 1..16)!
    const int max_ver = aws_.split_kv_cap;
    const int max_b   = std::min(kMaxBatchSlots, max_ver);
    static const int env_max_spec_b = []() {
        if (const char* e = std::getenv("DS41J_MAX_SPEC_B")) {
            int v = std::atoi(e);
            if (v >= 0 && v <= kMaxBatchSlots) return v;
        }
        return -1;
    }();
    const int auto_spec_b = (max_ver >= 32) ? 8 : 4;
    const int max_spec_b  = (env_max_spec_b >= 0) ? std::min(env_max_spec_b, max_b) : std::min(auto_spec_b, max_b);
    const int n_slots = static_cast<int>(slots_.size());
    int active_slots[kMaxBatchSlots];
    int B = 0;
    for (int off = 0; off < n_slots && B < max_b; ++off) {
        int idx = (next_decode_rr_ + off) % n_slots;
        if (slots_[idx].state == SlotState::Decode) {
            active_slots[B++] = idx;
        }
    }
    if (B == 0) {
        if (out_count) *out_count = 0;
        return JANGHT_OK;
    }
    next_decode_rr_ = (active_slots[B - 1] + 1) % n_slots;

    // ========================================================================
    // DGX Spark GB10 UMA Frontier Speculative & Continuous-Batching Pipeline
    //   - Platt-Calibrated mtp_2_confidence_head Renewal Planner (B==1 + B=2..8 Knapsack!)
    //   - Multi-Depth Zero-Duplicate Y-Tree Fork inside full 11-SEG-CUDA-GRAPH!
    //   - Sandwich SAM + Iterative Multi-Block DSpark + Baker Renaming + HFD-1214 Lite
    //   - End-of-Step Next-Anchor Engram LRU Warm-up (L1 + L14)
    //   (Strictly guarded by `weights_.is_uma` -> 0 lines executed on RTX PRO!)
    // ========================================================================
    if (weights_.is_uma) {
        hostt::UmaScope hostt_scope;
        hostt::lap(hostt::kIdle);
        using Clock = std::chrono::steady_clock;
        static const bool conf_plan_on = []() {
            const char* e = std::getenv("DS41J_CONF_PLAN");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        static const int force_k_env = []() {
            const char* e = std::getenv("DS41J_FORCE_K");
            return e ? std::atoi(e) : -1;
        }();
        static const bool iter_blocks_on = []() {
            const char* e = std::getenv("DS41J_DSPARK_ITER_BLOCKS");   // keep the default in step with ds41j_dspark.cu
            return (e != nullptr) && (std::atoi(e) != 0);
        }();

        const int batch_rows  = uma_batch_rows(weights_.world_size);
        const int uma_max_out = (max_out > 0) ? static_cast<int>(std::min<size_t>(max_out, kMaxVerifyRows)) : kMaxVerifyRows;
        const int uma_b = std::min(B, kMaxBatchSlots);
        const int uma_row_cap = std::min({aws_.split_kv_cap, uma_max_out, (uma_b == 1) ? 32 : std::max(uma_b, batch_rows)});
        const int per_slot_budget = std::max(0, (uma_row_cap / uma_b) - 1);
        int rem_extra_rows = std::max(0, uma_row_cap - uma_b * (1 + per_slot_budget));

        // Second guesses (Y-Tree forks) need free slots for both B==1 and Batched B=2..8!
        // Demote oldest parked chats to the decoupled pool where they stay 100% reusable.
        if (uma_b <= 8 && !disable_spec_ && n_slots > uma_b) {
            const int want_free = (uma_b == 1) ? dspark::YTreeForkOut::kMaxForks
                                               : std::min(attn::kMaxYTreeForks, std::min(uma_b, n_slots - uma_b));
            int n_free = 0;
            for (const auto& x : slots_) n_free += (x.state == SlotState::Free);
            while (n_free < want_free) {
                int best = -1;
                for (int i = 0; i < n_slots; ++i)
                    if (slots_[i].state == SlotState::Parked && (best < 0 || slots_[i].last_used_tick < slots_[best].last_used_tick)) best = i;
                if (best < 0 || !demote_parked_slot_to_pool(best)) break;
                ++n_free;
            }
        }

        int b_slots[kMaxBatchSlots]{};
        int b_pos[kMaxBatchSlots]{};
        int b_max_k[kMaxBatchSlots]{};
        int b_k[kMaxBatchSlots]{};
        int b_neural_k[kMaxBatchSlots]{};
        bool b_used_sam[kMaxBatchSlots]{};
        bool b_chain_diff_ver[kMaxBatchSlots]{};
        // One user's lookup copy may use a whole pass (79 words with two users on two Sparks), more than kMaxDraftPerSlot.
        int32_t b_draft_toks[kMaxBatchSlots][kMaxVerifyRows]{};
        float   b_draft_conf[kMaxBatchSlots][kMaxVerifyRows]{};
        uint8_t b_draft_is_sam[kMaxBatchSlots][kMaxVerifyRows]{};

        bool any_temp_or_filter = false;
        for (int b = 0; b < uma_b; ++b) {
            b_slots[b] = active_slots[b];
            const auto& sl = slots_[b_slots[b]];
            if (sl.params.temperature > 1e-6f) any_temp_or_filter = true;
        }
        const bool batch_conf_plan_ok = (uma_b > 1) && (!any_temp_or_filter || spec_temp(uma_b)) && conf_plan_on &&
                                        (force_k_env < 0) && dspark_.available() && (uma_b <= kMaxBatchSlots) && (uma_row_cap > uma_b);
        const int max_batch_d = (uma_b <= 16) ? (2 * kDsparkBlock) : std::min(kDsparkBlock, std::max(1, (uma_row_cap - uma_b) / uma_b));
        const int batch_draft_cap = batch_conf_plan_ok
            ? ((uma_b <= 16) ? std::min(max_batch_d, std::max(kDsparkBlock, (uma_row_cap - uma_b) / uma_b + 2)) : max_batch_d)
            : per_slot_budget;

        struct CtrlUmaPlan {
            int32_t desired_k[kMaxBatchSlots]{};
            float   iter_hurdle = 0.34f;
            int32_t sam_max_k = 23;
            int32_t iter_blocks = 0;
        } ctrl_plan{};
        if (weights_.rank == 0) {
            ctrl_plan.iter_blocks = iter_blocks_on ? 1 : 0;
        }
        int32_t h_sam_k[kMaxBatchSlots]{};
        bool    b0_sam_dv_saved = false;
        int32_t b0_sam_alt_toks[8]{};
        int     b0_sam_alt_len = 0;
        int     b0_sam_mlen = 0, b0_sam_len = 0;

        for (int b = 0; b < uma_b; ++b) {
            const int sid = b_slots[b];
            auto& sl = slots_[sid];
            const int cur_seq = kv_pool_.slot(sid).seq_len;
            b_pos[b] = cur_seq;
            const int rem_ctx = static_cast<int>(cfg_.max_ctx_len) - cur_seq - 1;
            const int rem_gen = (sl.params.max_tokens > 0) ? (sl.params.max_tokens - sl.generated) : 1000000;
            int slot_cap = per_slot_budget + ((rem_extra_rows > 0 && uma_b > 1) ? 1 : 0);
            if (rem_extra_rows > 0 && uma_b > 1) --rem_extra_rows;
            const int max_k_allowed = std::min({slot_cap, std::max(0, rem_ctx), std::max(0, rem_gen)});
            b_max_k[b] = max_k_allowed;

            const bool draw_spec       = spec_temp(uma_b);   // guesses at temperature > 0
            const bool is_greedy_clean = (sl.params.temperature <= 1e-6f) || draw_spec;
            const bool is_filtered_t   = (sl.params.temperature > 1e-6f) &&
                ((sl.params.top_p > 0.0f && sl.params.top_p < 1.0f) ||
                 (sl.params.top_k > 0 && sl.params.top_k < kVocabSize) ||
                 (sl.samp_ext.min_p > 0.0f));

            if (!disable_spec_ && max_k_allowed >= 1 && (!is_filtered_t || draw_spec)) {
                int sam_k = 0, sam_mlen = 0;
                bool sam_dv = false;
                if (cfg_.enable_sam_draft && is_greedy_clean) {
                    sam_k = sl.sam.draft(max_k_allowed, b_draft_toks[b], /*min_match_len=*/3, &sam_mlen, &sam_dv);
                    if (uma_b == 1 && sam_k > 23) {
                        if ((sam_mlen >= 16 || (sam_dv && sam_mlen >= 8)) && sam_k >= 31 && max_k_allowed >= 31) sam_k = 31;
                        else sam_k = std::min(sam_k, 23);
                    }
                    if (b == 0 && sam_k >= 2) {
                        b0_sam_dv_saved = sam_dv;
                        b0_sam_mlen = sam_mlen;
                        b0_sam_len = sam_k;
                        b0_sam_alt_len = std::min(sam_k, 6);
                        for (int j = 0; j < b0_sam_alt_len; ++j) b0_sam_alt_toks[j] = b_draft_toks[0][j];
                    }
                }
                h_sam_k[b] = sam_k;
                if (weights_.rank == 0) {
                    // DS41J_DRAFT_CAP: max tokens DSpark itself proposes in one pass for a single user (default 6, 0: no cap).
                    // SAM lookup continuations remain bounded by `sam_cap` (up to 23) so diff-verified copies stay uncapped.
                    static const int draft_cap = [] {
                        const char* e = std::getenv("DS41J_DRAFT_CAP");
                        if (!e || !*e) return 6;
                        const int v = std::atoi(e);
                        return (v > 0) ? v : 23;
                    }();
                    const int sam_cap = std::min(max_k_allowed, 23);
                    if (b == 0) ctrl_plan.sam_max_k = sam_cap;
                    const int neural_max_k = std::min(max_k_allowed, (uma_b == 1) ? std::min(draft_cap, 23) : 23);
                    bool use_sam_ch = false;
                    const bool judged = copy_learn() && uma_b == 1 && weights_.world_size >= 2 && force_k_env < 0 && dspark_.available();
                    const int copy_k = (judged && sam_k >= 2 && copy_learn() != 2) ? sl.adapt.copies.choose(std::min(sam_k, max_k_allowed), sam_mlen, sam_dv, plan_rate()) : 0;
                    int ck = copy_k;
                    if (copy_k > 0) use_sam_ch = true;
                    else {
                        // Wave 4D/4H: At B>1, only let SAM replace neural DSpark on strong/diff-verified matches (prevents 0/3 unverified SAM hijacks!)
                        const bool allow_sam_b = !judged && (sam_k >= 2) && ((uma_b == 1) || sam_dv || (sam_mlen >= 10));
                        ck = sl.adapt.choose_k_uma(max_k_allowed, allow_sam_b, sam_k, sam_mlen, sam_dv,
                                                   step_tm_, uma_b, &use_sam_ch);
                    }
                    if (use_sam_ch && ck > 0) {
                        if (uma_b == 1 && iter_blocks_on && conf_plan_on && force_k_env < 0 && dspark_.available() &&
                            is_greedy_clean && sl.adapt.cooldown_steps == 0 &&
                            sam_dv && ck >= 1 && ck <= 12 && (ck + kDsparkBlock <= neural_max_k)) {
                            ctrl_plan.desired_k[b] = ck * 1000 + neural_max_k;
                        } else {
                            ctrl_plan.desired_k[b] = -ck;
                        }
                    } else if (is_greedy_clean) {
                        if (uma_b == 1 && conf_plan_on && force_k_env < 0 && dspark_.available() &&
                            sl.adapt.cooldown_steps == 0) {
                            if (iter_blocks_on && sam_dv && sam_k >= 1 && sam_k <= 12 &&
                                (sam_k + kDsparkBlock <= neural_max_k)) {
                                ctrl_plan.desired_k[b] = sam_k * 1000 + neural_max_k;
                            } else {
                                ck = iter_blocks_on ? neural_max_k : std::min(neural_max_k, std::max(ck, std::min(neural_max_k, kDsparkBlock)));
                                ctrl_plan.desired_k[b] = ck;
                            }
                        } else if (uma_b > 1 && (multi_row_ms() > 0.0) && g_multi_pause > 0) {
                            ctrl_plan.desired_k[b] = 0;   // guesses are not paying for their drafting right now
                        } else if (batch_conf_plan_ok && sl.adapt.cooldown_steps == 0) {
                            const int b_dcap = std::min({batch_draft_cap, std::max(0, rem_ctx), std::max(0, rem_gen)});
                            ctrl_plan.desired_k[b] = std::max(std::min(ck, neural_max_k), b_dcap);
                        } else {
                            ctrl_plan.desired_k[b] = std::min(ck, neural_max_k);
                        }
                    } else {
                        ctrl_plan.desired_k[b] = 0; // Unfiltered T>0 pure AR 1-row (0-ULP exact!)
                    }
                    if (b == 0 && uma_b == 1) {
                        static const double ih_scale = []() {
                            const char* e = std::getenv("DS41J_ITER_HURDLE_SCALE");
                            if (!e || !*e) return 1.00;
                            double v = std::strtod(e, nullptr);
                            return (v >= 0.3 && v <= 2.0) ? v : 1.00;
                        }();
                        const double t_r2   = std::max(1.2, step_tm_.draft_ms(kDsparkBlock, 1));
                        const double dv_r2  = std::max(3.0, step_tm_.verify_ms(8) - step_tm_.verify_ms(6));
                        const double r5_est = (1.0 + std::max(1.5, static_cast<double>(sl.adapt.ema_accept_len))) /
                                              std::max(10.0, t_r2 + step_tm_.verify_ms(6));
                        ctrl_plan.iter_hurdle = static_cast<float>(std::max(0.32, std::min(0.62, ih_scale * ((t_r2 + dv_r2) * r5_est) / 1.85)));
                    }
                }
            }
        }
        if (uma_b > 1 && g_multi_pause > 0 && --g_multi_pause == 0) g_multi_gain = 1.0;
        if (comm_.is_distributed()) {
            sync_step(&ctrl_plan, sizeof(ctrl_plan));
        }
        hostt::lap(hostt::kPlan);
        const int32_t* h_desired_k = ctrl_plan.desired_k;

        // Collect neural vs SAM slots
        int nb_idx[kMaxBatchSlots]{};
        int nb_slots[kMaxBatchSlots]{};
        int32_t nb_anchors[kMaxBatchSlots]{};
        int nb_pos[kMaxBatchSlots]{};
        int nb_req_k[kMaxBatchSlots]{};
        int n_neural = 0;
        int b0_sam_prefix_len = 0;
        for (int b = 0; b < uma_b; ++b) {
            const int sid = b_slots[b];
            auto& sl = slots_[sid];
            const int raw_plan = sl.has_logit_mask ? 0 : h_desired_k[b];
            if (!disable_spec_ && raw_plan < 0 && h_sam_k[b] >= 2 && (sl.params.temperature <= 1e-6f || spec_temp(uma_b))) {
                b_k[b] = std::min(h_sam_k[b], -raw_plan);
                b_used_sam[b] = true;
                for (int j = 0; j < b_k[b]; ++j) b_draft_is_sam[b][j] = 1u;
            } else if (!disable_spec_ && raw_plan > 0 && dspark_.available()) {
                const int sam_pre   = (raw_plan >= 1000) ? (raw_plan / 1000) : 0;
                const int desired_k = (raw_plan >= 1000) ? (raw_plan % 1000) : raw_plan;
                if (b == 0 && sam_pre > 0 && sam_pre <= h_sam_k[0]) b0_sam_prefix_len = sam_pre;
                nb_idx[n_neural]     = b;
                nb_slots[n_neural]   = sid;
                nb_anchors[n_neural] = sl.pending_tok;
                nb_pos[n_neural]     = b_pos[b];
                nb_req_k[n_neural]   = desired_k;
                ++n_neural;
            }
        }

        double draft_ms_total = 0.0;
        int total_neural_k = 0;
        dspark::YTreeForkOut slot_ytree[kMaxBatchSlots]{};
        auto& ytree_fork = slot_ytree[0];
        if (n_neural > 0) {
            auto td0 = Clock::now();
            if (uma_b == 1 && n_neural == 1) {
                const auto& sl0 = slots_[b_slots[0]];
                dspark_.set_draw(0, sl0.params.temperature, sl0.params.seed);
                const bool allow_ytree = (sl0.params.temperature <= 1e-6f || spec_temp(1)) &&
                    (sl0.samp_ext.repetition_penalty == 1.0f &&
                     sl0.samp_ext.presence_penalty == 0.0f &&
                     sl0.samp_ext.frequency_penalty == 0.0f);
                int32_t sam_pre_buf[16]{};
                for (int i = 0; i < b0_sam_prefix_len && i < 16; ++i) sam_pre_buf[i] = b_draft_toks[0][i];
                const float iter_hurdle_val = ctrl_plan.iter_hurdle;
                const int ke = dspark_.draft_block_uma_v2(
                    nb_slots[0], nb_anchors[0], nb_pos[0], nb_req_k[0],
                    mws_, moe_ws_, comm_, b_draft_toks[0], b_draft_conf[0], stream_,
                    allow_ytree ? &ytree_fork : nullptr,
                    cfg_.enable_sam_draft ? &sl0.sam : nullptr,
                    (b0_sam_prefix_len > 0) ? sam_pre_buf : nullptr, b0_sam_prefix_len,
                    b_draft_is_sam[0], sl0.adapt.conf_bias,
                    stream_aux_, ev_mhc_go_, ev_mhc_done_, ev_shr_done_, iter_hurdle_val,
                    ctrl_plan.sam_max_k, ctrl_plan.iter_blocks);
                b_k[0] = ke;
                b_neural_k[0] = ke;
                total_neural_k = ke;
                // Zero-GPU-Cost SAM 2nd-Branch Fork (inject disagreeing SAM match at jd=0 into Y-Tree planner!)
                if (allow_ytree && b0_sam_prefix_len == 0 && ke >= 1 && b0_sam_alt_len >= 2 &&
                    b0_sam_alt_toks[0] != b_draft_toks[0][0] && b0_sam_alt_toks[0] != kEosTokenId &&
                    ytree_fork.num_forks < dspark::YTreeForkOut::kMaxForks) {
                    bool dup_alt = false;
                    for (int f = 0; f < ytree_fork.num_forks; ++f) {
                        if (ytree_fork.forks[f].fork_depth == 0 && ytree_fork.forks[f].fork_toks[0] == b0_sam_alt_toks[0]) {
                            dup_alt = true; break;
                        }
                    }
                    if (!dup_alt) {
                        auto& fb = ytree_fork.forks[ytree_fork.num_forks++];
                        fb.fork_depth = 0;
                        fb.fork_len   = b0_sam_alt_len;
                        fb.gap        = b0_sam_dv_saved ? 0.65f : 1.15f;
                        const float cval = b0_sam_dv_saved ? 0.94f : 0.78f;
                        for (int j = 0; j < b0_sam_alt_len; ++j) {
                            fb.fork_toks[j]   = b0_sam_alt_toks[j];
                            fb.fork_is_sam[j] = 1u;
                            if (j > 0) fb.fork_cont_conf[j - 1] = cval;
                        }
                    }
                }
            } else {
                int32_t nb_out_toks[kMaxBatchSlots][kMaxDraftPerSlot]{};
                float   nb_out_conf[kMaxBatchSlots][kMaxDraftPerSlot]{};
                int     nb_emitted[kMaxBatchSlots]{};
                float   nb_conf_biases[kMaxBatchSlots]{};
                dspark::YTreeForkOut nb_forks[kMaxBatchSlots]{};
                int n_free_now = 0;
                for (int i = 0; i < n_slots; ++i) n_free_now += (slots_[i].state == SlotState::Free);
                const bool want_batch_ytree = (uma_b <= 12) && (n_free_now > 0) && (n_neural <= 16) && (uma_b < kMaxBatchSlots);
                for (int i = 0; i < n_neural; ++i) {
                    const auto& sli = slots_[nb_slots[i]];
                    dspark_.set_draw(i, sli.params.temperature, sli.params.seed);
                    nb_conf_biases[i] = sli.adapt.conf_bias;
                }
                dspark_.draft_block_batch_uma_v2(
                    n_neural, nb_slots, nb_anchors, nb_pos, nb_req_k,
                    mws_, moe_ws_, comm_, nb_out_toks, nb_out_conf, nb_emitted, stream_,
                    stream_aux_, ev_mhc_go_, ev_mhc_done_, ev_shr_done_,
                    want_batch_ytree ? nb_forks : nullptr, nb_conf_biases);
                for (int i = 0; i < n_neural; ++i) {
                    const int b   = nb_idx[i];
                    const int sid = b_slots[b];
                    auto& sl = slots_[sid];
                    const int ke = nb_emitted[i];
                    b_k[b] = ke;
                    b_neural_k[b] = ke;
                    b_used_sam[b] = false;
                    for (int j = 0; j < ke; ++j) {
                        b_draft_toks[b][j]   = nb_out_toks[i][j];
                        b_draft_conf[b][j]   = nb_out_conf[i][j];
                        b_draft_is_sam[b][j] = 0u;
                    }
                    const bool allow_yt_b = want_batch_ytree &&
                        (sl.params.temperature <= 1e-6f || spec_temp(uma_b)) &&
                        (sl.samp_ext.repetition_penalty == 1.0f &&
                         sl.samp_ext.presence_penalty == 0.0f &&
                         sl.samp_ext.frequency_penalty == 0.0f);
                    if (allow_yt_b && nb_forks[i].num_forks > 0) {
                        slot_ytree[b] = nb_forks[i];
                        // Free CPU SAM chaining on the batched fork branch!
                        auto& fb = slot_ytree[b].forks[0];
                        if (!chain_off() && cfg_.enable_sam_draft && fb.fork_len > 0 && fb.fork_len < 10 &&
                            fb.fork_toks[fb.fork_len - 1] != kEosTokenId) {
                            int32_t fork_ctx[32]{};
                            int ctx_n = 0;
                            for (int j = 0; j < fb.fork_depth && ctx_n < 16; ++j) fork_ctx[ctx_n++] = b_draft_toks[b][j];
                            for (int j = 0; j < fb.fork_len && ctx_n < 32; ++j) fork_ctx[ctx_n++] = fb.fork_toks[j];
                            int fmlen = 0;
                            bool fdv = false;
                            const int fcap = std::min(10 - fb.fork_len, 6);
                            int fck = sl.sam.draft_with_suffix(
                                fork_ctx, ctx_n, fcap, fb.fork_toks + fb.fork_len,
                                chain_min_match(), &fmlen, &fdv);
                            if (fck > 0 && (fdv || fmlen >= 5)) {
                                const float cval = fdv ? 0.96f : 0.82f;
                                for (int c = 0; c < fck; ++c) {
                                    const int idx = fb.fork_len + c;
                                    fb.fork_cont_conf[idx - 1] = cval;
                                    fb.fork_is_sam[idx]        = 1u;
                                }
                                fb.fork_len += fck;
                            }
                        }
                    }
                    if (!chain_off() && cfg_.enable_sam_draft && ke > 0 && ke < b_max_k[b] &&
                        b_draft_toks[b][ke - 1] != kEosTokenId) {
                        int chain_mlen = 0;
                        bool chain_dv = false;
                        const int chain_cap = std::min(b_max_k[b] - ke, 16);
                        int chain_k = sl.sam.draft_with_suffix(
                            b_draft_toks[b], ke, chain_cap, b_draft_toks[b] + ke,
                            /*min_match_len=*/chain_min_match(), &chain_mlen, &chain_dv);
                        if (chain_k > 0) {
                            b_chain_diff_ver[b] = chain_dv;
                            for (int c = 0; c < chain_k; ++c) {
                                b_draft_conf[b][ke + c]   = chain_dv ? 0.95f : 0.82f;
                                b_draft_is_sam[b][ke + c] = 1u;
                            }
                            b_k[b] = ke + chain_k;
                        }
                    }
                    total_neural_k += ke;
                }
            }
            draft_ms_total = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
        }

        // Per-Token Platt-Calibrated mtp_2_confidence_head Renewal Planner (BOTH B == 1 + Y-Tree AND Batched B >= 2 + Batched Y-Tree!)
        hostt::lap(hostt::kDraft);
        int orig_neural_k[kMaxBatchSlots]{};
        for (int b = 0; b < uma_b; ++b) orig_neural_k[b] = b_neural_k[b];

        if (uma_b > 1 && n_neural > 0 && conf_plan_on && force_k_env < 0) {
            struct BatchPlanMsg {
                int32_t km[kMaxBatchSlots]{};
                int32_t fl[kMaxBatchSlots]{};
            } bplan{};
            for (int b = 0; b < uma_b; ++b) {
                bplan.km[b] = b_k[b];
                bplan.fl[b] = (slot_ytree[b].num_forks > 0) ? slot_ytree[b].forks[0].fork_len : 0;
            }
            if (weights_.rank == 0) {
                double p_slot[kMaxBatchSlots][kMaxDraftPerSlot]{};
                double reach_slot[kMaxBatchSlots][kMaxDraftPerSlot + 1]{};
                double fgain_b[kMaxBatchSlots][17]{};
                int    fflim_b[kMaxBatchSlots]{};
                int    fjd_b[kMaxBatchSlots]{};
                bool   fok_b[kMaxBatchSlots]{};
                int    cur_km[kMaxBatchSlots]{};
                int    cap_km[kMaxBatchSlots]{};
                int    cur_fl[kMaxBatchSlots]{};
                int n_free_slots = 0;
                for (int i = 0; i < n_slots; ++i) n_free_slots += (slots_[i].state == SlotState::Free);
                const int max_active_forks = std::min({attn::kMaxYTreeForks, n_free_slots, std::max(0, kMaxBatchSlots - uma_b)});

                int M_cur = 0;
                int snap_used = 0;
                double E_cur = 0.0;
                double eff_M = 0.0;
                for (int b = 0; b < uma_b; ++b) {
                    const auto& slb = slots_[b_slots[b]];
                    const int rem_ctx_b = static_cast<int>(cfg_.max_ctx_len) - b_pos[b] - 1;
                    const int rem_gen_b = (slb.params.max_tokens > 0) ? (slb.params.max_tokens - slb.generated) : 1000000;
                    if (!b_used_sam[b] && b_neural_k[b] > 0) {
                        const int ke = b_neural_k[b];
                        const int kt = b_k[b];
                        reach_slot[b][0] = 1.0;
                        for (int j = 0; j < ke; ++j) {
                            const double pc = static_cast<double>(slb.adapt.calibrate_conf(b_draft_conf[b][j]));
                            const double pe = std::max(0.02, std::min(0.98, static_cast<double>(slb.adapt.ema_pos_acc[std::min(j, dspark::AdaptiveDepthController::kUmaTrackMax - 1)])));
                            p_slot[b][j] = (j < kDsparkBlock) ? (0.85 * pc + 0.15 * pe)
                                                              : (0.95 * pc + 0.05 * std::max(pc, pe));
                            reach_slot[b][j + 1] = reach_slot[b][j] * p_slot[b][j];
                        }
                        for (int j = ke; j < kt; ++j) {
                            p_slot[b][j] = b_chain_diff_ver[b] ? chain_p(0.95) : chain_p(0.80);
                            reach_slot[b][j + 1] = reach_slot[b][j] * p_slot[b][j];
                        }
                        if (max_active_forks > 0 && slot_ytree[b].num_forks > 0) {
                            const auto& fb = slot_ytree[b].forks[0];
                            const int jd = fb.fork_depth;
                            if (fb.fork_len > 0 && jd < ke && jd <= 4 && p_slot[b][jd] >= 0.15) {
                                const double r2 = std::exp(-0.85 * static_cast<double>(fb.gap));
                                const double tie_scale = std::min(1.0, p_slot[b][jd] / 0.35);
                                const double p_alt_cond = std::max(0.02, std::min(0.58, 0.62 * r2 * tie_scale));
                                const double p_fork_hit = reach_slot[b][jd] * (1.0 - p_slot[b][jd]) * p_alt_cond;
                                double q_cum = 1.0;
                                fgain_b[b][0] = 0.0;
                                fgain_b[b][1] = p_fork_hit;
                                const int f_lim = std::min({fb.fork_len, 8, std::max(0, rem_ctx_b - jd), std::max(0, rem_gen_b - jd)});
                                for (int fl = 2; fl <= f_lim; ++fl) {
                                    double pf_step;
                                    if (fb.fork_is_sam[fl - 1]) {
                                        pf_step = static_cast<double>(fb.fork_cont_conf[fl - 2]);
                                    } else {
                                        const double qc = static_cast<double>(slb.adapt.calibrate_conf(fb.fork_cont_conf[fl - 2]));
                                        const int pos_idx = std::min(dspark::AdaptiveDepthController::kUmaTrackMax - 1, jd + fl - 1);
                                        const double qe = std::max(0.02, std::min(0.98, static_cast<double>(slb.adapt.ema_pos_acc[pos_idx])));
                                        pf_step = 0.85 * qc + 0.15 * qe;
                                    }
                                    q_cum *= pf_step;
                                    fgain_b[b][fl] = fgain_b[b][fl - 1] + p_fork_hit * q_cum;
                                }
                                if (f_lim >= 1) {
                                    fflim_b[b] = f_lim;
                                    fjd_b[b]   = jd;
                                    fok_b[b]   = true;
                                }
                            }
                        }
                        cur_km[b] = 0;
                        cap_km[b] = (p_slot[b][0] < 0.25 && !fok_b[b]) ? std::min(kt, 1) : kt;
                        M_cur += 1;
                        snap_used += 1;
                        eff_M += 1.0;
                        E_cur += 1.0;
                    } else {
                        cur_km[b] = b_k[b];
                        cap_km[b] = b_k[b];
                        M_cur += 1 + b_k[b];
                        snap_used += 1 + b_k[b];
                        eff_M += static_cast<double>(1 + b_k[b]);
                        double r = 1.0;
                        E_cur += 1.0;
                        const double ps = b_used_sam[b] ? 0.92 : 0.65;
                        for (int j = 0; j < b_k[b]; ++j) { r *= ps; E_cur += r; }
                    }
                }
                const double t_draft_paid = std::max(1.2, draft_ms_total);
                const double env_rm = multi_row_ms();
                const bool use_2x_lin = (env_rm > 0.0);
                const double row_ms_v = (env_rm > 0.0) ? env_rm : 4.2;
                const auto pass_ms_f = [&](double M) { return use_2x_lin ? (24.0 + row_ms_v * M) : step_tm_.verify_ms_f(M, uma_b); };
                static const int batch_bucket_env = []() {
                    const char* e = std::getenv("DS41J_BATCH_BUCKET");
                    return e ? std::atoi(e) : -1;
                }();
                const bool use_bucket = (batch_bucket_env >= 0) ? (batch_bucket_env != 0) : (uma_b >= 4);
                const int bucket_step = (uma_b >= 16) ? 16 : ((weights_.world_size >= 2 && uma_b >= 5) ? 8 : 4);
                const double min_gain = use_bucket ? 0.015 : 0.035;
                double best_rate = E_cur / (t_draft_paid + pass_ms_f(eff_M));
                double best_bkt_rate = -1.0;
                int32_t best_bkt_km[kMaxBatchSlots]{};
                int32_t best_bkt_fl[kMaxBatchSlots]{};
                for (int b = 0; b < uma_b; ++b) { bplan.km[b] = cur_km[b]; bplan.fl[b] = 0; }
                if (use_bucket && (M_cur % bucket_step) == 0) {
                    best_bkt_rate = best_rate;
                    for (int b = 0; b < uma_b; ++b) { best_bkt_km[b] = cur_km[b]; best_bkt_fl[b] = 0; }
                }
                int active_f = 0;
                while (M_cur < uma_row_cap) {
                    int best_b = -1;
                    bool best_is_fork = false;
                    double best_ratio = 0.0;
                    double best_dg = 0.0;
                    double best_dm = 1.0;
                    for (int b = 0; b < uma_b; ++b) {
                        if (cur_km[b] < cap_km[b] && snap_used + 1 <= kMaxVerifyRows) {
                            const double dg = reach_slot[b][cur_km[b] + 1];
                            if (dg > best_ratio) {
                                best_ratio = dg;
                                best_dg = dg;
                                best_dm = 1.0;
                                best_b = b;
                                best_is_fork = false;
                            }
                        }
                        if (fok_b[b] && cur_km[b] > fjd_b[b] && cur_fl[b] < fflim_b[b]) {
                            if (cur_fl[b] == 0 && active_f >= max_active_forks) continue;
                            const int snap_need = (cur_fl[b] == 0) ? (1 + fjd_b[b] + 1) : 1;
                            if (snap_used + snap_need > kMaxVerifyRows) continue;
                            const double dg = fgain_b[b][cur_fl[b] + 1] - fgain_b[b][cur_fl[b]];
                            const double dm = (cur_fl[b] == 0) ? 0.78 : 0.88;
                            const double ratio = dg / dm;
                            if (ratio > best_ratio) {
                                best_ratio = ratio;
                                best_dg = dg;
                                best_dm = dm;
                                best_b = b;
                                best_is_fork = true;
                            }
                        }
                    }
                    if (best_b < 0 || best_dg < min_gain) break;
                    if (best_is_fork) {
                        if (cur_fl[best_b] == 0) {
                            ++active_f;
                            snap_used += 1 + fjd_b[best_b] + 1;
                        } else {
                            snap_used += 1;
                        }
                        cur_fl[best_b]++;
                    } else {
                        cur_km[best_b]++;
                        snap_used += 1;
                    }
                    M_cur++;
                    eff_M += best_dm;
                    E_cur += best_dg;
                    const double rate = E_cur / (t_draft_paid + pass_ms_f(eff_M));
                    if (rate > best_rate) {
                        best_rate = rate;
                        for (int b = 0; b < uma_b; ++b) { bplan.km[b] = cur_km[b]; bplan.fl[b] = cur_fl[b]; }
                    }
                    if (use_bucket && (M_cur % bucket_step) == 0 && rate > best_bkt_rate) {
                        best_bkt_rate = rate;
                        for (int b = 0; b < uma_b; ++b) { best_bkt_km[b] = cur_km[b]; best_bkt_fl[b] = cur_fl[b]; }
                    }
                }
                // Snap B>=4 to clean multiple-of-8 (B>=5) / multiple-of-4 (B==4) CUDA Graph buckets (0-ULP exact!)
                if (use_bucket && best_bkt_rate >= 0.90 * best_rate) {
                    best_rate = best_bkt_rate;
                    for (int b = 0; b < uma_b; ++b) { bplan.km[b] = best_bkt_km[b]; bplan.fl[b] = best_bkt_fl[b]; }
                }
                if (use_2x_lin) {
                    g_multi_gain = 0.9 * g_multi_gain + 0.1 * best_rate * pass_ms_f(static_cast<double>(uma_b)) / uma_b;
                    if (g_multi_gain < 1.0) g_multi_pause = 12;
                }
            }
            if (comm_.is_distributed()) {
                sync_step(&bplan, sizeof(bplan));
            }
            for (int b = 0; b < uma_b; ++b) {
                if (!b_used_sam[b] && b_neural_k[b] > 0) {
                    b_k[b] = bplan.km[b];
                    b_neural_k[b] = std::min(b_neural_k[b], bplan.km[b]);
                    if (slot_ytree[b].num_forks > 0) {
                        auto& fb = slot_ytree[b].forks[0];
                        fb.fork_len = (bplan.km[b] > fb.fork_depth) ? bplan.fl[b] : 0;
                    }
                } else {
                    slot_ytree[b].num_forks = 0;
                }
            }
        }

        if (uma_b == 1 && !b_used_sam[0] && b_neural_k[0] > 0 && conf_plan_on && force_k_env < 0) {
            constexpr int kMaxF = dspark::YTreeForkOut::kMaxForks;
            int32_t plan_f[1 + kMaxF]{};
            plan_f[0] = b_k[0];
            for (int f = 0; f < ytree_fork.num_forks && f < kMaxF; ++f) plan_f[1 + f] = ytree_fork.forks[f].fork_len;
            if (weights_.rank == 0) {
                const auto& sl0 = slots_[b_slots[0]];
                const int ke    = b_neural_k[0];
                const int k_tot = b_k[0];
                const int nf    = std::min(ytree_fork.num_forks, kMaxF);
                const int rem_ctx0 = static_cast<int>(cfg_.max_ctx_len) - b_pos[0] - 1;
                const int rem_gen0 = (sl0.params.max_tokens > 0) ? (sl0.params.max_tokens - sl0.generated) : 1000000;
                int n_free_slots = 0;
                for (int i = n_slots - 1; i >= 0; --i) {
                    if (slots_[i].state == SlotState::Free) ++n_free_slots;
                }
                const int max_active_forks = std::min(nf, n_free_slots);

                double p[32]{};
                int nj = 0;
                for (int j = 0; j < ke; ++j) {
                    if (b_draft_is_sam[0][j]) {
                        p[j] = static_cast<double>(b_draft_conf[0][j]);
                    } else {
                        const double pc = static_cast<double>(sl0.adapt.calibrate_conf(b_draft_conf[0][j]));
                        const double pe = std::max(0.02, std::min(0.98, static_cast<double>(sl0.adapt.ema_pos_acc[std::min(nj, dspark::AdaptiveDepthController::kUmaTrackMax - 1)])));
                        p[j] = (nj < kDsparkBlock) ? (0.85 * pc + 0.15 * pe)
                                                   : (0.95 * pc + 0.05 * std::max(pc, pe));
                        ++nj;
                    }
                }
                for (int j = ke; j < k_tot; ++j) p[j] = b_chain_diff_ver[0] ? chain_p(0.95) : chain_p(0.80);

                double E_main[33]{}, reach[33]{};
                E_main[0] = 1.0; reach[0] = 1.0;
                for (int j = 0; j < k_tot; ++j) {
                    reach[j + 1]  = reach[j] * p[j];
                    E_main[j + 1] = E_main[j] + reach[j + 1];
                }

                // Precompute exact concave marginal gains for each distinct candidate fork f = 0..nf-1
                double fork_gain[kMaxF][17]{};
                int    fork_flim[kMaxF]{};
                bool   fork_ok[kMaxF]{};
                for (int f = 0; f < nf; ++f) {
                    const auto& fb = ytree_fork.forks[f];
                    const int jd = fb.fork_depth;
                    if (fb.fork_len > 0 && jd < ke && jd <= 7 && p[jd] >= 0.18) {
                        const double r2 = std::exp(-0.85 * static_cast<double>(fb.gap));
                        const double tie_scale = std::min(1.0, p[jd] / 0.35);
                        const double p_alt_cond = std::max(0.02, std::min(0.58, 0.62 * r2 * tie_scale));
                        const double p_fork_hit = reach[jd] * (1.0 - p[jd]) * p_alt_cond;
                        double q_cum = 1.0;
                        fork_gain[f][0] = 0.0;
                        fork_gain[f][1] = p_fork_hit;
                        const int f_lim = std::min(fb.fork_len, 12);
                        for (int fl = 2; fl <= f_lim; ++fl) {
                            double pf_step;
                            if (fb.fork_is_sam[fl - 1]) {
                                pf_step = static_cast<double>(fb.fork_cont_conf[fl - 2]);
                            } else {
                                const double qc = static_cast<double>(sl0.adapt.calibrate_conf(fb.fork_cont_conf[fl - 2]));
                                const int pos_idx = std::min(dspark::AdaptiveDepthController::kUmaTrackMax - 1, jd + fl - 1);
                                const double qe = std::max(0.02, std::min(0.98, static_cast<double>(sl0.adapt.ema_pos_acc[pos_idx])));
                                pf_step = 0.85 * qc + 0.15 * qe;
                            }
                            q_cum *= pf_step;
                            fork_gain[f][fl] = fork_gain[f][fl - 1] + p_fork_hit * q_cum;
                        }
                        fork_flim[f] = f_lim;
                        fork_ok[f]   = true;
                    }
                }

                // One user on two Sparks: price verify rows 3, 4 and 5 at their measured cost instead of the fitted line
                // (DS41J_SPRINT_PRICE=0: fitted line only). The intercept, the forks and longer drafts keep the fitted costs.
                static const bool sprint_price = [] {
                    const char* e = std::getenv("DS41J_SPRINT_PRICE");
                    return !e || (e[0] == '1' && !e[1]);
                }();
                auto row_ms = [&](double m) {
                    if (m <= 2.0) return step_tm_.verify_ms(static_cast<int>(m));
                    double ms = step_tm_.verify_ms(2);
                    const double r3 = (weights_.world_size >= 4) ? 2.65 : 4.943;
                    const double r4 = (weights_.world_size >= 4) ? 2.40 : 4.411;
                    const double r5 = (weights_.world_size >= 4) ? 2.20 : 3.664;
                    ms += r3 * std::min(1.0, m - 2.0);
                    if (m > 3.0) ms += r4 * std::min(1.0, m - 3.0);
                    if (m > 4.0) ms += r5 * std::min(1.0, m - 4.0);
                    if (m > 5.0) ms += step_tm_.verify_ms_f(m) - step_tm_.verify_ms_f(5.0);
                    return ms;
                };
                // DS41J_ROW_MS="a,b,c,d": ms for row 3, 4, 5 and for every row after that, instead of the prices above.
                static const std::array<double, 4> row_env = [] {
                    std::array<double, 4> v{};
                    const char* e = std::getenv("DS41J_ROW_MS");
                    if (e && std::sscanf(e, "%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3]) != 4) v[0] = 0.0;
                    return v;
                }();
                auto price_ms = [&](double m) {
                    if (row_env[0] <= 0.0) return row_ms(m);
                    if (m <= 2.0) return step_tm_.verify_ms(static_cast<int>(m));
                    double ms = step_tm_.verify_ms(2);
                    for (int r = 0; m > 2.0 + r; ++r) ms += row_env[std::min(r, 3)] * std::min(1.0, m - 2.0 - r);
                    return ms;
                };
                const double t_draft_paid = std::max(1.2, draft_ms_total);
                int best_km = 0;
                int best_fl[kMaxF]{};
                double best_rate = E_main[0] / (t_draft_paid + step_tm_.verify_ms(1));
                const int max_km_cand = (p[0] < 0.25) ? std::min(k_tot, 1) : k_tot;
                for (int km = 1; km <= max_km_cand; ++km) {
                    const double rate = E_main[km] / (t_draft_paid + (sprint_price ? price_ms(1.0 + km) : step_tm_.verify_ms(1 + km)));
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_km = km;
                        for (int f = 0; f < kMaxF; ++f) best_fl[f] = 0;
                    }
                    if (max_active_forks <= 0) continue;
                    // Exact greedy concave marginal-gain tree optimizer across up to 3 mutually exclusive forks!
                    constexpr int fork_m_cap = 24;
                    int cur_fl[kMaxF]{};
                    int cap_fl[kMaxF]{};
                    for (int f = 0; f < nf; ++f) {
                        const int jd = ytree_fork.forks[f].fork_depth;
                        cap_fl[f] = (fork_ok[f] && km > jd)
                            ? std::min({fork_flim[f], std::max(0, rem_ctx0 - jd), std::max(0, rem_gen0 - jd)}) : 0;
                    }
                    int phys_m = 1 + km;
                    int active_f = 0;
                    double E_tot = E_main[km];
                    double eff_m = static_cast<double>(1 + km);
                    while (phys_m < fork_m_cap) {
                        int pick_f = -1;
                        double pick_ratio = 0.0;
                        double pick_dg = 0.0;
                        double pick_dm = 0.0;
                        for (int f = 0; f < nf; ++f) {
                            if (cur_fl[f] >= cap_fl[f]) continue;
                            if (cur_fl[f] == 0 && active_f >= max_active_forks) continue;
                            const double dg = fork_gain[f][cur_fl[f] + 1] - fork_gain[f][cur_fl[f]];
                            const double dm = (cur_fl[f] == 0) ? 0.72 : 0.85;
                            const double ratio = dg / dm;
                            if (ratio > pick_ratio) {
                                pick_ratio = ratio;
                                pick_f = f;
                                pick_dg = dg;
                                pick_dm = dm;
                            }
                        }
                        if (pick_f < 0 || pick_dg < 0.02) break;
                        if (cur_fl[pick_f] == 0) ++active_f;
                        cur_fl[pick_f]++;
                        phys_m++;
                        E_tot += pick_dg;
                        eff_m += pick_dm;
                        const double f_rate = E_tot / (t_draft_paid + (sprint_price ? price_ms(eff_m) : step_tm_.verify_ms_f(eff_m)));
                        if (f_rate > best_rate) {
                            best_rate = f_rate;
                            best_km = km;
                            for (int f = 0; f < kMaxF; ++f) best_fl[f] = cur_fl[f];
                        }
                    }
                }
                plan_f[0] = best_km;
                for (int f = 0; f < kMaxF; ++f) plan_f[1 + f] = best_fl[f];
            }
            if (comm_.is_distributed()) sync_step(plan_f, sizeof(plan_f));
            b_k[0] = plan_f[0];
            b_neural_k[0] = std::min(b_neural_k[0], plan_f[0]);
            for (int f = 0; f < ytree_fork.num_forks && f < kMaxF; ++f) {
                ytree_fork.forks[f].fork_len = (plan_f[0] > ytree_fork.forks[f].fork_depth) ? plan_f[1 + f] : 0;
            }
        }

        hostt::lap(hostt::kPick);
        // Build verification segments + optional Zero-Duplicate Y-Tree Fork segment!
        BatchSegment segs_u[kMaxBatchSlots]{};
        int32_t batch_toks_u[kMaxVerifyRows]{};
        uint64_t row_seeds_u[kMaxVerifyRows]{};
        uint64_t row_steps_u[kMaxVerifyRows]{};
        float    row_temps_u[kMaxVerifyRows]{};
        float    row_topps_u[kMaxVerifyRows]{};
        int32_t  row_topks_u[kMaxVerifyRows]{};
        float    row_minps_u[kMaxVerifyRows]{};
        int total_M = 0;

        for (int b = 0; b < uma_b; ++b) {
            const int sid = b_slots[b];
            auto& sl = slots_[sid];
            const int cur_seq = b_pos[b];
            const int K_b = b_k[b];
            const int row_off = total_M;
            const int row_len = 1 + K_b;
            segs_u[b].slot_idx        = sid;
            segs_u[b].start_pos       = cur_seq;
            segs_u[b].row_off         = row_off;
            segs_u[b].row_len         = row_len;
            segs_u[b].fork_prefix_len = 0;
            for (int k = 1; k <= 3; ++k) {
                segs_u[b].prev3[3 - k] = (cur_seq - k >= 0 && cur_seq - k < static_cast<int>(sl.tokens.size()))
                    ? sl.tokens[cur_seq - k] : kEngramPadTokenId;
            }
            batch_toks_u[row_off] = sl.pending_tok;
            for (int j = 0; j < K_b; ++j) batch_toks_u[row_off + 1 + j] = b_draft_toks[b][j];
            for (int j = 0; j < row_len; ++j) {
                const int m = row_off + j;
                row_seeds_u[m] = sl.params.seed;
                row_steps_u[m] = static_cast<uint64_t>(cur_seq + 1 + j);
                row_temps_u[m] = sl.params.temperature;
                row_topps_u[m] = sl.params.top_p;
                row_topks_u[m] = sl.params.top_k;
                row_minps_u[m] = sl.samp_ext.min_p;
            }
            total_M += row_len;
        }

        constexpr int kMaxExecF = attn::kMaxYTreeForks;
        int B_exec = uma_b;
        int num_forks_exec = 0;
        int fork_parent_b[kMaxExecF]{};
        int fork_src_idx[kMaxExecF]{};
        int fork_sids[kMaxExecF]{};
        int fork_row_offs[kMaxExecF]{};
        int fork_len_effs[kMaxExecF]{};
        int fork_jds[kMaxExecF]{};
        int fork_snap_offs[kMaxExecF]{};
        for (int i = 0; i < kMaxExecF; ++i) { fork_sids[i] = -1; fork_row_offs[i] = -1; }
        int total_fork_rows = 0;
        const int M_main_exec = total_M;
        int fork_snap_cur = M_main_exec;
        {
            bool used_free[kMaxBatchSlots * 8]{};
            const int row_lim_fork = (uma_b == 1) ? 24 : uma_row_cap;
            for (int b = 0; b < uma_b; ++b) {
                if (b_used_sam[b] || slot_ytree[b].num_forks <= 0) continue;
                const auto& slb = slots_[b_slots[b]];
                const int rem_ctx_b = static_cast<int>(cfg_.max_ctx_len) - b_pos[b] - 1;
                const int rem_gen_b = (slb.params.max_tokens > 0) ? (slb.params.max_tokens - slb.generated) : 1000000;
                const int max_f_b = (uma_b == 1) ? dspark::YTreeForkOut::kMaxForks : 1;
                for (int f = 0; f < slot_ytree[b].num_forks && f < max_f_b &&
                                num_forks_exec < kMaxExecF && B_exec < kMaxBatchSlots; ++f) {
                    const auto& fb = slot_ytree[b].forks[f];
                    const int fjd = fb.fork_depth;
                    if (fb.fork_len <= 0 || b_k[b] <= fjd || fjd > 7) continue;
                    const int fplen = 1 + fjd;
                    const int max_flen = std::min({fb.fork_len, row_lim_fork - total_M,
                                                   kMaxVerifyRows - fork_snap_cur - fplen,
                                                   std::max(0, rem_ctx_b - fjd), std::max(0, rem_gen_b - fjd)});
                    if (max_flen < 1) continue;
                    int fsid = -1;
                    for (int i = n_slots - 1; i >= 0; --i) {
                        if (slots_[i].state == SlotState::Free && (i >= kMaxBatchSlots * 8 || !used_free[i])) {
                            fsid = i;
                            break;
                        }
                    }
                    if (fsid < 0) break;
                    if (!kv_pool_.fork_prefix(b_slots[b], fsid, b_pos[b], stream_)) continue;
                    if (fsid < kMaxBatchSlots * 8) used_free[fsid] = true;

                    const int fi = num_forks_exec++;
                    fork_parent_b[fi]  = b;
                    fork_src_idx[fi]   = f;
                    fork_sids[fi]      = fsid;
                    fork_row_offs[fi]  = total_M;
                    fork_len_effs[fi]  = max_flen;
                    fork_jds[fi]       = fjd;
                    fork_snap_offs[fi] = fork_snap_cur;
                    fork_snap_cur     += fplen + max_flen;

                    auto& sg = segs_u[uma_b + fi];
                    sg.slot_idx        = fsid;
                    sg.start_pos       = b_pos[b] + fplen;
                    sg.row_off         = total_M;
                    sg.row_len         = max_flen;
                    sg.fork_prefix_len = fplen;
                    sg.fork_parent_seg = b;
                    for (int fj = 0; fj < max_flen; ++fj) batch_toks_u[total_M + fj] = fb.fork_toks[fj];
                    int32_t hchain[16]{};
                    hchain[0] = segs_u[b].prev3[0];
                    hchain[1] = segs_u[b].prev3[1];
                    hchain[2] = segs_u[b].prev3[2];
                    hchain[3] = slb.pending_tok;
                    for (int j = 0; j < fjd; ++j) hchain[4 + j] = b_draft_toks[b][j];
                    const int hlen = 4 + fjd;
                    sg.prev3[0] = hchain[hlen - 3];
                    sg.prev3[1] = hchain[hlen - 2];
                    sg.prev3[2] = hchain[hlen - 1];
                    for (int fj = 0; fj < max_flen; ++fj) {
                        const int m = total_M + fj;
                        row_seeds_u[m] = slb.params.seed;
                        row_steps_u[m] = static_cast<uint64_t>(b_pos[b] + fplen + 1 + fj);
                        row_temps_u[m] = slb.params.temperature;
                        row_topps_u[m] = slb.params.top_p;
                        row_topks_u[m] = slb.params.top_k;
                        row_minps_u[m] = slb.samp_ext.min_p;
                    }
                    total_M += max_flen;
                    total_fork_rows += max_flen;
                    B_exec = uma_b + num_forks_exec;
                }
            }
        }

        // Start async SSD-resident Engram L1 prefetch immediately before KV snapshots!
        const bool fetch_engram_early = (engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0);
        if (fetch_engram_early) {
            if (next_l1_prefetched_) {
                engram_.wait_prefetch(0);
                next_l1_prefetched_ = false;
            }
            if (engram_h2d_pending_[0]) {
                CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[0]));
                engram_h2d_pending_[0] = false;
            }
            for (int b = 0; b < B_exec; ++b) {
                const auto& sg = segs_u[b];
                engram_.hash_span(sg.prev3, batch_toks_u + sg.row_off, sg.row_len,
                                  h_rows_l1_.data()  + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok,
                                  h_rows_l14_.data() + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok);
            }
            engram_.begin_prefetch_packed_fp8(0, h_rows_l1_.data(), total_M, h_engram_l1_);
        }

        // Non-overlapping snapshots for main segments & all Multi-Fork Y-Tree segments!
        for (int b = 0; b < uma_b; ++b) {
            if (b_k[b] > 0) {
                kv_pool_.snapshot_verify_rows(segs_u[b].slot_idx, segs_u[b].start_pos, segs_u[b].row_off, segs_u[b].row_len, stream_);
            }
        }
        for (int fi = 0; fi < num_forks_exec; ++fi) {
            const int pb = fork_parent_b[fi];
            const int f_tot = segs_u[uma_b + fi].fork_prefix_len + fork_len_effs[fi];
            kv_pool_.snapshot_verify_rows(fork_sids[fi], b_pos[pb], fork_snap_offs[fi], f_tot, stream_);
        }

        bool all_greedy_exact = true;
        for (int b = 0; b < uma_b; ++b) {
            const auto& sl = slots_[segs_u[b].slot_idx];
            if (sl.has_logit_mask ||
                sl.params.temperature > 1e-6f ||
                sl.samp_ext.repetition_penalty != 1.0f ||
                sl.samp_ext.presence_penalty != 0.0f ||
                sl.samp_ext.frequency_penalty != 0.0f) {
                all_greedy_exact = false;
                break;
            }
        }
        const bool need_dspark_taps = (!disable_spec_ && dspark_.available());
        captured_graph_in_step_ = false;
        auto tv0 = Clock::now();
        hostt::lap(hostt::kPrep);
        forward_batch_meta(segs_u, B_exec, total_M, batch_toks_u, /*engram_l1_prefetched=*/fetch_engram_early,
                           need_dspark_taps, all_greedy_exact);

        // Build exact per-row penalties if any slot requested repetition/presence/frequency penalty
        std::vector<kernels::PenaltyEntry> batch_pen_u;
        for (int b = 0; b < uma_b; ++b) {
            const auto& sl = slots_[segs_u[b].slot_idx];
            const bool has_rep = (sl.samp_ext.repetition_penalty != 1.0f && sl.samp_ext.repetition_penalty > 0.0f);
            const bool has_pf  = (sl.samp_ext.presence_penalty != 0.0f || sl.samp_ext.frequency_penalty != 0.0f);
            if (!has_rep && !has_pf) continue;
            const int ro = segs_u[b].row_off, rl = segs_u[b].row_len;
            for (int j = 0; j < rl; ++j) {
                const int m = ro + j;
                std::unordered_map<int32_t, std::pair<int32_t, int32_t>> row_cnt;
                if (has_rep) {
                    for (const auto& kv : sl.all_tok_cnt) {
                        int lid = kv.first - vocab_offset_;
                        if (lid >= 0 && lid < v_local_) row_cnt[lid].first += kv.second;
                    }
                }
                if (has_pf) {
                    for (const auto& kv : sl.gen_tok_cnt) {
                        int lid = kv.first - vocab_offset_;
                        if (lid >= 0 && lid < v_local_) row_cnt[lid].second += kv.second;
                    }
                }
                for (int d = 0; d < j; ++d) {
                    int lid = b_draft_toks[b][d] - vocab_offset_;
                    if (lid >= 0 && lid < v_local_) {
                        if (has_rep) row_cnt[lid].first += 1;
                        if (has_pf)  row_cnt[lid].second += 1;
                    }
                }
                for (const auto& kv : row_cnt) {
                    float rp = (has_rep && kv.second.first > 0) ? sl.samp_ext.repetition_penalty : 1.0f;
                    float ap = (has_pf && kv.second.second > 0)
                                   ? (sl.samp_ext.presence_penalty + sl.samp_ext.frequency_penalty * static_cast<float>(kv.second.second))
                                   : 0.0f;
                    if (rp != 1.0f || ap != 0.0f) batch_pen_u.push_back(kernels::PenaltyEntry{m, kv.first, rp, ap});
                }
            }
        }

        for (int b = 0; b < uma_b; ++b) {
            if (slots_[segs_u[b].slot_idx].has_logit_mask) {
                apply_logit_mask_for_slot(segs_u[b].row_off, segs_u[b].slot_idx);
            }
        }

        int32_t all_target_toks[kMaxVerifyRows]{};
        sample_rows_batch(total_M, row_seeds_u, row_steps_u, row_temps_u, row_topps_u, row_topks_u,
                          all_target_toks, row_minps_u, batch_pen_u.empty() ? nullptr : &batch_pen_u);
        if (table_status_ != JANGHT_OK) return table_status_;
        hostt::lap(hostt::kVerify);
        const double verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

        if (weights_.rank == 0) {
            if (num_forks_exec == 0 && !captured_graph_in_step_) {
                step_tm_.observe_verify(total_M, verify_ms, uma_b);
            }
            if (n_neural > 0 && total_neural_k > 0 && b0_sam_prefix_len == 0 && !captured_graph_in_step_) {
                step_tm_.observe_draft(std::max(1, total_neural_k / n_neural), draft_ms_total, n_neural);
            }
        }

        // Verify, commit partial KV / adopt winning Multi-Fork Y-Tree branch, update HFD & Platt EMA, seed DSpark, emit tokens!
        int  win_fi0 = -1;
        int  dbg_n_acc0 = 0;
        int  dbg_fork_wins = 0;
        int32_t merged_fork_drafts[32]{};
        uint8_t merged_fork_is_sam[32]{};
        int seed_slots[kMaxVerifyRows]{}, seed_offs[kMaxVerifyRows]{}, seed_starts[kMaxVerifyRows]{}, seed_commits[kMaxVerifyRows]{};
        int fin_slots[kMaxBatchSlots]{};
        int n_seed = 0, n_fin = 0;

        for (int b = 0; b < uma_b; ++b) {
            const int sid     = segs_u[b].slot_idx;
            auto& sl          = slots_[sid];
            const int cur_seq = segs_u[b].start_pos;
            const int ro      = segs_u[b].row_off;
            const int M_b     = segs_u[b].row_len;
            const int K_b     = b_k[b];
            const bool u_sam  = b_used_sam[b];

            int n_acc = 0;
            for (int j = 0; j < K_b; ++j) {
                if (all_target_toks[ro + j] == b_draft_toks[b][j]) ++n_acc;
                else break;
            }
            int32_t bonus_or_fix_tok = all_target_toks[ro + n_acc];
            const int32_t* active_drafts = b_draft_toks[b];
            const uint8_t* active_is_sam = b_draft_is_sam[b];

            int win_fi_b = -1;
            int b_fork_rows = 0;
            if (num_forks_exec > 0) {
                for (int fi = 0; fi < num_forks_exec; ++fi) {
                    if (fork_parent_b[fi] != b) continue;
                    b_fork_rows += fork_len_effs[fi];
                    if (win_fi_b >= 0) continue;
                    const int fjd = fork_jds[fi];
                    const auto& fb = slot_ytree[b].forks[fork_src_idx[fi]];
                    if (n_acc == fjd && fork_sids[fi] >= 0 && fork_len_effs[fi] > 0 &&
                        all_target_toks[ro + fjd] == fb.fork_toks[0]) {
                        win_fi_b = fi;
                        int fork_acc = 1;
                        for (int fj = 1; fj < fork_len_effs[fi]; ++fj) {
                            if (all_target_toks[fork_row_offs[fi] + fj - 1] == fb.fork_toks[fj]) ++fork_acc;
                            else break;
                        }
                        for (int j = 0; j < fjd; ++j) {
                            merged_fork_drafts[j] = b_draft_toks[b][j];
                            merged_fork_is_sam[j] = b_draft_is_sam[b][j];
                        }
                        for (int fj = 0; fj < fork_acc; ++fj) {
                            merged_fork_drafts[fjd + fj] = fb.fork_toks[fj];
                            merged_fork_is_sam[fjd + fj] = fb.fork_is_sam[fj];
                        }
                        n_acc            = fjd + fork_acc;
                        bonus_or_fix_tok = all_target_toks[fork_row_offs[fi] + fork_acc - 1];
                        active_drafts    = merged_fork_drafts;
                        active_is_sam    = merged_fork_is_sam;
                    }
                }
            }
            if (sl.think_loop.apply_verify(sl.tokens, active_drafts, n_acc, bonus_or_fix_tok,
                                           kEosTokenId, sl.ignore_eos, weights_.rank)) {
                if (win_fi_b >= 0 && n_acc <= fork_jds[win_fi_b]) {
                    win_fi_b = -1;
                }
            }
            const bool ytree_hit = (win_fi_b >= 0);
            if (ytree_hit) ++dbg_fork_wins;
            if (b == 0) { dbg_n_acc0 = n_acc; win_fi0 = win_fi_b; }
            if (b == 0 && uma_b == 1 && b0_sam_alt_len >= 2) {   // was the copy found for this step right, used or not?
                int seen = std::min(b0_sam_alt_len, n_acc + 1), same = 0;
                if (u_sam) { seen = K_b; same = n_acc; }
                else while (same < seen && b0_sam_alt_toks[same] == (same < n_acc ? active_drafts[same] : bonus_or_fix_tok)) ++same;
                sl.adapt.copies.note(b0_sam_len, b0_sam_mlen, b0_sam_dv_saved, same, same < seen);
            }

            // HFD-1214 Lite sparse PA update on greedy misses (ZERO RoCE, 100% 0-ULP lossless!)
            if (!disable_spec_ && sl.params.temperature <= 1e-6f && dspark_.hfd_active()) {
                if (ytree_hit) {
                    const int fjd = fork_jds[win_fi_b];
                    const auto& fb = slot_ytree[b].forks[fork_src_idx[win_fi_b]];
                    const int32_t ptok = (fjd == 0) ? sl.pending_tok : b_draft_toks[b][fjd - 1];
                    dspark_.update_hfd_greedy_miss(sid, ptok, fb.fork_toks[0], b_draft_toks[b][fjd], stream_);
                } else if (K_b > 0 && n_acc < K_b) {
                    const int32_t ptok = (n_acc == 0) ? sl.pending_tok : b_draft_toks[b][n_acc - 1];
                    dspark_.update_hfd_greedy_miss(sid, ptok, bonus_or_fix_tok, b_draft_toks[b][n_acc], stream_);
                } else if (K_b == 0 && orig_neural_k[b] > 0 && bonus_or_fix_tok != b_draft_toks[b][0]) {
                    dspark_.update_hfd_greedy_miss(sid, sl.pending_tok, bonus_or_fix_tok, b_draft_toks[b][0], stream_);
                }
            }

            const int n_commit = 1 + n_acc;
            if (K_b > 0) {
                if (ytree_hit && fork_sids[win_fi_b] >= 0) {
                    kv_pool_.commit_verify_partial_ex(fork_sids[win_fi_b], cur_seq, fork_snap_offs[win_fi_b],
                                                      segs_u[uma_b + win_fi_b].fork_prefix_len + fork_len_effs[win_fi_b], n_commit, stream_);
                    kv_pool_.adopt_slot_move(fork_sids[win_fi_b], sid, stream_);
                    for (int fi = 0; fi < num_forks_exec; ++fi) {
                        if (fork_parent_b[fi] == b && fi != win_fi_b && fork_sids[fi] >= 0) {
                            kv_pool_.free_slot(fork_sids[fi], stream_);
                        }
                    }
                    draft_tokens_total_.fetch_add(static_cast<uint64_t>(K_b + b_fork_rows));
                } else {
                    kv_pool_.commit_verify_partial_ex(sid, cur_seq, ro, M_b, n_commit, stream_);
                    if (b_fork_rows > 0) {
                        for (int fi = 0; fi < num_forks_exec; ++fi) {
                            if (fork_parent_b[fi] == b && fork_sids[fi] >= 0) {
                                kv_pool_.free_slot(fork_sids[fi], stream_);
                            }
                        }
                        draft_tokens_total_.fetch_add(static_cast<uint64_t>(K_b + b_fork_rows));
                    } else {
                        draft_tokens_total_.fetch_add(static_cast<uint64_t>(K_b));
                    }
                }
                accepted_tokens_total_.fetch_add(static_cast<uint64_t>(n_acc));
                int sam_acc_b = 0;
                for (int j = 0; j < n_acc; ++j) {
                    if (u_sam || active_is_sam[j]) ++sam_acc_b;
                }
                if (sam_acc_b > 0) sam_accepted_total_.fetch_add(static_cast<uint64_t>(sam_acc_b));
                spec_slot_steps_total_.fetch_add(1);

                const int nk = b_neural_k[b];
                if (!u_sam && nk > 0) {
                    float neural_confs[32]{};
                    int n_sent_n = 0, n_acc_n = 0;
                    const int lim_obs = ytree_hit ? fork_jds[win_fi_b] : K_b;
                    for (int j = 0; j < lim_obs; ++j) {
                        if (b_draft_is_sam[b][j]) {
                            if (j >= n_acc) break;
                            continue;
                        }
                        neural_confs[n_sent_n++] = b_draft_conf[b][j];
                        if (j < n_acc) ++n_acc_n;
                        else break;
                    }
                    if (n_sent_n > 0) {
                        float sc = 0.0f;
                        for (int j = 0; j < n_sent_n; ++j) sc += neural_confs[j];
                        sl.adapt.observe_conf(n_sent_n, n_acc_n, neural_confs);
                        sl.adapt.observe_uma(n_sent_n, n_acc_n, sc / static_cast<float>(n_sent_n), false);
                    } else {
                        sl.adapt.observe_uma(K_b, n_acc, 0.95f, true);
                    }
                } else {
                    sl.adapt.observe_uma(K_b, n_acc, u_sam ? 0.9f : 0.5f, u_sam);
                }
            } else if (!disable_spec_ && dspark_.available()) {
                if (orig_neural_k[b] > 0) {
                    const int y0 = (all_target_toks[ro] == b_draft_toks[b][0]) ? 1 : 0;
                    sl.adapt.observe_conf(1, y0, b_draft_conf[b]);
                    sl.adapt.observe_uma(1, y0, b_draft_conf[b][0], false);
                } else {
                    sl.adapt.observe_skip();
                }
            }

            if (need_dspark_taps) {
                if (ytree_hit && fork_sids[win_fi_b] >= 0) {
                    const int pref_c = 1 + fork_jds[win_fi_b];
                    const int fork_c = n_commit - pref_c;
                    seed_slots[n_seed] = sid; seed_offs[n_seed] = ro; seed_starts[n_seed] = cur_seq; seed_commits[n_seed] = pref_c; ++n_seed;
                    if (fork_c > 0) {
                        seed_slots[n_seed] = sid; seed_offs[n_seed] = fork_row_offs[win_fi_b]; seed_starts[n_seed] = cur_seq + pref_c; seed_commits[n_seed] = fork_c; ++n_seed;
                    }
                } else {
                    seed_slots[n_seed] = sid; seed_offs[n_seed] = ro; seed_starts[n_seed] = cur_seq; seed_commits[n_seed] = n_commit; ++n_seed;
                }
            }

            bool finished = false;
            const bool sl_has_rep = (sl.samp_ext.repetition_penalty != 1.0f && sl.samp_ext.repetition_penalty > 0.0f);
            const bool sl_has_pf  = (sl.samp_ext.presence_penalty != 0.0f || sl.samp_ext.frequency_penalty != 0.0f);
            for (int j = 0; j < n_acc && !finished; ++j) {
                int32_t tok = active_drafts[j];
                sl.generated++;
                sl.tokens.push_back(tok);
                if (sl_has_rep) sl.all_tok_cnt[tok]++;
                if (sl_has_pf)  sl.gen_tok_cnt[tok]++;
                if (cfg_.enable_sam_draft) sl.sam.feed_one(tok);
                bool eos = (!sl.ignore_eos && tok == kEosTokenId);
                bool hit_max = (sl.params.max_tokens > 0 && sl.generated >= sl.params.max_tokens) ||
                               (sl.tokens.size() >= cfg_.max_ctx_len);
                finished = eos || hit_max;
                push_out(sl.request_id, tok, finished, eos ? 1u : (hit_max ? 2u : 0u), u_sam || (active_is_sam[j] != 0u));
            }
            if (!finished) {
                int32_t next_tok = bonus_or_fix_tok;
                if (next_tok == kNumericalFaultToken) {
                    if (weights_.rank == 0) {
                        std::fprintf(stderr, "[ds41j] Numerical fault (NaN/Inf logit) on req=%llu; quarantining KV\n",
                                     static_cast<unsigned long long>(sl.request_id));
                    }
                    sl.bypass_cache = true;
                    push_out(sl.request_id, 0, true, JANGHT_STOP_CANCELLED, false);
                    finished = true;
                } else {
                    sl.generated++;
                    sl.pending_tok = next_tok;
                    sl.tokens.push_back(next_tok);
                    if (sl_has_rep) sl.all_tok_cnt[next_tok]++;
                    if (sl_has_pf)  sl.gen_tok_cnt[next_tok]++;
                    if (cfg_.enable_sam_draft) sl.sam.feed_one(next_tok);
                    bool eos = (!sl.ignore_eos && next_tok == kEosTokenId);
                    bool hit_max = (sl.params.max_tokens > 0 && sl.generated >= sl.params.max_tokens) ||
                                   (sl.tokens.size() >= cfg_.max_ctx_len);
                    finished = eos || hit_max;
                    push_out(sl.request_id, next_tok, finished, eos ? 1u : (hit_max ? 2u : 0u), false);
                }
            }
            if (finished) {
                fin_slots[n_fin++] = sid;
            } else if (cfg_.enable_prefix_reuse && !sl.bypass_cache && (sl.generated - sl.last_ckpt_gen >= 512)) {
                maybe_capture_checkpoint(sid, /*force=*/false);
                sl.last_ckpt_gen = sl.generated;
            }
        }

        if (n_seed > 0) {
            dspark_.commit_precomputed_seed_batch(n_seed, seed_slots, seed_offs, seed_starts, seed_commits, total_M, stream_);
        }
        for (int f = 0; f < n_fin; ++f) {
            park_or_free_slot(fin_slots[f], /*allow_park=*/true);
        }
        stop_if_pool_full(b_slots, uma_b, out_tokens, n_out);

        // End-of-Step Next-Anchor Engram LRU Warm-up (L1 + L14)!
        if (fetch_engram_early && !h_engram_warm_l1_.empty()) {
            int64_t warm_l1[kMaxVerifyRows * kEngramRowsPerTok];
            int64_t warm_l14[kMaxVerifyRows * kEngramRowsPerTok];
            int n_warm = 0;
            for (int b = 0; b < uma_b && n_warm < kMaxVerifyRows; ++b) {
                const int sid = b_slots[b];
                const auto& sl = slots_[sid];
                if (sl.state != SlotState::Decode || sl.pending_tok < 0) continue;
                const int next_pos = kv_pool_.slot(sid).seq_len;
                int32_t np3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
                for (int k = 1; k <= 3; ++k) {
                    if (next_pos - k >= 0 && next_pos - k < static_cast<int>(sl.tokens.size())) {
                        np3[3 - k] = sl.tokens[next_pos - k];
                    }
                }
                engram_.hash_span(np3, &sl.pending_tok, 1,
                                  warm_l1  + static_cast<size_t>(n_warm) * kEngramRowsPerTok,
                                  warm_l14 + static_cast<size_t>(n_warm) * kEngramRowsPerTok);
                ++n_warm;
            }
            if (n_warm > 0) {
                engram_.begin_prefetch_packed_fp8(0, warm_l1,  n_warm, h_engram_warm_l1_.data());
                engram_.begin_prefetch_packed_fp8(1, warm_l14, n_warm, h_engram_warm_l14_.data());
            }
        }

        hostt::lap(hostt::kPost);
        hostt::step_done(weights_.rank);
        if (weights_.rank == 0) {
            static const bool dbg_spec = (std::getenv("DS41J_DEBUG_SPEC") != nullptr && std::atoi(std::getenv("DS41J_DEBUG_SPEC")) != 0);
            if (dbg_spec) {
                const auto& sl0 = slots_[b_slots[0]];
                std::fprintf(stderr, "[SPEC B=%d M=%d K0=%d sam=%d acc=%d nf=%d frows=%d fwins=%d win0=%d@%d c0=%.2f cb=%.2f] d_ms=%.2f v_ms=%.2f | tm=(vb=%.1f vs=%.1f db=%.1f dk=%.2f bs=%.2f)\n",
                             uma_b, total_M, b_k[0], (int)b_used_sam[0], dbg_n_acc0, num_forks_exec, total_fork_rows,
                             dbg_fork_wins, win_fi0, (win_fi0 >= 0) ? fork_jds[win_fi0] : -1,
                             (orig_neural_k[0] > 0) ? b_draft_conf[0][0] : -1.0f, sl0.adapt.conf_bias,
                             draft_ms_total, verify_ms,
                             step_tm_.verify_base_ms, step_tm_.verify_slope_ms, step_tm_.draft_base_ms,
                             step_tm_.draft_per_k_ms, step_tm_.draft_b_slope);
            }
        }

        if (weights_.rank == 0 && uma_b == 1) plan_rate_note(n_out);
        steps_total_.fetch_add(1);
        if (out_count) *out_count = n_out;
        return JANGHT_OK;
    }
    const int max_out_cap = (max_out > 0) ? static_cast<int>(std::min<size_t>(max_out, kMaxVerifyRows)) : kMaxVerifyRows;
    const bool i4_cap64 = (weights_.is_uma && kernels::spark_i4_decode_active(1));
    const int batch_spec_cap = (B == 1) ? 32 : ((B <= 4) ? 24 : ((B <= 8) ? (i4_cap64 ? 64 : 48) : 64));
    const int spec_row_cap   = std::min({max_ver, batch_spec_cap, max_out_cap});

    BatchSegment segs[kMaxBatchSlots]{};
    int32_t batch_toks[kMaxVerifyRows]{};
    int32_t draft_toks[kMaxBatchSlots][kMaxDraftPerSlot]{};
    float   draft_conf[kMaxBatchSlots][kMaxDraftPerSlot]{};
    float   draft_ms_b[kMaxBatchSlots]{};
    int     k_drafts[kMaxBatchSlots]{};
    bool    used_sam[kMaxBatchSlots]{};

    uint64_t row_seeds[kMaxVerifyRows]{};
    uint64_t row_steps[kMaxVerifyRows]{};
    float    row_temps[kMaxVerifyRows]{};
    float    row_topps[kMaxVerifyRows]{};
    int32_t  row_topks[kMaxVerifyRows]{};
    float    row_minps[kMaxVerifyRows]{};

    // Pass 1: Decide SAM vs Batched DSpark draft budgets across all B slots!
    // Pack C8: For B == 4, compute ONE batch-optimal uniform Dinkelbach K_batch across non-SAM slots
    // so total_M stays on exact multiples of 4 (4/8/12/16) -> ZERO graph-capture thrashing & 100% full BM=16!
    int dsp_b_idx[kMaxBatchSlots]{};
    int dsp_slots[kMaxBatchSlots]{};
    int32_t dsp_anchors[kMaxBatchSlots]{};
    int dsp_start_pos[kMaxBatchSlots]{};
    int dsp_k_req[kMaxBatchSlots]{};
    int n_dsp = 0;
    const int max_single_rows = 1 + dspark::AdaptiveDepthController::kMaxDepth; // 16 (K <= 15)
    const int per_slot_budget = std::min(max_single_rows, (B <= max_spec_b) ? (spec_row_cap / B) : 1);
    int uniform_batch_k = -1;
    if (!disable_spec_ && B >= 4 && B <= max_spec_b && dspark_.available() && per_slot_budget >= 2) {
        dspark::AdaptiveDepthController agg{};
        agg.reset(weights_.world_size, weights_.is_uma);
        for (int j = 1; j <= dspark::AdaptiveDepthController::kMaxDsparkDepth; ++j) agg.q_ema[j] = 0.0f;
        float sum_vb = 0.0f, sum_vp = 0.0f, sum_db = 0.0f, sum_dp = 0.0f;
        int min_steps_since = 1000000;
        int all_zero_k = 1;
        for (int b = 0; b < B; ++b) {
            const auto& ad = slots_[active_slots[b]].adapt;
            for (int j = 1; j <= dspark::AdaptiveDepthController::kMaxDsparkDepth; ++j) agg.q_ema[j] += ad.q_ema[j];
            sum_vb += ad.ver_base_ms;
            sum_vp += ad.ver_per_tok_ms;
            sum_db += ad.draft_base_ms;
            sum_dp += ad.draft_per_tok_ms;
            if (ad.cur_k > 0) all_zero_k = 0;
            if (ad.steps_since_spec < min_steps_since) min_steps_since = ad.steps_since_spec;
        }
        const float inv_b = 1.0f / static_cast<float>(B);
        for (int j = 1; j <= dspark::AdaptiveDepthController::kMaxDsparkDepth; ++j) agg.q_ema[j] *= inv_b;
        agg.ver_base_ms      = sum_vb * inv_b;
        agg.ver_per_tok_ms   = sum_vp * inv_b;
        agg.draft_base_ms    = sum_db * inv_b;
        agg.draft_per_tok_ms = sum_dp * inv_b;
        agg.cur_k            = all_zero_k ? 0 : 1;
        agg.steps_since_spec = all_zero_k ? min_steps_since : 0;
        uniform_batch_k = agg.choose_k(per_slot_budget - 1, false, 0, B);
        if (comm_.is_distributed()) {
            sync_step(&uniform_batch_k, sizeof(uniform_batch_k));
        }
        for (int b = 0; b < B; ++b) {
            auto& ad = slots_[active_slots[b]].adapt;
            ad.cur_k = uniform_batch_k;
            if (uniform_batch_k == 0) ++ad.steps_since_spec;
            else ad.steps_since_spec = 0;
        }
    }
    int budget_used = 0;
    int max_k_allowed_slot[kMaxBatchSlots]{};
    bool uma_b1_ext = false;
    int  uma_b1_sam_len = 0;
    int  uma_b1_max_k = 0;
    for (int b = 0; b < B; ++b) {
        const int sidx = active_slots[b];
        auto& sl = slots_[sidx];
        const int cur_seq = kv_pool_.slot(sidx).seq_len;
        const int rem_ctx = static_cast<int>(cfg_.max_ctx_len) - cur_seq - 1;
        const int rem_gen = (sl.params.max_tokens > 0) ? (sl.params.max_tokens - sl.generated) : 1000000;
        const int rem_slots_after = (B - 1) - b;
        const int active_row_cap = (B <= max_spec_b) ? spec_row_cap : max_ver;
        const int avail_rows = active_row_cap - budget_used - rem_slots_after;
        const int fair_budget = std::max(per_slot_budget, avail_rows - rem_slots_after * std::max(1, per_slot_budget));
        const int row_budget = std::min({avail_rows, max_single_rows, (B == 1) ? max_single_rows : fair_budget});
        const int max_k_allowed = std::min({row_budget - 1, std::max(0, rem_ctx), std::max(0, rem_gen)});
        max_k_allowed_slot[b] = max_k_allowed;

        int K_b = 0;
        bool sam_b = false;
        if (!disable_spec_ && !sl.has_logit_mask && B <= max_spec_b && max_k_allowed >= 1) {
            int sam_k = 0;
            int sam_mlen = 0;
            bool sam_dv = false;
            if (cfg_.enable_sam_draft) {
                sam_k = sl.sam.draft(max_k_allowed, draft_toks[b], /*min_match_len=*/4, &sam_mlen, &sam_dv);
                // Wave 3C: Gate COPY=24/32 strictly on true verbatim suffix match length (mlen >= 12/16)!
                // Short 4..11-token n-gram matches stay <= 15 (single-tile M<=16 + fused P2P AR+mHC)!
                if (B == 1 && sam_k > 15) {
                    if (sam_mlen >= 16 && sam_k >= 31 && max_k_allowed >= 31)      sam_k = 31;
                    else if (sam_mlen >= 12 && sam_k >= 23 && max_k_allowed >= 23) sam_k = 23;
                    else                                                            sam_k = 15;
                }
            }
            if (B == 1 && weights_.is_uma) {
                // DGX Spark UMA single-stream planner: Pure Verbatim SAM vs Sandwich SAM vs Iterative Multi-Round DSpark!
                struct UmaPlan { int32_t mode; int32_t sam_len; int32_t k_lim; } up{0, 0, 0};
                if (sam_dv && sam_k >= 2 && sam_k <= 10 && dspark_.available() && max_k_allowed >= sam_k + 2) {
                    up.mode = 2; // Sandwich SAM (diff-verified schema prefix -> 5-tok DSpark bridge -> SAM suffix!)
                    up.sam_len = sam_k;
                    up.k_lim = std::min(max_k_allowed, 15);
                } else if (sam_k >= 4) {
                    up.mode = 1; // Pure verbatim / long SAM hit (0.0 ms GPU draft, up to COPY=32!)
                    up.sam_len = std::min(max_k_allowed, sam_k);
                    up.k_lim = up.sam_len;
                } else if (dspark_.available()) {
                    const int dk = sl.adapt.choose_k(max_k_allowed, false, 0, 1);
                    if (dk > 0) {
                        up.mode = 3; // Iterative Multi-Round DSpark (5 -> 10 -> 15 + inter-round Gap-Skeleton SAM!)
                        up.k_lim = std::min(max_k_allowed, std::max(dk, 15));
                    }
                }
                if (comm_.is_distributed()) {
                    sync_step(&up, sizeof(up));
                }
                if (up.mode == 1 && up.sam_len > 0) {
                    K_b = up.sam_len;
                    sam_b = true;
                } else if (up.mode == 2 || up.mode == 3) {
                    uma_b1_ext = true;
                    uma_b1_sam_len = (up.mode == 2) ? up.sam_len : 0;
                    uma_b1_max_k = up.k_lim;
                    K_b = up.k_lim;
                }
            } else {
                int desired_k = 0;
                if (sam_k >= 4) {
                    desired_k = std::min(max_k_allowed, sam_k);
                    if (comm_.is_distributed() && uniform_batch_k < 0) {
                        sync_step(&desired_k, sizeof(desired_k));
                    }
                } else if (uniform_batch_k >= 0) {
                    desired_k = std::min(max_k_allowed, uniform_batch_k);
                } else {
                    desired_k = sl.adapt.choose_k(max_k_allowed, false, 0, B);
                    if (comm_.is_distributed()) {
                        sync_step(&desired_k, sizeof(desired_k));
                    }
                }
                if (sam_k >= 4 && desired_k > 0) {
                    K_b = std::min(sam_k, desired_k);
                    sam_b = true;
                } else if (dspark_.available() && desired_k > 0) {
                    dsp_b_idx[n_dsp]     = b;
                    dsp_slots[n_dsp]     = sidx;
                    dsp_anchors[n_dsp]   = sl.pending_tok;
                    dsp_start_pos[n_dsp] = cur_seq;
                    dsp_k_req[n_dsp]     = desired_k;
                    ++n_dsp;
                    K_b = desired_k; // reserve row budget
                }
            }
        }
        k_drafts[b] = K_b;
        used_sam[b] = sam_b;
        budget_used += 1 + K_b;
    }

    // Pass 2: Execute DSpark drafting (Spark UMA B==1 Sandwich/Iterative ext OR Batched B=1..16 CUDA-Graph pass!)
    int tot_dsp_k = 0;
    if (uma_b1_ext) {
        const int sidx = active_slots[0];
        auto& sl = slots_[sidx];
        const int cur_seq = kv_pool_.slot(sidx).seq_len;
        int32_t sam_pre[16]{};
        for (int j = 0; j < uma_b1_sam_len && j < 16; ++j) sam_pre[j] = draft_toks[0][j];
        auto td0 = std::chrono::steady_clock::now();
        const int em = dspark_.draft_block_uma_ext(
            sidx, sl.pending_tok, cur_seq, uma_b1_max_k,
            (uma_b1_sam_len > 0) ? sam_pre : nullptr, uma_b1_sam_len,
            cfg_.enable_sam_draft ? &sl.sam : nullptr,
            mws_, moe_ws_, comm_, draft_toks[0], draft_conf[0], stream_,
            stream_aux_, ev_mhc_go_, ev_mhc_done_, ev_shr_done_);
        auto td1 = std::chrono::steady_clock::now();
        k_drafts[0] = em;
        tot_dsp_k = em;
        draft_ms_b[0] = std::chrono::duration<float, std::milli>(td1 - td0).count();
    } else if (n_dsp > 0) {
        int32_t dsp_toks[kMaxBatchSlots][kMaxDraftPerSlot]{};
        float   dsp_conf[kMaxBatchSlots][kMaxDraftPerSlot]{};
        int     dsp_emit[kMaxBatchSlots]{};
        auto td0 = std::chrono::steady_clock::now();
        dspark_.draft_block_batch(n_dsp, dsp_slots, dsp_anchors, dsp_start_pos, dsp_k_req,
                                  mws_, moe_ws_, comm_, dsp_toks, dsp_conf, dsp_emit, stream_,
                                  stream_aux_, ev_mhc_go_, ev_mhc_done_, ev_shr_done_);
        auto td1 = std::chrono::steady_clock::now();
        const float batch_draft_ms = std::chrono::duration<float, std::milli>(td1 - td0).count();
        for (int i = 0; i < n_dsp; ++i) {
            tot_dsp_k += dsp_emit[i];
            const int b = dsp_b_idx[i];
            k_drafts[b] = dsp_emit[i];
            draft_ms_b[b] = batch_draft_ms;
            for (int j = 0; j < dsp_emit[i]; ++j) {
                draft_toks[b][j] = dsp_toks[i][j];
                draft_conf[b][j] = dsp_conf[i][j];
            }
            // Zero-cost SAM tail extension on top of DSpark's drafted block (B==1 discrete + B<=4 UMA!)
            if (((B == 1) || (weights_.is_uma && B <= 4)) && cfg_.enable_sam_draft && k_drafts[b] > 0 &&
                draft_toks[b][k_drafts[b] - 1] != kEosTokenId) {
                const int ext_cap = std::min((B == 1) ? 15 : max_k_allowed_slot[b], max_k_allowed_slot[b]);
                if (k_drafts[b] < ext_cap) {
                    const int old_k = k_drafts[b];
                    const int new_k = slots_[active_slots[b]].sam.extend_tail(
                        draft_toks[b], old_k, ext_cap, /*min_match_len=*/(weights_.is_uma ? 6 : 8));
                    if (new_k > old_k) {
                        for (int j = old_k; j < new_k; ++j) draft_conf[b][j] = 0.90f;
                        k_drafts[b] = new_k;
                    }
                }
            }
        }
    }

    int total_M = 0;
    for (int b = 0; b < B; ++b) {
        const int sidx = active_slots[b];
        auto& sl = slots_[sidx];
        const int cur_seq = kv_pool_.slot(sidx).seq_len;
        const int K_b     = k_drafts[b];
        const int row_off = total_M;
        const int row_len = 1 + K_b;
        segs[b].slot_idx  = sidx;
        segs[b].start_pos = cur_seq;
        segs[b].row_off   = row_off;
        segs[b].row_len   = row_len;
        for (int k = 1; k <= 3; ++k) {
            segs[b].prev3[3 - k] = (cur_seq - k >= 0 && cur_seq - k < static_cast<int>(sl.tokens.size()))
                ? sl.tokens[cur_seq - k]
                : kEngramPadTokenId;
        }

        batch_toks[row_off] = sl.pending_tok;
        for (int j = 0; j < K_b; ++j) batch_toks[row_off + 1 + j] = draft_toks[b][j];

        for (int j = 0; j < row_len; ++j) {
            const int m = row_off + j;
            row_seeds[m] = sl.params.seed;
            row_steps[m] = static_cast<uint64_t>(cur_seq + 1 + j);
            row_temps[m] = sl.params.temperature;
            row_topps[m] = sl.params.top_p;
            row_topks[m] = sl.params.top_k;
            row_minps[m] = sl.samp_ext.min_p;
        }
        total_M += row_len;
    }

    // DSpark Diet: Draft-Time Engram Prefetch! Kick off NVMe io_uring L1 prefetch BEFORE
    // snapshot_verify_rows & GPU H2D uploads so L1 Engram finishes behind Seg 0 with 0.000 ms stall!
    const bool fetch_engram_early = (engram_mode_ == 1) || (engram_mode_ == 2 && weights_.rank == 0);
    if (fetch_engram_early) {
        if (next_l1_prefetched_) {
            engram_.wait_prefetch(0);
            next_l1_prefetched_ = false;
        }
        if (engram_h2d_pending_[0]) {
            CUDA_CHECK(cudaEventSynchronize(ev_engram_h2d_[0]));
            engram_h2d_pending_[0] = false;
        }
        for (int b = 0; b < B; ++b) {
            const auto& sg = segs[b];
            engram_.hash_span(sg.prev3, batch_toks + sg.row_off, sg.row_len,
                              h_rows_l1_.data()  + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok,
                              h_rows_l14_.data() + static_cast<size_t>(sg.row_off) * kEngramRowsPerTok);
        }
        engram_.begin_prefetch_packed_fp8(0, h_rows_l1_.data(), total_M, h_engram_l1_);
    }

    for (int b = 0; b < B; ++b) {
        if (k_drafts[b] > 0) {
            kv_pool_.snapshot_verify_rows(segs[b].slot_idx, segs[b].start_pos, segs[b].row_off, segs[b].row_len, stream_);
        }
    }

    // Execute ONE 11-segment CUDA-Graph-accelerated 40-layer forward pass for all B slots (M = total_M rows)!
    // Only capture DSpark taps & seed DSpark SWA when speculative decoding is active (B <= max_spec_b && !disable_spec_)!
    const bool need_dspark_taps = (!disable_spec_ && B <= max_spec_b && dspark_.available());
    auto tv0 = std::chrono::steady_clock::now();
    forward_batch_meta(segs, B, total_M, batch_toks, /*engram_l1_prefetched=*/fetch_engram_early, need_dspark_taps);

    // Build exact per-row repetition / presence / frequency penalties (including prior draft tokens on verify rows j>0 -> 0-ULP Spec == Pure AR!)
    std::vector<kernels::PenaltyEntry> batch_pen;
    for (int b = 0; b < B; ++b) {
        const auto& sl = slots_[segs[b].slot_idx];
        const bool has_rep = (sl.samp_ext.repetition_penalty != 1.0f && sl.samp_ext.repetition_penalty > 0.0f);
        const bool has_pf  = (sl.samp_ext.presence_penalty != 0.0f || sl.samp_ext.frequency_penalty != 0.0f);
        if (!has_rep && !has_pf) continue;
        const int row_off = segs[b].row_off;
        const int row_len = segs[b].row_len;
        for (int j = 0; j < row_len; ++j) {
            const int m = row_off + j;
            // Collect local-shard unique tokens across base history + drafts[0..j-1]
            std::unordered_map<int32_t, std::pair<int32_t, int32_t>> row_cnt; // lid -> {all_seen, gen_cnt}
            if (has_rep) {
                for (const auto& kv : sl.all_tok_cnt) {
                    int lid = kv.first - vocab_offset_;
                    if (lid >= 0 && lid < v_local_) row_cnt[lid].first += kv.second;
                }
            }
            if (has_pf) {
                for (const auto& kv : sl.gen_tok_cnt) {
                    int lid = kv.first - vocab_offset_;
                    if (lid >= 0 && lid < v_local_) row_cnt[lid].second += kv.second;
                }
            }
            for (int d = 0; d < j; ++d) {
                int lid = draft_toks[b][d] - vocab_offset_;
                if (lid >= 0 && lid < v_local_) {
                    if (has_rep) row_cnt[lid].first += 1;
                    if (has_pf)  row_cnt[lid].second += 1;
                }
            }
            for (const auto& kv : row_cnt) {
                float rp = (has_rep && kv.second.first > 0) ? sl.samp_ext.repetition_penalty : 1.0f;
                float ap = (has_pf && kv.second.second > 0)
                               ? (sl.samp_ext.presence_penalty + sl.samp_ext.frequency_penalty * static_cast<float>(kv.second.second))
                               : 0.0f;
                if (rp != 1.0f || ap != 0.0f) {
                    batch_pen.push_back(kernels::PenaltyEntry{m, kv.first, rp, ap});
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        if (slots_[segs[b].slot_idx].has_logit_mask) {
            apply_logit_mask_for_slot(segs[b].row_off, segs[b].slot_idx);
        }
    }

    // Sample all M rows in ONE exact FP64 Philox4x32 Gumbel-Max (+ exact distributed top_k/top_p/min_p/penalties)!
    int32_t target_toks[kMaxVerifyRows]{};
    sample_rows_batch(total_M, row_seeds, row_steps, row_temps, row_topps, row_topks, target_toks,
                      row_minps, batch_pen.empty() ? nullptr : &batch_pen);
    if (table_status_ != JANGHT_OK) return table_status_;
    auto tv1 = std::chrono::steady_clock::now();
    const float ver_ms_total = std::chrono::duration<float, std::milli>(tv1 - tv0).count();

    // Commit / exact 0-ULP rollback / batched DSpark seed / token emission for every slot in the batch!
    int seed_slots[kMaxVerifyRows]{};
    int seed_offs[kMaxVerifyRows]{};
    int seed_starts[kMaxVerifyRows]{};
    int seed_commits[kMaxVerifyRows]{};
    int fin_slots[kMaxVerifyRows]{};
    int n_seed = 0;
    int n_fin = 0;
    for (int b = 0; b < B; ++b) {
        const int sidx = segs[b].slot_idx;
        auto& sl = slots_[sidx];
        const int cur_seq = segs[b].start_pos;
        const int row_off = segs[b].row_off;
        const int row_len = segs[b].row_len;
        const int K_b     = k_drafts[b];

        int n_acc = 0;
        for (int j = 0; j < K_b; ++j) {
            if (target_toks[row_off + j] == draft_toks[b][j]) ++n_acc;
            else break;
        }
        int32_t next_bonus_tok = target_toks[row_off + n_acc];
        sl.think_loop.apply_verify(sl.tokens, draft_toks[b], n_acc, next_bonus_tok,
                                   kEosTokenId, sl.ignore_eos, weights_.rank);
        const int n_commit = 1 + n_acc;

        if (K_b > 0) {
            kv_pool_.commit_verify_partial_ex(sidx, cur_seq, row_off, row_len, n_commit, stream_);
            draft_tokens_total_.fetch_add(static_cast<uint64_t>(K_b));
            accepted_tokens_total_.fetch_add(static_cast<uint64_t>(n_acc));
            if (used_sam[b]) sam_accepted_total_.fetch_add(static_cast<uint64_t>(n_acc));
            spec_slot_steps_total_.fetch_add(1);
            float mconf = 0.5f;
            if (!used_sam[b] && K_b > 0) {
                float sc = 0.0f;
                for (int j = 0; j < K_b; ++j) sc += draft_conf[b][j];
                mconf = sc / static_cast<float>(K_b);
            }
            sl.adapt.observe(K_b, n_acc, used_sam[b] ? 0.9f : mconf,
                             draft_ms_b[b], ver_ms_total, used_sam[b], total_M, used_sam[b] ? 0 : tot_dsp_k);
        } else {
            sl.adapt.observe(0, 0, 0.5f, 0.0f, ver_ms_total, false, total_M);
        }

        if (need_dspark_taps) {
            seed_slots[n_seed]   = sidx;
            seed_offs[n_seed]    = row_off;
            seed_starts[n_seed]  = cur_seq;
            seed_commits[n_seed] = n_commit;
            ++n_seed;
        }

        bool finished = false;
        const bool sl_has_rep = (sl.samp_ext.repetition_penalty != 1.0f && sl.samp_ext.repetition_penalty > 0.0f);
        const bool sl_has_pf  = (sl.samp_ext.presence_penalty != 0.0f || sl.samp_ext.frequency_penalty != 0.0f);
        for (int j = 0; j < n_acc && !finished; ++j) {
            int32_t tok = draft_toks[b][j];
            sl.generated++;
            sl.tokens.push_back(tok);
            if (sl_has_rep) sl.all_tok_cnt[tok]++;
            if (sl_has_pf)  sl.gen_tok_cnt[tok]++;
            if (cfg_.enable_sam_draft) sl.sam.feed_one(tok);
            bool eos = (!sl.ignore_eos && tok == kEosTokenId);
            bool hit_max = (sl.params.max_tokens > 0 && sl.generated >= sl.params.max_tokens) ||
                           (sl.tokens.size() >= cfg_.max_ctx_len);
            finished = eos || hit_max;
            push_out(sl.request_id, tok, finished, eos ? 1u : (hit_max ? 2u : 0u), used_sam[b]);
        }

        if (!finished) {
            int32_t next_tok = next_bonus_tok;
            if (next_tok == kNumericalFaultToken) {
                if (weights_.rank == 0) {
                    std::fprintf(stderr, "[ds41j] Numerical fault (NaN/Inf logit) on req=%llu; quarantining KV\n",
                                 static_cast<unsigned long long>(sl.request_id));
                }
                sl.bypass_cache = true;
                push_out(sl.request_id, 0, true, JANGHT_STOP_CANCELLED, false);
                finished = true;
            } else {
                sl.generated++;
                sl.pending_tok = next_tok;
                sl.tokens.push_back(next_tok);
                if (sl_has_rep) sl.all_tok_cnt[next_tok]++;
                if (sl_has_pf)  sl.gen_tok_cnt[next_tok]++;
                if (cfg_.enable_sam_draft) sl.sam.feed_one(next_tok);
                bool eos = (!sl.ignore_eos && next_tok == kEosTokenId);
                bool hit_max = (sl.params.max_tokens > 0 && sl.generated >= sl.params.max_tokens) ||
                               (sl.tokens.size() >= cfg_.max_ctx_len);
                finished = eos || hit_max;
                push_out(sl.request_id, next_tok, finished, eos ? 1u : (hit_max ? 2u : 0u), false);
            }
        }

        if (finished) {
            fin_slots[n_fin++] = sidx;
        } else if (cfg_.enable_prefix_reuse && !sl.bypass_cache && (sl.generated - sl.last_ckpt_gen >= 512)) {
            // Periodic 0-ULP branching checkpoint every 512 generated tokens for long-running decode sharing!
            maybe_capture_checkpoint(sidx, /*force=*/false);
            sl.last_ckpt_gen = sl.generated;
        }
    }
    if (n_seed > 0) {
        dspark_.commit_precomputed_seed_batch(n_seed, seed_slots, seed_offs, seed_starts, seed_commits,
                                              total_M, stream_);
    }
    for (int f = 0; f < n_fin; ++f) {
        park_or_free_slot(fin_slots[f], /*allow_park=*/true);
    }
    stop_if_pool_full(active_slots, B, out_tokens, n_out);

    steps_total_.fetch_add(1);
    if (out_count) *out_count = n_out;
    return JANGHT_OK;
}

// A distributed sample or score has already carried any failed read.
janght_rc_t Engine::finish_tables(janght_rc_t rc, size_t* count) {
    if (!comm_.is_distributed() && engram_.read_failed()) {
        std::fprintf(stderr, "[ds41j] Engram table read failed. Discarding batch. Check storage and restart.\n");
        table_status_ = JANGHT_ERR_ENGRAM;
    }
    if (table_status_ == JANGHT_OK) return rc;
    if (count) *count = 0;
    return table_status_;
}

janght_rc_t Engine::step(janght_token_event_t* out_tokens, size_t max_out, size_t* out_count) {
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    if (weights_.rank == 0 && table_status_ != JANGHT_OK) {
        if (out_count) *out_count = 0;
        return table_status_;
    }
    CUDA_CHECK(cudaSetDevice(device_id_));
    // Unified worker ABI: allows `janght-serve --worker --rank 1` to drive lockstep worker ops cleanly!
    if (comm_.is_distributed() && weights_.rank > 0) {
        if (out_count) *out_count = 0;
        return run_worker_once();
    }
    const bool answer = answer_next();
    if (comm_.is_distributed() && weights_.rank == 0) {
        const uint32_t op = static_cast<uint32_t>(answer ? CtrlOp::StepAnswer : CtrlOp::Step);
        // A step with no work never waits for rank 1, so it stays on TCP, which cannot overrun.
        bool work = false;
        for (const auto& sl : slots_) work = work || sl.state == SlotState::Prefill || sl.state == SlotState::Decode;
        uint32_t tcp_op = op;
        if (work) need_sync(comm_.send_step(op)); else sync_ctrl(&tcp_op, sizeof(tcp_op));
    }
    auto status = step_impl(out_tokens, max_out, out_count, answer);
    if (weights_.world_size == 4) comm_.check_tp4_fault();
    return finish_tables(status, out_count);
}

janght_rc_t Engine::prompt_logprobs_impl(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    if (!prompt_tokens || prompt_len == 0 || prompt_len > cfg_.max_ctx_len) return JANGHT_ERR_BAD_ARG;
    if (!kv_pool_fits(static_cast<int>(prompt_len))) return JANGHT_ERR_BUSY;
    int slot = allocate_slot();
    if (slot < 0) return JANGHT_ERR_BUSY;
    kv_pool_.free_slot(slot, stream_);
    slots_[slot].short_read = short_prompt(prompt_len);   // same expert kernels as an ordinary submit of this prompt
    slots_[slot].mixed = false;

    if (out_logprobs) out_logprobs[0] = std::numeric_limits<float>::quiet_NaN();

    double *d_max = nullptr, *d_sexp = nullptr, *d_tgt = nullptr;
    int32_t *d_arg = nullptr, *d_tids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_max,  max_logits_rows_ * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sexp, max_logits_rows_ * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_tgt,  max_logits_rows_ * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_arg,  max_logits_rows_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tids, max_logits_rows_ * sizeof(int32_t)));

    int32_t last_next_id = 0;
    float last_next_lp = 0.0f;

    for (size_t pos = 0; pos < prompt_len; pos += static_cast<size_t>(max_logits_rows_)) {
        const int chunk = static_cast<int>(std::min<size_t>(max_logits_rows_, prompt_len - pos));
        int32_t prev3[3] = {kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId};
        for (int k = 1; k <= 3; ++k) {
            if (static_cast<int>(pos) - k >= 0) prev3[3 - k] = prompt_tokens[pos - k];
        }
        forward_chunk(slot, prompt_tokens + pos, prev3, static_cast<int>(pos), chunk,
                      nullptr, false, LogitsMode::AllRows);

        std::vector<int32_t> h_tids(chunk, -1);
        for (int r = 0; r < chunk; ++r) {
            if (pos + r + 1 < prompt_len) h_tids[r] = prompt_tokens[pos + r + 1];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tids, h_tids.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        k_logprobs_shard_stats<<<chunk, 256, 0, stream_>>>(
            d_logits_, d_tids, d_max, d_sexp, d_tgt, d_arg, chunk, v_local_, vocab_offset_);

        struct LpStat { double mx, sx, tg; int32_t id; int32_t pad; };
        std::vector<LpStat> loc(chunk);
        std::vector<LpStat> all_s(static_cast<size_t>(comm_.world_size()) * chunk);
        std::vector<double> h_m(chunk), h_s(chunk), h_t(chunk);
        std::vector<int32_t> h_a(chunk);
        CUDA_CHECK(cudaMemcpyAsync(h_m.data(), d_max,  chunk * 8, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_s.data(), d_sexp, chunk * 8, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_t.data(), d_tgt,  chunk * 8, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_a.data(), d_arg,  chunk * 4, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int r = 0; r < chunk; ++r) loc[r] = LpStat{h_m[r], h_s[r], h_t[r], h_a[r], 0};

        if (comm_.is_distributed()) {
            if (!engram::checked_exchange(table_status_, weights_.rank, comm_.world_size(),
                    engram_.read_failed(), loc[0].pad,
                    [&] { return comm_.allgather_small(loc.data(), all_s.data(), static_cast<size_t>(chunk) * sizeof(LpStat)); },
                    [&](int r) { return all_s[r * chunk].pad; })) break;
        }
        for (int r = 0; r < chunk; ++r) {
            double gmax = loc[r].mx;
            double gsum = loc[r].sx;
            double gtgt = loc[r].tg;
            int32_t gid = loc[r].id;
            if (comm_.is_distributed()) {
                gmax = all_s[r].mx;
                gid  = all_s[r].id;
                gtgt = all_s[r].tg;
                for (int rk = 1; rk < comm_.world_size(); ++rk) {
                    const auto& st = all_s[static_cast<size_t>(rk) * chunk + r];
                    if (st.mx > gmax || (st.mx == gmax && st.id < gid)) {
                        if (st.mx > gmax) gmax = st.mx;
                        gid = st.id;
                    }
                    if (std::isnan(gtgt) && !std::isnan(st.tg)) gtgt = st.tg;
                }
                gsum = 0.0;
                for (int rk = 0; rk < comm_.world_size(); ++rk) {
                    const auto& st = all_s[static_cast<size_t>(rk) * chunk + r];
                    gsum += st.sx * std::exp(st.mx - gmax);
                }
            }
            double lse = gmax + std::log(gsum);
            if (pos + r + 1 < prompt_len) {
                if (out_logprobs) out_logprobs[pos + r + 1] = static_cast<float>(gtgt - lse);
            } else {
                last_next_id = gid;
                last_next_lp = static_cast<float>(gmax - lse);
            }
        }
    }

    cudaFree(d_max); cudaFree(d_sexp); cudaFree(d_tgt); cudaFree(d_arg); cudaFree(d_tids);
    park_or_free_slot(slot, /*allow_park=*/false);
    if (table_status_ != JANGHT_OK) return table_status_;
    if (out_next_token_id) *out_next_token_id = last_next_id;
    if (out_next_logprob)  *out_next_logprob  = last_next_lp;
    return JANGHT_OK;
}

janght_rc_t Engine::prompt_logprobs(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    if (weights_.rank == 0 && table_status_ != JANGHT_OK) return table_status_;
    CUDA_CHECK(cudaSetDevice(device_id_));
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::PromptLogprobs);
        sync_ctrl(&op, sizeof(op));
        uint64_t plen = static_cast<uint64_t>(prompt_len);
        sync_ctrl(&plen, sizeof(plen));
        sync_ctrl(const_cast<int32_t*>(prompt_tokens), prompt_len * sizeof(int32_t));
    }
    return finish_tables(prompt_logprobs_impl(prompt_tokens, prompt_len, out_logprobs, out_next_token_id, out_next_logprob));
}

janght_rc_t Engine::health_generate(uint32_t timeout_ms) {
    (void)timeout_ms;
    std::lock_guard<std::mutex> lk(api_mu_);
    if (!initialized_) return JANGHT_ERR_INTERNAL;
    if (weights_.rank == 0 && table_status_ != JANGHT_OK) return table_status_;
    CUDA_CHECK(cudaSetDevice(device_id_));
    if (comm_.is_distributed() && weights_.rank == 0) {
        uint32_t op = static_cast<uint32_t>(CtrlOp::Health);
        sync_ctrl(&op, sizeof(op));
        comm_.tcp_barrier();
    }
    return JANGHT_OK;
}

// ============================================================================
// Rank-1+ Lockstep Worker Dispatch (ds41j_worker, janght-serve --worker, PCIe threads)
// ============================================================================
janght_rc_t Engine::run_worker_once() {
    if (!initialized_ || !comm_.is_distributed() || weights_.rank == 0) return JANGHT_ERR_BAD_ARG;
    uint32_t op_u = 0;
    if (!comm_.recv_op(&op_u)) {
        std::fprintf(stderr, "[ds41j_worker] Control link lost without a shutdown command; exiting with an error.\n");
        return JANGHT_ERR_INTERNAL;
    }
    CtrlOp op = static_cast<CtrlOp>(op_u);
    if (op == CtrlOp::Shutdown) {
        comm_.orderly_shutdown(op_u);
        std::printf("[ds41j_worker] Shutdown received; exiting cleanly.\n");
        std::fflush(stdout);
        return JANGHT_ERR_MISSING;
    } else if (op == CtrlOp::Submit) {
        EngineReqParams params{};
        EngineSubmitOpts sopts{};
        EngineSamplingExt sext{0.0f, 1.0f, 0.0f, 0.0f};
        uint64_t plen = 0;
        sync_ctrl(&params, sizeof(params));
        sync_ctrl(&sopts, sizeof(sopts));
        sync_ctrl(&sext, sizeof(sext));
        sync_ctrl(&plen, sizeof(plen));
        std::vector<int32_t> ptoks(plen);
        sync_ctrl(ptoks.data(), plen * sizeof(int32_t));
        uint32_t nimg = 0;
        sync_ctrl(&nimg, sizeof(nimg));
        std::vector<VlSpanMeta> vl_metas(nimg);
        for (uint32_t i = 0; i < nimg; ++i) {
            struct VlHdr { uint32_t s, l, has_emb; uint64_t h; } vh{};
            sync_ctrl(&vh, sizeof(vh));
            vl_metas[i].span_start = vh.s;
            vl_metas[i].span_len = vh.l;
            vl_metas[i].content_hash = vh.h;
            vl_metas[i].d_embeds = nullptr;
            if (vh.has_emb) {
                CUDA_CHECK(cudaMalloc(&vl_metas[i].d_embeds, static_cast<size_t>(vh.l) * kHiddenSize * sizeof(__nv_bfloat16)));
                comm_.bcast_bf16_from_r0(vl_metas[i].d_embeds, static_cast<size_t>(vh.l) * kHiddenSize, stream_);
            }
        }
        submit_impl(params, ptoks.data(), static_cast<size_t>(plen), sopts, sext, vl_metas, nullptr);
    } else if (op == CtrlOp::Cancel) {
        uint64_t rid = 0;
        sync_ctrl(&rid, sizeof(rid));
        cancel_impl(rid);
    } else if (op == CtrlOp::AbortAll) {
        abort_all_impl();
    } else if (op == CtrlOp::Step || op == CtrlOp::StepAnswer) {
        size_t cnt = 0;
        (void)finish_tables(step_impl(nullptr, 0, &cnt, op == CtrlOp::StepAnswer));
    } else if (op == CtrlOp::PromptLogprobs) {
        uint64_t plen = 0;
        sync_ctrl(&plen, sizeof(plen));
        std::vector<int32_t> ptoks(plen);
        sync_ctrl(ptoks.data(), plen * sizeof(int32_t));
        (void)finish_tables(prompt_logprobs_impl(ptoks.data(), static_cast<size_t>(plen), nullptr, nullptr, nullptr));
    } else if (op == CtrlOp::Health) {
        comm_.tcp_barrier();
    } else if (op == CtrlOp::SetLogitMask) {
        uint64_t rid = 0;
        sync_ctrl(&rid, sizeof(rid));
        for (auto& sl : slots_) {
            if (sl.state != SlotState::Free && sl.state != SlotState::Parked && sl.request_id == rid) {
                sl.has_logit_mask = true;
                break;
            }
        }
    }
    return JANGHT_OK;
}

int Engine::run_worker_loop() {
    if (!initialized_ || !comm_.is_distributed() || weights_.rank == 0) return -1;
    std::printf("[ds41j_worker] Rank %d entering lockstep loop...\n", weights_.rank);
    std::fflush(stdout);
    janght_rc_t rc = JANGHT_OK;
    while (rc == JANGHT_OK) rc = run_worker_once();
    return rc == JANGHT_ERR_MISSING ? 0 : 1;  // JANGHT_ERR_MISSING: the shutdown command
}

} // namespace ds41j

// ============================================================================
// C ABI Exports (`janght_capi.h` v1)
// Supports:
//  - 1x GPU (`world_size == 1`)
//  - 2x / 4x RTX PRO 6000 single-process PCIe P2P (`world_size in {2,4}`, rank=0,
//    peers = NULL / "" / "local" / "pcie:0,1,2,3") — spawns worker threads inside
//    `janght_engine_t` automatically!
//  - 2x DGX Spark multi-process RoCEv2 (`world_size == 2`, peers = "ip:port,...")
// ============================================================================
struct janght_engine {
    ds41j::Engine impl;
    std::unique_ptr<ds41j::comm::PcieCommGroup> pcie_group;
    std::vector<std::unique_ptr<ds41j::Engine>> workers;
    std::vector<std::thread> worker_threads;
    std::vector<std::string> worker_pack_paths;
};

extern "C" {

janght_rc_t janght_engine_open(const janght_config_t* cfg, janght_engine_t** out_engine) {
    if (!cfg || !out_engine) return JANGHT_ERR_BAD_ARG;
    *out_engine = nullptr;

    auto* e = new janght_engine();

    // Single-process multi-GPU PCIe P2P mode (2x / 4x RTX PRO 6000)
    if (cfg->world_size > 1u && cfg->rank == 0u && ds41j::is_local_pcie_peers(cfg->peers)) {
        const int W = static_cast<int>(cfg->world_size);
        if (W != 2 && W != 4) {
            delete e;
            return JANGHT_ERR_BAD_ARG;
        }
        auto devs = ds41j::parse_pcie_device_ids(cfg->peers, W);
        e->pcie_group = std::make_unique<ds41j::comm::PcieCommGroup>();
        std::string gerr;
        if (!e->pcie_group->init(W, devs.data(), &gerr)) {
            std::fprintf(stderr, "[ds41j] PcieCommGroup init failed: %s\n", gerr.c_str());
            delete e;
            return JANGHT_ERR_INTERNAL;
        }

        const std::string base_pack = cfg->pack_path ? std::string(cfg->pack_path) : std::string();
        e->worker_pack_paths.resize(W);
        for (int r = 0; r < W; ++r) {
            e->worker_pack_paths[r] = ds41j::resolve_rank_pack_path(base_pack, r);
            if (!ds41j::file_readable(e->worker_pack_paths[r])) {
                std::fprintf(stderr, "[ds41j] Missing pack file for rank %d: %s\n", r, e->worker_pack_paths[r].c_str());
                delete e;
                return JANGHT_ERR_BAD_ARG;
            }
        }

        e->workers.resize(static_cast<size_t>(W - 1));
        struct InitSync {
            std::atomic<int> ok{0};
            std::atomic<int> fail{0};
        };
        auto init_sync = std::make_shared<InitSync>();

        for (int r = 1; r < W; ++r) {
            e->workers[r - 1] = std::make_unique<ds41j::Engine>();
            janght_config_t wcfg = *cfg;
            wcfg.rank = static_cast<uint32_t>(r);
            wcfg.pack_path = e->worker_pack_paths[r].c_str();
            wcfg.enable_vision = 0u;
            int dev_r = devs[r];
            auto* wptr = e->workers[r - 1].get();
            auto* gptr = e->pcie_group.get();

            e->worker_threads.emplace_back([wptr, wcfg, dev_r, gptr, init_sync]() {
                janght_rc_t wst = wptr->init(wcfg, dev_r, gptr);
                if (wst != JANGHT_OK) {
                    init_sync->fail.fetch_add(1);
                    gptr->abort();
                    return;
                }
                init_sync->ok.fetch_add(1);
                wptr->run_worker_loop();
                wptr->destroy();
            });
        }

        janght_config_t r0cfg = *cfg;
        r0cfg.pack_path = e->worker_pack_paths[0].c_str();
        janght_rc_t st0 = e->impl.init(r0cfg, devs[0], e->pcie_group.get());
        while (init_sync->ok.load() + init_sync->fail.load() < W - 1) {
            std::this_thread::yield();
        }
        if (st0 != JANGHT_OK || init_sync->fail.load() > 0) {
            if (e->pcie_group) e->pcie_group->abort();
            e->impl.destroy();
            for (auto& th : e->worker_threads) if (th.joinable()) th.join();
            if (e->pcie_group) e->pcie_group->destroy();
            delete e;
            return (st0 != JANGHT_OK) ? st0 : JANGHT_ERR_INTERNAL;
        }
        *out_engine = e;
        return JANGHT_OK;
    }

    int dev0 = 0;
    if (cfg->world_size == 1u) {
        auto devs = ds41j::parse_pcie_device_ids(cfg->peers, 1);
        dev0 = devs[0];
    }
    janght_rc_t st = e->impl.init(*cfg, dev0, nullptr);
    if (st != JANGHT_OK) {
        delete e;
        return st;
    }
    *out_engine = e;
    return JANGHT_OK;
}

void janght_engine_close(janght_engine_t* engine) {
    if (!engine) return;
    engine->impl.destroy();
    for (auto& th : engine->worker_threads) {
        if (th.joinable()) th.join();
    }
    engine->workers.clear();
    if (engine->pcie_group) {
        engine->pcie_group->destroy();
        engine->pcie_group.reset();
    }
    delete engine;
}

janght_rc_t janght_engine_query_caps(const janght_engine_t* engine, janght_engine_caps_t* out_caps) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.info(out_caps);
}

janght_rc_t janght_engine_submit(
    janght_engine_t* engine,
    const janght_request_t* req,
    uint32_t* out_cached_tokens
) {
    if (!engine || !req) return JANGHT_ERR_BAD_ARG;
    return engine->impl.submit(*req, out_cached_tokens);
}

janght_rc_t janght_engine_submit_constrained(
    janght_engine_t* engine,
    const janght_request_t* req,
    janght_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    uint32_t* out_cached_tokens
) {
    if (!engine || !req) return JANGHT_ERR_BAD_ARG;
    return engine->impl.submit_constrained(*req, mask_cb, mask_ctx, out_cached_tokens);
}

janght_rc_t janght_engine_prompt_logprobs(
    janght_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.prompt_logprobs(prompt_tokens, prompt_len, out_logprobs, out_next_token_id, out_next_logprob);
}

janght_rc_t janght_engine_cancel(janght_engine_t* engine, uint64_t request_id) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.cancel(request_id);
}

janght_rc_t janght_engine_abort_all(janght_engine_t* engine) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.abort_all();
}

janght_rc_t janght_engine_step(
    janght_engine_t* engine,
    janght_token_event_t* out_events,
    size_t max_events,
    size_t* out_count
) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.step(out_events, max_events, out_count);
}

janght_rc_t janght_engine_health_probe(janght_engine_t* engine, uint32_t timeout_ms) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.health_generate(timeout_ms);
}

janght_rc_t janght_engine_read_telemetry(const janght_engine_t* engine, janght_telemetry_t* out_telemetry) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    return engine->impl.metrics(out_telemetry);
}

uint64_t janght_engine_saved_chat_bytes(const janght_engine_t* engine) {
    return engine ? engine->impl.saved_chat_bytes() : 0;
}

int ds41j_run_worker(const janght_config_t* cfg) {
    if (!cfg) return 1;
    janght_engine_t* eng = nullptr;
    janght_rc_t st = janght_engine_open(cfg, &eng);
    if (st != JANGHT_OK || !eng) return 2;
    int rc = eng->impl.run_worker_loop();
    janght_engine_close(eng);
    return rc;
}

} // extern "C"
