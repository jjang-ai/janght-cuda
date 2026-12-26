// CPU test, no GPU: what happens when a Spark dies in the middle of an answer. Real transport and engine code; kernels are empty.
//   g++ -std=c++17 -I engines/muse/include -I <cuda>/include engines/muse/tests/test_peer_loss.cpp
//       -Wl,--unresolved-symbols=ignore-all -no-pie -lpthread -o /tmp/t && /tmp/t
#define MUSE_HAS_IBVERBS 1
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <infiniband/verbs.h>
#define private public
#include "../src/muse_comm.cpp"
#include "../src/muse_engine.cpp"
#undef private

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

extern "C" {
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { std::memmove(d, s, n); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaGetStreamDeviceId(cudaStream_t) { return cudaSuccess; }
}

namespace muse {
bool kernels::fp8_prefill_enabled() { return false; }
void kernels::embed_and_rms_norm(const LinearWeight&, const int32_t*, __nv_bfloat16*, int, float, cudaStream_t) {}
void kernels::rms_norm_bf16(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t, int8_t*, float*, float*, int, bool) {}
void kernels::fused_qkva_forward(const LinearWeight&, const LinearWeight&, const LinearWeight&, const LinearWeight&, const __nv_bfloat16*,
    __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t, const int8_t*, const float*, const float*, int) {}
void kernels::qk_norm_rope_kv_store(__nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
    const int32_t*, int, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, bool, float, cudaStream_t, const int32_t*) { }
void kernels::gated_gqa_attention(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, int, int, int,
    int, int, int, bool, bool, float, cudaStream_t, const uint32_t*, int, const int32_t*, int, const int32_t*) {}
void kernels::quantize_bf16_to_q8(const __nv_bfloat16*, int8_t*, float*, float*, int, int, int, cudaStream_t) {}
void kernels::linear_forward(const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t, const int8_t*, const float*, const float*, int, bool) {}
void kernels::fused_gate_up_swiglu_forward(const LinearWeight&, const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t,
    const int8_t*, const float*, const float*, int, bool, bool, int8_t*, float*, float*, int) {}
void kernels::lm_head_forward_f32(const LinearWeight&, const __nv_bfloat16*, float*, int, float, float, cudaStream_t, const int8_t*, const float*, const float*, int) {}
void kernels::sample_shard_rows(const float*, int M, int, int, float, uint64_t, int, int, float, float, TopKCand* best, RowFilterPacket*, cudaStream_t, int, int) {
    for (int r = 0; r < M; ++r) best[r] = {1.0f, 5};
}
void comm::DirectComm::allreduce_sandwich_norm_bf16(const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, float,
    cudaStream_t, int8_t*, float*, float*, int, bool) {}
bool comm::DirectComm::ring_bulk_ok() const noexcept { return false; }
DFlash2Runtime::~DFlash2Runtime() {}
void DFlash2Runtime::reset_kv() { kv_len_ = 0; }
void DFlash2Runtime::reset_active_vocab() {}
void DFlash2Runtime::note_token(int32_t) {}
void DFlash2Runtime::note_tokens(const int32_t*, int) {}
void DFlash2Runtime::commit_taps(const __nv_bfloat16*, int n, cudaStream_t) { kv_len_ += n; }
void DFlash2Runtime::propose(int32_t, int depth, float, float, uint64_t, int, std::vector<int32_t>& ids, std::vector<int32_t>* alt, std::vector<float>* m, cudaStream_t) {
    ids.assign(depth, 5);
    if (alt) alt->assign(depth, 6);
    if (m) m->assign(depth, 0.1f);
}
void AdaptiveDraftController::reset(int, bool) {}
int  AdaptiveDraftController::try_prompt_lookup(const std::vector<int32_t>&, int, std::vector<int32_t>&) { return 0; }
int  AdaptiveDraftController::choose_depth(int rem, bool) const { return std::min(15, rem - 1); }
int  AdaptiveDraftController::select_tree_forks(int, bool, const std::vector<int32_t>&, const std::vector<int32_t>&, const std::vector<float>&, int[2]) const { return 0; }
void AdaptiveDraftController::observe_ar(double) {}
void AdaptiveDraftController::observe_spec(int, int, double, double, bool, bool) {}
}  // namespace muse

using namespace muse;

// Two real engines joined by a socket, as on two Sparks without RDMA. The worker dies at its 20th token.
static MuseEngine& make_engine(int rank, int fd) {
    auto& e = *new MuseEngine;  // never destroyed: there is no GPU state to free
    char* dev = new char[1 << 17]();
    e.opts_.rank = rank;
    e.opts_.world_size = 2;
    e.opts_.enable_graphs = false;
    e.initialized_ = true;
    e.max_chunk_ = 512;
    e.d_tokens_ = reinterpret_cast<int32_t*>(dev);
    e.d_best_ = e.h_best_ = dev + 65536;
    e.weights_.cfg.vocab_size = 1000;
    e.weights_.cfg.eos_token_ids = {7};
    e.weights_.cfg.num_layers = 1;
    e.weights_.layers.resize(1);
    e.d_k_cache_.resize(1);
    e.d_v_cache_.resize(1);
    e.comm_.rank_ = rank;
    e.comm_.world_size_ = 2;
    e.comm_.impl_ = new comm::DirectComm::Impl;
    e.comm_.impl_->tcp_fd = fd;
    return e;
}

// Every place that gives the engine up clears initialized_: /health must say so, and the group gets no more commands.
static void test_given_up() {
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    auto& head = make_engine(0, fd[0]);
    char b[64];
    CHECK(head.healthy());
    head.clear_kv_cache();
    CHECK(::recv(fd[1], b, sizeof(b), MSG_DONTWAIT) > 0);
    head.initialized_ = false;
    CHECK(!head.healthy());
    head.clear_kv_cache();
    CHECK(::recv(fd[1], b, sizeof(b), MSG_DONTWAIT) < 0);
}

// Nothing gets out any more, but the other Spark still looks alive: a lost reset or a failed exchange ends the group.
static void test_lost_while_alive(bool reset) {
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    auto& head = make_engine(0, fd[0]);
    ::shutdown(fd[0], SHUT_WR);
    CHECK(head.comm_.alive() && head.healthy());
    GenerateResult res;
    SamplingParams sp;
    sp.max_tokens = 10;
    std::string err;
    if (reset) head.clear_kv_cache();
    else CHECK(!head.generate({3, 3, 3}, sp, res, nullptr, &err));
    CHECK(head.comm_.alive());
    CHECK(!head.healthy());
    CHECK(!head.generate({3, 3, 3}, sp, res, nullptr, &err));
    CHECK(err.find("restart the cluster") != std::string::npos);
}

static void test_answer_fails() {
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    auto& head = make_engine(0, fd[0]);
    auto& worker = make_engine(1, fd[1]);
    std::thread th([&] { std::string e; worker.run_worker_loop(&e); });
    int seen = 0;
    GenerateResult res;
    SamplingParams sp;
    sp.max_tokens = 10;
    std::string err;
    CHECK(head.generate({3, 3, 3}, sp, res, nullptr, &err) && res.tokens.size() == 10);  // both alive
    sp.max_tokens = 100;
    const bool ok = head.generate({4, 4, 4}, sp, res, [&](int32_t, bool) {
        if (++seen == 20) ::shutdown(fd[1], SHUT_RDWR);
        return true;
    }, &err);
    CHECK(!ok);
    CHECK(!err.empty());
    CHECK(seen == 20);  // nothing made up after the loss
    CHECK(!head.generate({5}, sp, res, nullptr, &err));
    th.join();
}

// A NIC that takes every write and never delivers anything, as seen from a rank whose peer has just died.
static int nic_poll(ibv_cq*, int, ibv_wc*) { return 0; }
static int nic_send(ibv_qp*, ibv_send_wr*, ibv_send_wr**) { return 0; }

template <class F> static void test_wait_ends(const char* what, F wait, bool unread = false) {
    using namespace comm;
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    auto* im = new DirectComm::Impl;
    static ibv_context ctx{};
    static ibv_cq cq{};
    static ibv_qp qp{};
    static ibv_mr mr{};
    static char buf[4096 * 256];
    ctx.ops.poll_cq = nic_poll;
    ctx.ops.post_send = nic_send;
    cq.context = qp.context = &ctx;
    mr.addr = buf;
    auto set = [&](auto& r) { r.cq = &cq; r.qp = &qp; };
    set(im->rails[0]); set(im->cw_rails[0]); set(im->ccw_rails[0]);
    im->rails[0].mr_send[0] = &mr;
    for (Tp4Rail* r : {&im->cw_rails[0], &im->ccw_rails[0]}) {
        r->mr_send_cw[0] = r->mr_send_ccw[0] = &mr;
        for (int p = 0; p < kTp4Peers; ++p) r->mr_recv[0][p] = &mr;
    }
    im->tp4_cw_n = im->tp4_ccw_n = 1;
    im->tp4_buf_bytes = sizeof(buf);
    for (auto& p : im->tp4_recv_ptrs[0]) p = buf;
    im->tcp_fd = im->tp4_fds[2] = fd[0];

    if (unread) CHECK(::send(fd[1], "x", 1, 0) == 1);  // a command that nobody has read when the peer dies
    std::packaged_task<bool()> task([=] { return wait(im); });
    auto done = task.get_future();
    std::thread(std::move(task)).detach();
    CHECK(done.wait_for(std::chrono::milliseconds(300)) == std::future_status::timeout);  // a live peer may take its time
    ::close(fd[1]);
    const bool ended = done.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
    if (!ended) std::printf("still waiting for the dead peer: %s%s\n", what, unread ? ", with an unread command" : "");
    CHECK(ended);
    if (ended) CHECK(!done.get());
}

int main() {
    using Impl = comm::DirectComm::Impl;
    test_given_up();
    test_lost_while_alive(true);
    test_lost_while_alive(false);
    test_answer_fails();
    for (bool unread : {false, true}) {
        test_wait_ends("2 Sparks", [](Impl* im) { return im->raw_post(1, 0, 13312) && im->raw_wait(1, 13312); }, unread);
        test_wait_ends("4 Sparks, decode", [](Impl* im) { return im->tp4_xchg(0, 13312, false); }, unread);
        test_wait_ends("4 Sparks, draft verify", [](Impl* im) { return im->tp4_xchg(0, 212992, false); }, unread);
        test_wait_ends("4 Sparks, prefill", [](Impl* im) { return im->tp4_rs4(0, 109824); }, unread);
    }
    std::printf(g_fail ? "%d checks failed\n" : "OK\n", g_fail);
    std::fflush(stdout);
    std::_Exit(g_fail != 0);
}
