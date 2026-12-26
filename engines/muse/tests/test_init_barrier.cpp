// CPU only. Build like test_context_limit.cpp with CUDA headers and no CUDA runtime.
#include <cassert>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "../src/muse_engine.cpp"

static bool barrier_ok;
static int calls;
extern "C" {
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = nullptr; return cudaSuccess; }
cudaError_t cudaMalloc(void** p, size_t) { *p = nullptr; return cudaSuccess; }
cudaError_t cudaHostAlloc(void** p, size_t, unsigned) { *p = nullptr; return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
}

namespace muse {
bool load_muse_weights(const std::string&, int, int, MuseWeights& w, std::string*) {
    w.cfg.num_layers = 0;
    return true;
}
void MuseWeights::destroy() {}
void DFlash2Weights::destroy() {}
void DFlash2Runtime::destroy() {}
DFlash2Runtime::~DFlash2Runtime() {}
comm::DirectComm::~DirectComm() {}
bool comm::DirectComm::init(const CommConfig& c, std::string*) {
    world_size_ = c.world_size;
    rank_ = c.rank;
    return true;
}
void comm::DirectComm::destroy() { world_size_ = 1; }
void comm::DirectComm::expect_close() {}
bool comm::DirectComm::ring_wait_idle() { return true; }
bool comm::DirectComm::send_step(uint32_t) { return true; }
bool comm::DirectComm::tcp_barrier() { ++calls; return barrier_ok; }
}

namespace muse::kernels { void reserve_scratch_q8() {} } // init may call it

int main() {
    int bad = 0;
    for (int world : {1, 2, 4}) for (int rank = 0; rank < world; ++rank) {
        for (bool ok : {true, false}) {
            muse::EngineOptions opts;
            opts.world_size = world;
            opts.rank = rank;
            opts.enable_dflash2 = false;
            barrier_ok = ok;
            calls = 0;
            muse::MuseEngine e;
            std::string err;
            bool ready = e.init(opts, &err);
            assert(calls == (world > 1));
            if (ready != (world == 1 || ok) || (!ready && err.empty())) {
                std::printf("rank %d/%d barrier=%d ready=%d\n", rank, world, ok, ready);
                ++bad;
            }
        }
    }
    return bad != 0;
}
