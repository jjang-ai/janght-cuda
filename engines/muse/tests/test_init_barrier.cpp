// CPU only. Build like test_context_limit.cpp with CUDA headers and no CUDA runtime.
#include <cassert>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "../src/muse_engine.cpp"

static bool barrier_ok;
static int calls;
static int layers;
static bool bundled;
static uint32_t first;
extern "C" {
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = nullptr; return cudaSuccess; }
cudaError_t cudaMalloc(void** p, size_t) { *p = nullptr; return cudaSuccess; }
cudaError_t cudaHostAlloc(void** p, size_t, unsigned) { *p = nullptr; return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
}

namespace muse {
bool load_muse_weights(const std::string&, int, int, MuseWeights& w, std::string*) {
    w.cfg.num_layers = layers;
    w.layers.resize(layers);
    return true;
}
void MuseWeights::destroy() {}
bool load_dflash2_weights(const std::string&, const std::string&, const MuseModelConfig&, int, int,
                          DFlash2Weights& w, std::string*) {
    w.cfg.present = bundled;
    return true;
}
bool DFlash2Runtime::init(const DFlash2Weights& w, const MuseWeights&, comm::DirectComm*, cudaStream_t, std::string*) {
    weights_ = &w;
    initialized_ = true;
    return true;
}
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
bool comm::DirectComm::tcp_barrier(uint32_t tag) {
    ++calls;
    if (rank_ == 0) first = tag;
    return barrier_ok && first == tag;
}
}

namespace muse::kernels {
void reserve_scratch_q8() {}
bool fp8_prefill_enabled() { return false; }
}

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
    // The worker must see the same startup word only for compatible loads.
    barrier_ok = true;
    for (bool enable : {true, false}) for (bool has : {true, false}) for (int depth : {1, 2}) {
        for (int rank : {0, 1}) {
            muse::EngineOptions opts;
            opts.world_size = 2;
            opts.rank = rank;
            opts.enable_dflash2 = enable;
            bundled = rank == 0 || has;
            layers = rank == 0 ? 2 : depth;
            muse::MuseEngine e;
            std::string err;
            const bool expect = layers == 2 && (!enable || bundled);
            if (e.init(opts, &err) != expect || (!expect && err.empty())) ++bad;
        }
    }
    std::printf("%d unexpected startup results\n", bad);
    return bad != 0;
}
