"""Run the actual startup method with a failed final barrier. CPU and CUDA headers only."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / "src/model/glm54_engine.cu").read_text()
start = src.index("bool Glm54Engine::init(")
init = src[start:src.index("\n}", start)+2]

code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "glm54_engine.h"

namespace glm54 {
static int world, rank, barriers, warm;
static bool barrier_ok;
bool comm::DirectComm::init(const CommConfig& cfg, std::string*) {
    world_size_ = cfg.world_size;
    return true;
}
void comm::DirectComm::loading_tp4(bool) {}
bool comm::DirectComm::tcp_barrier() { ++barriers; return barrier_ok; }
bool LoadedRankWeights::load_from_pack(const std::string&,bool,bool,std::string*,int,bool) {
    tp.rank=rank;
    tp.world_size=world;
    return true;
}
bool kernels::GemmHandle::init(size_t) { return true; }
void kernels::mla_init_attrs() {}
void kernels::prewarm_lt_plans(GemmHandle&, int,int,int,int,cudaStream_t) { ++warm; }
void Glm54Engine::destroy() {}
template<typename T> bool alloc_dev(T*&, size_t) { return true; }
#define cudaMallocHost(...) cudaSuccess
#define cudaStreamCreateWithFlags(...) cudaSuccess
#define cudaMemset(...) cudaSuccess
#define parse_peer_list(...) ((void)0)
#define split_csv(...) {}
''' + init + r'''
}
int main() {
    using namespace glm54;
    int bad=0;
    for(int n : {1,2,4}) for(int r=0;r<n;++r) for(bool ok : {true,false}) {
        world=n; rank=r;
        barriers=warm=0;
        barrier_ok=ok;
        auto* e=new Glm54Engine;
        glm54_config_t cfg{};
        cfg.pack_path="fake";
        cfg.rank=r; cfg.world_size=n;
        std::string err;
        bool ready=e->init(cfg,&err);
        assert(barriers==(n>1));
        if (ready!=(ok || n==1) || warm!=int(ready) || (!ready && err.empty())) {
            std::printf("rank %d/%d barrier=%d ready=%d prewarm=%d\n",r,n,ok,ready,warm);
            ++bad;
        }
    }
    return bad!=0;
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "barrier"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    subprocess.run(["g++", "-std=c++17", "-I", root / "include", "-I", cuda / "include",
                    "-x", "c++", "-", "-Wl,--unresolved-symbols=ignore-all", "-no-pie", "-o", exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], timeout=10, check=True)
