"""Compile the actual host sampling loop. CUDA headers only, no GPU or model."""
import os
from pathlib import Path
import re
import resource
import signal
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / 'src/model/ds41j_engine.cu').read_text()
sample = src[src.index('void Engine::sample_rows_batch('):src.index('void Engine::sample_rows(')]
# The drafter's gathers sit in the middle of GPU code: check that none of them is ignored.
draft = (root / 'src/model/ds41j_dspark.cu').read_text()
raw = re.findall(r'^\s*comm(?:\.|->)allgather_small\(.*', draft, re.M)
assert not raw, f'{len(raw)} gathers of the drafter are not checked, the first: {raw[0].strip()}'
code = r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <sstream>
#define DS41J_WITH_CUDA 1
#define private public
#include "ds41j_engine.h"
#undef private
#include "ds41j_engram_status.h"

namespace ds41j {
constexpr int32_t kNumericalFaultToken = -2;
static int calls, fail_at; // First gather already checks for a lost peer.
void Engine::ensure_filter_sample_scratch() {}
bool engram::EngramStore::read_failed() const noexcept { return false; }
bool comm::DirectComm::allgather_small(const void* src, void* dst, size_t n) {
    if (++calls == fail_at) return false;
    for (int r=0; r<world_size_; ++r) std::memcpy(static_cast<char*>(dst)+r*n,src,n);
    return true;
}
namespace kernels {
template<class... Args> void noop(Args...) {}
}
#define sample_local_minmax noop
#define sample_local_radix_hist noop
#define sample_local_prob_stat noop
#define sample_find_nth_tie_gid noop
#define sample_local_shard_masked noop
#define cudaStreamSynchronize(s) cudaSuccess
#define cudaMemcpyAsync(d,s,n,k,stream) ((k)==cudaMemcpyDeviceToHost ? (std::memcpy(d,s,n),cudaSuccess) : cudaSuccess)
''' + sample + r'''
}
int main(int argc,char** argv) {
    using namespace ds41j;
    setenv("DS41J_FILTER_FAST","0",1);
    int world=atoi(argv[1]);
    fail_at=atoi(argv[2]);
    auto& e=*new Engine;
    e.comm_.world_size_=world;
    e.weights_.rank=atoi(argv[3]);
    kernels::ShardSampleCand c{1.0, 47, 0};
    kernels::FilterProbStat ps{2.0, 1.0, 2, 1};
    kernels::RadixBin bins[256]{};
    bins[0].count=4;
    bins[0].prob_sum=4;
    e.d_cands_=&c;
    e.d_samp_pstat_=&ps;
    e.d_samp_bins_=bins;
    uint64_t seed=9, step=2;
    float temp=1, p=0.9f;
    int32_t k=123, out=-1;
    e.sample_rows_batch(1,&seed,&step,&temp,&p,&k,&out,nullptr,nullptr);
    std::printf("calls=%d token=%d\n",calls,out);
    return out==47 && (world==1 ? calls==0 : calls==12) ? 0 : 1;
}
'''
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'sample'
    cu = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
    sp.run(['g++','-std=c++17','-I',root/'include','-I',cu/'include','-x','c++','-',
            '-Wl,--unresolved-symbols=ignore-all','-no-pie','-o',exe], input=code, text=True, check=True)
    bad = []
    for world in (1,2,4):
        for rank in range(world):
            for loss in ([0] if world == 1 else [0, *range(2, 13)]):
                p = sp.run([exe,str(world),str(loss),str(rank)], capture_output=True, text=True, timeout=5)
                if not loss:
                    assert p.returncode == 0, (p.returncode,p.stdout,p.stderr)
                elif p.returncode != -signal.SIGABRT or 'sampling' not in p.stderr:
                    bad.append((world, rank, loss, p.returncode, p.stdout.strip()))
    assert not bad, bad
    print('7 healthy ranks and 66 injected losses passed')
