"""CPU test: a failed exchange between ranks ends the process instead of giving an answer from half the scores."""
from pathlib import Path
import re
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / "src/model/glm54_engine.cu").read_text()

# Rank 0 checks every send, and a worker that loses the link ends with an error. Only the shutdown command is a clean end.
raw = [x.strip() for x in src.splitlines() if re.search(r"comm_\.(send_step|bcast_step|allgather_small)\(", x)
       and "need_sync(comm_." not in x and "if (!comm_." not in x]
assert not raw, f"{len(raw)} exchanges without a check, the first: {raw[0]}"
worker = src[src.index("int Glm54Engine::worker_loop()"):src.index("int Glm54Engine::generate(")]
assert not re.search(r"if \(!comm_\..*\) break;", worker) and "if (op == kOpShutdown) break;" in worker
need_sync = src[src.index("void Glm54Engine::need_sync("):src.index("void Glm54Engine::lm_head_and_select(")].replace("Glm54Engine::", "")

# Run the host paths. Device copies finish immediately and the local scores are given.
full = src[src.index("    if (out_logits_full_r0 != nullptr) {", src.index("void Glm54Engine::lm_head_and_select(")):]
greedy = full[full.index("            struct Pair {"):full.index("\n        }\n    }\n}", full.index("            struct Pair {"))]
full = full[:full.index("    if (out_greedy != nullptr)")]
code = r"""
#include "glm54_config.h"
#include <cassert>
#include <cstring>
#include <vector>
using namespace glm54;
constexpr int cudaMemcpyDeviceToHost=0, stream_=0;
void cudaStreamSynchronize(int) {}
void cudaMemcpyAsync(void* d,const void* s,size_t n,int,int) { std::memcpy(d,s,n); }
float bf16_bits_to_f32(uint16_t x) {return float(x);}
struct {
    struct { int rank=0, world_size; } tp;
} w_;
struct {
    int calls=0, fail=0;
    bool is_pcie_p2p() {return false;}
    bool allgather_small(const void* p,void* out,size_t n) {
        if (++calls == fail) return false;
        for (int i=0;i<w_.tp.world_size;i++) std::memcpy((char*)out+i*n,p,n);
        return true;
    }
} comm_;
""" + need_sync + r"""
int main(int, char** args) {
    const int M=1, world=w_.tp.world_size=std::atoi(args[1]), V_sh=kVocabSize/world;
    comm_.fail=std::atoi(args[2]);
    std::vector<uint16_t> h_logits_sh_(V_sh), local_logits(V_sh,42);
    local_logits[8192]=51;
    auto* d_logits_sh_=local_logits.data();
    std::vector<float> result(kVocabSize);
    bool sampled=std::atoi(args[3]);
    float* out_logits_full_r0=sampled?result.data():nullptr;
    float d_arg_val_[]={3},h_arg_val_pin_[1];
    int32_t d_arg_idx_[]={17},h_arg_idx_pin_[1],out_greedy[1]{};
    if (!sampled) {
""" + greedy + "}\n" + full + r"""
    printf("second chunk %.0f, token %d, gathers %d\n",result[8192],out_greedy[0],comm_.calls);
    if(!comm_.fail){
        assert(sampled ? result[8192]==51 : out_greedy[0]==17);
        assert(comm_.calls==(world==1?0:sampled?(V_sh+8191)/8192:1));
    }
}
"""
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / "pick"
    sp.run(["g++","-std=c++17","-I",root/"include","-x","c++","-","-o",exe],input=code,text=True,check=True)
    bad = []
    for world in (1,2,4):
        for sampled, fail in (("0", "1"), ("1", "2")):
            sp.run([exe,str(world),"0",sampled],check=True,cwd=d)
            if world > 1:
                r = sp.run([exe,str(world),fail,sampled],capture_output=True,text=True,cwd=d)
                if not (r.returncode and "exchange" in r.stderr):
                    bad.append((world,fail,r.stdout.strip()))
    assert not bad, bad
print("PASS")
