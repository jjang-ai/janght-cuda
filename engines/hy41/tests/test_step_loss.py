"""Check the actual generate and scoring loops with a dropped opcode or header, CPU only."""
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cassert>
#include <cstdio>
using namespace hy41;
constexpr int Reset=1, Truncate=2, Draft=5;
static int op, target, hits, after, calls;
static bool drop(int tag) {
    ++calls;
    if (hits) ++after;
    if (tag!=target || hits) return true;
    ++hits;
    return false;
}
extern "C" bool __wrap__ZN4hy414comm10DirectComm9send_stepEj(void*,uint32_t value){
    op = value;
    return drop(op);
}
extern "C" bool __wrap__ZN4hy414comm10DirectComm10bcast_stepEPvm(void*,void*,size_t){
    return drop(-op);
}
int main(int argc, char** argv){
    setbuf(stdout,nullptr);
    int bad=0;
    for (int world : {1,2,4}) {
        for (int test : {0,Reset,Truncate,-Truncate,Draft,-Draft,10,11}) {
            if (world!=atoi(argv[1]) || test!=atoi(argv[2])) continue;
            EngineConfig cfg;
            cfg.world_size=world; cfg.max_seq_len=4096;
            cfg.enable_engram=false; cfg.enable_graphs=false;
            Hy41Engine e; std::string err;
            target=hits=after=calls=0;
            assert(e.init(cfg,&err));
            std::vector<int32_t> prompt(150), out;
            for(int i=0;i<150;++i)prompt[i]=500+i;
            SamplingParams sp; sp.max_tokens=8; sp.temperature=0;
            StepTiming tm;
            auto reply=[&](){return e.generate(prompt,sp,out,&tm);};
            if(test==Truncate || test==-Truncate || !test){
                assert(reply());
                prompt.back()+=200;
            }
            hits=after=calls=0;
            target=test==11?int(Reset):test;
            double nll=0;
            bool ok=test>=10?e.compute_prompt_nll({10,20,30},nll,true):reply();
            if(test==0||test==10){
                assert(ok && (world==1 ? calls==0 : calls>0));
                if(!test){
                    assert(out.size()==8);
                    int w=prompt.back();
                    for(auto t:out){ w=fake::next_word(w);assert(t==w); }
                }
                printf("healthy world=%d score=%d calls=%d\n",world,test==10,calls);
            }else if(ok || hits!=1 || after) {
                printf("world=%d test=%d continued=%d hits=%d later calls=%d\n",world,test,ok,hits,after);
                ++bad;
            }
        }
    }
    return bad!=0;
}
'''
with tempfile.TemporaryDirectory() as d:
    exe = build(d, code, ["-Wl,--wrap=_ZN4hy414comm10DirectComm9send_stepEj",
                           "-Wl,--wrap=_ZN4hy414comm10DirectComm10bcast_stepEPvm"])
    failed = []
    for world in (1, 2, 4):
        for fault in ([0, 10] if world == 1 else [0, 1, 2, -2, 5, -5, 10, 11]):
            rc = sp.run([exe, str(world), str(fault)], timeout=10).returncode
            if rc:
                failed.append((world, fault, rc))
    assert not failed, failed
