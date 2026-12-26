"""Run the engine's real startup on the CPU, with only the last barrier failing."""
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
using namespace hy41;
static bool ready;
static int calls;
extern "C" bool __wrap__ZN4hy414comm10DirectComm11tcp_barrierEv(void*) {
    ++calls;
    return ready;
}
int main() {
    int bad = 0;
    for (int world : {1,2,4}) for (int rank = 0; rank < world; ++rank) {
        for (bool fail : {false,true}) {
            if (world == 1 && fail) continue;
            EngineConfig cfg;
            cfg.rank = rank; cfg.world_size = world; cfg.max_seq_len = 1024;
            cfg.enable_engram = false; cfg.enable_graphs = false;
            ready = !fail; calls = 0;
            Hy41Engine engine;
            std::string err;
            bool ok = engine.init(cfg, &err);
            if (ok != ready || calls != 1 || (!ok && err.find("barrier") == std::string::npos)) {
                std::printf("unexpected init=%d world=%d rank=%d fail=%d calls=%d\n",ok,world,rank,fail,calls);
                ++bad;
            }
        }
    }
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as d:
    exe = build(d, code, ["-Wl,--wrap=_ZN4hy414comm10DirectComm11tcp_barrierEv"])
    sys.exit(sp.run([exe], timeout=40).returncode)
