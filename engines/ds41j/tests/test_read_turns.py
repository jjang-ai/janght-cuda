#!/usr/bin/env python3
"""CPU regression for prompt admission order and the single-piece exception."""
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
src = (root / "src/model/ds41j_engine.cu").read_text()
hdr = (root / "include/ds41j_engine.h").read_text()


def function(name):
    start = src.index(name)
    return src[start:src.index("\n}", start) + 2].replace("Engine::", "")


start = src.index("    int pf_slot = -1;", src.index("Engine::step_impl("))
pick = src[start:src.index("        auto& sl = slots_[pf_slot];", start)]
start = src.index("    sl.last_used_tick = ++tick_counter_;", src.index("Engine::submit_impl("))
admit = src[start:src.index("    sl.params = params;", start)]
fields = "".join(line for line in hdr.splitlines(True) if "last_prefill_tick_" in line or "next_prefill_rr_" in line)
code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <vector>
""" + function("static int prefill_align()") + r"""
enum class SlotState { Free, Decode, Prefill };
struct Slot {
    SlotState state = SlotState::Free;
    int prompt_len = 0, prefill_done = 0, cache_breakpoint = 0;
    uint64_t last_used_tick = 0, admitted_tick = 0;
};
struct Engine {
    std::vector<Slot> slots_;
    uint64_t tick_counter_ = 0;
    int engram_mode_ = 2, max_prefill_chunk_ = 8192;
    struct { int world_size; } weights_;
    struct { bool ring_bulk_ok() const { return true; } } comm_;
""" + fields + function("int Engine::prefill_piece(") + r"""
    void add(int i, int len, int done=0, int bp=0) {
        auto& sl = slots_[i];
        sl = {SlotState::Prefill, len, done, bp};
""" + admit + r"""
    }
    int pick(bool answer) {
""" + pick + r"""
        }
        return pf_slot;
    }
    void read(int expected) {
        assert(pick(false) == expected);
        auto& s = slots_[expected];
        s.prefill_done += prefill_piece(s.prefill_done, s.prompt_len);
        if (s.prefill_done == s.prompt_len) s.state = SlotState::Decode;
    }
};
int main() {
    for (int n : {4, 16}) for (int world : {1, 2, 4}) for (int turns : {0, 1}) {
        std::vector<Engine> ranks(world);
        for (auto& e : ranks) {
            e.slots_.resize(n);
            e.weights_.world_size = world;
            // Two long prompts keep their order, even when the first uses a higher slot.
            e.add(3, 9*8192);
            e.add(1, 9*8192);
            for (int i : {3, 1}) for (int k = 0; k < 9; ++k) e.read(i);
            e.add(3, 201*8192);
            for (int k = 0; k < 200; ++k) {
                e.add(0, 90);
                e.slots_[3].last_used_tick = ++e.tick_counter_; // another prompt uses its prefix
                e.read(3);
                if (turns) assert(e.pick(true) == -1);
                e.read(0);
            }
            e.read(3);
            // A checkpoint splits a short prompt. An exact replay takes no reading.
            e.add(3, 3*8192);
            e.add(0, 512, 0, 256);
            e.add(2, 50000, 50000);
            e.add(1, 50000, 49999);
            e.read(3); e.read(2); e.read(3); e.read(1); e.read(3);
            e.slots_[0].state = SlotState::Free;
            assert(e.pick(false) == -1);
            // Alignment can leave a second piece even below the chunk limit.
            e.add(1, 16384); e.add(0, 8191); e.add(2, 128);
            e.read(1); e.read(world == 1 ? 0 : 2);
        }
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    source, exe = pathlib.Path(tmp, "test.cpp"), pathlib.Path(tmp, "test")
    source.write_text(code)
    subprocess.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                    source, "-o", exe], check=True)
    subprocess.run([exe], check=True, timeout=10, env={"DS41J_PF_ALIGN": "2048"})
    print("ok: oldest reader progresses and one-piece requests take turns")
