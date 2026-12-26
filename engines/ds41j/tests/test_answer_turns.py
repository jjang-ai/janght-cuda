#!/usr/bin/env python3
"""CPU test, no GPU: takes answer_next out of ds41j_engine.cu and lets a prompt of 14 pieces arrive while a reply is being written.
With the default the reply gets a step after every piece; with DS41J_ANSWER_TURNS=0 it waits until the whole prompt is read."""
import os, pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()
i = s.index("bool Engine::answer_next() {")
code = r'''
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
enum class SlotState { Free, Prefill, Decode, Parked };
struct Slot { SlotState state; };
struct Engine { std::vector<Slot> slots_; int answers_since_read_ = 0; bool answer_next();
                bool kv_pool_fits(int, int) const { return true; } };   // a full pool: test_kv_pool_full.py
''' + s[i:s.index("\n}\n", i) + 3] + r'''
int main() {
    Engine e;
    // A prompt alone, and a reply alone: nothing to take turns with.
    e.slots_ = {{SlotState::Prefill}, {SlotState::Parked}, {SlotState::Free}};
    for (int k = 0; k < 5; ++k) if (e.answer_next()) return 1;
    e.slots_ = {{SlotState::Decode}};
    for (int k = 0; k < 5; ++k) if (e.answer_next()) return 2;
    // Both: count the pieces read in a row while the reply waits.
    e.slots_ = {{SlotState::Decode}, {SlotState::Prefill}};
    int pieces = 0, row = 0, longest = 0, steps = 0;
    while (pieces < 14) {
        if (e.answer_next()) { row = 0; if (++steps > 1000) return 3; }
        else { ++pieces; longest = std::max(longest, ++row); }
    }
    printf("%d %d\n", longest, steps);
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)
    env = {k: v for k, v in os.environ.items() if k != "DS41J_ANSWER_TURNS"}
    for turns, want in ((None, 1), ("0", 14), ("1", 1), ("3", 1)):
        out = sp.run([exe], check=True, capture_output=True, text=True, timeout=60, env=env | ({"DS41J_ANSWER_TURNS": turns} if turns else {})).stdout
        longest, steps = map(int, out.split())
        print(f"DS41J_ANSWER_TURNS={turns or 'default'}: at most {longest} pieces read in a row, {steps} answer steps in between")
        assert longest == want, f"a reply waits for {longest} pieces, expected {want}"
