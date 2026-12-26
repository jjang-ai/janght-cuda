"""CPU check: repetition_penalty changes a token's logit once, however often the token is already in the text;
presence_penalty and frequency_penalty count the reply only.

Compiles the real sample_from_logits() from src/model/glm54_engine.cu with g++. No GPU or CUDA needed.
Run: python3 engines/glm54/tests/test_repetition_penalty.py
"""
import subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "src/model/glm54_engine.cu").read_text()
a = src.index("int32_t Glm54Engine::sample_from_logits(")
fn = src[a:src.index("\n}\n", a) + 3]
code = r'''
#include "glm54_capi.h"
#include "glm54_config.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>
namespace glm54 {
static uint64_t splitmix64(uint64_t& x) { uint64_t z = (x += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
struct Glm54Engine { int32_t sample_from_logits(const float*, const glm54_sample_params_t&, const std::vector<int32_t>&, size_t, uint64_t&); };
''' + fn + r'''
}
int main() {
    using namespace glm54;
    std::vector<float> lg(kVocabSize, -20.0f);
    lg[11] = 20.0f; lg[500] = 10.0f;               // 20 / 1.1 is still well ahead of 10
    glm54_sample_params_t sp{}; sp.top_p = 1.0f; sp.repetition_penalty = 1.1f;
    uint64_t rng = 1; int bad = 0;
    for (float temp : {0.0f, 0.1f}) for (int n : {1, 2, 8, 200}) {
        sp.temperature = temp;
        const int32_t t = Glm54Engine().sample_from_logits(lg.data(), sp, std::vector<int32_t>(n, 11), n, rng);
        if (t != 11) { ++bad; std::printf("FAIL: temperature %.1f, token seen %d times: picked %d, not 11\n", temp, n, t); }
    }
    lg[11] = 10.5f;                                // 10.5 / 1.1 < 10: the penalty itself still works
    sp.temperature = 0.0f;
    if (Glm54Engine().sample_from_logits(lg.data(), sp, {11}, 1, rng) != 500) { ++bad; std::printf("FAIL: no penalty applied\n"); }

    // {repetition, presence, frequency, lead of word 11 over word 500, times in the prompt, times in the reply, picked}
    struct Case { float rep, pres, freq, lead; int prompt, reply, want; };
    for (const Case& c : {Case{1, 1, 0, 0.9f, 0, 1, 500}, {1, 1, 0, 1.1f, 0, 9, 11}, {1, 1, 1, 0.1f, 9, 0, 11},
                          {1, 0, 0.5f, 1.4f, 5, 2, 11}, {1, 0, 0.5f, 1.4f, 0, 3, 500}, {1, 0.5f, 0.5f, 1.4f, 0, 2, 500},
                          {1, -1, 0, -0.9f, 0, 1, 11}, {1, 0, -0.5f, -0.9f, 0, 2, 11}, {1.1f, 1, 0, 1.95f, 0, 1, 500}, {1.1f, 1, 0, 2.2f, 0, 1, 11}}) {
        lg[11] = 10.0f + c.lead;
        sp.repetition_penalty = c.rep; sp.presence_penalty = c.pres; sp.frequency_penalty = c.freq;
        const int32_t t = Glm54Engine().sample_from_logits(lg.data(), sp, std::vector<int32_t>(c.prompt + c.reply, 11), c.prompt, rng);
        if (t != c.want) { ++bad; std::printf("FAIL: penalties %g %g %g, lead %g, %d in the prompt, %d in the reply: picked %d\n", c.rep, c.pres, c.freq, c.lead, c.prompt, c.reply, t); }
    }
    std::printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as d:
    cpp, exe = Path(d, "t.cpp"), Path(d, "t")
    cpp.write_text(code)
    subprocess.run(["g++", "-std=c++17", "-O1", f"-I{ROOT}/include", str(cpp), "-o", str(exe)], check=True)
    sys.exit(subprocess.run([str(exe)]).returncode)
