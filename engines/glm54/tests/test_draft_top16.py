#!/usr/bin/env python3
"""The drafter's 16 best words: every word must come with its own score, and none may be there twice.
Runs the engine's own two kernels on a CPU (g++ only)."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r'''
#include "cuda_on_cpu.h"
#include <random>
struct Df2TopKCand { float val; int32_t id; };
constexpr int kDf2SelTopK = 16;
KERNELS
// How many of the rows have a word with another word's score, a word twice, or miss one of the 16 best scores.
static int wrong_rows(const std::vector<__nv_bfloat16>& logits, int rows, int vocab, int first_id) {
    std::vector<Df2TopKCand> split(rows * 128), out(rows * 16);
    cpu_launch(dim3(rows, 8), 256, [&] { k_df2_extract_top16_split8_bf16(logits.data(), rows, vocab, first_id, split.data()); });
    cpu_launch(rows, 128, [&] { k_df2_reduce_split8_top16(split.data(), out.data(), rows); });
    int wrong = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> all(vocab);
        for (int i = 0; i < vocab; ++i) all[i] = __bfloat162float(logits[static_cast<size_t>(r) * vocab + i]);
        std::vector<float> best = all;
        std::partial_sort(best.begin(), best.begin() + 16, best.end(), std::greater<float>());
        bool ok = true;
        for (int k = 0; k < 16; ++k) {
            const Df2TopKCand c = out[r * 16 + k];
            const int i = c.id - first_id;
            ok &= i >= 0 && i < vocab && all[i] == c.val && c.val == best[k];
            for (int j = 0; j < k; ++j) ok &= out[r * 16 + j].id != c.id;
        }
        wrong += !ok;
    }
    return wrong;
}
int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> noise;
    int failed = 0;
    for (int sparks : {1, 2, 4}) {
        const int vocab = 154880 / sparks, rows = ROWS * sparks;
        std::vector<__nv_bfloat16> logits(static_cast<size_t>(rows) * vocab);
        for (auto& v : logits) v = __float2bfloat16_rn(noise(rng));
        // First row: the two best words are 256 apart, so the same thread reads both, the better one first.
        logits[1000] = __float2bfloat16_rn(20.0f);
        logits[1256] = __float2bfloat16_rn(19.0f);
        const int wrong = wrong_rows(logits, rows, vocab, vocab * (sparks - 1));
        std::printf("%s: %d Spark(s), %d of %d rows wrong\n", wrong ? "FAIL" : "ok", sparks, wrong, rows);
        failed += wrong != 0;
    }
    return failed;
}
'''


def function(text, name):
    start = re.search(r"^__global__[^;{}]*?\b" + name + r"\s*\(", text, re.M).start()
    i = text.index("{", start); depth = 0
    while True:
        depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if not depth: return text[start:i] + "\n"


def main():
    with open(f"{HERE}/../src/model/glm54_dflash2.cu") as f: text = f.read()
    kernels = "".join(function(text, n) for n in ("k_df2_extract_top16_split8_bf16", "k_df2_reduce_split8_top16"))
    rows = sys.argv[1] if len(sys.argv) > 1 else "8"
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/t.cpp", "w") as f: f.write(CODE.replace("KERNELS", kernels).replace("ROWS", rows))
        subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-U_FORTIFY_SOURCE", f"-I{HERE}/../../hy41/tests", f"{tmp}/t.cpp", "-o", f"{tmp}/t"], check=True)
        sys.exit(subprocess.run([f"{tmp}/t"]).returncode)


if __name__ == "__main__": main()
