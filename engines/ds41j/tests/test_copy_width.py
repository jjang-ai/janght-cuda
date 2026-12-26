#!/usr/bin/env python3
"""CPU test, no GPU: several users copy long text in the same pass, with the row budget, the arrays, the lookup and the length choice
taken out of ds41j_engine.cu and ds41j_dspark.cu. A user's copy must still be his own words after the next user has looked up his."""
import pathlib, re, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
eng, ds, hdr, cfg = ((root / p).read_text() for p in ("src/model/ds41j_engine.cu", "src/model/ds41j_dspark.cu", "include/ds41j_dspark.h", "include/ds41j_config.h"))


def cut(s, a, b, keep_end=True):
    i = s.index(a); j = s.index(b, i)
    return s[i:j + len(b) * keep_end]


consts = "\n".join(re.search(rf"^inline constexpr int {n}\s*=.*?;", cfg, re.M)[0] for n in ("kMaxBatchSlots", "kMaxVerifyRows", "kMaxDraftPerSlot"))
sam = cut(hdr, "struct SamSoftPriorTable {", "\n};") + cut(hdr, "class SkeletonSam {", "\n};")
sam_impl = cut(ds, "uint64_t SkeletonSam::hash4(", "void SkeletonSam::build_soft_prior(", False)
rows = cut(eng, "static int uma_batch_rows(int world_size) {", "\n}\n")
budget = cut(eng, "        const int batch_rows  =", "        int rem_extra_rows = ") + cut(eng, "std::max(0, uma_row_cap - uma_b * (1 + per_slot_budget))", ";")
arrays = "\n".join(re.search(rf"^ +\w+ +{n}\[kMaxBatchSlots\]\[\w+\]\{{\}};", eng, re.M)[0] for n in ("b_draft_toks", "b_draft_conf", "b_draft_is_sam"))
limit = cut(eng, "            const int rem_ctx = static_cast<int>(cfg_.max_ctx_len) - cur_seq - 1;", "            b_max_k[b] = max_k_allowed;", False)
lookup = cut(eng, "                    sam_k = sl.sam.draft(max_k_allowed, b_draft_toks[b],", ";")
mark = cut(eng, "                for (int j = 0; j < b_k[b]; ++j) b_draft_is_sam[b][j] = 1u;", "\n")
send = cut(eng, "            for (int j = 0; j < K_b; ++j) batch_toks_u[row_off + 1 + j] = b_draft_toks[b][j];", "\n")

code = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
''' + consts + rows + sam + sam_impl + r'''
struct Slot { SkeletonSam sam; struct { int max_tokens = 100000; } params; int generated = 0; };
int check(int world, int cap, int users) {
    struct { int world_size; } weights_{world};
    struct { int split_kv_cap; } aws_{cap};
    struct { int max_ctx_len = 131072; } cfg_;
    const int B = users; const size_t max_out = 2048;
''' + budget + arrays + r'''
    int b_k[kMaxBatchSlots]{}, wrong = 0, total_M = 0, longest = 0;
    int32_t batch_toks_u[kMaxVerifyRows]{};
    std::vector<Slot> slots(B);
    for (int b = 0; b < uma_b; ++b) {
        Slot& sl = slots[b];                            // a file of 400 different words, then its first 40 words again
        for (int i = 0; i < 440; ++i) sl.sam.feed_one(1000 * (b + 1) + i % 400);
        const int cur_seq = 439;
''' + limit + r'''
        int sam_k = 0, sam_mlen = 0; bool sam_dv = false;
''' + lookup + r'''
        b_k[b] = sam_k; longest = std::max(longest, sam_k);
    }
    for (int b = 0; b < uma_b; ++b) {
''' + mark + r'''
    }
    for (int b = 0; b < uma_b; ++b) {
        const int K_b = b_k[b], row_off = total_M;
''' + send + r'''
        for (int j = 0; j < K_b; ++j) wrong += batch_toks_u[row_off + 1 + j] != 1000 * (b + 1) + 40 + j;
        total_M += 1 + K_b;
    }
    std::printf("%d Sparks, %d users: copies of up to %d words, %d of %d rows checked hold another user's word\n", world, users, longest, wrong, total_M);
    return wrong + (longest < 1);
}
int main() {
    int bad = 0;
    for (int users : {2, 3, 4, 8, 32}) bad += check(1, 128, users) + check(2, 160, users) + check(4, 256, users);
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", src, "-o", exe], check=True)                 # first the words themselves,
    plain = sp.run([exe], timeout=120).returncode
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)   # then every index
    raise SystemExit(plain or sp.run([exe], stdout=sp.DEVNULL, timeout=120).returncode)
